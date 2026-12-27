//! instant-ngp snapshots of radiance fields (`.ingp`, `.msgpack`): a MessagePack document, usually compressed, with the
//! network's description, its trained parameters and the density grid used to skip empty space.
//!
//! What is read: hash-grid fields whose view direction is encoded in four bands of spherical harmonics, which is
//! what instant-ngp trains unless told otherwise. Written from the format, not from instant-ngp's code.

use crate::map_io;
use glam::{DMat4, DVec3, DVec4};
use igv_scene::{
    Aabb, FieldLevel, Layer, LoadError, OCCUPANCY_RES, OCCUPANCY_WORDS, RadianceField, Scene, SceneCamera,
};
use rayon::prelude::*;
use serde_json::{Map, Value, json};
use std::io::Read;
use std::ops::Range;
use std::path::Path;

/// Largest document read, uncompressed.
const MAX_BYTES: u64 = 8 << 30;
/// Occupancy grids instant-ngp knows.
const MAX_CASCADES: u32 = 7;

/// Whether to read `path` here, going by its extension or the format asked for.
pub(crate) fn wants(path: &Path, forced: Option<&str>) -> bool {
    match forced {
        Some(h) => ["ingp", "instant-ngp"].iter().any(|n| h.trim_start_matches('.').eq_ignore_ascii_case(n)),
        None => path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ingp")),
    }
}

pub(crate) fn load(path: &Path) -> Result<Scene, LoadError> {
    let file = std::fs::read(path).map_err(|e| map_io(&e, path))?;
    let fail = |e: String| LoadError::Parse(format!("{}: {e}", path.display()));
    let bytes = unpack(file).map_err(fail)?;
    let mut scene = parse(&bytes).map_err(fail)?;
    let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    scene.name.clone_from(&name);
    for i in &mut scene.instances {
        i.name.clone_from(&name);
    }
    Ok(scene)
}

fn unpack(file: Vec<u8>) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let read = match file[..] {
        [0x1f, 0x8b, ..] => flate2::read::MultiGzDecoder::new(&file[..]).take(MAX_BYTES).read_to_end(&mut out),
        [0x78, b, ..] if (0x7800 + u32::from(b)) % 31 == 0 => {
            flate2::read::ZlibDecoder::new(&file[..]).take(MAX_BYTES).read_to_end(&mut out)
        }
        _ => return Ok(file),
    };
    read.map_err(|e| format!("cannot decompress: {e}"))?;
    Ok(out)
}

/// A MessagePack reader. Binary data stays where it is: its place in the document stands in for it as `[start, end]`.
struct Pack<'a> {
    data: &'a [u8],
    at: usize,
}

impl Pack<'_> {
    fn take(&mut self, n: usize) -> Result<Range<usize>, String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.data.len()).ok_or("the file ends early")?;
        Ok(std::mem::replace(&mut self.at, end)..end)
    }

    fn uint(&mut self, n: usize) -> Result<u64, String> {
        Ok(self.data[self.take(n)?].iter().fold(0, |v, b| v << 8 | u64::from(*b)))
    }

    fn text(&mut self, n: usize) -> Result<String, String> {
        Ok(String::from_utf8_lossy(&self.data[self.take(n)?]).into_owned())
    }

    fn binary(&mut self, n: usize) -> Result<Value, String> {
        let r = self.take(n)?;
        Ok(json!([r.start, r.end]))
    }

    fn list(&mut self, n: usize, depth: u32) -> Result<Value, String> {
        (0..n).map(|_| self.value(depth + 1)).collect()
    }

    fn map(&mut self, n: usize, depth: u32) -> Result<Value, String> {
        let mut m = Map::new();
        for _ in 0..n {
            let Value::String(k) = self.value(depth + 1)? else { return Err("a key is not text".into()) };
            m.insert(k, self.value(depth + 1)?);
        }
        Ok(Value::Object(m))
    }

    fn value(&mut self, depth: u32) -> Result<Value, String> {
        if depth > 64 {
            return Err("nested too deeply".into());
        }
        let c = self.uint(1)? as u8;
        let low = |bits: u8| usize::from(c & bits);
        // The size of a length or number that follows, for codes that come in ascending sizes from `first`.
        let size = |first: u8| 1usize << (c - first);
        Ok(match c {
            0..=0x7f => json!(c),
            0x80..=0x8f => self.map(low(15), depth)?,
            0x90..=0x9f => self.list(low(15), depth)?,
            0xa0..=0xbf => Value::String(self.text(low(31))?),
            0xc0 => Value::Null,
            0xc2 | 0xc3 => Value::Bool(c == 0xc3),
            0xc4..=0xc6 => {
                let n = self.uint(size(0xc4))? as usize;
                self.binary(n)?
            }
            0xc7..=0xc9 => {
                let n = self.uint(size(0xc7))? as usize;
                self.take(1)?;
                self.binary(n)?
            }
            0xca => json!(f32::from_bits(self.uint(4)? as u32)),
            0xcb => json!(f64::from_bits(self.uint(8)?)),
            0xcc..=0xcf => json!(self.uint(size(0xcc))?),
            0xd0..=0xd3 => {
                let n = size(0xd0);
                let shift = 64 - 8 * n as u32;
                json!((self.uint(n)? << shift) as i64 >> shift)
            }
            0xd4..=0xd8 => {
                self.take(1)?;
                self.binary(size(0xd4))?
            }
            0xd9..=0xdb => {
                let n = self.uint(size(0xd9))? as usize;
                Value::String(self.text(n)?)
            }
            0xdc | 0xdd => {
                let n = self.uint(2 * size(0xdc))? as usize;
                self.list(n, depth)?
            }
            0xde | 0xdf => {
                let n = self.uint(2 * size(0xde))? as usize;
                self.map(n, depth)?
            }
            0xe0..=0xff => json!(c as i8),
            0xc1 => return Err("not MessagePack".into()),
        })
    }
}

fn number(v: &Value, key: &str, default: f64) -> f64 {
    v[key].as_f64().unwrap_or(default)
}

fn count(v: &Value, key: &str, default: u64) -> u32 {
    v[key].as_u64().unwrap_or(default).min(u64::from(u32::MAX)) as u32
}

fn vector<const N: usize>(v: &Value) -> Option<[f64; N]> {
    let list: Vec<f64> = v.as_array()?.iter().map(Value::as_f64).collect::<Option<_>>()?;
    list.try_into().ok()
}

fn bounds(v: &Value) -> Option<Aabb> {
    let (min, max) = (vector(&v["min"])?, vector(&v["max"])?);
    (0..3).all(|a| min[a] < max[a]).then_some(Aabb { min, max })
}

/// The binary data a value stands for.
fn binary<'a>(data: &'a [u8], v: &Value) -> Option<&'a [u8]> {
    let [a, b] = v.as_array()?.as_slice() else { return None };
    data.get(a.as_u64()? as usize..b.as_u64()? as usize)
}

fn halves(b: &[u8]) -> Vec<u16> {
    b.par_chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// The layers of one network, taken from the front of `params`.
fn network(params: &mut std::slice::Iter<f32>, what: &Value, inputs: u32, outputs: u32) -> Result<Vec<Layer>, String> {
    let kind = what["otype"].as_str().unwrap_or("");
    if !kind.eq_ignore_ascii_case("FullyFusedMLP") {
        return Err(format!("networks of type '{kind}' are not supported, only FullyFusedMLP"));
    }
    let named = |key: &str, want: &str| what[key].as_str().is_none_or(|a| a.eq_ignore_ascii_case(want));
    if !named("activation", "ReLU") || !named("output_activation", "None") {
        return Err("only ReLU networks without an output activation are supported".into());
    }
    let (width, hidden) = (count(what, "n_neurons", 128), count(what, "n_hidden_layers", 5));
    if !matches!(width, 16 | 32 | 64 | 128 | 256) || !(1..=8).contains(&hidden) {
        return Err(format!("a network of {hidden} hidden layers of {width} is not supported"));
    }
    let sizes: Vec<u32> =
        std::iter::once(inputs).chain(std::iter::repeat_n(width, hidden as usize)).chain([outputs]).collect();
    let layer = |w: &[u32]| {
        let n = (w[0] * w[1]) as usize;
        let weights: Vec<f32> = params.by_ref().take(n).copied().collect();
        if weights.len() < n {
            Err("too few parameters".into())
        } else {
            Ok(Layer { inputs: w[0], outputs: w[1], weights })
        }
    };
    sizes.windows(2).map(layer).collect()
}

/// The grid's levels, and how many entries they have together.
fn levels(encoding: &Value, scale: f64) -> Result<(Vec<FieldLevel>, u32), String> {
    let kind = encoding["otype"].as_str().unwrap_or("");
    if !kind.eq_ignore_ascii_case("HashGrid")
        || encoding["type"].as_str().is_some_and(|t| !t.eq_ignore_ascii_case("Hash"))
        || encoding["hash"].as_str().is_some_and(|h| !h.eq_ignore_ascii_case("CoherentPrime"))
        || encoding["interpolation"].as_str().is_some_and(|i| !i.eq_ignore_ascii_case("Linear"))
    {
        return Err(format!("the position encoding '{kind}' is not supported, only plain hash grids"));
    }
    let width = count(encoding, "n_features_per_level", 2);
    let n = match count(encoding, "n_features", 0) {
        0 => count(encoding, "n_levels", 16),
        all => all / width.max(1),
    };
    let log2 = count(encoding, "log2_hashmap_size", 15);
    if !matches!(width, 2 | 4 | 8) || !(1..=32).contains(&n) || !(1..=26).contains(&log2) {
        return Err(format!("a hash grid of {n} levels of {width} numbers in tables of 2^{log2} is not supported"));
    }
    let base = match count(encoding, "base_resolution", 0) {
        0 => 1 << (log2 / 3),
        b => b.min(1 << 16),
    };
    // Unless given, the finest level has 2048 vertices along the unit cube.
    let growth = match number(encoding, "per_level_scale", 0.0) {
        g if g > 0.0 => g,
        _ => (2048.0 * scale / f64::from(base)).powf(1.0 / f64::from(n.max(2) - 1)),
    };
    let growth = (growth as f32).log2();
    let mut offset = 0;
    let list = (0..n)
        .map(|i| {
            let scale = (i as f32 * growth).exp2() * base as f32 - 1.0;
            let res = scale.max(0.0).ceil() as u64 + 1;
            // Levels with fewer vertices than the table has entries do without the hash.
            let vertices = res.saturating_pow(3);
            let len = vertices.next_multiple_of(8).min(1 << log2) as u32;
            let dense = if vertices <= u64::from(len) { res as u32 } else { 0 };
            offset += len;
            FieldLevel { scale, offset: offset - len, len, dense }
        })
        .collect();
    Ok((list, offset))
}

/// Occupancy grids from the densities seen in training, which are stored along a Z-order curve.
fn occupancy(density: &[u16], cascades: u32) -> Vec<u32> {
    let n = OCCUPANCY_RES as usize;
    let cells = n * n * n;
    if density.is_empty() {
        // Never filled in: nothing may be skipped.
        return vec![u32::MAX; OCCUPANCY_WORDS * (cascades as usize + 1)];
    }
    let mean = density[..cells].iter().map(|&h| f64::from(igv_scene::half_to_f32(h).max(0.0))).sum::<f64>();
    let least = (mean / cells as f64).min(0.01) as f32;
    let spread = |v: usize| (0..7).fold(0, |r, b| r | (v >> b & 1) << (3 * b));
    let mut out = vec![0u32; OCCUPANCY_WORDS * (cascades as usize + 1)];
    for (c, grid) in density.chunks_exact(cells).enumerate() {
        let (coarser, bits) = out.split_at_mut(c * OCCUPANCY_WORDS);
        let finer = coarser.len().checked_sub(OCCUPANCY_WORDS).map(|s| &coarser[s..]);
        bits[..OCCUPANCY_WORDS].par_iter_mut().enumerate().for_each(|(w, word)| {
            for b in 0..32 {
                let i = w * 32 + b;
                let p = [i % n, i / n % n, i / n / n];
                let own = grid[spread(p[0]) | spread(p[1]) << 1 | spread(p[2]) << 2];
                // The middle of each grid is the whole of the finer one.
                let inner = finer.is_some_and(|f| {
                    p.iter().all(|v| (n / 4..n * 3 / 4).contains(v))
                        && (0..8).any(|k| {
                            let q: [usize; 3] = std::array::from_fn(|a| (p[a] - n / 4) * 2 + (k >> a & 1));
                            let j = q[0] + n * (q[1] + n * q[2]);
                            f[j / 32] >> (j % 32) & 1 == 1
                        })
                });
                *word |= u32::from(inner || igv_scene::half_to_f32(own) > least) << b;
            }
        });
    }
    out
}

/// A camera from instant-ngp's 3x4 matrix, whose columns are right, down, forward and the position.
fn camera(name: String, m: &Value, tan_half: f64) -> Option<SceneCamera> {
    let r: Vec<[f64; 4]> = m.as_array()?.iter().map(vector).collect::<Option<_>>()?;
    let col = |i: usize| Some(DVec3::new(r.first()?[i], r.get(1)?[i], r.get(2)?[i]));
    let ok = tan_half.is_finite() && tan_half > 0.0;
    let axis = |i, s: f64| Some((s * col(i)?.try_normalize()?).extend(0.0));
    let world = DMat4::from_cols(axis(0, 1.0)?, axis(1, -1.0)?, axis(2, -1.0)?, DVec4::from((col(3)?, 1.0)));
    ok.then(|| SceneCamera {
        name,
        node: None,
        orthographic: false,
        fov_y_deg: 2.0 * tan_half.atan().to_degrees(),
        ortho_height: 0.0,
        znear: 0.01,
        zfar: None,
        world_transform: world.to_cols_array(),
    })
}

fn parse(data: &[u8]) -> Result<Scene, String> {
    let doc = Pack { data, at: 0 }.value(0)?;
    let snap = &doc["snapshot"];
    if !snap.is_object() {
        return Err("this is a network description without a snapshot".into());
    }
    let nerf = &snap["nerf"];
    if !nerf.is_object() || snap["mode"].as_str().is_some_and(|m| m != "nerf") {
        return Err("this instant-ngp snapshot is not a radiance field (NeRF)".into());
    }
    let set = &nerf["dataset"];
    let scale = nerf["aabb_scale"].as_u64().or(set["aabb_scale"].as_u64()).unwrap_or(1);
    if !scale.is_power_of_two() || scale > 1 << MAX_CASCADES {
        return Err(format!("an aabb_scale of {scale} is not supported"));
    }
    if count(set, "n_extra_learnable_dims", 0) > 0 {
        return Err("fields with per-image parameters (n_extra_learnable_dims) are not supported".into());
    }
    let bands = |e: &Value| e["otype"].as_str() == Some("SphericalHarmonics") && count(e, "degree", 4) == 4;
    let dir = &doc["dir_encoding"];
    let nested = dir["nested"].as_array().map_or(&[][..], Vec::as_slice);
    let plain = bands(dir)
        || matches!(nested, [s, rest @ ..] if bands(s)
        && rest.iter().all(|e| e["otype"].as_str() == Some("Identity")));
    if !plain {
        return Err("only view directions in four bands of spherical harmonics are supported".into());
    }

    let raw = binary(data, &snap["params_binary"]).ok_or("no parameters")?;
    let params: Vec<f32> = match snap["params_type"].as_str().unwrap_or("float") {
        "float" => raw.par_chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        "__half" => halves(raw).into_par_iter().map(igv_scene::half_to_f32).collect(),
        t => return Err(format!("parameters of type '{t}' are not supported")),
    };
    let encoding = &doc["encoding"];
    let (levels, entries) = levels(encoding, scale as f64)?;
    let width = count(encoding, "n_features_per_level", 2);
    let mut rest = params.iter();
    let features = igv_scene::FIELD_FEATURES as u32;
    if count(&doc["network"], "n_output_dims", 16) != features {
        return Err("only density networks with 16 outputs are supported".into());
    }
    let density = network(&mut rest, &doc["network"], (levels.len() as u32 * width).next_multiple_of(16), features)?;
    let color = network(&mut rest, &doc["rgb_network"], 2 * features, 16)?;
    if rest.len() != entries as usize * width as usize {
        return Err(format!("{} parameters for a grid of {entries} entries of {width}", rest.len()));
    }
    let grid = rest.as_slice().par_iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();

    let cascades = scale.trailing_zeros();
    let seen = halves(binary(data, &snap["density_grid_binary"]).unwrap_or_default());
    let cells = OCCUPANCY_WORDS * 32;
    if count(snap, "density_grid_size", 128) != OCCUPANCY_RES
        || (!seen.is_empty() && seen.len() != cells * (cascades as usize + 1))
    {
        return Err("the density grid has an unknown size".into());
    }
    let half = scale as f64 / 2.0;
    let whole = Aabb { min: [0.5 - half; 3], max: [0.5 + half; 3] };
    let mut clip = bounds(&snap["render_aabb"]).unwrap_or(whole);
    for a in 0..3 {
        clip.min[a] = clip.min[a].max(whole.min[a]);
        clip.max[a] = clip.max[a].min(whole.max[a]);
    }
    // The photographs are taken around the unit cube; what lies outside it is backdrop.
    let focus = Aabb { min: clip.min.map(|v| v.max(0.0)), max: clip.max.map(|v| v.min(1.0)) };
    let field = RadianceField {
        name: String::new(),
        levels,
        width,
        grid,
        density,
        color,
        min: whole.min.map(|v| v as f32),
        size: scale as f32,
        clip,
        occupancy: occupancy(&seen, cascades),
        cone: if scale > 1 { 1.0 / 256.0 } else { 0.0 },
        hdr: set["is_hdr"] == true,
        focus: if (0..3).all(|a| focus.min[a] < focus.max[a]) { focus } else { clip },
    };

    let mut scene = Scene::new("");
    scene.add_field(field);
    let view = &snap["camera"];
    let focal = vector::<2>(&view["relative_focal_length"]).map(|f| f[1] * number(view, "zoom", 1.0));
    scene.cameras.extend(focal.and_then(|f| camera("saved view".into(), &view["matrix"], 0.5 / f)));
    let poses = set["xforms"].as_array().map_or(&[][..], Vec::as_slice);
    for (i, pose) in poses.iter().enumerate() {
        let meta = &set["metadata"][i];
        let (Some(f), Some(size)) = (vector::<2>(&meta["focal_length"]), vector::<2>(&meta["resolution"])) else {
            continue;
        };
        let name = set["paths"][i].as_str().map_or_else(|| format!("image {i}"), Into::into);
        scene.cameras.extend(camera(name, &pose["start"], 0.5 * size[1] / f[1]));
    }
    scene.metadata.insert("format".into(), "instant-ngp snapshot".into());
    if let Some(steps) = snap["training_step"].as_u64() {
        scene.provenance.push(format!("radiance field trained for {steps} steps on {} images", poses.len()));
    }
    let turned = vector::<3>(&snap["render_aabb_to_local"][0]).is_some_and(|r| (r[0] - 1.0).abs() > 1e-4);
    if turned {
        scene.provenance.push("the crop box is turned, which is not supported: it is applied unturned".into());
    }
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MessagePack of a document; text that starts with `bin:` stands for that many bytes, two of each half 0.5.
    fn pack(v: &Value, out: &mut Vec<u8>) {
        let long = |out: &mut Vec<u8>, code: u8, n: usize| {
            out.push(code);
            out.extend((n as u32).to_be_bytes());
        };
        match v {
            Value::Null => out.push(0xc0),
            Value::Bool(b) => out.push(0xc2 + u8::from(*b)),
            Value::Number(n) => match (n.as_u64(), n.as_i64()) {
                (Some(u), _) if u < 128 => out.push(u as u8),
                (Some(u), _) => {
                    out.push(0xcf);
                    out.extend(u.to_be_bytes());
                }
                (_, Some(i)) => {
                    out.push(0xd3);
                    out.extend(i.to_be_bytes());
                }
                _ => {
                    out.push(0xca);
                    out.extend((n.as_f64().unwrap() as f32).to_be_bytes());
                }
            },
            Value::String(s) => match s.strip_prefix("bin:") {
                Some(n) => {
                    let n = n.parse().unwrap();
                    long(out, 0xc6, n);
                    out.extend([0x00, 0x38].iter().cycle().take(n));
                }
                None => {
                    long(out, 0xdb, s.len());
                    out.extend(s.as_bytes());
                }
            },
            Value::Array(l) => {
                long(out, 0xdd, l.len());
                l.iter().for_each(|v| pack(v, out));
            }
            Value::Object(m) => {
                long(out, 0xdf, m.len());
                for (k, v) in m {
                    pack(&json!(k), out);
                    pack(v, out);
                }
            }
        }
    }

    fn packed(v: &Value) -> Vec<u8> {
        let mut out = Vec::new();
        pack(v, &mut out);
        out
    }

    /// A small untrained field: 4 levels of 4 numbers, networks 16 wide.
    fn snapshot() -> Value {
        let net = |layers: u32| json!({"otype": "FullyFusedMLP", "n_neurons": 16, "n_hidden_layers": layers});
        let encoding = json!({"otype": "HashGrid", "n_levels": 4, "n_features_per_level": 4, "log2_hashmap_size": 6, "base_resolution": 4});
        // 16 x 16 + 16 x 16 for density, 32 x 16 + 16 x 16 + 16 x 16 for colour, and 4 levels of 64 entries of 4.
        let params = 512 + 1024 + 4 * 64 * 4;
        json!({
            "encoding": encoding,
            "dir_encoding": {"otype": "Composite", "nested": [
                {"otype": "SphericalHarmonics", "degree": 4, "n_dims_to_encode": 3}, {"otype": "Identity"}]},
            "network": net(1),
            "rgb_network": net(2),
            "snapshot": {
                "version": 1,
                "mode": "nerf",
                "params_type": "__half",
                "params_binary": format!("bin:{}", params * 2),
                "density_grid_size": 128,
                "density_grid_binary": format!("bin:{}", 2 * 2 * 128 * 128 * 128),
                "render_aabb": {"min": [-0.5, -0.5, 0.25], "max": [1.5, 1.5, 1.5]},
                "camera": {
                    "matrix": [[1.0, 0.0, 0.0, 0.5], [0.0, -1.0, 0.0, 0.5], [0.0, 0.0, -1.0, 2.0]],
                    "relative_focal_length": [1.0, 1.0],
                    "zoom": 1.0,
                },
                "nerf": {"aabb_scale": 2, "dataset": {
                    "is_hdr": false,
                    "paths": ["a.jpg"],
                    "metadata": [{"focal_length": [100.0, 100.0], "resolution": [200, 200]}],
                    "xforms": [{"start": [[1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.25], [0.0, 0.0, 1.0, -1.0]]}],
                }},
            },
        })
    }

    #[test]
    fn a_snapshot_becomes_a_field_with_cameras() {
        let doc = packed(&snapshot());
        let s = parse(&doc).unwrap();
        let f = &s.fields[0];
        assert_eq!((f.levels.len(), f.width, f.grid.len(), f.cascades()), (4, 4, 1024, 1));
        assert_eq!((f.min, f.size, f.cone > 0.0, f.hdr), ([-0.5; 3], 2.0, true, false));
        assert_eq!(f.clip, Aabb { min: [-0.5, -0.5, 0.25], max: [1.5; 3] });
        assert_eq!(f.focus, Aabb { min: [0.0, 0.0, 0.25], max: [1.0; 3] });
        assert_eq!(
            f.density.iter().chain(&f.color).map(|l| (l.inputs, l.outputs)).collect::<Vec<_>>(),
            [(16, 16), (16, 16), (32, 16), (16, 16), (16, 16)]
        );
        // Every number is 0.5: 16 features of 0.5 make 4 in the first layer, 32 in the second.
        assert!((f.sample(glam::Vec3::splat(0.4), glam::Vec3::Z).0.ln() - 32.0).abs() < 1e-3);
        assert!(f.occupancy.iter().all(|w| *w == u32::MAX));
        let looks = |i: usize| DMat4::from_cols_array(&s.cameras[i].world_transform).transform_vector3(DVec3::NEG_Z);
        assert_eq!((s.cameras.len(), looks(0), looks(1)), (2, DVec3::NEG_Z, DVec3::Z));
        assert_eq!(s.cameras[1].name, "a.jpg");
        assert!((s.cameras[1].fov_y_deg - 90.0).abs() < 1e-9);

        // Compressed either way it is the same document.
        let mut gz = flate2::read::GzEncoder::new(&doc[..], flate2::Compression::fast());
        let mut z = Vec::new();
        gz.read_to_end(&mut z).unwrap();
        assert!(unpack(z).unwrap() == doc);
        assert!(unpack(doc.clone()).unwrap() == doc);
    }

    #[test]
    fn levels_are_those_of_instant_ngp() {
        // The default network at an aabb_scale of 32; resolutions and total as in a snapshot trained that way.
        let e = json!({"otype": "HashGrid", "n_levels": 8, "n_features_per_level": 4, "log2_hashmap_size": 19, "base_resolution": 16});
        let (list, total) = levels(&e, 32.0).unwrap();
        assert_eq!(total, 3_298_704);
        assert_eq!(list.iter().map(|l| l.dense).collect::<Vec<_>>(), [16, 53, 0, 0, 0, 0, 0, 0]);
        assert_eq!((list[1].offset, list[1].len, list[2].len), (4096, 148_880, 1 << 19));
        assert!((list[7].scale - 65535.0).abs() < 1.0);
    }

    #[test]
    fn occupancy_follows_the_curve_and_the_finer_grids() {
        let cells = OCCUPANCY_WORDS * 32;
        let mut d = vec![0u16; cells * 2];
        // Cell (1, 2, 4) of the first grid: x bit 0, y bit 1 and z bit 2, each spread by three.
        d[1 | 1 << 4 | 1 << 8] = half::f16::from_f32(5.0).to_bits();
        let bits = occupancy(&d, 1);
        let on: Vec<usize> = (0..cells * 2).filter(|i| bits[i / 32] >> (i % 32) & 1 == 1).collect();
        let at = |x: usize, y: usize, z: usize| x + 128 * (y + 128 * z);
        assert_eq!(on, [at(1, 2, 4), cells + at(32, 33, 34)]);
        assert!(occupancy(&[], 1).iter().all(|w| *w == u32::MAX));
    }

    #[test]
    fn other_and_broken_files_are_refused() {
        let refuse = |path: &str, v: Value, why: &str| {
            let mut doc = snapshot();
            *doc.pointer_mut(path).unwrap() = v;
            let e = parse(&packed(&doc)).unwrap_err();
            assert!(e.contains(why), "{path}: {e}");
        };
        refuse("/snapshot", Value::Null, "without a snapshot");
        refuse("/snapshot/mode", json!("sdf"), "not a radiance field");
        refuse("/snapshot/params_binary", json!("bin:64"), "too few");
        refuse("/snapshot/params_binary", json!("bin:9000"), "for a grid of");
        refuse("/snapshot/density_grid_binary", json!("bin:64"), "density grid");
        refuse("/encoding/otype", json!("Frequency"), "Frequency");
        refuse("/encoding/n_levels", json!(u64::MAX), "not supported");
        refuse("/network/n_neurons", json!(1000), "not supported");
        refuse("/network/otype", json!("CutlassMLP"), "CutlassMLP");
        refuse("/dir_encoding/nested/0/degree", json!(2), "spherical harmonics");
        refuse("/snapshot/nerf/aabb_scale", json!(3), "aabb_scale");
        let doc = packed(&snapshot());
        for cut in (0..2000).chain([doc.len() - 1]) {
            assert!(parse(&doc[..cut.min(doc.len() - 1)]).is_err());
        }
        assert!(parse(&[0x91; 100_000]).is_err(), "nested too deeply");
        assert!(parse(&[0xdd, 0xff, 0xff, 0xff, 0xff, 0x01]).is_err(), "a list longer than the file");
    }
}
