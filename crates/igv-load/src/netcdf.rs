//! Pure-Rust NetCDF-3 Classic (`CDF\x01`) and 64-bit Offset (`CDF\x02`) parser and `.nc`/`.cdf`/`.ncdf` loader.
//!
//! Shared as the container parser for [`crate::exodus`] (EXODUS II `.e`/`.ex2`/`.exo`/`.g`).

use crate::vol_common::{MAX_RAW_BYTES, MAX_VOXELS, build_volume_scene};
use igv_scene::{LoadError, ScalarArray, ScalarLocation, Scene};
use std::collections::HashMap;
use std::path::Path;

const MAX_DIMS: usize = 4096;
const MAX_VARS: usize = 16_384;
const MAX_ATTS: usize = 4096;

pub(crate) fn is_netcdf_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        e.eq_ignore_ascii_case("nc") || e.eq_ignore_ascii_case("cdf") || e.eq_ignore_ascii_case("ncdf")
    })
}

pub(crate) fn is_netcdf_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("nc")
        || h.eq_ignore_ascii_case("cdf")
        || h.eq_ignore_ascii_case("ncdf")
        || h.eq_ignore_ascii_case("netcdf")
}

pub(crate) fn looks_like_nc3(bytes: &[u8]) -> bool {
    bytes.len() >= 16 && &bytes[0..3] == b"CDF" && (bytes[3] == 1 || bytes[3] == 2)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NcType {
    Byte,
    Char,
    Short,
    Int,
    Float,
    Double,
}

impl NcType {
    fn from_code(c: u32) -> Option<Self> {
        match c {
            1 => Some(Self::Byte),
            2 => Some(Self::Char),
            3 => Some(Self::Short),
            4 => Some(Self::Int),
            5 => Some(Self::Float),
            6 => Some(Self::Double),
            _ => None,
        }
    }

    pub(crate) fn elem_size(self) -> usize {
        match self {
            Self::Byte | Self::Char => 1,
            Self::Short => 2,
            Self::Int | Self::Float => 4,
            Self::Double => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct NcDim {
    pub name: String,
    /// `0` marks the unlimited (record) dimension in NetCDF-3.
    pub len: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct NcVar {
    pub name: String,
    pub dim_ids: Vec<usize>,
    pub attrs: HashMap<String, String>,
    pub ty: NcType,
    pub vsize: usize,
    pub begin: u64,
    pub is_record: bool,
}

pub(crate) struct NcFile<'a> {
    pub bytes: &'a [u8],
    pub version: u8,
    pub num_recs: usize,
    pub dims: Vec<NcDim>,
    pub vars: Vec<NcVar>,
    pub rec_stride: usize,
}

fn read_u32_be(b: &[u8], pos: &mut usize) -> Result<u32, LoadError> {
    let s = b.get(*pos..*pos + 4).ok_or_else(|| LoadError::Parse("truncated NetCDF-3 header".into()))?;
    *pos += 4;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_be(b: &[u8], pos: &mut usize) -> Result<u64, LoadError> {
    let s = b.get(*pos..*pos + 8).ok_or_else(|| LoadError::Parse("truncated NetCDF-3 header".into()))?;
    *pos += 8;
    Ok(u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn pad4(n: usize) -> usize {
    (n + 3) & !3
}

fn read_nc_string(b: &[u8], pos: &mut usize) -> Result<String, LoadError> {
    let len = read_u32_be(b, pos)? as usize;
    let padded = pad4(len);
    let end = pos.checked_add(padded).ok_or_else(|| LoadError::Parse("NetCDF string length overflow".into()))?;
    if end > b.len() {
        return Err(LoadError::Parse("truncated NetCDF string".into()));
    }
    let s = String::from_utf8_lossy(&b[*pos..*pos + len]).to_string();
    *pos = end;
    Ok(s)
}

fn read_att_list(b: &[u8], pos: &mut usize) -> Result<HashMap<String, String>, LoadError> {
    let tag = read_u32_be(b, pos)?;
    let cnt = read_u32_be(b, pos)? as usize;
    let mut out = HashMap::new();
    if tag == 0 {
        return Ok(out);
    }
    if tag != 12 || cnt > MAX_ATTS {
        return Err(LoadError::Parse(format!("invalid NetCDF attribute list (tag={tag}, count={cnt})")));
    }
    for _ in 0..cnt {
        let name = read_nc_string(b, pos)?;
        let ty_code = read_u32_be(b, pos)?;
        let nelems = read_u32_be(b, pos)? as usize;
        let ty = NcType::from_code(ty_code)
            .ok_or_else(|| LoadError::Parse(format!("invalid NetCDF attribute type {ty_code}")))?;
        let raw_len =
            nelems.checked_mul(ty.elem_size()).ok_or_else(|| LoadError::Parse("NetCDF att overflow".into()))?;
        let padded = pad4(raw_len);
        let end = pos.checked_add(padded).ok_or_else(|| LoadError::Parse("NetCDF att offset overflow".into()))?;
        if end > b.len() {
            return Err(LoadError::Parse("truncated NetCDF attribute data".into()));
        }
        if ty == NcType::Char {
            let raw = &b[*pos..*pos + raw_len];
            let nul = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
            out.insert(name, String::from_utf8_lossy(&raw[..nul]).trim().to_string());
        }
        *pos = end;
    }
    Ok(out)
}

impl<'a> NcFile<'a> {
    pub(crate) fn parse(path: &Path, bytes: &'a [u8]) -> Result<Self, LoadError> {
        if bytes.len() >= 8 && &bytes[0..8] == b"\x89HDF\r\n\x1a\n" {
            return Err(LoadError::UnsupportedFormat(format!(
                "{}: NetCDF-4 / HDF5 container is not supported yet (NetCDF-3 Classic & 64-bit Offset supported)",
                path.display()
            )));
        }
        if !looks_like_nc3(bytes) {
            return Err(LoadError::Parse(format!("{}: missing NetCDF-3 'CDF' header", path.display())));
        }
        let version = bytes[3];
        let mut pos = 4usize;
        let num_recs = read_u32_be(bytes, &mut pos)? as usize;

        // 1. Dimensions.
        let dim_tag = read_u32_be(bytes, &mut pos)?;
        let dim_cnt = read_u32_be(bytes, &mut pos)? as usize;
        let mut dims = Vec::new();
        if dim_tag == 10 {
            if dim_cnt > MAX_DIMS {
                return Err(LoadError::Parse("NetCDF dimension count exceeds limit".into()));
            }
            dims.reserve(dim_cnt);
            for _ in 0..dim_cnt {
                let name = read_nc_string(bytes, &mut pos)?;
                let len = read_u32_be(bytes, &mut pos)? as usize;
                dims.push(NcDim { name, len });
            }
        } else if dim_tag != 0 {
            return Err(LoadError::Parse(format!("unexpected NetCDF dim_list tag {dim_tag}")));
        }

        // 2. Global attributes.
        let _global_atts = read_att_list(bytes, &mut pos)?;

        // 3. Variables.
        let var_tag = read_u32_be(bytes, &mut pos)?;
        let var_cnt = read_u32_be(bytes, &mut pos)? as usize;
        let mut vars = Vec::new();
        if var_tag == 11 {
            if var_cnt > MAX_VARS {
                return Err(LoadError::Parse("NetCDF variable count exceeds limit".into()));
            }
            vars.reserve(var_cnt);
            for _ in 0..var_cnt {
                let name = read_nc_string(bytes, &mut pos)?;
                let nd = read_u32_be(bytes, &mut pos)? as usize;
                if nd > 32 {
                    return Err(LoadError::Parse("NetCDF variable rank exceeds limit".into()));
                }
                let mut dim_ids = Vec::with_capacity(nd);
                for _ in 0..nd {
                    let did = read_u32_be(bytes, &mut pos)? as usize;
                    if did >= dims.len() {
                        return Err(LoadError::Parse("NetCDF variable references out-of-bounds dimension".into()));
                    }
                    dim_ids.push(did);
                }
                let attrs = read_att_list(bytes, &mut pos)?;
                let ty_code = read_u32_be(bytes, &mut pos)?;
                let ty = NcType::from_code(ty_code)
                    .ok_or_else(|| LoadError::Parse(format!("invalid NetCDF variable type {ty_code}")))?;
                let vsize = read_u32_be(bytes, &mut pos)? as usize;
                let begin =
                    if version == 1 { u64::from(read_u32_be(bytes, &mut pos)?) } else { read_u64_be(bytes, &mut pos)? };
                let is_record = dim_ids.first().is_some_and(|&d| dims[d].len == 0);
                vars.push(NcVar { name, dim_ids, attrs, ty, vsize, begin, is_record });
            }
        } else if var_tag != 0 {
            return Err(LoadError::Parse(format!("unexpected NetCDF var_list tag {var_tag}")));
        }

        let rec_vars: Vec<&NcVar> = vars.iter().filter(|v| v.is_record).collect();
        let rec_stride = if rec_vars.len() == 1 {
            let v = rec_vars[0];
            let elems: usize = v.dim_ids[1..].iter().map(|&d| dims[d].len).product();
            elems.saturating_mul(v.ty.elem_size()).max(v.vsize)
        } else {
            rec_vars.iter().try_fold(0usize, |acc, v| acc.checked_add(v.vsize)).unwrap_or(0)
        };

        Ok(Self { bytes, version, num_recs, dims, vars, rec_stride })
    }

    pub(crate) fn dim_len(&self, name: &str) -> Option<usize> {
        self.dims.iter().find(|d| d.name == name).map(|d| if d.len == 0 { self.num_recs } else { d.len })
    }

    pub(crate) fn var(&self, name: &str) -> Option<&NcVar> {
        self.vars.iter().find(|v| v.name == name)
    }

    pub(crate) fn var_shape(&self, v: &NcVar) -> Vec<usize> {
        v.dim_ids.iter().map(|&d| if self.dims[d].len == 0 { self.num_recs } else { self.dims[d].len }).collect()
    }

    /// Raw bytes for a fixed variable, or for record `rec` of a record variable.
    pub(crate) fn var_slice(&self, v: &NcVar, rec: usize) -> Result<&'a [u8], LoadError> {
        let count: usize = if v.is_record {
            if rec >= self.num_recs {
                return Err(LoadError::Parse(format!("NetCDF record {rec} out of range (num_recs={})", self.num_recs)));
            }
            v.dim_ids[1..].iter().map(|&d| self.dims[d].len).product()
        } else {
            v.dim_ids.iter().map(|&d| self.dims[d].len).product()
        };
        let nbytes =
            count.checked_mul(v.ty.elem_size()).ok_or_else(|| LoadError::Parse("NetCDF slice overflow".into()))?;
        if nbytes > MAX_RAW_BYTES {
            return Err(LoadError::Parse(format!("NetCDF variable '{}' ({nbytes} B) exceeds limit", v.name)));
        }
        let off_u64 = if v.is_record {
            v.begin
                .checked_add(
                    (rec as u64)
                        .checked_mul(self.rec_stride as u64)
                        .ok_or_else(|| LoadError::Parse("offset overflow".into()))?,
                )
                .ok_or_else(|| LoadError::Parse("offset overflow".into()))?
        } else {
            v.begin
        };
        let off = usize::try_from(off_u64).map_err(|_| LoadError::Parse("NetCDF offset overflows usize".into()))?;
        let end = off.checked_add(nbytes).ok_or_else(|| LoadError::Parse("NetCDF end overflow".into()))?;
        self.bytes.get(off..end).ok_or_else(|| LoadError::Parse(format!("truncated NetCDF variable '{}'", v.name)))
    }

    pub(crate) fn read_f64(&self, v: &NcVar, rec: usize) -> Result<Vec<f64>, LoadError> {
        let raw = self.var_slice(v, rec)?;
        let esz = v.ty.elem_size();
        let n = raw.len() / esz;
        let mut out = Vec::with_capacity(n);
        match v.ty {
            NcType::Byte | NcType::Char => raw.iter().for_each(|&b| out.push(f64::from(b as i8))),
            NcType::Short => {
                for c in raw.as_chunks::<2>().0 {
                    out.push(f64::from(i16::from_be_bytes([c[0], c[1]])));
                }
            }
            NcType::Int => {
                for c in raw.as_chunks::<4>().0 {
                    out.push(f64::from(i32::from_be_bytes([c[0], c[1], c[2], c[3]])));
                }
            }
            NcType::Float => {
                for c in raw.as_chunks::<4>().0 {
                    out.push(f64::from(f32::from_be_bytes([c[0], c[1], c[2], c[3]])));
                }
            }
            NcType::Double => {
                for c in raw.as_chunks::<8>().0 {
                    out.push(f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn read_i32(&self, v: &NcVar, rec: usize) -> Result<Vec<i32>, LoadError> {
        let raw = self.var_slice(v, rec)?;
        let mut out = Vec::new();
        match v.ty {
            NcType::Int => {
                out.reserve(raw.len() / 4);
                for c in raw.as_chunks::<4>().0 {
                    out.push(i32::from_be_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            NcType::Short => {
                out.reserve(raw.len() / 2);
                for c in raw.as_chunks::<2>().0 {
                    out.push(i32::from(i16::from_be_bytes([c[0], c[1]])));
                }
            }
            _ => return Err(LoadError::Parse(format!("NetCDF variable '{}' is not integer", v.name))),
        }
        Ok(out)
    }

    /// Read a 2D `Char` variable `[count, str_len]` into trimmed UTF-8 strings (e.g. Exodus `name_nod_var`).
    pub(crate) fn read_string_table(&self, v: &NcVar) -> Result<Vec<String>, LoadError> {
        if v.ty != NcType::Char || v.dim_ids.len() != 2 {
            return Ok(Vec::new());
        }
        let shape = self.var_shape(v);
        let (rows, cols) = (shape[0], shape[1]);
        if rows == 0 || cols == 0 {
            return Ok(Vec::new());
        }
        let raw = self.var_slice(v, 0)?;
        let mut out = Vec::with_capacity(rows);
        for chunk in raw.chunks_exact(cols).take(rows) {
            let nul = chunk.iter().position(|&c| c == 0).unwrap_or(chunk.len());
            out.push(String::from_utf8_lossy(&chunk[..nul]).trim().to_string());
        }
        Ok(out)
    }
}

/// Load a NetCDF-3 gridded scientific dataset (`.nc`, `.cdf`, `.ncdf`) as a 2D/3D regular volume scene.
pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let nc = NcFile::parse(path, bytes)?;
    // If this `.nc` file is actually an Exodus II file, delegate cleanly.
    if nc.var("connect1").is_some() && (nc.var("coordx").is_some() || nc.var("coord").is_some()) {
        return crate::exodus::load_from_nc(path, &nc, forced);
    }

    // Find the primary 2D/3D gridded variable (skip 1D coordinate variables; slice time=0 if record variable).
    let primary = nc
        .vars
        .iter()
        .find(|v| {
            let eff_rank = if v.is_record { v.dim_ids.len().saturating_sub(1) } else { v.dim_ids.len() };
            v.ty != NcType::Char && (2..=3).contains(&eff_rank)
        })
        .ok_or_else(|| {
            LoadError::Parse(format!("{}: NetCDF contains no 2D/3D numeric grid variable", path.display()))
        })?;

    let spatial_dids: &[usize] = if primary.is_record { &primary.dim_ids[1..] } else { &primary.dim_ids[..] };
    let rank = spatial_dids.len();
    let d0 = nc.dims[spatial_dids[0]].len;
    let d1 = nc.dims[spatial_dids[1]].len;
    let d2 = if rank == 3 { nc.dims[spatial_dids[2]].len } else { 1 };
    if d0 < 2 || d1 < 2 || d2 == 0 {
        return Err(LoadError::Parse(format!("{}: unsupported NetCDF grid shape ({d0}, {d1}, {d2})", path.display())));
    }
    let voxels = d0
        .checked_mul(d1)
        .and_then(|n| n.checked_mul(d2))
        .ok_or_else(|| LoadError::Parse("NetCDF voxel count overflows".into()))?;
    if voxels > MAX_VOXELS {
        return Err(LoadError::Parse(format!("{}: NetCDF voxel count {voxels} exceeds limit", path.display())));
    }

    // Resolve origin and spacing from optional 1D coordinate variables matching the dimension names.
    let axis_origin_spacing = |did: usize, len: usize| -> (f64, f64) {
        let name = &nc.dims[did].name;
        if let Some(cv) = nc.var(name)
            && cv.dim_ids == [did]
            && let Ok(vals) = nc.read_f64(cv, 0)
            && vals.len() == len
            && len >= 2
            && vals.first().unwrap().is_finite()
            && vals.last().unwrap().is_finite()
        {
            let step = (vals[len - 1] - vals[0]) / (len - 1) as f64;
            if step.is_finite() && step.abs() > 1e-12 {
                return (vals[0].min(vals[len - 1]), step.abs());
            }
        }
        (0.0, 1.0)
    };

    let (ox, sx) = axis_origin_spacing(spatial_dids[0], d0);
    let (oy, sy) = axis_origin_spacing(spatial_dids[1], d1);
    let (oz, sz) = if rank == 3 && d2 >= 2 { axis_origin_spacing(spatial_dids[2], d2) } else { (0.0, 1.0) };

    // Collect every numeric variable sharing these spatial dimensions, transposing C-order [x, y, z] -> VTK X-fastest.
    let mut scalars = Vec::new();
    for v in &nc.vars {
        let sd: &[usize] = if v.is_record { &v.dim_ids[1..] } else { &v.dim_ids[..] };
        if v.ty == NcType::Char || sd != spatial_dids {
            continue;
        }
        let rec = if v.is_record && nc.num_recs == 0 {
            continue;
        } else {
            0
        };
        let raw_f64 = nc.read_f64(v, rec)?;
        if raw_f64.len() != voxels {
            continue;
        }
        let mut out = vec![0.0f32; voxels];
        for k in 0..d2 {
            for j in 0..d1 {
                for i in 0..d0 {
                    let src = if rank == 3 { (i * d1 + j) * d2 + k } else { i * d1 + j };
                    let dst = i + d0 * (j + d1 * k);
                    let val = raw_f64[src];
                    out[dst] = if val.is_finite() { val as f32 } else { 0.0 };
                }
            }
        }
        scalars.push(ScalarArray {
            name: v.name.clone(),
            location: ScalarLocation::Point,
            components: 1,
            values: out,
            units: v.attrs.get("units").cloned(),
        });
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("netcdf");
    let provenance = match forced {
        Some(h) => format!("loaded {} as NetCDF-3 (forced by --force-reader={h})", path.display()),
        None => format!(
            "loaded {} as NetCDF-3 v{} ({d0}x{d1}x{d2}, {} array(s))",
            path.display(),
            nc.version,
            scalars.len()
        ),
    };
    build_volume_scene(
        stem,
        "NetCDF",
        [d0 as u32, d1 as u32, d2 as u32],
        [ox, oy, oz],
        [sx, sy, sz],
        scalars,
        provenance,
    )
}
