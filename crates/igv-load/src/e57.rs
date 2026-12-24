//! E57 (ASTM E2807) laser scans through the pure-Rust `e57` crate. Every scan in the file becomes its own point cloud,
//! placed by its registration pose, with colour and intensity. Scans decode in parallel. A scan without colours is
//! shaded by its intensity. Panorama images and per-point timestamps are not read.

use crate::pointcloud::{MAX_POINTS, build_point_cloud_scene};
use e57::{CartesianCoordinate, E57Reader, PointCloud};
use igv_scene::{LoadError, ScalarArray, ScalarLocation, Scene};
use std::io::Cursor;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Greys from the 2nd to the 98th percentile of the intensities, as scanners rarely use their full range. `None` when
/// there are no intensities or they are all alike.
fn grey_ramp(intensity: &[f32]) -> Option<Vec<[f32; 3]>> {
    let mut v: Vec<f32> = intensity.iter().copied().filter(|i| i.is_finite()).collect();
    let last = v.len().checked_sub(1)?;
    let lo = *v.select_nth_unstable_by(last / 50, f32::total_cmp).1;
    let hi = *v.select_nth_unstable_by(last - last / 50, f32::total_cmp).1;
    let grey = |i: f32| if i.is_finite() { ((i - lo) / (hi - lo)).clamp(0.0, 1.0) } else { 0.0 };
    (hi > lo).then(|| intensity.iter().map(|&i| [grey(i); 3]).collect())
}

/// Decode one scan into a scene of its own; `None` when none of its points has a position.
fn scan(bytes: &[u8], pc: &PointCloud, name: &str) -> Result<Option<Scene>, e57::Error> {
    let mut reader = E57Reader::new(Cursor::new(bytes))?;
    let mut points = reader.pointcloud_simple(pc)?;
    points.intensity_to_color(false);
    let (has_colour, has_intensity) = (pc.has_color(), pc.has_intensity());
    // The count is only a claim until the points have been read, so it does not size the buffers beyond the file.
    let n = (pc.records as usize).min(bytes.len());
    let mut xyz = Vec::with_capacity(n);
    let mut rgb = Vec::with_capacity(if has_colour { n } else { 0 });
    let mut intensity = Vec::with_capacity(if has_intensity { n } else { 0 });
    for p in points {
        let p = p?;
        // Scanners record directions without a return (sky, glass) as points without a valid position.
        let CartesianCoordinate::Valid { x, y, z } = p.cartesian else { continue };
        xyz.push([x, y, z]);
        if has_intensity {
            intensity.push(p.intensity.unwrap_or(f32::NAN));
        }
        if has_colour {
            rgb.push(p.color.map_or([0.5; 3], |c| [c.red, c.green, c.blue]));
        }
    }
    if xyz.is_empty() {
        return Ok(None);
    }
    let colours = if has_colour { Some(rgb) } else { grey_ramp(&intensity) };
    let scalars = if has_intensity {
        vec![ScalarArray {
            name: "Intensity".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: intensity,
            units: None,
        }]
    } else {
        Vec::new()
    };
    Ok(build_point_cloud_scene(name, "E57", &xyz, colours, scalars, Some("+z"), String::new()).ok())
}

/// Load every scan of an E57 file.
pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let bad = |e: &dyn std::fmt::Display| LoadError::Parse(format!("{}: {e}", path.display()));
    let reader = E57Reader::new(Cursor::new(bytes)).map_err(|e| bad(&e))?;
    let clouds = reader.pointclouds();
    let total = clouds.iter().fold(0u64, |n, c| n.saturating_add(c.records));
    if total == 0 {
        return Err(bad(&"the file has no scan points"));
    }
    if total > MAX_POINTS as u64 {
        return Err(bad(&format!("{total} points is over the limit of {MAX_POINTS}")));
    }
    let names: Vec<String> = clouds
        .iter()
        .enumerate()
        .map(|(i, c)| c.name.clone().filter(|n| !n.is_empty()).unwrap_or_else(|| format!("scan {}", i + 1)))
        .collect();

    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(clouds.len());
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(pc) = clouds.get(i) else { return done };
            done.push((i, scan(bytes, pc, &names[i])));
        }
    };
    let mut scans: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    scans.sort_by_key(|(i, _)| *i);

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("e57");
    let mut scene = Scene::new(stem);
    let (mut points, mut empty) = (0, clouds.len() - scans.len());
    for (_, s) in scans {
        match s.map_err(|e| bad(&e))? {
            Some(mut s) => {
                for p in s.points.drain(..) {
                    points += p.positions.len();
                    scene.add_points(p);
                }
            }
            None => empty += 1,
        }
    }
    if points == 0 {
        return Err(bad(&"no scan point has a valid position"));
    }
    scene.metadata.insert("format".into(), "E57".into());
    scene.metadata.insert("up".into(), "+z".into());
    if let Some(crs) = reader.coordinate_metadata().filter(|c| !c.is_empty()) {
        scene.metadata.insert("coordinate_system".into(), crs.into());
    }
    if let Some(sensor) = clouds.iter().find_map(|c| c.sensor_model.clone()) {
        scene.metadata.insert("sensor".into(), sensor);
    }
    let how = forced.map_or(String::new(), |h| format!(" (forced by --force-reader={h})"));
    scene.provenance.push(format!(
        "loaded {} as E57{how}: {} scans, {points} of {total} points have a position",
        path.display(),
        clouds.len()
    ));
    if empty > 0 {
        scene.provenance.push(format!("{empty} scan(s) without usable points were left out"));
    }
    let images = reader.images().len();
    if images > 0 {
        scene.provenance.push(format!("{images} image(s) in the file are not shown"));
    }
    scene.touch();
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;
    use e57::{E57Writer, Quaternion, Record, RecordValue, Transform, Translation};

    fn sample() -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        let mut w = E57Writer::new(&mut out, "file").unwrap();
        let xyz = [Record::CARTESIAN_X_F64, Record::CARTESIAN_Y_F64, Record::CARTESIAN_Z_F64];
        // Scan 1: coloured, turned 90 degrees about z and moved far from the origin.
        let mut proto = xyz.to_vec();
        proto.extend([Record::COLOR_RED_U8, Record::COLOR_GREEN_U8, Record::COLOR_BLUE_U8, Record::INTENSITY_U16]);
        proto.push(Record::CARTESIAN_INVALID_STATE);
        let mut pc = w.add_pointcloud("one", proto).unwrap();
        pc.set_name(Some("lobby".into()));
        let h = std::f64::consts::FRAC_1_SQRT_2;
        pc.set_transform(Some(Transform {
            rotation: Quaternion { w: h, x: 0.0, y: 0.0, z: h },
            translation: Translation { x: 500_000.0, y: 4_000_000.0, z: 10.0 },
        }));
        for (x, invalid) in [(1.0, 0), (3.0, 0), (9.0, 2)] {
            let mut v: Vec<_> = [x, 0.0, 0.0].map(RecordValue::Double).to_vec();
            v.extend([255, 0, 0, 65_535, invalid].map(RecordValue::Integer));
            pc.add_point(v).unwrap();
        }
        pc.finalize().unwrap();
        // Scan 2: positions only, no name.
        let mut pc = w.add_pointcloud("two", xyz.to_vec()).unwrap();
        for i in 0..1000 {
            pc.add_point([f64::from(i), 2.0, 3.0].map(RecordValue::Double).to_vec()).unwrap();
        }
        pc.finalize().unwrap();
        w.finalize().unwrap();
        drop(w);
        out.into_inner()
    }

    #[test]
    fn scans_keep_their_pose_name_and_colour() {
        let s = load(Path::new("t.e57"), &sample(), None).unwrap();
        assert_eq!(s.points.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["lobby", "scan 2"]);
        let a = &s.points[0];
        assert_eq!(a.positions.len(), 2, "the point without a return is dropped");
        let world = |i: usize| -> [f64; 3] { std::array::from_fn(|k| a.origin[k] + f64::from(a.positions[i][k])) };
        for (i, y) in [(0, 4_000_001.0), (1, 4_000_003.0)] {
            for (got, want) in world(i).iter().zip([500_000.0, y, 10.0]) {
                assert!((got - want).abs() < 1e-6, "{got} vs {want}");
            }
        }
        assert_eq!(a.colors.as_ref().unwrap()[0], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(a.scalars[0].name, "Intensity");
        assert_eq!(a.scalars[0].values, [1.0, 1.0]);
        assert_eq!(s.points[1].positions.len(), 1000);
        assert!(s.points[1].colors.is_none());
    }

    #[test]
    fn intensity_shades_scans_without_colour() {
        let v: Vec<f32> = (0..=100).map(|i| 0.2 + 0.001 * i as f32).chain([f32::NAN]).collect();
        let g = grey_ramp(&v).unwrap();
        assert_eq!((g[0][0], g[100][0], g[101][0]), (0.0, 1.0, 0.0));
        assert!((g[50][0] - 0.5).abs() < 0.01);
        assert!(grey_ramp(&[0.0; 9]).is_none(), "constant intensity says nothing");
        assert!(grey_ramp(&[]).is_none());
    }

    #[test]
    fn damaged_files_are_errors() {
        let good = sample();
        assert!(load(Path::new("t.e57"), &good[..good.len() / 2], None).is_err());
        for at in (0..good.len()).step_by(97) {
            let mut b = good.clone();
            b[at] ^= 0x55;
            let _ = load(Path::new("t.e57"), &b, None);
        }
    }
}
