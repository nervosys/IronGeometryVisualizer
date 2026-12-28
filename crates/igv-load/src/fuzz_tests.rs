//! Deterministic hostile-input & mutation fuzz suite for every parser path exposed by `igv-load`.
//!
//! Covers binary STL fast-path, FluidX3D binary VTK, VTM XML manifests, Physicality VTU/glTF/GLB
//! provenance extraction, all 8 image scene loaders, and top-level `ConverterLoader` dispatch.
//! Every hostile, truncated, integer-overflowing, or randomly bit-flipped input must return `Ok`
//! or a typed `Err` — never panic or exhaust memory.

use crate::{ConverterLoader, fluidx3d, gltf_extra, img, physicality, stl, vtm};
use igc_formats::Format;
use igv_scene::Loader;
use image::ImageFormat;
use std::io::Cursor;
use std::path::{Path, PathBuf};

/// Deterministic SplitMix64 PRNG so fuzz failures reproduce reliably on any platform.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn usize(&mut self, bound: usize) -> usize {
        if bound == 0 { 0 } else { (self.next_u64() as usize) % bound }
    }

    fn random_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            out.extend_from_slice(&self.next_u64().to_le_bytes());
        }
        out.truncate(len);
        out
    }

    fn mutate(&mut self, seed: &[u8]) -> Vec<u8> {
        let mut buf = seed.to_vec();
        match self.usize(5) {
            0 if !buf.is_empty() => {
                // Bit flips at 1..=4 positions.
                let flips = 1 + self.usize(4);
                for _ in 0..flips {
                    let i = self.usize(buf.len());
                    buf[i] ^= 1u8 << self.usize(8);
                }
            }
            1 if !buf.is_empty() => {
                // Truncate at an arbitrary boundary.
                let cut = self.usize(buf.len());
                buf.truncate(cut);
            }
            2 if !buf.is_empty() => {
                // Overwrite a 4-byte integer with an adversarial boundary value.
                let i = self.usize(buf.len());
                let hostile = match self.usize(4) {
                    0 => [0xFF, 0xFF, 0xFF, 0xFF],
                    1 => [0x00, 0x00, 0x00, 0x00],
                    2 => [0x7F, 0xFF, 0xFF, 0xFF],
                    _ => [0x80, 0x00, 0x00, 0x00],
                };
                for (k, &b) in hostile.iter().enumerate() {
                    if i + k < buf.len() {
                        buf[i + k] = b;
                    }
                }
            }
            3 => {
                // Append random garbage tail.
                let extra = 1 + self.usize(32);
                buf.extend_from_slice(&self.random_bytes(extra));
            }
            _ => {
                // Delete a slice in the middle.
                if buf.len() > 2 {
                    let a = self.usize(buf.len() - 1);
                    let b = a + 1 + self.usize(buf.len() - a - 1);
                    buf.drain(a..b);
                }
            }
        }
        buf
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("igv-load-fuzz-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn valid_binary_stl() -> Vec<u8> {
    let mut b = vec![0u8; 80];
    b.extend_from_slice(&1u32.to_le_bytes());
    let tri: [[f32; 3]; 4] = [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for v in tri {
        for c in v {
            b.extend_from_slice(&c.to_le_bytes());
        }
    }
    b.extend_from_slice(&0u16.to_le_bytes());
    b
}

#[test]
fn fuzz_binary_stl_fast_path_never_panics() {
    let dir = temp_dir("stl");
    let path = dir.join("probe.stl");
    let mut rng = Rng(0x571_F022);
    let seed = valid_binary_stl();

    // Explicit edge cases: empty, short header, zero tris, huge claimed count, NaN/Inf vertices.
    let mut hostile_cases = vec![
        vec![],
        vec![0u8; 83],
        vec![0u8; 84],
        {
            let mut v = vec![0u8; 80];
            v.extend_from_slice(&u32::MAX.to_le_bytes());
            v
        },
        {
            let mut v = seed.clone();
            // Inject NaN & +Inf into triangle vertices while keeping valid binary size.
            for (slot, val) in [(96, f32::NAN), (100, f32::INFINITY), (104, f32::NEG_INFINITY)] {
                v[slot..slot + 4].copy_from_slice(&val.to_le_bytes());
            }
            v
        },
        seed.clone(),
    ];
    for _ in 0..48 {
        hostile_cases.push(rng.mutate(&seed));
    }
    for _ in 0..16 {
        let len = rng.usize(200);
        hostile_cases.push(rng.random_bytes(len));
    }

    for bytes in hostile_cases {
        std::fs::write(&path, &bytes).unwrap();
        let _ = stl::load_binary(&path, "probe");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fuzz_fluidx3d_vtk_never_panics() {
    let mut rng = Rng(0xF101_D3D0);
    let mut valid_2d = b"# vtk DataFile Version 3.0\nFluidX3D u-000001.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 4\nSCALARS data float 1\nLOOKUP_TABLE default\n".to_vec();
    for v in [0.0f32, 1.0, 2.0, 3.0] {
        valid_2d.extend_from_slice(&v.to_be_bytes());
    }
    let mut valid_3d = b"# vtk DataFile Version 3.0\nFluidX3D u-000002.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 2\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 8\nSCALARS data unsigned_char 3\nLOOKUP_TABLE default\n".to_vec();
    valid_3d.extend_from_slice(&[128u8; 24]);

    let p = Path::new("fluid.vtk");
    assert!(fluidx3d::load(&valid_2d, p).unwrap().is_ok());
    assert!(fluidx3d::load(&valid_3d, p).unwrap().is_ok());

    let explicit: &[&[u8]] = &[
        b"",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nASCII\nDATASET STRUCTURED_POINTS\n",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 0 2 2\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 0\n",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 1 1 8\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 8\nSCALARS d float 1\nLOOKUP_TABLE default\n",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 4294967295 2 2\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 4\n",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 1000000 1000000 1000000\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 1000000\n",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\nORIGIN NaN 0 0\nSPACING 1 1 1\nPOINT_DATA 4\nSCALARS d float 1\nLOOKUP_TABLE default\n0123456789abcdef",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\nORIGIN 0 0 0\nSPACING 0 1 1\nPOINT_DATA 4\nSCALARS d float 1\nLOOKUP_TABLE default\n0123456789abcdef",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\nORIGIN 0 0 0\nSPACING 1e308 1 1\nPOINT_DATA 4\nSCALARS d float 1\nLOOKUP_TABLE default\n0123456789abcdef",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 4\nSCALARS d float 99\nLOOKUP_TABLE default\n",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 4\nSCALARS d int 1\nLOOKUP_TABLE default\n0123456789abcdef",
        b"# vtk DataFile Version 3.0\nFluidX3D a.vtk\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 4\nSCALARS d double 4\nLOOKUP_TABLE default\nshort",
    ];
    for case in explicit {
        let _ = fluidx3d::load(case, p);
    }
    for _ in 0..40 {
        let _ = fluidx3d::load(&rng.mutate(&valid_2d), p);
        let _ = fluidx3d::load(&rng.mutate(&valid_3d), p);
    }
    for _ in 0..20 {
        let len = rng.usize(256);
        let _ = fluidx3d::load(&rng.random_bytes(len), p);
    }
}

#[test]
fn fuzz_vtm_manifest_never_panics_and_rejects_traversal_and_cycles() {
    let dir = temp_dir("vtm");
    let loader = ConverterLoader::new();
    let manifest = dir.join("case.vtm");
    std::fs::write(&manifest, b"").unwrap();
    let mut rng = Rng(0x7777_4D4D);

    let seed = br#"<?xml version="1.0"?>
<VTKFile type="vtkMultiBlockDataSet" version="1.0">
  <vtkMultiBlockDataSet>
    <DataSet index="0" name="inlet" file="missing.vtp"/>
  </vtkMultiBlockDataSet>
  <FieldData><DataArray Name="TimeValue">1.25</DataArray></FieldData>
</VTKFile>"#;

    let explicit: &[&[u8]] = &[
        b"",
        b"\xFF\xFE\x00\x01not utf-8",
        b"<VTKFile type=\"UnstructuredGrid\"/>",
        b"<VTKFile type=\"vtkMultiBlockDataSet\"><vtkMultiBlockDataSet/></VTKFile>",
        b"<VTKFile type=\"vtkMultiBlockDataSet\"><vtkMultiBlockDataSet><DataSet file=\"../escape.vtu\"/></vtkMultiBlockDataSet></VTKFile>",
        b"<VTKFile type=\"vtkMultiBlockDataSet\"><vtkMultiBlockDataSet><DataSet file=\"/etc/passwd.vtu\"/></vtkMultiBlockDataSet></VTKFile>",
        b"<VTKFile type=\"vtkMultiBlockDataSet\"><vtkMultiBlockDataSet><DataSet file=\"evil.stl\"/></vtkMultiBlockDataSet></VTKFile>",
        b"<VTKFile type=\"vtkMultiBlockDataSet\"><vtkMultiBlockDataSet><DataSet file=\"case.vtm\"/></vtkMultiBlockDataSet></VTKFile>",
        b"<!DOCTYPE x [<!ENTITY a \"aaaaaaaaaa\">]><VTKFile type=\"vtkMultiBlockDataSet\"><vtkMultiBlockDataSet><DataSet file=\"&a;.vtu\"/></vtkMultiBlockDataSet></VTKFile>",
    ];
    for case in explicit {
        std::fs::write(&manifest, case).unwrap();
        assert!(vtm::load(&loader, &manifest, case).is_err());
    }
    for _ in 0..50 {
        let mutated = rng.mutate(seed);
        std::fs::write(&manifest, &mutated).unwrap();
        let _ = vtm::load(&loader, &manifest, &mutated);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fuzz_physicality_provenance_extractor_never_panics() {
    let mut rng = Rng(0x5048_5953);
    let vtu_seed = br#"<?xml version="1.0"?><VTKFile type="UnstructuredGrid"><UnstructuredGrid><FieldData><DataArray Name="provenance_caveats">CAVEAT [p from solver]</DataArray></FieldData><Piece><PointData><DataArray Name="p" status="sampled" units="Pa">1 2</DataArray></PointData></Piece></UnstructuredGrid><AppendedData encoding="raw">_\xFF\x00\xFE</AppendedData></VTKFile>"#;
    let gltf_seed = br#"{"asset":{"generator":"physicality-viz-core"},"meshes":[{"primitives":[{"extras":{"physicality":{"name":"T","status":"predicted","units":"K","range":[1,2],"caveat":"note"}}}]}]}"#;
    let mut glb_seed = Vec::new();
    glb_seed.extend_from_slice(b"glTF");
    glb_seed.extend_from_slice(&2u32.to_le_bytes());
    glb_seed.extend_from_slice(&((20 + gltf_seed.len()) as u32).to_le_bytes());
    glb_seed.extend_from_slice(&(gltf_seed.len() as u32).to_le_bytes());
    glb_seed.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb_seed.extend_from_slice(gltf_seed);

    // Hostile GLB with chunk_len = u32::MAX (overflow guard).
    let mut hostile_glb = b"glTF\x02\x00\x00\x00\x14\x00\x00\x00\xFF\xFF\xFF\xFFJSON".to_vec();
    hostile_glb.extend_from_slice(b"{}");
    let _ = physicality::extract(Format::Glb, &hostile_glb);

    for _ in 0..40 {
        let _ = physicality::extract(Format::VtkUnstructured, &rng.mutate(vtu_seed));
        let _ = physicality::extract(Format::Gltf, &rng.mutate(gltf_seed));
        let _ = physicality::extract(Format::Glb, &rng.mutate(&glb_seed));
        let len = rng.usize(160);
        let rand = rng.random_bytes(len);
        let _ = physicality::extract(Format::VtkUnstructured, &rand);
        let _ = physicality::extract(Format::Gltf, &rand);
        let _ = physicality::extract(Format::Glb, &rand);
    }
}

#[test]
fn fuzz_all_eight_image_loaders_never_panic_and_reject_huge_headers() {
    let mut rng = Rng(0x14A6_E008);
    let tiny = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(2, 2, image::Rgba([200, 100, 50, 255])));
    let tiny_rgb = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(2, 2, image::Rgb([200, 100, 50])));
    let tiny_hdr = image::DynamicImage::ImageRgb32F(image::Rgb32FImage::from_pixel(2, 2, image::Rgb([2.0, 0.5, 0.25])));

    let cases: [(&str, ImageFormat, &image::DynamicImage); 8] = [
        ("PNG", ImageFormat::Png, &tiny),
        ("JPEG", ImageFormat::Jpeg, &tiny_rgb),
        ("BMP", ImageFormat::Bmp, &tiny_rgb),
        ("TGA", ImageFormat::Tga, &tiny),
        ("HDR", ImageFormat::Hdr, &tiny_hdr),
        ("WebP", ImageFormat::WebP, &tiny),
        ("EXR", ImageFormat::OpenExr, &tiny_hdr),
        ("TIFF", ImageFormat::Tiff, &tiny),
    ];

    // Crafted PNG IHDR claiming 100,000 x 100,000 pixels — must fail immediately via pre-decode image::Limits.
    let mut huge_png = Vec::new();
    tiny.write_to(&mut Cursor::new(&mut huge_png), ImageFormat::Png).unwrap();
    huge_png[16..20].copy_from_slice(&100_000u32.to_be_bytes());
    huge_png[20..24].copy_from_slice(&100_000u32.to_be_bytes());
    assert!(img::load(Path::new("bomb.png"), &huge_png, "PNG", ImageFormat::Png, None).is_err());

    for (name, fmt, sample) in cases {
        let mut encoded = Vec::new();
        sample.write_to(&mut Cursor::new(&mut encoded), fmt).unwrap();
        let path = Path::new("probe.img");
        assert!(img::load(path, &encoded, name, fmt, None).is_ok(), "{name} seed must decode");
        assert!(img::load(path, &[], name, fmt, None).is_err(), "{name} empty must error");

        for _ in 0..12 {
            let mutated = rng.mutate(&encoded);
            let _ = img::sniff_extension(&mutated);
            let _ = img::load(path, &mutated, name, fmt, None);
        }
        for _ in 0..6 {
            let len = rng.usize(128);
            let rand = rng.random_bytes(len);
            let _ = img::sniff_extension(&rand);
            let _ = img::load(path, &rand, name, fmt, None);
        }
    }
}

#[test]
fn fuzz_converter_loader_dispatch_survives_corrupt_files_across_formats() {
    let dir = temp_dir("dispatch");
    let loader = ConverterLoader::new();
    let mut rng = Rng(0xD15A_7C40);

    let exts = [
        "stl", "obj", "ply", "off", "gltf", "glb", "vtk", "vtp", "vtu", "vti", "vtr", "vts", "vtm", "mhd", "mha",
        "nrrd", "nhdr", "dcm", "mdl", "pts", "ptx", "las", "laz", "drc", "bpf", "bin", "csd", "qi", "sbet", "gml",
        "wrl", "x", "nc", "cdf", "e", "ex2", "exo", "g", "ifc", "abc", "slpk", "vtkhdf", "vdb", "dxf", "step", "usda",
        "splat", "spz", "3mf", "png", "jpg", "bmp", "tga", "hdr", "webp", "exr", "tif", "tum", "kitti", "g2o", "txt",
        "csv", "json", "urdf", "ksplat", "sog", "ingp", "e57", "mcap", "db3", "bag",
    ];
    let payloads: Vec<Vec<u8>> = vec![
        vec![],
        b"solid \x00\xFF\nendsolid\n".to_vec(),
        b"glTF\x02\x00\x00\x00\xFF\xFF\xFF\xFF".to_vec(),
        b"PK\x03\x04\x00\x00\x00\x00".to_vec(),
        b"DRACO\x02\x02\x01\x01\x00\x00\xFF\xFF\xFF\xFF".to_vec(),
        b"LASF\x00\x00\x00\x00".to_vec(),
        [&b"ASTM-E57\x01\x00\x00\x00\x00\x00\x00\x00"[..], &[0xFF; 48]].concat(),
        b"# vtk DataFile Version 5.1\ncorrupt\nBINARY\nDATASET UNSTRUCTURED_GRID\nPOINTS 999999999 float\n".to_vec(),
        b"0 1e308 -1e308 nan 0 0 0 1\n1 1e308 1e308 1e308 0 0 0 1\n".to_vec(),
        b"VERTEX_SE2 0 0 0 0\nEDGE_SE2 0 99 1 0 0\nVERTEX_SE3:QUAT 18446744073709551615 0 0 0 0 0 0 0\n".to_vec(),
        br#"{"frames":[{"transform_matrix":[[1]]},{"file_path":"../../x","transform_matrix":[]}],"w":-1}"#.to_vec(),
        br#"{"version":2,"count":4000000000,"means":{"files":["/etc/passwd","a"]},"quats":{},"sh0":{}}"#.to_vec(),
        b"<robot><link name='a'/><joint name='j' type='revolute'><parent link='a'/><child link='a'/></joint></robot>"
            .to_vec(),
        b"ply\nformat binary_little_endian 1.0\nelement vertex 99999999\nproperty uint packed_position\nend_header\n"
            .to_vec(),
        [vec![0xFFu8; 8], vec![0u8; 56]].concat(),
        rng.random_bytes(96),
        rng.random_bytes(300),
    ];
    for name in
        ["cameras.bin", "images.bin", "points3D.bin", "cameras.txt", "images.txt", "meta.json", "transforms.json"]
    {
        for payload in &payloads {
            std::fs::write(dir.join(name), payload).unwrap();
            let _ = loader.load(&dir.join(name));
        }
    }

    for ext in exts {
        let path = dir.join(format!("corrupt.{ext}"));
        for payload in &payloads {
            std::fs::write(&path, payload).unwrap();
            let _ = loader.load(&path);
        }
    }
    // Forced reader with hostile payload and unknown reader name.
    let dat = dir.join("raw.dat");
    std::fs::write(&dat, rng.random_bytes(64)).unwrap();
    for hint in [
        "obj",
        "stl",
        "glb",
        "png",
        "exr",
        "vtm",
        "ksplat",
        "sog",
        "ingp",
        "colmap",
        "velodyne",
        "tum",
        "unknown_reader",
    ] {
        let _ = loader.load_with_format(&dat, Some(hint));
    }

    // Hostile glTF/GLB camera, animation, skin, morph & sparse-accessor payloads.
    let hostile_gltfs: &[&[u8]] = &[
        br#"{"nodes":[{"children":[0],"camera":0}],"cameras":[{"type":"perspective","perspective":{"yfov":1.0}}]}"#,
        br#"{"nodes":[{}],"buffers":[{"uri":"../../../etc/passwd","byteLength":16}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":16}],"accessors":[{"bufferView":0,"componentType":5126,"count":999999999,"type":"SCALAR"}],"animations":[{"channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}],"samplers":[{"input":0,"output":0}]}]}"#,
        br#"{"nodes":[{}],"buffers":[{"uri":"data:application/octet-stream;base64,!!!invalid!!!"}],"animations":[{"channels":[{"sampler":0,"target":{"node":0,"path":"rotation"}}],"samplers":[{"input":0,"output":0,"interpolation":"CUBICSPLINE"}]}]}"#,
        br#"{"nodes":[{"mesh":0,"skin":0,"children":[0]}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"targets":[{"POSITION":3}]}],"weights":[1e308]}],"skins":[{"joints":[0,999],"inverseBindMatrices":4}],"accessors":[{"componentType":5126,"count":3,"type":"VEC3"},{"componentType":5123,"count":3,"type":"VEC4"},{"componentType":5126,"count":3,"type":"VEC4"},{"componentType":5126,"count":3,"type":"VEC3","sparse":{"count":99999,"indices":{"bufferView":0,"componentType":5123},"values":{"bufferView":0}}},{"componentType":5126,"count":2,"type":"MAT4"}],"animations":[{"channels":[{"sampler":0,"target":{"node":0,"path":"weights"}}],"samplers":[{"input":0,"output":0}]}]}"#,
    ];
    for payload in hostile_gltfs {
        let mut s = igv_scene::Scene::new("fuzz");
        gltf_extra::attach(Format::Gltf, payload, &dir, &[], &[], &mut s);
        let mut s2 = igv_scene::Scene::new("fuzz");
        gltf_extra::attach(Format::Glb, payload, &dir, &[], &[], &mut s2);
    }

    // Hostile MetaImage, NRRD, and VTI payloads (path traversal, integer overflow, huge blocks, bad zlib).
    let hostile_mhd: &[&[u8]] = &[
        b"NDims = 3\nDimSize = 4 4 4\nElementType = MET_UCHAR\nElementDataFile = ../../../etc/passwd\n",
        b"NDims = 3\nDimSize = 999999 999999 999999\nElementType = MET_FLOAT\nElementDataFile = LOCAL\n",
        b"NDims = 3\nDimSize = 2 2 2\nElementType = MET_UCHAR\nCompressedData = True\nElementDataFile = LOCAL\n\x78\x9c\xff\xff",
    ];
    for p in hostile_mhd {
        assert!(crate::metaimage::load(&dir.join("bad.mhd"), p, None).is_err());
    }
    let hostile_nrrd: &[&[u8]] = &[
        b"NRRD0004\ntype: uchar\ndimension: 3\nsizes: 4 4 4\nencoding: raw\ndata file: ../secret.raw\n",
        b"NRRD0004\ntype: float\ndimension: 3\nsizes: 100000 100000 100000\nencoding: raw\n\n",
        b"NRRD0004\ntype: uchar\ndimension: 3\nsizes: 2 2 2\nencoding: gzip\n\n\x1f\x8b\x08\x00bad",
    ];
    for p in hostile_nrrd {
        assert!(crate::nrrd::load(&dir.join("bad.nrrd"), p, None).is_err());
    }
    let hostile_vti: &[&[u8]] = &[
        br#"<VTKFile type="ImageData" compressor="vtkZLibDataCompressor"><ImageData WholeExtent="0 1 0 1 0 1"><Piece Extent="0 1 0 1 0 1"><PointData><DataArray type="UInt8" Name="x" format="binary">////////</DataArray></PointData></Piece></ImageData></VTKFile>"#,
        br#"<VTKFile type="ImageData"><ImageData WholeExtent="0 999999 0 999999 0 999999"><Piece Extent="0 999999 0 999999 0 999999"/></ImageData></VTKFile>"#,
        br#"<VTKFile type="ImageData"><ImageData WholeExtent="0 1 0 1 0 1"><Piece Extent="0 1 0 1 0 1"><PointData><DataArray type="Float32" Name="x" format="appended" offset="999999"/></PointData></Piece></ImageData><AppendedData encoding="raw">_abc</AppendedData></VTKFile>"#,
    ];
    for p in hostile_vti {
        assert!(crate::vti::load(&dir.join("bad.vti"), p, None).is_err());
    }
    // Hostile VTR/VTS (corrupt LZMA), DICOM (undefined pixel data / huge dims), MDL (overflow counts), LAS (LAZ bit), PTX.
    let hostile_vts = br#"<VTKFile type="StructuredGrid" compressor="vtkLZMADataCompressor"><StructuredGrid WholeExtent="0 1 0 1 0 1"><Piece Extent="0 1 0 1 0 1"><Points><DataArray type="Float32" NumberOfComponents="3" format="binary">AQAAABAAAAAQAAAABAAAAABhZGE=</DataArray></Points></Piece></StructuredGrid></VTKFile>"#;
    assert!(crate::vti::load(&dir.join("bad.vts"), hostile_vts, None).is_err());
    let mut hostile_dcm = vec![0u8; 132];
    hostile_dcm[128..132].copy_from_slice(b"DICM");
    hostile_dcm.extend_from_slice(&[0xE0, 0x7F, 0x10, 0x00, b'O', b'B', 0, 0, 0xFF, 0xFF, 0xFF, 0xFF]);
    assert!(crate::dicom::load(&dir.join("bad.dcm"), &hostile_dcm, None).is_err());
    let mut hostile_mdl = vec![0u8; 84];
    hostile_mdl[0..4].copy_from_slice(b"IDPO");
    hostile_mdl[4..8].copy_from_slice(&6i32.to_le_bytes());
    hostile_mdl[48..52].copy_from_slice(&999_999i32.to_le_bytes());
    assert!(crate::mdl::load(&dir.join("bad.mdl"), &hostile_mdl, None, 0).is_err());
    let mut hostile_las = vec![0u8; 227];
    hostile_las[0..4].copy_from_slice(b"LASF");
    hostile_las[104] = 0x83; // LAZ compressed flag
    assert!(crate::pointcloud::load_las(&dir.join("bad.las"), &hostile_las, None).is_err());
    assert!(crate::pointcloud::load_ptx(&dir.join("bad.ptx"), b"999999\n999999\n", None).is_err());
    // Hostile BPF (overflow/bad zlib), BIN, CSD, QI, SBET, CityGML, VRML (deep nesting), DirectX (binary/overflow).
    let mut hostile_bpf = vec![0u8; 180];
    hostile_bpf[0..8].copy_from_slice(b"BPF!0003");
    hostile_bpf[8..12].copy_from_slice(&176i32.to_le_bytes());
    hostile_bpf[12] = 3;
    hostile_bpf[14] = 1; // zlib
    hostile_bpf[16..20].copy_from_slice(&999_999_999i32.to_le_bytes());
    assert!(crate::lidar_bin::load_bpf(&dir.join("bad.bpf"), &hostile_bpf, None).is_err());
    assert!(crate::lidar_bin::load_sbet(&dir.join("bad.sbet"), &[0u8; 100], None).is_err());
    assert!(crate::citygml::load(&dir.join("bad.gml"), b"<CityModel/>", None).is_err());
    let deep_wrl = format!("#VRML V2.0 utf8\n{}{}", "Group { children [ ".repeat(200), "] } ".repeat(200));
    assert!(crate::vrml::load(&dir.join("deep.wrl"), deep_wrl.as_bytes(), None).is_err());
    assert!(crate::directx::load(&dir.join("bin.x"), b"xof 0303bin 0032", None).is_err());
    assert!(crate::directx::load(&dir.join("ovf.x"), b"xof 0303txt 0032\nMesh { 999999999; }", None).is_err());
    // Hostile NetCDF-3 (huge dim count), EXODUS II, IFC (cyclic placement / empty), and Alembic Ogawa (huge group / cyclic root).
    let mut hostile_nc = b"CDF\x01\x00\x00\x00\x00\x00\x00\x00\x0a\x7f\xff\xff\xff".to_vec();
    assert!(crate::netcdf::load(&dir.join("bad.nc"), &hostile_nc, None).is_err());
    assert!(crate::exodus::load(&dir.join("bad.ex2"), &hostile_nc, None).is_err());
    hostile_nc[3] = 2;
    assert!(crate::netcdf::load(&dir.join("bad64.nc"), &hostile_nc, None).is_err());
    let cyclic_ifc = b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=IFCLOCALPLACEMENT(#1,#2);\n#2=IFCAXIS2PLACEMENT3D(#3,$,$);\n#3=IFCCARTESIANPOINT((0.,0.,0.));\n#4=IFCWALL('a',$,'w',$,$,#1,#5,$);\n#5=IFCPRODUCTDEFINITIONSHAPE($,$,(#6));\n#6=IFCSHAPEREPRESENTATION($,'Body','Brep',(#7));\n#7=IFCBOOLEANCLIPPINGRESULT(.DIFFERENCE.,#7,#7);\nENDSEC;\nEND-ISO-10303-21;\n";
    assert!(crate::ifc::load(&dir.join("cyclic.ifc"), cyclic_ifc, None).is_err());
    let mut hostile_abc = b"Ogawa\xff\x00\x01".to_vec();
    hostile_abc.extend_from_slice(&16u64.to_le_bytes()); // root_off = 16
    hostile_abc.extend_from_slice(&u64::MAX.to_le_bytes()); // huge child count
    assert!(crate::alembic::load(&dir.join("ovf.abc"), &hostile_abc, None).is_err());
    let mut cyclic_abc = b"Ogawa\xff\x00\x01".to_vec();
    cyclic_abc.extend_from_slice(&16u64.to_le_bytes()); // root_off = 16
    cyclic_abc.extend_from_slice(&6u64.to_le_bytes());
    let data_u32 = (1u64 << 63) | 72u64;
    let empty_data = 1u64 << 63;
    cyclic_abc.extend_from_slice(&data_u32.to_le_bytes());
    cyclic_abc.extend_from_slice(&data_u32.to_le_bytes());
    cyclic_abc.extend_from_slice(&16u64.to_le_bytes()); // top_obj loops back to root_off!
    cyclic_abc.extend_from_slice(&empty_data.to_le_bytes());
    cyclic_abc.extend_from_slice(&empty_data.to_le_bytes());
    cyclic_abc.extend_from_slice(&empty_data.to_le_bytes());
    cyclic_abc.extend_from_slice(&4u64.to_le_bytes());
    cyclic_abc.extend_from_slice(&0u32.to_le_bytes());
    assert!(crate::alembic::load(&dir.join("cyclic.abc"), &cyclic_abc, None).is_err());
    // Hostile SLPK (bad ZIP / huge entry count), VTKHDF (corrupt HDF5 header), and OpenVDB (huge grid count / bad Blosc).
    assert!(crate::slpk::load(&dir.join("bad.slpk"), b"PK\x03\x04truncated", None).is_err());
    let mut hostile_h5 = b"\x89HDF\r\n\x1a\n\x00\x00\x00\x00\x00\x08\x08\x00".to_vec();
    hostile_h5.resize(80, 0xFF);
    assert!(crate::vtkhdf::load(&dir.join("bad.vtkhdf"), &hostile_h5, None).is_err());
    let mut hostile_vdb = b" BDV\x00\x00\x00\x00".to_vec();
    hostile_vdb.extend_from_slice(&224u32.to_le_bytes());
    hostile_vdb.extend_from_slice(&4u32.to_le_bytes());
    hostile_vdb.extend_from_slice(&0u32.to_le_bytes());
    hostile_vdb.push(1); // has_offsets
    hostile_vdb.extend_from_slice(&[b'0'; 36]);
    hostile_vdb.extend_from_slice(&0u32.to_le_bytes()); // 0 file meta
    hostile_vdb.extend_from_slice(&999_999u32.to_le_bytes()); // huge grid count
    assert!(crate::vdb::load(&dir.join("bad.vdb"), &hostile_vdb, None, None).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
