//! Piping (F3D `03-OPTIONS.md`): `igv -` reads a model from stdin, `--output=-` writes the PNG to stdout.
//!
//! The converter loads from a path, so a model read from stdin is spooled to a temporary file whose extension
//! tells the loader the format. The extension comes from `--force-reader` (a format name or extension) or, without
//! it, from the converter's content sniffing (`iron_formats::detect` on the first bytes). The temporary file is
//! deleted when the guard is dropped.

use iron_formats::Format;
use iron_formats::format::SNIFF_BYTES;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// The file name extension to give streamed `bytes`: `hint` (`--force-reader`) wins over content sniffing.
pub fn extension_for(bytes: &[u8], hint: Option<&str>) -> Result<String, String> {
    if let Some(h) = hint.map(str::trim).filter(|h| !h.is_empty()) {
        let h = h.trim_start_matches('.');
        if let Some(f) = Format::from_name(h) {
            return Ok(f.extension().to_string());
        }
        if !Format::candidates_for_extension(&h.to_ascii_lowercase()).is_empty() {
            return Ok(h.to_ascii_lowercase());
        }
        if let Some(ext) = igv_load::img::extension_for_hint(h).or_else(|| igv_load::volume_extension_for_hint(h)) {
            return Ok(ext.to_string());
        }
        return Err(format!("--force-reader: unknown reader '{h}' (see --list-formats)"));
    }
    let head = &bytes[..bytes.len().min(SNIFF_BYTES)];
    // Native IFC shares STEP's `ISO-10303-21;` magic and SLPK uses ZIP; check them before `iron_formats::detect`.
    if let Some(ext @ ("ifc" | "slpk")) = igv_load::sniff_volume_extension(bytes) {
        return Ok(ext.to_string());
    }
    match iron_formats::detect(head, None) {
        Ok(d) => Ok(d.format.extension().to_string()),
        Err(e) => {
            if let Some(ext) = igv_load::img::sniff_extension(bytes).or_else(|| igv_load::sniff_volume_extension(bytes))
            {
                return Ok(ext.to_string());
            }
            Err(format!("cannot tell the format of the data on stdin ({e}); give --force-reader=<format>"))
        }
    }
}

/// A model streamed from stdin, spooled to disk. Dropping it removes the file.
pub struct StdinModel {
    pub path: PathBuf,
}

impl Drop for StdinModel {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Spool `bytes` to a temporary file named for its format.
pub fn spool(bytes: &[u8], hint: Option<&str>, dir: &Path) -> Result<StdinModel, String> {
    if bytes.is_empty() {
        return Err("nothing to read on stdin".into());
    }
    let ext = extension_for(bytes, hint)?;
    let path = dir.join(format!("igv-stdin-{}.{ext}", std::process::id()));
    std::fs::write(&path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(StdinModel { path })
}

/// Read all of stdin (blocks until EOF) and spool it.
pub fn read_stdin_model(hint: Option<&str>) -> Result<StdinModel, String> {
    let mut bytes = Vec::new();
    std::io::stdin().lock().read_to_end(&mut bytes).map_err(|e| format!("cannot read stdin: {e}"))?;
    spool(&bytes, hint, &std::env::temp_dir())
}

/// Write `png` to stdout.
pub fn write_stdout(png: &[u8]) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    out.write_all(png).and_then(|()| out.flush()).map_err(|e| format!("cannot write to stdout: {e}"))
}

/// Replace a `-` input with the spooled stdin model, then load the configuration for the inputs.
pub fn prepare(cli: &mut crate::Cli) -> Result<(crate::config::Applied, Option<StdinModel>), String> {
    let mut guard = None;
    if cli.files.iter().filter(|f| f.as_os_str() == "-").count() > 1 {
        return Err("`-` (stdin) can only be given once".into());
    }
    if let Some(i) = cli.files.iter().position(|f| f.as_os_str() == "-") {
        let model = read_stdin_model(cli.force_reader.as_deref())?;
        cli.files[i] = model.path.clone();
        guard = Some(model);
    }
    let applied = crate::config::load_and_apply(cli)?;
    Ok((applied, guard))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASCII_STL: &[u8] = b"solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n";

    #[test]
    fn hint_names_and_extensions() {
        assert_eq!(extension_for(b"x", Some("glb")).unwrap(), "glb");
        assert_eq!(extension_for(b"x", Some(".OBJ")).unwrap(), "obj");
        assert_eq!(extension_for(b"x", Some("step")).unwrap(), "step");
        assert_eq!(extension_for(b"x", Some("png")).unwrap(), "png");
        assert_eq!(extension_for(b"x", Some("exr")).unwrap(), "exr");
        assert_eq!(extension_for(b"x", Some("vti")).unwrap(), "vti");
        assert_eq!(extension_for(b"x", Some("mhd")).unwrap(), "mhd");
        assert_eq!(extension_for(b"x", Some("mha")).unwrap(), "mha");
        assert_eq!(extension_for(b"x", Some("nrrd")).unwrap(), "nrrd");
        assert_eq!(extension_for(b"x", Some("metaimage")).unwrap(), "mhd");
        assert_eq!(extension_for(b"x", Some("vtr")).unwrap(), "vtr");
        assert_eq!(extension_for(b"x", Some("vts")).unwrap(), "vts");
        assert_eq!(extension_for(b"x", Some("dcm")).unwrap(), "dcm");
        assert_eq!(extension_for(b"x", Some("mdl")).unwrap(), "mdl");
        assert_eq!(extension_for(b"x", Some("pts")).unwrap(), "pts");
        assert_eq!(extension_for(b"x", Some("ptx")).unwrap(), "ptx");
        assert_eq!(extension_for(b"x", Some("las")).unwrap(), "las");
        assert_eq!(extension_for(b"x", Some("bpf")).unwrap(), "bpf");
        assert_eq!(extension_for(b"x", Some("bin")).unwrap(), "bin");
        assert_eq!(extension_for(b"x", Some("csd")).unwrap(), "csd");
        assert_eq!(extension_for(b"x", Some("qi")).unwrap(), "qi");
        assert_eq!(extension_for(b"x", Some("sbet")).unwrap(), "sbet");
        assert_eq!(extension_for(b"x", Some("gml")).unwrap(), "gml");
        assert_eq!(extension_for(b"x", Some("wrl")).unwrap(), "wrl");
        assert_eq!(extension_for(b"x", Some("x")).unwrap(), "x");
        assert_eq!(extension_for(b"x", Some("nc")).unwrap(), "nc");
        assert_eq!(extension_for(b"x", Some("ex2")).unwrap(), "ex2");
        assert_eq!(extension_for(b"x", Some("exo")).unwrap(), "ex2");
        assert_eq!(extension_for(b"x", Some("ifc")).unwrap(), "ifc");
        assert_eq!(extension_for(b"x", Some("abc")).unwrap(), "abc");
        assert_eq!(extension_for(b"x", Some("slpk")).unwrap(), "slpk");
        assert_eq!(extension_for(b"x", Some("vtkhdf")).unwrap(), "vtkhdf");
        assert_eq!(extension_for(b"x", Some("vdb")).unwrap(), "vdb");
        assert!(extension_for(b"x", Some("nonsense")).is_err());
    }

    #[test]
    fn sniffing_without_a_hint() {
        let ext = extension_for(ASCII_STL, None).unwrap();
        assert_eq!(ext, "stl");
        let glb = b"glTF\x02\x00\x00\x00\x14\x00\x00\x00\x00\x00\x00\x00JSON\x00\x00\x00\x00";
        assert_eq!(extension_for(glb, None).unwrap(), "glb");
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00";
        assert_eq!(extension_for(png, None).unwrap(), "png");
        assert_eq!(extension_for(b"NRRD0004\ntype: uchar\n", None).unwrap(), "nrrd");
        assert_eq!(
            extension_for(b"<VTKFile type=\"ImageData\" version=\"0.1\"><ImageData/></VTKFile>", None).unwrap(),
            "vti"
        );
        assert_eq!(
            extension_for(b"ObjectType = Image\nNDims = 3\nDimSize = 2 2 2\nElementDataFile = LOCAL\n", None).unwrap(),
            "mha"
        );
        assert_eq!(
            extension_for(b"<VTKFile type=\"RectilinearGrid\"><RectilinearGrid/></VTKFile>", None).unwrap(),
            "vtr"
        );
        assert_eq!(
            extension_for(b"<VTKFile type=\"StructuredGrid\"><StructuredGrid/></VTKFile>", None).unwrap(),
            "vts"
        );
        let mut dcm = vec![0u8; 132];
        dcm[128..132].copy_from_slice(b"DICM");
        assert_eq!(extension_for(&dcm, None).unwrap(), "dcm");
        assert_eq!(extension_for(b"IDPO\x06\x00\x00\x00", None).unwrap(), "mdl");
        let mut las = vec![0u8; 227];
        las[0..4].copy_from_slice(b"LASF");
        assert_eq!(extension_for(&las, None).unwrap(), "las");
        let mut bpf = vec![0u8; 176];
        bpf[0..4].copy_from_slice(b"BPF!");
        assert_eq!(extension_for(&bpf, None).unwrap(), "bpf");
        assert_eq!(extension_for(b"#VRML V2.0 utf8\nGroup {}", None).unwrap(), "wrl");
        assert_eq!(extension_for(b"xof 0303txt 0032\nFrame {}", None).unwrap(), "x");
        assert_eq!(extension_for(b"<?xml version=\"1.0\"?><CityModel/>", None).unwrap(), "gml");
        assert_eq!(extension_for(b"CDF\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00", None).unwrap(), "nc");
        assert_eq!(extension_for(b"Ogawa\xff\x00\x01\x10\x00\x00\x00\x00\x00\x00\x00", None).unwrap(), "abc");
        assert_eq!(extension_for(b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n", None).unwrap(), "ifc");
        let mut h5 = b"\x89HDF\r\n\x1a\n".to_vec();
        h5.resize(48, 0);
        assert_eq!(extension_for(&h5, None).unwrap(), "vtkhdf");
        let mut vdb = b" BDV\x00\x00\x00\x00".to_vec();
        vdb.resize(64, 0);
        assert_eq!(extension_for(&vdb, None).unwrap(), "vdb");
        assert_eq!(extension_for(b"PK\x03\x04............................3dSceneLayer.json", None).unwrap(), "slpk");
        // A hint overrides the content.
        assert_eq!(extension_for(ASCII_STL, Some("obj")).unwrap(), "obj");
    }

    #[test]
    fn spooled_file_is_named_for_the_format_and_removed_on_drop() {
        let dir = std::env::temp_dir();
        let path = {
            let m = spool(ASCII_STL, None, &dir).unwrap();
            assert!(m.path.extension().is_some_and(|e| e == "stl"));
            assert_eq!(std::fs::read(&m.path).unwrap(), ASCII_STL);
            m.path.clone()
        };
        assert!(!path.exists());
        assert!(spool(b"", None, &dir).is_err());
    }
}
