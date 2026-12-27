//! `igv-load`: turns any file IronGeometryConverter can read into an [`igv_scene::Scene`].
//!
//! Geometry is stored relative to a per-mesh `f64` origin (the bounding-box centre) so large CAD/geo
//! coordinates keep their precision. Coordinate axes are never rotated; the document's up axis is
//! exposed as `scene.metadata["up"]` (`"+z"`, `"-y"`, ...).

mod alembic;
mod capture;
mod citygml;
mod dicom;
mod directx;
#[cfg(feature = "draco")]
mod drc;
#[cfg(feature = "e57")]
mod e57;
mod exodus;
mod fluidx3d;
#[cfg(feature = "draco")]
mod gltf_draco;
mod gltf_extra;
mod ifc;
pub mod img;
mod ingp;
mod lidar_bin;
mod material;
mod mdl;
mod mesh;
mod metaimage;
mod netcdf;
mod nrrd;
mod physicality;
mod ply;
mod pointcloud;
#[cfg(feature = "ros")]
mod ros;
mod slpk;
mod sog_write;
mod splat_formats;
mod splat_lod;
mod splats;
#[cfg(feature = "ros")]
mod sqlite;
mod stl;
mod urdf;
mod vdb;
mod vol_common;
mod vrml;
mod vti;
mod vtk;
mod vtkhdf;
mod vtm;
mod webp_write;
mod weld;
mod xbf;

pub use sog_write::{is_chunked, write_sog};

use glam::DMat4;
use igc_core::Vec3;
use igc_core::{IronError, LengthUnit};
use igc_formats::gltf::{EmbeddedImage, GltfImporter};
use igc_formats::usdc::UsdBinaryImporter;
use igc_formats::vtk::VtkImporter;
use igc_formats::{Format, ImportContext, Registry};
use igc_geom::brep::Curve;
use igc_geom::{Brep, Document, GeometryRef, TessellationOptions};
use igv_scene::{
    AnimationSupport, FormatInfo, Geometry, Instance, LoadError, Loader, MeshData, ScalarArray, ScalarLocation, Scene,
    animation_support_for_extension,
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

const SURFACE_SAMPLES: usize = 24;
const CURVE_SAMPLES: usize = 64;

/// Canonical extension for a `--force-reader` hint naming an `igv-load` native volume, medical, Quake MDL, or point
/// cloud reader (`.vti`, `.vtr`, `.vts`, `.vtm`, `.mhd`, `.mha`, `.nrrd`, `.nhdr`, `.dcm`, `.mdl`, `.pts`, `.ptx`, `.las`).
pub fn volume_extension_for_hint(hint: &str) -> Option<&'static str> {
    if vti::is_vti_hint(hint) {
        return Some("vti");
    }
    if vti::is_vtr_hint(hint) {
        return Some("vtr");
    }
    if vti::is_vts_hint(hint) {
        return Some("vts");
    }
    if metaimage::is_metaimage_hint(hint) {
        let h = hint.trim().trim_start_matches('.');
        return Some(if h.eq_ignore_ascii_case("mha") { "mha" } else { "mhd" });
    }
    if nrrd::is_nrrd_hint(hint) {
        let h = hint.trim().trim_start_matches('.');
        return Some(if h.eq_ignore_ascii_case("nhdr") { "nhdr" } else { "nrrd" });
    }
    if dicom::is_dicom_hint(hint) {
        return Some("dcm");
    }
    if mdl::is_mdl_hint(hint) {
        return Some("mdl");
    }
    if pointcloud::is_pts_hint(hint) {
        return Some("pts");
    }
    if pointcloud::is_ptx_hint(hint) {
        return Some("ptx");
    }
    if pointcloud::is_las_hint(hint) {
        return Some("las");
    }
    if is_drc_hint(hint) {
        return Some("drc");
    }
    for ext in ["urdf", "ksplat", "sog", "ingp", "e57", "mcap", "db3", "bag"] {
        if hint.trim().trim_start_matches('.').eq_ignore_ascii_case(ext) {
            return Some(ext);
        }
    }
    if lidar_bin::is_bpf_hint(hint) {
        return Some("bpf");
    }
    if lidar_bin::is_terrascan_bin_hint(hint) {
        return Some("bin");
    }
    if lidar_bin::is_csd_hint(hint) {
        return Some("csd");
    }
    if lidar_bin::is_qi_hint(hint) {
        return Some("qi");
    }
    if lidar_bin::is_sbet_hint(hint) {
        return Some("sbet");
    }
    if citygml::is_citygml_hint(hint) {
        return Some("gml");
    }
    if vrml::is_vrml_hint(hint) {
        return Some("wrl");
    }
    if directx::is_directx_hint(hint) {
        return Some("x");
    }
    if netcdf::is_netcdf_hint(hint) {
        return Some("nc");
    }
    if exodus::is_exodus_hint(hint) {
        return Some("ex2");
    }
    if ifc::is_ifc_hint(hint) {
        return Some("ifc");
    }
    if xbf::is_xbf_hint(hint) {
        return Some("xbf");
    }
    if alembic::is_alembic_hint(hint) {
        return Some("abc");
    }
    if slpk::is_slpk_hint(hint) {
        return Some("slpk");
    }
    if vtkhdf::is_vtkhdf_hint(hint) {
        return Some("vtkhdf");
    }
    if vdb::is_vdb_hint(hint) {
        return Some("vdb");
    }
    if hint.trim().trim_start_matches('.').eq_ignore_ascii_case("vtm") {
        return Some("vtm");
    }
    None
}

/// Sniff a native `igv-load` format from leading bytes for stdin piping (`igv -`).
pub fn sniff_volume_extension(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"NRRD") {
        return Some("nrrd");
    }
    if dicom::looks_like_dicom(bytes) {
        return Some("dcm");
    }
    if mdl::looks_like_mdl(bytes) {
        return Some("mdl");
    }
    if pointcloud::looks_like_las(bytes) {
        return Some("las");
    }
    #[cfg(feature = "ros")]
    if ros::looks_like_ros(bytes) {
        return Some("mcap");
    }
    if bytes.starts_with(b"ASTM-E57") {
        return Some("e57");
    }
    if bytes.starts_with(b"DRACO") {
        return Some("drc");
    }
    if lidar_bin::looks_like_bpf(bytes) {
        return Some("bpf");
    }
    if lidar_bin::looks_like_csd(bytes) {
        return Some("csd");
    }
    if lidar_bin::looks_like_terrascan_bin(bytes) {
        return Some("bin");
    }
    if vrml::looks_like_vrml(bytes) {
        return Some("wrl");
    }
    if directx::looks_like_directx(bytes) {
        return Some("x");
    }
    if citygml::looks_like_citygml(bytes) {
        return Some("gml");
    }
    if netcdf::looks_like_nc3(bytes) {
        return Some("nc");
    }
    if alembic::looks_like_alembic_ogawa(bytes) {
        return Some("abc");
    }
    if ifc::looks_like_ifc(bytes) {
        return Some("ifc");
    }
    if xbf::looks_like_xbf(bytes) {
        return Some("xbf");
    }
    if slpk::looks_like_slpk(bytes) {
        return Some("slpk");
    }
    if vtkhdf::looks_like_hdf5(bytes) {
        return Some("vtkhdf");
    }
    if vdb::looks_like_vdb(bytes) {
        return Some("vdb");
    }
    // Use lossy UTF-8 so inline binary `<AppendedData>` (VTK XML) or `LOCAL` binary payloads (MHA) after a short ASCII
    // header do not prevent sniffing.
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(2048)]);
    if head.contains("<VTKFile") {
        if head.contains("ImageData") {
            return Some("vti");
        }
        if head.contains("RectilinearGrid") {
            return Some("vtr");
        }
        if head.contains("StructuredGrid") {
            return Some("vts");
        }
    }
    let lower = head.to_ascii_lowercase();
    if lower.contains("objecttype") && lower.contains("dimsize") && lower.contains("elementdatafile") {
        return Some("mha");
    }
    None
}

/// Parsed per-reader options (`set_reader_option` / `-D Reader.option=value`) applied during load.
#[derive(Debug, Clone)]
pub(crate) struct LoadParams {
    pub tess: TessellationOptions,
    pub read_wire: bool,
    pub surface_samples: usize,
    pub curve_samples: usize,
    pub stl_weld: bool,
    pub skip_soup_weld: bool,
    pub quake_mdl_skin_index: usize,
    pub vdb_downsampling_factor: Option<f64>,
}

impl Default for LoadParams {
    fn default() -> Self {
        Self {
            tess: TessellationOptions::default(),
            read_wire: true,
            surface_samples: SURFACE_SAMPLES,
            curve_samples: CURVE_SAMPLES,
            stl_weld: true,
            skip_soup_weld: false,
            quake_mdl_skin_index: 0,
            vdb_downsampling_factor: None,
        }
    }
}

impl LoadParams {
    pub(crate) fn from_map(opts: &BTreeMap<String, String>) -> Self {
        let mut out = Self::default();
        if opts.is_empty() {
            return out;
        }
        let get = |needle: &str| -> Option<&str> {
            opts.iter().find(|(k, _)| k.eq_ignore_ascii_case(needle)).map(|(_, v)| v.trim())
        };
        // F3D names the OCCT plugin's options per reader (`STEP.linear_deflection`, `XBF.read_wire`, ...) as well as
        // `OCCT.*`; igv tessellates every OCCT format the same way, so any of them sets the shared value.
        let get_occt = |opt: &str| -> Option<&str> {
            ["OCCT", "STEP", "IGES", "BREP", "XBF"].iter().find_map(|r| get(&format!("{r}.{opt}")))
        };
        let parse_bool = |s: &str| -> Option<bool> {
            match s.to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" => Some(true),
                "false" | "0" | "no" | "off" => Some(false),
                _ => None,
            }
        };
        let relative = get_occt("relative_deflection").and_then(parse_bool).unwrap_or(false);
        if let Some(ld) =
            get_occt("linear_deflection").and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0)
        {
            if relative {
                out.tess.chord_tolerance = ld.clamp(1e-6, 1.0);
                out.tess.absolute_chord = None;
            } else {
                out.tess.absolute_chord = Some(ld);
            }
        }
        if let Some(ad) =
            get_occt("angular_deflection").and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0)
        {
            out.tess.angle_tolerance = ad.clamp(0.01, std::f64::consts::PI);
        }
        if let Some(rw) = get_occt("read_wire").and_then(parse_bool) {
            out.read_wire = rw;
        }
        if let Some(ss) = get("IGV.surface_samples").and_then(|s| s.parse::<usize>().ok()) {
            out.surface_samples = ss.clamp(4, 256);
        }
        if let Some(cs) = get("IGV.curve_samples").and_then(|s| s.parse::<usize>().ok()) {
            out.curve_samples = cs.clamp(4, 512);
        }
        if let Some(w) = get("STL.weld").and_then(parse_bool) {
            out.stl_weld = w;
        }
        if let Some(si) = get("QuakeMDL.skin_index").and_then(|s| s.parse::<usize>().ok()) {
            out.quake_mdl_skin_index = si;
        }
        if let Some(ds) =
            get("VDB.downsampling_factor").and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0)
        {
            out.vdb_downsampling_factor = Some(ds);
        }
        out
    }
}
const KNOWN_EXTENSIONS: &[&str] = &[
    "stl", "obj", "ply", "off", "gltf", "glb", "xyz", "pts", "asc", "pcd", "dxf", "step", "stp", "p21", "usda", "usd",
    "usdc", "usdz", "igx", "splat", "spz", "3mf", "dae", "3ds", "fbx", "vtk", "vtp", "vtu", "igs", "iges", "xbf",
    "sat", "sab", "smt", "smb", "brep", "brp", "fcstd", "pvz", "3dm",
];

/// Loader backed by IronGeometryConverter's full format registry.
pub struct ConverterLoader {
    registry: Registry,
}

impl Default for ConverterLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl ConverterLoader {
    pub fn new() -> Self {
        Self { registry: Registry::with_builtins() }
    }

    fn resolve_forced_format(hint: &str, head: &[u8]) -> Result<Format, LoadError> {
        let h = hint.trim().trim_start_matches('.');
        if let Some(f) = Format::from_name(h) {
            return Ok(f);
        }
        let ext = h.to_ascii_lowercase();
        let candidates = Format::candidates_for_extension(&ext);
        if candidates.is_empty() {
            return Err(LoadError::UnsupportedFormat(format!("--force-reader: unknown reader '{h}'")));
        }
        if candidates.len() == 1 {
            return Ok(candidates[0]);
        }
        let synthetic = format!("forced.{ext}");
        if let Ok(det) = igc_formats::detect(head, Some(Path::new(&synthetic)))
            && candidates.contains(&det.format)
        {
            return Ok(det.format);
        }
        Ok(candidates[0])
    }

    fn load_inner(
        &self,
        path: &Path,
        forced: Option<&str>,
        reader_options: &BTreeMap<String, String>,
    ) -> Result<Scene, LoadError> {
        let params = LoadParams::from_map(reader_options);
        let forced = forced.map(str::trim).filter(|s| !s.is_empty());
        let meta = std::fs::metadata(path).map_err(|e| map_io(&e, path))?;
        if meta.is_dir() {
            return Err(LoadError::Io(format!("{} is a directory", path.display())));
        }
        if forced.is_some_and(|h| h.trim_start_matches('.').eq_ignore_ascii_case("vtm"))
            || (forced.is_none() && vtm::is_manifest(path))
        {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return vtm::load(self, path, &bytes);
        }
        if ingp::wants(path, forced) {
            return ingp::load(path);
        }
        if let Some(result) = splat_formats::try_load(path, forced) {
            return result;
        }
        if forced.is_some_and(urdf::is_urdf_hint) || (forced.is_none() && urdf::is_urdf_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return urdf::load(path, &bytes, &|p| self.load_inner(p, None, &BTreeMap::new()));
        }
        if let Some(kind) = forced.map_or_else(|| capture::detect(path), capture::kind_for_hint) {
            return capture::load(path, kind, &|p| self.load_inner(p, None, &BTreeMap::new()));
        }
        if forced.is_some_and(vti::is_vtk_xml_grid_hint) || (forced.is_none() && vti::is_vtk_xml_grid_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return vti::load(path, &bytes, forced);
        }
        if forced.is_some_and(metaimage::is_metaimage_hint) || (forced.is_none() && metaimage::is_metaimage_path(path))
        {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return metaimage::load(path, &bytes, forced);
        }
        if forced.is_some_and(nrrd::is_nrrd_hint) || (forced.is_none() && nrrd::is_nrrd_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return nrrd::load(path, &bytes, forced);
        }
        if forced.is_some_and(dicom::is_dicom_hint) || (forced.is_none() && dicom::is_dicom_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return dicom::load(path, &bytes, forced);
        }
        if forced.is_some_and(mdl::is_mdl_hint) || (forced.is_none() && mdl::is_mdl_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return mdl::load(path, &bytes, forced, params.quake_mdl_skin_index);
        }
        if forced.is_some_and(pointcloud::is_pts_hint) || (forced.is_none() && pointcloud::is_pts_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return pointcloud::load_pts(path, &bytes, forced);
        }
        if forced.is_some_and(pointcloud::is_ptx_hint) || (forced.is_none() && pointcloud::is_ptx_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return pointcloud::load_ptx(path, &bytes, forced);
        }
        if forced.is_some_and(pointcloud::is_las_hint) || (forced.is_none() && pointcloud::is_las_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return pointcloud::load_las(path, &bytes, forced);
        }
        if forced.is_some_and(is_e57_hint) || (forced.is_none() && is_e57_path(path)) {
            #[cfg(feature = "e57")]
            {
                let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
                return e57::load(path, &bytes, forced);
            }
            #[cfg(not(feature = "e57"))]
            return Err(LoadError::UnsupportedFormat(format!(
                "{}: E57 needs igv built with the `e57` feature",
                path.display()
            )));
        }
        if forced.map_or_else(|| is_ros_path(path), is_ros_hint) {
            #[cfg(feature = "ros")]
            return ros::load(path, &|p| self.load_inner(p, None, &BTreeMap::new()));
            #[cfg(not(feature = "ros"))]
            return Err(LoadError::UnsupportedFormat(format!(
                "{}: ROS recordings need igv built with the `ros` feature",
                path.display()
            )));
        }
        if forced.is_some_and(is_drc_hint) || (forced.is_none() && is_drc_path(path)) {
            #[cfg(feature = "draco")]
            {
                let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
                return drc::load(path, &bytes, forced);
            }
            #[cfg(not(feature = "draco"))]
            return Err(LoadError::UnsupportedFormat(format!(
                "{}: Draco (.drc) needs igv built with the `draco` feature",
                path.display()
            )));
        }
        if forced.is_some_and(lidar_bin::is_bpf_hint) || (forced.is_none() && lidar_bin::is_bpf_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return lidar_bin::load_bpf(path, &bytes, forced);
        }
        if forced.is_some_and(lidar_bin::is_terrascan_bin_hint) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return lidar_bin::load_terrascan_bin(path, &bytes, forced);
        }
        if forced.is_none() && lidar_bin::is_terrascan_bin_path(path) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            if lidar_bin::looks_like_terrascan_bin(&bytes) {
                return lidar_bin::load_terrascan_bin(path, &bytes, None);
            }
        }
        if forced.is_some_and(lidar_bin::is_csd_hint) || (forced.is_none() && lidar_bin::is_csd_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return lidar_bin::load_csd(path, &bytes, forced);
        }
        if forced.is_some_and(lidar_bin::is_qi_hint) || (forced.is_none() && lidar_bin::is_qi_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return lidar_bin::load_qi(path, &bytes, forced);
        }
        if forced.is_some_and(lidar_bin::is_sbet_hint) || (forced.is_none() && lidar_bin::is_sbet_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return lidar_bin::load_sbet(path, &bytes, forced);
        }
        if forced.is_some_and(citygml::is_citygml_hint) || (forced.is_none() && citygml::is_citygml_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return citygml::load(path, &bytes, forced);
        }
        if forced.is_some_and(vrml::is_vrml_hint) || (forced.is_none() && vrml::is_vrml_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return vrml::load(path, &bytes, forced);
        }
        if forced.is_some_and(directx::is_directx_hint) || (forced.is_none() && directx::is_directx_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return directx::load(path, &bytes, forced);
        }
        if forced.is_some_and(netcdf::is_netcdf_hint) || (forced.is_none() && netcdf::is_netcdf_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return netcdf::load(path, &bytes, forced);
        }
        if forced.is_some_and(exodus::is_exodus_hint) || (forced.is_none() && exodus::is_exodus_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return exodus::load(path, &bytes, forced);
        }
        if forced.is_some_and(ifc::is_ifc_hint) || (forced.is_none() && ifc::is_ifc_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return ifc::load(path, &bytes, forced);
        }
        if forced.is_some_and(xbf::is_xbf_hint) || (forced.is_none() && xbf::is_xbf_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return xbf::load(&bytes, path, &params);
        }
        if forced.is_some_and(alembic::is_alembic_hint) || (forced.is_none() && alembic::is_alembic_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return alembic::load(path, &bytes, forced);
        }
        if forced.is_some_and(slpk::is_slpk_hint) || (forced.is_none() && slpk::is_slpk_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return slpk::load(path, &bytes, forced);
        }
        if forced.is_some_and(vtkhdf::is_vtkhdf_hint) || (forced.is_none() && vtkhdf::is_vtkhdf_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return vtkhdf::load(path, &bytes, forced);
        }
        if forced.is_some_and(vdb::is_vdb_hint) || (forced.is_none() && vdb::is_vdb_path(path)) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return vdb::load(path, &bytes, forced, params.vdb_downsampling_factor);
        }
        if let Some(hint) = forced {
            if let Some((fmt_name, fmt)) = img::format_for_hint(hint) {
                let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
                return img::load(path, &bytes, fmt_name, fmt, Some(hint));
            }
        } else if let Some((fmt_name, fmt)) = img::format_for_path(path) {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            return img::load(path, &bytes, fmt_name, fmt, None);
        }
        if forced.is_none()
            && params.stl_weld
            && let Some(scene) = load_binary_stl(path)
        {
            return Ok(scene);
        }
        let (format, provenance_line, bytes) = if let Some(hint) = forced {
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            let head = &bytes[..bytes.len().min(igc_formats::format::SNIFF_BYTES)];
            let format = Self::resolve_forced_format(hint, head)?;
            if let Some(e) = native_cad_unavailable(format) {
                return Err(e);
            }
            let line = format!("loaded {} as {} (forced by --force-reader={hint})", path.display(), format.name());
            (format, line, bytes)
        } else {
            let detection = igc_formats::detect_path(path).map_err(|e| map_error(e, path))?;
            if let Some(e) = native_cad_unavailable(detection.format) {
                return Err(e);
            }
            let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
            let line = format!(
                "loaded {} as {} (confidence {:?}: {})",
                path.display(),
                detection.format.name(),
                detection.confidence,
                detection.reason
            );
            (detection.format, line, bytes)
        };
        // Gaussian splats in glTF go straight into the scene; what is left of the file is read as usual.
        let mut gltf_splats = Vec::new();
        let (format, bytes) = if matches!(format, Format::Gltf | Format::Glb) {
            let base = path.parent().unwrap_or_else(|| Path::new("."));
            match splat_formats::from_gltf(format, &bytes, base) {
                Ok(None) => (format, bytes),
                Ok(Some(found)) => {
                    gltf_splats = found.placed;
                    let Some(rest) = found.rest else {
                        let mut scene = Scene::new(path.file_stem().and_then(|s| s.to_str()).unwrap_or("splats"));
                        scene.metadata.insert("format".into(), format.name().into());
                        scene.provenance.push(provenance_line);
                        splat_formats::add_to(&mut scene, gltf_splats);
                        return Ok(scene);
                    };
                    (format, rest)
                }
                Err(e) => return Err(LoadError::Parse(format!("{}: {e}", path.display()))),
            }
        } else {
            (format, bytes)
        };
        // Draco-compressed glTF primitives are decoded here, into a plain GLB the converter reads as usual.
        #[cfg(feature = "draco")]
        let (format, bytes, draco_note) = if matches!(format, Format::Gltf | Format::Glb) {
            let base = path.parent().unwrap_or_else(|| Path::new("."));
            match gltf_draco::rewrite(format, &bytes, base) {
                Ok(Some((glb, n))) => (Format::Glb, glb, Some(format!("decoded {n} Draco-compressed primitive(s)"))),
                Ok(None) => (format, bytes, None),
                Err(e) => return Err(LoadError::Parse(format!("{}: {e}", path.display()))),
            }
        } else {
            (format, bytes, None)
        };
        #[cfg(not(feature = "draco"))]
        let draco_note: Option<String> = None;
        if (forced.is_none() || format == Format::VtkLegacy)
            && let Some(result) = fluidx3d::load(&bytes, path)
        {
            return result.map_err(|reason| LoadError::Parse(format!("{}: {reason}", path.display())));
        }
        let context = ImportContext::for_path(path);
        // Large plain PLY files: the converter reads a small stand-in, and the real values go into its scene below.
        let plain = if format == Format::PlyBinary { ply::Ply::parse(&bytes) } else { None };
        let stand_in = plain.as_ref().map(ply::Ply::stand_in);
        // glTF/GLB images stored inside the file come back beside the document, still encoded.
        let mut vtk_data = (None, None);
        let (doc, images) = match format {
            Format::Gltf | Format::Glb => GltfImporter { binary: format == Format::Glb }
                .read_with_images(&bytes, &context)
                .map_err(|e| map_error(e, path))?,
            // USDZ package members come back as `embedded:<i>` images, as glTF's do.
            Format::UsdBinary => {
                let (doc, images) =
                    UsdBinaryImporter.read_with_images(&bytes, &context).map_err(|e| map_error(e, path))?;
                (doc, images.into_iter().map(Some).collect())
            }
            Format::VtkLegacy | Format::VtkUnstructured | Format::VtkPolyData => {
                let importer = match format {
                    Format::VtkLegacy => VtkImporter::legacy(),
                    Format::VtkPolyData => VtkImporter::poly_data(),
                    _ => VtkImporter::unstructured(),
                };
                let (mut doc, geometry) = importer
                    .read_with_grid(&bytes, &context, |grid| vtk::geometry(grid, context.object_name()))
                    .map_err(|e| map_error(e, path))?;
                // `read_as` records this line for every other format; keep it for all three VTK flavours.
                doc.record("import", format!("read {} bytes of {}", bytes.len(), format.name()));
                let (volume, lines, skipped) = geometry;
                if skipped > 0 {
                    doc.record(
                        "import_vtk_volume_skipped",
                        format!("{skipped} 3D cells of unsupported types are not in the volume (slices, probes and iso-surfaces have gaps there)"),
                    );
                }
                vtk_data = (volume, lines);
                (doc, Vec::new())
            }
            format => {
                let bytes = stand_in.as_ref().unwrap_or(&bytes);
                (self.registry.read_as(format, bytes, &context).map_err(|e| map_error(e, path))?, Vec::new())
            }
        };
        let phys = physicality::extract(format, &bytes);
        let base = path.parent().map(Path::to_path_buf).unwrap_or_default();
        let mut params = params;
        if gltf_extra::has_deformers(format, &bytes) {
            params.skip_soup_weld = true;
        }
        let (mut scene, doc_nodes, mesh_remaps) =
            convert_document_with_images_and_params(doc, &base, path, &images, &params);
        gltf_extra::attach(format, &bytes, &base, &doc_nodes, &mesh_remaps, &mut scene);
        if let (Some(plain), Some(stand_in)) = (plain, stand_in)
            && !plain.fill(&mut scene, bytes.len(), stand_in.len())
        {
            return Err(LoadError::Parse(format!("{}: unexpected PLY layout", path.display())));
        }
        drop(bytes);
        let (volume, lines) = vtk_data;
        if let Some(volume) = volume {
            scene.add_volume(volume);
        }
        if let Some(lines) = lines {
            lines.add_to(&mut scene);
        }
        phys.apply(&mut scene);
        if matches!(format, Format::Step | Format::Iges | Format::OcctBrep) {
            add_occt_face_colors(&mut scene);
        }
        if format == Format::Dxf {
            apply_dxf_default_material(&mut scene);
        }
        // These readers keep texture V as authored (bottom-up, as OBJ does; USD `st` too); textures are sampled top-down, as glTF's are.
        if matches!(
            format,
            Format::Obj | Format::Collada | Format::ThreeDs | Format::Fbx | Format::Usda | Format::UsdBinary
        ) {
            flip_uv_v(&mut scene);
        }
        // The grey of a surface without a material is for formats that have none. glTF defines its default as white, and
        // F3D's CAD settings colour uncoloured faces white.
        if matches!(format, Format::Gltf | Format::Glb | Format::Step | Format::Iges | Format::OcctBrep) {
            whiten_unassigned(&mut scene);
        }
        // F3D draws USD double-sided whatever the stage's `doubleSided` says; a culled one-sided prim would vanish.
        if matches!(format, Format::Usda | Format::UsdBinary) {
            for m in &mut scene.materials {
                m.double_sided = true;
            }
        }
        if !reader_options.is_empty() {
            let pairs: Vec<String> = reader_options.iter().map(|(k, v)| format!("{k}={v}")).collect();
            scene.provenance.push(format!("reader options: {}", pairs.join(", ")));
        }
        scene.provenance.insert(0, provenance_line);
        if let Some(note) = draco_note {
            scene.provenance.insert(1, note);
        }
        scene.metadata.insert("format".into(), format.name().into());
        splat_formats::add_to(&mut scene, gltf_splats);
        scene.touch();
        Ok(scene)
    }
}

impl Loader for ConverterLoader {
    fn load(&self, path: &Path) -> Result<Scene, LoadError> {
        self.load_with_options(path, None, &BTreeMap::new())
    }

    fn load_with_format(&self, path: &Path, format: Option<&str>) -> Result<Scene, LoadError> {
        self.load_with_options(path, format, &BTreeMap::new())
    }

    fn load_with_options(
        &self,
        path: &Path,
        format: Option<&str>,
        reader_options: &BTreeMap<String, String>,
    ) -> Result<Scene, LoadError> {
        // The converter should return errors, but a viewer must survive a bug on hostile input.
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.load_inner(path, format, reader_options))) {
            Ok(r) => r,
            Err(p) => {
                let msg = p
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| p.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic".into());
                Err(LoadError::Parse(format!("converter panicked while reading {}: {msg}", path.display())))
            }
        }
    }

    fn formats(&self) -> Vec<FormatInfo> {
        let mut out = Vec::new();
        for f in self.registry.readable() {
            let mut extensions: Vec<String> = KNOWN_EXTENSIONS
                .iter()
                .filter(|e| Format::candidates_for_extension(e).contains(&f))
                .map(|e| (*e).to_string())
                .collect();
            if extensions.is_empty() {
                extensions.push(f.extension().to_string());
            }
            let anim_support =
                extensions.first().map_or(AnimationSupport::None, |e| animation_support_for_extension(e));
            out.push(FormatInfo {
                name: f.name().to_string(),
                extensions,
                carries: f.carries().name().to_string(),
                animation_support: anim_support,
            });
        }
        out.extend([
            FormatInfo {
                name: "VTK MultiBlock".into(),
                extensions: vec!["vtm".into()],
                carries: "Named VTK blocks, including surfaces and volumes".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "VTK ImageData".into(),
                extensions: vec!["vti".into()],
                carries: "Regular 2D/3D image volumes with point and cell arrays".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "MetaImage".into(),
                extensions: vec!["mhd".into(), "mha".into()],
                carries: "Regular 2D/3D MetaIO image volumes".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "NRRD".into(),
                extensions: vec!["nrrd".into(), "nhdr".into()],
                carries: "Regular 2D/3D raster images and volumes".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "VTK RectilinearGrid".into(),
                extensions: vec!["vtr".into()],
                carries: "Rectilinear 2D/3D structured grids and volume cells".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "VTK StructuredGrid".into(),
                extensions: vec!["vts".into()],
                carries: "Curvilinear 2D/3D structured grids and volume cells".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "DICOM".into(),
                extensions: vec!["dcm".into(), "dicom".into()],
                carries: "Medical 2D slices and multi-frame 3D volumes".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "QuakeMDL".into(),
                extensions: vec!["mdl".into()],
                carries: "Textured Quake 1 meshes with vertex frame animations".into(),
                animation_support: AnimationSupport::Single,
            },
            FormatInfo {
                name: "Point Cloud (PTS)".into(),
                extensions: vec!["pts".into()],
                carries: "ASCII point clouds with optional intensity and RGB".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "Leica Cyclone PTX".into(),
                extensions: vec!["ptx".into()],
                carries: "Registered gridded lidar scans with intensity and RGB".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "URDF".into(),
                extensions: vec!["urdf".into()],
                carries: "Robot links, joints and visual meshes; joint logs or a joint sweep as animation".into(),
                animation_support: AnimationSupport::Single,
            },
            FormatInfo {
                name: "GaussianSplats3D".into(),
                extensions: vec!["ksplat".into()],
                carries: "Gaussian splats with SH up to degree 2, compression levels 0 to 2".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "instant-ngp snapshot".into(),
                extensions: vec!["ingp".into()],
                carries: "Neural radiance field (hash grid and networks) with its training cameras".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "PlayCanvas SOG".into(),
                extensions: vec!["sog".into()],
                carries: "Gaussian splats packed into images, versions 1 to 3 (also an unpacked meta.json or a chunked lod-meta.json)".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "Trajectory".into(),
                extensions: vec!["tum".into(), "kitti".into(), "g2o".into()],
                carries: "SLAM and VIO camera paths (TUM, KITTI, EuRoC) and g2o pose graphs, played over time".into(),
                animation_support: AnimationSupport::Single,
            },
            FormatInfo {
                name: "COLMAP".into(),
                extensions: vec!["colmap".into()],
                carries: "Sparse reconstructions: points, camera poses and images (text or binary model files)".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "Velodyne scan".into(),
                extensions: vec!["velodyne".into()],
                carries: "KITTI and nuScenes lidar sweeps (.bin) with intensity and ring".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "Google Draco".into(),
                extensions: vec!["drc".into()],
                carries: "Draco-compressed triangle meshes and point clouds with normals, colours and UVs".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "LAS Lidar".into(),
                extensions: vec!["las".into(), "laz".into()],
                carries:
                    "ASPRS LAS 1.0-1.4 lidar point clouds with intensity, RGB and GPS time; LASzip-compressed .laz"
                        .into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "E57 laser scans".into(),
                extensions: vec!["e57".into()],
                carries: "Registered laser scans (ASTM E2807) with intensity and RGB".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "ROS recordings".into(),
                extensions: vec!["mcap".into(), "db3".into(), "bag".into()],
                carries: "Poses, TF, point clouds and laser scans of MCAP files, ROS 2 .db3 files and ROS 1 bags".into(),
                animation_support: AnimationSupport::Single,
            },
            FormatInfo {
                name: "Binary Point File (BPF)".into(),
                extensions: vec!["bpf".into()],
                carries: "NGA BPF lidar point clouds with custom dimensions".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "TerraScan BIN".into(),
                extensions: vec!["bin".into()],
                carries: "TerraScan binary lidar point clouds with RGB and classification".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "Optech CSD".into(),
                extensions: vec!["csd".into()],
                carries: "Optech airborne lidar corrected sensor data".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "ATM QFIT".into(),
                extensions: vec!["qi".into()],
                carries: "NASA Airborne Topographic Mapper lidar tracks".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "SBET Trajectory".into(),
                extensions: vec!["sbet".into()],
                carries: "Applanix smoothed trajectory samples with GPS time".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "CityGML".into(),
                extensions: vec!["gml".into(), "citygml".into()],
                carries: "3D city building polygons with X3D materials".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "VRML 2.0".into(),
                extensions: vec!["wrl".into(), "vrml".into()],
                carries: "VRML97 scene graphs, materials, and indexed face sets".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "DirectX .x".into(),
                extensions: vec!["x".into()],
                carries: "DirectX text meshes, frame hierarchies, skinning, and animations".into(),
                animation_support: AnimationSupport::Single,
            },
            FormatInfo {
                name: "NetCDF".into(),
                extensions: vec!["nc".into(), "cdf".into(), "ncdf".into()],
                carries: "NetCDF-3 gridded scientific volumes and scalar fields".into(),
                animation_support: AnimationSupport::Unique,
            },
            FormatInfo {
                name: "EXODUS II".into(),
                extensions: vec!["e".into(), "ex2".into(), "exo".into(), "g".into()],
                carries: "Finite-element meshes, 3D volumes, and nodal/element fields".into(),
                animation_support: AnimationSupport::Unique,
            },
            FormatInfo {
                name: "IFC".into(),
                extensions: vec!["ifc".into()],
                carries: "IFC2x3/IFC4 BIM building geometry, placements, and materials".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "Alembic".into(),
                extensions: vec!["abc".into()],
                carries: "Alembic Ogawa meshes, curves, cameras, and animations".into(),
                animation_support: AnimationSupport::Unique,
            },
            FormatInfo {
                name: "Esri SLPK".into(),
                extensions: vec!["slpk".into()],
                carries: "I3S Scene Layer Package point clouds (LEPCC XYZ & attributes)".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "VTKHDF".into(),
                extensions: vec!["vtkhdf".into()],
                carries: "HDF5 VTK PolyData, UnstructuredGrid, ImageData, AMR, and temporal Steps".into(),
                animation_support: AnimationSupport::Unique,
            },
            FormatInfo {
                name: "OpenVDB".into(),
                extensions: vec!["vdb".into()],
                carries: "Sparse 3D float/half-float volumes and PointDataGrid clouds".into(),
                animation_support: AnimationSupport::None,
            },
            FormatInfo {
                name: "FluidX3D binary VTK".into(),
                extensions: vec!["vtk".into()],
                carries: "Structured flow fields".into(),
                animation_support: AnimationSupport::None,
            },
        ]);
        out.extend(img::format_infos());
        out
    }
}

/// Stage timings on stderr when `IGV_TIMING` is set (relative to the first call in the process).
pub(crate) fn tmark(stage: &str) {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let t0 = START.get_or_init(std::time::Instant::now);
    if *ON.get_or_init(|| std::env::var_os("IGV_TIMING").is_some()) {
        let (ws, peak) = working_set_mb();
        eprintln!(
            "igv timing: load {stage} at +{:.1} ms (ws {ws:.0} MB, peak {peak:.0} MB)",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
}

/// Current and peak working set in MB (Windows only; used by the `IGV_TIMING` stage prints).
#[cfg(windows)]
pub(crate) fn working_set_mb() -> (f64, f64) {
    #[repr(C)]
    struct Pmc {
        cb: u32,
        page_faults: u32,
        peak_ws: usize,
        ws: usize,
        rest: [usize; 6],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Pmc, cb: u32) -> i32;
        fn GetCurrentProcess() -> isize;
    }
    let mut c = Pmc { cb: std::mem::size_of::<Pmc>() as u32, page_faults: 0, peak_ws: 0, ws: 0, rest: [0; 6] };
    // SAFETY: plain FFI with a correctly sized, initialised struct.
    unsafe {
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) != 0 {
            return (c.ws as f64 / 1048576.0, c.peak_ws as f64 / 1048576.0);
        }
    }
    (0.0, 0.0)
}
#[cfg(not(windows))]
pub(crate) fn working_set_mb() -> (f64, f64) {
    (0.0, 0.0)
}

/// Binary STL without the converter's `f64` round trip (see [`stl`]). `None` means "use the converter".
///
/// The scene is assembled by running the normal document conversion on a one-triangle stand-in with the same
/// frame, name and provenance the converter would produce, then swapping in the real mesh, so metadata and
/// instances stay identical to the converter path.
fn load_binary_stl(path: &Path) -> Option<Scene> {
    use igc_core::{CoordinateFrame, Vec3};
    use igc_geom::Mesh;
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("imported");
    tmark("stl: begin");
    let loaded = match stl::load_binary(path, name) {
        Ok(Some(l)) => l,
        Ok(None) => return None,
        Err(e) => {
            log::debug!("igv-load: STL fast path failed ({e}); using the converter");
            return None;
        }
    };
    let mut doc = Document::new(CoordinateFrame::UNITLESS_Z_UP);
    let stub = Mesh::from_triangles(
        vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)],
        vec![0, 1, 2],
    )
    .with_name(name.to_string());
    doc.add_mesh_node(stub, None).ok()?;
    doc.metadata.insert("source_format".into(), "stl (no units, no names, no vertex sharing)".into());
    doc.record(
        "import_stl",
        format!(
            "{} loose triangles; stated normals ignored in favour of winding; welded to {} vertices, crease-angle normals ({} deg)",
            loaded.triangles,
            loaded.unique_vertices,
            weld::CREASE_DEGREES
        ),
    );
    let mut scene = convert_document(doc, path.parent().unwrap_or(Path::new("")), path);
    if scene.meshes.len() != 1 {
        return None;
    }
    scene.meshes[0] = loaded.mesh.into();
    scene.provenance.insert(
        0,
        format!(
            "loaded {} as {} (confidence Certain: file length matches the triangle count in its binary STL header)",
            path.display(),
            Format::StlBinary.name()
        ),
    );
    scene.metadata.insert("format".into(), Format::StlBinary.name().into());
    scene.touch();
    tmark("stl: scene built");
    Some(scene)
}

/// Give every instance without a material a white one. Lines with their own colour (B-rep edges) need none.
pub(crate) fn whiten_unassigned(scene: &mut Scene) {
    let white = scene.materials.len();
    let mut used = false;
    for inst in scene.instances.iter_mut().filter(|i| i.material.is_none()) {
        if matches!(inst.geometry, Geometry::Mesh(m) if scene.meshes[m].line_color.is_some()) {
            continue;
        }
        inst.material = Some(white);
        used = true;
    }
    if used {
        scene.materials.push(igv_scene::PbrMaterial::default());
    }
}

/// F3D reads DXF through assimp, whose DXF loader gives every face a flat grey material, not VTK's default white.
/// Meshes without a material of their own get that grey (a linear albedo fitted against F3D 4.0 renders, see `vs_f3d`).
fn apply_dxf_default_material(scene: &mut Scene) {
    if !scene.materials.is_empty() {
        return;
    }
    let g = 0.22_f32;
    let m = igv_scene::PbrMaterial { name: "dxf default".into(), base_color: [g, g, g, 1.0], ..Default::default() };
    scene.materials.push(m);
    for i in &mut scene.instances {
        i.material.get_or_insert(0);
    }
}

/// F3D's OCCT reader (STEP, IGES, BREP, XBF) gives every part a cell array named `Colors`: one RGB triple per
/// triangle, the face's XCAF surface colour as sRGB bytes, or white for a face without one. F3D's XCAF tests colour
/// by it (`-csy`: cell data, scalar colouring, direct scalars). Build the same array from each triangle's material:
/// the converter's per-triangle `material` index when the mesh has one, else the instance's material.
pub(crate) fn add_occt_face_colors(scene: &mut Scene) {
    let bases: Vec<[f32; 4]> = scene.materials.iter().map(|m| m.base_color).collect();
    let mut inst_mat: Vec<Option<usize>> = vec![None; scene.meshes.len()];
    let mut seen = vec![false; scene.meshes.len()];
    for inst in &scene.instances {
        if let Geometry::Mesh(mi) = inst.geometry
            && let Some(s) = seen.get_mut(mi)
            && !*s
        {
            *s = true;
            inst_mat[mi] = inst.material;
        }
    }
    let byte = |c: f32| (linear_to_srgb(c.clamp(0.0, 1.0)) * 255.0).round();
    let rgb = |m: Option<usize>| match m.and_then(|m| bases.get(m)) {
        Some(c) => [byte(c[0]), byte(c[1]), byte(c[2])],
        None => [255.0; 3],
    };
    for (mi, mesh) in scene.meshes.iter_mut().enumerate() {
        let tris = mesh.indices.len() / 3;
        if tris == 0 || mesh.scalars.iter().any(|s| s.name == "Colors" && s.location == ScalarLocation::Cell) {
            continue;
        }
        let per_tri = mesh
            .scalars
            .iter()
            .find(|s| s.name == igc_geom::attribute::names::MATERIAL && s.location == ScalarLocation::Cell)
            .filter(|s| s.components == 1 && s.values.len() == tris);
        let values: Vec<f32> = match per_tri {
            Some(s) => s
                .values
                .iter()
                .flat_map(|&v| rgb((v >= 0.0 && v.is_finite()).then_some(v as usize).or(inst_mat[mi])))
                .collect(),
            None => {
                let c = rgb(inst_mat[mi]);
                (0..tris).flat_map(|_| c).collect()
            }
        };
        std::sync::Arc::make_mut(mesh).scalars.push(ScalarArray {
            name: "Colors".into(),
            location: ScalarLocation::Cell,
            components: 3,
            values,
            units: None,
        });
    }
}

/// Mirror every mesh's texture V (`v -> 1 - v`) for formats whose V axis points up.
fn flip_uv_v(scene: &mut Scene) {
    for m in &mut scene.meshes {
        let m = std::sync::Arc::make_mut(m);
        if let Some(uvs) = m.uvs.as_mut() {
            for uv in uvs {
                uv[1] = 1.0 - uv[1];
            }
        }
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn is_e57_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("e57"))
}

fn is_e57_hint(hint: &str) -> bool {
    hint.trim().trim_start_matches('.').eq_ignore_ascii_case("e57")
}

fn is_ros_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(is_ros_hint)
}

fn is_ros_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    ["mcap", "db3", "bag"].iter().any(|e| h.eq_ignore_ascii_case(e))
}

fn is_drc_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("drc"))
}

fn is_drc_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("drc") || h.eq_ignore_ascii_case("draco")
}

fn map_io(e: &std::io::Error, path: &Path) -> LoadError {
    if e.kind() == std::io::ErrorKind::NotFound {
        LoadError::NotFound(path.display().to_string())
    } else {
        LoadError::Io(format!("{}: {e}", path.display()))
    }
}

/// Native-CAD formats need the `native-cad` feature; without it the converter has no reader for them.
fn native_cad_unavailable(format: Format) -> Option<LoadError> {
    // IGES is read by the converter's built-in `igc_cad::iges` port in every build.
    if format.is_native_cad() && format != Format::Iges && !cfg!(feature = "native-cad") {
        Some(LoadError::UnsupportedFormat(format!(
            "{} files need the `native-cad` feature; this igv build was compiled without it (rebuild with default features)",
            format.name()
        )))
    } else {
        None
    }
}

fn map_error(e: IronError, path: &Path) -> LoadError {
    match &e {
        IronError::Io { source, .. } => map_io(source, path),
        IronError::Unsupported { .. } | IronError::UnknownFormat { .. } => LoadError::UnsupportedFormat(e.to_string()),
        _ => LoadError::Parse(e.to_string()),
    }
}

fn unit_abbrev(u: LengthUnit) -> Option<&'static str> {
    Some(match u {
        LengthUnit::Kilometre => "km",
        LengthUnit::Metre => "m",
        LengthUnit::Centimetre => "cm",
        LengthUnit::Millimetre => "mm",
        LengthUnit::Micrometre => "um",
        LengthUnit::Nanometre => "nm",
        LengthUnit::Inch => "in",
        LengthUnit::Foot => "ft",
        LengthUnit::Yard => "yd",
        LengthUnit::Mile => "mi",
        LengthUnit::Mil => "mil",
        LengthUnit::Unitless => return None,
    })
}

fn axis_str(a: igc_core::Axis) -> &'static str {
    use igc_core::Axis::*;
    match a {
        XPos => "+x",
        XNeg => "-x",
        YPos => "+y",
        YNeg => "-y",
        ZPos => "+z",
        ZNeg => "-z",
    }
}

/// Sample B-rep edge `e` between its own vertices, matching the tessellator's conventions: a circular
/// edge runs counter-clockwise about the circle axis from start to end, and a full circle is an edge whose
/// two vertices coincide.
fn edge_polyline(b: &Brep<f64>, e: usize, angle: f64, chord: f64) -> Vec<Vec3<f64>> {
    let edge = &b.edges[e];
    let (Some(&vs), Some(&ve)) = (b.vertices.get(edge.start as usize), b.vertices.get(edge.end as usize)) else {
        return Vec::new();
    };
    let p = |v: Vec3<f64>| [v.c[0], v.c[1], v.c[2]];
    let (vs3, ve3) = (p(vs), p(ve));
    let dist =
        |a: [f64; 3], c: [f64; 3]| ((a[0] - c[0]).powi(2) + (a[1] - c[1]).powi(2) + (a[2] - c[2]).powi(2)).sqrt();
    match edge.curve.and_then(|c| b.curves.get(c as usize)) {
        Some(Curve::Circle { centre, axis, radius, range }) if *radius > 0.0 => {
            let (c, k) = (p(*centre), p(*axis));
            let kl = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt().max(1e-300);
            let k = [k[0] / kl, k[1] / kl, k[2] / kl];
            let r = *radius;
            let d0 = [vs3[0] - c[0], vs3[1] - c[1], vs3[2] - c[2]];
            let d1 = [ve3[0] - c[0], ve3[1] - c[1], ve3[2] - c[2]];
            let cross = |a: [f64; 3], b: [f64; 3]| {
                [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
            };
            let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            // In-plane basis anchored on the start vertex.
            let e1 = {
                let q = [d0[0] - k[0] * dot(d0, k), d0[1] - k[1] * dot(d0, k), d0[2] - k[2] * dot(d0, k)];
                let l = dot(q, q).sqrt();
                if l < 1e-300 {
                    return vec![vs, ve];
                }
                [q[0] / l, q[1] / l, q[2] / l]
            };
            let e2 = cross(k, e1);
            let tau = std::f64::consts::TAU;
            let span = range.1 - range.0;
            // The converter's own range wins whenever it is a real arc; a full 0..TAU range on an edge whose
            // vertices differ is the old STEP reader placeholder, so the arc is rebuilt from the vertices.
            let real_range = span.abs() < tau - 1e-6 && span.abs() > 1e-9;
            let full = !real_range && (edge.start == edge.end || dist(vs3, ve3) < 1e-9 * r.max(1e-12));
            let sweep = if real_range {
                span
            } else if full {
                tau
            } else {
                dot(d1, e2).atan2(dot(d1, e1)).rem_euclid(tau)
            };
            let step = {
                let by_chord = if chord < r { 2.0 * (1.0 - chord / r).acos() } else { angle };
                angle.min(by_chord).max(1e-3)
            };
            let n = ((sweep.abs() / step).ceil() as usize).max(if full { 8 } else { 1 });
            (0..=n)
                .map(|i| {
                    if i == 0 {
                        vs
                    } else if i == n && !full {
                        ve
                    } else {
                        let th = sweep * i as f64 / n as f64;
                        let (s, co) = th.sin_cos();
                        Vec3::new(
                            c[0] + r * (e1[0] * co + e2[0] * s),
                            c[1] + r * (e1[1] * co + e2[1] * s),
                            c[2] + r * (e1[2] * co + e2[2] * s),
                        )
                    }
                })
                .collect()
        }
        Some(Curve::Nurbs(n)) => {
            let poly = Curve::Nurbs(n.clone()).tessellate(CURVE_SAMPLES);
            let near = |q: [f64; 3]| {
                poly.iter().enumerate().min_by(|a, c| dist(p(*a.1), q).total_cmp(&dist(p(*c.1), q))).map_or(0, |x| x.0)
            };
            let (i, j) = (near(vs3), near(ve3));
            let mut pts = vec![vs];
            if i < j {
                pts.extend(poly[i + 1..j].iter().copied());
            } else if i > j {
                pts.extend(poly[j + 1..i].iter().rev().copied());
            }
            pts.push(ve);
            pts
        }
        _ => vec![vs, ve],
    }
}

/// Geometry an object maps to, each with the material of its faces (`None`: the node's).
type Targets = Vec<(Geometry, Option<usize>)>;

fn convert_document(doc: Document<f64>, base: &Path, path: &Path) -> Scene {
    convert_document_with_images_and_params(doc, base, path, &[], &LoadParams::default()).0
}

fn convert_document_with_images_and_params(
    doc: Document<f64>,
    base: &Path,
    path: &Path,
    images: &[Option<EmbeddedImage>],
    params: &LoadParams,
) -> (Scene, Vec<gltf_extra::DocNodeLink>, Vec<Option<Vec<u32>>>) {
    let mut scene = Scene::new(path.file_stem().and_then(|s| s.to_str()).unwrap_or("scene"));
    let mut notes: Vec<String> = Vec::new();

    // ---- frame / metadata / provenance ----
    scene.units = unit_abbrev(doc.frame.unit).map(str::to_string);
    for (k, v) in &doc.metadata {
        scene.metadata.insert(k.clone(), v.clone());
    }
    scene.metadata.insert("up".into(), axis_str(doc.frame.up).into());
    scene.metadata.insert("right".into(), axis_str(doc.frame.right).into());
    scene.metadata.insert("forward".into(), axis_str(doc.frame.forward).into());
    scene.metadata.insert("handedness".into(), format!("{:?}", doc.frame.handedness()).to_ascii_lowercase());
    for p in &doc.provenance {
        scene.provenance.push(format!("{}: {}", p.operation, p.detail));
    }

    // ---- materials & textures ----
    let is_obj = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("obj"));
    let mut reqs = material::TexRequests::default();
    let mut mat_index: HashMap<u64, usize> = HashMap::new();
    let mut materials = Vec::with_capacity(doc.materials.len());
    for (i, m) in doc.materials.iter().enumerate() {
        mat_index.insert(m.id.0, i);
        let mut pm = material::convert_material(m, &mut reqs);
        if is_obj {
            if pm.unlit {
                // `illum 0` (constant colour): F3D turns lighting off and writes `Kd` as is.
                pm.unlit = true;
                // Unlike glTF's unlit factor, F3D feeds an unlit OBJ `Kd` straight into tone mapping and the final
                // sRGB encode (`Kd 0 0.6 0` renders as 203, not 153). The shader sRGB-decodes unlit colours, so
                // pre-encode `Kd` to cancel that.
                for c in &mut pm.base_color[..3] {
                    *c = linear_to_srgb(c.clamp(0.0, 1.0));
                }
            } else {
                // F3D reads OBJ/MTL `Kd` as an sRGB colour (it applies pow 2.2 when converting the actor to PBR) and
                // ignores `Ns` (renders match best with the generic importer's roughness 0.3); the converter passes `Kd` through unconverted.
                for c in &mut pm.base_color[..3] {
                    *c = c.max(0.0).powf(2.2);
                }
                pm.roughness = 0.3;
            }
        }
        materials.push(pm);
    }
    let (textures, tex_map) = reqs.decode(base, images, &mut notes);
    for m in &mut materials {
        material::remap(m, &tex_map);
    }
    scene.materials = materials;
    scene.textures = textures;

    // ---- geometry ----
    // Each target carries the material of the faces it holds when that differs from the node's (`None`: the node's).
    let mut geom: HashMap<GeometryRef, Targets> = HashMap::new();
    let mut mesh_remaps: Vec<Option<Vec<u32>>> = Vec::new();
    let n_materials = scene.materials.len();
    // Add a converted mesh, split into one sub-mesh per face material.
    let add_mesh = |scene: &mut Scene, remaps: &mut Vec<Option<Vec<u32>>>, md: MeshData, out: &mut Targets| {
        for (part, m, remap) in mesh::split_by_material_with_remap(md, n_materials) {
            scene.meshes.push(part.into());
            remaps.push(remap);
            out.push((Geometry::Mesh(scene.meshes.len() - 1), m));
        }
    };
    let Document { meshes, clouds, curves, surfaces, breps, scene: graph, .. } = doc;

    for m in meshes {
        let key = GeometryRef::Mesh(m.id);
        let label = m.name.clone();
        match mesh::convert_mesh_with_options(m, &mut notes, params.skip_soup_weld) {
            Some(md) => add_mesh(&mut scene, &mut mesh_remaps, md, geom.entry(key).or_default()),
            None => notes.push(format!("mesh '{label}' has no triangles; skipped")),
        }
    }
    for c in clouds {
        let key = GeometryRef::PointCloud(c.id);
        if splats::is_gaussian_splat_cloud(&c) {
            if let Some(sd) = splats::convert_splats(&c, &mut notes) {
                scene.splats.push(sd.into());
                geom.entry(key).or_default().push((Geometry::Splats(scene.splats.len() - 1), None));
            }
            continue;
        }
        if let Some(pd) = mesh::convert_cloud(c, &mut notes) {
            scene.points.push(pd);
            geom.entry(key).or_default().push((Geometry::Points(scene.points.len() - 1), None));
        }
    }
    for (i, c) in curves.iter().enumerate() {
        let pl = c.tessellate(params.curve_samples);
        if let Some(md) = mesh::lines_mesh(&format!("curve{i}"), &[pl]) {
            scene.meshes.push(md.into());
            mesh_remaps.push(None);
            // Curves carry no id of their own; they are keyed by position in the arena.
            geom.entry(GeometryRef::Curve(igc_core::EntityId(i as u64 + 1)))
                .or_default()
                .push((Geometry::Mesh(scene.meshes.len() - 1), None));
        }
    }
    for (i, s) in surfaces.iter().enumerate() {
        let tess = s.tessellate(params.surface_samples, params.surface_samples);
        if let Some(md) = mesh::convert_mesh(tess.with_name(format!("surface{i}")), &mut notes) {
            add_mesh(
                &mut scene,
                &mut mesh_remaps,
                md,
                geom.entry(GeometryRef::Surface(igc_core::EntityId(i as u64 + 1))).or_default(),
            );
        }
    }
    for b in breps {
        let key = GeometryRef::Brep(b.id);
        let (tess, report) = b.tessellate_with_report(&params.tess);
        if let Some(md) = mesh::convert_mesh(tess.with_name(b.name.clone()), &mut notes) {
            add_mesh(&mut scene, &mut mesh_remaps, md, geom.entry(key).or_default());
        }
        if !report.skipped.is_empty() {
            let detail: Vec<String> = report.skipped.iter().map(|(f, why)| format!("face {f}: {why}")).collect();
            let msg = format!(
                "brep '{}': tessellator skipped {} of {} face(s) ({})",
                b.name,
                report.skipped.len(),
                report.faces,
                detail.join("; ")
            );
            scene.metadata.entry("brep_skipped_faces".into()).or_default().push_str(&format!(
                "{msg}
"
            ));
            notes.push(msg);
        }
        if params.read_wire {
            // F3D's OCCT reader draws a B-rep's edges black unless the file colours the curve. A line mesh has one
            // colour, so there is one mesh per edge material.
            let mut wires: BTreeMap<Option<u32>, Vec<_>> = BTreeMap::new();
            for (e, edge) in b.edges.iter().enumerate() {
                let material = edge.material.filter(|&m| (m as usize) < scene.materials.len());
                wires.entry(material).or_default().push(edge_polyline(&b, e, report.angle, report.chord));
            }
            for (material, wires) in wires {
                let Some(mut md) = mesh::lines_mesh(&format!("{} edges", b.name), &wires) else { continue };
                md.line_color = Some(material.map_or([0.0; 3], |m| {
                    let [r, g, b, _] = scene.materials[m as usize].base_color;
                    [r, g, b]
                }));
                scene.meshes.push(md.into());
                mesh_remaps.push(None);
                geom.entry(key).or_default().push((Geometry::Mesh(scene.meshes.len() - 1), None));
            }
        }
        if b.faces.is_empty() && b.edges.is_empty() {
            notes.push(format!("brep '{}' has no faces or edges; skipped", b.name));
        }
    }

    // ---- instances ----
    let mut world: Vec<Option<DMat4>> = vec![None; graph.nodes.len()];
    let mut visible: Vec<bool> = vec![true; graph.nodes.len()];
    let mut doc_links: Vec<gltf_extra::DocNodeLink> = graph
        .nodes
        .iter()
        .map(|n| gltf_extra::DocNodeLink {
            parent: n.parent,
            name: n.name.clone(),
            instances: Vec::new(),
            has_children: !n.children.is_empty(),
        })
        .collect();
    let referenced = graph.nodes.iter().any(|n| !n.geometry.is_empty());
    if referenced {
        for (idx, _depth) in graph.walk() {
            let node = &graph.nodes[idx];
            let local = DMat4::from_cols_array(&node.transform.to_mat4().to_column_major());
            let (parent_w, parent_v) = match node.parent {
                Some(p) if p < world.len() => (world[p].unwrap_or(DMat4::IDENTITY), visible[p]),
                _ => (DMat4::IDENTITY, true),
            };
            let w = parent_w * local;
            world[idx] = Some(w);
            visible[idx] = parent_v && node.visible;
            let material = node.material.and_then(|id| mat_index.get(&id.0).copied());
            for g in &node.geometry {
                let Some(targets) = geom.get(g) else { continue };
                for &(target, face_material) in targets {
                    let inst_idx = scene.instances.len();
                    scene.instances.push(Instance {
                        name: node.name.clone(),
                        geometry: target,
                        material: face_material.or(material),
                        transform: w.to_cols_array(),
                        visible: visible[idx],
                        source_id: if node.id.0 != 0 { node.id.0 } else { g.id().0 },
                    });
                    doc_links[idx].instances.push(inst_idx);
                }
            }
        }
    } else {
        // No placements: show everything once at identity.
        let mut all: Vec<(&GeometryRef, &Targets)> = geom.iter().collect();
        all.sort_by_key(|(k, _)| **k);
        for (k, targets) in all {
            for &(target, face_material) in targets {
                let name = match target {
                    Geometry::Mesh(i) => scene.meshes[i].name.clone(),
                    Geometry::Points(i) => scene.points[i].name.clone(),
                    Geometry::Splats(i) => scene.splats[i].name.clone(),
                    Geometry::Field(i) => scene.fields[i].name.clone(),
                };
                scene.instances.push(Instance {
                    name,
                    geometry: target,
                    material: face_material,
                    transform: DMat4::IDENTITY.to_cols_array(),
                    visible: true,
                    source_id: k.id().0,
                });
            }
        }
    }

    for n in notes {
        log::debug!("igv-load: {n}");
        scene.provenance.push(format!("note: {n}"));
    }
    (scene, doc_links, mesh_remaps)
}

#[cfg(test)]
mod cfd_tests;
#[cfg(test)]
mod fuzz_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod f3d_parity_tests {
    use super::*;

    #[test]
    fn srgb_encode_round_trips() {
        for v in [0.0_f32, 0.002, 0.2, 0.6, 1.0] {
            let enc = linear_to_srgb(v);
            let dec = if enc <= 0.04045 { enc / 12.92 } else { ((enc + 0.055) / 1.055).powf(2.4) };
            assert!((dec - v).abs() < 1e-4, "{v} -> {enc} -> {dec}");
        }
    }

    #[test]
    fn dxf_default_material_fills_unmaterialled_instances() {
        let mut scene = Scene::new("t");
        scene.instances.push(Instance {
            name: "a".into(),
            geometry: Geometry::Mesh(0),
            material: None,
            transform: DMat4::IDENTITY.to_cols_array(),
            visible: true,
            source_id: 1,
        });
        apply_dxf_default_material(&mut scene);
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.instances[0].material, Some(0));
        assert!(scene.materials[0].base_color[0] < 0.5);
    }

    #[test]
    fn force_reader_loads_file_ignoring_extension() {
        let dir = std::env::temp_dir().join(format!("igv-force-reader-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mesh.dat");
        std::fs::write(&path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let loader = ConverterLoader::new();
        assert!(loader.load(&path).is_err(), "unknown extension fails without force-reader");
        let scene = loader.load_with_format(&path, Some("obj")).unwrap();
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[0].indices.len(), 3);
        assert!(scene.provenance[0].contains("--force-reader=obj"));
        assert!(matches!(loader.load_with_format(&path, Some("nope")), Err(LoadError::UnsupportedFormat(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gltf_cameras_animations_and_reader_options() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data");
        if !root.is_dir() {
            return;
        }
        let loader = ConverterLoader::new();

        // 1. Cameras.gltf: 2 cameras (perspective + orthographic) with world transforms.
        let cams_scene = loader.load(&root.join("Cameras.gltf")).unwrap();
        assert_eq!(cams_scene.cameras.len(), 2);
        assert!(!cams_scene.cameras[0].orthographic);
        assert!(cams_scene.cameras[1].orthographic);
        let c0 = cams_scene.cameras[0].to_camera(&cams_scene.bounds());
        assert!((c0.eye[0] - 0.5).abs() < 1e-6 && (c0.eye[2] - 3.0).abs() < 1e-6, "got {:?}", c0.eye);

        // 2. BoxAnimated.gltf: 1 animation clip with rotation & translation channels driving inner_box.
        let mut box_scene = loader.load(&root.join("BoxAnimated.gltf")).unwrap();
        assert_eq!(box_scene.animations.len(), 1);
        assert!(box_scene.animations[0].duration > 1.0);
        let t0_transforms: Vec<[f64; 16]> = box_scene.instances.iter().map(|i| i.transform).collect();
        assert!(box_scene.evaluate_animation(&[0], 1.5));
        let t1_transforms: Vec<[f64; 16]> = box_scene.instances.iter().map(|i| i.transform).collect();
        assert_ne!(t0_transforms, t1_transforms, "evaluating BoxAnimated at t=1.5 must move instances");

        // 3. InterpolationTest.glb: 9 named animation clips covering STEP, LINEAR, and CUBICSPLINE.
        let interp = loader.load(&root.join("InterpolationTest.glb")).unwrap();
        assert_eq!(interp.animations.len(), 9);
        assert!(
            interp
                .animations
                .iter()
                .flat_map(|a| &a.channels)
                .any(|c| c.interpolation == igv_scene::Interpolation::Step)
        );
        assert!(
            interp
                .animations
                .iter()
                .flat_map(|a| &a.channels)
                .any(|c| c.interpolation == igv_scene::Interpolation::Linear)
        );
        assert!(
            interp
                .animations
                .iter()
                .flat_map(|a| &a.channels)
                .any(|c| c.interpolation == igv_scene::Interpolation::CubicSpline)
        );

        // 4. CameraAnimated.glb: animated camera moves with time.
        let mut cam_anim = loader.load(&root.join("CameraAnimated.glb")).unwrap();
        assert!(!cam_anim.cameras.is_empty() && !cam_anim.animations.is_empty());
        let cam_t0 = cam_anim.cameras[0].world_transform;
        let mid = 0.5 * cam_anim.animations[0].duration;
        assert!(cam_anim.evaluate_animation(&[0], mid));
        assert_ne!(cam_t0, cam_anim.cameras[0].world_transform, "animated camera must move");

        // 5. BoxAnimated_invalid_animation.gltf: loads gracefully without panicking.
        let _ = loader.load(&root.join("BoxAnimated_invalid_animation.gltf"));

        // 6. Reader options on cheese.stp: OCCT.read_wire=false removes B-rep wire edges; coarse deflection lowers tris.
        let step_path = root.join("cheese.stp");
        if step_path.is_file() {
            let default_stp = loader.load(&step_path).unwrap();
            let default_lines: usize = default_stp.meshes.iter().map(|m| m.lines.len()).sum();
            let default_tris: usize = default_stp.meshes.iter().map(|m| m.triangle_count()).sum();
            assert!(default_lines > 0);

            let mut no_wire = BTreeMap::new();
            no_wire.insert("OCCT.read_wire".into(), "false".into());
            no_wire.insert("OCCT.angular_deflection".into(), "1.2".into());
            no_wire.insert("OCCT.linear_deflection".into(), "0.05".into());
            no_wire.insert("OCCT.relative_deflection".into(), "true".into());
            let coarse_stp = loader.load_with_options(&step_path, None, &no_wire).unwrap();
            let coarse_lines: usize = coarse_stp.meshes.iter().map(|m| m.lines.len()).sum();
            let coarse_tris: usize = coarse_stp.meshes.iter().map(|m| m.triangle_count()).sum();
            assert_eq!(coarse_lines, 0, "OCCT.read_wire=false must omit B-rep wire edges");
            assert!(coarse_tris < default_tris, "coarse deflection ({coarse_tris}) < default ({default_tris})");
        }
    }

    #[test]
    fn gltf_skinning_morph_targets_and_armature_fixtures() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data");
        if !root.is_dir() {
            return;
        }
        let loader = ConverterLoader::new();

        // 1. SimpleSkin.gltf: 2-joint skin + rotation clip deforms vertices over time.
        let mut skin = loader.load(&root.join("SimpleSkin.gltf")).unwrap();
        assert_eq!(skin.skins.len(), 1);
        assert_eq!(skin.skins[0].joints.len(), 2);
        assert_eq!(skin.animations.len(), 1);
        assert_eq!(skin.armature_segments().len(), 1);
        let rest_pos = skin.meshes[0].positions.clone();
        assert!(skin.evaluate_animation(&[0], 1.5));
        assert_ne!(rest_pos, skin.meshes[0].positions, "SimpleSkin vertices must deform during animation");

        // 2. SimpleMorph.gltf: 2 morph targets with rest weights [0.5, 0.5] + animated `weights` channel.
        let mut morph = loader.load(&root.join("SimpleMorph.gltf")).unwrap();
        assert_eq!(morph.morphs.len(), 1);
        assert_eq!(morph.morphs[0].targets.len(), 2);
        assert_eq!(morph.animations.len(), 1);
        assert_ne!(
            morph.meshes[0].positions, morph.morphs[0].base_positions,
            "SimpleMorph rest pose must apply default weights [0.5, 0.5]"
        );
        assert!(morph.evaluate_animation(&[0], 0.0));
        let p_t0 = morph.meshes[0].positions.clone();
        assert!(morph.evaluate_animation(&[0], 2.0));
        let p_t2 = morph.meshes[0].positions.clone();
        assert_ne!(p_t0, p_t2, "SimpleMorph animated weights must deform triangle");

        // 3. RiggedFigure.glb: 19-joint skeleton, 18 bones, Z_UP root baked into joints, 57 animation channels.
        let mut rig = loader.load(&root.join("RiggedFigure.glb")).unwrap();
        assert_eq!(rig.skins.len(), 1);
        assert_eq!(rig.skins[0].joints.len(), 19);
        assert_eq!(rig.armature_segments().len(), 18);
        assert_eq!(rig.instances[0].transform, DMat4::IDENTITY.to_cols_array());
        let b = rig.bounds();
        assert!(b.max[1] > 1.0 && b.min[1] > -0.5, "RiggedFigure must stand upright in +Y: {b:?}");
        let rig_t0 = rig.meshes[0].positions.clone();
        assert!(rig.evaluate_animation(&[0], 0.5));
        assert_ne!(rig_t0, rig.meshes[0].positions, "RiggedFigure must animate at t=0.5");

        // 4. tube_254bones.glb: 254-bone static posed skeleton (depth 255) bends the tube in its rest pose.
        let tube = loader.load(&root.join("tube_254bones.glb")).unwrap();
        assert_eq!(tube.skins.len(), 1);
        assert_eq!(tube.skins[0].joints.len(), 254);
        assert_eq!(tube.armature_segments().len(), 253);
        let sm = tube.skins[0].mesh;
        assert_ne!(
            tube.meshes[sm].positions, tube.skins[0].base_positions,
            "tube_254bones rest pose must deform skinned tube"
        );
        assert!(tube.meshes[sm].positions.iter().all(|p| p.iter().all(|c| c.is_finite())));
    }

    #[test]
    fn image_volume_loaders_metaimage_nrrd_and_vti_fixtures() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data");
        if !root.is_dir() {
            return;
        }
        let loader = ConverterLoader::new();

        // 1. HeadMRVolume.mhd: 48x62x42 MET_UCHAR 3D MRI volume + sibling .raw file.
        let mhd = loader.load(&root.join("HeadMRVolume.mhd")).unwrap();
        assert_eq!(mhd.image_volumes.len(), 1);
        assert_eq!(mhd.image_volumes[0].dims, [48, 62, 42]);
        assert_eq!(mhd.image_volumes[0].shell_mesh, Some(0));
        assert_eq!(mhd.image_volumes[0].scalars[0].values.len(), 48 * 62 * 42);
        let g_mhd = igv_scene::image_volume_grid(&mhd.image_volumes, "MetaImage", false, None, 192).unwrap();
        assert_eq!(g_mhd.dims, [48, 62, 42]);
        assert!(g_mhd.range.unwrap().1 > 100.0);

        // 2. beach.nrrd: 3x100x100 RGB 2D NRRD image -> textured quad + 3-component point scalar array.
        let nrrd = loader.load(&root.join("beach.nrrd")).unwrap();
        assert!(nrrd.image_volumes.is_empty());
        assert_eq!(nrrd.meshes.len(), 1);
        assert_eq!(nrrd.textures.len(), 1);
        assert_eq!((nrrd.textures[0].width, nrrd.textures[0].height), (100, 100));
        assert_eq!(nrrd.meshes[0].scalars[0].components, 3);

        // 3. vase_4comp.vti: 115x101x75 4-component UInt8 zlib-compressed binary VTI volume.
        let vase = loader.load(&root.join("vase_4comp.vti")).unwrap();
        assert_eq!(vase.image_volumes.len(), 1);
        assert_eq!(vase.image_volumes[0].dims, [115, 101, 75]);
        assert_eq!(vase.image_volumes[0].scalars[0].name, "Scalars_");
        assert_eq!(vase.image_volumes[0].scalars[0].components, 4);
        let g_vase = igv_scene::image_volume_grid(&vase.image_volumes, "Scalars_", false, None, 192).unwrap();
        assert_eq!(g_vase.dims, [115, 101, 75]);
        let (lo, hi) = g_vase.range.unwrap();
        assert!(lo == 0.0 && hi > 400.0, "vase magnitude range: ({lo}, {hi})");

        // 4. tensors.vti: 10x10x10 UInt64 raw appended Float32 VTI volume, active Scalars="scalars" first.
        let tens = loader.load(&root.join("tensors.vti")).unwrap();
        assert_eq!(tens.image_volumes.len(), 1);
        assert_eq!(tens.image_volumes[0].dims, [10, 10, 10]);
        assert_eq!(tens.image_volumes[0].scalars[0].name, "scalars");

        // 5. waveletArrays.vti: -10..10 extent UInt64 raw appended Float64 VTI volume.
        let wav = loader.load(&root.join("waveletArrays.vti")).unwrap();
        assert_eq!(wav.image_volumes.len(), 1);
        assert_eq!(wav.image_volumes[0].dims, [21, 21, 21]);
        assert_eq!(wav.image_volumes[0].origin, [-10.0, -10.0, -10.0]);
        assert_eq!(wav.image_volumes[0].scalars[0].name, "Result");

        // 6. waveletMaterial.vti: -10..10 extent ASCII CellData VTI volume.
        let mat = loader.load(&root.join("waveletMaterial.vti")).unwrap();
        assert_eq!(mat.image_volumes.len(), 1);
        assert_eq!(mat.image_volumes[0].dims, [21, 21, 21]);
        assert_eq!(mat.image_volumes[0].scalars[0].name, "Material");
        assert_eq!(mat.image_volumes[0].scalars[0].location, igv_scene::ScalarLocation::Cell);
        assert_eq!(mat.image_volumes[0].scalars[0].values.len(), 20 * 20 * 20);
        // Outer shell carries cell scalars aligned with its triangles.
        assert_eq!(mat.meshes[0].scalars[0].values.len(), mat.meshes[0].triangle_count());
    }

    #[test]
    fn synthetic_compressed_mha_and_gzip_nrrd_volumes_load() {
        use flate2::Compression;
        use flate2::write::{GzEncoder, ZlibEncoder};
        use std::io::Write;

        let dir = std::env::temp_dir().join(format!("igv-vol-synth-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let loader = ConverterLoader::new();

        // Compressed .mha (ElementDataFile = LOCAL + zlib).
        let raw_u16: Vec<u8> = (0u16..27).flat_map(|v| (v * 100).to_le_bytes()).collect();
        let mut z = ZlibEncoder::new(Vec::new(), Compression::default());
        z.write_all(&raw_u16).unwrap();
        let mut mha = b"NDims = 3\nDimSize = 3 3 3\nElementSpacing = 0.5 0.5 0.5\nElementType = MET_USHORT\nCompressedData = True\nElementDataFile = LOCAL\n".to_vec();
        mha.extend_from_slice(&z.finish().unwrap());
        let mha_path = dir.join("tiny.mha");
        std::fs::write(&mha_path, &mha).unwrap();
        let s = loader.load(&mha_path).unwrap();
        assert_eq!(s.image_volumes.len(), 1);
        assert_eq!(s.image_volumes[0].dims, [3, 3, 3]);
        assert_eq!(s.image_volumes[0].scalars[0].values[26], 2600.0);

        // Gzip 3D .nrrd volume.
        let raw_f32: Vec<u8> = (0..8).flat_map(|i| (i as f32 * 2.5).to_le_bytes()).collect();
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&raw_f32).unwrap();
        let mut nrrd =
            b"NRRD0004\ntype: float\ndimension: 3\nsizes: 2 2 2\nspacings: 1 2 3\nendian: little\nencoding: gzip\n\n"
                .to_vec();
        nrrd.extend_from_slice(&gz.finish().unwrap());
        let nrrd_path = dir.join("tiny.nrrd");
        std::fs::write(&nrrd_path, &nrrd).unwrap();
        let s2 = loader.load(&nrrd_path).unwrap();
        assert_eq!(s2.image_volumes.len(), 1);
        assert_eq!(s2.image_volumes[0].dims, [2, 2, 2]);
        assert_eq!(s2.image_volumes[0].spacing, [1.0, 2.0, 3.0]);
        assert_eq!(s2.image_volumes[0].scalars[0].values[7], 17.5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch13_vtr_vts_dicom_mdl_and_point_cloud_fixtures() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data");
        if !root.is_dir() {
            return;
        }
        let loader = ConverterLoader::new();

        // 1. RectGrid2.vtr: 47x33x11 rectilinear grid with raw appended UInt64 scalars + vectors + 3D volume.
        let vtr = loader.load(&root.join("RectGrid2.vtr")).unwrap();
        assert_eq!(vtr.meshes.len(), 1);
        assert_eq!(vtr.volumes.len(), 1);
        assert_eq!(vtr.meshes[0].scalars[0].name, "scalars");
        assert!(vtr.meshes[0].scalars.iter().any(|a| a.name == "vectors" && a.components == 3));
        assert_eq!(vtr.volumes[0].tets.len(), 46 * 32 * 10 * 6);

        // 2. bluntfin.vts: 40x32x32 LZMA-compressed binary curvilinear StructuredGrid with Density, Momentum, StagnationEnergy.
        let vts = loader.load(&root.join("bluntfin.vts")).unwrap();
        assert_eq!(vts.meshes.len(), 1);
        assert_eq!(vts.volumes.len(), 1);
        assert_eq!(vts.meshes[0].scalars[0].name, "Density");
        assert!(vts.meshes[0].scalars.iter().any(|a| a.name == "Momentum" && a.components == 3));
        assert_eq!(vts.volumes[0].tets.len(), 39 * 31 * 31 * 6);

        // 3. IM-0001-1983.dcm: 64x64 16-bit signed MONOCHROME2 DICOM brain MRI slice.
        let dcm = loader.load(&root.join("IM-0001-1983.dcm")).unwrap();
        assert_eq!(dcm.meshes.len(), 1);
        assert_eq!(dcm.meshes[0].scalars[0].name, "DICOMImage");
        assert_eq!(dcm.meshes[0].scalars[0].values.len(), 64 * 64);

        // 4. QuakeMDL fixtures: armor.mdl (3 skins + QuakeMDL.skin_index), groupskin.mdl, flame_mixed.mdl (animated),
        //    soldier_animations.mdl (multi-clip), and invalid MDL rejection.
        let armor0 = loader.load(&root.join("armor.mdl")).unwrap();
        assert_eq!(armor0.meshes.len(), 1);
        assert_eq!(armor0.meshes[0].triangle_count(), 148);
        assert_eq!(armor0.textures.len(), 1);
        assert_eq!((armor0.textures[0].width, armor0.textures[0].height), (200, 200));
        let mut skin2_opts = BTreeMap::new();
        skin2_opts.insert("QuakeMDL.skin_index".into(), "2".into());
        let armor2 = loader.load_with_options(&root.join("armor.mdl"), None, &skin2_opts).unwrap();
        assert_ne!(armor0.textures[0].rgba8, armor2.textures[0].rgba8, "skin_index=2 must select a different skin");

        let gskin = loader.load(&root.join("groupskin.mdl")).unwrap();
        assert_eq!(gskin.meshes[0].triangle_count(), 12);
        assert_eq!((gskin.textures[0].width, gskin.textures[0].height), (106, 52));

        let mut flame = loader.load(&root.join("flame_mixed.mdl")).unwrap();
        assert!(!flame.morphs.is_empty());
        assert!(!flame.animations.is_empty());
        let p0 = flame.meshes[0].positions.clone();
        assert!(flame.evaluate_animation(&[0], 0.35));
        assert_ne!(p0, flame.meshes[0].positions, "flame_mixed.mdl must animate vertices over time");

        let soldier = loader.load(&root.join("soldier_animations.mdl")).unwrap();
        assert!(soldier.animations.len() >= 2, "soldier_animations.mdl exposes named clips");

        assert!(loader.load(&root.join("invalid.mdl")).is_err());
        assert!(loader.load(&root.join("invalid_version.mdl")).is_err());

        // 5. Point clouds: samplePTS.pts (448 pts), 1.2-with-color.ptx (registered scan + RGB), warsaw_small.las (3000 pts + RGB).
        let pts = loader.load(&root.join("samplePTS.pts")).unwrap();
        assert_eq!(pts.points.len(), 1);
        assert_eq!(pts.points[0].positions.len(), 448);

        let ptx = loader.load(&root.join("1.2-with-color.ptx")).unwrap();
        assert_eq!(ptx.points.len(), 1);
        assert_eq!(ptx.points[0].positions.len(), 15 * 71);
        assert!(ptx.points[0].colors.is_some());
        assert!(ptx.points[0].scalars.iter().any(|s| s.name == "Intensity"));

        let las = loader.load(&root.join("warsaw_small.las")).unwrap();
        assert_eq!(las.points.len(), 1);
        assert_eq!(las.points[0].positions.len(), 3000);
        assert!(las.points[0].colors.is_some());
        assert!(las.points[0].scalars.iter().any(|s| s.name == "Intensity"));
        assert!(las.points[0].scalars.iter().any(|s| s.name == "Classification"));
        assert!(las.points[0].origin[0] > 600_000.0, "LAS UTM coordinates must preserve precision via origin");

        // LASzip-compressed: F3D's TestLAZ sample (LAS 1.2, point format 3 with RGB).
        let laz = loader.load(&root.join("simple.laz")).unwrap();
        assert_eq!(laz.points[0].positions.len(), 1065);
        assert!(laz.points[0].colors.is_some());
    }

    #[test]
    fn batch14_pdal_binary_citygml_vrml_and_directx_fixtures() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data");
        if !root.is_dir() {
            return;
        }
        let loader = ConverterLoader::new();

        // 1. BPF (simple-extra.bpf): 1065 points, Autzen stadium coordinates + Intensity.
        let bpf = loader.load(&root.join("simple-extra.bpf")).unwrap();
        assert_eq!(bpf.points.len(), 1);
        assert_eq!(bpf.points[0].positions.len(), 1065);
        assert!(bpf.points[0].origin[0] > 600_000.0);
        assert!(bpf.points[0].scalars.iter().any(|s| s.name == "Intensity"));

        // 2. TerraScan BIN (20020715-time-color.bin): 1000 points with RGB + Intensity + Classification.
        let bin = loader.load(&root.join("20020715-time-color.bin")).unwrap();
        assert_eq!(bin.points.len(), 1);
        assert_eq!(bin.points[0].positions.len(), 1000);
        assert!(bin.points[0].colors.is_some());
        assert!(bin.points[0].scalars.iter().any(|s| s.name == "Intensity"));

        // 3. Optech CSD (sample.csd): 1000 pulses projected to metric ENU + Intensity.
        let csd = loader.load(&root.join("sample.csd")).unwrap();
        assert_eq!(csd.points.len(), 1);
        assert!(csd.points[0].positions.len() >= 1000);
        assert!(csd.points[0].scalars.iter().any(|s| s.name == "Intensity"));

        // 4. NASA ATM QFIT (10-word.qi): 2000 big-endian 10-word lidar samples.
        let qi = loader.load(&root.join("10-word.qi")).unwrap();
        assert_eq!(qi.points.len(), 1);
        assert_eq!(qi.points[0].positions.len(), 2000);
        assert!(qi.points[0].scalars.iter().any(|s| s.name == "Intensity"));

        // 5. Applanix SBET (autzen_trim.sbet): 110000 trajectory samples with GpsTime.
        let sbet = loader.load(&root.join("autzen_trim.sbet")).unwrap();
        assert_eq!(sbet.points.len(), 1);
        assert_eq!(sbet.points[0].positions.len(), 110_000);
        assert!(sbet.points[0].scalars.iter().any(|s| s.name == "GpsTime"));

        // 6. CityGML (Part-4-Buildings-V4-one.gml): triangulated 3D building polygons.
        let gml = loader.load(&root.join("Part-4-Buildings-V4-one.gml")).unwrap();
        assert!(!gml.meshes.is_empty());
        let gml_tris: usize = gml.meshes.iter().map(|m| m.triangle_count()).sum();
        assert!(gml_tris > 100, "CityGML building should produce >100 triangles, got {gml_tris}");

        // 7. VRML 2.0 (bot2.wrl): multi-part robot with materials and transforms.
        let wrl = loader.load(&root.join("bot2.wrl")).unwrap();
        assert!(wrl.meshes.len() >= 10, "bot2.wrl should have >=10 shapes, got {}", wrl.meshes.len());
        assert!(!wrl.materials.is_empty());

        // 8. DirectX .x (anim_test.x): rigged skinned cylinder with AnimationSet cylinder_test.
        let mut dx = loader.load(&root.join("anim_test.x")).unwrap();
        assert!(!dx.meshes.is_empty());
        assert!(!dx.skins.is_empty(), "anim_test.x should bind SkinWeights");
        assert_eq!(dx.animations.len(), 1);
        assert_eq!(dx.animations[0].name, "cylinder_test");
        let p0 = dx.meshes[0].positions.clone();
        assert!(dx.evaluate_animation(&[0], 0.5));
        assert_ne!(p0, dx.meshes[0].positions, "anim_test.x skinned cylinder must deform at t=0.5");
    }

    #[test]
    fn batch15_netcdf_exodus_ifc_and_alembic_fixtures() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data");
        if !root.is_dir() {
            return;
        }
        let loader = ConverterLoader::new();

        // 1. NetCDF-3 (temperature_grid.nc): 10x10x10 gridded volume with temperature field.
        let nc = loader.load(&root.join("temperature_grid.nc")).unwrap();
        assert_eq!(nc.image_volumes.len(), 1);
        assert_eq!(nc.image_volumes[0].dims, [10, 10, 10]);
        assert_eq!(nc.image_volumes[0].scalars[0].name, "temperature");
        assert!(!nc.meshes.is_empty());

        // 2. EXODUS II fixtures: disk_out_ref.ex2 (HEX8 volume + 9 nodal vars), box.exo & box.g (quad4),
        //    small.ex2, single_timestep.e, negative_range_animated.e.
        let disk = loader.load(&root.join("disk_out_ref.ex2")).unwrap();
        assert_eq!(disk.meshes.len(), 1);
        assert_eq!(disk.volumes.len(), 1);
        assert!(disk.meshes[0].scalars.len() >= 5, "disk_out_ref.ex2 should carry nodal scalars");
        assert!(disk.volumes[0].tets.len() > 10_000);

        for name in ["box.exo", "box.g", "small.ex2", "single_timestep.e", "negative_range_animated.e"] {
            let ex = loader.load(&root.join(name)).unwrap();
            assert!(!ex.meshes.is_empty(), "{name} should produce surface triangles");
            assert!(ex.meshes[0].triangle_count() > 0, "{name} has zero triangles");
        }

        // 3. IFC (IfcOpenHouse_IFC4.ifc): BIM house with multiple styled elements & terrain.
        let ifc = loader.load(&root.join("IfcOpenHouse_IFC4.ifc")).unwrap();
        assert!(ifc.meshes.len() >= 10, "IfcOpenHouse_IFC4.ifc should yield >=10 elements, got {}", ifc.meshes.len());
        let ifc_tris: usize = ifc.meshes.iter().map(|m| m.triangle_count()).sum();
        assert!(ifc_tris > 500, "IfcOpenHouse_IFC4.ifc should produce >500 triangles, got {ifc_tris}");
        assert!(!ifc.materials.is_empty(), "IfcOpenHouse_IFC4.ifc should extract styled materials");

        // 4. Alembic Ogawa fixtures: suzanne.abc, drop.abc (morph anim), xform_anim.abc (xform+morph anim),
        //    monkey_curves.abc (mesh + curves + camera), tetrahedron_non_facevarying_uv.abc, joint1.abc,
        //    plus invalid.abc and invalid_truncated.abc rejection.
        let suz = loader.load(&root.join("suzanne.abc")).unwrap();
        assert_eq!(suz.meshes.len(), 1);
        assert!(suz.meshes[0].triangle_count() > 900);
        assert!(suz.meshes[0].uvs.is_some());
        assert!(suz.meshes[0].normals.is_some());

        let mut drop_s = loader.load(&root.join("drop.abc")).unwrap();
        assert_eq!(drop_s.meshes.len(), 1);
        assert!(!drop_s.morphs.is_empty(), "drop.abc should attach animated P morph binding");
        assert_eq!(drop_s.animations.len(), 1);
        let dp0 = drop_s.meshes[0].positions.clone();
        assert!(drop_s.evaluate_animation(&[0], 1.5));
        assert_ne!(dp0, drop_s.meshes[0].positions, "drop.abc cloth must animate over time");

        let mut xfa = loader.load(&root.join("xform_anim.abc")).unwrap();
        assert!(xfa.meshes.len() >= 3);
        assert_eq!(xfa.animations.len(), 1);
        let t0: Vec<[f64; 16]> = xfa.instances.iter().map(|i| i.transform).collect();
        assert!(xfa.evaluate_animation(&[0], 1.0));
        let t1: Vec<[f64; 16]> = xfa.instances.iter().map(|i| i.transform).collect();
        assert_ne!(t0, t1, "xform_anim.abc transforms must animate over time");

        let mc = loader.load(&root.join("monkey_curves.abc")).unwrap();
        assert!(mc.meshes.iter().any(|m| m.triangle_count() > 900), "monkey_curves.abc must include Suzanne mesh");
        assert!(mc.meshes.iter().any(|m| m.lines.len() > 10_000), "monkey_curves.abc must include curve polylines");
        assert!(!mc.cameras.is_empty(), "monkey_curves.abc should import document camera");

        let tet = loader.load(&root.join("tetrahedron_non_facevarying_uv.abc")).unwrap();
        assert_eq!(tet.meshes.len(), 1);
        assert_eq!(tet.meshes[0].triangle_count(), 4);
        assert!(tet.meshes[0].uvs.is_some());

        let j1 = loader.load(&root.join("joint1.abc")).unwrap();
        assert!(j1.meshes.len() >= 2);
        assert_eq!(j1.animations.len(), 1);

        assert!(loader.load(&root.join("invalid.abc")).is_err());
        assert!(loader.load(&root.join("invalid_truncated.abc")).is_err());
    }

    #[test]
    fn batch16_slpk_vtkhdf_and_vdb_fixtures() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data");
        if !root.is_dir() {
            return;
        }
        let loader = ConverterLoader::new();

        // 1. Esri SLPK (SMALL_AUTZEN_LAS_All.slpk): 106 LEPCC points + Elevation, INTENSITY, CLASS_CODE.
        let slpk = loader.load(&root.join("SMALL_AUTZEN_LAS_All.slpk")).unwrap();
        assert_eq!(slpk.points.len(), 1);
        assert_eq!(slpk.points[0].positions.len(), 106);
        assert!(slpk.points[0].scalars.iter().any(|s| s.name == "Elevation"));
        assert!(slpk.points[0].scalars.iter().any(|s| s.name == "INTENSITY"));
        assert!(slpk.points[0].scalars.iter().any(|s| s.name == "CLASS_CODE"));

        // 2. VTKHDF: blob.vtkhdf (animated PolyData + SpatioTemporalHarmonics),
        //    pdc_sphere_cone.vtkhdf (PartitionedDataSetCollection), amr.vtkhdf (OverlappingAMR).
        let mut blob = loader.load(&root.join("blob.vtkhdf")).unwrap();
        assert_eq!(blob.meshes.len(), 1);
        assert_eq!(blob.meshes[0].positions.len(), 842);
        assert!(blob.meshes[0].scalars.iter().any(|s| s.name == "SpatioTemporalHarmonics"));
        assert!(!blob.morphs.is_empty(), "blob.vtkhdf must attach Steps morph animation");
        assert_eq!(blob.animations.len(), 1);
        let bp0 = blob.meshes[0].positions.clone();
        assert!(blob.evaluate_animation(&[0], 0.5));
        assert_ne!(bp0, blob.meshes[0].positions, "blob.vtkhdf must animate across Steps");

        let pdc = loader.load(&root.join("pdc_sphere_cone.vtkhdf")).unwrap();
        assert_eq!(pdc.meshes.len(), 2, "pdc_sphere_cone.vtkhdf should load Sphere1 + Cone1");
        assert!(pdc.meshes.iter().any(|m| m.normals.is_some()));

        let amr = loader.load(&root.join("amr.vtkhdf")).unwrap();
        assert_eq!(amr.meshes.len(), 3, "amr.vtkhdf should load 1 Level0 + 2 Level1 boxes");
        assert!(amr.meshes[0].scalars.iter().any(|s| s.name == "Gaussian-Pulse"));

        // 3. OpenVDB: icosahedron.vdb (level-set HalfFloat ImageVolume + VDB.downsampling_factor),
        //    sphere_points.vdb (Blosc-LZ4 PointDataGrid with 9,802 points on unit sphere).
        let ico = loader.load(&root.join("icosahedron.vdb")).unwrap();
        assert_eq!(ico.image_volumes.len(), 1);
        assert_eq!(ico.image_volumes[0].dims, [143, 149, 165]);
        let ivals = &ico.image_volumes[0].scalars[0].values;
        assert!(ivals[0] > 0.0, "icosahedron.vdb exterior corner must be +bg, got {}", ivals[0]);
        let center_idx = 71 + 143 * (74 + 149 * 82);
        assert!(ivals[center_idx] < 0.0, "icosahedron.vdb interior center must be -bg, got {}", ivals[center_idx]);
        let mut ds_opts = BTreeMap::new();
        ds_opts.insert("VDB.downsampling_factor".into(), "0.1".into());
        let ico_ds = loader.load_with_options(&root.join("icosahedron.vdb"), None, &ds_opts).unwrap();
        assert_eq!(ico_ds.image_volumes[0].dims, [14, 15, 17]);

        let sp = loader.load(&root.join("sphere_points.vdb")).unwrap();
        assert_eq!(sp.points.len(), 1);
        assert_eq!(sp.points[0].positions.len(), 9802);
        // Verify points lie on the unit sphere (radius ~= 1.0).
        let r0 = glam::Vec3::from(sp.points[0].positions[0]).length();
        assert!((r0 - 1.0).abs() < 0.02, "expected sphere radius ~1.0, got {r0}");
    }
}
