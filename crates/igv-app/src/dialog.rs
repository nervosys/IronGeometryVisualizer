//! Native OS file picker for F3D's `open_file_dialog` command, with no external dialog crates.

/// Open a native multi-file open dialog and return the chosen paths (empty if the user cancelled).
pub fn pick_files() -> Result<Vec<String>, String> {
    pick_files_platform()
}

/// Parse the null-separated UTF-16 buffer returned by Win32 `GetOpenFileNameW` with `OFN_ALLOWMULTISELECT`.
/// Single selection: `["C:\\dir\\file.stl", ""]` -> `["C:\\dir\\file.stl"]`.
/// Multi selection: `["C:\\dir", "a.stl", "b.obj", ""]` -> `["C:\\dir\\a.stl", "C:\\dir\\b.obj"]`.
/// Pure parsing, so it is built (and unit-tested) on every platform; only the Windows picker calls it.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn parse_win32_file_buffer(buf: &[u16]) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    while start < buf.len() {
        let Some(rel) = buf[start..].iter().position(|&c| c == 0) else {
            break;
        };
        if rel == 0 {
            break;
        }
        parts.push(String::from_utf16_lossy(&buf[start..start + rel]));
        start += rel + 1;
    }
    match parts.as_slice() {
        [] => Vec::new(),
        [single] => vec![single.clone()],
        [dir, rest @ ..] => {
            let base = std::path::Path::new(dir);
            rest.iter().map(|f| base.join(f).to_string_lossy().into_owned()).collect()
        }
    }
}

#[cfg(windows)]
fn pick_files_platform() -> Result<Vec<String>, String> {
    use std::ffi::c_void;

    const OFN_ALLOWMULTISELECT: u32 = 0x0000_0200;
    const OFN_PATHMUSTEXIST: u32 = 0x0000_0800;
    const OFN_FILEMUSTEXIST: u32 = 0x0000_1000;
    const OFN_NOCHANGEDIR: u32 = 0x0000_0008;
    const OFN_EXPLORER: u32 = 0x0008_0000;

    #[repr(C)]
    struct OpenFileNameW {
        l_struct_size: u32,
        hwnd_owner: isize,
        h_instance: isize,
        lpstr_filter: *const u16,
        lpstr_custom_filter: *mut u16,
        n_max_cust_filter: u32,
        n_filter_index: u32,
        lpstr_file: *mut u16,
        n_max_file: u32,
        lpstr_file_title: *mut u16,
        n_max_file_title: u32,
        lpstr_initial_dir: *const u16,
        lpstr_title: *const u16,
        flags: u32,
        n_file_offset: u16,
        n_file_extension: u16,
        lpstr_def_ext: *const u16,
        l_cust_data: isize,
        lpfn_hook: *const c_void,
        lp_template_name: *const u16,
        pv_reserved: *mut c_void,
        dw_reserved: u32,
        flags_ex: u32,
    }

    #[link(name = "comdlg32")]
    unsafe extern "system" {
        fn GetOpenFileNameW(lpofn: *mut OpenFileNameW) -> i32;
        fn CommDlgExtendedError() -> u32;
    }

    let filter: Vec<u16> = "3D Models, Data & Images\0*.stl;*.obj;*.ply;*.gltf;*.glb;*.step;*.stp;*.iges;*.igs;*.brep;*.vtk;*.vtp;*.vtu;*.vti;*.vtr;*.vts;*.vtm;*.vtkhdf;*.mhd;*.mha;*.nrrd;*.nhdr;*.dcm;*.mdl;*.pts;*.ptx;*.las;*.bpf;*.bin;*.csd;*.qi;*.sbet;*.slpk;*.gml;*.wrl;*.vrml;*.x;*.nc;*.cdf;*.ncdf;*.e;*.ex2;*.exo;*.g;*.ifc;*.abc;*.vdb;*.usd;*.usda;*.usdc;*.usdz;*.fbx;*.dae;*.3ds;*.3mf;*.dxf;*.off;*.pcd;*.splat;*.spz;*.png;*.jpg;*.jpeg;*.bmp;*.tga;*.webp;*.tif;*.tiff;*.hdr;*.exr\0All Files (*.*)\0*.*\0\0"
        .encode_utf16()
        .collect();
    let title: Vec<u16> = "Open 3D File\0".encode_utf16().collect();
    let mut file_buf = vec![0u16; 65536];
    let mut ofn = OpenFileNameW {
        l_struct_size: std::mem::size_of::<OpenFileNameW>() as u32,
        hwnd_owner: 0,
        h_instance: 0,
        lpstr_filter: filter.as_ptr(),
        lpstr_custom_filter: std::ptr::null_mut(),
        n_max_cust_filter: 0,
        n_filter_index: 1,
        lpstr_file: file_buf.as_mut_ptr(),
        n_max_file: file_buf.len() as u32,
        lpstr_file_title: std::ptr::null_mut(),
        n_max_file_title: 0,
        lpstr_initial_dir: std::ptr::null(),
        lpstr_title: title.as_ptr(),
        flags: OFN_EXPLORER | OFN_ALLOWMULTISELECT | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
        n_file_offset: 0,
        n_file_extension: 0,
        lpstr_def_ext: std::ptr::null(),
        l_cust_data: 0,
        lpfn_hook: std::ptr::null(),
        lp_template_name: std::ptr::null(),
        pv_reserved: std::ptr::null_mut(),
        dw_reserved: 0,
        flags_ex: 0,
    };

    // SAFETY: `ofn` and all pointed UTF-16 buffers stay alive and valid across the synchronous dialog call.
    let ok = unsafe { GetOpenFileNameW(&mut ofn) };
    if ok == 0 {
        let err = unsafe { CommDlgExtendedError() };
        if err == 0 {
            return Ok(Vec::new()); // user cancelled
        }
        return Err(format!("open file dialog failed (commdlg error 0x{err:x})"));
    }
    Ok(parse_win32_file_buffer(&file_buf))
}

#[cfg(target_os = "macos")]
fn pick_files_platform() -> Result<Vec<String>, String> {
    let out = std::process::Command::new("osascript")
        .args([
            "-e",
            "set fs to choose file with multiple selections allowed\nset out to \"\"\nrepeat with f in fs\nset out to out & POSIX path of f & linefeed\nend repeat\nreturn out",
        ])
        .output()
        .map_err(|e| format!("osascript failed: {e}"))?;
    if !out.status.success() {
        return Ok(Vec::new());
    }
    Ok(String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.is_empty()).map(String::from).collect())
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pick_files_platform() -> Result<Vec<String>, String> {
    let try_cmd = |prog: &str, args: &[&str]| -> Option<Result<Vec<String>, String>> {
        match std::process::Command::new(prog).args(args).output() {
            Ok(out) => {
                if !out.status.success() {
                    return Some(Ok(Vec::new()));
                }
                let paths =
                    String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.is_empty()).map(String::from).collect();
                Some(Ok(paths))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => Some(Err(format!("{prog} failed: {e}"))),
        }
    };
    try_cmd("zenity", &["--file-selection", "--multiple", "--separator=\n"])
        .or_else(|| try_cmd("kdialog", &["--getopenfilename", ".", "--multiple", "--separate-output"]))
        .unwrap_or_else(|| Err("no file dialog helper found (install zenity or kdialog)".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_win32_single_and_multi_select_buffers() {
        let single: Vec<u16> = "C:\\models\\bunny.stl\0\0".encode_utf16().collect();
        assert_eq!(parse_win32_file_buffer(&single), vec!["C:\\models\\bunny.stl"]);

        let multi: Vec<u16> = "C:\\models\0a.stl\0b.obj\0\0".encode_utf16().collect();
        let got = parse_win32_file_buffer(&multi);
        assert_eq!(got.len(), 2);
        assert!(got[0].ends_with("a.stl"));
        assert!(got[1].ends_with("b.obj"));

        let empty = vec![0u16; 4];
        assert!(parse_win32_file_buffer(&empty).is_empty());
    }
}
