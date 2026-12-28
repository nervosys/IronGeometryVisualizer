fn main() {
    // Windows defaults to a 1 MiB main-thread stack, which debug builds of `clap`'s 130-flag
    // `Cli` parser and `winit`/`egui` frames can exceed. Match Linux/macOS's 8 MiB main stack.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bin=igv=/STACK:8388608");
        // Vulkan pictures use none of these, and loading them delays every start. Windows now loads each on first use.
        for dll in ["opengl32", "d3dcompiler_47", "comdlg32", "uxtheme", "dwmapi", "imm32"] {
            println!("cargo:rustc-link-arg-bin=igv=/DELAYLOAD:{dll}.dll");
        }
        println!("cargo:rustc-link-arg-bin=igv=delayimp.lib");
    }
}
