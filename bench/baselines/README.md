# Benchmark Baselines & Regression Gate

Machine-readable baselines for `igv-bench` (PLAN.md §4 / M4).

## Baselines

- `rtx3090ti_win64.json` — Windows 11 x64, NVIDIA GeForce RTX 3090 Ti (Vulkan), release build (`--no-default-features --features window,rtx`), 1920×1080, min of 5 fresh-process runs (`igv` cold start + load + first frame + PNG write).

## Running the 5% Regression Gate

Build the release `igv` binary first, then run the gate on a quiet machine:

```sh
cargo build -p igv-cli --release --no-default-features --features window,rtx -j 2
cargo run -p igv-bench --release -j 2 -- --runs 5 --skip-f3d --check-baseline bench/baselines/rtx3090ti_win64.json
```

`igv-bench` exits non-zero if `install_mb`, `min_ms`, or median `peak_mb` regresses by more than `--max-regression-pct` (default `5.0`).

To compare against F3D 4.0.1 and refresh a baseline after intentional improvements:

```sh
cargo run -p igv-bench --release -j 2 -- --runs 5 --save-baseline bench/baselines/rtx3090ti_win64.json
```

## Interactive GPU Microbenchmarks (1920×1080)

- **wgpu PBR raster orbit**:
  ```sh
  cargo test -p igv-render-wgpu --release orbit_frame_time_bench -j 2 -- --ignored --nocapture
  ```
- **RTX hardware path tracing (orbit 2 spp + progressive 2→64 spp + 0-ray toggle)**:
  ```sh
  cargo test -p igv-render-rtx --release --test rtx rtx_interactive_and_progressive_bench -j 2 -- --ignored --nocapture
  ```
