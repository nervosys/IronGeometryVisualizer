//! The GPU radix sort of gaussian splats against the CPU stable order.

mod common;

use common::*;
use igv_scene::SplatData;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// `grid`: positions on a coarse dyadic grid (exact arithmetic, many exact depth ties); otherwise arbitrary floats.
fn cloud(n: usize, seed: u64, grid: bool) -> SplatData {
    let mut rng = Rng(seed);
    let mut sd = SplatData { name: "cloud".into(), ..Default::default() };
    for _ in 0..n {
        let p = if grid {
            let mut q = [0.0f32; 3];
            for c in &mut q {
                *c = (rng.next() % 33) as f32 / 8.0 - 2.0;
            }
            q
        } else {
            [rng.unit() * 8.0 - 4.0, rng.unit() * 8.0 - 4.0, rng.unit() * 8.0 - 4.0]
        };
        sd.positions.push(p);
        sd.scales.push([0.01; 3]);
        sd.rotations.push([1.0, 0.0, 0.0, 0.0]);
        // A few percent are invisible.
        sd.opacities.push(if rng.next().is_multiple_of(16) { 0.0 } else { 0.5 });
        sd.colors.push([1.0; 3]);
    }
    sd
}

#[test]
fn gpu_order_equals_the_cpu_stable_order() {
    with_renderer(|r| {
        // The camera looks down -z from z = 3 so some splats are behind it (perspective drops them).
        let zrows: [[f32; 4]; 3] = [[0.0, 0.0, 1.0, -3.0], [0.5, -0.25, 1.0, -1.0], [-0.125, 0.25, 0.5, -3.0]];
        let mut ran = false;
        for n in [1usize, 2, 255, 256, 257, 1000, 65_537, 100_003] {
            for (zi, zrow) in zrows.iter().enumerate() {
                for ortho in [false, true] {
                    let sd = cloud(n, 0x9e37_79b9 + n as u64 * 31 + zi as u64, true);
                    let cpu = igv_render_wgpu::__splat_order(&sd, *zrow, ortho);
                    let Some((gpu, _)) = r.__gpu_splat_order(&sd, *zrow, ortho, 1) else {
                        eprintln!("SKIP: no GPU sort support");
                        return;
                    };
                    ran = true;
                    assert_eq!(gpu.len(), cpu.len(), "visible count, n={n} zrow={zrow:?} ortho={ortho}");
                    assert!(gpu == cpu, "order differs, n={n} zrow={zrow:?} ortho={ortho}");
                }
            }
        }
        assert!(ran);
    });
}

#[test]
fn gpu_order_of_arbitrary_floats_is_a_depth_sorted_permutation() {
    with_renderer(|r| {
        // General floats: the GPU may fuse multiply-adds, so depths can differ from the CPU by an ulp or two. The
        // order must still be exactly the CPU order of the depths the GPU would compute, i.e. the same set of splats,
        // sorted back to front with ties by index, up to those ulps.
        for n in [255usize, 257, 100_003] {
            let sd = cloud(n, 77 + n as u64, false);
            let zrow = [0.31f32, -0.17, 0.93, -2.3];
            let cpu = igv_render_wgpu::__splat_order(&sd, zrow, false);
            let Some((gpu, _)) = r.__gpu_splat_order(&sd, zrow, false, 1) else { return };
            let depth = |i: u32| {
                let p = sd.positions[i as usize];
                f64::from(-(zrow[0] * p[0] + zrow[1] * p[1] + zrow[2] * p[2] + zrow[3]))
            };
            assert_eq!(gpu.len(), cpu.len());
            let mut a = gpu.clone();
            let mut b = cpu.clone();
            a.sort_unstable();
            b.sort_unstable();
            let differing = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            // The visible set can differ only for splats whose depth is within rounding of the near plane.
            assert!(differing <= 2, "{differing} splats differ in the visible set");
            for w in gpu.windows(2) {
                let (d0, d1) = (depth(w[0]), depth(w[1]));
                assert!(d0 >= d1 - 1e-5 * d0.abs().max(1.0), "not back to front: {d0} then {d1}");
            }
            let exact = gpu == cpu;
            eprintln!("n={n}: arbitrary floats, bit-exact with CPU order: {exact}");
        }
    });
}
