// GPU stable LSD radix sort of (depth key, splat index) pairs; no subgroup operations.
//
// Pipeline per instance (driven by src/gpu_sort.rs, all dispatches in one compute pass):
//   keys        view-depth key per splat -> kv_a, count of visible splats -> indirect args
//   for each of 4 passes over 8-bit digits:
//     rs_count     per 256-element tile digit histogram -> scan[digit * num_tiles + tile]
//     scan_block   exclusive scan inside 1024-entry blocks (multi-level), block totals to the next level
//     scan_add     add the scanned block totals back down the levels
//     rs_scatter   stable scatter: dest = scan[digit, tile] + rank of the element among equal digits of its tile
// The in-tile rank is exact and deterministic: every thread sets its bit in a per-digit 256-bit mask, the rank is the
// popcount of the lower bits. Ping-pong kv_a -> kv_b -> kv_a -> kv_b, the last pass writes indices to `out`.
//
// Keys are order-preserving float bits of the view depth, so ascending key = nearest first. Splats that the
// CPU path skips (transparent, behind the camera, non-finite) get the maximum key 0xFFFFFFFF, which no visible depth
// can produce; the first pass drops them, and the visible count sets the size of the later passes and of the draw.

struct Params {
    n: u32,
    num_tiles: u32,
    shift: u32,
    dir: u32,        // 0: read kv_a write kv_b, 1: read kv_b write kv_a, 2: read kv_b write out
    out_off: u32,    // element offset of this instance in `out`
    stride: u32,     // vec4s per splat in `sp`
    instance: u32,   // index of this instance's indirect args
    ortho: u32,
    scan_off: u32,   // scan kernels: data offset and length (entries), offset of the block totals
    scan_len: u32,
    sums_off: u32,
    min_alpha_bits: u32,
    zrow: vec4<f32>,
    // Off-screen culling (perspective only): rows 0 and 1 of the view-model matrix; projection terms
    // [0][0], [1][1], [2][0], [2][1]; half the viewport in pixels, the matrix's largest scale, and 1 when enabled.
    xrow: vec4<f32>,
    yrow: vec4<f32>,
    proj: vec4<f32>,
    view: vec4<f32>,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> sp: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> kv_a: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> kv_b: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> scan: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<u32>;
@group(0) @binding(6) var<storage, read_write> indirect: array<atomic<u32>>;

const WG: u32 = 256u;
/// Words per indirect-args slot (gpu_sort.rs has the same).
const SLOT: u32 = 64u;
const INVALID: u32 = 0xFFFFFFFFu;

var<workgroup> vis_count: atomic<u32>;

// Whether the quad vs_splat would draw cannot touch the screen. Its half extent along either axis is at most
// 3 sqrt(trace of the projected covariance), so this drops only splats the vertex shader would discard as well.
fn off_screen(i: u32, pos: vec3<f32>, d: f32) -> bool {
    let c = vec4<f32>(pos, 1.0);
    let t = vec2<f32>(dot(p.xrow, c), dot(p.yrow, c));
    let ndc = (p.proj.xy * t - p.proj.zw * d) / d;
    let lim = 1.3 / p.proj.xy;
    let s = clamp(t / d, -lim, lim);
    let f = p.proj.xy * p.view.xy / d;
    let jacobian2 = f.x * f.x * (1.0 + s.x * s.x) + f.y * f.y * (1.0 + s.y * s.y);
    let sigma = sp[i * p.stride + 1u].w * p.view.z;
    let ext = (3.0 * sqrt(jacobian2 * sigma * sigma + 0.6) + 0.5) / p.view.xy;
    return any(abs(ndc) - ext > vec2<f32>(1.0));
}

@compute @workgroup_size(256)
fn keys(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = gid.x;
    if (li == 0u) { atomicStore(&vis_count, 0u); }
    workgroupBarrier();
    if (i < p.n) {
        let p0 = sp[i * p.stride];
        var key = INVALID;
        if (!(p0.w < bitcast<f32>(p.min_alpha_bits))) {
            let depth = -(p.zrow.x * p0.x + p.zrow.y * p0.y + p.zrow.z * p0.z + p.zrow.w);
            let b = bitcast<u32>(depth);
            let finite = (b & 0x7f800000u) != 0x7f800000u;
            if (finite && (p.ortho != 0u || depth > 0.0) && !(p.view.w != 0.0 && off_screen(i, p0.xyz, depth))) {
                var ob = b | 0x80000000u;
                if ((b & 0x80000000u) != 0u) { ob = ~b; }
                key = ob;
                atomicAdd(&vis_count, 1u);
            }
        }
        kv_a[i] = vec2<u32>(key, i);
    }
    workgroupBarrier();
    if (li == 0u) {
        let c = atomicLoad(&vis_count);
        if (c != 0u) { atomicAdd(&indirect[p.instance * SLOT + 1u], c); }
    }
}

// Start of slice `k`: each holds as many splats as all nearer ones together (splats.rs has the same rule).
fn slice_start(k: u32) -> u32 {
    if (k == 0u) { return 0u; }
    if (k == p.scan_len) { return p.n; }
    return (p.n >> (p.scan_len - k)) & ~63u;
}

// Share the visible splats out over the draws of the slices, whose arguments follow the count.
@compute @workgroup_size(1)
fn slice_args() {
    let visible = atomicLoad(&indirect[p.instance * SLOT + 1u]);
    for (var k = 0u; k < p.scan_len; k++) {
        let first = min(slice_start(k), visible);
        let end = min(slice_start(k + 1u), visible);
        let slot = (p.instance + 1u + k) * SLOT;
        atomicStore(&indirect[slot + 1u], (end - first + 127u) / 128u);
        atomicStore(&indirect[slot + 5u], end - first);
    }
}

// Workgroup counts of the passes after the first, which hold visible splats only: tiles, then scan blocks.
@group(1) @binding(0) var<storage, read_write> groups: array<u32, 6>;

@compute @workgroup_size(1)
fn pass_args() {
    let t = tiles();
    groups = array<u32, 6>(t, 1u, 1u, (t + 3u) / 4u, 1u, 1u);
}

// Entries and tiles of this pass. The first one drops the splats that are not visible.
fn entries() -> u32 {
    if (p.shift == 0u) { return p.n; }
    return atomicLoad(&indirect[p.instance * SLOT + 1u]);
}

fn tiles() -> u32 {
    if (p.shift == 0u) { return p.num_tiles; }
    return max((entries() + 255u) / 256u, 1u);
}

// 256 digits x 256 threads as bit masks: mask[digit * 8 + thread / 32].
var<workgroup> mask: array<atomic<u32>, 2048>;
var<workgroup> sh: array<u32, 256>;

fn load_kv(i: u32) -> vec2<u32> {
    if (p.dir == 0u) { return kv_a[i]; }
    return kv_b[i];
}

// Zero the mask, set this thread's bit when `live`. Returns after a barrier.
fn build_mask(li: u32, digit: u32, live: bool) {
    for (var k = 0u; k < 8u; k++) { atomicStore(&mask[li * 8u + k], 0u); }
    workgroupBarrier();
    if (live) { atomicOr(&mask[digit * 8u + (li >> 5u)], 1u << (li & 31u)); }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn rs_count(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = wid.x * WG + li;
    var live = i < entries();
    var digit = 0u;
    if (live) {
        let key = load_kv(i).x;
        live = key != INVALID;
        digit = (key >> p.shift) & 255u;
    }
    build_mask(li, digit, live);
    // Thread li reports the count of digit li.
    var c = 0u;
    for (var k = 0u; k < 8u; k++) { c += countOneBits(atomicLoad(&mask[li * 8u + k])); }
    scan[li * tiles() + wid.x] = c;
}

@compute @workgroup_size(256)
fn rs_scatter(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = wid.x * WG + li;
    var live = i < entries();
    var kv = vec2<u32>(0u);
    var digit = 0u;
    if (live) {
        kv = load_kv(i);
        live = kv.x != INVALID;
        digit = (kv.x >> p.shift) & 255u;
    }
    build_mask(li, digit, live);
    if (live) {
        let word = li >> 5u;
        var rank = 0u;
        for (var k = 0u; k < word; k++) { rank += countOneBits(atomicLoad(&mask[digit * 8u + k])); }
        rank += countOneBits(atomicLoad(&mask[digit * 8u + word]) & ((1u << (li & 31u)) - 1u));
        let pos = scan[digit * tiles() + wid.x] + rank;
        if (p.dir == 0u) {
            kv_b[pos] = kv;
        } else if (p.dir == 1u) {
            kv_a[pos] = kv;
        } else {
            out[p.out_off + pos] = kv.y;
        }
    }
}

// Exclusive scan of 1024-entry blocks (4 entries per thread); the block total goes to scan[sums_off + block].
@compute @workgroup_size(256)
fn scan_block(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wid.x * 1024u + li * 4u;
    var v: array<u32, 4>;
    var total = 0u;
    for (var k = 0u; k < 4u; k++) {
        var x = 0u;
        if (base + k < p.scan_len) { x = scan[p.scan_off + base + k]; }
        v[k] = total;
        total += x;
    }
    sh[li] = total;
    workgroupBarrier();
    // Hillis-Steele inclusive scan of the thread totals.
    for (var off = 1u; off < WG; off = off << 1u) {
        var add = 0u;
        if (li >= off) { add = sh[li - off]; }
        workgroupBarrier();
        sh[li] += add;
        workgroupBarrier();
    }
    let prefix = sh[li] - total;
    for (var k = 0u; k < 4u; k++) {
        if (base + k < p.scan_len) { scan[p.scan_off + base + k] = v[k] + prefix; }
    }
    if (li == WG - 1u) { scan[p.sums_off + wid.x] = sh[li]; }
}

@compute @workgroup_size(256)
fn scan_add(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let add = scan[p.sums_off + wid.x];
    let base = wid.x * 1024u + li * 4u;
    for (var k = 0u; k < 4u; k++) {
        if (base + k < p.scan_len) { scan[p.scan_off + base + k] += add; }
    }
}
