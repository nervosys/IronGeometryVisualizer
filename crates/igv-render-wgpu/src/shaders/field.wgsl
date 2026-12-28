// Marches rays through a neural radiance field. The code before this, made for the field at hand, has its sizes
// (LEVELS, WIDTH, INPUTS, GRIDS), its LEVEL table and the networks `density_net` and `color_net`.

struct Field {
    from_view: mat4x4<f32>,
    origin: vec4<f32>,      // corner of the cube the grid spans; its size
    clip_min: vec4<f32>,    // where to draw; smallest step
    clip_max: vec4<f32>,    // largest step
    steps: vec4<f32>,       // step growth, ln(1 + growth), 1 when colours are exponentials, pixels per sample
};

@group(1) @binding(0) var<uniform> field: Field;
@group(1) @binding(1) var<storage, read> grid: array<u32>;
@group(1) @binding(2) var<storage, read> weights: array<mat4x4<f32>>;
@group(1) @binding(3) var<storage, read> occupied: array<u32>;
@group(1) @binding(4) var depth_tex: texture_depth_2d;

// Trained numbers at `p` (0 to 1 over the cube), blended between the 8 vertices around it on every level.
fn encode(p: vec3<f32>) -> array<vec4<f32>, INPUTS> {
    var x: array<vec4<f32>, INPUTS>;
    for (var l = 0u; l < LEVELS; l++) {
        let level = LEVEL[l];
        let q = p * bitcast<f32>(level.w) + 0.5;
        let cell = vec3<u32>(vec3<i32>(floor(q)));
        let f = fract(q);
        var a = vec4<f32>(0.0);
        var b = vec4<f32>(0.0);
        for (var k = 0u; k < 8u; k++) {
            let o = vec3<u32>(k & 1u, (k >> 1u) & 1u, k >> 2u);
            let c = cell + o;
            let w = select(1.0 - f, f, o == vec3<u32>(1u));
            let hash = c.x ^ (c.y * 2654435761u) ^ (c.z * 805459861u);
            let direct = c.x + level.z * (c.y + level.z * c.z);
            let at = (level.x + select(hash, direct, level.z > 0u) % level.y) * (WIDTH / 2u);
            let share = w.x * w.y * w.z;
            if (WIDTH == 2u) {
                a += share * vec4<f32>(unpack2x16float(grid[at]), 0.0, 0.0);
            } else {
                a += share * vec4<f32>(unpack2x16float(grid[at]), unpack2x16float(grid[at + 1u]));
            }
            if (WIDTH == 8u) {
                b += share * vec4<f32>(unpack2x16float(grid[at + 2u]), unpack2x16float(grid[at + 3u]));
            }
        }
        if (WIDTH == 2u) {
            if ((l & 1u) == 0u) { x[l / 2u] = a; } else { x[l / 2u] += a.zwxy; }
        } else if (WIDTH == 4u) {
            x[l] = a;
        } else {
            x[2u * l] = a;
            x[2u * l + 1u] = b;
        }
    }
    return x;
}

// Four bands of real spherical harmonics.
fn harmonics(d: vec3<f32>) -> array<vec4<f32>, 4> {
    let s = d * d;
    return array<vec4<f32>, 4>(
        vec4<f32>(0.2820948, vec3<f32>(-d.y, d.z, -d.x) * 0.4886025),
        vec4<f32>(1.0925484 * d.x * d.y, -1.0925484 * d.y * d.z, 0.9461747 * s.z - 0.31539157, -1.0925484 * d.x * d.z),
        vec4<f32>(
            0.5462742 * (s.x - s.y),
            0.5900436 * d.y * (s.y - 3.0 * s.x),
            2.8906114 * d.x * d.y * d.z,
            0.4570458 * d.y * (1.0 - 5.0 * s.z),
        ),
        vec4<f32>(
            0.37317634 * d.z * (5.0 * s.z - 3.0),
            0.4570458 * d.x * (1.0 - 5.0 * s.z),
            1.4453057 * d.z * (s.x - s.y),
            0.5900436 * d.x * (3.0 * s.y - s.x),
        ),
    );
}

fn is_occupied(p: vec3<f32>, m: u32) -> bool {
    let c = vec3<i32>(floor(((p - 0.5) / f32(1u << m) + 0.5) * 128.0));
    if (any(c < vec3<i32>(0)) || any(c > vec3<i32>(127))) { return false; }
    let i = u32(c.x + 128 * (c.y + 128 * c.z));
    return ((occupied[m * 65536u + (i >> 5u)] >> (i & 31u)) & 1u) == 1u;
}

// Samples lie one step apart, counted from the eye: `count_at` is how many steps reach `t`, `reach` undoes it. The step is
// fixed near the eye, then grows with the distance, and is fixed again once it is as large as an occupancy cell.
fn count_at(t: f32) -> f32 {
    let lo = field.clip_min.w;
    let hi = field.clip_max.w;
    let ln = field.steps.y;
    if (ln == 0.0) { return t / lo; }
    let near = lo / ln;
    let far = hi / ln;
    if (t <= near) { return (t - near) / lo; }
    if (t <= far) { return log(t / near) / ln; }
    return log(hi / lo) / ln + (t - far) / hi;
}

fn reach(n: f32) -> f32 {
    let lo = field.clip_min.w;
    let hi = field.clip_max.w;
    let ln = field.steps.y;
    if (ln == 0.0) { return n * lo; }
    let last = log(hi / lo) / ln;
    if (n <= 0.0) { return lo / ln + n * lo; }
    if (n <= last) { return lo / ln * exp(n * ln); }
    return hi / ln + (n - last) * hi;
}

fn inverse(d: vec3<f32>) -> vec3<f32> {
    return 1.0 / select(d, vec3<f32>(1e-12), abs(d) < vec3<f32>(1e-12));
}

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn view_point(ndc: vec2<f32>, z: f32) -> vec3<f32> {
    let p = frame.inv_proj * vec4<f32>(ndc, z, 1.0);
    return p.xyz / p.w;
}

// The colour along the pixel's ray up to the opaque surfaces: premultiplied, in display values.
@fragment
fn fs_field(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let pos = min(at.xy * field.steps.w, frame.viewport.xy - 0.5);
    let ndc = vec2<f32>(pos.x * frame.viewport.z * 2.0 - 1.0, 1.0 - pos.y * frame.viewport.w * 2.0);
    let near = view_point(ndc, 1.0);
    let along = normalize(view_point(ndc, 0.5) - near);
    // Perspective rays start at the eye, others on the near plane.
    let start = select(near, vec3<f32>(0.0), frame.proj[3][3] == 0.0);
    let o = (field.from_view * vec4<f32>(start, 1.0)).xyz;
    let v = (field.from_view * vec4<f32>(along, 0.0)).xyz;
    // Field units per view unit.
    let unit = length(v);
    let d = v / unit;
    let inv = inverse(d);
    let a = (field.clip_min.xyz - o) * inv;
    let b = (field.clip_max.xyz - o) * inv;
    let enter = min(a, b);
    let leave = max(a, b);
    var end = min(min(leave.x, leave.y), leave.z);
    let z = textureLoad(depth_tex, vec2<i32>(pos), 0);
    if (z > 0.0) { end = min(end, dot(view_point(ndc, z) - start, along) * unit); }

    let last = GRIDS - 1u;
    let bands = harmonics(d);
    var n = count_at(max(max(max(enter.x, enter.y), enter.z), 0.0) + 1e-5);
    var color = vec3<f32>(0.0);
    var alpha = 0.0;
    var waiting = 0.0;
    for (var i = 0u; i < 4096u; i++) {
        // Skip what is empty first, so that neighbouring pixels run the networks together.
        var t = 0.0;
        var p = o;
        for (var j = 0u; j < 1024u; j++) {
            t = reach(n);
            if (t >= end) { break; }
            p = o + d * t;
            let off = abs(p - 0.5);
            var m = u32(clamp(i32(floor(log2(max(max(off.x, off.y), off.z)))) + 2, 0, i32(last)));
            if (is_occupied(p, m)) { break; }
            // On to the far side of the largest empty cell around here.
            while (m < last && !is_occupied(p, m + 1u)) { m++; }
            let cells = 128.0 / f32(1u << m);
            let q = (p - 0.5) * cells;
            let walls = (floor(q + 0.5 + 0.5 * sign(d)) - q) * inv / cells;
            n += ceil(max(count_at(t + max(min(min(walls.x, walls.y), walls.z), 0.0)) - n, 0.5));
        }
        if (t >= end) { break; }
        let out = density_net(encode((p - field.origin.xyz) / field.origin.w));
        n += 1.0;
        let w = (1.0 - exp(-exp(out[0].x) * (reach(n) - t))) * (1.0 - alpha);
        alpha += w;
        // Colours cost several times what densities do. Samples that hardly show pass their share on to the next one.
        waiting += w;
        if (waiting > 0.004) {
            let raw = color_net(array<vec4<f32>, 8>(out[0], out[1], out[2], out[3], bands[0], bands[1], bands[2], bands[3]));
            let light = select(1.0 / (1.0 + exp(-raw)), exp(clamp(raw, vec3<f32>(-10.0), vec3<f32>(10.0))), field.steps.z > 0.0);
            color += light * waiting;
            waiting = 0.0;
        }
        if (alpha > 0.99) { break; }
    }
    if (alpha - waiting < 0.002) { return vec4<f32>(0.0); }
    // What still waits takes the colour of the rest.
    color *= alpha / (alpha - waiting);
    if (alpha > 0.99) { return vec4<f32>(color / alpha, 1.0); }
    return vec4<f32>(color, alpha);
}
