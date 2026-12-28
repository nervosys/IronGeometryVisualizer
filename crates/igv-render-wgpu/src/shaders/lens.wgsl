// The finished picture as a phone would have filmed it: motion blur and rolling shutter from the way the camera moves,
// and what a small lens and sensor do to light. All in linear light.

struct Params {
    /// Takes a view-space point at `ray`, 1 / distance to where it was a unit of time ago, in clip space.
    back: mat4x4<f32>,
    /// Half the picture's width and height at distance 1; exposure and readout in units of that time.
    half_exposure_readout: vec4<f32>,
    /// near and far of a perspective depth buffer as a / b (1 / distance = depth * x + y); lens strength; seed
    depth_lens_seed: vec4<f32>,
    /// 1: the target encodes sRGB itself; 1: opaque; 1: splats have distances
    flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var smooth_edges: sampler;
@group(0) @binding(3) var depth: texture_depth_2d;
/// Of the splats: 1 / distance by coverage, -, -, coverage.
@group(0) @binding(4) var far: texture_2d<f32>;
@group(0) @binding(5) var glow: texture_2d<f32>;
/// The largest 1 / distance around each 8 x 8 pixels.
@group(0) @binding(6) var around: texture_2d<f32>;

const TAPS: i32 = 12;

struct V { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs_lens(@builtin(vertex_index) i: u32) -> V {
    let c = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return V(vec4<f32>(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0, 0.0, 1.0), c);
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

fn hash(at: vec2<f32>) -> f32 {
    var q = fract(vec3<f32>(at.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

// 1 / distance of what is seen at `uv`.
fn nearness(uv: vec2<f32>) -> f32 {
    let size = vec2<f32>(textureDimensions(depth));
    let at = vec2<i32>(clamp(uv, vec2<f32>(0.0), vec2<f32>(0.9999)) * size);
    let d = textureLoad(depth, at, 0);
    var near = 0.0;
    if (d > 0.0) { near = max(d * p.depth_lens_seed.x + p.depth_lens_seed.y, 0.0); }
    if (p.flags.z != 0u) {
        let s = textureLoad(far, at, 0);
        near = s.r + (1.0 - clamp(s.a, 0.0, 1.0)) * near;
    }
    return near;
}

// How far something at `uv` moves in a unit of time when it is 1 / `near` away.
fn velocity(uv: vec2<f32>, near: f32) -> vec2<f32> {
    let ray = vec3<f32>((uv * 2.0 - 1.0) * vec2<f32>(1.0, -1.0) * p.half_exposure_readout.xy, -1.0);
    let was = p.back * vec4<f32>(ray, near);
    if (was.w <= 1e-4) { return vec2<f32>(0.0); }
    let v = uv - (was.xy / was.w * vec2<f32>(0.5, -0.5) + 0.5);
    // A cut or a very near thing would smear over everything.
    return v * min(1.0, 0.25 / max(length(v), 1e-6));
}

// What is nearest within four tiles: it may pass over a pixel that it does not cover now.
@fragment
fn fs_around(in: V) -> @location(0) vec4<f32> {
    let step = 8.0 / vec2<f32>(textureDimensions(picture));
    var near = 0.0;
    for (var y = -4; y <= 4; y++) {
        for (var x = -4; x <= 4; x++) {
            near = max(near, nearness(in.uv + vec2<f32>(f32(x), f32(y)) * step));
        }
    }
    return vec4<f32>(near, 0.0, 0.0, 1.0);
}

// Bright light alone, blurred, at an eighth of the size: it scatters back from behind the sensor.
@fragment
fn fs_glow(in: V) -> @location(0) vec4<f32> {
    let step = vec2<f32>(f32(textureDimensions(picture).y) / f32(textureDimensions(picture).x), 1.0) / 180.0;
    var sum = vec4<f32>(0.0);
    for (var y = -3; y <= 3; y++) {
        for (var x = -3; x <= 3; x++) {
            let at = vec2<f32>(f32(x), f32(y));
            let w = exp(-dot(at, at) / 5.0);
            let c = to_linear(textureSampleLevel(picture, smooth_edges, in.uv + at * step, 0.0).rgb);
            let bright = max(c.r, max(c.g, c.b));
            sum += vec4<f32>(c * smoothstep(0.65, 1.0, bright), 1.0) * w;
        }
    }
    return vec4<f32>(sum.rgb / sum.a, 1.0);
}

@fragment
fn fs_lens(in: V) -> @location(0) vec4<f32> {
    let strength = p.depth_lens_seed.z;
    let aspect = p.half_exposure_readout.x / p.half_exposure_readout.y;
    // Barrel distortion that keeps the corners where they are, so that nothing outside the picture is needed.
    let c = (in.uv - 0.5) * 2.0;
    let r2 = dot(c * vec2<f32>(aspect, 1.0), c * vec2<f32>(aspect, 1.0)) / (aspect * aspect + 1.0);
    let bend = 0.035 * strength;
    let uv = 0.5 + 0.5 * c * (1.0 + bend * r2) / (1.0 + bend);
    // Red and blue are bent a little less and more than green.
    let fringe = 0.0011 * strength * r2 * c * 0.5;

    let noise = hash(in.pos.xy + p.depth_lens_seed.w * 71.0);
    let exposure = p.half_exposure_readout.z;
    let readout = p.half_exposure_readout.w;
    let moving = exposure + readout > 0.0;
    var most = vec2<f32>(0.0);
    if (moving) { most = velocity(uv, textureSampleLevel(around, smooth_edges, uv, 0.0).r); }
    // As many samples as the blur is long in pixels.
    let taps = clamp(i32(ceil(length(most * exposure * vec2<f32>(textureDimensions(picture))))), 1, TAPS);
    var rgb = vec3<f32>(0.0);
    var a = 0.0;
    for (var i = 0; i < taps; i++) {
        var when = 0.5;
        if (taps > 1) { when = (f32(i) + noise) / f32(taps); }
        var at = uv;
        if (moving) {
            // At that moment the nearest thing around may have been here. If it was not, what is there says how it moves.
            let s = readout * uv.y + exposure * when;
            let there = uv - most * s;
            at = uv - velocity(there, nearness(there)) * s;
        }
        let g = textureSampleLevel(picture, smooth_edges, at, 0.0);
        var s = g.rgb;
        if (strength > 0.0) {
            s.r = textureSampleLevel(picture, smooth_edges, at - fringe, 0.0).r;
            s.b = textureSampleLevel(picture, smooth_edges, at + fringe, 0.0).b;
        }
        rgb += to_linear(s);
        a += g.a;
    }
    rgb /= f32(taps);
    a /= f32(taps);
    if (strength > 0.0) {
        rgb += textureSampleLevel(glow, smooth_edges, uv, 0.0).rgb * vec3<f32>(0.16, 0.05, 0.02) * strength;
        rgb *= 1.0 - 0.18 * strength * r2 * r2;
        // Shot noise: it grows with the root of the light, over a floor from reading the sensor.
        let grain = noise + hash(in.pos.yx + p.depth_lens_seed.w * 113.0 + 17.0) - 1.0;
        rgb += grain * strength * sqrt(rgb * 0.0009 + 0.000004);
    }
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (p.flags.x == 0u) { rgb = to_srgb(rgb); }
    return vec4<f32>(rgb, select(a, 1.0, p.flags.y != 0u));
}
