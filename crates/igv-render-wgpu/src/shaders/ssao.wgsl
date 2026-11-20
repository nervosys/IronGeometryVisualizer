// Screen-space ambient occlusion: normal-oriented hemisphere sampling from the depth buffer.

@group(1) @binding(0) var depth_tex: texture_depth_2d;

struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) i: u32) -> FsOut {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: FsOut;
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}

fn view_pos(px: vec2<i32>) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(depth_tex));
    let q = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    let d = textureLoad(depth_tex, q, 0);
    let uv = (vec2<f32>(q) + 0.5) * frame.viewport.zw;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let p = frame.inv_proj * vec4<f32>(ndc, d, 1.0);
    return p.xyz / p.w;
}

@fragment
fn fs_ssao(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    let d0 = textureLoad(depth_tex, px, 0);
    if (d0 <= 0.0) { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
    let pc = view_pos(px);
    let pr = view_pos(px + vec2<i32>(1, 0));
    let pl = view_pos(px + vec2<i32>(-1, 0));
    let pd = view_pos(px + vec2<i32>(0, 1));
    let pu = view_pos(px + vec2<i32>(0, -1));
    var dx = pr - pc;
    if (abs(pl.z - pc.z) < abs(pr.z - pc.z)) { dx = pc - pl; }
    var dy = pd - pc;
    if (abs(pu.z - pc.z) < abs(pd.z - pc.z)) { dy = pc - pu; }
    var n = normalize(cross(dy, dx));
    if (dot(n, -normalize(pc)) < 0.0) { n = -n; }

    // Deterministic per-pixel rotation (interleaved gradient noise + seed).
    let seed = f32(frame.misc2.w & 1023u);
    let noise = fract(52.9829189 * fract(dot(vec2<f32>(px) + seed * 5.588238, vec2<f32>(0.06711056, 0.00583715))));
    let angle0 = noise * 6.2831853;

    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(n.y) > 0.99) { up = vec3<f32>(1.0, 0.0, 0.0); }
    let tx = normalize(cross(up, n));
    let ty = cross(n, tx);
    let radius = frame.misc3.z;
    var occ = 0.0;
    let count = 16;
    for (var i = 0; i < count; i = i + 1) {
        let fi = f32(i);
        let h = (fi + 0.5) / f32(count);
        let phi = fi * 2.3999632 + angle0;
        let r = sqrt(1.0 - h * h);
        let dir = tx * (cos(phi) * r) + ty * (sin(phi) * r) + n * h;
        let scale = mix(0.1, 1.0, (fi / f32(count)) * (fi / f32(count)));
        let sp = pc + dir * (radius * scale);
        let clip = frame.proj * vec4<f32>(sp, 1.0);
        let ndc = clip.xy / clip.w;
        let spx = vec2<i32>(i32((ndc.x * 0.5 + 0.5) * frame.viewport.x), i32((0.5 - ndc.y * 0.5) * frame.viewport.y));
        let sd = textureLoad(depth_tex, clamp(spx, vec2<i32>(0), vec2<i32>(textureDimensions(depth_tex)) - vec2<i32>(1)), 0);
        if (sd <= 0.0) { continue; }
        let scene = view_pos(spx);
        let bias = radius * 0.03;
        if (scene.z >= sp.z + bias) {
            let range_check = smoothstep(0.0, 1.0, radius / max(abs(pc.z - scene.z), 1e-6));
            occ = occ + range_check;
        }
    }
    let ao = pow(clamp(1.0 - occ / f32(count), 0.0, 1.0), frame.misc3.w);
    return vec4<f32>(ao, 0.0, 0.0, 1.0);
}
