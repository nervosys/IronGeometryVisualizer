// Splats burning down to embers and coming back (`RenderOptions::burns`). Added to splat.wgsl, whose `//#burn` lines
// then count, only while something burns.

struct Burnt {
    /// Movement in view space.
    offset: vec3<f32>,
    /// 0 for the splat as it is, 1 for a dot.
    ember: f32,
    /// How much only the edge of the splat's ellipse is drawn.
    outline: f32,
    /// Added light, and how much it replaces the splat's colour.
    glow: vec4<f32>,
    /// Radius of the dot, and whether it is one of those kept.
    dot_radius: f32,
    keep: f32,
};

fn hash3(i: u32) -> vec3<f32> {
    // PCG in three dimensions (Jarzynski and Olano 2020).
    var v = vec3<u32>(i, i ^ 0x9E3779B9u, i + 0x7F4A7C15u) * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return vec3<f32>(v >> vec3<u32>(8u)) / 16777216.0;
}

fn bell(x: f32, width: f32) -> f32 {
    return exp(-(x * x) / (width * width));
}

fn burn_splat(index: u32, p: vec3<f32>) -> Burnt {
    var out = Burnt(vec3<f32>(0.0), 0.0, 0.0, vec4<f32>(0.0), 0.0, 1.0);
    var most = 0.0;
    let h = hash3(index);
    for (var k = 0u; k < 2u; k++) {
        let at = frame.burns[2u * k];
        let up = frame.burns[2u * k + 1u];
        let age = at.w;
        let reach = up.w;
        let x = distance(p, at.xyz) / max(reach, 1e-9);
        // The edge of the burnt region is ragged.
        if (age < 0.0 || x > 0.85 + 0.12 * h.x) { continue; }
        // The front slows down towards its reach.
        let arrival = -log(1.0 - x) / 0.7;
        let t = age - arrival - 0.15 * h.y;
        if (t < -0.3) { continue; }
        // Burn::DURATION covers the last of these.
        let back = age - 5.0 - 0.75 * arrival - 0.25 * h.y;
        let ember = smoothstep(0.7, 1.5, t) * (1.0 - smoothstep(0.0, 0.8, back));
        let going = smoothstep(0.05, 0.25, t) * (1.0 - smoothstep(0.9, 1.3, t));
        let coming = smoothstep(0.15, 0.4, back) * (1.0 - smoothstep(0.6, 1.0, back));
        let flash = bell(t - 0.1, 0.12);
        let relight = bell(back - 0.5, 0.25);
        let strength = ember + going + coming + flash + relight;
        if (strength <= most) { continue; }
        most = strength;

        let heat = exp(-0.55 * max(t - 0.4, 0.0));
        let hot = mix(vec3<f32>(0.55, 0.09, 0.02), vec3<f32>(1.0, 0.62, 0.22), heat);
        let cyan = vec3<f32>(0.35, 0.95, 1.0);
        let warm = clamp(max(0.8 * flash, max(0.65 * going, ember * (0.1 + 0.9 * h.x * h.x) * (0.25 + 0.75 * heat))), 0.0, 1.0);
        let cold = clamp(max(0.7 * relight, 0.65 * coming), 0.0, 1.0);
        let total = max(warm, cold);
        out.glow = vec4<f32>((hot * warm + cyan * cold) / max(warm + cold, 1e-4), total);

        // Embers rise, each at its own pace, and sway.
        let side = normalize(cross(up.xyz, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(up.x) > 0.7)));
        let rise = reach * 0.03 * (0.3 + 1.2 * h.z) * (1.0 - exp(-0.45 * max(t - 0.35, 0.0)));
        let sway = reach * 0.004 * sin(6.2831853 * h.x + 1.3 * t);
        out.offset = ember * (rise * up.xyz + sway * (side + cross(up.xyz, side) * (2.0 * h.y - 1.0)));
        out.ember = ember;
        out.outline = clamp(max(going, coming), 0.0, 1.0);
        out.dot_radius = reach * 0.00016 * (0.6 + 0.8 * h.z);
        out.keep = select(0.0, 1.0, h.y < 0.5);
    }
    return out;
}
