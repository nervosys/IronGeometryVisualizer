// Mesh vertex + PBR fragment shaders (opaque / mask and weighted-blended OIT entry points).

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>,   // metallic, roughness, alpha cutoff, normal scale
    extra: vec4<f32>,    // clearcoat, clearcoat roughness, occlusion strength, ior
    flags: vec4<u32>,    // alpha_mode, has_base, has_mr, has_normal
    flags2: vec4<u32>,   // has_occ, has_emissive, double_sided, unlit
    uv_xf: array<vec4<f32>, 10>, // KHR_texture_transform rows per slot: base, mr, normal, occ, emissive
};

// Global `--textures-transform` affine transform (identity when unset).
fn global_uv(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        frame.tex_xf0.x * uv.x + frame.tex_xf0.y * uv.y + frame.tex_xf0.z,
        frame.tex_xf1.x * uv.x + frame.tex_xf1.y * uv.y + frame.tex_xf1.z,
    );
}

// glTF KHR_texture_transform: uv' = T * R * S * global_uv(uv), prebuilt on the CPU as a 2x3 matrix.
fn xf_uv(slot: u32, uv: vec2<f32>) -> vec2<f32> {
    let u = global_uv(uv);
    let r0 = mat.uv_xf[2u * slot];
    let r1 = mat.uv_xf[2u * slot + 1u];
    return vec2<f32>(r0.x * u.x + r0.y * u.y + r0.z, r1.x * u.x + r1.y * u.y + r1.z);
}

@group(1) @binding(0) var env_cube: texture_cube<f32>;
@group(1) @binding(1) var samp_clamp: sampler;
@group(1) @binding(2) var brdf_lut: texture_2d<f32>;
@group(1) @binding(3) var shadow_map: texture_depth_2d;
@group(1) @binding(4) var shadow_samp: sampler_comparison;
@group(1) @binding(5) var ao_tex: texture_2d<f32>;
@group(1) @binding(6) var cmap_lut: texture_2d<f32>;
@group(1) @binding(7) var ov_base: texture_2d<f32>;
@group(1) @binding(8) var ov_mr: texture_2d<f32>;
@group(1) @binding(9) var ov_normal: texture_2d<f32>;
@group(1) @binding(10) var ov_emis: texture_2d<f32>;
@group(1) @binding(11) var ov_matcap: texture_2d<f32>;

@group(2) @binding(0) var<uniform> mat: Material;
@group(2) @binding(1) var t_base: texture_2d<f32>;
@group(2) @binding(2) var t_mr: texture_2d<f32>;
@group(2) @binding(3) var t_normal: texture_2d<f32>;
@group(2) @binding(4) var t_occ: texture_2d<f32>;
@group(2) @binding(5) var t_emis: texture_2d<f32>;
@group(2) @binding(6) var samp: sampler;

@group(3) @binding(0) var<storage, read> scalars: array<f32>;

struct VIn {
    @builtin(vertex_index) vid: u32,
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) m0: vec4<f32>,
    @location(6) m1: vec4<f32>,
    @location(7) m2: vec4<f32>,
    @location(8) m3: vec4<f32>,
    @location(9) n0: vec4<f32>,
    @location(10) n1: vec4<f32>,
    @location(11) n2: vec4<f32>,
    @location(12) misc: vec4<u32>,
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) vpos: vec3<f32>,
    @location(1) vnormal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) @interpolate(flat) flags: u32,
    @location(6) scalar: f32,
    @location(7) dcol: vec3<f32>,
};

@vertex
fn vs_main(in: VIn) -> VOut {
    let mv = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let vp = mv * vec4<f32>(in.pos, 1.0);
    var o: VOut;
    o.clip = frame.proj * vp;
    o.vpos = vp.xyz;
    o.vnormal = mat3x3<f32>(in.n0.xyz, in.n1.xyz, in.n2.xyz) * in.normal;
    let tm = mat3x3<f32>(in.m0.xyz, in.m1.xyz, in.m2.xyz);
    o.tangent = vec4<f32>(tm * in.tangent.xyz, in.tangent.w);
    o.uv = in.uv;
    o.color = in.color;
    o.flags = in.misc.x;
    o.scalar = 0.0;
    o.dcol = vec3<f32>(0.5);
    if ((in.misc.x & 2u) != 0u) {
        o.scalar = scalars[in.vid];
        // Direct scalars are decoded per vertex: the packed bits must not be interpolated.
        if (has_flag(FLAG_SCALAR_DIRECT) && o.scalar > -3.0e38) {
            o.dcol = direct_rgb(o.scalar);
        }
    }
    return o;
}

fn d_ggx(no_h: f32, a: f32) -> f32 {
    let a2 = a * a;
    let f = no_h * no_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * f * f);
}

fn v_smith_ggx_correlated(no_v: f32, no_l: f32, a: f32) -> f32 {
    let a2 = a * a;
    let gv = no_l * sqrt(no_v * no_v * (1.0 - a2) + a2);
    let gl = no_v * sqrt(no_l * no_l * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

fn f_schlick(f0: vec3<f32>, v_o_h: f32) -> vec3<f32> {
    let f = pow(clamp(1.0 - v_o_h, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * f;
}

fn sh_irradiance(n: vec3<f32>) -> vec3<f32> {
    let x = n.x;
    let y = n.y;
    let z = n.z;
    return frame.sh[0].rgb * 0.282095
        + frame.sh[1].rgb * (0.488603 * y)
        + frame.sh[2].rgb * (0.488603 * z)
        + frame.sh[3].rgb * (0.488603 * x)
        + frame.sh[4].rgb * (1.092548 * x * y)
        + frame.sh[5].rgb * (1.092548 * y * z)
        + frame.sh[6].rgb * (0.315392 * (3.0 * z * z - 1.0))
        + frame.sh[7].rgb * (1.092548 * x * z)
        + frame.sh[8].rgb * (0.546274 * (x * x - y * y));
}

fn shadow_factor(vpos: vec3<f32>, n: vec3<f32>, no_l: f32) -> f32 {
    let slope = clamp(1.0 - no_l, 0.0, 1.0);
    let p = vpos + n * (frame.misc3.x * (1.5 + 2.0 * slope));
    let lc = frame.shadow_from_view * vec4<f32>(p, 1.0);
    let ndc = lc.xyz / lc.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let texel = 1.0 / 2048.0;
    let bias = frame.misc3.y;
    var sum = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            sum = sum + textureSampleCompareLevel(shadow_map, shadow_samp, uv + vec2<f32>(f32(i), f32(j)) * texel, ndc.z + bias);
        }
    }
    return sum / 9.0;
}

fn shade(in: VOut, front: bool, fragpos: vec4<f32>) -> vec4<f32> {
    // Derivatives and texture samples first (uniform control flow).
    let dpx = dpdx(in.vpos);
    let dpy = dpdy(in.vpos);
    let guv = global_uv(in.uv);
    // Normal-map UV derivatives (after the normal slot's texture transform) for the derived tangent frame.
    let nuv = xf_uv(2u, in.uv);
    var uvx = dpdx(nuv);
    var uvy = dpdy(nuv);
    if (has_flag(FLAG_OV_NORMAL_TEX)) {
        // Override normal map: global transform only (no per-material KHR_texture_transform).
        uvx = dpdx(guv);
        uvy = dpdy(guv);
    }

    let t_base_s = textureSample(t_base, samp, xf_uv(0u, in.uv));
    let t_mr_s = textureSample(t_mr, samp, xf_uv(1u, in.uv));
    let t_nrm_s = textureSample(t_normal, samp, xf_uv(2u, in.uv));
    let t_occ_s = textureSample(t_occ, samp, xf_uv(3u, in.uv));
    let t_emis_s = textureSample(t_emis, samp, xf_uv(4u, in.uv));
    // Override textures (`--texture-*`); sampled with global `--textures-transform` UVs.
    let o_base_s = textureSample(ov_base, samp, guv);
    let o_mr_s = textureSample(ov_mr, samp, guv);
    let o_nrm_s = textureSample(ov_normal, samp, guv);
    let o_emis_s = textureSample(ov_emis, samp, guv);

    let ortho = has_flag(FLAG_ORTHO);
    var V = normalize(-in.vpos);
    if (ortho) { V = vec3<f32>(0.0, 0.0, 1.0); }

    // Base colour.
    var base_s = t_base_s;
    var has_base = mat.flags.y != 0u;
    if (has_flag(FLAG_OV_BASE_TEX)) {
        base_s = o_base_s;
        has_base = true;
    }
    var base = mat.base_color * in.color;
    if (has_base) { base = base * base_s; }
    var alpha = base.a;
    if (mat.flags.x == 0u) { alpha = 1.0; }
    if (mat.flags.x == 1u) {
        if (base.a < mat.params.z) { discard; }
        alpha = 1.0;
    }
    if (has_flag(FLAG_OPACITY)) { alpha = alpha * frame.override_color.a; }
    let mat_unlit = mat.flags2.w != 0u && !has_flag(FLAG_FORCE_LIT);
    let is_unlit = mat_unlit || has_flag(FLAG_FORCE_UNLIT);
    var albedo = base.rgb;
    if (mat_unlit) {
        // F3D/VTK treat the unlit colour (factor x vertex colour) as display-referred: it is written to the
        // framebuffer as-is, so it must be sRGB-decoded here to survive the final sRGB encode.
        var c = srgb_decode(clamp(mat.base_color.rgb * in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
        if (has_base) { c = c * base_s.rgb; }
        albedo = c;
    }
    if (has_flag(FLAG_OVERRIDE_COLOR)) { albedo = frame.override_color.rgb; }
    if (has_flag(FLAG_CHECKER)) {
        // 8 x 8 squares per unit of UV space.
        let cell = floor(guv * 8.0);
        let k = (cell.x + cell.y) - 2.0 * floor((cell.x + cell.y) * 0.5);
        albedo = mix(vec3<f32>(0.8), vec3<f32>(0.1), k);
    }

    var metallic = mat.params.x;
    var roughness = mat.params.y;
    var mr_s = t_mr_s;
    var has_mr = mat.flags.z != 0u;
    var occ_s = t_occ_s.r;
    var has_occ = mat.flags2.x != 0u;
    if (has_flag(FLAG_OV_MR_TEX)) {
        // ORM: R occlusion, G roughness, B metallic.
        mr_s = o_mr_s;
        has_mr = true;
        occ_s = o_mr_s.r;
        has_occ = true;
    }
    if (has_mr) {
        roughness = roughness * mr_s.g;
        metallic = metallic * mr_s.b;
    }
    if (has_flag(FLAG_OVERRIDE_METALLIC)) { metallic = frame.override_mr.x; }
    if (has_flag(FLAG_OVERRIDE_ROUGHNESS)) { roughness = frame.override_mr.y; }

    // Scalar colouring replaces the base colour (still lit, dielectric).
    if (has_flag(FLAG_SCALAR) && (in.flags & 2u) != 0u) {
        if (in.scalar < -3.0e38) {
            albedo = vec3<f32>(0.5);
        } else if (has_flag(FLAG_SCALAR_DIRECT)) {
            albedo = in.dcol;
        } else {
            albedo = textureSampleLevel(cmap_lut, samp_clamp, lut_uv(scalar_t(in.scalar)), 0.0).rgb;
        }
        // modulate_scalars (emissive.w): the base colour texture shows through the colour map (LIC). The factor
        // follows the texture's display value, 0.3 for black to 1.2 for white, so a mid-grey texture keeps most of
        // the colour.
        if (mat.emissive.w != 0.0 && has_base) { albedo = albedo * (0.3 + 0.9 * srgb_encode(base_s.rgb)); }
        // Non-certified Physicality field status: desaturate slightly and overlay 45-degree screen-space hatching.
        if (has_flag(FLAG_SCALAR_UNCERTIFIED)) {
            let diag = floor(fragpos.x + fragpos.y);
            let stripe = diag - 8.0 * floor(diag / 8.0);
            let lum = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
            albedo = mix(albedo, vec3<f32>(lum), 0.35);
            if (stripe < 2.0) {
                albedo = albedo * 0.55;
            }
        }
        metallic = 0.0;
    }
    // KHR_materials_unlit or --unlit: plain colour, no lighting / IBL / shadows / AO.
    if (is_unlit) { return vec4<f32>(albedo, alpha); }
    metallic = clamp(metallic, 0.0, 1.0);
    roughness = clamp(roughness, 0.045, 1.0);

    // Normal.
    var N = normalize(in.vnormal);
    if ((in.flags & 1u) == 0u) {
        N = normalize(cross(dpy, dpx));
        if (dot(N, V) < 0.0) { N = -N; }
    } else if (front == has_flag(FLAG_MIRROR)) {
        N = -N;
    }
    let ov_normal_on = has_flag(FLAG_OV_NORMAL_TEX);
    if (mat.flags.w != 0u || ov_normal_on) {
        var T: vec3<f32>;
        var B: vec3<f32>;
        if (in.tangent.w != 0.0) {
            T = normalize(in.tangent.xyz);
            T = normalize(T - N * dot(N, T));
            B = cross(N, T) * in.tangent.w;
        } else {
            let denom = uvx.x * uvy.y - uvy.x * uvx.y;
            let safe = select(denom, 1e-12, abs(denom) < 1e-12);
            let t_ = (uvy.y * dpx - uvx.y * dpy) / safe;
            T = normalize(t_ - N * dot(N, t_));
            B = cross(N, T);
        }
        var nm = t_nrm_s.xyz * 2.0 - 1.0;
        if (ov_normal_on) { nm = o_nrm_s.xyz * 2.0 - 1.0; }
        var nscale = mat.params.w;
        if (has_flag(FLAG_OV_NORMAL_SCALE)) { nscale = frame.ov0.w; }
        N = normalize(mat3x3<f32>(T, B, N) * vec3<f32>(nm.xy * nscale, nm.z));
    }
    // Matcap: lit only by the matcap image, looked up by the view-space normal.
    if (has_flag(FLAG_MATCAP)) {
        let muv = vec2<f32>(N.x * 0.5 + 0.5, 0.5 - N.y * 0.5);
        return vec4<f32>(textureSampleLevel(ov_matcap, samp, muv, 0.0).rgb, alpha);
    }

    var ior_v = mat.extra.w;
    if (has_flag(FLAG_OV_IOR)) { ior_v = frame.ov1.x; }
    let ior = max(ior_v, 1.0);
    let f0_d = pow((ior - 1.0) / (ior + 1.0), 2.0);
    let f0 = mix(vec3<f32>(f0_d), albedo, metallic);
    let diffuse_color = albedo * (1.0 - metallic);
    let no_v = clamp(dot(N, V), 1e-4, 1.0);
    let a = roughness * roughness;
    let clearcoat = mat.extra.x;
    let cc_rough = clamp(mat.extra.y, 0.045, 1.0);
    let cc_a = cc_rough * cc_rough;

    var lo = vec3<f32>(0.0);
    let shadows_on = has_flag(FLAG_SHADOWS);
    let nl = frame.misc2.x;
    for (var i = 0u; i < nl; i = i + 1u) {
        let light = frame.lights[i];
        let kind = u32(light.pos_kind.w + 0.5);
        var L = light.pos_kind.xyz;
        var radiance = light.color.rgb;
        if (kind != 0u) {
            let d = light.pos_kind.xyz - in.vpos;
            let dist2 = max(dot(d, d), 1e-4);
            L = d * inverseSqrt(dist2);
            radiance = radiance / dist2;
            if (kind == 2u) {
                let cd = dot(-L, light.spot.xyz);
                radiance = radiance * smoothstep(light.spot.w, light.extra.y, cd);
            }
        }
        let no_l = dot(N, L);
        if (no_l <= 0.0) { continue; }
        var vis = 1.0;
        if (shadows_on && light.extra.x > 0.5) {
            vis = shadow_factor(in.vpos, N, no_l);
        }
        let H = normalize(L + V);
        let no_h = clamp(dot(N, H), 0.0, 1.0);
        let v_o_h = clamp(dot(V, H), 0.0, 1.0);
        let F = f_schlick(f0, v_o_h);
        let spec = F * (d_ggx(no_h, a) * v_smith_ggx_correlated(no_v, no_l, a));
        let diff = diffuse_color * (vec3<f32>(1.0) - F) / PI;
        var lit = (diff + spec) * radiance * no_l * vis;
        if (clearcoat > 0.0) {
            let fc = f_schlick(vec3<f32>(0.04), v_o_h);
            let sc = fc * (d_ggx(no_h, cc_a) * v_smith_ggx_correlated(no_v, no_l, cc_a));
            lit = lit * (vec3<f32>(1.0) - fc * clearcoat) + sc * clearcoat * radiance * no_l * vis;
        }
        lo = lo + lit;
    }

    // Ambient / image-based lighting.
    var occlusion = 1.0;
    if (has_occ) { occlusion = 1.0 + mat.extra.z * (occ_s - 1.0); }
    if (has_flag(FLAG_AO)) {
        let ao = textureLoad(ao_tex, vec2<i32>(i32(fragpos.x), i32(fragpos.y)), 0).r;
        occlusion = occlusion * ao;
    }
    let env_n = (frame.env_from_view * vec4<f32>(N, 0.0)).xyz;
    let R = reflect(-V, N);
    let env_r = (frame.env_from_view * vec4<f32>(R, 0.0)).xyz;
    let irradiance = max(sh_irradiance(normalize(env_n)), vec3<f32>(0.0));
    let lod = roughness * frame.misc1.y;
    let prefiltered = textureSampleLevel(env_cube, samp_clamp, normalize(env_r), lod).rgb;
    let brdf = textureSampleLevel(brdf_lut, samp_clamp, vec2<f32>(no_v, roughness), 0.0).rg;
    let spec_ibl = prefiltered * (f0 * brdf.x + vec3<f32>(brdf.y));
    var ambient = (diffuse_color * irradiance + spec_ibl) * frame.misc1.x * occlusion;
    if (clearcoat > 0.0) {
        let pc = textureSampleLevel(env_cube, samp_clamp, normalize(env_r), cc_rough * frame.misc1.y).rgb;
        let bc = textureSampleLevel(brdf_lut, samp_clamp, vec2<f32>(no_v, cc_rough), 0.0).rg;
        ambient = ambient * (1.0 - 0.04 * clearcoat) + pc * (0.04 * bc.x + bc.y) * clearcoat * frame.misc1.x * occlusion;
    }

    var emissive = mat.emissive.rgb;
    var emis_tex = mat.flags2.y != 0u;
    var emis_s = t_emis_s.rgb;
    if (has_flag(FLAG_OV_EMIS_TEX)) {
        emis_tex = true;
        emis_s = o_emis_s.rgb;
        // Materials usually have no emissive factor of their own; the glTF default factor with a texture is 1.
        if (all(emissive == vec3<f32>(0.0))) { emissive = vec3<f32>(1.0); }
    }
    if (has_flag(FLAG_OV_EMIS_FACTOR)) { emissive = frame.ov0.rgb; }
    if (emis_tex) { emissive = emissive * emis_s; }
    return vec4<f32>(lo + ambient + emissive, alpha);
}

@fragment
fn fs_main(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let s = shade(in, front, in.clip);
    return vec4<f32>(s.rgb, 1.0);
}

struct OitOut {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: f32,
};

@fragment
fn fs_oit(in: VOut, @builtin(front_facing) front: bool) -> OitOut {
    let s = shade(in, front, in.clip);
    let near = frame.misc0.x;
    let far = frame.misc0.y;
    let dn = clamp((-in.vpos.z - near) / max(far - near, 1e-6), 0.0, 1.0);
    let w = s.a * clamp(3000.0 * pow(1.0 - dn, 3.0), 0.01, 3000.0);
    var o: OitOut;
    o.accum = vec4<f32>(s.rgb * s.a, s.a) * w;
    o.reveal = s.a;
    return o;
}

// Standard premultiplied alpha-over blending (`--blending=none`, `--blending=sort`, `--blending=sort_cpu`).
@fragment
fn fs_alpha(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let s = shade(in, front, in.clip);
    return vec4<f32>(s.rgb * s.a, s.a);
}

// Interleaved gradient noise seeded by frame.misc2.w for stochastic screen-door transparency.
fn ign(p: vec2<f32>, seed: u32) -> f32 {
    let s = vec2<f32>(f32(seed & 1023u) * 5.588238, f32((seed >> 10u) & 1023u) * 5.588238);
    let v = p + s;
    return fract(52.9829189 * fract(0.06711056 * v.x + 0.00583715 * v.y));
}

// Stochastic screen-door transparency (`--blending=stochastic`): alpha-hashed discard with opaque depth writes.
@fragment
fn fs_stochastic(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let s = shade(in, front, in.clip);
    if (s.a < 1.0 && ign(in.clip.xy, frame.misc2.w) >= s.a) { discard; }
    return vec4<f32>(s.rgb, 1.0);
}
