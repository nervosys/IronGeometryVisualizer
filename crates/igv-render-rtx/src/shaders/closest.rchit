#version 460
#extension GL_GOOGLE_include_directive : enable
#include "common.glsl"
layout(location = 0) rayPayloadInEXT HitPayload pl;
hitAttributeEXT vec2 attribs;

void main() {
    InstInfo ii = insts[gl_InstanceCustomIndexEXT];
    Material m = mats[ii.material];
    uint b = ii.indexBase + 3u * uint(gl_PrimitiveID);
    uint i0 = ii.vertexBase + idx[b], i1 = ii.vertexBase + idx[b + 1u], i2 = ii.vertexBase + idx[b + 2u];
    Vertex v0 = verts[i0], v1 = verts[i1], v2 = verts[i2];
    vec3 bc = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

    vec3 p0 = v0.pos_u.xyz, p1 = v1.pos_u.xyz, p2 = v2.pos_u.xyz;
    vec3 pobj = bc.x * p0 + bc.y * p1 + bc.z * p2;
    vec3 e1 = p1 - p0, e2 = p2 - p0;
    vec3 gno = cross(e1, e2);

    mat3 o2w = mat3(gl_ObjectToWorldEXT);
    mat3 w2o = mat3(gl_WorldToObjectEXT);
    vec3 wpos = vec3(gl_ObjectToWorldEXT * vec4(pobj, 1.0));
    vec3 gn = gno * w2o;
    float gl2 = dot(gn, gn);
    gn = gl2 > 1e-30 ? gn * inversesqrt(gl2) : vec3(0.0, 1.0, 0.0);

    vec3 sn = gn;
    bool hasN = (ii.flags & MF_HAS_NORMALS) != 0u;
    if (hasN) {
        vec3 nobj = bc.x * v0.nrm_v.xyz + bc.y * v1.nrm_v.xyz + bc.z * v2.nrm_v.xyz;
        float l2 = dot(nobj, nobj);
        if (l2 > 1e-20) {
            sn = normalize(nobj * w2o);
            if (dot(gn, sn) < 0.0) gn = -gn;   // keep the geometric normal on the side of the vertex normals
        }
    }

    bool hasUV = (ii.flags & MF_HAS_UV) != 0u;
    vec2 uv0 = vec2(v0.pos_u.w, v0.nrm_v.w), uv1 = vec2(v1.pos_u.w, v1.nrm_v.w), uv2 = vec2(v2.pos_u.w, v2.nrm_v.w);
    vec2 uv = bc.x * uv0 + bc.y * uv1 + bc.z * uv2;

    vec4 base = m.baseColor;
    if ((ii.flags & MF_HAS_COLORS) != 0u) base *= bc.x * v0.col + bc.y * v1.col + bc.z * v2.col;
    if ((m.misc.y & 1u) != 0u) {
        // Unlit colour (factor x vertex colour) is display-referred in F3D: sRGB-decode it so the final encode restores it.
        vec3 u = clamp(base.rgb, 0.0, 1.0);
        base.rgb = mix(u / 12.92, pow((u + 0.055) / 1.055, vec3(2.4)), greaterThan(u, vec3(0.04045)));
    }
    if (m.tex.x >= 0 && hasUV) base *= textureLod(textures[nonuniformEXT(m.tex.x)], xfUV(m, 0u, uv), 0.0);

    float metallic = m.mrIorTr.x, rough = m.mrIorTr.y;
    if (m.tex.y >= 0 && hasUV) {
        vec4 mr = textureLod(textures[nonuniformEXT(m.tex.y)], xfUV(m, 1u, uv), 0.0);
        rough *= mr.g;
        metallic *= mr.b;
    }

    vec3 em = m.emissive.rgb;
    if (m.tex.w >= 0 && hasUV) em *= textureLod(textures[nonuniformEXT(m.tex.w)], xfUV(m, 4u, uv), 0.0).rgb;

    if (m.tex.z >= 0 && hasUV) {
        vec3 tn = textureLod(textures[nonuniformEXT(m.tex.z)], xfUV(m, 2u, uv), 0.0).xyz * 2.0 - 1.0;
        tn.xy *= m.ccAlphaNs.w;
        vec3 tw;
        if ((ii.flags & MF_HAS_TANGENTS) != 0u) {
            vec4 t4 = bc.x * v0.tang + bc.y * v1.tang + bc.z * v2.tang;
            tw = o2w * t4.xyz;
        } else {
            vec2 d1 = xfUV(m, 2u, uv1) - xfUV(m, 2u, uv0), d2 = xfUV(m, 2u, uv2) - xfUV(m, 2u, uv0);
            float det = d1.x * d2.y - d1.y * d2.x;
            vec3 to = abs(det) > 1e-20 ? (e1 * d2.y - e2 * d1.y) / det : e1;
            tw = o2w * to;
        }
        tw = tw - sn * dot(tw, sn);
        float tl = dot(tw, tw);
        if (tl > 1e-20) {
            tw *= inversesqrt(tl);
            vec3 bw = cross(sn, tw);
            sn = normalize(tw * tn.x + bw * tn.y + sn * max(tn.z, 1e-3));
        }
    }

    pl.pos = wpos;
    pl.t = gl_HitTEXT;
    pl.gn = gn;
    pl.sn = sn;
    pl.flags = (m.misc.y & 1u);  // bit0: KHR_materials_unlit
    pl.lightIdx = ii.lightBase == 0xFFFFFFFFu ? -1 : int(ii.lightBase) + gl_PrimitiveID;
    pl.albedo = base.rgb;
    pl.metallic = clamp(metallic, 0.0, 1.0);
    pl.emission = (m.misc.y & 1u) != 0u ? base.rgb : em;
    pl.roughness = clamp(rough, 0.0, 1.0);
    pl.matB = vec4(m.mrIorTr.w, m.mrIorTr.z, m.ccAlphaNs.x, m.ccAlphaNs.y);
    pl.volAtten = m.volAtten;
}
