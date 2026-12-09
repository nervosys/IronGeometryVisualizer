#version 460
#extension GL_GOOGLE_include_directive : enable
#include "common.glsl"
layout(location = 0) rayPayloadInEXT HitPayload pl;
void main() {
    InstInfo ii = insts[gl_InstanceCustomIndexEXT];
    uint pi = ii.pointBase + uint(gl_PrimitiveID);
    vec3 mn = vec3(aabbs[pi * 6u], aabbs[pi * 6u + 1u], aabbs[pi * 6u + 2u]);
    vec3 mx = vec3(aabbs[pi * 6u + 3u], aabbs[pi * 6u + 4u], aabbs[pi * 6u + 5u]);
    vec3 c = 0.5 * (mn + mx);
    vec3 pobj = gl_ObjectRayOriginEXT + gl_ObjectRayDirectionEXT * gl_HitTEXT;
    vec3 nobj = normalize(pobj - c);
    mat3 w2o = mat3(gl_WorldToObjectEXT);
    vec3 n = normalize(nobj * w2o);
    Material m = mats[ii.material];
    vec3 col = m.baseColor.rgb;
    if ((ii.flags & MF_HAS_COLORS) != 0u) col *= pcolors[pi].rgb;
    pl.pos = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
    pl.t = gl_HitTEXT;
    pl.gn = n;
    pl.sn = n;
    pl.flags = 0u;
    pl.lightIdx = -1;
    pl.albedo = col;
    pl.metallic = m.mrIorTr.x;
    pl.emission = m.emissive.rgb;
    pl.roughness = m.mrIorTr.y;
    pl.matB = vec4(0.0, m.mrIorTr.z, 0.0, 0.0);
    pl.volAtten = vec4(0.0);
}
