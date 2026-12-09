#version 460
#extension GL_GOOGLE_include_directive : enable
#include "common.glsl"

layout(location = 0) rayPayloadInEXT HitPayload pl;
hitAttributeEXT vec2 splatAttr;

void main() {
    uint idx = insts[gl_InstanceCustomIndexEXT].pointBase + uint(gl_PrimitiveID);
    GpuSplat sp = splats[idx];
    vec3 n = normalize(-gl_WorldRayDirectionEXT);
    pl.pos = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
    pl.t = gl_HitTEXT;
    pl.gn = n;
    pl.sn = n;
    // Unlit emitted radiance (3DGS encodes linear radiance directly; secondary rays see splats in mirrors, glass, and GI).
    pl.flags = 1u;
    pl.lightIdx = -1;
    pl.albedo = sp.colorPad.rgb;
    pl.metallic = 0.0;
    pl.emission = sp.colorPad.rgb;
    pl.roughness = 1.0;
    pl.matB = vec4(0.0, 1.5, 0.0, 0.0);
    pl.volAtten = vec4(0.0);
}
