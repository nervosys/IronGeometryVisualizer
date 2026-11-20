#version 460
#extension GL_GOOGLE_include_directive : enable
#include "common.glsl"
layout(location = 1) rayPayloadInEXT ShadowPayload sp;
void main() { sp.occluded = 0u; }
