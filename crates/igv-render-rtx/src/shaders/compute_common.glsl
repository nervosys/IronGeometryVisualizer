// Shared bindings for the post-processing compute shaders (denoiser prefilter, a-trous, tone mapping).
layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0, rgba32f) uniform readonly image2D imgAccum;    // summed radiance (rgb) and alpha, over `invN`
layout(set = 0, binding = 1, rgba32f) uniform readonly image2D imgAlbedo;   // summed first-hit albedo (rgb), summed depth (a)
layout(set = 0, binding = 2, rgba32f) uniform readonly image2D imgNormal;   // summed first-hit normal (xyz), sample count (w)
layout(set = 0, binding = 3, rgba32f) uniform readonly image2D imgSrc;      // demodulated illumination (rgb) and variance (a)
layout(set = 0, binding = 4, rgba32f) uniform writeonly image2D imgDst;
layout(set = 0, binding = 5, std430) writeonly buffer OutBuf { uint outPix[]; };

layout(push_constant) uniform PC {
    uvec4 a;   // width, height, step, flags (bit0 denoised; bits 8.. tone mapping: 0 none, 1 aces, 2 khronos)
    vec4 b;    // 1/samples, exposure (stops), sigma_l, unused
} pc;

const float ALBEDO_EPS = 0.02;

vec3 loadAlbedo(ivec2 p) {
    vec4 s = imageLoad(imgAlbedo, p);
    float n = max(imageLoad(imgNormal, p).w, 1.0);
    return s.rgb / n;
}

float loadDepth(ivec2 p) {
    float n = max(imageLoad(imgNormal, p).w, 1.0);
    return imageLoad(imgAlbedo, p).a / n;
}

vec3 loadNormal(ivec2 p) {
    vec4 s = imageLoad(imgNormal, p);
    vec3 n = s.xyz / max(s.w, 1.0);
    float l = length(n);
    return l > 1e-3 ? n / l : vec3(0.0);
}

float luminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
