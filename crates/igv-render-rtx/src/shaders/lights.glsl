// Environment and emissive light sampling.

vec3 toEnv(vec3 d) { return vec3(dot(P.envRotX.xyz, d), dot(P.envRotY.xyz, d), dot(P.envRotZ.xyz, d)); }
vec3 fromEnv(vec3 e) { return P.envRotX.xyz * e.x + P.envRotY.xyz * e.y + P.envRotZ.xyz * e.z; }

vec2 dirToEnvUV(vec3 e) {
    float u = atan(e.x, -e.z) * (0.5 / PI) + 0.5;
    float v = acos(clamp(e.y, -1.0, 1.0)) * (1.0 / PI);
    return vec2(u, v);
}

vec3 envUVToDir(vec2 uv) {
    float phi = (uv.x - 0.5) * 2.0 * PI;
    float theta = uv.y * PI;
    float st = sin(theta);
    return vec3(st * sin(phi), cos(theta), -st * cos(phi));
}

vec3 skyRadiance(vec3 d) {
    float t = dot(d, P.skyUp.xyz);
    if (t >= 0.0) return mix(P.skyHorizon.rgb, P.skyZenith.rgb, sqrt(t));
    return mix(P.skyHorizon.rgb, P.skyGround.rgb, smoothstep(0.0, 0.4, -t));
}

// Radiance arriving from direction d (world space).
vec3 envRadiance(vec3 d) {
    if ((P.cfg.w & 4u) != 0u) return textureLod(envTex, dirToEnvUV(toEnv(d)), 0.0).rgb;
    return skyRadiance(d);
}

bool envLightOn() { return (P.cfg.w & 2u) != 0u; }

// Solid-angle pdf of sampleEnv for direction d.
float envPdf(vec3 d) {
    if ((P.cfg.w & 4u) == 0u) return 1.0 / (4.0 * PI);
    int W = int(P.envDims.x), H = int(P.envDims.y);
    vec2 uv = dirToEnvUV(toEnv(d));
    int x = clamp(int(uv.x * float(W)), 0, W - 1);
    int y = clamp(int(uv.y * float(H)), 0, H - 1);
    return envData[H + H * W + y * W + x];
}

bool sampleEnv(float u1, float u2, float u3, float u4, out vec3 dir, out vec3 rad, out float pdf) {
    if ((P.cfg.w & 4u) == 0u) {
        float z = 1.0 - 2.0 * u1;
        float r = sqrt(max(0.0, 1.0 - z * z));
        float phi = 2.0 * PI * u2;
        dir = vec3(r * cos(phi), r * sin(phi), z);
        rad = skyRadiance(dir);
        pdf = 1.0 / (4.0 * PI);
        return true;
    }
    int W = int(P.envDims.x), H = int(P.envDims.y);
    int lo = 0, hi = H - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (envData[mid] >= u1) hi = mid; else lo = mid + 1;
    }
    int y = lo;
    int off = H + y * W;
    lo = 0; hi = W - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (envData[off + mid] >= u2) hi = mid; else lo = mid + 1;
    }
    int x = lo;
    pdf = envData[H + H * W + y * W + x];
    if (pdf <= 0.0) return false;
    vec2 uv = vec2((float(x) + u3) / float(W), (float(y) + u4) / float(H));
    dir = fromEnv(envUVToDir(uv));
    rad = textureLod(envTex, uv, 0.0).rgb;
    return true;
}

// Pick an emissive triangle by power and sample a point on it. `pos` and results are camera-relative.
bool sampleEmissive(vec3 pos, float u, float u1, float u2, out vec3 dir, out float dist, out vec3 Le, out float pdfSolid) {
    int n = int(P.cfg2.z);
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (emtris[mid].p1.w >= u) hi = mid; else lo = mid + 1;
    }
    EmTri t = emtris[lo];
    float prob = t.p0.w;
    float area = t.p2.w;
    if (prob <= 0.0 || area <= 0.0) return false;
    float su = sqrt(u1);
    vec3 b = vec3(1.0 - su, su * (1.0 - u2), su * u2);
    vec3 pl = b.x * t.p0.xyz + b.y * t.p1.xyz + b.z * t.p2.xyz;
    vec3 nl = normalize(cross(t.p1.xyz - t.p0.xyz, t.p2.xyz - t.p0.xyz));
    vec3 d = pl - pos;
    float d2 = dot(d, d);
    if (d2 < 1e-20) return false;
    dist = sqrt(d2);
    dir = d / dist;
    float cosl = abs(dot(nl, dir));
    if (cosl < 1e-6) return false;
    pdfSolid = prob * d2 / (cosl * area);
    Le = t.em.rgb;
    return true;
}

float emissivePdf(int lightIdx, vec3 from, vec3 hitPos, vec3 hitGn) {
    EmTri t = emtris[lightIdx];
    vec3 d = hitPos - from;
    float d2 = dot(d, d);
    float cosl = abs(dot(hitGn, d)) * inversesqrt(max(d2, 1e-30));
    if (cosl < 1e-6 || t.p2.w <= 0.0) return 0.0;
    return t.p0.w * d2 / (cosl * t.p2.w);
}
