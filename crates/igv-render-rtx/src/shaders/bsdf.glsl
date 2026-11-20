// Material model: glTF metal-roughness with GGX / height-correlated Smith, VNDF sampling, Fresnel-Schlick, a
// clearcoat lobe, and multiple-scattering energy compensation from a directional-albedo table.
// All functions work in the local shading frame (normal = +Z).

void buildBasis(vec3 n, out vec3 t, out vec3 b) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bb = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * bb, -s * n.x);
    b = vec3(bb, s + n.y * n.y * a, -n.y);
}

float D_ggx(float NoH, float a2) {
    float d = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

float lambda_ggx(float NoX, float a2) {
    float c2 = max(NoX * NoX, 1e-10);
    return 0.5 * (sqrt(1.0 + a2 * (1.0 - c2) / c2) - 1.0);
}

float G1_ggx(float NoX, float a2) { return 1.0 / (1.0 + lambda_ggx(NoX, a2)); }
float G2_ggx(float NoV, float NoL, float a2) { return 1.0 / (1.0 + lambda_ggx(NoV, a2) + lambda_ggx(NoL, a2)); }

vec3 fSchlick(vec3 F0, float VoH) {
    float f = pow(clamp(1.0 - VoH, 0.0, 1.0), 5.0);
    return F0 + (vec3(1.0) - F0) * f;
}

// Heitz 2018: sample visible normals (isotropic).
vec3 sampleVndf(vec3 Ve, float alpha, float u1, float u2) {
    vec3 Vh = normalize(vec3(alpha * Ve.x, alpha * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    vec3 T1 = lensq > 0.0 ? vec3(-Vh.y, Vh.x, 0.0) * inversesqrt(lensq) : vec3(1.0, 0.0, 0.0);
    vec3 T2 = cross(Vh, T1);
    float r = sqrt(u1);
    float phi = 2.0 * PI * u2;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;
    vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(vec3(alpha * Nh.x, alpha * Nh.y, max(0.0, Nh.z)));
}

// Directional albedo of the GGX lobe from a precomputed table: albedo(F0) = F0 * A + B.
vec2 dfgLookup(float rough, float NoV) {
    const float N = 32.0;
    vec2 uv = (vec2(clamp(NoV, 0.0, 1.0), clamp(rough, 0.0, 1.0)) * (N - 1.0) + 0.5) / N;
    return textureLod(dfgLut, uv, 0.0).rg;
}

struct Lobes {
    vec3 diff;     // diffuse reflectance (already includes (1 - metallic) and (1 - dielectric specular albedo))
    vec3 F0;       // base specular F0
    vec3 Fms;      // multiple-scattering energy compensation
    float alpha, a2;
    float cc, ccAlpha, ccA2;
    float att;     // attenuation of the base layers by the clearcoat
    float pD, pS, pC;
};

Lobes makeLobes(vec3 base, float metallic, float rough, float ior, float cc, float ccRough, float NoV) {
    Lobes l;
    ior = clamp(ior, 1.0, 3.0);
    float f0d = sq((ior - 1.0) / (ior + 1.0));
    l.F0 = mix(vec3(f0d), base, metallic);
    rough = clamp(rough, 0.0, 1.0);
    l.alpha = max(rough * rough, 1e-3);
    l.a2 = l.alpha * l.alpha;
    vec2 ab = dfgLookup(rough, NoV);
    float ess = max(ab.x + ab.y, 0.05);
    float ems = 1.0 - ess;
    // Multiple scattering (Fdez-Aguera): the energy lost by single scattering is re-reflected with the average Fresnel.
    vec3 favg = l.F0 + (vec3(1.0) - l.F0) * (1.0 / 21.0);
    l.Fms = vec3(1.0) / (vec3(1.0) - ems * favg);
    vec3 specAlb = (l.F0 * ab.x + vec3(ab.y)) * l.Fms;
    float favgd = f0d + (1.0 - f0d) * (1.0 / 21.0);
    float Ed = (f0d * ab.x + ab.y) / (1.0 - ems * favgd);
    l.diff = base * (1.0 - metallic) * clamp(1.0 - Ed, 0.0, 1.0);
    l.cc = clamp(cc, 0.0, 1.0);
    float ccr = clamp(ccRough, 0.0, 1.0);
    l.ccAlpha = max(ccr * ccr, 1e-3);
    l.ccA2 = l.ccAlpha * l.ccAlpha;
    float ccAlb = 0.0;
    if (l.cc > 0.0) {
        vec2 abc = dfgLookup(ccr, NoV);
        ccAlb = l.cc * (0.04 * abc.x + abc.y);
    }
    l.att = 1.0 - ccAlb;
    float wD = lum(l.diff) * l.att;
    float wS = lum(specAlb) * l.att;
    float wC = ccAlb;
    float sum = wD + wS + wC;
    if (sum <= 1e-8) { l.pD = 1.0; l.pS = 0.0; l.pC = 0.0; }
    else { l.pD = wD / sum; l.pS = wS / sum; l.pC = wC / sum; }
    return l;
}

// Evaluate the BSDF (without the cosine term) and the pdf of sampling L. V and L in the local frame.
vec3 evalLobes(Lobes l, vec3 V, vec3 L, out float pdf) {
    pdf = 0.0;
    if (L.z <= 0.0 || V.z <= 0.0) return vec3(0.0);
    vec3 h = normalize(V + L);
    float NoH = h.z;
    float VoH = max(dot(V, h), 0.0);
    vec3 f = l.att * l.diff * (1.0 / PI);
    pdf = l.pD * L.z * (1.0 / PI);
    {
        float D = D_ggx(NoH, l.a2);
        float G2 = G2_ggx(V.z, L.z, l.a2);
        vec3 F = fSchlick(l.F0, VoH);
        f += l.att * D * G2 * F * l.Fms / (4.0 * V.z * L.z);
        pdf += l.pS * G1_ggx(V.z, l.a2) * D / (4.0 * V.z);
    }
    if (l.cc > 0.0) {
        float D = D_ggx(NoH, l.ccA2);
        float G2 = G2_ggx(V.z, L.z, l.ccA2);
        float F = 0.04 + 0.96 * pow(clamp(1.0 - VoH, 0.0, 1.0), 5.0);
        f += vec3(l.cc * D * G2 * F / (4.0 * V.z * L.z));
        pdf += l.pC * G1_ggx(V.z, l.ccA2) * D / (4.0 * V.z);
    }
    return f;
}

bool sampleLobes(Lobes l, vec3 V, float u0, float u1, float u2, out vec3 L) {
    if (u0 < l.pD) {
        float r = sqrt(u1);
        float phi = 2.0 * PI * u2;
        L = vec3(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
    } else {
        float alpha = (u0 < l.pD + l.pS) ? l.alpha : l.ccAlpha;
        vec3 h = sampleVndf(V, alpha, u1, u2);
        L = -V + 2.0 * dot(V, h) * h;
    }
    return L.z > 0.0;
}

float powerHeuristic(float a, float b) {
    float a2 = a * a, b2 = b * b;
    float s = a2 + b2;
    return s > 0.0 ? a2 / s : 0.0;
}

// Exact unpolarised dielectric Fresnel. eta = n_incident / n_transmitted.
float fresnelDielectric(float cosi, float eta) {
    float sin2t = eta * eta * (1.0 - cosi * cosi);
    if (sin2t >= 1.0) return 1.0;
    float cost = sqrt(1.0 - sin2t);
    float rs = (eta * cosi - cost) / (eta * cosi + cost);
    float rp = (cosi - eta * cost) / (cosi + eta * cost);
    return 0.5 * (rs * rs + rp * rp);
}
