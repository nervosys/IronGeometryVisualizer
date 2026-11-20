// Alpha test shared by the primary and shadow any-hit shaders. Requires hit attribute `attribs`.
bool alphaRejects(vec2 attribs, uint seed) {
    InstInfo ii = insts[gl_InstanceCustomIndexEXT];
    Material m = mats[ii.material];
    uint mode = m.misc.x;
    if (mode == 0u) return false;
    uint b = ii.indexBase + 3u * uint(gl_PrimitiveID);
    uint i0 = ii.vertexBase + idx[b], i1 = ii.vertexBase + idx[b + 1u], i2 = ii.vertexBase + idx[b + 2u];
    vec3 bc = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);
    float a = m.baseColor.a;
    if ((ii.flags & MF_HAS_COLORS) != 0u) {
        a *= bc.x * verts[i0].col.a + bc.y * verts[i1].col.a + bc.z * verts[i2].col.a;
    }
    if (m.tex.x >= 0 && (ii.flags & MF_HAS_UV) != 0u) {
        vec2 uv = bc.x * vec2(verts[i0].pos_u.w, verts[i0].nrm_v.w)
                + bc.y * vec2(verts[i1].pos_u.w, verts[i1].nrm_v.w)
                + bc.z * vec2(verts[i2].pos_u.w, verts[i2].nrm_v.w);
        a *= textureLod(textures[nonuniformEXT(m.tex.x)], xfUV(m, 0u, uv), 0.0).a;
    }
    if (mode == 1u) return a < m.ccAlphaNs.z;
    // Blend: stochastic transparency.
    float r = hashToFloat(seed ^ pcgHash(uint(gl_PrimitiveID) + 0x1234567u * uint(gl_InstanceID + 1)));
    return r >= a;
}
