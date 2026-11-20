vec4 pixel(vec2 uv)
{
    return vec4(texture(source, uv).rgb * (0.5 + 0.5*cos(time+uv.xyx+vec3(0,2,4))), 1.0);
}
