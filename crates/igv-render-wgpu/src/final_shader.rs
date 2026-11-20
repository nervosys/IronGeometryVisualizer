//! F3D `--final-shader`: a user GLSL fullscreen pass that runs last in the post pipeline.
//!
//! The user supplies `vec4 pixel(vec2 uv)` (uv in [0, 1], (0, 0) bottom left) and may read the uniforms `source`
//! (sampler2D: the finished image, display-referred sRGB values), `resolution` (ivec2) and `time` (float). The
//! code is wrapped in a complete GLSL 450 fragment shader, translated with naga's GLSL front end and handed to
//! wgpu as WGSL. Compile errors are returned as text, never panics.
//!
//! GL conventions are emulated: `texture(source, uv)` has its v flipped so that (0, 0) is the bottom-left, as in
//! F3D's OpenGL. Only `texture` is remapped; `textureLod`, `texelFetch` and friends use raw top-left texel rows.

use std::collections::HashMap;

/// Wrapper code placed before the user code; its line count is subtracted from reported line numbers.
const PRELUDE: &str = "#version 450
layout(set = 0, binding = 0) uniform IgvParams { ivec2 resolution; float time; uint igv_srgb_out; uint igv_opaque; };
layout(set = 0, binding = 1) uniform texture2D igv_src_tex;
layout(set = 0, binding = 2) uniform sampler igv_src_samp;
layout(location = 0) in vec2 igv_uv;
layout(location = 0) out vec4 igv_out;
#define source sampler2D(igv_src_tex, igv_src_samp)
#define texture(s, c) texture(s, vec2((c).x, 1.0 - (c).y))
";

const EPILOGUE: &str = "
void main() {
    vec4 c = pixel(vec2(igv_uv.x, 1.0 - igv_uv.y));
    c = clamp(c, vec4(0.0), vec4(1.0));
    if (igv_srgb_out != 0u) {
        vec3 lo = c.rgb / 12.92;
        vec3 hi = pow((c.rgb + 0.055) / 1.055, vec3(2.4));
        c.rgb = mix(hi, lo, vec3(lessThanEqual(c.rgb, vec3(0.04045))));
    }
    if (igv_opaque != 0u) { c.a = 1.0; }
    igv_out = c;
}
";

const VERTEX_WGSL: &str = "
struct V { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> V {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: V;
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}
";

/// Uniform block of the wrapper (std140: 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FinalParams {
    pub resolution: [i32; 2],
    pub time: f32,
    pub srgb_out: u32,
    pub opaque: u32,
    pub _pad: [u32; 3],
}

/// Wrap the user shader into the full GLSL fragment shader source.
pub fn wrap(user: &str) -> String {
    format!("{PRELUDE}{user}\n{EPILOGUE}")
}

/// "line N: message" with N in the user's own numbering (the wrapper's prelude lines are subtracted).
fn describe(msg: &str, line: Option<u32>) -> String {
    let prelude = PRELUDE.lines().count() as u32;
    match line {
        Some(l) if l > prelude => format!("line {}: {msg}", l - prelude),
        Some(_) => format!("in the generated wrapper code: {msg}"),
        None => msg.to_string(),
    }
}

fn translate(src: &str) -> Result<String, String> {
    let mut frontend = naga::front::glsl::Frontend::default();
    let module = frontend.parse(&naga::front::glsl::Options::from(naga::ShaderStage::Fragment), src).map_err(|e| {
        let lines: Vec<String> = e
            .errors
            .iter()
            .map(|er| describe(&er.kind.to_string(), er.meta.is_defined().then(|| er.meta.location(src).line_number)))
            .collect();
        format!(
            "final shader does not compile:
{}",
            lines.join(
                "
"
            )
        )
    })?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| {
            format!(
                "final shader is invalid:
{}",
                describe(&e.as_inner().to_string(), e.location(src).map(|l| l.line_number))
            )
        })?;
    naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
        .map_err(|e| format!("final shader cannot be translated to WGSL: {e}"))
}

/// Translate and validate a user shader; returns WGSL for the fragment stage (entry point `main`). Line numbers in
/// messages refer to the user's code. A panic inside naga on hostile input is turned into an error.
pub fn compile(user: &str) -> Result<String, String> {
    let src = wrap(user);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| translate(&src)))
        .unwrap_or_else(|_| Err("final shader could not be processed (internal compiler error)".into()))
}

/// GPU objects for one compiled final shader.
pub struct FinalShaderGpu {
    source: String,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    vs: wgpu::ShaderModule,
    fs: wgpu::ShaderModule,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    pub params: wgpu::Buffer,
    sampler: wgpu::Sampler,
}

impl FinalShaderGpu {
    pub fn new(device: &wgpu::Device, user: &str) -> Result<Self, String> {
        let wgsl = compile(user)?;
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("final shader bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("final shader layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("final shader vs"),
            source: wgpu::ShaderSource::Wgsl(VERTEX_WGSL.into()),
        });
        let fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("final shader fs"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("final shader params"),
            size: std::mem::size_of::<FinalParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("final shader sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ok(Self { source: user.to_string(), bgl, layout, vs, fs, pipelines: HashMap::new(), params, sampler })
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
        let (layout, vs, fs) = (&self.layout, &self.vs, &self.fs);
        self.pipelines.entry(format).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("final shader"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: vs,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: fs,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        })
    }

    pub fn bind_group(&self, device: &wgpu::Device, source: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("final shader bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(source) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub const NEGATIVE: &str = include_str!("../tests/final_shaders/negative.glsl");
    pub const VIGNETTE: &str = include_str!("../tests/final_shaders/vignette.glsl");
    pub const BOX_BLUR: &str = include_str!("../tests/final_shaders/box_blur.glsl");
    pub const OSCILLATING: &str = include_str!("../tests/final_shaders/oscillating.glsl");

    #[test]
    fn f3d_examples_compile() {
        for (n, s) in
            [("negative", NEGATIVE), ("vignette", VIGNETTE), ("box_blur", BOX_BLUR), ("oscillating", OSCILLATING)]
        {
            let w = compile(s).unwrap_or_else(|e| panic!("{n}: {e}"));
            assert!(w.contains("fn main"), "{n}");
        }
    }

    #[test]
    fn bad_shaders_report_errors() {
        let e = compile("vec4 pixel(vec2 uv) { return vec4(undefined_thing); }").unwrap_err();
        assert!(e.contains("final shader"), "{e}");
        // The reported line is the user's line 3, not the wrapper's.
        let e = compile(
            "// a
// b
vec4 pixel(vec2 uv) { return vec4(undefined_thing); }",
        )
        .unwrap_err();
        assert!(e.contains("line 3"), "{e}");
        assert!(compile("vec4 pixel(vec2 uv) { return vec4(1.0) }").is_err());
        // Without `pixel` naga reports the missing entry point (the renderer skips such sources like F3D does).
        assert!(compile("float other() { return 1.0; }").is_err());
        assert!(compile("vec4 pixel(vec2 uv) { return 1.0; }").is_err());
    }

    #[test]
    fn uniforms_are_accessible() {
        let s =
            "vec4 pixel(vec2 uv) { return vec4(float(resolution.x) * 0.0 + sin(time), texture(source, uv).rg, 1.0); }";
        compile(s).unwrap();
    }
}
