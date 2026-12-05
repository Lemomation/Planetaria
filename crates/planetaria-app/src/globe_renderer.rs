use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use eframe::egui_wgpu::wgpu::util::DeviceExt;
use glam::{DVec3, Mat4, Vec3};
use planetaria_core::{face_uv_to_sphere, CubeFace};
use planetaria_tectonics::{BoundaryKind, CrustType, TectonicWorld};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Terrain,
    Plates,
    Stress,
}

impl ViewMode {
    pub fn label(self) -> &'static str {
        match self {
            ViewMode::Terrain => "Terrain",
            ViewMode::Plates => "Plates",
            ViewMode::Stress => "Stress",
        }
    }

    pub fn next(self) -> Self {
        match self {
            ViewMode::Terrain => ViewMode::Plates,
            ViewMode::Plates => ViewMode::Stress,
            ViewMode::Stress => ViewMode::Terrain,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GlobeVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobeUniforms {
    mvp: [[f32; 4]; 4],
    light_dir: [f32; 4],
}

const SHADER_SRC: &str = r#"
struct Uniforms {
    mvp: mat4x4<f32>,
    light_dir: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = u.mvp * vec4<f32>(in.pos, 1.0);
    out.normal = in.normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let l = normalize(u.light_dir.xyz);
    let diff = max(dot(n, l), 0.0);
    let ambient = 0.16;
    // Subtle atmospheric limb glow on the lit hemisphere
    let lit = ambient + diff * 0.88;
    let col = in.color * lit;
    return vec4<f32>(col, 1.0);
}
"#;

pub struct GlobeGpuState {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    mesh_version: u64,
}

impl GlobeGpuState {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        initial_vertices: &[GlobeVertex],
        initial_indices: &[u32],
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("planetaria_globe_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_globe_uniforms"),
            contents: bytemuck::bytes_of(&GlobeUniforms {
                mvp: Mat4::IDENTITY.to_cols_array_2d(),
                light_dir: [0.6, 0.5, 0.7, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planetaria_globe_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("planetaria_globe_bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("planetaria_globe_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("planetaria_globe_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GlobeVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3,
                        1 => Float32x3,
                        2 => Float32x3
                    ],
                }],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_globe_vb"),
            contents: bytemuck::cast_slice(initial_vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });

        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_globe_ib"),
            contents: bytemuck::cast_slice(initial_indices),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            pipeline,
            uniform_buffer,
            bind_group,
            vertex_buffer,
            index_buffer,
            index_count: initial_indices.len() as u32,
            mesh_version: 0,
        }
    }
}

pub struct GlobeMeshData {
    pub vertices: Vec<GlobeVertex>,
    pub indices: Vec<u32>,
    pub version: u64,
}

pub struct GlobeCallback {
    pub mvp: Mat4,
    pub light_dir: Vec3,
    pub mesh: Arc<GlobeMeshData>,
}

impl egui_wgpu::CallbackTrait for GlobeCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(state) = callback_resources.get_mut::<GlobeGpuState>() {
            let uniforms = GlobeUniforms {
                mvp: self.mvp.to_cols_array_2d(),
                light_dir: [self.light_dir.x, self.light_dir.y, self.light_dir.z, 0.0],
            };
            queue.write_buffer(&state.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

            if state.mesh_version != self.mesh.version {
                let vb_bytes = bytemuck::cast_slice(&self.mesh.vertices);
                if vb_bytes.len() as u64 <= state.vertex_buffer.size() {
                    queue.write_buffer(&state.vertex_buffer, 0, vb_bytes);
                } else {
                    state.vertex_buffer =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("planetaria_globe_vb"),
                            contents: vb_bytes,
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        });
                }
                let ib_bytes = bytemuck::cast_slice(&self.mesh.indices);
                if ib_bytes.len() as u64 <= state.index_buffer.size() {
                    queue.write_buffer(&state.index_buffer, 0, ib_bytes);
                } else {
                    state.index_buffer =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("planetaria_globe_ib"),
                            contents: ib_bytes,
                            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                        });
                }
                state.index_count = self.mesh.indices.len() as u32;
                state.mesh_version = self.mesh.version;
            }
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(state) = callback_resources.get::<GlobeGpuState>() {
            render_pass.set_pipeline(&state.pipeline);
            render_pass.set_bind_group(0, &state.bind_group, &[]);
            render_pass.set_vertex_buffer(0, state.vertex_buffer.slice(..));
            render_pass.set_index_buffer(state.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..state.index_count, 0, 0..1);
        }
    }
}

pub fn build_globe_mesh(world: &TectonicWorld, view_mode: ViewMode, version: u64) -> GlobeMeshData {
    let segs = world.resolution.min(64);
    let verts_per_face = (segs + 1) * (segs + 1);
    let mut vertices = Vec::with_capacity(6 * verts_per_face);
    let mut indices = Vec::with_capacity(6 * segs * segs * 6);

    for face in CubeFace::ALL {
        let base_vertex = vertices.len() as u32;
        for y in 0..=segs {
            let v = (y as f64 / segs as f64) * 2.0 - 1.0;
            for x in 0..=segs {
                let u = (x as f64 / segs as f64) * 2.0 - 1.0;
                let dir = face_uv_to_sphere(face, u, v);
                let cell = world.sample(dir);

                let disp = if cell.crust_type == CrustType::FluidBand {
                    0.0
                } else {
                    (cell.elevation_km.max(0.0) / 140.0).min(0.06)
                };
                let pos_d = dir * (1.0 + disp as f64);

                let color = match view_mode {
                    ViewMode::Terrain => terrain_color(cell.crust_type, cell.elevation_km),
                    ViewMode::Plates => {
                        let c = world.plates[cell.plate_id as usize].color;
                        [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
                    }
                    ViewMode::Stress => stress_color(cell.boundary, cell.stress),
                };

                vertices.push(GlobeVertex {
                    pos: [pos_d.x as f32, pos_d.y as f32, pos_d.z as f32],
                    normal: [dir.x as f32, dir.y as f32, dir.z as f32],
                    color,
                });
            }
        }

        let stride = (segs + 1) as u32;
        for y in 0..segs as u32 {
            for x in 0..segs as u32 {
                let i0 = base_vertex + y * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                // Outward CCW winding when looking from outside the cube face.
                indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }
    }

    GlobeMeshData {
        vertices,
        indices,
        version,
    }
}

fn terrain_color(crust: CrustType, elev_km: f32) -> [f32; 3] {
    if crust == CrustType::FluidBand {
        // Warm amber/cream atmospheric bands for gas giants.
        let t = (elev_km * 0.5 + 0.5).clamp(0.0, 1.0);
        return [
            0.55 + 0.35 * t,
            0.40 + 0.38 * t,
            0.28 + 0.30 * t,
        ];
    }

    if elev_km < 0.0 {
        // Ocean depth gradient (deep abyssal to continental shelf).
        let t = (1.0 + elev_km / 6.0).clamp(0.0, 1.0);
        [
            0.05 + 0.14 * t,
            0.16 + 0.30 * t,
            0.34 + 0.34 * t,
        ]
    } else if elev_km < 0.8 {
        // Coastal lowlands & plains.
        let t = (elev_km / 0.8).clamp(0.0, 1.0);
        [0.24 + 0.14 * t, 0.48 + 0.04 * t, 0.25 - 0.03 * t]
    } else if elev_km < 3.5 {
        // Highlands & foothills.
        let t = ((elev_km - 0.8) / 2.7).clamp(0.0, 1.0);
        [0.38 + 0.18 * t, 0.42 - 0.04 * t, 0.24 + 0.04 * t]
    } else {
        // High orogenic peaks & snowcaps.
        let t = ((elev_km - 3.5) / 4.5).clamp(0.0, 1.0);
        [0.56 + 0.36 * t, 0.52 + 0.40 * t, 0.48 + 0.45 * t]
    }
}

fn stress_color(boundary: BoundaryKind, stress: f32) -> [f32; 3] {
    match boundary {
        BoundaryKind::Interior => [0.22, 0.24, 0.27],
        BoundaryKind::Convergent => [0.90, 0.25 + 0.2 * (1.0 - stress.abs()), 0.20],
        BoundaryKind::Divergent => [0.20, 0.72, 0.88],
        BoundaryKind::Transform => [0.85, 0.72, 0.22],
    }
}

pub fn ray_sphere_intersect(origin: DVec3, dir: DVec3) -> Option<DVec3> {
    let b = origin.dot(dir);
    let c = origin.length_squared() - 1.0;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t > 0.0 {
        Some((origin + dir * t).normalize())
    } else {
        None
    }
}
