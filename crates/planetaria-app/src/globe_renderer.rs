use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use eframe::egui_wgpu::wgpu::util::DeviceExt;
use glam::{DVec3, Mat4, Vec3};
use planetaria_core::{face_uv_to_sphere, CubeFace, PlanetArchetype};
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
    pub dir: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobeUniforms {
    mvp: [[f32; 4]; 4],
    light_dir: [f32; 4],
    cam_pos: [f32; 4],
    atmo_color: [f32; 4],
}

const PLANET_SHADER: &str = r#"
struct Uniforms {
    mvp: mat4x4<f32>,
    light_dir: vec4<f32>,
    cam_pos: vec4<f32>,
    atmo_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var planet_cube: texture_cube<f32>;
@group(0) @binding(2) var planet_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) dir: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) dir: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
};

@vertex
fn vs_planet(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = u.mvp * vec4<f32>(in.pos, 1.0);
    out.dir = in.dir;
    out.world_pos = in.pos;
    return out;
}

@fragment
fn fs_planet(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.dir);
    let tex = textureSample(planet_cube, planet_sampler, n);
    let albedo = tex.rgb;
    let elev_norm = tex.a;

    // Hillshade relief using small tangent perturbations in cubemap height (alpha channel).
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t_u = normalize(cross(n, up_ref));
    let t_v = normalize(cross(n, t_u));
    let eps = 0.008;
    let h_u = textureSample(planet_cube, planet_sampler, normalize(n + t_u * eps)).a;
    let h_v = textureSample(planet_cube, planet_sampler, normalize(n + t_v * eps)).a;
    let grad = (t_u * (elev_norm - h_u) + t_v * (elev_norm - h_v)) * 22.0;

    let is_water = elev_norm < 0.495 && u.atmo_color.w > 0.5;
    let shaded_n = select(normalize(n + grad), n, is_water);

    let l = normalize(u.light_dir.xyz);
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let ndotl = max(dot(shaded_n, l), 0.0);

    // Specular ocean glint
    var spec = 0.0;
    if is_water && ndotl > 0.0 {
        let h_vec = normalize(l + v);
        spec = pow(max(dot(n, h_vec), 0.0), 48.0) * 0.42;
    }

    // Atmospheric Fresnel scattering on the limb
    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.4);
    let day_factor = smoothstep(-0.15, 0.35, dot(n, l));
    let atmo = u.atmo_color.rgb * fresnel * (0.25 + 0.75 * day_factor) * 0.85;

    let lit = albedo * (0.14 + ndotl * 0.92) + vec3<f32>(spec) + atmo;
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@vertex
fn vs_atmo(in: VsIn) -> VsOut {
    var out: VsOut;
    let expanded = in.dir * 1.055;
    out.clip_pos = u.mvp * vec4<f32>(expanded, 1.0);
    out.dir = in.dir;
    out.world_pos = expanded;
    return out;
}

@fragment
fn fs_atmo(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.dir);
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let l = normalize(u.light_dir.xyz);
    let rim = pow(clamp(1.0 - abs(dot(n, v)), 0.0, 1.0), 3.0);
    let day = smoothstep(-0.25, 0.45, dot(n, l));
    let alpha = rim * (0.15 + 0.55 * day) * 0.65;
    return vec4<f32>(u.atmo_color.rgb, alpha);
}
"#;

pub struct PlanetCubeData {
    pub face_size: u32,
    pub faces_rgba: [Vec<u8>; 6],
    pub version: u64,
    pub atmo_color: [f32; 4],
}

pub struct GlobeGpuState {
    planet_pipeline: wgpu::RenderPipeline,
    atmo_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    cube_texture: wgpu::Texture,
    cube_size: u32,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    bind_group: wgpu::BindGroup,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    cube_version: u64,
}

impl GlobeGpuState {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("planetaria_cube_shader"),
            source: wgpu::ShaderSource::Wgsl(PLANET_SHADER.into()),
        });

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_uniforms"),
            contents: bytemuck::bytes_of(&GlobeUniforms {
                mvp: Mat4::IDENTITY.to_cols_array_2d(),
                light_dir: [0.6, 0.5, 0.7, 0.0],
                cam_pos: [0.0, 0.0, 3.0, 0.0],
                atmo_color: [0.25, 0.58, 0.95, 1.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let cube_size = 128;
        let cube_texture = Self::create_cube_texture(device, cube_size);
        let cube_view = cube_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("planetaria_cube_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planetaria_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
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
                        view_dimension: wgpu::TextureViewDimension::Cube,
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

        let bind_group = Self::create_bind_group(
            device,
            &bind_group_layout,
            &uniform_buffer,
            &cube_view,
            &sampler,
        );

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("planetaria_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GlobeVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
        };

        let planet_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("planetaria_planet_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_planet",
                buffers: std::slice::from_ref(&vertex_layout),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_planet",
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

        let atmo_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("planetaria_atmo_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_atmo",
                buffers: &[vertex_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_atmo",
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (verts, indices) = build_smooth_sphere_mesh(48);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_sphere_vb"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_sphere_ib"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let _ = queue;

        Self {
            planet_pipeline,
            atmo_pipeline,
            uniform_buffer,
            cube_texture,
            cube_size,
            bind_group_layout,
            sampler,
            bind_group,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            cube_version: 0,
        }
    }

    fn create_cube_texture(device: &wgpu::Device, size: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("planetaria_cube_tex"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        cube_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("planetaria_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(cube_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }
}

pub struct GlobeCallback {
    pub mvp: Mat4,
    pub light_dir: Vec3,
    pub cam_pos: Vec3,
    pub cube_data: Arc<PlanetCubeData>,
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
                cam_pos: [self.cam_pos.x, self.cam_pos.y, self.cam_pos.z, 0.0],
                atmo_color: self.cube_data.atmo_color,
            };
            queue.write_buffer(&state.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

            if state.cube_version != self.cube_data.version {
                let size = self.cube_data.face_size;
                if state.cube_size != size {
                    state.cube_texture = GlobeGpuState::create_cube_texture(device, size);
                    state.cube_size = size;
                    let view = state.cube_texture.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::Cube),
                        ..Default::default()
                    });
                    state.bind_group = GlobeGpuState::create_bind_group(
                        device,
                        &state.bind_group_layout,
                        &state.uniform_buffer,
                        &view,
                        &state.sampler,
                    );
                }

                for (layer, bytes) in self.cube_data.faces_rgba.iter().enumerate() {
                    queue.write_texture(
                        wgpu::ImageCopyTexture {
                            texture: &state.cube_texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: 0,
                                z: layer as u32,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytes,
                        wgpu::ImageDataLayout {
                            offset: 0,
                            bytes_per_row: Some(4 * size),
                            rows_per_image: Some(size),
                        },
                        wgpu::Extent3d {
                            width: size,
                            height: size,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                state.cube_version = self.cube_data.version;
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
            // 1. Atmospheric limb halo behind/around the planet
            render_pass.set_pipeline(&state.atmo_pipeline);
            render_pass.set_bind_group(0, &state.bind_group, &[]);
            render_pass.set_vertex_buffer(0, state.vertex_buffer.slice(..));
            render_pass.set_index_buffer(state.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..state.index_count, 0, 0..1);

            // 2. Seamless shaded planet sphere
            render_pass.set_pipeline(&state.planet_pipeline);
            render_pass.set_bind_group(0, &state.bind_group, &[]);
            render_pass.draw_indexed(0..state.index_count, 0, 0..1);
        }
    }
}

fn build_smooth_sphere_mesh(segs: usize) -> (Vec<GlobeVertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(6 * (segs + 1) * (segs + 1));
    let mut indices = Vec::with_capacity(6 * segs * segs * 6);

    for face in CubeFace::ALL {
        let base_vertex = vertices.len() as u32;
        for y in 0..=segs {
            let v = (y as f64 / segs as f64) * 2.0 - 1.0;
            for x in 0..=segs {
                let u = (x as f64 / segs as f64) * 2.0 - 1.0;
                let dir = face_uv_to_sphere(face, u, v);
                let d = [dir.x as f32, dir.y as f32, dir.z as f32];
                vertices.push(GlobeVertex { pos: d, dir: d });
            }
        }
        let stride = (segs + 1) as u32;
        for y in 0..segs as u32 {
            for x in 0..segs as u32 {
                let i0 = base_vertex + y * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }
    }
    (vertices, indices)
}

/// Converts standard GPU cubemap `(layer, u, v)` in `[-1, 1]` to a unit sphere vector.
fn cubemap_layer_uv_to_dir(layer: usize, u: f64, v: f64) -> DVec3 {
    // Standard D3D12/Vulkan/wgpu cubemap face basis:
    let raw = match layer {
        0 => DVec3::new(1.0, -v, -u),  // +X
        1 => DVec3::new(-1.0, -v, u),  // -X
        2 => DVec3::new(u, 1.0, v),    // +Y
        3 => DVec3::new(u, -1.0, -v),  // -Y
        4 => DVec3::new(u, -v, 1.0),   // +Z
        _ => DVec3::new(-u, -v, -1.0), // -Z
    };
    raw.normalize()
}

pub fn build_planet_cubemap(world: &TectonicWorld, view_mode: ViewMode, version: u64) -> PlanetCubeData {
    let size = 128u32;
    let mut faces_rgba: [Vec<u8>; 6] = std::array::from_fn(|_| Vec::with_capacity((size * size * 4) as usize));
    let is_terrain = view_mode == ViewMode::Terrain;

    for (layer, buf) in faces_rgba.iter_mut().enumerate() {
        for y in 0..size {
            let v = ((y as f64 + 0.5) / size as f64) * 2.0 - 1.0;
            for x in 0..size {
                let u = ((x as f64 + 0.5) / size as f64) * 2.0 - 1.0;
                let dir = cubemap_layer_uv_to_dir(layer, u, v);
                let (elev_km, stress, water_flow) = world.sample_bilinear(dir);
                let cell = world.sample(dir);

                let rgb = match view_mode {
                    ViewMode::Terrain => {
                        terrain_color(world.config.archetype, cell.crust_type, elev_km, water_flow)
                    }
                    ViewMode::Plates => {
                        let c = world.plates[cell.plate_id as usize].color;
                        [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
                    }
                    ViewMode::Stress => stress_color(cell.boundary, stress),
                };

                let elev_byte = (((elev_km + 10.0) / 20.0).clamp(0.0, 1.0) * 255.0) as u8;
                buf.push((rgb[0].clamp(0.0, 1.0) * 255.0) as u8);
                buf.push((rgb[1].clamp(0.0, 1.0) * 255.0) as u8);
                buf.push((rgb[2].clamp(0.0, 1.0) * 255.0) as u8);
                buf.push(elev_byte);
            }
        }
    }

    let atmo_color = match world.config.archetype {
        PlanetArchetype::SubEarth => [0.85, 0.45, 0.25, if is_terrain { 1.0 } else { 0.0 }],
        PlanetArchetype::IceWorld => [0.55, 0.85, 0.98, if is_terrain { 1.0 } else { 0.0 }],
        PlanetArchetype::GasGiant => [0.90, 0.72, 0.45, 0.0],
        _ => [0.28, 0.62, 0.98, if is_terrain { 1.0 } else { 0.0 }],
    };

    PlanetCubeData {
        face_size: size,
        faces_rgba,
        version,
        atmo_color,
    }
}

fn terrain_color(
    archetype: PlanetArchetype,
    crust: CrustType,
    elev_km: f32,
    water_flow: f32,
) -> [f32; 3] {
    if crust == CrustType::FluidBand {
        let t = (elev_km * 0.5 + 0.5).clamp(0.0, 1.0);
        return [0.56 + 0.34 * t, 0.40 + 0.38 * t, 0.25 + 0.30 * t];
    }

    if elev_km < 0.0 {
        let t = (1.0 + elev_km / 6.0).clamp(0.0, 1.0);
        return [0.04 + 0.12 * t, 0.14 + 0.32 * t, 0.32 + 0.38 * t];
    }

    let mut land = match archetype {
        PlanetArchetype::SubEarth => {
            // Rusty basaltic lowlands to dusty ochre highlands
            let t = (elev_km / 6.0).clamp(0.0, 1.0);
            [0.52 + 0.28 * t, 0.28 + 0.22 * t, 0.18 + 0.16 * t]
        }
        PlanetArchetype::IceWorld => {
            let t = (elev_km / 5.0).clamp(0.0, 1.0);
            [0.68 + 0.25 * t, 0.78 + 0.18 * t, 0.88 + 0.10 * t]
        }
        _ => {
            if elev_km < 0.7 {
                let t = (elev_km / 0.7).clamp(0.0, 1.0);
                [0.20 + 0.14 * t, 0.44 + 0.06 * t, 0.20 - 0.02 * t]
            } else if elev_km < 2.8 {
                let t = ((elev_km - 0.7) / 2.1).clamp(0.0, 1.0);
                [0.34 + 0.20 * t, 0.48 - 0.06 * t, 0.20 + 0.08 * t]
            } else {
                let t = ((elev_km - 2.8) / 3.8).clamp(0.0, 1.0);
                [0.54 + 0.40 * t, 0.44 + 0.48 * t, 0.34 + 0.58 * t]
            }
        }
    };

    // Blend carved rivers & basin lakes cleanly onto land
    if water_flow > 0.05 {
        let w = (water_flow * 0.9).clamp(0.0, 0.95);
        let river_col = [0.14, 0.46, 0.72];
        land = [
            land[0] * (1.0 - w) + river_col[0] * w,
            land[1] * (1.0 - w) + river_col[1] * w,
            land[2] * (1.0 - w) + river_col[2] * w,
        ];
    }
    land
}

fn stress_color(boundary: BoundaryKind, stress: f32) -> [f32; 3] {
    match boundary {
        BoundaryKind::Interior => [0.20, 0.23, 0.27],
        BoundaryKind::Convergent => [0.92, 0.22 + 0.20 * (1.0 - stress.abs()), 0.18],
        BoundaryKind::Divergent => [0.18, 0.74, 0.90],
        BoundaryKind::Transform => [0.88, 0.74, 0.22],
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
