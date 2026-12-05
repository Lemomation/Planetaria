use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use eframe::egui_wgpu::wgpu::util::DeviceExt;
use glam::{DVec3, Mat4, Vec3};
use planetaria_core::{face_uv_to_sphere, CubeFace, PlanetArchetype, TileId};
use planetaria_streaming::{
    tile_uv_bounds, TileColorMode, TilePayload, TILE_MESH_GRID, TILE_TEX_SIZE,
};
use std::collections::{HashMap, HashSet};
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

    pub fn to_tile_mode(self) -> TileColorMode {
        match self {
            ViewMode::Terrain => TileColorMode::Terrain,
            ViewMode::Plates => TileColorMode::Plates,
            ViewMode::Stress => TileColorMode::Stress,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct TileVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobeUniforms {
    mvp: [[f32; 4]; 4],
    light_dir: [f32; 4],
    cam_pos: [f32; 4],
    atmo_color: [f32; 4],
}

const TILE_SHADER: &str = r#"
struct Uniforms {
    mvp: mat4x4<f32>,
    light_dir: vec4<f32>,
    cam_pos: vec4<f32>,
    atmo_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var tile_tex: texture_2d<f32>;
@group(0) @binding(2) var tile_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_tile(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = u.mvp * vec4<f32>(in.pos, 1.0);
    out.normal = in.normal;
    out.world_pos = in.pos;
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_tile(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let tex = textureSample(tile_tex, tile_sampler, in.uv);
    let albedo = tex.rgb;
    let elev_norm = tex.a;

    // Micro hillshade from height differences inside the 64x64 streamed tile
    let eps = 1.0 / 64.0;
    let h_r = textureSample(tile_tex, tile_sampler, clamp(in.uv + vec2<f32>(eps, 0.0), vec2<f32>(0.0), vec2<f32>(1.0))).a;
    let h_u = textureSample(tile_tex, tile_sampler, clamp(in.uv + vec2<f32>(0.0, eps), vec2<f32>(0.0), vec2<f32>(1.0))).a;
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t_u = normalize(cross(n, up_ref));
    let t_v = normalize(cross(n, t_u));
    let grad = (t_u * (elev_norm - h_r) + t_v * (elev_norm - h_u)) * 16.0;

    let is_water = elev_norm < 0.495 && u.atmo_color.w > 0.5;
    let shaded_n = select(normalize(n + grad), n, is_water);

    let l = normalize(u.light_dir.xyz);
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let ndotl = max(dot(shaded_n, l), 0.0);

    var spec = 0.0;
    if is_water && ndotl > 0.0 {
        let h_vec = normalize(l + v);
        spec = pow(max(dot(n, h_vec), 0.0), 52.0) * 0.40;
    }

    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.4);
    let day_factor = smoothstep(-0.15, 0.35, dot(n, l));
    let atmo = u.atmo_color.rgb * fresnel * (0.25 + 0.75 * day_factor) * 0.80;

    let lit = albedo * (0.15 + ndotl * 0.90) + vec3<f32>(spec) + atmo;
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@vertex
fn vs_atmo(in: VsIn) -> VsOut {
    var out: VsOut;
    let expanded = normalize(in.normal) * 1.055;
    out.clip_pos = u.mvp * vec4<f32>(expanded, 1.0);
    out.normal = in.normal;
    out.world_pos = expanded;
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_atmo(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let l = normalize(u.light_dir.xyz);
    let rim = pow(clamp(1.0 - abs(dot(n, v)), 0.0, 1.0), 3.0);
    let day = smoothstep(-0.25, 0.45, dot(n, l));
    let alpha = rim * (0.15 + 0.55 * day) * 0.65;
    return vec4<f32>(u.atmo_color.rgb, alpha);
}
"#;

struct GpuTileTexture {
    _texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

pub struct OffscreenGlobeTarget {
    pub width: u32,
    pub height: u32,
    pub color_texture: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
    pub egui_tex_id: egui::TextureId,
}

pub struct StreamedGlobeRenderer {
    tile_pipeline: wgpu::RenderPipeline,
    atmo_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    tile_index_buffer: wgpu::Buffer,
    tile_index_count: u32,
    atmo_vb: wgpu::Buffer,
    atmo_ib: wgpu::Buffer,
    atmo_icount: u32,
    atmo_bg: wgpu::BindGroup,
    gpu_tiles: HashMap<(TileId, u64), GpuTileTexture>,
    pub offscreen: OffscreenGlobeTarget,
}

impl StreamedGlobeRenderer {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Self {
        let device = &render_state.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("planetaria_tile_shader"),
            source: wgpu::ShaderSource::Wgsl(TILE_SHADER.into()),
        });

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_tile_uniforms"),
            contents: bytemuck::bytes_of(&GlobeUniforms {
                mvp: Mat4::IDENTITY.to_cols_array_2d(),
                light_dir: [0.6, 0.5, 0.7, 0.0],
                cam_pos: [0.0, 0.0, 3.0, 0.0],
                atmo_color: [0.28, 0.62, 0.98, 1.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("planetaria_tile_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planetaria_tile_bgl"),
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("planetaria_tile_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TileVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2],
        };

        let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let depth_format = wgpu::TextureFormat::Depth32Float;

        let tile_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("planetaria_tile_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_tile",
                buffers: std::slice::from_ref(&vertex_layout),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_tile",
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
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
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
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
                    format: color_format,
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
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Shared index buffer for 17x17 tile grid + edge skirts (prevents T-junction cracks)
        let tile_indices = build_tile_indices_with_skirts(TILE_MESH_GRID);
        let tile_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_tile_ib"),
            contents: bytemuck::cast_slice(&tile_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Atmosphere shell mesh + 1x1 dummy texture
        let (atmo_verts, atmo_indices) = build_sphere_shell(32);
        let atmo_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_atmo_vb"),
            contents: bytemuck::cast_slice(&atmo_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let atmo_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_atmo_ib"),
            contents: bytemuck::cast_slice(&atmo_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let dummy_tex = device.create_texture_with_data(
            device,
            &render_state.queue,
            &wgpu::TextureDescriptor {
                label: Some("planetaria_dummy_tex"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[0, 0, 0, 0],
        );
        let dummy_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let atmo_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("planetaria_atmo_bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dummy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let (color_texture, color_view, depth_view) = create_offscreen_textures(device, 800, 600);
        let egui_tex_id = render_state
            .renderer
            .write()
            .register_native_texture(device, &color_view, wgpu::FilterMode::Linear);

        Self {
            tile_pipeline,
            atmo_pipeline,
            uniform_buffer,
            bind_group_layout,
            sampler,
            tile_index_buffer,
            tile_index_count: tile_indices.len() as u32,
            atmo_vb,
            atmo_ib,
            atmo_icount: atmo_indices.len() as u32,
            atmo_bg,
            gpu_tiles: HashMap::new(),
            offscreen: OffscreenGlobeTarget {
                width: 800,
                height: 600,
                color_texture,
                color_view,
                depth_view,
                egui_tex_id,
            },
        }
    }

    pub fn ensure_size(&mut self, render_state: &egui_wgpu::RenderState, w: u32, h: u32) {
        let w = w.max(64);
        let h = h.max(64);
        if self.offscreen.width == w && self.offscreen.height == h {
            return;
        }
        let (color_texture, color_view, depth_view) =
            create_offscreen_textures(&render_state.device, w, h);
        render_state
            .renderer
            .write()
            .update_egui_texture_from_wgpu_texture(
                &render_state.device,
                &color_view,
                wgpu::FilterMode::Linear,
                self.offscreen.egui_tex_id,
            );
        self.offscreen.width = w;
        self.offscreen.height = h;
        self.offscreen.color_texture = color_texture;
        self.offscreen.color_view = color_view;
        self.offscreen.depth_view = depth_view;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        mvp: Mat4,
        light_dir: Vec3,
        cam_pos: Vec3,
        archetype: PlanetArchetype,
        view_mode: ViewMode,
        visible_tiles: &[(TileId, Arc<TilePayload>, [f32; 4])],
    ) {
        let device = &render_state.device;
        let queue = &render_state.queue;

        let is_terrain = view_mode == ViewMode::Terrain;
        let atmo_color = match archetype {
            PlanetArchetype::SubEarth => [0.85, 0.45, 0.25, if is_terrain { 1.0 } else { 0.0 }],
            PlanetArchetype::IceWorld => [0.55, 0.85, 0.98, if is_terrain { 1.0 } else { 0.0 }],
            PlanetArchetype::GasGiant => [0.90, 0.72, 0.45, 0.0],
            _ => [0.28, 0.62, 0.98, if is_terrain { 1.0 } else { 0.0 }],
        };

        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&GlobeUniforms {
                mvp: mvp.to_cols_array_2d(),
                light_dir: [light_dir.x, light_dir.y, light_dir.z, 0.0],
                cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
                atmo_color,
            }),
        );

        // Upload any newly streamed tile textures & build per-leaf vertex buffers
        let mut active_keys = HashSet::new();
        let mut draw_items = Vec::with_capacity(visible_tiles.len());

        for (leaf_id, payload, uv_rect) in visible_tiles {
            let key = (payload.id, payload.generation);
            active_keys.insert(key);
            if !self.gpu_tiles.contains_key(&key) {
                let tex = device.create_texture_with_data(
                    device,
                    queue,
                    &wgpu::TextureDescriptor {
                        label: Some("planetaria_tile_tex"),
                        size: wgpu::Extent3d {
                            width: TILE_TEX_SIZE as u32,
                            height: TILE_TEX_SIZE as u32,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &payload.rgba,
                );
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("planetaria_tile_bg"),
                    layout: &self.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                self.gpu_tiles.insert(
                    key,
                    GpuTileTexture {
                        _texture: tex,
                        bind_group: bg,
                    },
                );
            }

            let verts = build_leaf_tile_vertices(*leaf_id, payload, *uv_rect, archetype);
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("planetaria_leaf_vb"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            draw_items.push((key, vb));
        }

        // Keep GPU cache bounded so VRAM stays lean
        if self.gpu_tiles.len() > 240 {
            self.gpu_tiles.retain(|k, _| active_keys.contains(k));
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("planetaria_globe_encoder"),
        });

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("planetaria_globe_rpass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.offscreen.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.offscreen.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // 1. Atmospheric halo
            rpass.set_pipeline(&self.atmo_pipeline);
            rpass.set_bind_group(0, &self.atmo_bg, &[]);
            rpass.set_vertex_buffer(0, self.atmo_vb.slice(..));
            rpass.set_index_buffer(self.atmo_ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..self.atmo_icount, 0, 0..1);

            // 2. Streamed quadtree LOD tiles (Z-buffered)
            rpass.set_pipeline(&self.tile_pipeline);
            rpass.set_index_buffer(self.tile_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            for (key, vb) in &draw_items {
                if let Some(gpu_tile) = self.gpu_tiles.get(key) {
                    rpass.set_bind_group(0, &gpu_tile.bind_group, &[]);
                    rpass.set_vertex_buffer(0, vb.slice(..));
                    rpass.draw_indexed(0..self.tile_index_count, 0, 0..1);
                }
            }
        }

        queue.submit(Some(encoder.finish()));
    }
}

fn create_offscreen_textures(
    device: &wgpu::Device,
    w: u32,
    h: u32,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
    let color_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("planetaria_offscreen_color"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());

    let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("planetaria_offscreen_depth"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

    (color_texture, color_view, depth_view)
}

fn build_leaf_tile_vertices(
    leaf_id: TileId,
    payload: &TilePayload,
    uv_rect: [f32; 4],
    archetype: PlanetArchetype,
) -> Vec<TileVertex> {
    let g = TILE_MESH_GRID;
    let (u0, u1, v0, v1) = tile_uv_bounds(leaf_id);
    let mut verts = Vec::with_capacity(g * g + g * 4);
    let is_fluid = archetype == PlanetArchetype::GasGiant;

    let sample_payload_elev = |u_norm: f32, v_norm: f32| -> f32 {
        if is_fluid {
            return 0.0;
        }
        let lx = (u_norm * (g - 1) as f32).clamp(0.0, (g - 1) as f32);
        let ly = (v_norm * (g - 1) as f32).clamp(0.0, (g - 1) as f32);
        let x0 = lx.floor() as usize;
        let y0 = ly.floor() as usize;
        let x1 = (x0 + 1).min(g - 1);
        let y1 = (y0 + 1).min(g - 1);
        let tx = lx - x0 as f32;
        let ty = ly - y0 as f32;
        let e00 = payload.elevations_km[y0 * g + x0];
        let e10 = payload.elevations_km[y0 * g + x1];
        let e01 = payload.elevations_km[y1 * g + x0];
        let e11 = payload.elevations_km[y1 * g + x1];
        let top = e00 + (e10 - e00) * tx;
        let bot = e01 + (e11 - e01) * tx;
        let elev = top + (bot - top) * ty;
        (elev.max(0.0) / 180.0).min(0.045)
    };

    // Main 17x17 tile vertices
    for gy in 0..g {
        let tv = gy as f32 / (g - 1) as f32;
        let v = v0 + (v1 - v0) * tv as f64;
        let tex_v = uv_rect[1] + tv * uv_rect[3];
        for gx in 0..g {
            let tu = gx as f32 / (g - 1) as f32;
            let u = u0 + (u1 - u0) * tu as f64;
            let tex_u = uv_rect[0] + tu * uv_rect[2];
            let dir = face_uv_to_sphere(leaf_id.face, u, v);
            let disp = sample_payload_elev(tex_u, tex_v);
            let pos = dir * (1.0 + disp as f64);
            verts.push(TileVertex {
                pos: [pos.x as f32, pos.y as f32, pos.z as f32],
                normal: [dir.x as f32, dir.y as f32, dir.z as f32],
                uv: [tex_u, tex_v],
            });
        }
    }

    // 4 edge skirts pushed inward slightly to eliminate T-junction cracks between LODs
    let skirt_drop = 0.008;
    // Top edge (gy = 0)
    for gx in 0..g {
        let mut v = verts[gx];
        v.pos = [
            v.pos[0] - v.normal[0] * skirt_drop,
            v.pos[1] - v.normal[1] * skirt_drop,
            v.pos[2] - v.normal[2] * skirt_drop,
        ];
        verts.push(v);
    }
    // Bottom edge (gy = g - 1)
    for gx in 0..g {
        let mut v = verts[(g - 1) * g + gx];
        v.pos = [
            v.pos[0] - v.normal[0] * skirt_drop,
            v.pos[1] - v.normal[1] * skirt_drop,
            v.pos[2] - v.normal[2] * skirt_drop,
        ];
        verts.push(v);
    }
    // Left edge (gx = 0)
    for gy in 0..g {
        let mut v = verts[gy * g];
        v.pos = [
            v.pos[0] - v.normal[0] * skirt_drop,
            v.pos[1] - v.normal[1] * skirt_drop,
            v.pos[2] - v.normal[2] * skirt_drop,
        ];
        verts.push(v);
    }
    // Right edge (gx = g - 1)
    for gy in 0..g {
        let mut v = verts[gy * g + (g - 1)];
        v.pos = [
            v.pos[0] - v.normal[0] * skirt_drop,
            v.pos[1] - v.normal[1] * skirt_drop,
            v.pos[2] - v.normal[2] * skirt_drop,
        ];
        verts.push(v);
    }

    verts
}

fn build_tile_indices_with_skirts(g: usize) -> Vec<u32> {
    let mut idx = Vec::with_capacity((g - 1) * (g - 1) * 6 + (g - 1) * 24);
    let gu = g as u32;
    for y in 0..(gu - 1) {
        for x in 0..(gu - 1) {
            let i0 = y * gu + x;
            let i1 = i0 + 1;
            let i2 = i0 + gu;
            let i3 = i2 + 1;
            idx.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }

    let base_top = gu * gu;
    let base_bot = base_top + gu;
    let base_left = base_bot + gu;
    let base_right = base_left + gu;

    for i in 0..(gu - 1) {
        // Top skirt
        let e0 = i;
        let e1 = i + 1;
        let s0 = base_top + i;
        let s1 = base_top + i + 1;
        idx.extend_from_slice(&[s0, s1, e0, s1, e1, e0]);

        // Bottom skirt
        let e0 = (gu - 1) * gu + i;
        let e1 = e0 + 1;
        let s0 = base_bot + i;
        let s1 = base_bot + i + 1;
        idx.extend_from_slice(&[e0, e1, s0, e1, s1, s0]);

        // Left skirt
        let e0 = i * gu;
        let e1 = (i + 1) * gu;
        let s0 = base_left + i;
        let s1 = base_left + i + 1;
        idx.extend_from_slice(&[e0, e1, s0, e1, s1, s0]);

        // Right skirt
        let e0 = i * gu + (gu - 1);
        let e1 = (i + 1) * gu + (gu - 1);
        let s0 = base_right + i;
        let s1 = base_right + i + 1;
        idx.extend_from_slice(&[s0, s1, e0, s1, e1, e0]);
    }

    idx
}

fn build_sphere_shell(segs: usize) -> (Vec<TileVertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(6 * (segs + 1) * (segs + 1));
    let mut idx = Vec::with_capacity(6 * segs * segs * 6);
    for face in CubeFace::ALL {
        let base = verts.len() as u32;
        for y in 0..=segs {
            let v = (y as f64 / segs as f64) * 2.0 - 1.0;
            for x in 0..=segs {
                let u = (x as f64 / segs as f64) * 2.0 - 1.0;
                let d = face_uv_to_sphere(face, u, v);
                let arr = [d.x as f32, d.y as f32, d.z as f32];
                verts.push(TileVertex {
                    pos: arr,
                    normal: arr,
                    uv: [0.0, 0.0],
                });
            }
        }
        let s = (segs + 1) as u32;
        for y in 0..segs as u32 {
            for x in 0..segs as u32 {
                let i0 = base + y * s + x;
                let i1 = i0 + 1;
                let i2 = i0 + s;
                let i3 = i2 + 1;
                idx.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }
    }
    (verts, idx)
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
