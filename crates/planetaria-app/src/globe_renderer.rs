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
    // Keep texel centers inset by half-texel to eliminate tile border clamping seams
    let safe_uv = clamp(in.uv, vec2<f32>(0.5 / 64.0), vec2<f32>(1.0 - 0.5 / 64.0));
    let tex = textureSample(tile_tex, tile_sampler, safe_uv);
    let albedo = tex.rgb;
    let elev_norm = tex.a;

    let is_terrain = u.atmo_color.w > 0.5;
    let l = normalize(u.light_dir.xyz);
    let v = normalize(u.cam_pos.xyz - in.world_pos);

    if !is_terrain {
        // Plates & Stress overlay: clean, stable diffuse shading with zero gradient flicker
        let ndotl = max(dot(n, l), 0.0);
        let lit = albedo * (0.28 + ndotl * 0.76);
        return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let eps = 1.0 / 64.0;
    let h_r = textureSample(tile_tex, tile_sampler, clamp(safe_uv + vec2<f32>(eps, 0.0), vec2<f32>(0.01), vec2<f32>(0.99))).a;
    let h_u = textureSample(tile_tex, tile_sampler, clamp(safe_uv + vec2<f32>(0.0, eps), vec2<f32>(0.01), vec2<f32>(0.99))).a;
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t_u = normalize(cross(n, up_ref));
    let t_v = normalize(cross(n, t_u));
    let grad = (t_u * (elev_norm - h_r) + t_v * (elev_norm - h_u)) * 18.0;

    let is_water = elev_norm < 0.495;
    let shaded_n = select(normalize(n + grad), n, is_water);
    let ndotl = max(dot(shaded_n, l), 0.0);

    var spec = 0.0;
    if is_water && ndotl > 0.0 {
        let h_vec = normalize(l + v);
        spec = pow(max(dot(n, h_vec), 0.0), 52.0) * 0.38;
    }

    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.4);
    let day_factor = smoothstep(-0.15, 0.35, dot(n, l));
    let atmo = u.atmo_color.rgb * fresnel * (0.25 + 0.75 * day_factor) * 0.78;

    let lit = albedo * (0.16 + ndotl * 0.88) + vec3<f32>(spec) + atmo;
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@vertex
fn vs_atmo(in: VsIn) -> VsOut {
    var out: VsOut;
    let expanded = normalize(in.normal) * 1.045;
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
    let rim = pow(clamp(1.0 - abs(dot(n, v)), 0.0, 1.0), 3.2);
    let day = smoothstep(-0.25, 0.45, dot(n, l));
    let alpha = rim * (0.15 + 0.55 * day) * 0.62;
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
    leaf_vbs: HashMap<(TileId, [u32; 4]), wgpu::Buffer>,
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

        let tile_indices = build_tile_indices(TILE_MESH_GRID);
        let tile_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_tile_ib"),
            contents: bytemuck::cast_slice(&tile_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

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
            leaf_vbs: HashMap::new(),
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

        let mut active_tex_keys = HashSet::new();
        let mut active_vb_keys = HashSet::new();
        let mut draw_items = Vec::with_capacity(visible_tiles.len());

        for (leaf_id, payload, uv_rect) in visible_tiles {
            let tex_key = (payload.id, payload.generation);
            active_tex_keys.insert(tex_key);
            if !self.gpu_tiles.contains_key(&tex_key) {
                let tex = device.create_texture_with_data(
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
                    tex_key,
                    GpuTileTexture {
                        _texture: tex,
                        bind_group: bg,
                    },
                );
            }

            let uv_bits = [
                uv_rect[0].to_bits(),
                uv_rect[1].to_bits(),
                uv_rect[2].to_bits(),
                uv_rect[3].to_bits(),
            ];
            let vb_key = (*leaf_id, uv_bits);
            active_vb_keys.insert(vb_key);
            self.leaf_vbs.entry(vb_key).or_insert_with(|| {
                let verts = build_seamless_leaf_vertices(*leaf_id, *uv_rect);
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("planetaria_leaf_vb"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
                })
            });
            draw_items.push((tex_key, vb_key));
        }

        if self.gpu_tiles.len() > 240 {
            self.gpu_tiles.retain(|k, _| active_tex_keys.contains(k));
        }
        if self.leaf_vbs.len() > 280 {
            self.leaf_vbs.retain(|k, _| active_vb_keys.contains(k));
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

            // 2. Seamless streamed quadtree LOD tiles
            rpass.set_pipeline(&self.tile_pipeline);
            rpass.set_index_buffer(self.tile_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            for (tex_key, vb_key) in &draw_items {
                if let (Some(gpu_tile), Some(vb)) =
                    (self.gpu_tiles.get(tex_key), self.leaf_vbs.get(vb_key))
                {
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

/// Generates seamless unit-sphere tile vertices (`17x17`) so adjacent LODs share exact positions
/// without cracks, splits, z-fighting, or camera-clipping holes.
fn build_seamless_leaf_vertices(leaf_id: TileId, uv_rect: [f32; 4]) -> Vec<TileVertex> {
    let g = TILE_MESH_GRID;
    let (u0, u1, v0, v1) = tile_uv_bounds(leaf_id);
    let mut verts = Vec::with_capacity(g * g);

    for gy in 0..g {
        let tv = gy as f32 / (g - 1) as f32;
        let v = v0 + (v1 - v0) * tv as f64;
        let tex_v = uv_rect[1] + tv * uv_rect[3];
        for gx in 0..g {
            let tu = gx as f32 / (g - 1) as f32;
            let u = u0 + (u1 - u0) * tu as f64;
            let tex_u = uv_rect[0] + tu * uv_rect[2];
            let dir = face_uv_to_sphere(leaf_id.face, u, v);
            let arr = [dir.x as f32, dir.y as f32, dir.z as f32];
            verts.push(TileVertex {
                pos: arr,
                normal: arr,
                uv: [tex_u, tex_v],
            });
        }
    }

    verts
}

fn build_tile_indices(g: usize) -> Vec<u32> {
    let mut idx = Vec::with_capacity((g - 1) * (g - 1) * 6);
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
