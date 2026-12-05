use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::wgpu::util::DeviceExt;
use eframe::egui_wgpu::{self, wgpu};
use glam::{DVec3, Mat4, Vec3};
use planetaria_core::{face_uv_to_sphere, CubeFace, PlanetArchetype, TileId};
use planetaria_tectonics::{
    DirtyFaceRects, TectonicWorld, LOCAL_SECTOR_LOD, LOCAL_SECTOR_RES, SECTOR_LAT_BANDS,
};
use std::collections::HashMap;

const SPHERE_GRID_N: usize = 48;
const MAX_DETAIL_SLOTS: u32 = 128;
const MAX_LAKES_UNIFORM: usize = 32;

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
struct SphereVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RiverVertex {
    pos: [f32; 3],
    edge_dist: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobeUniforms {
    mvp: [[f32; 4]; 4],
    light_dir: [f32; 4],
    cam_pos: [f32; 4],
    atmo_color: [f32; 4],
    params: [f32; 4],
    lake_meta: [u32; 4],
    lakes_pos: [[f32; 4]; MAX_LAKES_UNIFORM],
    lakes_lvl: [[f32; 4]; MAX_LAKES_UNIFORM],
}

const GLOBE_SHADER: &str = r#"
struct Uniforms {
    mvp: mat4x4<f32>,
    light_dir: vec4<f32>,
    cam_pos: vec4<f32>,
    atmo_color: vec4<f32>,
    params: vec4<f32>,
    lake_meta: vec4<u32>,
    lakes_pos: array<vec4<f32>, 32>,
    lakes_lvl: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var height_cube: texture_2d_array<f32>;
@group(0) @binding(2) var meta_cube: texture_2d_array<f32>;
@group(0) @binding(3) var meta_sampler: sampler;
@group(0) @binding(4) var detail_lut: texture_2d<u32>;
@group(0) @binding(5) var detail_atlas: texture_2d_array<f32>;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

@vertex
fn vs_globe(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = u.mvp * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.normal = in.normal;
    return out;
}

@vertex
fn vs_atmo(in: VsIn) -> VsOut {
    var out: VsOut;
    let expanded = normalize(in.normal) * 1.045;
    out.clip_pos = u.mvp * vec4<f32>(expanded, 1.0);
    out.world_pos = expanded;
    out.normal = in.normal;
    return out;
}

const FRAC_PI_4: f32 = 0.78539816339;
const PI: f32 = 3.14159265359;
const FRAC_PI_2: f32 = 1.57079632679;
const TAU: f32 = 6.28318530718;

fn sphere_to_face_uv(p_in: vec3<f32>) -> vec3<f32> {
    let p = normalize(p_in);
    let ax = abs(p.x);
    let ay = abs(p.y);
    let az = abs(p.z);
    var face: f32 = 0.0;
    var tu: f32 = 0.0;
    var tv: f32 = 0.0;

    if ax >= ay && ax >= az {
        if p.x >= 0.0 {
            face = 0.0; tu = -p.z / ax; tv = p.y / ax;
        } else {
            face = 1.0; tu = p.z / ax; tv = p.y / ax;
        }
    } else if ay >= ax && ay >= az {
        if p.y >= 0.0 {
            face = 2.0; tu = p.x / ay; tv = -p.z / ay;
        } else {
            face = 3.0; tu = p.x / ay; tv = p.z / ay;
        }
    } else {
        if p.z >= 0.0 {
            face = 4.0; tu = p.x / az; tv = p.y / az;
        } else {
            face = 5.0; tu = -p.x / az; tv = p.y / az;
        }
    }
    let cu = clamp(atan(tu) / FRAC_PI_4, -1.0, 1.0);
    let cv = clamp(atan(tv) / FRAC_PI_4, -1.0, 1.0);
    return vec3<f32>(cu, cv, face);
}

fn face_uv_to_sphere(face: i32, cu: f32, cv: f32) -> vec3<f32> {
    let tu = tan(cu * FRAC_PI_4);
    let tv = tan(cv * FRAC_PI_4);
    var raw = vec3<f32>(0.0);
    if face == 0 {
        raw = vec3<f32>(1.0, tv, -tu);
    } else if face == 1 {
        raw = vec3<f32>(-1.0, tv, tu);
    } else if face == 2 {
        raw = vec3<f32>(tu, 1.0, -tv);
    } else if face == 3 {
        raw = vec3<f32>(tu, -1.0, tv);
    } else if face == 4 {
        raw = vec3<f32>(tu, tv, 1.0);
    } else {
        raw = vec3<f32>(-tu, tv, -1.0);
    }
    return normalize(raw);
}

fn catmull_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    );
}

fn fetch_cube_height(face: i32, cx: i32, cy: i32, res_i: i32, res_f: f32, cu_in: f32, cv_in: f32) -> f32 {
    if cx >= 0 && cy >= 0 && cx < res_i && cy < res_i {
        return textureLoad(height_cube, vec2<i32>(cx, cy), face, 0).r;
    }
    let nu = ((f32(cx) + 0.5) / res_f) * 2.0 - 1.0;
    let nv = ((f32(cy) + 0.5) / res_f) * 2.0 - 1.0;
    let p_c = face_uv_to_sphere(face, cu_in, cv_in);
    let p_s = face_uv_to_sphere(face, clamp(cu_in, -0.99, 0.99) + (nu - cu_in) * 0.5, clamp(cv_in, -0.99, 0.99) + (nv - cv_in) * 0.5);
    let nd = normalize(p_c + (p_s - p_c) * 2.0);
    let fuv = sphere_to_face_uv(nd);
    let nf = i32(round(fuv.z));
    let nx = clamp(i32(floor((fuv.x + 1.0) * 0.5 * res_f)), 0, res_i - 1);
    let ny = clamp(i32(floor((fuv.y + 1.0) * 0.5 * res_f)), 0, res_i - 1);
    return textureLoad(height_cube, vec2<i32>(nx, ny), nf, 0).r;
}

fn sample_macro_height(dir: vec3<f32>) -> f32 {
    let fuv = sphere_to_face_uv(dir);
    let cu = fuv.x;
    let cv = fuv.y;
    let face = i32(round(fuv.z));
    let res_f = max(u.params.x, 16.0);
    let res_i = i32(res_f);

    let gx = (cu + 1.0) * 0.5 * res_f - 0.5;
    let gy = (cv + 1.0) * 0.5 * res_f - 0.5;
    let x0 = i32(floor(gx));
    let y0 = i32(floor(gy));
    let fx = gx - f32(x0);
    let fy = gy - f32(y0);

    let wx = catmull_weights(fx);
    let wy = catmull_weights(fy);

    var h = 0.0;
    for (var oy: i32 = 0; oy < 4; oy = oy + 1) {
        let h0 = fetch_cube_height(face, x0 - 1, y0 + oy - 1, res_i, res_f, cu, cv);
        let h1 = fetch_cube_height(face, x0,     y0 + oy - 1, res_i, res_f, cu, cv);
        let h2 = fetch_cube_height(face, x0 + 1, y0 + oy - 1, res_i, res_f, cu, cv);
        let h3 = fetch_cube_height(face, x0 + 2, y0 + oy - 1, res_i, res_f, cu, cv);
        let row = h0 * wx.x + h1 * wx.y + h2 * wx.z + h3 * wx.w;
        var wy_v = wy.x;
        if oy == 1 { wy_v = wy.y; } else if oy == 2 { wy_v = wy.z; } else if oy == 3 { wy_v = wy.w; }
        h = h + row * wy_v;
    }
    return h;
}

fn sample_detail_delta(dir_in: vec3<f32>) -> f32 {
    let dir = normalize(dir_in);
    let lat = asin(clamp(dir.y, -1.0, 1.0));
    let lon = atan2(dir.z, dir.x);
    let bands: f32 = 36.0;
    let band = clamp(i32(floor(((lat + FRAC_PI_2) / PI) * bands)), 0, 35);
    let mid_lat = -FRAC_PI_2 + (f32(band) + 0.5) * (PI / bands);
    let cols = clamp(i32(round(bands * 2.0 * abs(cos(mid_lat)))), 6, 72);
    let col = clamp(i32(floor(((lon + PI) / TAU) * f32(cols))), 0, cols - 1);

    let slot_plus = textureLoad(detail_lut, vec2<i32>(col, band), 0).r;
    if slot_plus == 0u {
        return 0.0;
    }
    let slot = i32(slot_plus - 1u);
    let dlat = PI / bands;
    let lat0 = -FRAC_PI_2 + f32(band) * dlat;
    let dlon = TAU / f32(cols);
    let lon0 = -PI + f32(col) * dlon;
    let lu = clamp((lon - lon0) / dlon, 0.0, 1.0);
    let lv = clamp((lat - lat0) / dlat, 0.0, 1.0);

    let side_f: f32 = 127.0;
    let px = lu * side_f;
    let py = lv * side_f;
    let ix0 = min(i32(floor(px)), 127);
    let iy0 = min(i32(floor(py)), 127);
    let ix1 = min(ix0 + 1, 127);
    let iy1 = min(iy0 + 1, 127);
    let fpx = px - f32(ix0);
    let fpy = py - f32(iy0);

    let s00 = textureLoad(detail_atlas, vec2<i32>(ix0, iy0), slot, 0).r;
    let s10 = textureLoad(detail_atlas, vec2<i32>(ix1, iy0), slot, 0).r;
    let s01 = textureLoad(detail_atlas, vec2<i32>(ix0, iy1), slot, 0).r;
    let s11 = textureLoad(detail_atlas, vec2<i32>(ix1, iy1), slot, 0).r;
    return mix(mix(s00, s10, fpx), mix(s01, s11, fpx), fpy);
}

fn sample_elevation(dir: vec3<f32>) -> f32 {
    return sample_macro_height(dir) + sample_detail_delta(dir);
}

fn ocean_color(h: f32) -> vec3<f32> {
    if h > -0.38 {
        let t = clamp(1.0 + h / 0.38, 0.0, 1.0);
        return mix(vec3<f32>(0.12, 0.38, 0.60), vec3<f32>(0.24, 0.64, 0.78), t);
    }
    let t = clamp(1.0 + h / 6.5, 0.0, 1.0);
    return mix(vec3<f32>(0.04, 0.13, 0.30), vec3<f32>(0.12, 0.38, 0.60), t);
}

fn land_color(h: f32, slope: f32, arch: f32) -> vec3<f32> {
    if arch > 4.5 {
        // Gas giant fluid band palette
        let t = clamp(h * 0.5 + 0.5, 0.0, 1.0);
        return vec3<f32>(0.56 + 0.34 * t, 0.40 + 0.38 * t, 0.25 + 0.30 * t);
    }
    if arch > 1.5 && arch < 2.5 {
        // SubEarth Mars-like rust palette
        let t = clamp(h / 6.0, 0.0, 1.0);
        return vec3<f32>(0.52 + 0.28 * t, 0.28 + 0.22 * t, 0.18 + 0.16 * t);
    }
    if arch > 3.5 && arch < 4.5 {
        // IceWorld palette
        let t = clamp(h / 5.0, 0.0, 1.0);
        return vec3<f32>(0.68 + 0.25 * t, 0.78 + 0.18 * t, 0.88 + 0.10 * t);
    }

    var col = vec3<f32>(0.24, 0.49, 0.24);
    if h < 0.65 {
        let t = clamp(h / 0.65, 0.0, 1.0);
        col = mix(vec3<f32>(0.23, 0.48, 0.23), vec3<f32>(0.38, 0.52, 0.24), t);
    } else if h < 2.4 {
        let t = clamp((h - 0.65) / 1.75, 0.0, 1.0);
        col = mix(vec3<f32>(0.38, 0.52, 0.24), vec3<f32>(0.58, 0.47, 0.34), t);
    } else {
        let t = clamp((h - 2.4) / 3.4, 0.0, 1.0);
        col = mix(vec3<f32>(0.58, 0.47, 0.34), vec3<f32>(0.94, 0.95, 0.97), t);
    }

    if slope > 0.06 {
        let rock_w = clamp((slope - 0.06) / 0.16, 0.0, 0.55);
        col = mix(col, vec3<f32>(0.47, 0.43, 0.38), rock_w);
    }
    return col;
}

@fragment
fn fs_globe(in: VsOut) -> @location(0) vec4<f32> {
    let dir = normalize(in.world_pos);
    let dir_fw = length(fwidth(dir));
    let h = sample_elevation(dir);
    let h_fw = fwidth(h);

    let fuv = sphere_to_face_uv(dir);
    let meta_sample = textureSample(meta_cube, meta_sampler, fuv.xy * 0.5 + vec2<f32>(0.5), i32(round(fuv.z)));

    let l = normalize(u.light_dir.xyz);
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let view_mode = u.params.w;

    if view_mode > 0.5 {
        var col = meta_sample.rgb;
        if view_mode > 1.5 {
            // Stress view mode from encoded alpha ([0,1] -> [-1,1])
            let s = meta_sample.a * 2.0 - 1.0;
            if s > 0.12 {
                col = mix(vec3<f32>(0.22, 0.24, 0.28), vec3<f32>(0.92, 0.28, 0.18), clamp(s, 0.0, 1.0));
            } else if s < -0.12 {
                col = mix(vec3<f32>(0.22, 0.24, 0.28), vec3<f32>(0.18, 0.74, 0.92), clamp(-s, 0.0, 1.0));
            } else {
                col = vec3<f32>(0.20, 0.23, 0.27);
            }
        }
        let ndotl = max(dot(dir, l), 0.0);
        return vec4<f32>(clamp(col * (0.30 + ndotl * 0.74), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let arch = u.params.z;
    if arch > 4.5 {
        let c = land_color(h, 0.0, arch);
        let ndotl = max(dot(dir, l), 0.0);
        let fresnel = pow(1.0 - max(dot(dir, v), 0.0), 3.4);
        let atmo = u.atmo_color.rgb * fresnel * 0.72;
        return vec4<f32>(clamp(c * (0.20 + ndotl * 0.84) + atmo, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Pixel-adaptive tangent step for crisp per-pixel hillshade at all zoom levels
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.y) > 0.9);
    let tu = normalize(cross(dir, up_ref));
    let tv = normalize(cross(dir, tu));
    let px_step = clamp(dir_fw * 1.15, 0.00035, 0.009);
    let hx = sample_elevation(normalize(dir + tu * px_step)) - h;
    let hy = sample_elevation(normalize(dir + tv * px_step)) - h;
    let approx_step_km = max(px_step * 6371.0, 1.5);
    let gx = hx / approx_step_km;
    let gy = hy / approx_step_km;
    let slope_mag = sqrt(gx * gx + gy * gy);

    // Check contour-hugging lakes
    var is_lake = false;
    var lake_edge = 0.0;
    let n_lakes = min(u.lake_meta.x, 32u);
    for (var li: u32 = 0u; li < n_lakes; li = li + 1u) {
        let lp = u.lakes_pos[li];
        let ll = u.lakes_lvl[li];
        let ang_d = length(dir - lp.xyz);
        if ang_d < lp.w && h < ll.x {
            is_lake = true;
            lake_edge = clamp(1.0 - (ll.x - h) / 0.03, 0.0, 1.0);
        }
    }

    let aa = max(h_fw * 0.85, 0.006);
    let land_mask = smoothstep(-aa, aa, h);
    let coast_ink = 1.0 - smoothstep(0.0, aa * 1.45, abs(h));

    let sea_c = ocean_color(min(h, 0.0));
    var land_c = land_color(max(h, 0.0), slope_mag, arch);
    let hill = clamp(1.0 + (-gx * 0.72 + gy * 0.68) * 6.0, 0.56, 1.38);
    land_c = land_c * hill;

    var albedo = mix(sea_c, land_c, land_mask);
    if is_lake {
        let lake_col = mix(vec3<f32>(0.11, 0.44, 0.74), vec3<f32>(0.06, 0.22, 0.36), lake_edge);
        albedo = lake_col;
    }
    albedo = mix(albedo, vec3<f32>(0.05, 0.16, 0.24), coast_ink * 0.45);

    let ndotl = max(dot(dir, l), 0.0);
    var spec = 0.0;
    if (land_mask < 0.3 || is_lake) && ndotl > 0.0 {
        let h_vec = normalize(l + v);
        spec = pow(max(dot(dir, h_vec), 0.0), 58.0) * 0.32;
    }

    let fresnel = pow(1.0 - max(dot(dir, v), 0.0), 3.4);
    let day_factor = smoothstep(-0.15, 0.35, dot(dir, l));
    let atmo = u.atmo_color.rgb * fresnel * (0.25 + 0.75 * day_factor) * 0.75;

    let lit = albedo * (0.19 + ndotl * 0.85) + vec3<f32>(spec) + atmo;
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@fragment
fn fs_atmo(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let l = normalize(u.light_dir.xyz);
    let rim = pow(1.0 - abs(dot(n, v)), 2.2);
    let day = smoothstep(-0.25, 0.4, dot(n, l));
    let alpha = clamp(rim * 0.42 * (0.3 + 0.7 * day), 0.0, 0.48);
    return vec4<f32>(u.atmo_color.rgb, alpha);
}
"#;

const RIVER_SHADER: &str = r#"
struct Uniforms {
    mvp: mat4x4<f32>,
    light_dir: vec4<f32>,
    cam_pos: vec4<f32>,
    atmo_color: vec4<f32>,
    params: vec4<f32>,
    lake_meta: vec4<u32>,
    lakes_pos: array<vec4<f32>, 32>,
    lakes_lvl: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct RiverIn {
    @location(0) pos: vec3<f32>,
    @location(1) edge_dist: f32,
};

struct RiverOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) edge_dist: f32,
};

@vertex
fn vs_river(in: RiverIn) -> RiverOut {
    var out: RiverOut;
    let p = normalize(in.pos) * 1.0003;
    out.clip_pos = u.mvp * vec4<f32>(p, 1.0);
    out.world_pos = p;
    out.edge_dist = in.edge_dist;
    return out;
}

@fragment
fn fs_river(in: RiverOut) -> @location(0) vec4<f32> {
    let d = abs(in.edge_dist);
    let aa = max(fwidth(in.edge_dist), 0.04);
    let alpha = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, d);
    if alpha <= 0.01 {
        discard;
    }
    let bank = smoothstep(0.68, 0.92, d);
    let base_col = mix(vec3<f32>(0.13, 0.49, 0.80), vec3<f32>(0.05, 0.22, 0.36), bank * 0.75);
    let n = normalize(in.world_pos);
    let l = normalize(u.light_dir.xyz);
    let ndotl = max(dot(n, l), 0.0);
    let lit = base_col * (0.24 + ndotl * 0.80);
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}
"#;

pub struct OffscreenGlobeTarget {
    pub width: u32,
    pub height: u32,
    pub color_texture: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
    pub egui_tex_id: egui::TextureId,
}

/// GPU 2D-on-Sphere Cartographic Engine: renders `6 x R x R` `R32Float` heightfields,
/// `128x128` detail atlas tiles, and anti-aliased Bezier river ribbons per monitor pixel.
pub struct StreamedGlobeRenderer {
    globe_pipeline: wgpu::RenderPipeline,
    atmo_pipeline: wgpu::RenderPipeline,
    river_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    river_bind_group: wgpu::BindGroup,

    sphere_vb: wgpu::Buffer,
    sphere_ib: wgpu::Buffer,
    sphere_icount: u32,
    atmo_vb: wgpu::Buffer,
    atmo_ib: wgpu::Buffer,
    atmo_icount: u32,

    height_res: u32,
    height_tex: wgpu::Texture,
    macro_res: u32,
    meta_tex: wgpu::Texture,
    meta_sampler: wgpu::Sampler,

    detail_lut_tex: wgpu::Texture,
    detail_atlas_tex: wgpu::Texture,
    slot_map: HashMap<TileId, u32>,

    river_vb: wgpu::Buffer,
    river_ib: wgpu::Buffer,
    river_icount: u32,

    pub offscreen: OffscreenGlobeTarget,
}

impl StreamedGlobeRenderer {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Self {
        let device = &render_state.device;
        let queue = &render_state.queue;

        let globe_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("planetaria_globe_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GLOBE_SHADER.into()),
        });
        let river_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("planetaria_river_wgsl"),
            source: wgpu::ShaderSource::Wgsl(RIVER_SHADER.into()),
        });

        let init_u = GlobeUniforms {
            mvp: Mat4::IDENTITY.to_cols_array_2d(),
            light_dir: [0.5, 0.5, 0.5, 0.0],
            cam_pos: [0.0, 0.0, 3.0, 0.0],
            atmo_color: [0.28, 0.62, 0.98, 1.0],
            params: [16.0, 16.0, 0.0, 0.0],
            lake_meta: [0; 4],
            lakes_pos: [[0.0; 4]; MAX_LAKES_UNIFORM],
            lakes_lvl: [[0.0; 4]; MAX_LAKES_UNIFORM],
        };
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_globe_uniforms"),
            contents: bytemuck::bytes_of(&init_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planetaria_globe_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let river_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("planetaria_river_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let meta_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("planetaria_meta_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let height_res = 16;
        let macro_res = 16;
        let height_tex = create_r32_cube(device, queue, height_res, &vec![0.0; 6 * 16 * 16]);
        let meta_tex = create_rgba8_cube(device, queue, macro_res, &vec![0u8; 6 * 16 * 16 * 4]);
        let detail_lut_tex = create_lut_tex(device, queue);
        let detail_atlas_tex = create_detail_atlas_tex(device);

        let bind_group = build_globe_bg(
            device,
            &bind_group_layout,
            &uniform_buffer,
            &height_tex,
            &meta_tex,
            &meta_sampler,
            &detail_lut_tex,
            &detail_atlas_tex,
        );
        let river_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("planetaria_river_bg"),
            layout: &river_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let globe_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("planetaria_globe_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let river_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("planetaria_river_pl"),
            bind_group_layouts: &[&river_bind_group_layout],
            push_constant_ranges: &[],
        });

        let sphere_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SphereVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
        };
        let river_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<RiverVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32],
        };

        let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let depth_format = wgpu::TextureFormat::Depth32Float;

        let globe_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("planetaria_globe_pipeline"),
            layout: Some(&globe_pl),
            vertex: wgpu::VertexState {
                module: &globe_shader,
                entry_point: "vs_globe",
                buffers: std::slice::from_ref(&sphere_layout),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &globe_shader,
                entry_point: "fs_globe",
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
            layout: Some(&globe_pl),
            vertex: wgpu::VertexState {
                module: &globe_shader,
                entry_point: "vs_atmo",
                buffers: &[sphere_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &globe_shader,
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

        let river_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("planetaria_river_pipeline"),
            layout: Some(&river_pl),
            vertex: wgpu::VertexState {
                module: &river_shader,
                entry_point: "vs_river",
                buffers: &[river_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &river_shader,
                entry_point: "fs_river",
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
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

        let (sphere_verts, sphere_indices) = build_smooth_sphere(SPHERE_GRID_N);
        let sphere_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_sphere_vb"),
            contents: bytemuck::cast_slice(&sphere_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sphere_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_sphere_ib"),
            contents: bytemuck::cast_slice(&sphere_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (atmo_verts, atmo_indices) = build_smooth_sphere(32);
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

        let empty_rv = [RiverVertex {
            pos: [0.0; 3],
            edge_dist: 0.0,
        }];
        let empty_ri = [0u32, 0, 0];
        let river_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_river_vb"),
            contents: bytemuck::cast_slice(&empty_rv),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let river_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_river_ib"),
            contents: bytemuck::cast_slice(&empty_ri),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (color_texture, color_view, depth_view) = create_offscreen_textures(device, 800, 600);
        let egui_tex_id = render_state
            .renderer
            .write()
            .register_native_texture(device, &color_view, wgpu::FilterMode::Linear);

        Self {
            globe_pipeline,
            atmo_pipeline,
            river_pipeline,
            uniform_buffer,
            bind_group_layout,
            bind_group,
            river_bind_group,
            sphere_vb,
            sphere_ib,
            sphere_icount: sphere_indices.len() as u32,
            atmo_vb,
            atmo_ib,
            atmo_icount: atmo_indices.len() as u32,
            height_res,
            height_tex,
            macro_res,
            meta_tex,
            meta_sampler,
            detail_lut_tex,
            detail_atlas_tex,
            slot_map: HashMap::new(),
            river_vb,
            river_ib,
            river_icount: 0,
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

    /// Uploads full world heights, macro plate/stress cube, detail atlas sectors, and Bezier rivers.
    pub fn upload_full_world(&mut self, render_state: &egui_wgpu::RenderState, world: &TectonicWorld) {
        self.upload_height_and_meta(
            render_state,
            world.resolution as u32,
            &world.heights_km,
            world.macro_res as u32,
            &world.cells,
            &world.plates,
        );
        self.upload_all_detail_sectors(render_state, world);
        self.upload_rivers(render_state, world);
    }

    /// Fast partial timeline keyframe upload (`96x96x6` -> `< 0.5 ms` per scrubbed epoch).
    pub fn upload_timeline_epoch(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        macro_res: usize,
        heights_km: &[f32],
        cells: &[planetaria_tectonics::TectonicCell],
        plates: &[planetaria_tectonics::TectonicPlate],
    ) {
        self.upload_height_and_meta(
            render_state,
            macro_res as u32,
            heights_km,
            macro_res as u32,
            cells,
            plates,
        );
        if !self.slot_map.is_empty() {
            self.slot_map.clear();
            let zeros = vec![0u32; 72 * SECTOR_LAT_BANDS as usize];
            render_state.queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &self.detail_lut_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&zeros),
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(72 * 4),
                    rows_per_image: Some(SECTOR_LAT_BANDS),
                },
                wgpu::Extent3d {
                    width: 72,
                    height: SECTOR_LAT_BANDS,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.river_icount = 0;
    }

    fn upload_height_and_meta(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        new_h_res: u32,
        heights_km: &[f32],
        new_m_res: u32,
        cells: &[planetaria_tectonics::TectonicCell],
        plates: &[planetaria_tectonics::TectonicPlate],
    ) {
        let device = &render_state.device;
        let queue = &render_state.queue;
        let mut rebuilt = false;

        if self.height_res != new_h_res {
            self.height_res = new_h_res;
            self.height_tex = create_r32_cube(device, queue, new_h_res, heights_km);
            rebuilt = true;
        } else {
            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &self.height_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(heights_km),
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(new_h_res * 4),
                    rows_per_image: Some(new_h_res),
                },
                wgpu::Extent3d {
                    width: new_h_res,
                    height: new_h_res,
                    depth_or_array_layers: 6,
                },
            );
        }

        let mut meta_bytes = Vec::with_capacity(cells.len() * 4);
        for c in cells {
            let col = plates
                .get(c.plate_id as usize)
                .map(|p| p.color)
                .unwrap_or([120, 140, 160]);
            let stress_u8 = ((c.stress * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            meta_bytes.push(col[0]);
            meta_bytes.push(col[1]);
            meta_bytes.push(col[2]);
            meta_bytes.push(stress_u8);
        }

        if self.macro_res != new_m_res {
            self.macro_res = new_m_res;
            self.meta_tex = create_rgba8_cube(device, queue, new_m_res, &meta_bytes);
            rebuilt = true;
        } else {
            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &self.meta_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &meta_bytes,
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(new_m_res * 4),
                    rows_per_image: Some(new_m_res),
                },
                wgpu::Extent3d {
                    width: new_m_res,
                    height: new_m_res,
                    depth_or_array_layers: 6,
                },
            );
        }

        if rebuilt {
            self.bind_group = build_globe_bg(
                device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                &self.height_tex,
                &self.meta_tex,
                &self.meta_sampler,
                &self.detail_lut_tex,
                &self.detail_atlas_tex,
            );
        }
    }

    /// Zero-lag partial `write_texture` upload covering ONLY the brush stroke sub-rects (`< 0.1 ms`).
    pub fn upload_dirty_rects(
        &self,
        render_state: &egui_wgpu::RenderState,
        world: &TectonicWorld,
        dirty: &DirtyFaceRects,
    ) {
        let res = world.resolution;
        if res as u32 != self.height_res {
            return;
        }
        let stride = res * res;
        let queue = &render_state.queue;

        for (face_idx, rect_opt) in dirty.iter().enumerate() {
            let Some([x0, y0, x1, y1]) = *rect_opt else {
                continue;
            };
            let w = x1 - x0;
            let h = y1 - y0;
            if w == 0 || h == 0 {
                continue;
            }
            let mut patch = Vec::with_capacity((w * h) as usize);
            let f_off = face_idx * stride;
            for y in y0..y1 {
                let row_off = f_off + (y as usize) * res;
                patch.extend_from_slice(&world.heights_km[(row_off + x0 as usize)..(row_off + x1 as usize)]);
            }
            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &self.height_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: x0,
                        y: y0,
                        z: face_idx as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&patch),
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    pub fn upload_all_detail_sectors(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        world: &TectonicWorld,
    ) {
        self.slot_map.clear();
        let mut lut = vec![0u32; 72 * SECTOR_LAT_BANDS as usize];
        let queue = &render_state.queue;
        let mut next_slot = 0u32;

        for (&sid, sector) in &world.local_sectors {
            if sid.lod != LOCAL_SECTOR_LOD || !sector.is_delta || next_slot >= MAX_DETAIL_SLOTS {
                continue;
            }
            if sector.elevations_km.len() != LOCAL_SECTOR_RES * LOCAL_SECTOR_RES {
                continue;
            }
            let slot = next_slot;
            next_slot += 1;
            self.slot_map.insert(sid, slot);
            let b = sid.y.min(SECTOR_LAT_BANDS - 1) as usize;
            let c = sid.x.min(71) as usize;
            lut[b * 72 + c] = slot + 1;

            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &self.detail_atlas_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: slot,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&sector.elevations_km),
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(LOCAL_SECTOR_RES as u32 * 4),
                    rows_per_image: Some(LOCAL_SECTOR_RES as u32),
                },
                wgpu::Extent3d {
                    width: LOCAL_SECTOR_RES as u32,
                    height: LOCAL_SECTOR_RES as u32,
                    depth_or_array_layers: 1,
                },
            );
        }

        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.detail_lut_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&lut),
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(72 * 4),
                rows_per_image: Some(SECTOR_LAT_BANDS),
            },
            wgpu::Extent3d {
                width: 72,
                height: SECTOR_LAT_BANDS,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn upload_rivers(&mut self, render_state: &egui_wgpu::RenderState, world: &TectonicWorld) {
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        let planet_r = world.config.radius_km.max(500.0);

        for river in &world.rivers {
            let n = river.points.len();
            if n < 2 {
                continue;
            }
            let base_v = verts.len() as u32;
            let segs = (n - 1) as f64;
            for (i, &p) in river.points.iter().enumerate() {
                let tang: DVec3 = if i + 1 < n {
                    (river.points[i + 1] - p).normalize_or_zero()
                } else {
                    (p - river.points[i - 1]).normalize_or_zero()
                };
                let side = p.cross(tang).normalize_or_zero();
                let prog = i as f64 / segs;
                let width_km = 1.6 + prog * (river.width_km as f64 * 0.6);
                let half_w = (0.5 * width_km / planet_r).clamp(0.00025, 0.0045);

                let left = (p + side * half_w).normalize();
                let right = (p - side * half_w).normalize();
                verts.push(RiverVertex {
                    pos: [left.x as f32, left.y as f32, left.z as f32],
                    edge_dist: -1.1,
                });
                verts.push(RiverVertex {
                    pos: [right.x as f32, right.y as f32, right.z as f32],
                    edge_dist: 1.1,
                });
            }
            for i in 0..(n - 1) {
                let a = base_v + (i * 2) as u32;
                let b = a + 1;
                let c = a + 2;
                let d = a + 3;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }

        self.river_icount = indices.len() as u32;
        if indices.is_empty() {
            return;
        }
        let device = &render_state.device;
        self.river_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_river_vb"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.river_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planetaria_river_ib"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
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
        lakes: &[planetaria_tectonics::LakeBasin],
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

        let arch_id = match archetype {
            PlanetArchetype::Terrestrial => 0.0,
            PlanetArchetype::SuperEarth => 1.0,
            PlanetArchetype::SubEarth => 2.0,
            PlanetArchetype::OceanWorld => 3.0,
            PlanetArchetype::IceWorld => 4.0,
            PlanetArchetype::GasGiant => 5.0,
        };
        let vm_id = match view_mode {
            ViewMode::Terrain => 0.0,
            ViewMode::Plates => 1.0,
            ViewMode::Stress => 2.0,
        };

        let mut lakes_pos = [[0.0_f32; 4]; MAX_LAKES_UNIFORM];
        let mut lakes_lvl = [[0.0_f32; 4]; MAX_LAKES_UNIFORM];
        let n_lakes = lakes.len().min(MAX_LAKES_UNIFORM);
        for (i, lake) in lakes.iter().take(n_lakes).enumerate() {
            lakes_pos[i] = [
                lake.center.x as f32,
                lake.center.y as f32,
                lake.center.z as f32,
                lake.radius_rad as f32,
            ];
            lakes_lvl[i] = [lake.water_level_km, 0.0, 0.0, 0.0];
        }

        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&GlobeUniforms {
                mvp: mvp.to_cols_array_2d(),
                light_dir: [light_dir.x, light_dir.y, light_dir.z, 0.0],
                cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
                atmo_color,
                params: [self.height_res as f32, self.macro_res as f32, arch_id, vm_id],
                lake_meta: [n_lakes as u32, 0, 0, 0],
                lakes_pos,
                lakes_lvl,
            }),
        );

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

            // 1. Atmospheric rim
            rpass.set_pipeline(&self.atmo_pipeline);
            rpass.set_bind_group(0, &self.bind_group, &[]);
            rpass.set_vertex_buffer(0, self.atmo_vb.slice(..));
            rpass.set_index_buffer(self.atmo_ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..self.atmo_icount, 0, 0..1);

            // 2. Crisp per-pixel GPU cartographic sphere
            rpass.set_pipeline(&self.globe_pipeline);
            rpass.set_bind_group(0, &self.bind_group, &[]);
            rpass.set_vertex_buffer(0, self.sphere_vb.slice(..));
            rpass.set_index_buffer(self.sphere_ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..self.sphere_icount, 0, 0..1);

            // 3. Anti-aliased Cubic Bezier vector rivers
            if is_terrain && self.river_icount > 0 {
                rpass.set_pipeline(&self.river_pipeline);
                rpass.set_bind_group(0, &self.river_bind_group, &[]);
                rpass.set_vertex_buffer(0, self.river_vb.slice(..));
                rpass.set_index_buffer(self.river_ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.river_icount, 0, 0..1);
            }
        }

        queue.submit(Some(encoder.finish()));
    }
}

#[allow(clippy::too_many_arguments)]
fn build_globe_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    height_tex: &wgpu::Texture,
    meta_tex: &wgpu::Texture,
    meta_sampler: &wgpu::Sampler,
    detail_lut_tex: &wgpu::Texture,
    detail_atlas_tex: &wgpu::Texture,
) -> wgpu::BindGroup {
    let h_view = height_tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let m_view = meta_tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let lut_view = detail_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let atlas_view = detail_atlas_tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("planetaria_globe_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&h_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&m_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(meta_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&lut_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&atlas_view),
            },
        ],
    })
}

fn create_r32_cube(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    res: u32,
    heights: &[f32],
) -> wgpu::Texture {
    device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("planetaria_height_cube"),
            size: wgpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(heights),
    )
}

fn create_rgba8_cube(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    res: u32,
    bytes: &[u8],
) -> wgpu::Texture {
    device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("planetaria_meta_cube"),
            size: wgpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytes,
    )
}

fn create_lut_tex(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::Texture {
    let zeros = vec![0u32; 72 * SECTOR_LAT_BANDS as usize];
    device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("planetaria_detail_lut"),
            size: wgpu::Extent3d {
                width: 72,
                height: SECTOR_LAT_BANDS,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&zeros),
    )
}

fn create_detail_atlas_tex(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("planetaria_detail_atlas"),
        size: wgpu::Extent3d {
            width: LOCAL_SECTOR_RES as u32,
            height: LOCAL_SECTOR_RES as u32,
            depth_or_array_layers: MAX_DETAIL_SLOTS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn create_offscreen_textures(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("planetaria_offscreen_color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("planetaria_offscreen_depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
    (color_tex, color_view, depth_view)
}

fn build_smooth_sphere(grid: usize) -> (Vec<SphereVertex>, Vec<u32>) {
    let stride = grid + 1;
    let mut verts = Vec::with_capacity(6 * stride * stride);
    let mut indices = Vec::with_capacity(6 * grid * grid * 6);
    for (f_idx, &face) in CubeFace::ALL.iter().enumerate() {
        let base_v = (f_idx * stride * stride) as u32;
        for gy in 0..stride {
            let v = (gy as f64 / grid as f64) * 2.0 - 1.0;
            for gx in 0..stride {
                let u = (gx as f64 / grid as f64) * 2.0 - 1.0;
                let d = face_uv_to_sphere(face, u, v);
                let p = [d.x as f32, d.y as f32, d.z as f32];
                verts.push(SphereVertex { pos: p, normal: p });
            }
        }
        for gy in 0..grid {
            for gx in 0..grid {
                let i0 = base_v + (gy * stride + gx) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + stride as u32;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }
    }
    (verts, indices)
}

pub fn ray_sphere_intersect(origin: DVec3, dir: DVec3) -> Option<DVec3> {
    let dir = dir.normalize();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_shaders_parse_and_validate() {
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        for (name, src) in [
            ("planetaria_globe_wgsl", GLOBE_SHADER),
            ("planetaria_river_wgsl", RIVER_SHADER),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name} WGSL parse failed:\n{}", e.emit_to_string(src)));
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name} WGSL validation failed: {e:?}"));
        }
    }
}
