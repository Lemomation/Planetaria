use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::wgpu::util::DeviceExt;
use eframe::egui_wgpu::{self, wgpu};
use glam::{DVec3, Vec3};
use planetaria_core::{
    face_uv_to_sphere, CubeFace, PlanetArchetype, TileId,
};
use planetaria_tectonics::{
    ClimateField, DirtyFaceRects, TectonicWorld, LOCAL_SECTOR_LOD, LOCAL_SECTOR_RES,
    SECTOR_LAT_BANDS,
};
use std::collections::HashMap;

const MAX_DETAIL_SLOTS: u32 = 128;
const MAX_LAKES_UNIFORM: usize = 32;

/// High-precision camera frame centered on `focus_dir` (`f64` -> camera-local tangent space)
/// enabling smooth zooming from orbital space (`32,000+ km`) down to street/house scale (`~30 m`).
#[derive(Debug, Clone, Copy)]
pub struct GlobeCamera {
    pub focus_dir: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub alt_rad: f64,
    pub tan_half_fov: f64,
    pub aspect: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Terrain,
    Temperature,
    Precipitation,
    Currents,
    Plates,
    Stress,
}

impl ViewMode {
    pub fn label(self) -> &'static str {
        match self {
            ViewMode::Terrain => "Terrain",
            ViewMode::Temperature => "Temp",
            ViewMode::Precipitation => "Precip",
            ViewMode::Currents => "Currents",
            ViewMode::Plates => "Plates",
            ViewMode::Stress => "Stress",
        }
    }

    pub fn next(self) -> Self {
        match self {
            ViewMode::Terrain => ViewMode::Temperature,
            ViewMode::Temperature => ViewMode::Precipitation,
            ViewMode::Precipitation => ViewMode::Currents,
            ViewMode::Currents => ViewMode::Plates,
            ViewMode::Plates => ViewMode::Stress,
            ViewMode::Stress => ViewMode::Terrain,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderPreset {
    Relief3D,
    Flat2D,
}

impl ShaderPreset {
    pub fn label(self) -> &'static str {
        match self {
            ShaderPreset::Relief3D => "Relief 3D",
            ShaderPreset::Flat2D => "Flat 2D",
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
    cam_focus: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    light_dir: [f32; 4],
    atmo_color: [f32; 4],
    params: [f32; 4],
    render_opts: [f32; 4],
    tree_frac: [f32; 4],
    tree_base: [i32; 4],
    lake_meta: [u32; 4],
    lakes_pos: [[f32; 4]; MAX_LAKES_UNIFORM],
    lakes_lvl: [[f32; 4]; MAX_LAKES_UNIFORM],
}

const GLOBE_SHADER: &str = r#"
struct Uniforms {
    cam_focus: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    light_dir: vec4<f32>,
    atmo_color: vec4<f32>,
    params: vec4<f32>,
    render_opts: vec4<f32>,
    tree_frac: vec4<f32>,
    tree_base: vec4<i32>,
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
@group(0) @binding(6) var climate_cube: texture_2d_array<f32>;
@group(0) @binding(7) var biome_cube: texture_2d_array<f32>;
@group(0) @binding(8) var paint_cube: texture_2d_array<f32>;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_globe(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(in.pos.xy, 0.5, 1.0);
    out.ndc = in.pos.xy;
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

fn fetch_cube_height(face: i32, cx: i32, cy: i32, res_i: i32, res_f: f32) -> f32 {
    if cx >= 0 && cy >= 0 && cx < res_i && cy < res_i {
        return textureLoad(height_cube, vec2<i32>(cx, cy), face, 0).r;
    }
    // Exact spherical continuation across cube edges + smooth bilinear sample on neighbor face
    let nu = clamp(((f32(cx) + 0.5) / res_f) * 2.0 - 1.0, -1.85, 1.85);
    let nv = clamp(((f32(cy) + 0.5) / res_f) * 2.0 - 1.0, -1.85, 1.85);
    let nd = face_uv_to_sphere(face, nu, nv);
    let fuv = sphere_to_face_uv(nd);
    let nf = i32(round(fuv.z));
    let nfx_g = clamp((fuv.x + 1.0) * 0.5 * res_f - 0.5, 0.0, res_f - 1.001);
    let nfy_g = clamp((fuv.y + 1.0) * 0.5 * res_f - 0.5, 0.0, res_f - 1.001);
    let xa = i32(floor(nfx_g));
    let ya = i32(floor(nfy_g));
    let xb = min(xa + 1, res_i - 1);
    let yb = min(ya + 1, res_i - 1);
    let tx = nfx_g - f32(xa);
    let ty = nfy_g - f32(ya);
    let s00 = textureLoad(height_cube, vec2<i32>(xa, ya), nf, 0).r;
    let s10 = textureLoad(height_cube, vec2<i32>(xb, ya), nf, 0).r;
    let s01 = textureLoad(height_cube, vec2<i32>(xa, yb), nf, 0).r;
    let s11 = textureLoad(height_cube, vec2<i32>(xb, yb), nf, 0).r;
    return mix(mix(s00, s10, tx), mix(s01, s11, tx), ty);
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
        let h0 = fetch_cube_height(face, x0 - 1, y0 + oy - 1, res_i, res_f);
        let h1 = fetch_cube_height(face, x0,     y0 + oy - 1, res_i, res_f);
        let h2 = fetch_cube_height(face, x0 + 1, y0 + oy - 1, res_i, res_f);
        let h3 = fetch_cube_height(face, x0 + 2, y0 + oy - 1, res_i, res_f);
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

fn hash_u32(ip: vec3<i32>, seed_offset: u32) -> u32 {
    var n = bitcast<u32>(ip.x) * 374761393u
        + bitcast<u32>(ip.y) * 668265263u
        + bitcast<u32>(ip.z) * 2147483647u
        + u.lake_meta.y
        + seed_offset;
    n = (n ^ (n >> 13u)) * 1274126177u;
    n = n ^ (n >> 16u);
    return n;
}

fn hash3(ip: vec3<i32>, seed_offset: u32) -> f32 {
    let n = hash_u32(ip, seed_offset);
    return f32(n & 0x00ffffffu) * (1.0 / 16777215.0) * 2.0 - 1.0;
}

fn hash3_vec(ip: vec3<i32>, seed_offset: u32) -> vec3<f32> {
    let x = hash_u32(ip, seed_offset);
    let y = hash_u32(ip, seed_offset + 17u);
    let z = hash_u32(ip, seed_offset + 37u);
    return vec3<f32>(
        f32(x & 0xffffu) * (1.0 / 65535.0),
        f32(y & 0xffffu) * (1.0 / 65535.0),
        f32(z & 0xffffu) * (1.0 / 65535.0),
    );
}

fn grad3(ip: vec3<i32>, seed_offset: u32) -> vec3<f32> {
    let n = hash_u32(ip, seed_offset);
    let gx = select(-1.0, 1.0, (n & 1u) == 0u);
    let gy = select(-1.0, 1.0, (n & 2u) == 0u);
    let gz = select(-1.0, 1.0, (n & 4u) == 0u);
    let sel = (n >> 3u) % 3u;
    if sel == 0u {
        return vec3<f32>(gx, gy, 0.0);
    }
    if sel == 1u {
        return vec3<f32>(gx, 0.0, gz);
    }
    return vec3<f32>(0.0, gy, gz);
}

fn simplex_contrib(d: vec3<f32>, g: vec3<f32>) -> f32 {
    let t = 0.6 - dot(d, d);
    if t < 0.0 {
        return 0.0;
    }
    let t2 = t * t;
    return t2 * t2 * dot(g, d);
}

/// Isotropic 3D Simplex noise in [-1, 1] with zero cubic lattice artifacts.
fn noise3(p: vec3<f32>, seed_offset: u32) -> f32 {
    let F3 = 0.3333333333;
    let G3 = 0.1666666667;
    let s = (p.x + p.y + p.z) * F3;
    let i = floor(p + vec3<f32>(s));
    let t = (i.x + i.y + i.z) * G3;
    let x0 = p - (i - vec3<f32>(t));

    var i1 = vec3<i32>(0, 0, 0);
    var i2 = vec3<i32>(0, 0, 0);
    if x0.x >= x0.y {
        if x0.y >= x0.z {
            i1 = vec3<i32>(1, 0, 0);
            i2 = vec3<i32>(1, 1, 0);
        } else if x0.x >= x0.z {
            i1 = vec3<i32>(1, 0, 0);
            i2 = vec3<i32>(1, 0, 1);
        } else {
            i1 = vec3<i32>(0, 0, 1);
            i2 = vec3<i32>(1, 0, 1);
        }
    } else if x0.y < x0.z {
        i1 = vec3<i32>(0, 0, 1);
        i2 = vec3<i32>(0, 1, 1);
    } else if x0.x < x0.z {
        i1 = vec3<i32>(0, 1, 0);
        i2 = vec3<i32>(0, 1, 1);
    } else {
        i1 = vec3<i32>(0, 1, 0);
        i2 = vec3<i32>(1, 1, 0);
    }

    let x1 = x0 - vec3<f32>(i1) + vec3<f32>(G3);
    let x2 = x0 - vec3<f32>(i2) + vec3<f32>(2.0 * G3);
    let x3 = x0 - vec3<f32>(1.0 - 3.0 * G3);

    let ii = vec3<i32>(i);
    let n0 = simplex_contrib(x0, grad3(ii, seed_offset));
    let n1 = simplex_contrib(x1, grad3(ii + i1, seed_offset));
    let n2 = simplex_contrib(x2, grad3(ii + i2, seed_offset));
    let n3 = simplex_contrib(x3, grad3(ii + vec3<i32>(1, 1, 1), seed_offset));
    return clamp(32.0 * (n0 + n1 + n2 + n3), -1.0, 1.0);
}

fn fbm_carto(p: vec3<f32>, px_km: f32) -> f32 {
    var sum = 0.0;
    var amp = 0.55;
    var freq = 1.0;
    var norm = 0.0;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let w = clamp(1.0 - (px_km * freq * 0.012 - 1.2) * 0.35, 0.0, 1.0);
        if w > 0.01 {
            sum = sum + noise3(p * freq, u32(i * 101)) * amp * w;
            norm = norm + amp * w;
        }
        freq = freq * 2.25;
        amp = amp * 0.58;
    }
    return sum / max(norm, 1.0);
}

fn ridged_carto(p: vec3<f32>, px_km: f32) -> f32 {
    var sum = 0.0;
    var amp = 0.58;
    var freq = 1.0;
    var weight = 1.0;
    var norm = 0.0;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let w = clamp(1.0 - (px_km * freq * 0.010 - 1.2) * 0.35, 0.0, 1.0);
        if w > 0.01 {
            var n = 1.0 - abs(noise3(p * freq, u32(907 + i * 131)));
            n = n * n * weight;
            weight = clamp(n * 1.65, 0.2, 1.0);
            sum = sum + n * amp * w;
            norm = norm + amp * w;
        }
        freq = freq * 2.20;
        amp = amp * 0.52;
    }
    return sum / max(norm, 1.0);
}

fn sample_elevation(dir: vec3<f32>) -> f32 {
    return sample_macro_height(dir) + sample_detail_delta(dir);
}

fn sample_carto_elevation(dir: vec3<f32>, px_km: f32, stress_pos: f32) -> f32 {
    let base_h = sample_elevation(dir);
    let detail_str = u.render_opts.y;
    let arch = u.params.z;
    if detail_str <= 0.01 || arch > 4.5 || base_h < -0.95 {
        return base_h;
    }
    // Pixel-scale Mandelbrot coastline & alpine ridge detail, zero-faded in deep sea
    let warp = vec3<f32>(
        noise3(dir * 16.0, 31u),
        noise3(dir * 16.0, 67u),
        noise3(dir * 16.0, 97u),
    ) * 0.011;
    let wp = dir + warp;

    let coast_band = pow(clamp(1.0 - abs(base_h) / 0.72, 0.0, 1.0), 1.5);
    let coast_fret = fbm_carto(wp * 42.0, px_km) * 0.28 * coast_band;

    let upland_w = clamp((base_h - 0.20) / 1.45, 0.0, 1.0);
    let ridge_v = ridged_carto(wp * 52.0, px_km);
    let crag = (ridge_v - 0.38) * 0.46 * upland_w * (0.50 + stress_pos * 0.90);

    return base_h + (coast_fret + crag) * detail_str;
}

fn land_color(h: f32, slope: f32, arch: f32) -> vec3<f32> {
    if arch > 4.5 {
        let t = clamp(h * 0.5 + 0.5, 0.0, 1.0);
        return vec3<f32>(0.56 + 0.34 * t, 0.40 + 0.38 * t, 0.25 + 0.30 * t);
    }
    if arch > 1.5 && arch < 2.5 {
        let t = clamp(h / 6.0, 0.0, 1.0);
        return mix(vec3<f32>(0.36, 0.14, 0.07), vec3<f32>(0.76, 0.36, 0.18), t);
    }
    if arch > 3.5 && arch < 4.5 {
        let t = clamp(h / 5.0, 0.0, 1.0);
        return mix(vec3<f32>(0.42, 0.62, 0.80), vec3<f32>(0.90, 0.94, 0.98), t);
    }

    let e = clamp(h / 7.5, 0.0, 1.0);
    let l0 = vec3<f32>(0.863, 0.723, 0.352); // #efdca0 warm sandy coast
    let l1 = vec3<f32>(0.292, 0.578, 0.144); // #93c86b bright coastal green
    let l2 = vec3<f32>(0.212, 0.497, 0.114); // #7fbb5f lush lowland
    let l3 = vec3<f32>(0.381, 0.552, 0.144); // #a6c46a chartreuse midland
    let l4 = vec3<f32>(0.638, 0.552, 0.202); // #d1c47c golden plateau
    let l5 = vec3<f32>(0.552, 0.323, 0.122); // #c49a62 warm ochre hills
    let l6 = vec3<f32>(0.332, 0.181, 0.093); // #9c7656 mountain brown
    let l7 = vec3<f32>(0.694, 0.651, 0.624); // #d9d3cf alpine grey
    let l8 = vec3<f32>(1.000, 1.000, 1.000); // #ffffff snow crest

    var col = l0;
    if e < 0.008 {
        col = mix(l0, l1, e / 0.008);
    } else if e < 0.065 {
        col = mix(l1, l2, (e - 0.008) / 0.057);
    } else if e < 0.170 {
        col = mix(l2, l3, (e - 0.065) / 0.105);
    } else if e < 0.300 {
        col = mix(l3, l4, (e - 0.170) / 0.130);
    } else if e < 0.450 {
        col = mix(l4, l5, (e - 0.300) / 0.150);
    } else if e < 0.620 {
        col = mix(l5, l6, (e - 0.450) / 0.170);
    } else if e < 0.780 {
        col = mix(l6, l7, (e - 0.620) / 0.160);
    } else {
        col = mix(l7, l8, (e - 0.780) / 0.220);
    }

    if slope > 0.075 {
        let rock_w = clamp((slope - 0.075) / 0.16, 0.0, 0.58);
        col = mix(col, vec3<f32>(0.340, 0.285, 0.245), rock_w);
    }
    return col;
}

// Tree-crown stipple centered in focus-relative integer grid (supports 3D shaded & Flat 2D top-down presets)
fn trees_3d_shifted(
    p_rel: vec3<f32>,
    base_i: vec3<i32>,
    density: f32,
    fbase: vec3<f32>,
    east: vec3<f32>,
    north: vec3<f32>,
    flat_2d: bool,
) -> vec4<f32> {
    let base_c = vec3<i32>(floor(p_rel - vec3<f32>(0.5)));
    var best_y: f32 = -1e9;
    var best = vec4<f32>(0.0);
    for (var dz: i32 = 0; dz < 2; dz = dz + 1) {
        for (var dy: i32 = 0; dy < 2; dy = dy + 1) {
            for (var dx: i32 = 0; dx < 2; dx = dx + 1) {
                let cell_rel = base_c + vec3<i32>(dx, dy, dz);
                let h3 = hash3_vec(base_i + cell_rel, 409u);
                if h3.z > density {
                    continue;
                }
                let ctr = vec3<f32>(cell_rel) + vec3<f32>(0.22) + h3 * 0.56;
                let r = 0.48 + 0.16 * h3.x;
                let dp = p_rel - ctr;
                let dist = length(dp) / r;
                if dist < 1.0 {
                    let depth_key = -dot(ctr, north);
                    if depth_key > best_y {
                        best_y = depth_key;
                        let rim = smoothstep(0.66, 0.96, dist);
                        var col: vec3<f32>;
                        if flat_2d {
                            col = fbase * (0.90 + 0.14 * h3.y);
                            col = mix(col, fbase * 0.62, rim * 0.55);
                        } else {
                            let sx = dot(dp, east) / r;
                            let sy = dot(dp, north) / r;
                            let lit = clamp(1.0 - length(vec2<f32>(sx + 0.28, sy - 0.32)) / 1.45, 0.0, 1.0);
                            col = fbase * (0.64 + 0.68 * lit) * (0.86 + 0.24 * h3.y);
                            col = mix(col, fbase * 0.32, rim * 0.85);
                        }
                        best = vec4<f32>(col, 1.0 - smoothstep(0.88, 1.0, dist));
                    }
                }
            }
        }
    }
    return best;
}

// Local cell noise centered on focus_dir so sub-kilometer ground grain stays rock-steady
fn micro_noise_shifted(p_rel: vec3<f32>, base_i: vec3<i32>, seed_off: u32) -> f32 {
    let i0 = vec3<i32>(floor(p_rel));
    let f = p_rel - vec3<f32>(i0);
    let u_s = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let b = base_i + i0;
    let n000 = hash3(b + vec3<i32>(0, 0, 0), seed_off);
    let n100 = hash3(b + vec3<i32>(1, 0, 0), seed_off);
    let n010 = hash3(b + vec3<i32>(0, 1, 0), seed_off);
    let n110 = hash3(b + vec3<i32>(1, 1, 0), seed_off);
    let n001 = hash3(b + vec3<i32>(0, 0, 1), seed_off);
    let n101 = hash3(b + vec3<i32>(1, 0, 1), seed_off);
    let n011 = hash3(b + vec3<i32>(0, 1, 1), seed_off);
    let n111 = hash3(b + vec3<i32>(1, 1, 1), seed_off);
    let nx00 = mix(n000, n100, u_s.x);
    let nx10 = mix(n010, n110, u_s.x);
    let nx01 = mix(n001, n101, u_s.x);
    let nx11 = mix(n011, n111, u_s.x);
    let nxy0 = mix(nx00, nx10, u_s.y);
    let nxy1 = mix(nx01, nx11, u_s.y);
    return mix(nxy0, nxy1, u_s.z) * 2.0 - 1.0;
}

// Distinct linear RGB palette per BiomeId
fn biome_base_color(id: i32, h: f32) -> vec3<f32> {
    if id == 0 {
        return vec3<f32>(0.011, 0.156, 0.026); // TropicalRainforest #1B6E2D (Deep jungle green)
    }
    if id == 1 {
        return vec3<f32>(0.036, 0.254, 0.044); // TropicalSeasonalForest #358A3B
    }
    if id == 2 {
        return vec3<f32>(0.026, 0.254, 0.054); // TemperateBroadleafForest #2D8A42
    }
    if id == 3 {
        return vec3<f32>(0.007, 0.074, 0.033); // BorealTaiga #144D33 (Deeper pine green)
    }
    if id == 4 {
        return vec3<f32>(0.270, 0.638, 0.078); // Grassland #8FD14F (Bright lime green)
    }
    if id == 5 {
        return vec3<f32>(0.462, 0.584, 0.072); // Savanna #B5C94C
    }
    if id == 6 {
        return vec3<f32>(0.262, 0.392, 0.076); // MediterraneanScrub #8DA84E
    }
    if id == 7 {
        return vec3<f32>(0.597, 0.479, 0.107); // Steppe #CBB85C
    }
    if id == 8 {
        return vec3<f32>(0.807, 0.552, 0.138); // HotDesert #E8C468
    }
    if id == 9 {
        return vec3<f32>(0.672, 0.515, 0.246); // ColdDesert #D6BE88
    }
    if id == 10 {
        return vec3<f32>(0.061, 0.171, 0.091); // Swamp #467355
    }
    if id == 11 {
        return vec3<f32>(0.258, 0.305, 0.188); // Tundra #8C9678
    }
    if id == 12 {
        return vec3<f32>(0.250, 0.231, 0.205); // AlpineRock #8A857E
    }
    if id == 13 {
        return vec3<f32>(0.905, 0.940, 1.000); // Glacier #F4F8FF
    }
    // Fallback by elevation if out of range
    return land_color(h, 0.0, 0.0);
}

fn ocean_regime_color(id: i32, h: f32) -> vec3<f32> {
    let depth = clamp(-h / 6.0, 0.0, 1.0);
    let t = pow(depth, 0.55);
    if id == 17 {
        // SeaIce #D9EEF7
        return vec3<f32>(0.694, 0.855, 0.928);
    }
    if id == 14 {
        // WarmOcean: bright aqua-turquoise shallows -> warm cerulean
        let s = vec3<f32>(0.055, 0.655, 0.810);
        let m = vec3<f32>(0.022, 0.380, 0.640);
        let d = vec3<f32>(0.014, 0.210, 0.480);
        if t < 0.25 {
            return mix(s, m, t / 0.25);
        }
        return mix(m, d, (t - 0.25) / 0.75);
    }
    if id == 16 {
        // ColdOcean: cool steel-slate shallows -> deep indigo
        let s = vec3<f32>(0.107, 0.275, 0.435);
        let m = vec3<f32>(0.032, 0.120, 0.265);
        let d = vec3<f32>(0.010, 0.042, 0.125);
        if t < 0.25 {
            return mix(s, m, t / 0.25);
        }
        return mix(m, d, (t - 0.25) / 0.75);
    }
    // TemperateOcean (15): balanced Loremapper cerulean
    let s = vec3<f32>(0.125, 0.520, 0.745);
    let m = vec3<f32>(0.028, 0.235, 0.495);
    let d = vec3<f32>(0.014, 0.110, 0.295);
    if t < 0.25 {
        return mix(s, m, t / 0.25);
    }
    return mix(m, d, (t - 0.25) / 0.75);
}

fn load_biome_id(dir: vec3<f32>, macro_res: f32) -> i32 {
    let fuv = sphere_to_face_uv(dir);
    let face_idx = i32(round(fuv.z));
    let res_i = max(i32(round(macro_res)), 8);
    let max_c = res_i - 1;
    let ix = clamp(i32(floor((fuv.x * 0.5 + 0.5) * f32(res_i))), 0, max_c);
    let iy = clamp(i32(floor((fuv.y * 0.5 + 0.5) * f32(res_i))), 0, max_c);
    let b = textureLoad(biome_cube, vec2<i32>(ix, iy), face_idx, 0).r;
    return i32(round(b * 255.0));
}

fn fallback_land_biome(temp_c: f32, precip_mm: f32, ai: f32, h: f32) -> i32 {
    if temp_c < -9.5 || h > 4.6 {
        return 13; // Glacier
    }
    if h > 2.8 && temp_c < 4.0 {
        return 12; // AlpineRock
    }
    if temp_c < -1.5 {
        return 11; // Tundra
    }
    if ai < 0.24 || precip_mm < 210.0 {
        if temp_c >= 12.0 {
            return 8; // HotDesert
        }
        return 9; // ColdDesert
    }
    if ai < 0.48 {
        if temp_c >= 19.0 {
            return 5; // Savanna
        }
        return 7; // Steppe
    }
    if ai < 0.88 {
        return 4; // Grassland
    }
    if temp_c >= 20.0 {
        if precip_mm >= 1750.0 {
            return 0; // TropicalRainforest
        }
        return 1; // TropicalSeasonalForest
    }
    if temp_c >= 4.5 {
        return 2; // TemperateBroadleafForest
    }
    return 3; // BorealTaiga
}

fn temp_heatmap(temp_c: f32) -> vec3<f32> {
    let t = clamp((temp_c + 40.0) / 80.0, 0.0, 1.0); // -40C .. +40C
    let c0 = vec3<f32>(0.12, 0.08, 0.42); // -40C deep violet
    let c1 = vec3<f32>(0.04, 0.28, 0.72); // -20C cold blue
    let c2 = vec3<f32>(0.10, 0.68, 0.78); //   0C cyan
    let c3 = vec3<f32>(0.22, 0.72, 0.18); // +14C green
    let c4 = vec3<f32>(0.90, 0.68, 0.08); // +26C gold
    let c5 = vec3<f32>(0.82, 0.08, 0.04); // +40C crimson
    if t < 0.25 {
        return mix(c0, c1, t / 0.25);
    }
    if t < 0.50 {
        return mix(c1, c2, (t - 0.25) / 0.25);
    }
    if t < 0.675 {
        return mix(c2, c3, (t - 0.50) / 0.175);
    }
    if t < 0.825 {
        return mix(c3, c4, (t - 0.675) / 0.15);
    }
    return mix(c4, c5, (t - 0.825) / 0.175);
}

fn precip_heatmap(precip_mm: f32) -> vec3<f32> {
    let t = clamp(precip_mm / 2800.0, 0.0, 1.0);
    let c0 = vec3<f32>(0.78, 0.56, 0.22); // arid tan
    let c1 = vec3<f32>(0.72, 0.72, 0.18); // semi-arid yellow
    let c2 = vec3<f32>(0.20, 0.64, 0.24); // moderate green
    let c3 = vec3<f32>(0.05, 0.46, 0.58); // humid teal
    let c4 = vec3<f32>(0.02, 0.15, 0.58); // monsoon blue
    if t < 0.12 {
        return mix(c0, c1, t / 0.12);
    }
    if t < 0.35 {
        return mix(c1, c2, (t - 0.12) / 0.23);
    }
    if t < 0.65 {
        return mix(c2, c3, (t - 0.35) / 0.30);
    }
    return mix(c3, c4, (t - 0.65) / 0.35);
}

fn contour_line(val: f32, interval: f32, val_fw: f32, width_px: f32) -> f32 {
    let scaled = val / interval;
    let dist = abs(fract(scaled + 0.5) - 0.5);
    let fw = max(val_fw / interval, 1e-5);
    let fade = 1.0 - smoothstep(0.18, 0.42, fw);
    return (1.0 - smoothstep(fw * 0.20, fw * (0.25 + width_px), dist)) * fade;
}

@fragment
fn fs_globe(in: VsOut) -> @location(0) vec4<f32> {
    let focus = normalize(u.cam_focus.xyz);
    let alt_rad = max(u.cam_focus.w, 1e-6);
    let right = u.cam_right.xyz;
    let tan_x = u.cam_right.w;
    let up = u.cam_up.xyz;
    let tan_y = u.cam_up.w;

    // Exact cancellation-free spherical ray intersection around focus_dir
    let p_vec = right * (in.ndc.x * tan_x) + up * (in.ndc.y * tan_y);
    let p_len_sq = dot(p_vec, p_vec);
    let denom = sqrt(1.0 + p_len_sq);
    let cos_a = 1.0 / denom;
    let p_perp_sq = p_len_sq / (1.0 + p_len_sq);
    let ray_perp = p_vec / denom;

    let one_plus_alt = 1.0 + alt_rad;
    let disc = 1.0 - one_plus_alt * one_plus_alt * p_perp_sq;
    let disc_pos = max(disc, 0.0);
    let c_term = alt_rad * (2.0 + alt_rad);
    let t_hit = c_term / (one_plus_alt * cos_a + sqrt(disc_pos));

    let tangent_off = ray_perp * t_hit;
    let tan_sq = min(dot(tangent_off, tangent_off), 0.9999);
    let radial_off = -tan_sq / (1.0 + sqrt(max(1.0 - tan_sq, 0.0)));
    let local_delta = tangent_off + focus * radial_off;
    let dir = normalize(focus + local_delta);

    let dir_fw = max(length(fwidth(local_delta)), 1e-9);
    let radius_km = max(u.render_opts.x, 500.0);
    let px_km = max(dir_fw * radius_km, 0.0001);

    // Uniform-control-flow texture fetches before limb check
    let fuv = sphere_to_face_uv(dir);
    let face_uv01 = fuv.xy * 0.5 + vec2<f32>(0.5);
    let face_idx = i32(round(fuv.z));
    let meta_sample = textureSample(meta_cube, meta_sampler, face_uv01, face_idx);
    let clim_sample = textureSample(climate_cube, meta_sampler, face_uv01, face_idx);
    let wind_sample = textureSample(biome_cube, meta_sampler, face_uv01, face_idx);
    let paint_sample = textureSample(paint_cube, meta_sampler, face_uv01, face_idx);

    let is_flat_2d = u.render_opts.z > 0.5;
    let show_contours = u.render_opts.w > 0.5;

    if disc <= 0.0 {
        if is_flat_2d {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        let b_limb = max(sqrt(p_perp_sq) * one_plus_alt - 1.0, 0.0);
        let fade_k = clamp(55.0 / max(alt_rad * 0.4, 0.5), 14.0, 120.0);
        let rim_a = exp(-b_limb * fade_k) * 0.24 * u.atmo_color.a;
        if rim_a < 0.002 {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        return vec4<f32>(u.atmo_color.rgb * rim_a, rim_a);
    }

    let stress_val = meta_sample.a * 2.0 - 1.0;
    let h = sample_carto_elevation(dir, px_km, max(stress_val, 0.0));
    let h_fw = fwidth(h);

    let l = normalize(u.light_dir.xyz);
    let view_vec = normalize(-(-focus * cos_a + ray_perp));
    let view_mode = u.params.w;

    // Orthonormal (east, north, dir) tangent frame for currents & hillshade
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.y) > 0.92);
    let east = normalize(cross(up_ref, dir));
    let north = normalize(cross(dir, east));

    // Decoded smooth continuous physical climate variables
    let temp_mean_c = clim_sample.r * 100.0 - 50.0;
    let precip_mm = clim_sample.g * 3500.0;
    let current_c = clim_sample.b * 16.0 - 8.0;
    let aridity = clim_sample.a * 3.0;
    let temp_warm_c = wind_sample.r * 90.0 - 40.0;
    let temp_cold_c = wind_sample.a * 90.0 - 50.0;

    let aa = clamp(h_fw * 0.70, 0.0005, 0.014);
    let land_mask = smoothstep(-aa, aa, h);
    let coast_ink = 1.0 - smoothstep(0.0, aa * 1.38, abs(h));
    let ink_col = vec3<f32>(0.014, 0.042, 0.068); // #1f3a4a

    // Plates (4) & Stress (5)
    if view_mode > 3.5 {
        var col = meta_sample.rgb;
        if view_mode > 4.5 {
            if stress_val > 0.12 {
                col = mix(vec3<f32>(0.18, 0.20, 0.24), vec3<f32>(0.88, 0.22, 0.12), clamp(stress_val, 0.0, 1.0));
            } else if stress_val < -0.12 {
                col = mix(vec3<f32>(0.18, 0.20, 0.24), vec3<f32>(0.14, 0.68, 0.88), clamp(-stress_val, 0.0, 1.0));
            } else {
                col = vec3<f32>(0.16, 0.18, 0.22);
            }
        }
        let rim = select(0.88 + 0.12 * max(dot(dir, view_vec), 0.0), 1.0, is_flat_2d);
        return vec4<f32>(clamp(col * rim, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Temperature (1), Precipitation (2), Ocean Currents (3)
    if view_mode > 0.5 {
        var col = temp_heatmap(temp_mean_c);
        if view_mode > 1.5 && view_mode < 2.5 {
            col = precip_heatmap(precip_mm);
        } else if view_mode > 2.5 {
            // Vivid Warm Currents (coral-orange-gold) vs Cold Currents (arctic cyan-blue) strictly over ocean
            let cur_norm = clamp(current_c / 5.2, -1.0, 1.0);
            var sea_cur = vec3<f32>(0.03, 0.14, 0.28);
            if cur_norm > 0.0 {
                sea_cur = mix(sea_cur, vec3<f32>(0.92, 0.26, 0.05), pow(cur_norm, 0.8));
            } else {
                sea_cur = mix(sea_cur, vec3<f32>(0.10, 0.76, 0.96), pow(-cur_norm, 0.8));
            }
            let flow_raw = vec2<f32>(wind_sample.g * 2.0 - 1.0, wind_sample.b * 2.0 - 1.0);
            let flow_spd = length(flow_raw);
            if flow_spd > 0.03 && land_mask < 0.95 {
                let f_unit = east * (flow_raw.x / flow_spd) + north * (flow_raw.y / flow_spd);
                let step_ang = clamp((px_km / radius_km) * 4.0, 0.002, 0.016);
                var lic_acc = 0.0;
                for (var s: i32 = -2; s <= 2; s = s + 1) {
                    let p_s = normalize(dir + f_unit * (f32(s) * step_ang));
                    lic_acc = lic_acc + noise3(p_s * 34.0, 773u);
                }
                let lic_val = lic_acc * 0.2;
                let streak = smoothstep(0.05, 0.36, lic_val) * smoothstep(0.04, 0.35, flow_spd);
                sea_cur = mix(sea_cur, vec3<f32>(0.90, 0.96, 1.0), streak * 0.56);
            }
            let land_shade = select(0.82 + 0.18 * clamp(h / 4.0, 0.0, 1.0), 1.0, is_flat_2d);
            let land_bg = vec3<f32>(0.15, 0.17, 0.19) * land_shade;
            col = mix(sea_cur, land_bg, land_mask);
        }
        col = mix(col, ink_col, coast_ink * 0.82);
        let rim = select(0.88 + 0.12 * max(dot(dir, view_vec), 0.0), 1.0, is_flat_2d);
        return vec4<f32>(clamp(col * rim, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let arch = u.params.z;
    if arch > 4.5 {
        let c = land_color(h, 0.0, arch);
        let rim = select(0.86 + 0.14 * max(dot(dir, view_vec), 0.0), 1.0, is_flat_2d);
        return vec4<f32>(clamp(c * rim, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let px_step = clamp(dir_fw * 1.15, 0.00014, 0.0065);
    let h_e = sample_carto_elevation(normalize(dir + east * px_step), px_km, max(stress_val, 0.0));
    let h_n = sample_carto_elevation(normalize(dir + north * px_step), px_km, max(stress_val, 0.0));
    let step_km = max(px_step * radius_km, 0.45);
    let gx = (h_e - h) / step_km;
    let gy = (h_n - h) / step_km;
    let slope_mag = sqrt(gx * gx + gy * gy);

    // Subtle micro-slope relief when zoomed below 1 km/px (disabled in Flat 2D preset)
    let p_tree_rel = u.tree_frac.xyz + local_delta * u.tree_frac.w;
    let p_micro_rel = p_tree_rel * 5.0;
    let micro_vis = smoothstep(0.18, 0.015, px_km);
    let micro_n = micro_noise_shifted(p_micro_rel, u.tree_base.xyz * 5, 613u);
    let micro_nx = micro_noise_shifted(p_micro_rel + east * 0.25, u.tree_base.xyz * 5, 613u);
    let micro_ny = micro_noise_shifted(p_micro_rel + north * 0.25, u.tree_base.xyz * 5, 613u);

    let exag = 28.0;
    let hill_gx = gx + (micro_nx - micro_n) * 0.028 * micro_vis;
    let hill_gy = gy + (micro_ny - micro_n) * 0.028 * micro_vis;
    let hill_n = normalize(vec3<f32>(-hill_gx * exag, -hill_gy * exag, 1.0));
    let hill_l = normalize(vec3<f32>(-0.62, 0.72, 0.60));
    let shade_raw = (dot(hill_n, hill_l) - hill_l.z) / (1.0 - hill_l.z);
    let shade = select(shade_raw / (1.0 + abs(shade_raw) * 0.85), 0.0, is_flat_2d);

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
            lake_edge = 1.0 - smoothstep(0.0, max(h_fw * 1.2, 0.005), ll.x - h);
        }
    }

    // Continuous organic fBM modulation eliminates every grid-cell boundary across scales
    let n_broad = noise3(dir * 12.0, 211u);
    let n_med = noise3(dir * 34.0, 223u);
    let t_org = temp_mean_c + 2.0 * n_broad + 0.9 * n_med;
    let tw_org = temp_warm_c + 1.8 * n_broad + 0.8 * n_med;
    let ai_org = max(aridity * (1.0 + 0.24 * n_broad + 0.14 * n_med), 0.02);
    let p_org = max(precip_mm * (1.0 + 0.22 * n_broad + 0.12 * n_med), 15.0);

    // Smooth continuous Ocean Thermal Regimes (Warm / Temperate / Cold) + coastal current ribbons + marginal pack ice
    let warm_sea_w = smoothstep(14.0, 23.0, t_org + current_c * 0.75);
    let cold_sea_w = smoothstep(11.0, 3.0, t_org + current_c * 0.75);
    let temp_sea_w = max(1.0 - warm_sea_w - cold_sea_w, 0.0);
    let sw_sum = max(warm_sea_w + cold_sea_w + temp_sea_w, 1e-4);
    var sea_c = (ocean_regime_color(14, min(h, 0.0)) * warm_sea_w
        + ocean_regime_color(15, min(h, 0.0)) * temp_sea_w
        + ocean_regime_color(16, min(h, 0.0)) * cold_sea_w)
        / sw_sum;

    // Subtle visual current streamlines strictly over oceans along curved flow trajectories
    let cur_mag = smoothstep(1.6, 5.2, abs(current_c));
    let flow_raw = vec2<f32>(wind_sample.g * 2.0 - 1.0, wind_sample.b * 2.0 - 1.0);
    let flow_spd = length(flow_raw);
    if cur_mag > 0.02 && flow_spd > 0.03 && land_mask < 0.95 {
        let f_unit = east * (flow_raw.x / flow_spd) + north * (flow_raw.y / flow_spd);
        let step_ang = clamp((px_km / radius_km) * 3.5, 0.002, 0.014);
        var lic_acc = 0.0;
        for (var s: i32 = -1; s <= 1; s = s + 1) {
            let p_s = normalize(dir + f_unit * (f32(s) * step_ang));
            lic_acc = lic_acc + noise3(p_s * 36.0, 773u);
        }
        let cur_ribbon = smoothstep(0.06, 0.40, lic_acc * 0.3333) * cur_mag;
        let cur_tint = select(
            vec3<f32>(0.30, 0.66, 0.90),
            vec3<f32>(0.24, 0.84, 0.88),
            current_c > 0.0,
        );
        sea_c = mix(sea_c, cur_tint, cur_ribbon * 0.34);
    }

    // Marginal fractured drift ice ONLY on genuinely freezing polar seas (open ocean pole stays dark blue!)
    let sea_ice_w = smoothstep(-3.6, -7.2, t_org) * smoothstep(-8.5, -14.5, temp_cold_c);
    if sea_ice_w > 0.02 {
        let floe = smoothstep(0.15, 0.72, sea_ice_w + n_med * 0.32 + noise3(dir * 68.0, 501u) * 0.24);
        sea_c = mix(sea_c, ocean_regime_color(17, min(h, 0.0)), floe * 0.88);
    }
    sea_c = sea_c * (1.0 + shade * 0.14);
    if !is_flat_2d {
        sea_c = sea_c * (0.985 + 0.03 * n_broad);
    }

    let dist_px = h / max(h_fw, 0.0015);
    if dist_px < 0.0 && h > -0.75 && sea_ice_w < 0.45 {
        let dp = -dist_px;
        let rk = (dp - 4.0) / 5.5;
        if rk > 0.0 && rk < 3.5 {
            let band = abs(fract(rk) - 0.5) * 5.5;
            let rip = (1.0 - smoothstep(0.35, 1.05, band)) * (1.0 - rk / 3.5);
            let shallow_fade = smoothstep(-0.75, -0.05, h);
            let rip_col = vec3<f32>(0.807, 0.965, 1.000); // #e8fbff
            sea_c = mix(sea_c, rip_col, rip * 0.42 * shallow_fade);
        }
    }

    // Continuous Land Biome Blending (zero grid seams or deformed square cells!)
    var land_c = land_color(max(h, 0.0), slope_mag, arch);
    let earth_like = arch < 1.5 || (arch > 2.5 && arch < 3.5);
    var forest_amt = 0.0;
    var snow_amt = 0.0;

    if earth_like {
        let w_arid = smoothstep(0.32, 0.15, ai_org);
        let w_semi = smoothstep(0.16, 0.28, ai_org) * smoothstep(0.62, 0.40, ai_org);
        let w_grass = smoothstep(0.38, 0.54, ai_org) * smoothstep(1.06, 0.76, ai_org);
        let w_forest = smoothstep(0.74, 1.04, ai_org);

        let w_hot = smoothstep(10.0, 17.5, t_org);
        let desert_c = mix(biome_base_color(9, h), biome_base_color(8, h), w_hot);
        let sav_w = smoothstep(16.0, 21.5, t_org);
        let semi_c = mix(biome_base_color(7, h), biome_base_color(5, h), sav_w);
        let grass_c = mix(biome_base_color(4, h), biome_base_color(5, h), sav_w * 0.65);

        let trop_w = smoothstep(17.5, 23.0, t_org);
        let bore_w = smoothstep(7.0, 1.0, t_org);
        let temp_f_w = max(1.0 - trop_w - bore_w, 0.0);
        let jung_w = smoothstep(1350.0, 2000.0, p_org);
        let trop_c = mix(biome_base_color(1, h), biome_base_color(0, h), jung_w);
        let forest_c = (trop_c * trop_w
            + biome_base_color(2, h) * temp_f_w
            + biome_base_color(3, h) * bore_w)
            / max(trop_w + temp_f_w + bore_w, 1e-4);

        let veg_sum = max(w_arid + w_semi + w_grass + w_forest, 1e-4);
        var bio_c = (desert_c * w_arid + semi_c * w_semi + grass_c * w_grass + forest_c * w_forest) / veg_sum;

        // Tundra blend in cold subpolar / high-treeline regions
        let w_tundra = clamp(
            smoothstep(11.5, 5.5, tw_org) + smoothstep(-2.0, -7.5, t_org) * 0.85,
            0.0,
            1.0,
        );
        bio_c = mix(bio_c, biome_base_color(11, h), w_tundra);

        // Apply soft bilinear user-painted biome overrides cleanly without sharp box edges
        if paint_sample.a > 0.01 {
            bio_c = mix(bio_c, paint_sample.rgb, clamp(paint_sample.a, 0.0, 1.0));
        }

        // Sand dunes subtly textured into arid deserts
        if w_arid > 0.12 {
            let dune = sin(noise3(dir * 16.0, 331u) * 6.0 + n_med * 2.5);
            bio_c = bio_c * (1.0 + w_arid * (0.07 * smoothstep(0.55, 1.0, dune) - 0.06 * smoothstep(0.2, -0.6, dune)));
        }

        let beach_keep = smoothstep(0.010, 0.065, h);
        let beach_col = vec3<f32>(0.863, 0.723, 0.352); // #EFDCA0 sandy coastline
        land_c = mix(beach_col, bio_c * (0.94 + 0.12 * n_med), beach_keep * (1.0 - w_tundra * 0.6));

        // Alpine rock crags along mountain ridges & steep slopes
        let rock_elev_w = smoothstep(1.4, 2.8, h) * smoothstep(0.045, 0.15, slope_mag)
            + smoothstep(2.9, 4.4, h) * 0.65;
        let rock_w = clamp(rock_elev_w, 0.0, 0.88);
        land_c = mix(land_c, biome_base_color(12, h), rock_w);

        // Temperature-coupled snowline & glacial ice caps (equatorial peaks stay rocky until high elevation!)
        let snow_line_km = clamp(5.5 + temp_mean_c * 0.065, 0.8, 6.2);
        let steep_shed = 1.0 - smoothstep(0.14, 0.34, slope_mag) * 0.78;
        let peak_snow = smoothstep(snow_line_km - 0.45, snow_line_km + 0.75, h + n_med * 0.25) * steep_shed;
        let polar_glacier = smoothstep(2.0, -3.5, tw_org) * smoothstep(-5.5, -12.0, t_org);
        snow_amt = clamp(max(peak_snow, polar_glacier), 0.0, 1.0);
        land_c = mix(land_c, biome_base_color(13, h), snow_amt);

        // Woodland canopy texture from orbit -> REAL ~22m scale 3D tree crowns when zoomed below 280m/px
        let f_vis = clamp(w_forest / veg_sum, 0.0, 1.0) * (1.0 - w_tundra) * (1.0 - rock_w * 0.85) * (1.0 - snow_amt * 0.9);
        forest_amt = f_vis;
        if f_vis > 0.04 {
            let orbital_clump = 0.86 + 0.28 * noise3(dir * 64.0, 419u);
            let macro_forest = forest_c * orbital_clump;
            let crowns_vis = smoothstep(0.28, 0.045, px_km);
            if crowns_vis > 0.01 {
                let dens = mix(0.76, 0.90, trop_w * jung_w);
                let tr_a = trees_3d_shifted(p_tree_rel, u.tree_base.xyz, dens, forest_c, east, north, is_flat_2d);
                let tr_b = trees_3d_shifted(
                    p_tree_rel * 1.9 + vec3<f32>(0.23, 0.41, 0.17),
                    u.tree_base.xyz * 2,
                    dens * 0.85,
                    forest_c * 0.92,
                    east,
                    north,
                    is_flat_2d,
                );
                let tr = mix(tr_a, tr_b, 0.38);
                let floor_col = forest_c * 0.68 * (0.9 + 0.2 * micro_n);
                let canopy = mix(floor_col, tr.rgb, tr.a * 0.94);
                let target_forest = mix(macro_forest, canopy, crowns_vis);
                land_c = mix(land_c, target_forest, f_vis * beach_keep);
            } else {
                land_c = mix(land_c, macro_forest, f_vis * 0.45 * beach_keep);
            }
        }

        // Micro ground grass/pebble texture at sub-km zoom (< 150 m/px, skipped in unlit Flat 2D preset)
        if !is_flat_2d && micro_vis > 0.01 {
            land_c = land_c * (1.0 + micro_n * 0.065 * micro_vis);
        }
    }

    // Crisp NW cartographic mountain relief shading (omitted completely in Flat 2D preset)
    if !is_flat_2d {
        var sh = shade * (1.0 + 0.95 * forest_amt + 0.55 * snow_amt + 0.35 * smoothstep(1.2, 3.8, h));
        sh = sh / (1.0 + abs(sh) * 0.75);
        let shadow_tint = vec3<f32>(0.023, 0.018, 0.052);
        if sh < 0.0 {
            land_c = land_c * (1.0 + sh * 0.62);
            land_c = mix(land_c, shadow_tint, clamp(-sh, 0.0, 1.0) * 0.26 * (1.0 - 0.65 * snow_amt));
            if snow_amt > 0.05 {
                land_c = mix(land_c, land_c * vec3<f32>(0.76, 0.85, 1.0), snow_amt * clamp(-sh * 1.8, 0.0, 1.0));
            }
        } else {
            land_c = land_c * (1.0 + sh * 0.44);
        }
    }

    var albedo = mix(sea_c, land_c, land_mask);
    if is_lake {
        let lake_col = vec3<f32>(0.147, 0.546, 0.723);
        albedo = mix(lake_col, ink_col, lake_edge * 0.88);
    }
    albedo = mix(albedo, ink_col, coast_ink * 0.90);

    // Optional cartographic elevation & bathymetric contour lines
    if show_contours {
        if land_mask > 0.5 && h > 0.02 {
            let fine = select(0.0, contour_line(h, 0.1, h_fw, 0.85) * 0.18, px_km < 0.35);
            let minor = contour_line(h, 0.5, h_fw, 0.95) * 0.26;
            let major = contour_line(h, 2.0, h_fw, 1.40) * 0.50;
            let c_alpha = clamp(max(major, max(minor, fine)), 0.0, 0.65);
            albedo = mix(albedo, ink_col, c_alpha);
        } else if land_mask <= 0.5 && h < -0.04 {
            let shelf = contour_line(h + 0.2, 20.0, h_fw, 0.95) * 0.28;
            let bathy = contour_line(h, 1.0, h_fw, 0.95) * 0.24;
            let c_alpha = clamp(max(bathy, shelf), 0.0, 0.45);
            albedo = mix(albedo, vec3<f32>(0.020, 0.075, 0.145), c_alpha);
        }
    }

    let limb = pow(max(dot(dir, view_vec), 0.0), 0.24);
    let map_light = select((0.92 + 0.08 * limb) * (0.96 + 0.04 * max(dot(dir, l), 0.0)), 1.0, is_flat_2d);
    return vec4<f32>(clamp(albedo * map_light, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

const RIVER_SHADER: &str = r#"
struct Uniforms {
    cam_focus: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    light_dir: vec4<f32>,
    atmo_color: vec4<f32>,
    params: vec4<f32>,
    render_opts: vec4<f32>,
    tree_frac: vec4<f32>,
    tree_base: vec4<i32>,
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
    @location(0) edge_dist: f32,
    @location(1) horiz: f32,
    @location(2) z_val: f32,
};

@vertex
fn vs_river(in: RiverIn) -> RiverOut {
    var out: RiverOut;
    let focus = normalize(u.cam_focus.xyz);
    let alt_rad = max(u.cam_focus.w, 1e-6);
    let p = normalize(in.pos);
    let dp = p - focus;
    let z = alt_rad - dot(dp, focus);
    let z_safe = max(z, 1e-7);
    let sx = dot(dp, u.cam_right.xyz) / (z_safe * u.cam_right.w);
    let sy = dot(dp, u.cam_up.xyz) / (z_safe * u.cam_up.w);
    out.clip_pos = vec4<f32>(sx, sy, 0.25, 1.0);
    out.edge_dist = in.edge_dist;
    out.horiz = dot(p, focus) - (0.985 / (1.0 + alt_rad));
    out.z_val = z;
    return out;
}

@fragment
fn fs_river(in: RiverOut) -> @location(0) vec4<f32> {
    if in.z_val <= 0.0 || in.horiz < 0.0 {
        discard;
    }
    let d = abs(in.edge_dist);
    let fw = max(fwidth(in.edge_dist), 0.03);
    let alpha = 1.0 - smoothstep(1.0 - fw, 1.0 + fw, d);
    if alpha <= 0.01 {
        discard;
    }
    let bank_start = max(0.72, 1.0 - fw * 2.1);
    let bank = smoothstep(bank_start, 0.98, d);
    let water_col = vec3<f32>(0.075, 0.435, 0.680);
    let bank_ink = vec3<f32>(0.014, 0.042, 0.068);
    let base_col = mix(water_col, bank_ink, bank * 0.82);
    return vec4<f32>(base_col, alpha);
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
    river_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    river_bind_group: wgpu::BindGroup,

    sphere_vb: wgpu::Buffer,
    sphere_ib: wgpu::Buffer,
    sphere_icount: u32,

    height_res: u32,
    height_tex: wgpu::Texture,
    macro_res: u32,
    meta_tex: wgpu::Texture,
    climate_tex: wgpu::Texture,
    biome_tex: wgpu::Texture,
    paint_tex: wgpu::Texture,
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
            cam_focus: [0.0, 0.0, 1.0, 1.75],
            cam_right: [1.0, 0.0, 0.0, 0.55],
            cam_up: [0.0, 1.0, 0.0, 0.41],
            light_dir: [0.5, 0.5, 0.5, 0.0],
            atmo_color: [0.28, 0.62, 0.98, 1.0],
            params: [16.0, 16.0, 0.0, 0.0],
            render_opts: [6371.0, 1.0, 0.0, 0.0],
            tree_frac: [0.0, 0.0, 0.0, 290000.0],
            tree_base: [0; 4],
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
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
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
        let meta_tex = create_rgba8_cube(
            device,
            queue,
            macro_res,
            &vec![0u8; 6 * 16 * 16 * 4],
            "planetaria_meta_cube",
        );
        let climate_tex = create_rgba8_cube(
            device,
            queue,
            macro_res,
            &vec![0u8; 6 * 16 * 16 * 4],
            "planetaria_climate_cube",
        );
        let biome_tex = create_rgba8_cube(
            device,
            queue,
            macro_res,
            &vec![0u8; 6 * 16 * 16 * 4],
            "planetaria_biome_cube",
        );
        let paint_tex = create_rgba8_cube(
            device,
            queue,
            macro_res,
            &vec![0u8; 6 * 16 * 16 * 4],
            "planetaria_paint_cube",
        );
        let detail_lut_tex = create_lut_tex(device, queue);
        let detail_atlas_tex = create_detail_atlas_tex(device);

        let bind_group = build_globe_bg(
            device,
            &bind_group_layout,
            &uniform_buffer,
            &height_tex,
            &meta_tex,
            &climate_tex,
            &biome_tex,
            &paint_tex,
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

        let (sphere_verts, sphere_indices) = build_fullscreen_quad();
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
            river_pipeline,
            uniform_buffer,
            bind_group_layout,
            bind_group,
            river_bind_group,
            sphere_vb,
            sphere_ib,
            sphere_icount: sphere_indices.len() as u32,
            height_res,
            height_tex,
            macro_res,
            meta_tex,
            climate_tex,
            biome_tex,
            paint_tex,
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

    /// Uploads full world heights, macro plate/stress cube, physical climate & biomes, detail atlas, and Bezier rivers.
    pub fn upload_full_world(&mut self, render_state: &egui_wgpu::RenderState, world: &TectonicWorld) {
        self.upload_height_and_meta(
            render_state,
            world.resolution as u32,
            &world.heights_km,
            world.macro_res as u32,
            &world.cells,
            &world.plates,
            Some(&world.climate),
        );
        self.upload_all_detail_sectors(render_state, world);
        self.upload_rivers(render_state, world);
    }

    /// Fast partial climate/biome-only upload when painting biomes or tweaking climate sliders.
    pub fn upload_climate(&self, render_state: &egui_wgpu::RenderState, world: &TectonicWorld) {
        let m_res = world.macro_res as u32;
        if m_res != self.macro_res {
            return;
        }
        let (climate_bytes, biome_bytes, paint_bytes) =
            pack_climate_and_biome(&world.climate, m_res as usize, &world.heights_km, world.resolution);
        let queue = &render_state.queue;
        for (tex, bytes) in [
            (&self.climate_tex, &climate_bytes),
            (&self.biome_tex, &biome_bytes),
            (&self.paint_tex, &paint_bytes),
        ] {
            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(m_res * 4),
                    rows_per_image: Some(m_res),
                },
                wgpu::Extent3d {
                    width: m_res,
                    height: m_res,
                    depth_or_array_layers: 6,
                },
            );
        }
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
            None,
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

    #[allow(clippy::too_many_arguments)]
    fn upload_height_and_meta(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        new_h_res: u32,
        heights_km: &[f32],
        new_m_res: u32,
        cells: &[planetaria_tectonics::TectonicCell],
        plates: &[planetaria_tectonics::TectonicPlate],
        climate: Option<&ClimateField>,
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

        let (climate_bytes, biome_bytes, paint_bytes) = if let Some(clim) = climate {
            pack_climate_and_biome(clim, new_m_res as usize, heights_km, new_h_res as usize)
        } else {
            preview_climate_and_biome(new_h_res as usize, heights_km, new_m_res as usize)
        };

        if self.macro_res != new_m_res {
            self.macro_res = new_m_res;
            self.meta_tex = create_rgba8_cube(
                device,
                queue,
                new_m_res,
                &meta_bytes,
                "planetaria_meta_cube",
            );
            self.climate_tex = create_rgba8_cube(
                device,
                queue,
                new_m_res,
                &climate_bytes,
                "planetaria_climate_cube",
            );
            self.biome_tex = create_rgba8_cube(
                device,
                queue,
                new_m_res,
                &biome_bytes,
                "planetaria_biome_cube",
            );
            self.paint_tex = create_rgba8_cube(
                device,
                queue,
                new_m_res,
                &paint_bytes,
                "planetaria_paint_cube",
            );
            rebuilt = true;
        } else {
            for (tex, bytes) in [
                (&self.meta_tex, &meta_bytes),
                (&self.climate_tex, &climate_bytes),
                (&self.biome_tex, &biome_bytes),
                (&self.paint_tex, &paint_bytes),
            ] {
                queue.write_texture(
                    wgpu::ImageCopyTexture {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytes,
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
        }

        if rebuilt {
            self.bind_group = build_globe_bg(
                device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                &self.height_tex,
                &self.meta_tex,
                &self.climate_tex,
                &self.biome_tex,
                &self.paint_tex,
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
                let width_km = 0.85 + prog.powf(0.85) * (river.width_km as f64 * 0.62);
                let half_w = (0.5 * width_km / planet_r).clamp(0.00010, 0.0022);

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
    #[allow(clippy::too_many_arguments)]
    fn build_uniforms(
        &self,
        cam: &GlobeCamera,
        light_dir: Vec3,
        archetype: PlanetArchetype,
        view_mode: ViewMode,
        shader_preset: ShaderPreset,
        show_contours: bool,
        radius_km: f32,
        seed: u64,
        detail_strength: f32,
        lakes: &[planetaria_tectonics::LakeBasin],
    ) -> GlobeUniforms {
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
            ViewMode::Temperature => 1.0,
            ViewMode::Precipitation => 2.0,
            ViewMode::Currents => 3.0,
            ViewMode::Plates => 4.0,
            ViewMode::Stress => 5.0,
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

        // True ~22-meter real-scale tree canopy grid anchored in f64 on CPU around focus_dir
        let tree_scale = (radius_km as f64 / 0.022).clamp(20_000.0, 1_500_000.0);
        let scaled = cam.focus_dir * tree_scale;
        let base_f = scaled.floor();
        let frac = scaled - base_f;

        GlobeUniforms {
            cam_focus: [
                cam.focus_dir.x as f32,
                cam.focus_dir.y as f32,
                cam.focus_dir.z as f32,
                cam.alt_rad as f32,
            ],
            cam_right: [
                cam.right.x as f32,
                cam.right.y as f32,
                cam.right.z as f32,
                (cam.tan_half_fov * cam.aspect) as f32,
            ],
            cam_up: [
                cam.up.x as f32,
                cam.up.y as f32,
                cam.up.z as f32,
                cam.tan_half_fov as f32,
            ],
            light_dir: [light_dir.x, light_dir.y, light_dir.z, 0.0],
            atmo_color,
            params: [self.height_res as f32, self.macro_res as f32, arch_id, vm_id],
            render_opts: [
                radius_km.max(500.0),
                detail_strength,
                match shader_preset {
                    ShaderPreset::Relief3D => 0.0,
                    ShaderPreset::Flat2D => 1.0,
                },
                if show_contours { 1.0 } else { 0.0 },
            ],
            tree_frac: [frac.x as f32, frac.y as f32, frac.z as f32, tree_scale as f32],
            tree_base: [base_f.x as i32, base_f.y as i32, base_f.z as i32, 0],
            lake_meta: [n_lakes as u32, (seed & 0xffff_ffff) as u32, 0, 0],
            lakes_pos,
            lakes_lvl,
        }
    }

    fn encode_viewport_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        viewport: Option<[f32; 4]>,
        clear: bool,
        draw_rivers: bool,
    ) {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("planetaria_globe_rpass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.offscreen.color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if clear {
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                    } else {
                        wgpu::LoadOp::Load
                    },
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

        if let Some([vx, vy, vw, vh]) = viewport {
            rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
        }

        // 1. Cancellation-free analytical ray-traced sphere + atmospheric halo
        rpass.set_pipeline(&self.globe_pipeline);
        rpass.set_bind_group(0, &self.bind_group, &[]);
        rpass.set_vertex_buffer(0, self.sphere_vb.slice(..));
        rpass.set_index_buffer(self.sphere_ib.slice(..), wgpu::IndexFormat::Uint32);
        rpass.draw_indexed(0..self.sphere_icount, 0, 0..1);

        // 2. Anti-aliased Cubic Bezier vector rivers
        if draw_rivers && self.river_icount > 0 {
            rpass.set_pipeline(&self.river_pipeline);
            rpass.set_bind_group(0, &self.river_bind_group, &[]);
            rpass.set_vertex_buffer(0, self.river_vb.slice(..));
            rpass.set_index_buffer(self.river_ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..self.river_icount, 0, 0..1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        cam: &GlobeCamera,
        light_dir: Vec3,
        archetype: PlanetArchetype,
        view_mode: ViewMode,
        shader_preset: ShaderPreset,
        show_contours: bool,
        radius_km: f32,
        seed: u64,
        detail_strength: f32,
        lakes: &[planetaria_tectonics::LakeBasin],
    ) {
        let device = &render_state.device;
        let queue = &render_state.queue;
        let uniforms = self.build_uniforms(
            cam,
            light_dir,
            archetype,
            view_mode,
            shader_preset,
            show_contours,
            radius_km,
            seed,
            detail_strength,
            lakes,
        );
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("planetaria_globe_encoder"),
        });
        self.encode_viewport_pass(&mut encoder, None, true, view_mode == ViewMode::Terrain);
        queue.submit(Some(encoder.finish()));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_split_frame(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        cam: &GlobeCamera,
        light_dir: Vec3,
        archetype: PlanetArchetype,
        left_mode: ViewMode,
        right_mode: ViewMode,
        shader_preset: ShaderPreset,
        show_contours: bool,
        radius_km: f32,
        seed: u64,
        detail_strength: f32,
    ) {
        let device = &render_state.device;
        let queue = &render_state.queue;
        let total_w = self.offscreen.width as f32;
        let total_h = self.offscreen.height as f32;
        let half_w = (total_w * 0.5).floor().max(1.0);
        let right_w = (total_w - half_w).max(1.0);

        let left_u = self.build_uniforms(
            cam,
            light_dir,
            archetype,
            left_mode,
            shader_preset,
            show_contours,
            radius_km,
            seed,
            detail_strength,
            &[],
        );
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&left_u));
        let mut enc_l = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("planetaria_split_left_encoder"),
        });
        self.encode_viewport_pass(&mut enc_l, Some([0.0, 0.0, half_w, total_h]), true, false);
        queue.submit(Some(enc_l.finish()));

        let right_u = self.build_uniforms(
            cam,
            light_dir,
            archetype,
            right_mode,
            shader_preset,
            show_contours,
            radius_km,
            seed,
            detail_strength,
            &[],
        );
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&right_u));
        let mut enc_r = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("planetaria_split_right_encoder"),
        });
        self.encode_viewport_pass(&mut enc_r, Some([half_w, 0.0, right_w, total_h]), false, false);
        queue.submit(Some(enc_r.finish()));
    }
}

#[allow(clippy::too_many_arguments)]
fn build_globe_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    height_tex: &wgpu::Texture,
    meta_tex: &wgpu::Texture,
    climate_tex: &wgpu::Texture,
    biome_tex: &wgpu::Texture,
    paint_tex: &wgpu::Texture,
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
    let c_view = climate_tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let b_view = biome_tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let p_view = paint_tex.create_view(&wgpu::TextureViewDescriptor {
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
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&c_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&b_view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&p_view),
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

#[inline]
fn srgb_u8_to_linear_u8(v: u8) -> u8 {
    let s = v as f32 / 255.0;
    let lin = if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    };
    (lin.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Packs the physical `ClimateField` into `[climate_cube, biome_cube, paint_cube]` `Rgba8Unorm` buffers.
/// All three textures hold smooth continuous scalar/color fields so bilinear GPU sampling leaves zero grid squares.
fn pack_climate_and_biome(
    climate: &ClimateField,
    macro_res: usize,
    heights_km: &[f32],
    h_res: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let total = 6 * macro_res * macro_res;
    if climate.cells.len() != total {
        return preview_climate_and_biome(h_res, heights_km, macro_res);
    }
    let mut c_out = Vec::with_capacity(total * 4);
    let mut b_out = Vec::with_capacity(total * 4);
    let mut p_out = Vec::with_capacity(total * 4);
    for c in &climate.cells {
        c_out.push((((c.temp_mean_c + 50.0) / 100.0).clamp(0.0, 1.0) * 255.0) as u8);
        c_out.push(((c.precip_mm / 3500.0).clamp(0.0, 1.0) * 255.0) as u8);
        c_out.push((((c.ocean_current_c + 8.0) / 16.0).clamp(0.0, 1.0) * 255.0) as u8);
        c_out.push(((c.aridity_index / 3.0).clamp(0.0, 1.0) * 255.0) as u8);

        b_out.push((((c.temp_warm_c + 40.0) / 90.0).clamp(0.0, 1.0) * 255.0) as u8);
        b_out.push(((c.wind_east * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8);
        b_out.push(((c.wind_north * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8);
        b_out.push((((c.temp_cold_c + 50.0) / 90.0).clamp(0.0, 1.0) * 255.0) as u8);

        if let Some(ov) = c.biome_override {
            let [r, g, b] = ov.color_srgb();
            p_out.push(srgb_u8_to_linear_u8(r));
            p_out.push(srgb_u8_to_linear_u8(g));
            p_out.push(srgb_u8_to_linear_u8(b));
            p_out.push(255);
        } else {
            p_out.extend_from_slice(&[0, 0, 0, 0]);
        }
    }
    (c_out, b_out, p_out)
}

/// Fast continuous climate + gyre + Rossby preview fallback for the 96x96 timeline epoch scrubber.
fn preview_climate_and_biome(
    h_res: usize,
    heights_km: &[f32],
    macro_res: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let total = 6 * macro_res * macro_res;
    let mut c_out = Vec::with_capacity(total * 4);
    let mut b_out = Vec::with_capacity(total * 4);
    let p_out = vec![0u8; total * 4];

    // Estimate polar land asymmetry (open North polar sea stays unfrozen while polar continent freezes!)
    let mut np_land = 0usize;
    let mut np_tot = 0usize;
    let mut sp_land = 0usize;
    let mut sp_tot = 0usize;
    for face in CubeFace::ALL {
        for y in 0..macro_res {
            let v = (y as f64 + 0.5) / macro_res as f64 * 2.0 - 1.0;
            for x in 0..macro_res {
                let u = (x as f64 + 0.5) / macro_res as f64 * 2.0 - 1.0;
                let dir = face_uv_to_sphere(face, u, v);
                let elev = heights_km
                    .get(TectonicWorld::dir_to_cell_index(dir, h_res.max(1)))
                    .copied()
                    .unwrap_or(0.0);
                if dir.y > 0.92 {
                    np_tot += 1;
                    if elev > 0.0 {
                        np_land += 1;
                    }
                } else if dir.y < -0.92 {
                    sp_tot += 1;
                    if elev > 0.0 {
                        sp_land += 1;
                    }
                }
            }
        }
    }
    let np_frac = np_land as f32 / np_tot.max(1) as f32;
    let sp_frac = sp_land as f32 / sp_tot.max(1) as f32;

    for face in CubeFace::ALL {
        for y in 0..macro_res {
            let v = (y as f64 + 0.5) / macro_res as f64 * 2.0 - 1.0;
            for x in 0..macro_res {
                let u = (x as f64 + 0.5) / macro_res as f64 * 2.0 - 1.0;
                let dir = face_uv_to_sphere(face, u, v);
                let idx = TectonicWorld::dir_to_cell_index(dir, h_res.max(1));
                let elev = heights_km.get(idx).copied().unwrap_or(0.0);
                let lat_rad = dir.y.clamp(-1.0, 1.0).asin();
                let lon = dir.z.atan2(dir.x) as f32;
                let s = lat_rad.sin() as f32;
                let lat_deg = lat_rad.to_degrees().abs() as f32;

                // Ocean vs polar continent thermal asymmetry
                let hemi_land = if dir.y >= 0.0 { np_frac } else { sp_frac };
                let polar_w = ((lat_deg - 60.0) / 26.0).clamp(0.0, 1.0);
                let ocean_warm = if elev <= 0.0 && hemi_land < 0.20 {
                    9.5 * (1.0 - hemi_land / 0.20) * polar_w
                } else if hemi_land > 0.28 {
                    -7.0 * polar_w
                } else {
                    0.0
                };

                // Simple coastal current estimate (look East/West across coastline for warm vs cold boundary currents)
                let east_v = (if dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X })
                    .cross(dir)
                    .normalize_or_zero();
                let h_west = heights_km
                    .get(TectonicWorld::dir_to_cell_index((dir - east_v * 0.14).normalize(), h_res.max(1)))
                    .copied()
                    .unwrap_or(0.0);
                let h_east = heights_km
                    .get(TectonicWorld::dir_to_cell_index((dir + east_v * 0.14).normalize(), h_res.max(1)))
                    .copied()
                    .unwrap_or(0.0);
                let gyre_band = (((lat_deg - 6.0) / 14.0).clamp(0.0, 1.0))
                    * (1.0 - ((lat_deg - 34.0) / 16.0).clamp(0.0, 1.0));
                let cur_raw = if h_west > 0.0 && h_east <= 0.0 {
                    1.0
                } else if h_east > 0.0 && h_west <= 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let current_c = cur_raw * gyre_band * 5.2;

                // Rossby wave perturbation breaks zonal stripes
                let wave = 11.0 * (lon * 3.0 + dir.y as f32 * 2.0).sin()
                    + 5.5 * (lon * 5.0 - dir.y as f32 * 3.0).cos();
                let lat_j = (lat_deg + wave).abs();

                let t_mean = 27.5 - 40.0 * s * s
                    + ocean_warm
                    + current_c * if elev > 0.0 { 0.55 } else { 1.0 }
                    + 2.2 * (lon * 2.0 + dir.y as f32 * 4.0).cos()
                    - if elev > 0.0 { elev * 6.5 } else { 0.0 };
                let t_warm = t_mean + (4.0 + 11.0 * (lat_deg / 65.0).clamp(0.0, 1.2));
                let t_cold = t_mean - (4.0 + 11.0 * (lat_deg / 65.0).clamp(0.0, 1.2));

                let itcz = (-((lat_j / 13.0).powi(2))).exp() * 0.95;
                let storms = (-(((lat_j - 52.0) / 14.5).powi(2))).exp() * 0.62;
                let sub_bias = if cur_raw > 0.1 {
                    0.18
                } else if cur_raw < -0.1 {
                    0.95
                } else {
                    0.38 + 0.25 * (lon * 2.0).sin()
                };
                let sub_dry = 0.44 * sub_bias * (-(((lat_j - 25.0) / 8.5).powi(2))).exp();
                let var_m = 1.0 + 0.28 * (lon * 4.0 + dir.y as f32 * 6.0).sin();
                let precip = ((0.62 + itcz + storms - sub_dry).max(0.08) * 1550.0 * var_m).clamp(40.0, 3200.0);
                let ai = precip / (58.93 * t_mean.clamp(0.0, 30.0)).max(120.0);

                c_out.push((((t_mean + 50.0) / 100.0).clamp(0.0, 1.0) * 255.0) as u8);
                c_out.push(((precip / 3500.0).clamp(0.0, 1.0) * 255.0) as u8);
                c_out.push((((current_c + 8.0) / 16.0).clamp(0.0, 1.0) * 255.0) as u8);
                c_out.push(((ai / 3.0).clamp(0.0, 1.0) * 255.0) as u8);

                // Ocean-only surface current vector (0, 0 on land; deflects tangent along coasts)
                let (ce, cn) = if elev > 0.0 {
                    (0.0_f32, 0.0_f32)
                } else {
                    let hemi = dir.y.signum() as f32;
                    let base_e = if lat_deg < 30.0 { -0.80 } else { 0.80 };
                    let coastal_pole = cur_raw * hemi * gyre_band * 0.85;
                    let east_damp = if (h_west > 0.0) != (h_east > 0.0) { 0.25 } else { 1.0 };
                    (base_e * east_damp, coastal_pole)
                };
                b_out.push((((t_warm + 40.0) / 90.0).clamp(0.0, 1.0) * 255.0) as u8);
                b_out.push(((ce * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8);
                b_out.push(((cn * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8);
                b_out.push((((t_cold + 50.0) / 90.0).clamp(0.0, 1.0) * 255.0) as u8);
            }
        }
    }
    (c_out, b_out, p_out)
}

fn create_rgba8_cube(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    res: u32,
    bytes: &[u8],
    label: &str,
) -> wgpu::Texture {
    device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some(label),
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

fn build_fullscreen_quad() -> (Vec<SphereVertex>, Vec<u32>) {
    let verts = vec![
        SphereVertex { pos: [-1.0, -1.0, 0.0], normal: [0.0, 0.0, 1.0] },
        SphereVertex { pos: [ 1.0, -1.0, 0.0], normal: [0.0, 0.0, 1.0] },
        SphereVertex { pos: [ 1.0,  1.0, 0.0], normal: [0.0, 0.0, 1.0] },
        SphereVertex { pos: [-1.0,  1.0, 0.0], normal: [0.0, 0.0, 1.0] },
    ];
    let indices = vec![0u32, 1, 2, 0, 2, 3];
    (verts, indices)
}

/// Exact cancellation-free `f64` sphere ray intersection relative to camera `focus_dir` and `alt_rad`.
pub fn ray_sphere_intersect_cam(focus: DVec3, alt_rad: f64, ray_dir: DVec3) -> Option<DVec3> {
    let ray = ray_dir.normalize();
    let p = focus.cross(ray);
    let p_perp_sq = p.length_squared();
    let one_plus_alt = 1.0 + alt_rad;
    let disc = 1.0 - one_plus_alt * one_plus_alt * p_perp_sq;
    if disc < 0.0 {
        return None;
    }
    let cos_a = (-ray.dot(focus)).max(0.0);
    let c_term = alt_rad * (2.0 + alt_rad);
    let t_hit = c_term / (one_plus_alt * cos_a + disc.sqrt());
    let ray_perp = ray - focus * ray.dot(focus);
    let tan_off = ray_perp * t_hit;
    let tan_sq = tan_off.length_squared().min(0.9999999999);
    let rad_off = -tan_sq / (1.0 + (1.0 - tan_sq).max(0.0).sqrt());
    Some((focus + tan_off + focus * rad_off).normalize())
}

#[allow(dead_code)]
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
