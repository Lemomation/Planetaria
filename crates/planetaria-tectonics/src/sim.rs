use crate::timeline::{DriftEpoch, TectonicTimeline};
use crate::climate::{classify_biome, BiomeId, ClimateCell, ClimateEngine, ClimateField};
use crate::noise::{fbm_3d, fbm_3d_gain, ridged_fbm_3d};
use glam::{DMat3, DVec3};
use planetaria_core::{
    dir_to_lat_lon, face_uv_to_sphere, sphere_to_face_uv, CubeFace, DifferentiationProfile,
    PlanetArchetype, PlanetConfig, SplitMix64, TectonicRegime, TileId,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub const LOCAL_SECTOR_LOD: u8 = 9;
pub const SECTOR_LAT_BANDS: u32 = 36;
pub const LOCAL_SECTOR_RES: usize = 128;

/// Bounding pixel sub-rects `[x0, y0, x1_excl, y1_excl]` modified per cube face during sculpting.
pub type DirtyFaceRects = [Option<[u32; 4]>; 6];

#[derive(Debug, Clone, Copy, PartialEq)]
struct OrdCell {
    key: f32,
    idx: usize,
}

impl Eq for OrdCell {}

impl PartialOrd for OrdCell {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdCell {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key
            .total_cmp(&other.key)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

#[inline]
pub fn sector_cols_for_band(band: u32) -> u32 {
    let b = band.min(SECTOR_LAT_BANDS - 1);
    let mid_lat = -FRAC_PI_2 + (b as f64 + 0.5) * (PI / SECTOR_LAT_BANDS as f64);
    ((SECTOR_LAT_BANDS as f64 * 2.0 * mid_lat.cos().abs()).round() as u32).clamp(6, 72)
}

#[inline]
pub fn sector_lat_lon_bounds(sid: TileId) -> (f64, f64, f64, f64) {
    let band = sid.y.min(SECTOR_LAT_BANDS - 1);
    let cols = sector_cols_for_band(band);
    let col = sid.x.min(cols - 1);
    let dlat = PI / SECTOR_LAT_BANDS as f64;
    let lat0 = -FRAC_PI_2 + band as f64 * dlat;
    let lat1 = lat0 + dlat;
    let dlon = TAU / cols as f64;
    let lon0 = -PI + col as f64 * dlon;
    let lon1 = lon0 + dlon;
    (lat0, lat1, lon0, lon1)
}

#[inline]
pub fn lat_lon_to_sphere(lat: f64, lon: f64) -> DVec3 {
    let cl = lat.cos();
    DVec3::new(cl * lon.cos(), lat.sin(), cl * lon.sin()).normalize()
}

fn default_plate_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CrustType {
    Oceanic,
    Continental,
    FluidBand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundaryKind {
    Interior,
    Divergent,
    Convergent,
    Transform,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TectonicPlate {
    pub id: u16,
    pub seed_dir: DVec3,
    pub crust_type: CrustType,
    pub euler_pole: DVec3,
    pub base_thickness_km: f32,
    pub density_g_cm3: f32,
    pub color: [u8; 3],
    #[serde(default = "default_plate_weight")]
    pub weight: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TectonicCell {
    pub plate_id: u16,
    pub crust_type: CrustType,
    pub boundary: BoundaryKind,
    /// Stress intensity in [-1.0, 1.0] (negative = extension/rift, positive = compression/orogeny).
    pub stress: f32,
    /// Elevation in kilometers relative to sea level (positive = land, negative = ocean depth).
    pub elevation_km: f32,
    /// Hydrological channel/lake water intensity in [0.0, 1.0].
    pub water_flow: f32,
}

/// High-resolution localized detail patch on a quasi-square Lat/Lon sector tile.
/// Stores additive height deltas (`is_delta = true`) feathered strictly to 0.0 on boundaries
/// so sculpting across tile borders never introduces seams.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalSector {
    pub elevations_km: Vec<f32>,
    #[serde(default)]
    pub is_delta: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiverPath {
    pub points: Vec<DVec3>,
    pub center: DVec3,
    pub cos_bound: f64,
    pub width_km: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LakeBasin {
    pub center: DVec3,
    pub radius_rad: f64,
    pub water_level_km: f32,
}

/// Snapshot used by Undo / Redo in the physical terrain editor.
#[derive(Debug, Clone)]
pub struct WorldSnapshot {
    pub heights_km: Vec<f32>,
    pub macro_water_flows: Vec<f32>,
    pub sea_level_offset_km: f32,
    pub local_sectors: HashMap<TileId, LocalSector>,
    pub rivers: Vec<RiverPath>,
    pub lakes: Vec<LakeBasin>,
    pub climate: ClimateField,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TectonicWorld {
    pub config: PlanetConfig,
    pub differentiation: DifferentiationProfile,
    /// Height grid resolution per cube face (e.g., 512 -> 6 x 512 x 512 float heights).
    pub resolution: usize,
    /// Full-precision spherical height grid mirroring GPU `R32Float` cube array.
    pub heights_km: Vec<f32>,
    /// Macro grid resolution per cube face for plate boundaries, stress & crust metadata.
    pub macro_res: usize,
    /// `6 * macro_res * macro_res` tectonic cells.
    pub cells: Vec<TectonicCell>,
    pub plates: Vec<TectonicPlate>,
    pub sea_level_offset_km: f32,
    #[serde(default)]
    pub local_sectors: HashMap<TileId, LocalSector>,
    #[serde(default)]
    pub rivers: Vec<RiverPath>,
    #[serde(default)]
    pub lakes: Vec<LakeBasin>,
    pub climate: ClimateField,
}

impl TectonicWorld {
    /// Builds a high-resolution (`height_res` per face, e.g. 512) editable world from a frozen Phase 1.5 epoch.
    pub fn from_timeline_epoch<F>(
        timeline: &TectonicTimeline,
        epoch_idx: usize,
        height_res: usize,
        mut on_progress: F,
    ) -> Self
    where
        F: FnMut(f32, &str),
    {
        let height_res = height_res.max(32);
        let macro_res = timeline.macro_res;
        let epoch: &DriftEpoch = &timeline.epochs[epoch_idx.min(timeline.epochs.len().saturating_sub(1))];
        let config = timeline.config.clone();
        let differentiation = timeline.differentiation.clone();
        let plates = epoch.plates.clone();
        let seed_noise = config.seed;

        if differentiation.tectonic_regime == TectonicRegime::FluidEnvelope {
            on_progress(0.55, "Upsampling atmospheric jet bands to GPU grid...");
            let total_h = 6 * height_res * height_res;
            let heights_km: Vec<f32> = (0..total_h)
                .into_par_iter()
                .map(|i| {
                    let face = CubeFace::ALL[i / (height_res * height_res)];
                    let rem = i % (height_res * height_res);
                    let y = rem / height_res;
                    let x = rem % height_res;
                    let u = (x as f64 + 0.5) / height_res as f64 * 2.0 - 1.0;
                    let v = (y as f64 + 0.5) / height_res as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    Self::catmull_sample_field(&epoch.heights_km, macro_res, dir)
                })
                .collect();
            let archetype = config.archetype;
            on_progress(1.0, "High-resolution fluid globe ready.");
            return Self {
                config,
                differentiation,
                resolution: height_res,
                heights_km,
                macro_res,
                cells: epoch.macro_cells.clone(),
                plates,
                sea_level_offset_km: 0.0,
                local_sectors: HashMap::new(),
                rivers: Vec::new(),
                lakes: Vec::new(),
                climate: ClimateField::empty(macro_res, archetype),
            };
        }

        let macro_total = 6 * macro_res * macro_res;
        let pure_ocean = config.water_coverage_target >= 0.999
            || (config.archetype == PlanetArchetype::OceanWorld
                && config.continental_fraction <= 0.001);
        let relief_scale = (differentiation.max_relief_km / 20.0).clamp(0.45, 2.0) as f32;
        let radius_km = config.radius_km.max(1000.0) as f32;

        // Use high-res working grid (up to 256x256x6) so coasts & watersheds never quantize to 96x96 blocks
        let work_res = if height_res >= 256 {
            256
        } else {
            height_res
        };
        let work_total = 6 * work_res * work_res;

        on_progress(0.22, "Upsampling continuous tectonic fields to high-res grid...");
        let work_dirs: Vec<DVec3> = (0..work_total)
            .into_par_iter()
            .map(|i| {
                let face = CubeFace::ALL[i / (work_res * work_res)];
                let rem = i % (work_res * work_res);
                let y = rem / work_res;
                let x = rem % work_res;
                let u = (x as f64 + 0.5) / work_res as f64 * 2.0 - 1.0;
                let v = (y as f64 + 0.5) / work_res as f64 * 2.0 - 1.0;
                face_uv_to_sphere(face, u, v)
            })
            .collect();

        // Read continuous tectonic fields directly from DriftEpoch (or smooth fallback if empty)
        let has_continuous = epoch.landness.len() == macro_total;
        let fallback_landness: Vec<f32>;
        let fallback_crust: Vec<f32>;
        let fallback_zeros: Vec<f32>;
        let (src_landness, src_crust, src_orogen, src_arc, src_trench, src_ridge, src_old, src_hot) =
            if has_continuous {
                (
                    &epoch.landness,
                    &epoch.crust,
                    &epoch.orogen,
                    &epoch.arc,
                    &epoch.trench,
                    &epoch.ridge,
                    &epoch.old_orogen,
                    &epoch.hotspot,
                )
            } else {
                fallback_landness = epoch
                    .macro_cells
                    .iter()
                    .map(|c| (c.elevation_km / 4.0).clamp(-1.2, 1.5))
                    .collect();
                fallback_crust = epoch
                    .macro_cells
                    .iter()
                    .map(|c| {
                        if c.crust_type == CrustType::Continental {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                fallback_zeros = vec![0.0f32; macro_total];
                (
                    &fallback_landness,
                    &fallback_crust,
                    &fallback_zeros,
                    &fallback_zeros,
                    &fallback_zeros,
                    &fallback_zeros,
                    &fallback_zeros,
                    &fallback_zeros,
                )
            };

        let upsample_field = |src: &[f32]| -> Vec<f32> {
            if work_res == macro_res {
                src.to_vec()
            } else {
                work_dirs
                    .par_iter()
                    .map(|&d| Self::catmull_sample_field(src, macro_res, d))
                    .collect()
            }
        };

        let mut work_landness = upsample_field(src_landness);
        let work_crust = upsample_field(src_crust);
        let work_orogen = upsample_field(src_orogen);
        let work_arc = upsample_field(src_arc);
        let work_trench = upsample_field(src_trench);
        let work_ridge = upsample_field(src_ridge);
        let work_old = upsample_field(src_old);
        let work_hot = upsample_field(src_hot);

        // Estimate sea threshold before adding multi-octave Mandelbrot fractal coast detail on work_res
        let est_t = if pure_ocean {
            10.0
        } else {
            let mut sorted = work_landness.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let idx = ((config.water_coverage_target.clamp(0.0, 0.995) * sorted.len() as f64)
                as usize)
                .min(sorted.len() - 1);
            sorted[idx]
        };

        if !pure_ocean {
            on_progress(0.36, "Fretting fractal coastlines & volcanic island arcs...");
            work_landness
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, l)| {
                    let dir = work_dirs[i];
                    let dist = (*l - est_t).abs();
                    if dist < 0.36 {
                        let coast_w = (1.0 - dist / 0.36).powf(1.05);
                        let shield = Self::smoothstep_f32(0.70, 0.92, work_crust[i]);
                        let margin = 1.0 - shield * 0.85;
                        let warp_p = DVec3::new(
                            fbm_3d(dir * 4.5, seed_noise + 401, 2),
                            fbm_3d(dir * 4.5, seed_noise + 409, 2),
                            fbm_3d(dir * 4.5, seed_noise + 419, 2),
                        ) * 0.14;
                        let wdir = (dir + warp_p).normalize();
                        // Mandelbrot fractal shoreline focused along continental margins
                        let f = fbm_3d_gain(wdir * 9.5, seed_noise + 503, 5, 0.62) as f32;
                        *l += 0.30 * coast_w * margin * f;
                    }
                    // Break volcanic arcs & shallow shelves into natural island chains
                    if work_arc[i] > 0.05 {
                        let arc_mod = ((fbm_3d(dir * 16.0, seed_noise + 613, 3) + 0.15) * 1.1)
                            .clamp(0.0, 1.0) as f32;
                        *l += 0.24 * work_arc[i] * arc_mod;
                    }
                });
        }

        let sea_t = if pure_ocean {
            10.0
        } else {
            let mut sorted_f = work_landness.clone();
            sorted_f.sort_by(|a, b| a.total_cmp(b));
            let idx = ((config.water_coverage_target.clamp(0.0, 0.995) * sorted_f.len() as f64)
                as usize)
                .min(sorted_f.len() - 1);
            sorted_f[idx]
        };

        on_progress(0.48, "Running 8-neighbor stream-power watershed erosion...");
        let nbrs8 = Self::build_neighbor_table_8(&work_dirs, work_res);
        if !pure_ocean {
            Self::cleanup_isolated_specks_8(&mut work_landness, &nbrs8, sea_t);
        }

        let mut work_elev = vec![0.0f32; work_total];
        let mut work_flow = vec![0.0f32; work_total];
        if pure_ocean {
            for i in 0..work_total {
                let ab = -3.8
                    + (work_landness[i] - sea_t).clamp(-2.0, 0.0) * 0.5
                    + work_ridge[i] * 1.4
                    - work_trench[i] * 2.2
                    + fbm_3d(work_dirs[i] * 4.0, seed_noise + 907, 3) as f32 * 0.35;
                work_elev[i] = ab.min(-0.5);
            }
        } else {
            let max_land_km = (differentiation.max_relief_km * 0.52).clamp(2.5, 11.0) as f32;
            Self::compute_stream_power_relief_v2(
                &work_dirs,
                &nbrs8,
                &work_landness,
                &work_crust,
                &work_orogen,
                &work_arc,
                &work_trench,
                &work_ridge,
                &work_old,
                &work_hot,
                sea_t,
                radius_km,
                relief_scale,
                max_land_km,
                seed_noise,
                config.water_coverage_target,
                config.archetype,
                &mut work_elev,
                &mut work_flow,
            );
        }

        on_progress(0.72, "Synthesizing 512x512x6 float32 spherical heightfield...");
        let work_land_rel: Vec<f32> = work_landness.iter().map(|&l| l - sea_t).collect();
        let total_h = 6 * height_res * height_res;
        let mut heights_km: Vec<f32> = (0..total_h)
            .into_par_iter()
            .map(|i| {
                let face = CubeFace::ALL[i / (height_res * height_res)];
                let rem = i % (height_res * height_res);
                let y = rem / height_res;
                let x = rem % height_res;
                let u = (x as f64 + 0.5) / height_res as f64 * 2.0 - 1.0;
                let v = (y as f64 + 0.5) / height_res as f64 * 2.0 - 1.0;
                let dir = face_uv_to_sphere(face, u, v);
                let base = Self::catmull_sample_field(&work_elev, work_res, dir);
                if pure_ocean {
                    return base.min(-0.5);
                }

                let rel_l = Self::catmull_sample_field(&work_land_rel, work_res, dir);
                let warp_p = DVec3::new(
                    fbm_3d(dir * 7.5, seed_noise + 431, 2),
                    fbm_3d(dir * 7.5, seed_noise + 439, 2),
                    fbm_3d(dir * 7.5, seed_noise + 449, 2),
                ) * 0.08;
                let wdir = (dir + warp_p).normalize();

                // Fine 512-resolution fractal coastline restricted strictly to shoreline transitions
                let fine_coast = fbm_3d_gain(wdir * 19.0, seed_noise + 911, 3, 0.62) as f32;
                let coast_zone = (1.0 - (rel_l.abs() / 0.14).clamp(0.0, 1.0)).powf(1.25);
                let rel_fine = rel_l + 0.11 * coast_zone * fine_coast;

                let mut h = if base >= 0.12 {
                    // Protect inland drainage plains & uplands from sea-level pothole perforation
                    base
                } else if rel_fine >= 0.0 {
                    if base >= 0.0 {
                        base
                    } else {
                        0.004 + rel_fine * 0.20
                    }
                } else if base < 0.0 {
                    base
                } else {
                    (-0.006 + rel_fine * 0.22).min(-0.002)
                };

                // Alpine ridge & hill micro-detail on tectonic collision belts & uplands
                let stress = epoch.macro_cells[Self::dir_to_cell_index(dir, macro_res)]
                    .stress
                    .max(0.0);
                let orog_here = Self::catmull_sample_field(&work_orogen, work_res, dir).max(0.0);
                let oro_weight = (stress + orog_here * 0.95).clamp(0.0, 1.6);
                if h > 0.16 {
                    let upland = ((h - 0.16) / 1.4).clamp(0.0, 1.0);
                    let r_hi = ridged_fbm_3d(wdir * 26.0, seed_noise + 1409, 4) as f32;
                    let ridge_d = (r_hi * r_hi - 0.22)
                        * (0.48 + oro_weight * 1.15)
                        * upland;
                    h = (h + ridge_d).max(0.01);
                }
                h
            })
            .collect();

        // Calibrate exact sea level on full high-res heights_km
        let sea_level = if pure_ocean {
            0.0
        } else {
            let mut sample_vals: Vec<f32> = heights_km.iter().step_by(4).copied().collect();
            sample_vals.sort_by(|a, b| a.total_cmp(b));
            let target_idx = ((config.water_coverage_target.clamp(0.0, 0.995)
                * sample_vals.len() as f64) as usize)
                .min(sample_vals.len() - 1);
            let q = sample_vals[target_idx];
            if q.abs() > 0.06 {
                heights_km.par_iter_mut().for_each(|h| *h -= q);
                q
            } else {
                0.0
            }
        };

        let mut cells = epoch.macro_cells.clone();
        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..macro_res {
                let v = (y as f64 + 0.5) / macro_res as f64 * 2.0 - 1.0;
                for x in 0..macro_res {
                    let u = (x as f64 + 0.5) / macro_res as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let mi = f_idx * macro_res * macro_res + y * macro_res + x;
                    let wi = Self::dir_to_cell_index(dir, work_res);
                    let hi = Self::dir_to_cell_index(dir, height_res);
                    cells[mi].elevation_km = heights_km[hi];
                    cells[mi].water_flow = work_flow[wi];
                }
            }
        }

        let archetype = config.archetype;
        let mut world = Self {
            config,
            differentiation,
            resolution: height_res,
            heights_km,
            macro_res,
            cells,
            plates,
            sea_level_offset_km: sea_level,
            local_sectors: HashMap::new(),
            rivers: Vec::new(),
            lakes: Vec::new(),
            climate: ClimateField::empty(macro_res, archetype),
        };

        if !pure_ocean
            && world.config.water_coverage_target >= 0.15
            && !matches!(
                world.config.archetype,
                PlanetArchetype::IceWorld | PlanetArchetype::GasGiant
            )
        {
            on_progress(0.84, "Routing A* Bezier river networks...");
            world.seed_natural_rivers(14);
        }

        on_progress(0.93, "Simulating Budyko-Sellers climate, ocean gyres & biomes...");
        world.recompute_climate();

        on_progress(1.0, "High-resolution planet ready.");
        world
    }

    pub fn generate(config: PlanetConfig, resolution: usize) -> Self {
        Self::generate_with_progress(config, resolution, |_, _| {})
    }

    /// Runs the full multi-stage planetary formation simulation with progress callbacks.
    pub fn generate_with_progress<F>(
        config: PlanetConfig,
        resolution: usize,
        mut on_progress: F,
    ) -> Self
    where
        F: FnMut(f32, &str),
    {
        if resolution >= 96 {
            let timeline = TectonicTimeline::simulate_with_progress(config, |p, m| {
                on_progress(p * 0.72, m);
            });
            let last = timeline.epochs.len().saturating_sub(1);
            return Self::from_timeline_epoch(&timeline, last, resolution, |p, m| {
                on_progress(0.72 + p * 0.28, m);
            });
        }
        let resolution = resolution.max(16);
        on_progress(0.06, "Computing core-mantle differentiation...");
        let differentiation = DifferentiationProfile::from_config(&config);
        let mut rng = SplitMix64::new(config.seed);

        if differentiation.tectonic_regime == TectonicRegime::FluidEnvelope {
            on_progress(0.65, "Simulating zonal atmospheric bands & vortices...");
            let world = Self::generate_gas_giant(config, differentiation, resolution, &mut rng);
            on_progress(1.0, "Planetary formation complete.");
            return world;
        }

        on_progress(0.14, "Fracturing lithosphere into tectonic plates...");
        let plate_count = config.plate_count.clamp(4, 48);
        let mut plates = Self::generate_plates(&config, plate_count, &mut rng);

        let total_cells = 6 * resolution * resolution;
        let mut dirs = Vec::with_capacity(total_cells);
        for face in CubeFace::ALL {
            for y in 0..resolution {
                let v = (y as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                for x in 0..resolution {
                    let u = (x as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                    dirs.push(face_uv_to_sphere(face, u, v));
                }
            }
        }

        let seed_noise = config.seed;
        on_progress(0.24, "Shaping continental shields, lowlands & ocean basins...");
        let plate_ids = Self::assign_plates(&dirs, &plates, seed_noise);

        let active_tectonics =
            differentiation.tectonic_regime == TectonicRegime::ActivePlateTectonics;
        let relief_scale = differentiation.max_relief_km / 20.0;
        let pure_ocean = config.water_coverage_target >= 0.999
            || (config.archetype == PlanetArchetype::OceanWorld
                && config.continental_fraction <= 0.001);

        // Smooth continental landness potential (instead of sharp mesa steps):
        // heavy-tailed continental plates diffused broadly across passive continental shelves.
        let mut landness: Vec<f32> = dirs
            .par_iter()
            .enumerate()
            .map(|(i, &dir)| {
                let plate = &plates[plate_ids[i] as usize];
                let macro_var = fbm_3d(dir * 2.1, seed_noise + 47, 4) as f32;
                let med_var = fbm_3d(dir * 4.6, seed_noise + 97, 3) as f32;
                let base = match plate.crust_type {
                    CrustType::Continental => 0.92,
                    CrustType::Oceanic => -0.68,
                    CrustType::FluidBand => 0.0,
                };
                base + macro_var * 0.42 + med_var * 0.18
            })
            .collect();

        for _ in 0..6 {
            landness = Self::diffuse_scalar_field(&landness, &dirs, resolution, 0.58);
        }

        let mut stress = vec![0.0f32; total_cells];
        let mut orogen_uplift = vec![0.0f32; total_cells];
        let mut arc_acc = vec![0.0f32; total_cells];
        let mut trench_acc = vec![0.0f32; total_cells];
        let mut ridge_acc = vec![0.0f32; total_cells];
        let mut boundaries = vec![BoundaryKind::Interior; total_cells];

        // Iterative tectonic epochs: drift plates, collide continents, and build subduction volcanic arcs.
        let epochs = if active_tectonics { 8 } else { 2 };
        let dt = 0.025;
        let step_uv = 2.0 / resolution as f64;

        for epoch in 0..epochs {
            let pct = 0.30 + (epoch as f32 / epochs as f32) * 0.32;
            on_progress(
                pct,
                &format!(
                    "Simulating plate drift, subduction & arcs (epoch {}/{})...",
                    epoch + 1,
                    epochs
                ),
            );

            for plate in &mut plates {
                let omega_len = plate.euler_pole.length();
                if omega_len > 1e-6 {
                    let axis = plate.euler_pole / omega_len;
                    let rot = DMat3::from_axis_angle(axis, omega_len * dt);
                    plate.seed_dir = (rot * plate.seed_dir).normalize();
                }
            }

            let cur_plate_ids = Self::assign_plates(&dirs, &plates, seed_noise);
            let mut epoch_stress = vec![0.0f32; total_cells];
            let mut arc_uplift = vec![0.0f32; total_cells];
            let epoch_weight = 1.0 / epochs as f32;

            for face in CubeFace::ALL {
                let f_idx = face.index();
                for y in 0..resolution {
                    let v = (y as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                    for x in 0..resolution {
                        let u = (x as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                        let idx = f_idx * resolution * resolution + y * resolution + x;
                        let p_id = cur_plate_ids[idx];
                        let dir = dirs[idx];
                        let plate_a = &plates[p_id as usize];
                        let vel_a = plate_a.euler_pole.cross(dir);

                        let mut max_abs = 0.0f64;
                        let mut signed = 0.0f64;
                        let mut kind = BoundaryKind::Interior;

                        for (du, dv) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                            let n_dir = Self::step_tangent(face, u, v, du * step_uv, dv * step_uv);
                            let n_idx = Self::dir_to_cell_index(n_dir, resolution);
                            let n_pid = cur_plate_ids[n_idx];
                            if n_pid != p_id {
                                let plate_b = &plates[n_pid as usize];
                                let vel_b = plate_b.euler_pole.cross(n_dir);
                                let rel_v = vel_a - vel_b;
                                let normal = (n_dir - dir).normalize_or_zero();
                                let conv = rel_v.dot(normal);

                                if active_tectonics {
                                    if conv > 0.12 && conv > max_abs {
                                        max_abs = conv;
                                        signed = conv.min(1.0);
                                        kind = BoundaryKind::Convergent;

                                        // Subduction: oceanic plate forms trench while magma forms volcanic island arc behind trench.
                                        if plate_a.crust_type == CrustType::Oceanic
                                            && (plate_b.crust_type == CrustType::Continental
                                                || (plate_b.crust_type == CrustType::Oceanic
                                                    && plate_a.id < plate_b.id))
                                        {
                                            trench_acc[idx] = trench_acc[idx]
                                                .max((conv.min(1.0) as f32) * epoch_weight * 2.4);
                                            let arc_dir = (n_dir + normal * 0.055).normalize();
                                            let arc_idx =
                                                Self::dir_to_cell_index(arc_dir, resolution);
                                            let volc = ridged_fbm_3d(
                                                arc_dir * 20.0,
                                                seed_noise + 613,
                                                3,
                                            ) as f32;
                                            let strength = (conv.min(1.0) as f32)
                                                * (0.55 + volc * 0.85)
                                                * epoch_weight;
                                            arc_uplift[arc_idx] =
                                                arc_uplift[arc_idx].max(strength);
                                        }
                                    } else if conv < -0.12 && (-conv) > max_abs {
                                        max_abs = -conv;
                                        signed = conv.max(-1.0);
                                        kind = BoundaryKind::Divergent;
                                        ridge_acc[idx] = ridge_acc[idx]
                                            .max(((-conv).min(1.0) as f32) * epoch_weight * 2.0);
                                    } else if kind == BoundaryKind::Interior {
                                        kind = BoundaryKind::Transform;
                                        signed = 0.12;
                                    }
                                } else {
                                    kind = BoundaryKind::Transform;
                                    signed = 0.08;
                                }
                            }
                        }

                        if epoch == epochs - 1 {
                            boundaries[idx] = kind;
                        }
                        epoch_stress[idx] = signed as f32;
                    }
                }
            }

            let mut diffused = epoch_stress.clone();
            for _ in 0..3 {
                diffused = Self::diffuse_scalar_field(&diffused, &dirs, resolution, 0.56);
            }
            let smoothed_arcs = Self::diffuse_scalar_field(&arc_uplift, &dirs, resolution, 0.52);

            for i in 0..total_cells {
                let plate = &plates[cur_plate_ids[i] as usize];
                let s = diffused[i];
                stress[i] = (stress[i] * 0.75 + s * 0.45).clamp(-1.0, 1.0);
                arc_acc[i] += smoothed_arcs[i];
                if s > 0.0 && plate.crust_type == CrustType::Continental {
                    orogen_uplift[i] += s * epoch_weight;
                }
            }
        }

        for _ in 0..3 {
            orogen_uplift = Self::diffuse_scalar_field(&orogen_uplift, &dirs, resolution, 0.58);
            arc_acc = Self::diffuse_scalar_field(&arc_acc, &dirs, resolution, 0.58);
            trench_acc = Self::diffuse_scalar_field(&trench_acc, &dirs, resolution, 0.56);
            ridge_acc = Self::diffuse_scalar_field(&ridge_acc, &dirs, resolution, 0.56);
        }

        // Fold young mountain belts & island arcs into continental landness, then apply
        // Mandelbrot fractal coastline fretting ONLY near sea level (Loremapper technique:
        // gain=0.62 -> authentic gulfs, straits, peninsulas and clean interiors).
        for i in 0..total_cells {
            landness[i] += orogen_uplift[i] * 0.42 + arc_acc[i] * 0.75 - trench_acc[i] * 0.35;
        }
        let mut sorted_land = landness.clone();
        sorted_land.sort_by(|a, b| a.total_cmp(b));
        let est_t = if pure_ocean {
            sorted_land[sorted_land.len() - 1] + 2.0
        } else {
            let idx = ((config.water_coverage_target.clamp(0.0, 0.995) * sorted_land.len() as f64)
                as usize)
                .min(sorted_land.len() - 1);
            sorted_land[idx]
        };

        if !pure_ocean {
            landness.par_iter_mut().enumerate().for_each(|(i, l)| {
                let dist = (*l - est_t).abs();
                if dist < 0.72 {
                    let coast_weight = 1.0 - (dist / 0.72);
                    let f = fbm_3d_gain(dirs[i] * 6.8, seed_noise + 503, 5, 0.62) as f32;
                    *l += 0.34 * coast_weight * f;
                }
            });
        }

        let mut sorted_final = landness.clone();
        sorted_final.sort_by(|a, b| a.total_cmp(b));
        let sea_threshold = if pure_ocean {
            sorted_final[sorted_final.len() - 1] + 2.0
        } else {
            let idx = ((config.water_coverage_target.clamp(0.0, 0.995)
                * sorted_final.len() as f64) as usize)
                .min(sorted_final.len() - 1);
            sorted_final[idx]
        };

        // Precompute spherical 4-neighbor graph for coastal pinhole cleanup and Stream-Power Hydrology
        on_progress(0.68, "Computing stream-power watersheds & coastlines...");
        let nbrs = Self::build_neighbor_table(&dirs, resolution);
        if !pure_ocean {
            Self::cleanup_coastal_pinholes(&mut landness, &nbrs, sea_threshold);
        }

        let mut elevations = vec![0.0f32; total_cells];
        let mut water_flows = vec![0.0f32; total_cells];

        if pure_ocean {
            for i in 0..total_cells {
                let abyss = -3.8
                    + (landness[i] - sea_threshold).clamp(-2.0, 0.0) * 0.55
                    + ridge_acc[i] * 1.4
                    - trench_acc[i] * 2.2
                    + fbm_3d(dirs[i] * 3.8, seed_noise + 907, 3) as f32 * 0.45;
                elevations[i] = abyss.min(-0.5);
            }
        } else {
            let max_land_km = (differentiation.max_relief_km * 0.52).clamp(2.5, 11.0) as f32;
            Self::compute_stream_power_relief(
                &dirs,
                &nbrs,
                &landness,
                &orogen_uplift,
                &arc_acc,
                &trench_acc,
                &ridge_acc,
                sea_threshold,
                relief_scale as f32,
                max_land_km,
                seed_noise,
                config.water_coverage_target,
                config.archetype,
                &mut elevations,
                &mut water_flows,
            );
        }

        // Exact ocean-fraction calibration so target hydrosphere percentage stays faithful while keeping 0.0 as sea level.
        let sea_level = if pure_ocean {
            0.0
        } else {
            let mut sorted_e = elevations.clone();
            sorted_e.sort_by(|a, b| a.total_cmp(b));
            let target_idx = ((config.water_coverage_target.clamp(0.0, 0.995)
                * sorted_e.len() as f64) as usize)
                .min(sorted_e.len() - 1);
            // Only fine-adjust sea_level mildly around 0.0 so coastal plains stay clean
            let q = sorted_e[target_idx];
            if q.abs() > 0.25 {
                for e in &mut elevations {
                    *e -= q;
                }
                q
            } else {
                0.0
            }
        };

        let cells: Vec<TectonicCell> = (0..total_cells)
            .map(|i| {
                let plate = &plates[plate_ids[i] as usize];
                TectonicCell {
                    plate_id: plate.id,
                    crust_type: if elevations[i] >= 0.0 {
                        CrustType::Continental
                    } else {
                        plate.crust_type
                    },
                    boundary: boundaries[i],
                    stress: stress[i],
                    elevation_km: elevations[i],
                    water_flow: water_flows[i],
                }
            })
            .collect();

        let archetype = config.archetype;
        let heights_km: Vec<f32> = cells.iter().map(|c| c.elevation_km).collect();
        let mut world = Self {
            config,
            differentiation,
            resolution,
            heights_km,
            macro_res: resolution,
            plates,
            cells,
            sea_level_offset_km: sea_level,
            local_sectors: HashMap::new(),
            rivers: Vec::new(),
            lakes: Vec::new(),
            climate: ClimateField::empty(resolution, archetype),
        };

        // Add subtle topographically-bounded mountain rivers & lakes on wet worlds.
        if !pure_ocean
            && world.config.water_coverage_target >= 0.15
            && !matches!(
                world.config.archetype,
                PlanetArchetype::IceWorld | PlanetArchetype::GasGiant
            )
        {
            on_progress(0.90, "Carving highland tributaries & topographic lakes...");
            world.seed_natural_rivers(12);
        }

        on_progress(0.95, "Simulating planetary climate, ocean currents & biomes...");
        world.recompute_climate();

        on_progress(1.0, "Planetary formation complete.");
        world
    }

    pub(crate) fn build_neighbor_table_8(dirs: &[DVec3], resolution: usize) -> Vec<[usize; 8]> {
        let step_uv = 2.0 / resolution as f64;
        let mut table = Vec::with_capacity(dirs.len());
        let offsets = [
            (-1.0, 0.0),
            (1.0, 0.0),
            (0.0, -1.0),
            (0.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
            (-1.0, 1.0),
            (1.0, 1.0),
        ];
        for face in CubeFace::ALL {
            for y in 0..resolution {
                let v = (y as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                for x in 0..resolution {
                    let u = (x as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                    let mut nbrs = [0usize; 8];
                    for (k, (du, dv)) in offsets.into_iter().enumerate() {
                        let nd = Self::step_tangent(face, u, v, du * step_uv, dv * step_uv);
                        nbrs[k] = Self::dir_to_cell_index(nd, resolution);
                    }
                    table.push(nbrs);
                }
            }
        }
        table
    }

    /// Multi-pass 8-neighbor cleanup: fills isolated 1-4 cell interior lake potholes and sea pinholes.
    pub(crate) fn cleanup_isolated_specks_8(landness: &mut [f32], nbrs8: &[[usize; 8]], sea_t: f32) {
        let n = landness.len();
        let mut prev = landness.to_vec();
        for pass in 0..3 {
            prev.copy_from_slice(landness);
            let fill_thresh = if pass < 2 { 6 } else { 7 };
            for i in 0..n {
                let mut land_nbrs = 0usize;
                for &nb in &nbrs8[i] {
                    if prev[nb] >= sea_t {
                        land_nbrs += 1;
                    }
                }
                if prev[i] < sea_t && land_nbrs >= fill_thresh {
                    landness[i] = sea_t + 0.04;
                } else if prev[i] >= sea_t && land_nbrs <= 1 {
                    landness[i] = sea_t - 0.04;
                }
            }
        }
    }

    #[inline]
    fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
        let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// Smooth geodesic distance-to-coastline (km) on the 8-neighbor spherical graph.
    fn compute_coast_distance_km(
        dirs: &[DVec3],
        nbrs8: &[[usize; 8]],
        landness: &[f32],
        sea_t: f32,
        radius_km: f32,
        max_km: f32,
    ) -> Vec<f32> {
        let n = dirs.len();
        let mut dist = vec![max_km; n];
        let mut queue = VecDeque::with_capacity(n / 12);

        for i in 0..n {
            let is_land = landness[i] >= sea_t;
            let mut is_coast = false;
            for &nb in &nbrs8[i] {
                if (landness[nb] >= sea_t) != is_land {
                    is_coast = true;
                    break;
                }
            }
            if is_coast {
                dist[i] = 0.0;
                queue.push_back(i);
            }
        }

        while let Some(cur) = queue.pop_front() {
            let cur_d = dist[cur];
            if cur_d >= max_km {
                continue;
            }
            let d_cur = dirs[cur];
            for &nb in &nbrs8[cur] {
                let step_km = (d_cur.distance(dirs[nb]) as f32) * radius_km;
                let nd = cur_d + step_km;
                if nd < dist[nb] && nd <= max_km {
                    dist[nb] = nd;
                    queue.push_back(nb);
                }
            }
        }
        dist
    }

    /// 8-neighbor Priority-Flood + Stream-Power Law equilibrium relief + Loremapper coastal shelves.
    #[allow(clippy::too_many_arguments)]
    fn compute_stream_power_relief_v2(
        dirs: &[DVec3],
        nbrs8: &[[usize; 8]],
        landness: &[f32],
        crust: &[f32],
        orogen: &[f32],
        arc: &[f32],
        trench: &[f32],
        ridge: &[f32],
        old_orogen: &[f32],
        hotspot: &[f32],
        sea_t: f32,
        radius_km: f32,
        relief_scale: f32,
        max_land_km: f32,
        seed: u64,
        water_target: f64,
        archetype: PlanetArchetype,
        elevations: &mut [f32],
        water_flows: &mut [f32],
    ) {
        let n = dirs.len();
        let coast_km =
            Self::compute_coast_distance_km(dirs, nbrs8, landness, sea_t, radius_km, 2800.0);

        let mut rcv = vec![usize::MAX; n];
        let mut visited = vec![false; n];
        let mut order = Vec::with_capacity(n);
        let mut heap: BinaryHeap<Reverse<OrdCell>> = BinaryHeap::new();

        let mut uplift = vec![0.0f32; n];
        let mut route_h = vec![0.0f32; n];
        let mut built = vec![0.0f32; n];

        for i in 0..n {
            let d = dirs[i];
            if landness[i] < sea_t {
                visited[i] = true;
                continue;
            }
            let ck = coast_km[i];
            let plateau_n =
                Self::smoothstep_f32(0.10, 0.42, fbm_3d(d * 2.4, seed + 241, 3) as f32);
            let hill_n = Self::smoothstep_f32(-0.08, 0.42, fbm_3d(d * 3.3, seed + 251, 3) as f32);
            let basin_n = 0.35
                + 1.05 * Self::smoothstep_f32(-0.35, 0.35, fbm_3d(d * 1.8, seed + 263, 3) as f32);
            let het = 0.65 + 0.70 * (0.5 + 0.5 * fbm_3d(d * 7.2, seed + 271, 3) as f32);

            let r = ridged_fbm_3d(d * 11.0, seed + 313, 4) as f32;
            let r2 = r * r;
            let o = orogen[i].clamp(0.0, 1.8);
            let u = het
                * (0.009 * basin_n
                    + 0.028 * hill_n
                    + 0.105 * old_orogen[i] * (0.4 + r * 0.95)
                    + 0.175 * arc[i] * (0.5 + r * 0.85)
                    + 0.320 * o.powf(1.10) * (0.45 + r * 1.05))
                * relief_scale.clamp(0.45, 1.8);
            uplift[i] = u.max(0.008);

            let inland = (ck / 1100.0).clamp(0.0, 1.0).powf(0.8);
            let plateau = 0.28
                * plateau_n
                * Self::smoothstep_f32(180.0, 720.0, ck)
                * (1.0 - (o * 1.2).min(1.0));
            let volc_cone = (1.15 * arc[i] + 1.80 * hotspot[i].powf(1.35))
                * (0.45 + 0.55 * Self::smoothstep_f32(0.0, 65.0, ck));
            // Direct tectonic cordillera spines ensure convergent stress belts tower above plains
            let fold_spine = 0.28 + 1.95 * r2;
            let cordillera = (o * 3.65 * fold_spine
                + old_orogen[i] * 1.45 * (0.30 + 1.40 * r2)
                + arc[i] * 1.35 * (0.35 + r))
                * relief_scale.clamp(0.55, 1.8);
            built[i] = 0.004 + 0.09 * inland + plateau + volc_cone + cordillera;

            let jitter = fbm_3d(d * 24.0, seed + 881, 2) as f32;
            route_h[i] = ((landness[i] - sea_t).max(0.0)
                + o * 0.90
                + arc[i] * 0.65
                + old_orogen[i] * 0.40
                + jitter * 0.05)
                .max(0.001);
        }

        for i in 0..n {
            if visited[i] {
                continue;
            }
            if nbrs8[i].iter().any(|&nb| landness[nb] < sea_t) {
                visited[i] = true;
                heap.push(Reverse(OrdCell {
                    key: route_h[i],
                    idx: i,
                }));
            }
        }

        while let Some(Reverse(OrdCell { idx, .. })) = heap.pop() {
            order.push(idx);
            for &nb in &nbrs8[idx] {
                if !visited[nb] {
                    visited[nb] = true;
                    rcv[nb] = idx;
                    heap.push(Reverse(OrdCell {
                        key: route_h[nb],
                        idx: nb,
                    }));
                }
            }
        }

        let mut area = vec![1.0f32; n];
        for &k in order.iter().rev() {
            let r = rcv[k];
            if r < n {
                area[r] += area[k];
            }
        }

        let mut h_eq = vec![0.0f32; n];
        let mut max_eq = 0.01f32;
        for &k in &order {
            let r = rcv[k];
            let base = if r < n { h_eq[r] } else { 0.004 };
            let step_len = if r < n {
                (dirs[k].distance(dirs[r]) as f32) * 160.0
            } else {
                1.0
            };
            let slope = (uplift[k] * area[k].max(1.0).powf(-0.42)).min(0.45);
            let h = base + slope * step_len;
            h_eq[k] = h;
            if h > max_eq {
                max_eq = h;
            }
        }

        let norm_scale = (max_land_km * 0.72 / max_eq).clamp(0.35, 2.2);
        let river_wet = water_target >= 0.15
            && !matches!(
                archetype,
                PlanetArchetype::IceWorld | PlanetArchetype::GasGiant
            );
        let major_river_thresh = (n as f32 / 1100.0).max(20.0);
        let knee = 0.78 * max_land_km;

        for i in 0..n {
            if landness[i] >= sea_t {
                let raw = built[i] + h_eq[i] * norm_scale;
                let shaped = if raw <= knee {
                    raw
                } else {
                    knee + (max_land_km - knee)
                        * ((raw - knee) / (max_land_km - knee).max(0.1)).tanh()
                };
                let coast_soft = 0.35 + 0.65 * Self::smoothstep_f32(0.0, 55.0, coast_km[i]);
                let interior_floor = 0.11 * Self::smoothstep_f32(25.0, 145.0, coast_km[i]);
                elevations[i] =
                    (0.006 + interior_floor + shaped * coast_soft).clamp(0.006, max_land_km);
                if river_wet && area[i] >= major_river_thresh {
                    let intensity =
                        ((area[i] / (major_river_thresh * 5.0)).sqrt()).clamp(0.28, 0.92);
                    water_flows[i] = intensity;
                    elevations[i] = (elevations[i] - 0.03 * intensity).max(0.003);
                }
            } else {
                let d = dirs[i];
                let ck = coast_km[i];
                let cr = crust[i].clamp(0.0, 1.0);
                let sea_n = 1.05
                    + 0.14 * fbm_3d(d * 2.2, seed + 701, 3) as f32
                    + 0.04 * fbm_3d(d * 8.5, seed + 709, 2) as f32;
                let wob = 0.6 + 0.8 * ((sea_n - 0.93) / 0.24).clamp(0.0, 1.0);
                let shelf_w =
                    (16.0 + 165.0 * cr * cr * (1.0 - 0.55 * orogen[i].min(1.0))) * wob * wob;
                let shelf_d = 0.018 + 0.135 * Self::smoothstep_f32(0.0, shelf_w, ck);
                let abyss_d = 3.8 * sea_n;
                let slope_w = (65.0 + 230.0 * cr) * wob;
                let mut depth = shelf_d
                    + (abyss_d - shelf_d)
                        * Self::smoothstep_f32(shelf_w, shelf_w + slope_w, ck);
                depth -= 2.1 * ridge[i] + 2.2 * hotspot[i] + 1.5 * arc[i].max(0.0);
                depth += 3.2 * trench[i];
                let min_d = 0.005 + (0.0045 * ck).min(0.06);
                elevations[i] = -depth.clamp(min_d, 7.5);
            }
        }

        let mut sea_buf = elevations.to_vec();
        for _ in 0..2 {
            let prev = sea_buf.clone();
            for i in 0..n {
                if landness[i] >= sea_t {
                    continue;
                }
                let mut sum = prev[i];
                let mut cnt = 1.0f32;
                for &nb in &nbrs8[i] {
                    if landness[nb] < sea_t {
                        sum += prev[nb];
                        cnt += 1.0;
                    }
                }
                let avg = sum / cnt;
                let blend = Self::smoothstep_f32(6.0, 45.0, coast_km[i]);
                sea_buf[i] = (prev[i] + (avg - prev[i]) * blend).min(-0.004);
            }
        }
        for i in 0..n {
            if landness[i] < sea_t {
                elevations[i] = sea_buf[i];
            }
        }
    }

    pub(crate) fn build_neighbor_table(dirs: &[DVec3], resolution: usize) -> Vec<[usize; 4]> {
        let step_uv = 2.0 / resolution as f64;
        let mut table = Vec::with_capacity(dirs.len());
        for face in CubeFace::ALL {
            for y in 0..resolution {
                let v = (y as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                for x in 0..resolution {
                    let u = (x as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                    let mut nbrs = [0usize; 4];
                    for (k, (du, dv)) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
                        .into_iter()
                        .enumerate()
                    {
                        let nd = Self::step_tangent(face, u, v, du * step_uv, dv * step_uv);
                        nbrs[k] = Self::dir_to_cell_index(nd, resolution);
                    }
                    table.push(nbrs);
                }
            }
        }
        table
    }

    /// Eliminates isolated 1-cell sea pockets inside land and 1-cell rocky pinholes inside deep ocean.
    fn cleanup_coastal_pinholes(landness: &mut [f32], nbrs: &[[usize; 4]], sea_t: f32) {
        let n = landness.len();
        let mut prev = landness.to_vec();
        for _ in 0..2 {
            prev.copy_from_slice(landness);
            for i in 0..n {
                let mut land_nbrs = 0usize;
                for &nb in &nbrs[i] {
                    if prev[nb] >= sea_t {
                        land_nbrs += 1;
                    }
                }
                if prev[i] < sea_t && land_nbrs >= 3 {
                    landness[i] = sea_t + 0.06;
                } else if prev[i] >= sea_t && land_nbrs == 0 {
                    landness[i] = sea_t - 0.06;
                }
            }
        }
    }

    /// Priority-Flood (Barnes et al.) + Stream-Power Law equilibrium relief (Loremapper architecture):
    /// carves realistic branching watersheds and ridge crests directly from tectonic uplift and drainage area.
    #[allow(clippy::too_many_arguments)]
    fn compute_stream_power_relief(
        dirs: &[DVec3],
        nbrs: &[[usize; 4]],
        landness: &[f32],
        orogen: &[f32],
        arc: &[f32],
        trench: &[f32],
        ridge: &[f32],
        sea_t: f32,
        relief_scale: f32,
        max_land_km: f32,
        seed: u64,
        water_target: f64,
        archetype: PlanetArchetype,
        elevations: &mut [f32],
        water_flows: &mut [f32],
    ) {
        let n = dirs.len();
        let mut rcv = vec![usize::MAX; n];
        let mut visited = vec![false; n];
        let mut order = Vec::with_capacity(n);
        let mut heap: BinaryHeap<Reverse<OrdCell>> = BinaryHeap::new();

        // Uplift rate combines convergent mountain belts, volcanic arcs, and interior upland swells.
        let mut uplift = vec![0.0f32; n];
        let mut route_h = vec![0.0f32; n];
        for i in 0..n {
            if landness[i] < sea_t {
                visited[i] = true;
                continue;
            }
            let r = ridged_fbm_3d(dirs[i] * 10.5, seed + 313, 4) as f32;
            let hill = fbm_3d(dirs[i] * 7.5, seed + 619, 3) as f32;
            let jitter = fbm_3d(dirs[i] * 26.0, seed + 881, 2) as f32;
            let shield = ((landness[i] - sea_t).max(0.0) * 0.45).min(0.65);
            let u = (0.018
                + shield * 0.022
                + orogen[i] * (0.095 + r * 0.145)
                + arc[i] * (0.075 + r * 0.09)
                + hill.max(0.0) * 0.018)
                * relief_scale.clamp(0.45, 1.8);
            uplift[i] = u.max(0.012);
            route_h[i] = ((landness[i] - sea_t).max(0.0)
                + orogen[i] * 0.85
                + arc[i] * 0.65
                + jitter * 0.06)
                .max(0.001);
        }

        // Seed Priority-Flood from every coastal land cell adjacent to sea
        for i in 0..n {
            if visited[i] {
                continue;
            }
            if nbrs[i].iter().any(|&nb| landness[nb] < sea_t) {
                visited[i] = true;
                heap.push(Reverse(OrdCell {
                    key: route_h[i],
                    idx: i,
                }));
            }
        }

        while let Some(Reverse(OrdCell { idx, .. })) = heap.pop() {
            order.push(idx);
            for &nb in &nbrs[idx] {
                if !visited[nb] {
                    visited[nb] = true;
                    rcv[nb] = idx;
                    heap.push(Reverse(OrdCell {
                        key: route_h[nb],
                        idx: nb,
                    }));
                }
            }
        }

        // Accumulate rainfall-weighted drainage area from headwaters down to coasts
        let mut area = vec![1.0f32; n];
        for &k in order.iter().rev() {
            let r = rcv[k];
            if r < n {
                area[r] += area[k];
            }
        }

        // Stream-power law steady state (Flint's law): dh = min(max_slope, U * A^(-theta)) * step
        let mut h_eq = vec![0.0f32; n];
        let mut max_eq = 0.01f32;
        for &k in &order {
            let r = rcv[k];
            let base = if r < n { h_eq[r] } else { 0.04 };
            let step_len = 2.6_f32;
            let slope = (uplift[k] * area[k].max(1.0).powf(-0.38)).min(0.42);
            let h = base + slope * step_len;
            h_eq[k] = h;
            if h > max_eq {
                max_eq = h;
            }
        }

        // Smooth scale into target planetary elevation range (keeping coastal plains gently sloped)
        let norm_scale = (max_land_km / max_eq).clamp(0.65, 2.2);
        let river_wet = water_target >= 0.15
            && !matches!(
                archetype,
                PlanetArchetype::IceWorld | PlanetArchetype::GasGiant
            );
        let major_river_thresh = (n as f32 / 900.0).max(16.0);

        let knee = 0.78 * max_land_km;
        for i in 0..n {
            if landness[i] >= sea_t {
                let r = ridged_fbm_3d(dirs[i] * 10.5, seed + 313, 4) as f32;
                let direct_ridge = (orogen[i] * 2.8 * (0.28 + 1.85 * r * r)
                    + arc[i] * 1.45 * (0.35 + r))
                    * relief_scale.clamp(0.55, 1.8);
                let raw = (h_eq[i] * norm_scale * 0.78 + direct_ridge).clamp(0.02, max_land_km * 1.15);
                let shaped = if raw <= knee {
                    raw
                } else {
                    knee + (max_land_km - knee)
                        * ((raw - knee) / (max_land_km - knee).max(0.1)).tanh()
                };
                elevations[i] = shaped.clamp(0.02, max_land_km);
                if river_wet && area[i] >= major_river_thresh {
                    let intensity = ((area[i] / (major_river_thresh * 5.0)).sqrt()).clamp(0.28, 0.92);
                    water_flows[i] = intensity;
                    elevations[i] = (elevations[i] - 0.05 * intensity).max(0.015);
                }
            } else {
                // Smooth continental shelf fading into abyssal plain, ridges & subduction trenches
                let shelf_t = ((sea_t - landness[i]) / 0.45).clamp(0.0, 1.0);
                let shelf = -0.18 - shelf_t * shelf_t * 3.9;
                let ocean_var = fbm_3d(dirs[i] * 4.2, seed + 701, 3) as f32 * 0.45;
                let e = shelf + ocean_var + ridge[i] * 1.45 - trench[i] * 2.65;
                elevations[i] = e.min(-0.04);
            }
        }
    }

    fn step_tangent(face: CubeFace, u: f64, v: f64, du: f64, dv: f64) -> DVec3 {
        let nu = (u + du).clamp(-1.85, 1.85);
        let nv = (v + dv).clamp(-1.85, 1.85);
        face_uv_to_sphere(face, nu, nv)
    }

    pub(crate) fn assign_plates(dirs: &[DVec3], plates: &[TectonicPlate], seed: u64) -> Vec<u16> {
        dirs.par_iter()
            .map(|&dir| {
                let warp = DVec3::new(
                    fbm_3d(dir * 1.75, seed + 11, 3),
                    fbm_3d(dir * 1.75, seed + 23, 3),
                    fbm_3d(dir * 1.75, seed + 37, 3),
                ) * 0.28;
                let warped = (dir + warp).normalize();
                let mut best_id = 0u16;
                let mut best_score = f64::INFINITY;
                for plate in plates {
                    let w = plate.weight.max(0.2);
                    let score = (1.0 - warped.dot(plate.seed_dir)) / (w * w);
                    if score < best_score {
                        best_score = score;
                        best_id = plate.id;
                    }
                }
                best_id
            })
            .collect()
    }

    pub(crate) fn diffuse_scalar_field(
        field: &[f32],
        dirs: &[DVec3],
        resolution: usize,
        center_weight: f32,
    ) -> Vec<f32> {
        let side_weight = (1.0 - center_weight) * 0.25;
        let step_rad = 2.0 / resolution as f64;
        (0..field.len())
            .into_par_iter()
            .map(|idx| {
                let dir = dirs[idx];
                let ref_up = if dir.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
                let tu = dir.cross(ref_up).normalize();
                let tv = dir.cross(tu).normalize();

                let mut acc = field[idx] * center_weight;
                for n_dir in [
                    (dir + tu * step_rad).normalize(),
                    (dir - tu * step_rad).normalize(),
                    (dir + tv * step_rad).normalize(),
                    (dir - tv * step_rad).normalize(),
                ] {
                    let n_idx = Self::dir_to_cell_index(n_dir, resolution);
                    acc += field[n_idx] * side_weight;
                }
                acc
            })
            .collect()
    }

    fn seed_natural_rivers(&mut self, max_rivers: usize) {
        let mut rng = SplitMix64::new(self.config.seed.wrapping_add(777));
        let mut started = 0;
        for _ in 0..(max_rivers * 8) {
            if started >= max_rivers {
                break;
            }
            let dir = DVec3::new(
                rng.range_f64(-1.0, 1.0),
                rng.range_f64(-1.0, 1.0),
                rng.range_f64(-1.0, 1.0),
            )
            .normalize_or_zero();
            if dir.length_squared() < 0.5 {
                continue;
            }
            let elev = self.sample(dir).elevation_km;
            if elev > 1.2 {
                self.carve_river_from_source(dir);
                started += 1;
            }
        }
    }

    fn generate_gas_giant(
        config: PlanetConfig,
        differentiation: DifferentiationProfile,
        resolution: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        let total_cells = 6 * resolution * resolution;
        let mut cells = Vec::with_capacity(total_cells);
        let seed = config.seed;
        for face in CubeFace::ALL {
            for y in 0..resolution {
                let v = (y as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                for x in 0..resolution {
                    let u = (x as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let lat = dir.y;
                    let bands = (lat * 14.0 + fbm_3d(dir * 4.0, seed, 3) * 1.6).sin();
                    let storm = fbm_3d(dir * 7.5, seed + 41, 4);
                    cells.push(TectonicCell {
                        plate_id: 0,
                        crust_type: CrustType::FluidBand,
                        boundary: BoundaryKind::Interior,
                        stress: storm as f32,
                        elevation_km: (bands * 0.6 + storm * 0.4) as f32,
                        water_flow: 0.0,
                    });
                }
            }
        }
        let dummy_plate = TectonicPlate {
            id: 0,
            seed_dir: DVec3::Y,
            crust_type: CrustType::FluidBand,
            euler_pole: DVec3::new(0.0, rng.range_f64(0.5, 1.0), 0.0),
            base_thickness_km: 0.0,
            density_g_cm3: differentiation.mean_density_g_cm3 as f32,
            color: [215, 175, 120],
            weight: 1.0,
        };
        let archetype = config.archetype;
        let heights_km: Vec<f32> = cells.iter().map(|c| c.elevation_km).collect();
        Self {
            config,
            differentiation,
            resolution,
            heights_km,
            macro_res: resolution,
            plates: vec![dummy_plate],
            cells,
            sea_level_offset_km: 0.0,
            local_sectors: HashMap::new(),
            rivers: Vec::new(),
            lakes: Vec::new(),
            climate: ClimateField::empty(resolution, archetype),
        }
    }

    pub(crate) fn generate_plates(
        config: &PlanetConfig,
        count: usize,
        rng: &mut SplitMix64,
    ) -> Vec<TectonicPlate> {
        let golden_angle = PI * (3.0 - 5.0f64.sqrt());
        let mut plates = Vec::with_capacity(count);
        for i in 0..count {
            let y = 1.0 - (i as f64 / (count - 1).max(1) as f64) * 2.0;
            let radius = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * i as f64 + rng.range_f64(-0.35, 0.35);
            let seed_dir = DVec3::new(
                theta.cos() * radius,
                (y + rng.range_f64(-0.12, 0.12)).clamp(-0.98, 0.98),
                theta.sin() * radius,
            )
            .normalize();

            let is_continental = rng.next_f64() < config.continental_fraction;
            let crust_type = if is_continental {
                CrustType::Continental
            } else {
                CrustType::Oceanic
            };

            let axis = DVec3::new(
                rng.range_f64(-1.0, 1.0),
                rng.range_f64(-1.0, 1.0),
                rng.range_f64(-1.0, 1.0),
            )
            .normalize_or_zero();
            let speed = rng.range_f64(0.28, 0.85) * config.internal_heat_norm.sqrt();

            let color = [
                (80.0 + rng.next_f64() * 150.0) as u8,
                (80.0 + rng.next_f64() * 150.0) as u8,
                (80.0 + rng.next_f64() * 150.0) as u8,
            ];
            // Earth-like plate size hierarchy: ~25% major plates, ~45% medium, ~30% microplates
            let tier = rng.next_f64();
            let weight = if tier < 0.25 {
                rng.range_f64(1.65, 2.35)
            } else if tier < 0.70 {
                rng.range_f64(0.85, 1.40)
            } else {
                rng.range_f64(0.38, 0.72)
            };

            plates.push(TectonicPlate {
                id: i as u16,
                seed_dir,
                crust_type,
                euler_pole: axis * speed,
                base_thickness_km: if is_continental { 26.0 } else { 7.5 },
                density_g_cm3: if is_continental { 2.70 } else { 3.02 },
                color,
                weight,
            });
        }
        plates
    }

    #[inline]
    pub fn dir_to_cell_index(dir: DVec3, resolution: usize) -> usize {
        let (face, u, v) = sphere_to_face_uv(dir);
        let x = (((u + 1.0) * 0.5) * resolution as f64)
            .floor()
            .clamp(0.0, (resolution - 1) as f64) as usize;
        let y = (((v + 1.0) * 0.5) * resolution as f64)
            .floor()
            .clamp(0.0, (resolution - 1) as f64) as usize;
        face.index() * resolution * resolution + y * resolution + x
    }

    pub fn dir_to_sector_id(dir: DVec3) -> TileId {
        let (lat_deg, lon_deg) = dir_to_lat_lon(dir);
        let lat_rad = lat_deg.to_radians();
        let lon_rad = lon_deg.to_radians();
        let band = (((lat_rad + FRAC_PI_2) / PI) * SECTOR_LAT_BANDS as f64)
            .floor()
            .clamp(0.0, (SECTOR_LAT_BANDS - 1) as f64) as u32;
        let cols = sector_cols_for_band(band);
        let col = (((lon_rad + PI) / TAU) * cols as f64)
            .floor()
            .clamp(0.0, (cols - 1) as f64) as u32;
        TileId {
            face: CubeFace::PosX,
            lod: LOCAL_SECTOR_LOD,
            x: col,
            y: band,
        }
    }

    pub fn sample(&self, dir: DVec3) -> &TectonicCell {
        let idx = Self::dir_to_cell_index(dir, self.macro_res);
        &self.cells[idx]
    }

    #[inline]
    pub fn sample_elev(&self, dir: DVec3) -> f32 {
        let idx = Self::dir_to_cell_index(dir, self.resolution);
        self.heights_km[idx]
    }

    #[inline]
    fn catmull_weights(t: f32) -> [f32; 4] {
        let t2 = t * t;
        let t3 = t2 * t;
        [
            -0.5 * t + t2 - 0.5 * t3,
            1.0 - 2.5 * t2 + 1.5 * t3,
            0.5 * t + 2.0 * t2 - 1.5 * t3,
            -0.5 * t2 + 0.5 * t3,
        ]
    }

    /// Monotonic spherical bilinear sampler across cube faces (safe for multi-epoch advection).
    pub(crate) fn bilinear_sample_field(field: &[f32], res: usize, dir: DVec3) -> f32 {
        let (face, u, v) = sphere_to_face_uv(dir);
        let r_f = res as f64;
        let gx = ((u + 1.0) * 0.5 * r_f - 0.5).clamp(0.0, r_f - 1.0001);
        let gy = ((v + 1.0) * 0.5 * r_f - 0.5).clamp(0.0, r_f - 1.0001);
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let x1 = (x0 + 1).min(res - 1);
        let y1 = (y0 + 1).min(res - 1);
        let fx = (gx - x0 as f64) as f32;
        let fy = (gy - y0 as f64) as f32;
        let off = face.index() * res * res;
        let s00 = field[off + y0 * res + x0];
        let s10 = field[off + y0 * res + x1];
        let s01 = field[off + y1 * res + x0];
        let s11 = field[off + y1 * res + x1];
        let top = s00 + (s10 - s00) * fx;
        let bot = s01 + (s11 - s01) * fx;
        top + (bot - top) * fy
    }

    pub(crate) fn catmull_sample_field(field: &[f32], res: usize, dir: DVec3) -> f32 {
        let (face, u, v) = sphere_to_face_uv(dir);
        let r_f = res as f64;
        let gx = (u + 1.0) * 0.5 * r_f - 0.5;
        let gy = (v + 1.0) * 0.5 * r_f - 0.5;
        let x0 = gx.floor() as isize;
        let y0 = gy.floor() as isize;
        let fx = (gx - x0 as f64) as f32;
        let fy = (gy - y0 as f64) as f32;
        let stride = res * res;

        let fetch = |cx: isize, cy: isize| -> f32 {
            if cx >= 0 && cy >= 0 && (cx as usize) < res && (cy as usize) < res {
                field[face.index() * stride + (cy as usize) * res + (cx as usize)]
            } else {
                // Exact spherical continuation across cube-face borders + smooth bilinear sample
                let nu = ((cx as f64 + 0.5) / r_f) * 2.0 - 1.0;
                let nv = ((cy as f64 + 0.5) / r_f) * 2.0 - 1.0;
                let nd = face_uv_to_sphere(face, nu.clamp(-1.85, 1.85), nv.clamp(-1.85, 1.85));
                let (nf, nfu, nfv) = sphere_to_face_uv(nd);
                let nfx_g = ((nfu + 1.0) * 0.5 * r_f - 0.5).clamp(0.0, r_f - 1.001);
                let nfy_g = ((nfv + 1.0) * 0.5 * r_f - 0.5).clamp(0.0, r_f - 1.001);
                let x_a = nfx_g.floor() as usize;
                let y_a = nfy_g.floor() as usize;
                let x_b = (x_a + 1).min(res - 1);
                let y_b = (y_a + 1).min(res - 1);
                let tx = (nfx_g - x_a as f64) as f32;
                let ty = (nfy_g - y_a as f64) as f32;
                let f_off = nf.index() * stride;
                let s00 = field[f_off + y_a * res + x_a];
                let s10 = field[f_off + y_a * res + x_b];
                let s01 = field[f_off + y_b * res + x_a];
                let s11 = field[f_off + y_b * res + x_b];
                let top = s00 + (s10 - s00) * tx;
                let bot = s01 + (s11 - s01) * tx;
                top + (bot - top) * ty
            }
        };

        let wx = Self::catmull_weights(fx);
        let wy = Self::catmull_weights(fy);
        let mut elev = 0.0f32;
        for (oy, &wy_val) in (-1isize..=2).zip(wy.iter()) {
            let mut row_e = 0.0f32;
            for (ox, &wx_val) in (-1isize..=2).zip(wx.iter()) {
                row_e += fetch(x0 + ox, y0 + oy) * wx_val;
            }
            elev += row_e * wy_val;
        }
        elev
    }

    /// Interpolating Catmull-Rom 4x4 bicubic surface across `heights_km` + macro stress/flow.
    pub fn sample_macro_bspline(&self, dir: DVec3) -> (f32, f32, f32) {
        let elev = Self::catmull_sample_field(&self.heights_km, self.resolution, dir);
        let (face, u, v) = sphere_to_face_uv(dir);
        let res = self.macro_res as f64;
        let gx = (u + 1.0) * 0.5 * res - 0.5;
        let gy = (v + 1.0) * 0.5 * res - 0.5;
        let x0 = gx.floor() as isize;
        let y0 = gy.floor() as isize;
        let fx = (gx - x0 as f64) as f32;
        let fy = (gy - y0 as f64) as f32;

        let fetch = |cx: isize, cy: isize| -> TectonicCell {
            if cx >= 0 && cy >= 0 && (cx as usize) < self.macro_res && (cy as usize) < self.macro_res
            {
                let idx = face.index() * self.macro_res * self.macro_res
                    + (cy as usize) * self.macro_res
                    + (cx as usize);
                self.cells[idx]
            } else {
                let nu = ((cx as f64 + 0.5) / res) * 2.0 - 1.0;
                let nv = ((cy as f64 + 0.5) / res) * 2.0 - 1.0;
                let nd = Self::step_tangent(face, u, v, nu - u, nv - v);
                *self.sample(nd)
            }
        };

        let c00 = fetch(x0, y0);
        let c10 = fetch(x0 + 1, y0);
        let c01 = fetch(x0, y0 + 1);
        let c11 = fetch(x0 + 1, y0 + 1);
        let bilerp = |a: f32, b: f32, c: f32, d: f32| {
            let top = a + (b - a) * fx;
            let bot = c + (d - c) * fx;
            top + (bot - top) * fy
        };
        let stress = bilerp(c00.stress, c10.stress, c01.stress, c11.stress);
        let water_flow = bilerp(c00.water_flow, c10.water_flow, c01.water_flow, c11.water_flow);
        (elev, stress, water_flow)
    }

    /// Catmull-Rom macro ground layered with zero-seam additive delta detail on clicked sectors.
    pub fn sample_bicubic_or_smooth(&self, dir: DVec3) -> (f32, f32, f32) {
        let (mut elev, stress, water_flow) = self.sample_macro_bspline(dir);

        if !self.local_sectors.is_empty() {
            let sid = Self::dir_to_sector_id(dir);
            if let Some(sector) = self.local_sectors.get(&sid) {
                let (lat0, lat1, lon0, lon1) = sector_lat_lon_bounds(sid);
                let (lat_deg, lon_deg) = dir_to_lat_lon(dir);
                let lu = ((lon_deg.to_radians() - lon0) / (lon1 - lon0)).clamp(0.0, 1.0);
                let lv = ((lat_deg.to_radians() - lat0) / (lat1 - lat0)).clamp(0.0, 1.0);
                let side = ((sector.elevations_km.len() as f64).sqrt().round() as usize)
                    .clamp(2, LOCAL_SECTOR_RES);
                let px = lu * (side - 1) as f64;
                let py = lv * (side - 1) as f64;
                let ix0 = (px.floor() as usize).min(side - 1);
                let iy0 = (py.floor() as usize).min(side - 1);
                let ix1 = (ix0 + 1).min(side - 1);
                let iy1 = (iy0 + 1).min(side - 1);
                let fpx = (px - ix0 as f64) as f32;
                let fpy = (py - iy0 as f64) as f32;
                let s00 = sector.elevations_km[iy0 * side + ix0];
                let s10 = sector.elevations_km[iy0 * side + ix1];
                let s01 = sector.elevations_km[iy1 * side + ix0];
                let s11 = sector.elevations_km[iy1 * side + ix1];
                let val = (s00 + (s10 - s00) * fpx) * (1.0 - fpy)
                    + (s01 + (s11 - s01) * fpx) * fpy;
                if sector.is_delta {
                    elev += val;
                } else {
                    let edge = lu.min(1.0 - lu).min(lv).min(1.0 - lv);
                    let blend = Self::quintic((edge / 0.14) as f32);
                    elev = elev * (1.0 - blend) + val * blend;
                }
            }
        }

        (elev, stress, water_flow)
    }

    /// Synthesizes localized high-res coastal & ridge delta detail strictly on the clicked sector tile.
    /// Deltas smoothly taper to 0.0 along sector borders so subsequent sculpting never creates seams.
    pub fn refine_sector_at(&mut self, dir: DVec3) -> TileId {
        let sid = Self::dir_to_sector_id(dir);
        if self.local_sectors.get(&sid).is_some_and(|s| s.is_delta) {
            return sid;
        }
        let (lat0, lat1, lon0, lon1) = sector_lat_lon_bounds(sid);
        let seed = self.config.seed;
        let is_fluid = self.config.archetype == PlanetArchetype::GasGiant;
        let mut deltas = Vec::with_capacity(LOCAL_SECTOR_RES * LOCAL_SECTOR_RES);

        for py in 0..LOCAL_SECTOR_RES {
            let lv = py as f64 / (LOCAL_SECTOR_RES - 1) as f64;
            let lat = lat0 + lv * (lat1 - lat0);
            for px in 0..LOCAL_SECTOR_RES {
                let lu = px as f64 / (LOCAL_SECTOR_RES - 1) as f64;
                let lon = lon0 + lu * (lon1 - lon0);
                let pdir = lat_lon_to_sphere(lat, lon);
                let (base_e, stress, _) = self.sample_macro_bspline(pdir);

                if is_fluid {
                    deltas.push(0.0);
                    continue;
                }

                // Wide C1 quintic border taper guarantees 0 value + 0 slope along tile seams
                let rim = lu.min(1.0 - lu).min(lv).min(1.0 - lv);
                let edge_taper = Self::quintic((rim / 0.14) as f32) as f64;

                let coast_band = (1.0 - (base_e.abs() / 0.90).clamp(0.0, 1.0)).powi(2) as f64;
                let shore_fret = fbm_3d_gain(pdir * 42.0, seed + 1709, 5, 0.62) * 0.42 * coast_band;

                let land_relief = (base_e.max(0.0) / 0.95).clamp(0.0, 1.0) as f64;
                let tectonic_boost = 0.65 + (stress.max(0.0) * 0.95) as f64;
                let fine_ridge = (ridged_fbm_3d(pdir * 58.0, seed + 2311, 4) - 0.35)
                    * 0.58
                    * land_relief
                    * tectonic_boost;
                let gully = fbm_3d_gain(pdir * 128.0, seed + 2903, 3, 0.58)
                    * 0.19
                    * (land_relief + coast_band * 0.35);

                deltas.push(((shore_fret + fine_ridge + gully) * edge_taper) as f32);
            }
        }
        self.local_sectors.insert(
            sid,
            LocalSector {
                elevations_km: deltas,
                is_delta: true,
            },
        );
        sid
    }

    pub fn snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            heights_km: self.heights_km.clone(),
            macro_water_flows: self.cells.iter().map(|c| c.water_flow).collect(),
            sea_level_offset_km: self.sea_level_offset_km,
            local_sectors: self.local_sectors.clone(),
            rivers: self.rivers.clone(),
            lakes: self.lakes.clone(),
            climate: self.climate.clone(),
        }
    }

    pub fn restore(&mut self, snap: WorldSnapshot) {
        if snap.heights_km.len() == self.heights_km.len() {
            self.heights_km = snap.heights_km;
            if snap.macro_water_flows.len() == self.cells.len() {
                for (c, &w) in self.cells.iter_mut().zip(snap.macro_water_flows.iter()) {
                    c.water_flow = w;
                }
            }
            self.sea_level_offset_km = snap.sea_level_offset_km;
            self.local_sectors = snap.local_sectors;
            self.rivers = snap.rivers;
            self.lakes = snap.lakes;
            self.climate = snap.climate;
        }
    }

    /// Recomputes physical climate, ocean currents, moisture advection & biomes from current terrain + ClimateParams.
    pub fn recompute_climate(&mut self) {
        self.climate = ClimateEngine::simulate(self, &self.climate.params, Some(&self.climate.cells));
    }

    /// Samples physical climate & biome at a spherical direction.
    pub fn sample_climate(&self, dir: DVec3) -> &ClimateCell {
        let idx = Self::dir_to_cell_index(dir, self.climate.res.max(1));
        &self.climate.cells[idx.min(self.climate.cells.len().saturating_sub(1))]
    }

    /// Paints a user biome override (or clears override with `None` to restore physical biome).
    pub fn paint_biome(
        &mut self,
        center_dir: DVec3,
        radius_rad: f64,
        biome: Option<BiomeId>,
    ) -> bool {
        let cres = self.climate.res;
        if cres == 0 || self.climate.cells.len() != 6 * cres * cres {
            return false;
        }
        let eff_rad = radius_rad.max(1.05 / cres as f64);
        let cos_lim = eff_rad.cos();
        let mut changed = false;
        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..cres {
                let v = (y as f64 + 0.5) / cres as f64 * 2.0 - 1.0;
                for x in 0..cres {
                    let u = (x as f64 + 0.5) / cres as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    if dir.dot(center_dir) >= cos_lim {
                        let idx = f_idx * cres * cres + y * cres + x;
                        let elev = self.sample_elev(dir);
                        let is_sea = elev <= 0.0;
                        let c = &mut self.climate.cells[idx];
                        match biome {
                            Some(b)
                                if b.is_ocean() == is_sea
                                    && (c.biome_override != Some(b) || c.biome != b) =>
                            {
                                c.biome_override = Some(b);
                                c.biome = b;
                                changed = true;
                            }
                            None if c.biome_override.is_some() => {
                                c.biome_override = None;
                                c.biome = classify_biome(
                                    elev,
                                    c.temp_mean_c,
                                    c.temp_warm_c,
                                    c.temp_cold_c,
                                    c.precip_mm,
                                    c.aridity_index,
                                    c.ocean_current_c,
                                    0.0,
                                    0.02,
                                    self.cells.get(idx).map(|t| t.water_flow).unwrap_or(0.0),
                                );
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        changed
    }

    /// Paints local temperature & precipitation modifications smoothly across the globe.
    pub fn paint_climate_brush(
        &mut self,
        center_dir: DVec3,
        radius_rad: f64,
        temp_delta_c: f32,
        precip_delta: f32,
    ) -> bool {
        let cres = self.climate.res;
        if cres == 0 || self.climate.cells.len() != 6 * cres * cres {
            return false;
        }
        let eff_rad = radius_rad.max(1.05 / cres as f64);
        let cos_lim = eff_rad.cos();
        let mut changed = false;
        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..cres {
                let v = (y as f64 + 0.5) / cres as f64 * 2.0 - 1.0;
                for x in 0..cres {
                    let u = (x as f64 + 0.5) / cres as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let dot = dir.dot(center_dir);
                    if dot >= cos_lim {
                        let dist = dot.clamp(-1.0, 1.0).acos();
                        let w = Self::quintic(1.0 - (dist / eff_rad) as f32);
                        if w <= 0.001 {
                            continue;
                        }
                        let idx = f_idx * cres * cres + y * cres + x;
                        let c = &mut self.climate.cells[idx];
                        c.temp_offset_c = (c.temp_offset_c + temp_delta_c * w).clamp(-35.0, 35.0);
                        c.precip_scale = (c.precip_scale + precip_delta * w).clamp(0.15, 3.5);
                        changed = true;
                    }
                }
            }
        }
        if changed {
            self.recompute_climate();
        }
        changed
    }

    #[inline]
    fn quintic(t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    /// Super-block accelerated localized brush kernel (`~0.05 ms` on 512x512x6).
    /// Returns dirty sub-rects per cube face for instant partial GPU texture uploads.
    fn modify_heights_in_radius<F>(
        &mut self,
        center_dir: DVec3,
        radius_rad: f64,
        mut op: F,
    ) -> DirtyFaceRects
    where
        F: FnMut(DVec3, f32, f32) -> f32,
    {
        let mut dirty: DirtyFaceRects = [None; 6];
        let res = self.resolution;
        let eff_rad = radius_rad.max(0.85 / res as f64);
        let cos_limit = eff_rad.cos();
        let stride = res * res;
        let block = (res / 16).max(8);
        let block_margin = (2.2 * block as f64 / res as f64) * 1.15;

        for face in CubeFace::ALL {
            let f_idx = face.index();
            let mut f_rect: Option<[u32; 4]> = None;

            for by0 in (0..res).step_by(block) {
                let by1 = (by0 + block).min(res);
                let bv = ((by0 + by1) as f64 * 0.5) / res as f64 * 2.0 - 1.0;
                for bx0 in (0..res).step_by(block) {
                    let bx1 = (bx0 + block).min(res);
                    let bu = ((bx0 + bx1) as f64 * 0.5) / res as f64 * 2.0 - 1.0;

                    let cone = eff_rad + block_margin;
                    if cone < PI {
                        let b_dir = face_uv_to_sphere(face, bu, bv);
                        if b_dir.dot(center_dir) < cone.cos() {
                            continue;
                        }
                    }

                    for y in by0..by1 {
                        let v = (y as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                        for x in bx0..bx1 {
                            let u = (x as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                            let dir = face_uv_to_sphere(face, u, v);
                            let dot = dir.dot(center_dir);
                            if dot >= cos_limit {
                                let dist = dot.clamp(-1.0, 1.0).acos();
                                let t = 1.0 - (dist / eff_rad) as f32;
                                let idx = f_idx * stride + y * res + x;
                                let old_h = self.heights_km[idx];
                                self.heights_km[idx] = op(dir, t, old_h);
                                let ux = x as u32;
                                let uy = y as u32;
                                match &mut f_rect {
                                    Some(r) => {
                                        r[0] = r[0].min(ux);
                                        r[1] = r[1].min(uy);
                                        r[2] = r[2].max(ux + 1);
                                        r[3] = r[3].max(uy + 1);
                                    }
                                    None => f_rect = Some([ux, uy, ux + 1, uy + 1]),
                                }
                            }
                        }
                    }
                }
            }
            dirty[f_idx] = f_rect;
        }
        dirty
    }

    /// Raise or lower terrain using C2 quintic falloff.
    pub fn paint_elevation(
        &mut self,
        center_dir: DVec3,
        radius_rad: f64,
        delta_km: f32,
        falloff_power: f32,
    ) -> DirtyFaceRects {
        let p = falloff_power.clamp(0.5, 2.5);
        self.modify_heights_in_radius(center_dir, radius_rad, |_, t, old_h| {
            let w = Self::quintic(t).powf(p);
            old_h + delta_km * w
        })
    }

    /// Raises submerged seafloor smoothly up to a flat coastal plain just above sea level (+0.25 km).
    pub fn paint_raise_out_of_sea(
        &mut self,
        center_dir: DVec3,
        radius_rad: f64,
    ) -> DirtyFaceRects {
        let target_plain = 0.25_f32;
        self.modify_heights_in_radius(center_dir, radius_rad, |_, t, old_h| {
            if old_h < target_plain {
                let w = Self::quintic(t);
                old_h + (target_plain - old_h) * w
            } else {
                old_h
            }
        })
    }

    /// Directional Mountain Range tool: crisp orogenic ridges & spurs aligned with stroke direction.
    pub fn paint_mountain_range(
        &mut self,
        center_dir: DVec3,
        prev_dir: Option<DVec3>,
        radius_rad: f64,
        strength_km: f32,
    ) -> DirtyFaceRects {
        let seed = self.config.seed.wrapping_add(509);
        let stroke_tangent = prev_dir
            .and_then(|p| {
                let d = center_dir - p;
                if d.length_squared() > 1e-10 {
                    Some(d.normalize())
                } else {
                    None
                }
            })
            .unwrap_or(DVec3::X);

        self.modify_heights_in_radius(center_dir, radius_rad, |dir, t, old_h| {
            let w = Self::quintic(t);
            let offset = dir - center_dir;
            let cross_dist = (offset - stroke_tangent * offset.dot(stroke_tangent)).length();
            let spine_focus = (1.0 - (cross_dist / radius_rad).clamp(0.0, 1.0) as f32).powf(0.75);
            let ridge = ridged_fbm_3d(dir * 20.0, seed, 4) as f32;
            old_h + strength_km * 2.4 * w * (0.45 + 0.55 * spine_focus) * (0.4 + ridge * 1.25)
        })
    }

    /// Smooth tool: local neighborhood spherical Laplacian smoothing without cloning the full globe buffer.
    pub fn paint_smooth(
        &mut self,
        center_dir: DVec3,
        radius_rad: f64,
        strength_01: f32,
    ) -> DirtyFaceRects {
        let mut dirty: DirtyFaceRects = [None; 6];
        let res = self.resolution;
        let eff_rad = radius_rad.max(0.85 / res as f64);
        let cos_limit = eff_rad.cos();
        let stride = res * res;
        let s = strength_01.clamp(0.1, 0.95);
        let step_rad = 2.0 / res as f64;
        let block = (res / 16).max(8);
        let block_margin = (2.2 * block as f64 / res as f64) * 1.15;

        let mut edits: Vec<(usize, f32)> = Vec::new();
        for face in CubeFace::ALL {
            let f_idx = face.index();
            let mut f_rect: Option<[u32; 4]> = None;
            for by0 in (0..res).step_by(block) {
                let by1 = (by0 + block).min(res);
                let bv = ((by0 + by1) as f64 * 0.5) / res as f64 * 2.0 - 1.0;
                for bx0 in (0..res).step_by(block) {
                    let bx1 = (bx0 + block).min(res);
                    let bu = ((bx0 + bx1) as f64 * 0.5) / res as f64 * 2.0 - 1.0;
                    let cone = radius_rad + block_margin;
                    if cone < PI && face_uv_to_sphere(face, bu, bv).dot(center_dir) < cone.cos() {
                        continue;
                    }
                    for y in by0..by1 {
                        let v = (y as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                        for x in bx0..bx1 {
                            let u = (x as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                            let dir = face_uv_to_sphere(face, u, v);
                            let dot = dir.dot(center_dir);
                            if dot >= cos_limit {
                                let dist = dot.clamp(-1.0, 1.0).acos();
                                let falloff = Self::quintic(1.0 - (dist / radius_rad) as f32);
                                let idx = f_idx * stride + y * res + x;
                                let ref_up = if dir.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
                                let tu = dir.cross(ref_up).normalize();
                                let tv = dir.cross(tu).normalize();
                                let cur = self.heights_km[idx];
                                let mut sum = cur;
                                for n_dir in [
                                    (dir + tu * step_rad).normalize(),
                                    (dir - tu * step_rad).normalize(),
                                    (dir + tv * step_rad).normalize(),
                                    (dir - tv * step_rad).normalize(),
                                ] {
                                    sum += self.heights_km[Self::dir_to_cell_index(n_dir, res)];
                                }
                                let next = cur + (sum * 0.2 - cur) * s * falloff;
                                edits.push((idx, next));
                                let ux = x as u32;
                                let uy = y as u32;
                                match &mut f_rect {
                                    Some(r) => {
                                        r[0] = r[0].min(ux);
                                        r[1] = r[1].min(uy);
                                        r[2] = r[2].max(ux + 1);
                                        r[3] = r[3].max(uy + 1);
                                    }
                                    None => f_rect = Some([ux, uy, ux + 1, uy + 1]),
                                }
                            }
                        }
                    }
                }
            }
            dirty[f_idx] = f_rect;
        }
        for (idx, h) in edits {
            self.heights_km[idx] = h;
        }
        self.attenuate_delta_sectors(center_dir, radius_rad, s * 0.65);
        dirty
    }

    /// Flatten tool: flat-top inner core with smooth outer feather.
    pub fn paint_flatten(
        &mut self,
        center_dir: DVec3,
        radius_rad: f64,
        target_elev_km: f32,
        strength_01: f32,
    ) -> DirtyFaceRects {
        let s = strength_01.clamp(0.35, 1.0);
        let dirty = self.modify_heights_in_radius(center_dir, radius_rad, |_, t, old_h| {
            let ratio = 1.0 - t;
            let w = if ratio <= 0.65 {
                1.0
            } else {
                Self::quintic(1.0 - (ratio - 0.65) / 0.35)
            };
            old_h + (target_elev_km - old_h) * s * w
        });
        self.attenuate_delta_sectors(center_dir, radius_rad, s * 0.9);
        dirty
    }

    fn attenuate_delta_sectors(&mut self, center_dir: DVec3, radius_rad: f64, damp: f32) {
        if self.local_sectors.is_empty() || damp <= 0.001 {
            return;
        }
        let cos_limit = radius_rad.cos();
        let sector_margin = (PI / SECTOR_LAT_BANDS as f64) * 1.6;
        for (&sid, sector) in &mut self.local_sectors {
            if sid.lod != LOCAL_SECTOR_LOD || !sector.is_delta {
                continue;
            }
            let side = ((sector.elevations_km.len() as f64).sqrt().round() as usize)
                .clamp(2, LOCAL_SECTOR_RES);
            let (lat0, lat1, lon0, lon1) = sector_lat_lon_bounds(sid);
            let s_center = lat_lon_to_sphere(0.5 * (lat0 + lat1), 0.5 * (lon0 + lon1));
            if s_center.dot(center_dir) < (radius_rad + sector_margin).cos() {
                continue;
            }
            for py in 0..side {
                let lat = lat0 + (py as f64 / (side - 1) as f64) * (lat1 - lat0);
                for px in 0..side {
                    let lon = lon0 + (px as f64 / (side - 1) as f64) * (lon1 - lon0);
                    let dir = lat_lon_to_sphere(lat, lon);
                    let dot = dir.dot(center_dir);
                    if dot >= cos_limit {
                        let dist = dot.clamp(-1.0, 1.0).acos();
                        let t = 1.0 - (dist / radius_rad) as f32;
                        let w = Self::quintic(t) * damp.clamp(0.0, 1.0);
                        let idx = py * side + px;
                        sector.elevations_km[idx] *= 1.0 - w;
                    }
                }
            }
        }
    }

    /// A* Seaward & Tributary-Confluence River Pathfinding -> Smooth Cubic Bezier Curve (`RiverPath`)
    /// or true endorheic closed-basin `LakeBasin`.
    pub fn carve_river_from_source(&mut self, start_dir: DVec3) {
        let start_dir = start_dir.normalize();
        let (start_e, _, _) = self.sample_bicubic_or_smooth(start_dir);
        if start_e <= 0.02 {
            return;
        }

        let start_macro_idx = Self::dir_to_cell_index(start_dir, self.macro_res);
        self.cells[start_macro_idx].water_flow = 0.75;

        let vres = self.resolution.clamp(64, 192);
        let start_key = Self::dir_to_cell_index(start_dir, vres);
        let vtotal = 6 * vres * vres;

        // Tag existing rivers & lakes on the routing grid so new rivers join downstream channels cleanly
        let mut water_target_pt: HashMap<usize, (DVec3, bool)> = HashMap::new();
        for r in &self.rivers {
            for &pt in &r.points {
                let k = Self::dir_to_cell_index(pt, vres);
                water_target_pt.entry(k).or_insert((pt, false));
            }
        }
        for lake in &self.lakes {
            let lk = Self::dir_to_cell_index(lake.center, vres);
            water_target_pt.entry(lk).or_insert((lake.center, true));
        }

        // Don't start directly on top of an existing river confluence
        if water_target_pt.contains_key(&start_key) {
            return;
        }

        let mut g_cost: HashMap<usize, f32> = HashMap::new();
        let mut parent: HashMap<usize, usize> = HashMap::new();
        let mut node_dir: HashMap<usize, DVec3> = HashMap::new();
        let mut heap: BinaryHeap<Reverse<OrdCell>> = BinaryHeap::new();

        g_cost.insert(start_key, 0.0);
        node_dir.insert(start_key, start_dir);
        heap.push(Reverse(OrdCell {
            key: start_e.max(0.0) * 0.55,
            idx: start_key,
        }));

        let step_uv = 2.0 / vres as f64;
        let mut finish_key = start_key;
        let mut reached_outlet = false;
        let mut join_confluence: Option<DVec3> = None;
        let mut lowest_key = start_key;
        let mut lowest_e = start_e;

        let mut pops = 0usize;
        while let Some(Reverse(OrdCell { idx: cur_key, .. })) = heap.pop() {
            if pops >= 24_000 {
                break;
            }
            pops += 1;
            let cur_dir = node_dir[&cur_key];
            if pops > 3 {
                if let Some(&(target_pt, _is_lake)) = water_target_pt.get(&cur_key) {
                    finish_key = cur_key;
                    reached_outlet = true;
                    join_confluence = Some(target_pt);
                    break;
                }
            }
            let (cur_e, _, _) = self.sample_bicubic_or_smooth(cur_dir);
            if cur_e <= -0.02 {
                finish_key = cur_key;
                reached_outlet = true;
                break;
            }
            if cur_e < lowest_e {
                lowest_e = cur_e;
                lowest_key = cur_key;
            }

            let cur_g = g_cost[&cur_key];
            let (face, u, v) = sphere_to_face_uv(cur_dir);
            for (du, dv) in [
                (-1.0, 0.0),
                (1.0, 0.0),
                (0.0, -1.0),
                (0.0, 1.0),
                (-0.75, -0.75),
                (0.75, -0.75),
                (-0.75, 0.75),
                (0.75, 0.75),
            ] {
                let nb_dir = Self::step_tangent(face, u, v, du * step_uv, dv * step_uv);
                let nb_key = Self::dir_to_cell_index(nb_dir, vres);
                if nb_key >= vtotal || nb_key == cur_key {
                    continue;
                }
                let (nb_e, _, _) = self.sample_bicubic_or_smooth(nb_dir);
                let climb = (nb_e - cur_e).max(0.0);
                let drop = (cur_e - nb_e).max(0.0);
                // Deterministic micro-meander so flat plains curve organically rather than running ruler-straight
                let meander = (((nb_key as u64).wrapping_mul(6364136223846793005) >> 48) as f32 / 65535.0)
                    * 0.008;
                let diag = if du.abs() > 0.5 && dv.abs() > 0.5 { 1.06 } else { 1.0 };
                let step_w =
                    ((0.012 + meander) * diag + climb * 45.0 - drop * 0.22).max(0.002);
                let ng = cur_g + step_w;

                if g_cost.get(&nb_key).is_none_or(|&prev| ng < prev) {
                    g_cost.insert(nb_key, ng);
                    parent.insert(nb_key, cur_key);
                    node_dir.insert(nb_key, nb_dir);
                    let f = ng + nb_e.max(0.0) * 0.55;
                    heap.push(Reverse(OrdCell {
                        key: f,
                        idx: nb_key,
                    }));
                }
            }
        }

        let end_key = if reached_outlet { finish_key } else { lowest_key };
        let mut chain = Vec::new();
        let mut cursor = end_key;
        chain.push(node_dir[&cursor]);
        while let Some(&prev) = parent.get(&cursor) {
            chain.push(node_dir[&prev]);
            cursor = prev;
            if chain.len() > 2400 {
                break;
            }
        }
        chain.reverse();
        if let Some(conf_pt) = join_confluence {
            if chain.last().is_none_or(|&last| last.distance(conf_pt) > 1e-4) {
                chain.push(conf_pt);
            }
        }

        if !reached_outlet && lowest_e > 0.05 {
            let basin_dir = node_dir[&end_key];
            let rad = (2.2 / self.macro_res as f64).clamp(0.014, 0.036);
            self.lakes.push(LakeBasin {
                center: basin_dir,
                radius_rad: rad,
                water_level_km: lowest_e + 0.14,
            });
        }

        for &pt in &chain {
            let mi = Self::dir_to_cell_index(pt, self.macro_res);
            self.cells[mi].water_flow = self.cells[mi].water_flow.max(0.7);
        }

        if chain.len() >= 2 {
            let mut ctrl: Vec<DVec3> = chain.iter().step_by(2).copied().collect();
            if ctrl.last().copied() != chain.last().copied() {
                if let Some(&last) = chain.last() {
                    ctrl.push(last);
                }
            }
            let smooth = Self::eval_cubic_bezier_chain(&ctrl, 6);
            let sum: DVec3 = smooth.iter().copied().sum();
            let center = sum.normalize_or_zero();
            let min_dot = smooth
                .iter()
                .map(|p| p.dot(center))
                .fold(1.0_f64, f64::min);
            self.rivers.push(RiverPath {
                points: smooth,
                center,
                cos_bound: min_dot,
                width_km: 8.5,
            });
        }
    }

    fn eval_cubic_bezier_chain(pts: &[DVec3], subdivs_per_seg: usize) -> Vec<DVec3> {
        if pts.len() < 2 {
            return pts.to_vec();
        }
        let n = pts.len();
        let mut out = Vec::with_capacity((n - 1) * subdivs_per_seg + 1);
        for i in 0..(n - 1) {
            let p0 = if i == 0 { pts[0] } else { pts[i - 1] };
            let p1 = pts[i];
            let p2 = pts[i + 1];
            let p3 = if i + 2 >= n { pts[n - 1] } else { pts[i + 2] };
            let c1 = p1 + (p2 - p0) / 6.0;
            let c2 = p2 - (p3 - p1) / 6.0;
            let start_s = if i == 0 { 0 } else { 1 };
            for s in start_s..=subdivs_per_seg {
                let t = s as f64 / subdivs_per_seg as f64;
                let u = 1.0 - t;
                let pt = p1 * (u * u * u)
                    + c1 * (3.0 * u * u * t)
                    + c2 * (3.0 * u * t * t)
                    + p2 * (t * t * t);
                let pn = pt.normalize();
                if out.last().is_none_or(|&prev: &DVec3| prev.distance(pn) > 1e-5) {
                    out.push(pn);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_expected_cell_count_and_ocean_fraction() {
        let cfg = PlanetConfig::default();
        let world = TectonicWorld::generate(cfg, 24);
        assert_eq!(world.heights_km.len(), 6 * 24 * 24);
        let below_sea = world.heights_km.iter().filter(|&&h| h < 0.0).count();
        let frac = below_sea as f64 / world.heights_km.len() as f64;
        assert!((frac - 0.71).abs() < 0.08);
    }

    #[test]
    fn user_paint_modifies_local_elevation() {
        let mut world = TectonicWorld::generate(PlanetConfig::default(), 16);
        let before = world.sample_elev(DVec3::Y);
        let dirty = world.paint_elevation(DVec3::Y, 0.3, 5.0, 1.5);
        assert!(dirty.iter().any(|d| d.is_some()));
        let after = world.sample_elev(DVec3::Y);
        assert!(after > before + 2.5);
    }

    #[test]
    fn river_carving_marks_water_flow() {
        let mut world = TectonicWorld::generate(PlanetConfig::default(), 24);
        world.paint_elevation(DVec3::Y, 0.45, 6.0, 1.5);
        world.carve_river_from_source(DVec3::Y);
        assert!(world.cells.iter().any(|c| c.water_flow > 0.0));
        assert!(!world.rivers.is_empty() || !world.lakes.is_empty());
    }

    #[test]
    fn local_sector_refinement_stores_patch() {
        let mut world = TectonicWorld::generate(PlanetConfig::default(), 24);
        let sid = world.refine_sector_at(DVec3::Z);
        assert!(world.local_sectors.contains_key(&sid));
    }
}
