use crate::noise::fbm_3d;
use crate::sim::TectonicWorld;
use glam::DVec3;
use planetaria_core::{face_uv_to_sphere, CubeFace, PlanetArchetype, TectonicRegime};
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Physically-derived terrestrial and marine biomes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BiomeId {
    TropicalRainforest = 0,
    TropicalSeasonalForest = 1,
    TemperateBroadleafForest = 2,
    BorealTaiga = 3,
    Grassland = 4,
    Savanna = 5,
    MediterraneanScrub = 6,
    Steppe = 7,
    HotDesert = 8,
    ColdDesert = 9,
    Swamp = 10,
    Tundra = 11,
    AlpineRock = 12,
    Glacier = 13,
    WarmOcean = 14,
    TemperateOcean = 15,
    ColdOcean = 16,
    SeaIce = 17,
}

impl BiomeId {
    pub const ALL: [BiomeId; 18] = [
        BiomeId::TropicalRainforest,
        BiomeId::TropicalSeasonalForest,
        BiomeId::TemperateBroadleafForest,
        BiomeId::BorealTaiga,
        BiomeId::Grassland,
        BiomeId::Savanna,
        BiomeId::MediterraneanScrub,
        BiomeId::Steppe,
        BiomeId::HotDesert,
        BiomeId::ColdDesert,
        BiomeId::Swamp,
        BiomeId::Tundra,
        BiomeId::AlpineRock,
        BiomeId::Glacier,
        BiomeId::WarmOcean,
        BiomeId::TemperateOcean,
        BiomeId::ColdOcean,
        BiomeId::SeaIce,
    ];

    pub const LAND_ALL: [BiomeId; 14] = [
        BiomeId::TropicalRainforest,
        BiomeId::TropicalSeasonalForest,
        BiomeId::TemperateBroadleafForest,
        BiomeId::BorealTaiga,
        BiomeId::Grassland,
        BiomeId::Savanna,
        BiomeId::MediterraneanScrub,
        BiomeId::Steppe,
        BiomeId::HotDesert,
        BiomeId::ColdDesert,
        BiomeId::Swamp,
        BiomeId::Tundra,
        BiomeId::AlpineRock,
        BiomeId::Glacier,
    ];

    #[inline]
    pub fn id_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub fn from_u8(v: u8) -> Self {
        Self::ALL.get(v as usize).copied().unwrap_or(BiomeId::Grassland)
    }

    #[inline]
    pub fn is_ocean(self) -> bool {
        matches!(
            self,
            BiomeId::WarmOcean | BiomeId::TemperateOcean | BiomeId::ColdOcean | BiomeId::SeaIce
        )
    }

    #[inline]
    pub fn is_forest(self) -> bool {
        matches!(
            self,
            BiomeId::TropicalRainforest
                | BiomeId::TropicalSeasonalForest
                | BiomeId::TemperateBroadleafForest
                | BiomeId::BorealTaiga
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            BiomeId::TropicalRainforest => "Tropical Rainforest (Jungle)",
            BiomeId::TropicalSeasonalForest => "Tropical Seasonal Forest",
            BiomeId::TemperateBroadleafForest => "Temperate Broadleaf Forest",
            BiomeId::BorealTaiga => "Boreal / Pine Taiga",
            BiomeId::Grassland => "Grassland / Plains",
            BiomeId::Savanna => "Savanna",
            BiomeId::MediterraneanScrub => "Mediterranean Scrub",
            BiomeId::Steppe => "Steppe / Dry Shrubland",
            BiomeId::HotDesert => "Hot / Coastal Desert",
            BiomeId::ColdDesert => "Cold / Rain-Shadow Desert",
            BiomeId::Swamp => "Swamp / Wetland",
            BiomeId::Tundra => "Tundra",
            BiomeId::AlpineRock => "Alpine Rock",
            BiomeId::Glacier => "Glacier / Ice Sheet",
            BiomeId::WarmOcean => "Warm Ocean",
            BiomeId::TemperateOcean => "Temperate Ocean",
            BiomeId::ColdOcean => "Cold Ocean",
            BiomeId::SeaIce => "Polar Sea Ice",
        }
    }

    /// Distinct sRGB color per biome for cartographic readability & palette clarity.
    pub fn color_srgb(self) -> [u8; 3] {
        match self {
            BiomeId::TropicalRainforest => [27, 110, 45],       // Deep jungle green #1B6E2D
            BiomeId::TropicalSeasonalForest => [53, 138, 59],   // Rich emerald #358A3B
            BiomeId::TemperateBroadleafForest => [45, 138, 66], // Medium forest green #2D8A42
            BiomeId::BorealTaiga => [20, 77, 51],               // Deeper pine green #144D33
            BiomeId::Grassland => [143, 209, 79],               // Bright lime green #8FD14F
            BiomeId::Savanna => [181, 201, 76],                 // Warm chartreuse-lime #B5C94C
            BiomeId::MediterraneanScrub => [141, 168, 78],      // Olive-sage #8DA84E
            BiomeId::Steppe => [203, 184, 92],                  // Warm ochre-yellow #CBB85C
            BiomeId::HotDesert => [232, 196, 104],              // Bright desert gold #E8C468
            BiomeId::ColdDesert => [214, 190, 136],             // Pale dune tan #D6BE88
            BiomeId::Swamp => [70, 115, 85],                    // Mossy teal-green #467355
            BiomeId::Tundra => [140, 150, 120],                 // Lichen grey-olive #8C9678
            BiomeId::AlpineRock => [138, 133, 126],             // Slate stone #8A857E
            BiomeId::Glacier => [244, 248, 255],                // Glacial white #F4F8FF
            BiomeId::WarmOcean => [40, 165, 205],               // Warm turquoise-cerulean
            BiomeId::TemperateOcean => [46, 130, 186],          // Balanced ocean blue
            BiomeId::ColdOcean => [50, 96, 140],                // Cold steel-indigo
            BiomeId::SeaIce => [217, 238, 247],                 // Pale sea ice #D9EEF7
        }
    }
}

/// Planetary & orbital climate controls (persisted per planet and editable in Inspector).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClimateParams {
    /// Axial tilt (obliquity) in degrees (`0.0 .. 45.0`, Earth = `23.44`).
    pub axial_tilt_deg: f32,
    /// Relative stellar insolation (`0.5 .. 1.8`, Earth = `1.0`).
    pub solar_flux_rel: f32,
    /// User multiplier on atmospheric greenhouse forcing (`0.3 .. 2.5`, Earth = `1.0`).
    pub greenhouse_rel: f32,
    /// Global moisture / hydrological cycle multiplier (`0.2 .. 2.0`, Earth = `1.0`).
    pub moisture_scale: f32,
    /// Computed tectonic equilibrium CO2 (ppm, driven by volcanic degassing vs silicate weathering).
    pub tectonic_co2_ppm: f32,
    /// Computed Hadley cell poleward edge (degrees latitude, driven by planetary rotation & radius).
    pub hadley_edge_deg: f32,
    /// Diagnostic global mean surface temperature (`°C`).
    pub mean_global_temp_c: f32,
}

impl Default for ClimateParams {
    fn default() -> Self {
        Self {
            axial_tilt_deg: 23.44,
            solar_flux_rel: 1.0,
            greenhouse_rel: 1.0,
            moisture_scale: 1.0,
            tectonic_co2_ppm: 280.0,
            hadley_edge_deg: 30.0,
            mean_global_temp_c: 14.5,
        }
    }
}

impl ClimateParams {
    pub fn for_archetype(archetype: PlanetArchetype) -> Self {
        match archetype {
            PlanetArchetype::IceWorld => Self {
                axial_tilt_deg: 20.0,
                solar_flux_rel: 0.72,
                greenhouse_rel: 0.75,
                moisture_scale: 0.75,
                ..Self::default()
            },
            PlanetArchetype::SubEarth => Self {
                axial_tilt_deg: 25.2,
                solar_flux_rel: 0.88,
                greenhouse_rel: 0.82,
                moisture_scale: 0.35,
                ..Self::default()
            },
            PlanetArchetype::SuperEarth => Self {
                axial_tilt_deg: 21.0,
                solar_flux_rel: 1.02,
                greenhouse_rel: 1.05,
                moisture_scale: 1.1,
                ..Self::default()
            },
            _ => Self::default(),
        }
    }
}

/// Physical climate & biome state per macro cell (`6 * macro_res * macro_res`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ClimateCell {
    pub temp_mean_c: f32,
    pub temp_warm_c: f32,
    pub temp_cold_c: f32,
    pub precip_mm: f32,
    pub aridity_index: f32,
    /// Sea-surface / coastal anomaly in `°C` (`+` warm boundary current, `-` cold upwelling/polar).
    pub ocean_current_c: f32,
    pub wind_east: f32,
    pub wind_north: f32,
    pub biome: BiomeId,
    /// Optional user-painted biome lock (`Some` overrides physical classification).
    pub biome_override: Option<BiomeId>,
    /// User-painted local temperature offset (`°C`).
    pub temp_offset_c: f32,
    /// User-painted local precipitation multiplier (`1.0` = unmodified).
    pub precip_scale: f32,
}

impl Default for ClimateCell {
    fn default() -> Self {
        Self {
            temp_mean_c: 15.0,
            temp_warm_c: 20.0,
            temp_cold_c: 10.0,
            precip_mm: 900.0,
            aridity_index: 1.0,
            ocean_current_c: 0.0,
            wind_east: 0.0,
            wind_north: 0.0,
            biome: BiomeId::Grassland,
            biome_override: None,
            temp_offset_c: 0.0,
            precip_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClimateField {
    pub res: usize,
    pub params: ClimateParams,
    pub cells: Vec<ClimateCell>,
}

impl ClimateField {
    pub fn empty(res: usize, archetype: PlanetArchetype) -> Self {
        let total = 6 * res * res;
        Self {
            res,
            params: ClimateParams::for_archetype(archetype),
            cells: vec![ClimateCell::default(); total],
        }
    }
}

#[inline]
fn ramp_up(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn ramp_down(e0_high: f32, e1_low: f32, x: f32) -> f32 {
    1.0 - ramp_up(e1_low, e0_high, x)
}

/// Daily-average top-of-atmosphere solar insolation (W/m^2) at latitude `lat_rad` and solar declination `decl_rad`.
#[inline]
fn daily_insolation(lat_rad: f64, decl_rad: f64, s0: f64) -> f64 {
    let cos_h0 = (-lat_rad.tan() * decl_rad.tan()).clamp(-1.0, 1.0);
    let h0 = cos_h0.acos();
    (s0 / PI) * (h0 * lat_rad.sin() * decl_rad.sin() + lat_rad.cos() * decl_rad.cos() * h0.sin())
}

/// Computes `(annual_mean, warmest_season, coldest_season)` insolation (W/m^2) at `lat_rad`.
fn seasonal_insolation(lat_rad: f64, tilt_rad: f64, solar_flux_rel: f64) -> (f32, f32, f32) {
    let s0 = 1361.0 * solar_flux_rel.clamp(0.3, 2.5);
    let mut sum = 0.0;
    let steps = 8;
    for k in 0..steps {
        let orb = (k as f64 / steps as f64) * TAU;
        let decl = (tilt_rad.sin() * orb.sin()).asin();
        sum += daily_insolation(lat_rad, decl, s0);
    }
    let ann = (sum / steps as f64) as f32;
    let summer_decl = if lat_rad >= 0.0 { tilt_rad } else { -tilt_rad };
    let winter_decl = -summer_decl;
    let warm = daily_insolation(lat_rad, summer_decl, s0) as f32;
    let cold = daily_insolation(lat_rad, winter_decl, s0) as f32;
    (ann, warm, cold)
}

/// Saturation vapor pressure (hPa) via Magnus–Tetens Clausius–Clapeyron approximation.
#[inline]
fn saturation_vapor_hpa(temp_c: f32) -> f32 {
    let tc = temp_c.clamp(-45.0, 50.0);
    6.112 * ((17.67 * tc) / (tc + 243.5)).exp()
}

/// Classifies a single cell into its physical `BiomeId` from local climate + topography + hydrology.
#[allow(clippy::too_many_arguments)]
pub fn classify_biome(
    elev_km: f32,
    temp_mean_c: f32,
    temp_warm_c: f32,
    temp_cold_c: f32,
    precip_mm: f32,
    aridity_index: f32,
    ocean_current_c: f32,
    summer_dry: f32,
    slope: f32,
    water_flow: f32,
) -> BiomeId {
    if elev_km <= 0.0 {
        let sst = temp_mean_c;
        if (sst < -4.5 && temp_cold_c < -11.5) || sst < -6.2 {
            return BiomeId::SeaIce;
        }
        if sst >= 21.0 || (sst >= 14.5 && ocean_current_c >= 2.0) {
            return BiomeId::WarmOcean;
        }
        if sst < 7.0 || (sst < 14.0 && ocean_current_c <= -2.0) {
            return BiomeId::ColdOcean;
        }
        return BiomeId::TemperateOcean;
    }

    // Permanent glacial ice sheets & snowcaps
    if temp_warm_c < 0.5 || (temp_mean_c < -9.5 && precip_mm > 120.0) || temp_mean_c < -15.0 {
        return BiomeId::Glacier;
    }

    // Alpine rock above treeline or on steep rocky mountain faces
    if (elev_km > 2.8 && temp_warm_c < 8.5)
        || (elev_km > 1.8 && slope > 0.14 && temp_mean_c < 6.0)
        || (slope > 0.22 && elev_km > 1.3)
    {
        return BiomeId::AlpineRock;
    }

    // Polar & alpine tundra (warmest month < 10°C Koppen treeline criterion)
    if temp_warm_c < 10.0 || temp_mean_c < -3.5 {
        return BiomeId::Tundra;
    }

    // Wetlands / Swamps: flat lowlands with heavy river flow or waterlogged floodplains
    let is_flat = slope < 0.045 && elev_km < 0.45;
    if is_flat
        && ((water_flow >= 0.42 && aridity_index >= 0.55)
            || (water_flow >= 0.22 && aridity_index >= 1.75 && elev_km < 0.16 && temp_mean_c > 4.0))
    {
        return BiomeId::Swamp;
    }

    // Hyper-arid & arid deserts (AI < 0.24)
    if aridity_index < 0.24 || precip_mm < 210.0 {
        return if temp_mean_c >= 12.0 {
            BiomeId::HotDesert
        } else {
            BiomeId::ColdDesert
        };
    }

    // Semi-arid steppes & savannas
    if aridity_index < 0.48 {
        return if temp_mean_c >= 19.0 && temp_cold_c >= 10.0 {
            BiomeId::Savanna
        } else {
            BiomeId::Steppe
        };
    }

    // Mediterranean dry-summer chaparral/scrub
    if summer_dry > 0.42 && (11.0..=22.0).contains(&temp_mean_c) && aridity_index < 1.10 {
        return BiomeId::MediterraneanScrub;
    }

    // Forest vs grassland threshold (Holdridge humidity province AI >= 0.92)
    if aridity_index < 0.88 {
        if temp_mean_c >= 19.5 && temp_cold_c >= 12.0 {
            return BiomeId::Savanna;
        }
        return BiomeId::Grassland;
    }

    // Forested biomes split by temperature regime & seasonality
    if temp_mean_c >= 20.5 && temp_cold_c >= 15.0 {
        if precip_mm >= 1750.0 && aridity_index >= 1.35 && summer_dry < 0.25 {
            BiomeId::TropicalRainforest
        } else {
            BiomeId::TropicalSeasonalForest
        }
    } else if temp_mean_c >= 4.5 && temp_warm_c >= 14.5 {
        BiomeId::TemperateBroadleafForest
    } else {
        BiomeId::BorealTaiga
    }
}

pub struct ClimateEngine;

impl ClimateEngine {
    /// Runs the full coupled physical climate simulation on `world` while preserving user cell overrides.
    pub fn simulate(
        world: &TectonicWorld,
        base_params: &ClimateParams,
        prev_cells: Option<&[ClimateCell]>,
    ) -> ClimateField {
        let res = world.macro_res.max(16);
        let total = 6 * res * res;

        let mut cells = if let Some(prev) = prev_cells {
            if prev.len() == total {
                prev.to_vec()
            } else {
                vec![ClimateCell::default(); total]
            }
        } else {
            vec![ClimateCell::default(); total]
        };

        if world.differentiation.tectonic_regime == TectonicRegime::FluidEnvelope {
            let mut params = base_params.clone();
            params.mean_global_temp_c = -120.0;
            return ClimateField { res, params, cells };
        }

        let radius_km = world.config.radius_km.max(1000.0);
        let rot_hours = world.config.rotation_hours.clamp(6.0, 240.0);
        let gravity = world.differentiation.surface_gravity_ms2.clamp(2.0, 30.0);

        // Held-Hou / Kaspi-Showman planetary rotation scaling for Hadley cell edge (degrees)
        let hadley_edge_deg = (30.0
            * (rot_hours / 24.0).powf(0.38)
            * (6371.0 / radius_km).powf(0.22)
            * (9.81 / gravity).powf(0.12))
        .clamp(16.0, 72.0) as f32;
        let polar_edge_deg = (hadley_edge_deg + 32.0).min(82.0);

        // Build spherical cell directions, high-res sampled elevations, and tectonic metrics
        let mut dirs = Vec::with_capacity(total);
        let mut elevs = Vec::with_capacity(total);
        let mut slopes = Vec::with_capacity(total);
        let mut water_flows = Vec::with_capacity(total);

        let mut land_count = 0usize;
        let mut active_bnd_count = 0usize;
        let mut orogen_sum = 0.0f64;

        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..res {
                let v = (y as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                for x in 0..res {
                    let u = (x as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let idx = f_idx * res * res + y * res + x;
                    let e = world.sample_elev(dir);
                    let tc = &world.cells[idx.min(world.cells.len() - 1)];
                    dirs.push(dir);
                    elevs.push(e);
                    water_flows.push(tc.water_flow);
                    let stress_pos = tc.stress.max(0.0);
                    if e > 0.0 {
                        land_count += 1;
                        orogen_sum += (e.max(0.0) as f64 / 4.0).min(1.5) * (0.4 + stress_pos as f64);
                    }
                    if !matches!(tc.boundary, crate::sim::BoundaryKind::Interior) {
                        active_bnd_count += 1;
                    }
                }
            }
        }

        let step_rad = 2.0 / res as f64;
        let cell_km = (step_rad * radius_km) as f32;
        for &dir in &dirs {
            let ref_up = if dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
            let east = ref_up.cross(dir).normalize_or_zero();
            let north = dir.cross(east).normalize_or_zero();
            let e_e = elevs[TectonicWorld::dir_to_cell_index((dir + east * step_rad).normalize(), res)].max(0.0);
            let e_w = elevs[TectonicWorld::dir_to_cell_index((dir - east * step_rad).normalize(), res)].max(0.0);
            let e_n = elevs[TectonicWorld::dir_to_cell_index((dir + north * step_rad).normalize(), res)].max(0.0);
            let e_s = elevs[TectonicWorld::dir_to_cell_index((dir - north * step_rad).normalize(), res)].max(0.0);
            let gx = (e_e - e_w) / (2.0 * cell_km.max(1.0));
            let gy = (e_n - e_s) / (2.0 * cell_km.max(1.0));
            slopes.push((gx * gx + gy * gy).sqrt());
        }

        // Tectonic BLAG + Raymo-Ruddiman CO2 thermostat
        let land_frac = (land_count as f64 / total as f64).max(0.05);
        let bnd_frac = active_bnd_count as f64 / total as f64;
        let mean_oro = orogen_sum / land_count.max(1) as f64;
        let v_degas = world.config.internal_heat_norm.clamp(0.2, 3.0) * (0.62 + 0.38 * (bnd_frac * 6.0).min(2.0));
        let w_sink = (land_frac / 0.29).powf(0.65) * (0.55 + 0.85 * mean_oro);
        let co2_rel = (v_degas / w_sink.max(0.28)).clamp(0.35, 5.5);
        let tectonic_co2_ppm = (280.0 * co2_rel) as f32;

        // Effective greenhouse radiative forcing (Myhre et al. 1998: 5.35 * ln(CO2/CO2_0))
        let total_gh_rel = (co2_rel * base_params.greenhouse_rel.clamp(0.25, 3.0) as f64).clamp(0.25, 8.0);
        let delta_gh = (5.35 * total_gh_rel.ln()) as f32;

        // 1. Geodesic distance from ocean (km) for continental interiority / thermal swing
        let coast_km = compute_ocean_distance_km(&dirs, &elevs, res, radius_km as f32);

        // 2. Ocean Gyre Solver on a 240 x 120 lat/lon grid (handles circumpolar gateways, boundary currents & polar land asymmetry)
        let gyre = solve_ocean_gyres(
            &dirs,
            &elevs,
            res,
            radius_km as f32,
            hadley_edge_deg,
            polar_edge_deg,
        );
        let ocean_anom = gyre.ocean_anom;
        let summer_dry = gyre.summer_dry;
        let circumpolar_ice_isolation = gyre.circumpolar_ice_isolation;
        let polar_land_frac = gyre.polar_land_frac;

        // 3. Coupled 2D Spherical Budyko-Sellers Energy Balance Model (EBM) on grid-independent 24x24x6 cube
        let tilt_rad = (base_params.axial_tilt_deg.clamp(0.0, 45.0) as f64).to_radians();
        let solar_rel = base_params.solar_flux_rel.clamp(0.4, 2.0) as f64;
        let mut insol_warm = vec![0.0f32; total];
        let mut insol_cold = vec![0.0f32; total];
        for i in 0..total {
            let lat_rad = dirs[i].y.clamp(-1.0, 1.0).asin();
            let (_qa, qw, qc) = seasonal_insolation(lat_rad, tilt_rad, solar_rel);
            insol_warm[i] = qw;
            insol_cold[i] = qc;
        }

        let ebm_res = 24usize;
        let ebm_total = 6 * ebm_res * ebm_res;
        let mut ebm_dirs = Vec::with_capacity(ebm_total);
        let mut ebm_insol = Vec::with_capacity(ebm_total);
        let mut ebm_elev = Vec::with_capacity(ebm_total);
        let mut t_ebm = Vec::with_capacity(ebm_total);
        let mut ebm_albedo = vec![0.30f32; ebm_total];

        for face in CubeFace::ALL {
            for y in 0..ebm_res {
                let v = (y as f64 + 0.5) / ebm_res as f64 * 2.0 - 1.0;
                for x in 0..ebm_res {
                    let u = (x as f64 + 0.5) / ebm_res as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let lat_rad = dir.y.clamp(-1.0, 1.0).asin();
                    let (qa, _, _) = seasonal_insolation(lat_rad, tilt_rad, solar_rel);
                    let fi = TectonicWorld::dir_to_cell_index(dir, res);
                    let s = lat_rad.sin() as f32;
                    ebm_dirs.push(dir);
                    ebm_insol.push(qa);
                    ebm_elev.push(elevs[fi]);
                    t_ebm.push(27.5 - 39.0 * s * s + delta_gh * 0.45);
                }
            }
        }

        let ebm_nbrs = TectonicWorld::build_neighbor_table(&ebm_dirs, ebm_res);
        let a_rad = 203.3_f32;
        let b_rad = 2.09_f32;
        // Physical spherical heat diffusion D_sph = 0.62 W/m^2/K -> k_diff = 1.0 * ebm_res^2
        let k_base = (ebm_res * ebm_res) as f32;

        for _outer in 0..16 {
            for i in 0..ebm_total {
                let t_eff = t_ebm[i] - if ebm_elev[i] > 0.0 { ebm_elev[i] * 6.5 } else { 0.0 };
                // TOA planetary albedo: open polar ocean retains deep liquid heat down to ~ -4.5 C before multiyear ice forms
                ebm_albedo[i] = if ebm_elev[i] <= 0.0 {
                    if t_eff < -8.0 {
                        0.58
                    } else if t_eff < -4.2 {
                        0.42
                    } else {
                        0.26
                    }
                } else if t_eff < -2.5 {
                    0.62
                } else {
                    0.33
                };
            }

            // Unconditionally stable implicit-center SOR sweeps across the coarse sphere
            for _inner in 0..16 {
                for i in 0..ebm_total {
                    let lat_rad = ebm_dirs[i].y.clamp(-1.0, 1.0).asin();
                    let lat_deg = lat_rad.to_degrees() as f32;
                    let (hemi_iso, hemi_land) = if lat_deg >= 0.0 {
                        (circumpolar_ice_isolation.0, polar_land_frac.0)
                    } else {
                        (circumpolar_ice_isolation.1, polar_land_frac.1)
                    };
                    // Open polar ocean receives extra meridional ocean heat transport (Earth Arctic vs Antarctica)
                    let polar_w = ramp_up(60.0, 86.0, lat_deg.abs());
                    let open_ocean_bonus = if ebm_elev[i] <= 0.0 && hemi_land < 0.20 && hemi_iso < 0.5 {
                        11.0 * (1.0 - hemi_land / 0.20) * polar_w
                    } else if hemi_land > 0.28 {
                        -8.0 * ((hemi_land - 0.28) / 0.72).min(1.0) * polar_w
                    } else {
                        0.0
                    };
                    let iso_damp = if lat_rad.abs() > 0.95 {
                        1.0 - 0.35 * hemi_iso
                    } else {
                        1.0
                    };
                    let k_diff = k_base * iso_damp;
                    let avg_nbr = 0.25
                        * (t_ebm[ebm_nbrs[i][0]]
                            + t_ebm[ebm_nbrs[i][1]]
                            + t_ebm[ebm_nbrs[i][2]]
                            + t_ebm[ebm_nbrs[i][3]]);
                    let absorbed = ebm_insol[i] * (1.0 - ebm_albedo[i]);
                    let t_target =
                        (absorbed - a_rad + delta_gh + open_ocean_bonus + k_diff * avg_nbr)
                            / (b_rad + k_diff);
                    t_ebm[i] = (t_ebm[i] + 1.45 * (t_target - t_ebm[i])).clamp(-95.0, 75.0);
                }
            }
        }

        let mut t_sea_c = Vec::with_capacity(total);
        for &dir in &dirs {
            t_sea_c.push(TectonicWorld::catmull_sample_field(&t_ebm, ebm_res, dir));
        }

        let seed_noise = world.config.seed;

        // Apply elevation lapse rate, ocean current thermal anomalies, regional thermal variation, & seasonal swing
        let mut temp_mean = vec![0.0f32; total];
        let mut temp_warm = vec![0.0f32; total];
        let mut temp_cold = vec![0.0f32; total];

        for i in 0..total {
            let e = elevs[i];
            let dir = dirs[i];
            let lat_deg = dir.y.clamp(-1.0, 1.0).asin().to_degrees() as f32;
            let abs_lat = lat_deg.abs();
            let is_land = e > 0.0;

            let lapse = if is_land { e * 6.5 } else { 0.0 };
            let interior_cool = if is_land {
                ramp_up(150.0, 1500.0, coast_km[i]) * ramp_up(28.0, 62.0, abs_lat) * 2.8
            } else {
                0.0
            };
            let current_t = if is_land {
                ocean_anom[i] * 5.2 * (-coast_km[i] / 520.0).exp()
            } else {
                ocean_anom[i] * 6.8
            };
            // Regional synoptic & topographic microclimate variability breaks horizontal isotherms
            let reg_temp_n = 2.4 * fbm_3d(dir * 2.8, seed_noise + 787, 3) as f32;

            let tm = t_sea_c[i] - lapse - interior_cool + current_t + reg_temp_n + cells[i].temp_offset_c;
            temp_mean[i] = tm;

            // Seasonal swing driven by orbital insolation ratio & continentality (ocean thermal inertia vs land)
            let flux_swing = ((insol_warm[i] - insol_cold[i]) / 450.0).clamp(0.0, 1.8);
            let cont_factor = if is_land {
                0.55 + 1.05 * ramp_up(50.0, 1400.0, coast_km[i])
            } else {
                0.32
            };
            let half_swing = (3.5 + 13.5 * flux_swing * cont_factor).clamp(1.5, 32.0);
            temp_warm[i] = tm + half_swing;
            temp_cold[i] = tm - half_swing;
        }

        // 4. Surface Winds (Rotation-scaled Trades / Westerlies / Polar Easterlies + Rossby Waves + Monsoons)
        let mut wind_east = vec![0.0f32; total];
        let mut wind_north = vec![0.0f32; total];

        for i in 0..total {
            let dir = dirs[i];
            let lat_deg = dir.y.clamp(-1.0, 1.0).asin().to_degrees() as f32;
            let abs_lat = lat_deg.abs();
            let hemi = if lat_deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };

            let (mut ue, mut un) = if abs_lat < hadley_edge_deg {
                // Trade winds: blow westward and toward the equator
                (-0.88_f32, -0.45_f32 * hemi * ramp_up(2.0, 15.0, abs_lat))
            } else if abs_lat < polar_edge_deg {
                // Ferrel westerlies: blow eastward and poleward
                (0.88_f32, 0.36_f32 * hemi)
            } else {
                // Polar easterlies: blow westward and equatorward
                (-0.78_f32, -0.35_f32 * hemi)
            };

            // Planetary Rossby wave meandering breaks straight zonal moisture belts
            let lon = dir.z.atan2(dir.x) as f32;
            let wave_phase = (seed_noise % 360) as f32 * 0.01745;
            let rossby = 0.42 * (lon * 3.0 + wave_phase).sin()
                + 0.25 * (lon * 4.0 - wave_phase * 0.7 + dir.y as f32 * 2.2).cos();
            un += rossby * (0.55 + 0.45 * ramp_up(15.0, 50.0, abs_lat));

            // Monsoon onshore deflection near heated subtropical/temperate continental interiors
            if elevs[i] > 0.0 && abs_lat > 6.0 && abs_lat < 48.0 && coast_km[i] < 1350.0 {
                let ref_up = if dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
                let east_v = ref_up.cross(dir).normalize_or_zero();
                let north_v = dir.cross(east_v).normalize_or_zero();
                let ci_e = TectonicWorld::dir_to_cell_index((dir + east_v * step_rad).normalize(), res);
                let ci_w = TectonicWorld::dir_to_cell_index((dir - east_v * step_rad).normalize(), res);
                let ci_n = TectonicWorld::dir_to_cell_index((dir + north_v * step_rad).normalize(), res);
                let ci_s = TectonicWorld::dir_to_cell_index((dir - north_v * step_rad).normalize(), res);
                let in_e = coast_km[ci_e] - coast_km[ci_w];
                let in_n = coast_km[ci_n] - coast_km[ci_s];
                let in_len = (in_e * in_e + in_n * in_n).sqrt().max(1e-3);
                let monsoon_w = 0.42 * ramp_up(12.0, 30.0, temp_warm[i]);
                ue += (in_e / in_len) * monsoon_w;
                un += (in_n / in_len) * monsoon_w;
            }

            let mag = (ue * ue + un * un).sqrt().max(1e-4);
            wind_east[i] = ue / mag;
            wind_north[i] = un / mag;
        }

        // 5. Spherical Upwind Moisture Advection, Clausius-Clapeyron Evaporation & Orographic Rain Shadows
        let mut moisture = vec![0.45f32; total];
        let mut lifted = vec![0.0f32; total];
        let mut raw_precip = vec![0.0f32; total];

        for i in 0..total {
            if elevs[i] <= 0.0 {
                let sst = temp_mean[i];
                let cc = (saturation_vapor_hpa(sst) / 24.0).clamp(0.18, 1.65);
                let cur_mod = (1.0 + 0.55 * ocean_anom[i]).clamp(0.28, 1.55);
                moisture[i] = (0.55 * cc * cur_mod).clamp(0.15, 1.45);
            } else {
                lifted[i] = elevs[i];
            }
        }

        for _sweep in 0..22 {
            let prev_m = moisture.clone();
            let prev_l = lifted.clone();

            for i in 0..total {
                let dir = dirs[i];
                let ref_up = if dir.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
                let east = ref_up.cross(dir).normalize_or_zero();
                let north = dir.cross(east).normalize_or_zero();
                let wind_vec = east * wind_east[i] as f64 + north * wind_north[i] as f64;
                let up_dir = (dir - wind_vec * step_rad).normalize();
                let up_i = TectonicWorld::dir_to_cell_index(up_dir, res);

                let m_up = prev_m[up_i];
                let l_up = prev_l[up_i];
                let e = elevs[i];

                if e <= 0.0 {
                    // Air over ocean recharges toward Clausius-Clapeyron ocean saturation
                    let sst = temp_mean[i];
                    let cc = (saturation_vapor_hpa(sst) / 24.0).clamp(0.20, 1.65);
                    let cur_mod = (1.0 + 0.55 * ocean_anom[i]).clamp(0.28, 1.55);
                    let target_m = (0.72 * cc * cur_mod).clamp(0.18, 1.45);
                    let evap_rate = (0.14 + 0.20 * ramp_up(-5.0, 28.0, sst)) * cur_mod;
                    moisture[i] = m_up + (target_m - m_up) * (evap_rate * (cell_km / 110.0)).clamp(0.05, 0.75);
                    lifted[i] = 0.0;
                    raw_precip[i] = moisture[i];
                } else {
                    // Air climbing over mountain barriers drops intense windward orographic rain & leaves dry leeward shadow
                    let rise_km = (e - l_up).max(0.0);
                    let new_lifted = e.max(l_up - 0.004 * cell_km);
                    lifted[i] = new_lifted;

                    let oro_frac = (rise_km * 0.48 * (-e / 4.5).exp()).clamp(0.0, 0.65);
                    let base_frac = (0.045 * (cell_km / 110.0)).clamp(0.015, 0.14);
                    let rain_out = m_up * (base_frac + oro_frac);

                    raw_precip[i] = m_up * 0.45 + rain_out * 4.8;
                    // Forest/land evapotranspiration recycles a fraction of moisture inland
                    let recycle = 0.025 * ramp_up(0.0, 22.0, temp_mean[i]);
                    moisture[i] = (m_up - rain_out + recycle * (0.45 - m_up).max(0.0)).clamp(0.02, 1.45);
                }
            }
        }

        // Combine advected moisture with Rossby-perturbed Hadley/Ferrel convergence & warm/cold current asymmetry
        let moist_scale = base_params.moisture_scale.clamp(0.1, 2.5);
        let sea_mask: Vec<f32> = elevs.iter().map(|&e| if e <= 0.0 { 1.0 } else { 0.0 }).collect();
        let cur_blur = TectonicWorld::diffuse_scalar_field(&ocean_anom, &dirs, res, 0.55);
        let sea_blur = TectonicWorld::diffuse_scalar_field(&sea_mask, &dirs, res, 0.55);

        let mut precip_mm = vec![0.0f32; total];
        let mut aridity_index = vec![1.0f32; total];
        let mut global_t_sum = 0.0f64;

        for i in 0..total {
            let dir = dirs[i];
            let lat_deg = dir.y.clamp(-1.0, 1.0).asin().to_degrees() as f32;
            // Broad planetary Rossby & continent wave perturbation eliminates straight zonal climate bands
            let lat_jitter = lat_deg
                + 15.0 * fbm_3d(dir * 1.5, seed_noise + 809, 3) as f32
                + 6.0 * fbm_3d(dir * 3.4, seed_noise + 811, 2) as f32;
            let a = lat_jitter.abs();

            let local_cur = if elevs[i] <= 0.0 {
                ocean_anom[i]
            } else if sea_blur[i] > 0.01 {
                (cur_blur[i] / sea_blur[i]) * (-coast_km[i] / 1200.0).exp()
            } else {
                0.0
            };

            // ITCZ & storm tracks with regional eddy variance
            let itcz = (-((lat_jitter / 12.5).powi(2))).exp() * 0.92;
            let storm_lat = (polar_edge_deg - 11.0).max(hadley_edge_deg + 10.0);
            let storms = (-(((a - storm_lat) / 14.5).powi(2))).exp() * 0.65;

            // Subtropical desert drying concentrates on western coasts (cold currents), interiors & rain shadows;
            // warm eastern continental margins suppress subtropical drought!
            let sub_high_lat = (hadley_edge_deg - 4.0).max(14.0);
            let west_interior_bias = (0.35
                + 0.45 * ramp_up(250.0, 1100.0, coast_km[i])
                + 0.65 * summer_dry[i]
                + 0.75 * (-local_cur).max(0.0)
                - 0.85 * local_cur.max(0.0))
            .clamp(0.08, 1.35);
            let sub_dry = 0.56 * west_interior_bias * (-(((a - sub_high_lat) / 9.5).powi(2))).exp();
            let polar_dry = 0.30 * ramp_up(66.0, 88.0, a);

            let dyn_factor = (0.52 + itcz + storms - sub_dry - polar_dry).max(0.06);
            let cur_rain_mod = if elevs[i] > 0.0 {
                (1.0 + 0.82 * local_cur).clamp(0.26, 1.65)
            } else {
                1.0
            };
            // Multi-scale ecological & microclimate patchiness
            let var_n = (1.0
                + 0.34 * fbm_3d(dir * 2.6, seed_noise + 823, 3) as f32
                + 0.16 * fbm_3d(dir * 6.5, seed_noise + 829, 2) as f32)
            .clamp(0.45, 1.65);

            // Convert dimensionless moisture-convergence product to realistic mm/yr (desert ~40, temperate ~900, jungle ~2600+)
            let p_mm = (raw_precip[i] * dyn_factor * cur_rain_mod * var_n * moist_scale * 1350.0 * cells[i].precip_scale)
                .clamp(15.0, 4800.0);
            precip_mm[i] = p_mm;

            // Holdridge Biotemperature & Potential Evapotranspiration (PET)
            let t_bio = 0.25
                * (temp_warm[i].clamp(0.0, 30.0)
                    + 2.0 * temp_mean[i].clamp(0.0, 30.0)
                    + temp_cold[i].clamp(0.0, 30.0));
            let pet_mm = (58.93 * t_bio).max(120.0);
            aridity_index[i] = (p_mm / pet_mm).clamp(0.02, 8.0);

            global_t_sum += temp_mean[i] as f64;
        }

        // Write updated climate cells & classify biomes (preserving user biome_override)
        for i in 0..total {
            let c = &mut cells[i];
            c.temp_mean_c = temp_mean[i];
            c.temp_warm_c = temp_warm[i];
            c.temp_cold_c = temp_cold[i];
            c.precip_mm = precip_mm[i];
            c.aridity_index = aridity_index[i];
            c.ocean_current_c = ocean_anom[i] * 6.8;
            c.wind_east = wind_east[i];
            c.wind_north = wind_north[i];

            let phys_biome = classify_biome(
                elevs[i],
                c.temp_mean_c,
                c.temp_warm_c,
                c.temp_cold_c,
                c.precip_mm,
                c.aridity_index,
                c.ocean_current_c,
                summer_dry[i],
                slopes[i],
                water_flows[i],
            );
            c.biome = match c.biome_override {
                Some(ov) if ov.is_ocean() == (elevs[i] <= 0.0) => ov,
                _ => phys_biome,
            };
        }

        let mut params = base_params.clone();
        params.tectonic_co2_ppm = tectonic_co2_ppm;
        params.hadley_edge_deg = hadley_edge_deg;
        params.mean_global_temp_c = (global_t_sum / total as f64) as f32;

        ClimateField { res, params, cells }
    }
}

/// Multi-source geodesic distance from the nearest ocean cell (`elev <= 0.0`) in km.
fn compute_ocean_distance_km(dirs: &[DVec3], elevs: &[f32], res: usize, radius_km: f32) -> Vec<f32> {
    let n = dirs.len();
    let nbrs8 = TectonicWorld::build_neighbor_table_8(dirs, res);
    let mut dist = vec![4000.0f32; n];
    let mut queue = std::collections::VecDeque::with_capacity(n / 8);

    for i in 0..n {
        if elevs[i] <= 0.0 {
            dist[i] = 0.0;
            queue.push_back(i);
        }
    }

    while let Some(cur) = queue.pop_front() {
        let cd = dist[cur];
        if cd >= 3500.0 {
            continue;
        }
        let d_cur = dirs[cur];
        for &nb in &nbrs8[cur] {
            let nd = cd + (d_cur.distance(dirs[nb]) as f32) * radius_km;
            if nd < dist[nb] && nd <= 3500.0 {
                dist[nb] = nd;
                queue.push_back(nb);
            }
        }
    }
    dist
}

struct OceanGyreSolution {
    ocean_anom: Vec<f32>,
    summer_dry: Vec<f32>,
    circumpolar_ice_isolation: (f32, f32),
    polar_land_frac: (f32, f32),
}

/// Solves wind-driven ocean gyres (warm western boundary currents, cold eastern boundary currents + upwelling,
/// Mediterranean summer dryness, and open polar circumpolar gateways) on an auxiliary spherical lat/lon grid.
fn solve_ocean_gyres(
    dirs: &[DVec3],
    elevs: &[f32],
    res: usize,
    radius_km: f32,
    hadley_edge_deg: f32,
    polar_edge_deg: f32,
) -> OceanGyreSolution {
    let w = 240usize;
    let h = 120usize;
    let mut is_land = vec![false; w * h];
    let mut polar_land_n = 0usize;
    let mut polar_tot_n = 0usize;
    let mut polar_land_s = 0usize;
    let mut polar_tot_s = 0usize;

    for j in 0..h {
        let lat = FRAC_PI_2 - ((j as f64 + 0.5) / h as f64) * PI;
        let cl = lat.cos();
        let sl = lat.sin();
        let lat_deg = lat.to_degrees();
        for i in 0..w {
            let lon = PI - ((i as f64 + 0.5) / w as f64) * TAU;
            let d = DVec3::new(cl * lon.cos(), sl, cl * lon.sin()).normalize();
            let idx = TectonicWorld::dir_to_cell_index(d, res);
            let land = elevs[idx] > 0.0;
            is_land[j * w + i] = land;
            if lat_deg >= 68.0 {
                polar_tot_n += 1;
                if land {
                    polar_land_n += 1;
                }
            } else if lat_deg <= -68.0 {
                polar_tot_s += 1;
                if land {
                    polar_land_s += 1;
                }
            }
        }
    }

    let mut cur_grid = vec![0.0f32; w * h];
    let mut dry_grid = vec![0.0f32; w * h];
    let mut to_land_w = vec![f32::INFINITY; w];
    let mut to_land_e = vec![f32::INFINITY; w];
    let mut to_sea_w = vec![f32::INFINITY; w];
    let mut to_sea_e = vec![f32::INFINITY; w];

    let mut open_north_band = false;
    let mut open_south_band = false;

    for j in 0..h {
        let lat_rad = FRAC_PI_2 - ((j as f64 + 0.5) / h as f64) * PI;
        let lat_deg = lat_rad.to_degrees() as f32;
        let abs_lat = lat_deg.abs();
        let dx_km = ((TAU / w as f64) * radius_km as f64 * lat_rad.cos().abs()).max(5.0) as f32;

        // Check if this latitude band forms an unobstructed circumpolar ocean gateway
        let row_all_sea = (0..w).all(|i| !is_land[j * w + i]);
        if row_all_sea && (48.0..=68.0).contains(&abs_lat) {
            if lat_deg > 0.0 {
                open_north_band = true;
            } else {
                open_south_band = true;
            }
        }

        // Two-pass wrapping sweep along longitude
        let mut d_lw = f32::INFINITY;
        let mut d_sw = f32::INFINITY;
        for step in 0..(w * 2) {
            let i = step % w;
            let land = is_land[j * w + i];
            to_land_w[i] = d_lw;
            to_sea_w[i] = d_sw;
            d_lw = if land { 0.0 } else { d_lw + dx_km };
            d_sw = if !land { 0.0 } else { d_sw + dx_km };
        }
        let mut d_le = f32::INFINITY;
        let mut d_se = f32::INFINITY;
        for step in 0..(w * 2) {
            let i = w - 1 - (step % w);
            let land = is_land[j * w + i];
            to_land_e[i] = d_le;
            to_sea_e[i] = d_se;
            d_le = if land { 0.0 } else { d_le + dx_km };
            d_se = if !land { 0.0 } else { d_se + dx_km };
        }

        // Subtropical gyre (+: warm western boundary / cold eastern boundary) vs Subpolar gyre (-)
        let gyre_s = ramp_up(5.0, 15.0, abs_lat) * ramp_down(hadley_edge_deg + 19.0, hadley_edge_deg + 5.0, abs_lat)
            - 0.78 * ramp_up(hadley_edge_deg + 12.0, hadley_edge_deg + 24.0, abs_lat) * ramp_down(polar_edge_deg + 14.0, polar_edge_deg - 2.0, abs_lat);

        let med_band = ramp_up(hadley_edge_deg - 4.0, hadley_edge_deg + 3.0, abs_lat)
            * ramp_down(hadley_edge_deg + 17.0, hadley_edge_deg + 8.0, abs_lat);

        for i in 0..w {
            let k = j * w + i;
            if !is_land[k] {
                let west_w = if to_land_w[i].is_finite() {
                    (-to_land_w[i] / 1850.0).exp()
                } else {
                    0.0
                };
                let east_w = if to_land_e[i].is_finite() {
                    (-to_land_e[i] / 1450.0).exp()
                } else {
                    0.0
                };
                // Equatorial warm pool & broad subtropical boundary plumes
                let eq_warm = (-((abs_lat / 11.0).powi(2))).exp() * 0.42 * (0.4 + 0.6 * west_w);
                cur_grid[k] = (gyre_s * (1.05 * west_w - 1.05 * east_w) + eq_warm).clamp(-1.0, 1.0);
            } else {
                // Continental asymmetry: western coasts & interiors are summer-dry, eastern coasts stay wet
                let west_bias = if to_sea_w[i].is_finite() && to_sea_e[i].is_finite() {
                    let tot = (to_sea_w[i] + to_sea_e[i]).max(1.0);
                    (to_sea_e[i] / tot).clamp(0.0, 1.0)
                } else if to_sea_w[i].is_finite() {
                    1.0
                } else {
                    0.3
                };
                let sea_w = if to_sea_w[i].is_finite() {
                    (-to_sea_w[i] / 900.0).exp()
                } else {
                    0.25
                };
                dry_grid[k] = med_band * sea_w * (0.25 + 0.75 * west_bias);
            }
        }
    }

    // Project back onto cubed sphere cells smoothly
    let total = dirs.len();
    let mut ocean_anom = vec![0.0f32; total];
    let mut summer_dry = vec![0.0f32; total];

    let sample_grid = |grid: &[f32], dir: DVec3| -> f32 {
        let lat = dir.y.clamp(-1.0, 1.0).asin();
        let lon = dir.z.atan2(dir.x);
        let gx = ((PI - lon) / TAU) * w as f64 - 0.5;
        let gy = ((FRAC_PI_2 - lat) / PI) * h as f64 - 0.5;
        let i0 = gx.floor() as isize;
        let j0 = (gy.floor() as isize).clamp(0, (h - 1) as isize);
        let i1 = i0 + 1;
        let j1 = (j0 + 1).min((h - 1) as isize);
        let fx = (gx - i0 as f64).clamp(0.0, 1.0) as f32;
        let fy = (gy - j0 as f64).clamp(0.0, 1.0) as f32;
        let wi0 = i0.rem_euclid(w as isize) as usize;
        let wi1 = i1.rem_euclid(w as isize) as usize;
        let a = grid[j0 as usize * w + wi0];
        let b = grid[j0 as usize * w + wi1];
        let c = grid[j1 as usize * w + wi0];
        let d = grid[j1 as usize * w + wi1];
        let top = a + (b - a) * fx;
        let bot = c + (d - c) * fx;
        top + (bot - top) * fy
    };

    for i in 0..total {
        ocean_anom[i] = sample_grid(&cur_grid, dirs[i]);
        summer_dry[i] = sample_grid(&dry_grid, dirs[i]);
    }

    // Smooth spherical diffusion along ocean gyres while preserving coastal plume strength
    ocean_anom = TectonicWorld::diffuse_scalar_field(&ocean_anom, dirs, res, 0.55);
    for i in 0..total {
        if elevs[i] > 0.0 {
            ocean_anom[i] = 0.0;
        }
    }

    let iso = (
        if open_north_band { 1.0 } else { 0.0 },
        if open_south_band { 1.0 } else { 0.0 },
    );
    let polar_land = (
        polar_land_n as f32 / polar_tot_n.max(1) as f32,
        polar_land_s as f32 / polar_tot_s.max(1) as f32,
    );
    OceanGyreSolution {
        ocean_anom,
        summer_dry,
        circumpolar_ice_isolation: iso,
        polar_land_frac: polar_land,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use planetaria_core::PlanetConfig;

    #[test]
    fn equator_is_warmer_than_both_poles() {
        let cfg = PlanetConfig::default();
        let world = TectonicWorld::generate(cfg, 32);
        let clim = &world.climate;
        let mut eq_sum = 0.0f64;
        let mut eq_cnt = 0usize;
        let mut np_sum = 0.0f64;
        let mut np_cnt = 0usize;
        let mut sp_sum = 0.0f64;
        let mut sp_cnt = 0usize;

        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..clim.res {
                let v = (y as f64 + 0.5) / clim.res as f64 * 2.0 - 1.0;
                for x in 0..clim.res {
                    let u = (x as f64 + 0.5) / clim.res as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let idx = f_idx * clim.res * clim.res + y * clim.res + x;
                    let t = clim.cells[idx].temp_mean_c as f64;
                    if dir.y.abs() < 0.18 {
                        eq_sum += t;
                        eq_cnt += 1;
                    } else if dir.y > 0.90 {
                        np_sum += t;
                        np_cnt += 1;
                    } else if dir.y < -0.90 {
                        sp_sum += t;
                        sp_cnt += 1;
                    }
                }
            }
        }
        let eq_mean = eq_sum / eq_cnt as f64;
        let np_mean = np_sum / np_cnt as f64;
        let sp_mean = sp_sum / sp_cnt as f64;
        assert!(eq_mean > np_mean + 20.0, "equator {eq_mean} should be much warmer than north pole {np_mean}");
        assert!(eq_mean > sp_mean + 20.0, "equator {eq_mean} should be much warmer than south pole {sp_mean}");
    }

    #[test]
    fn fast_rotation_narrows_hadley_cell() {
        let fast = PlanetConfig {
            rotation_hours: 10.0,
            ..PlanetConfig::default()
        };
        let slow = PlanetConfig {
            rotation_hours: 72.0,
            ..PlanetConfig::default()
        };
        let w_fast = TectonicWorld::generate(fast, 24);
        let w_slow = TectonicWorld::generate(slow, 24);
        assert!(w_fast.climate.params.hadley_edge_deg < w_slow.climate.params.hadley_edge_deg);
    }

    #[test]
    fn mountain_barrier_produces_rain_shadow() {
        let mut world = TectonicWorld::generate(PlanetConfig::default(), 24);
        // Sculpt a flat mid-latitude continent centered at +Z (lat ~45N) with a N-S ridge along x=0.
        // In the Ferrel westerlies, winds blow West (-X) -> East (+X).
        for face in CubeFace::ALL {
            for y in 0..world.resolution {
                let v = (y as f64 + 0.5) / world.resolution as f64 * 2.0 - 1.0;
                for x in 0..world.resolution {
                    let u = (x as f64 + 0.5) / world.resolution as f64 * 2.0 - 1.0;
                    let d = face_uv_to_sphere(face, u, v);
                    let lat = d.y.asin().to_degrees();
                    let idx =
                        face.index() * world.resolution * world.resolution + y * world.resolution + x;
                    if d.z > 0.3 && (25.0..=62.0).contains(&lat) && d.x.abs() < 0.45 {
                        let ridge = if d.x.abs() < 0.08 {
                            4.5 * (1.0 - (d.x.abs() / 0.08)) as f32
                        } else {
                            0.0
                        };
                        world.heights_km[idx] = 0.3 + ridge;
                    } else {
                        world.heights_km[idx] = -3.0;
                    }
                }
            }
        }
        world.recompute_climate();
        let windward = world.sample_climate(DVec3::new(-0.22, 0.70, 0.68).normalize());
        let leeward = world.sample_climate(DVec3::new(0.22, 0.70, 0.68).normalize());
        assert!(
            windward.precip_mm > leeward.precip_mm,
            "windward {} mm should exceed leeward {} mm",
            windward.precip_mm,
            leeward.precip_mm
        );
    }

    #[test]
    fn biome_classifier_produces_expected_zones() {
        assert_eq!(
            classify_biome(0.1, 26.0, 28.0, 24.0, 2500.0, 2.0, 0.0, 0.0, 0.01, 0.1),
            BiomeId::TropicalRainforest
        );
        assert_eq!(
            classify_biome(0.2, 1.0, 14.0, -14.0, 700.0, 1.4, 0.0, 0.0, 0.02, 0.1),
            BiomeId::BorealTaiga
        );
        assert_eq!(
            classify_biome(0.2, 24.0, 32.0, 16.0, 60.0, 0.05, -3.5, 0.0, 0.01, 0.0),
            BiomeId::HotDesert
        );
        assert_eq!(
            classify_biome(0.05, 18.0, 24.0, 12.0, 1400.0, 1.2, 0.0, 0.0, 0.005, 0.8),
            BiomeId::Swamp
        );
        assert_eq!(
            classify_biome(-2.0, 25.0, 27.0, 23.0, 1500.0, 1.0, 3.0, 0.0, 0.0, 0.0),
            BiomeId::WarmOcean
        );
        assert_eq!(
            classify_biome(-2.0, -5.2, -2.0, -13.0, 200.0, 1.0, -1.0, 0.0, 0.0, 0.0),
            BiomeId::SeaIce
        );
    }

    #[test]
    fn open_polar_ocean_warmer_than_polar_continent() {
        let mut world = TectonicWorld::generate(PlanetConfig::default(), 24);
        // Make North Polar cap open ocean (+Y > 0.85) and South Polar cap a frozen continent (-Y < -0.85)
        for face in CubeFace::ALL {
            for y in 0..world.resolution {
                let v = (y as f64 + 0.5) / world.resolution as f64 * 2.0 - 1.0;
                for x in 0..world.resolution {
                    let u = (x as f64 + 0.5) / world.resolution as f64 * 2.0 - 1.0;
                    let d = face_uv_to_sphere(face, u, v);
                    let idx =
                        face.index() * world.resolution * world.resolution + y * world.resolution + x;
                    world.heights_km[idx] = if d.y < -0.85 { 1.8 } else { -3.2 };
                }
            }
        }
        world.recompute_climate();
        let np = world.sample_climate(DVec3::Y);
        let sp = world.sample_climate(DVec3::NEG_Y);
        assert!(
            np.temp_mean_c > sp.temp_mean_c + 12.0,
            "open North Polar ocean {} C should be much warmer than South Polar continent {} C",
            np.temp_mean_c,
            sp.temp_mean_c
        );
        assert_eq!(sp.biome, BiomeId::Glacier);
    }
}
