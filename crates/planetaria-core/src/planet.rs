use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const GRAVITATIONAL_CONSTANT: f64 = 6.67430e-11;
static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Generates a unique 8-digit seed (`10_000_000..=99_999_999`) from high-resolution system time.
pub fn random_8digit_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(123456789);
    let seq = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut z = nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    10_000_000 + (z % 90_000_000)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanetArchetype {
    Terrestrial,
    SuperEarth,
    SubEarth,
    OceanWorld,
    IceWorld,
    GasGiant,
}

impl PlanetArchetype {
    pub const ALL: [PlanetArchetype; 6] = [
        PlanetArchetype::Terrestrial,
        PlanetArchetype::SuperEarth,
        PlanetArchetype::SubEarth,
        PlanetArchetype::OceanWorld,
        PlanetArchetype::IceWorld,
        PlanetArchetype::GasGiant,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PlanetArchetype::Terrestrial => "Terrestrial (Earth-like)",
            PlanetArchetype::SuperEarth => "Super-Earth",
            PlanetArchetype::SubEarth => "Sub-Earth (Mars-like)",
            PlanetArchetype::OceanWorld => "Ocean World",
            PlanetArchetype::IceWorld => "Ice World",
            PlanetArchetype::GasGiant => "Gas Giant (Non-Rocky)",
        }
    }

    pub fn is_rocky(self) -> bool {
        !matches!(self, PlanetArchetype::GasGiant)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TectonicRegime {
    ActivePlateTectonics,
    StagnantLid,
    FluidEnvelope,
}

impl TectonicRegime {
    pub fn label(self) -> &'static str {
        match self {
            TectonicRegime::ActivePlateTectonics => "Active Plate Tectonics",
            TectonicRegime::StagnantLid => "Stagnant Lid (Single Shell)",
            TectonicRegime::FluidEnvelope => "Fluid Envelope (Banded Atmosphere)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanetConfig {
    pub seed: u64,
    pub name: String,
    pub archetype: PlanetArchetype,
    pub radius_km: f64,
    pub core_mass_fraction: f64,
    pub water_coverage_target: f64,
    pub internal_heat_norm: f64,
    pub rotation_hours: f64,
    pub plate_count: usize,
    pub continental_fraction: f64,
    #[serde(default)]
    pub notes: String,
}

impl Default for PlanetConfig {
    fn default() -> Self {
        Self::preset(PlanetArchetype::Terrestrial, random_8digit_seed())
    }
}

impl PlanetConfig {
    pub fn preset(archetype: PlanetArchetype, seed: u64) -> Self {
        match archetype {
            PlanetArchetype::Terrestrial => Self {
                seed,
                name: "Terra Nova".to_string(),
                archetype,
                radius_km: 6371.0,
                core_mass_fraction: 0.325,
                water_coverage_target: 0.71,
                internal_heat_norm: 1.0,
                rotation_hours: 24.0,
                plate_count: 15,
                continental_fraction: 0.32,
                notes: String::new(),
            },
            PlanetArchetype::SuperEarth => Self {
                seed,
                name: "Kepler Prime".to_string(),
                archetype,
                radius_km: 9800.0,
                core_mass_fraction: 0.36,
                water_coverage_target: 0.62,
                internal_heat_norm: 1.8,
                rotation_hours: 18.0,
                plate_count: 22,
                continental_fraction: 0.38,
                notes: String::new(),
            },
            PlanetArchetype::SubEarth => Self {
                seed,
                name: "Ares Minor".to_string(),
                archetype,
                radius_km: 3390.0,
                core_mass_fraction: 0.21,
                water_coverage_target: 0.12,
                internal_heat_norm: 0.35,
                rotation_hours: 24.6,
                plate_count: 8,
                continental_fraction: 0.65,
                notes: String::new(),
            },
            PlanetArchetype::OceanWorld => Self {
                seed,
                name: "Pelagia".to_string(),
                archetype,
                radius_km: 7100.0,
                core_mass_fraction: 0.26,
                water_coverage_target: 1.0,
                internal_heat_norm: 1.2,
                rotation_hours: 21.0,
                plate_count: 14,
                continental_fraction: 0.0,
                notes: String::new(),
            },
            PlanetArchetype::IceWorld => Self {
                seed,
                name: "Cryos".to_string(),
                archetype,
                radius_km: 4800.0,
                core_mass_fraction: 0.18,
                water_coverage_target: 0.85,
                internal_heat_norm: 0.45,
                rotation_hours: 32.0,
                plate_count: 10,
                continental_fraction: 0.25,
                notes: String::new(),
            },
            PlanetArchetype::GasGiant => Self {
                seed,
                name: "Aurelia Major".to_string(),
                archetype,
                radius_km: 58000.0,
                core_mass_fraction: 0.08,
                water_coverage_target: 0.0,
                internal_heat_norm: 2.4,
                rotation_hours: 10.5,
                plate_count: 12,
                continental_fraction: 0.0,
                notes: String::new(),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DifferentiationProfile {
    pub mean_density_g_cm3: f64,
    pub mass_kg: f64,
    pub surface_gravity_ms2: f64,
    pub escape_velocity_kms: f64,
    pub core_radius_km: f64,
    pub mantle_thickness_km: f64,
    pub has_liquid_outer_core: bool,
    pub has_magnetosphere: bool,
    pub tectonic_regime: TectonicRegime,
    pub max_relief_km: f64,
}

impl DifferentiationProfile {
    /// Computes bulk planetary properties and internal differentiation from `PlanetConfig`.
    pub fn from_config(cfg: &PlanetConfig) -> Self {
        let radius_m = cfg.radius_km.max(500.0) * 1000.0;
        let volume_m3 = (4.0 / 3.0) * PI * radius_m.powi(3);

        if !cfg.archetype.is_rocky() {
            // Gas giant: hydrogen/helium envelope with small dense core.
            let mean_density_g_cm3 = 0.75 + cfg.core_mass_fraction * 3.5;
            let density_kg_m3 = mean_density_g_cm3 * 1000.0;
            let mass_kg = volume_m3 * density_kg_m3;
            let g = GRAVITATIONAL_CONSTANT * mass_kg / (radius_m * radius_m);
            let v_esc = (2.0 * GRAVITATIONAL_CONSTANT * mass_kg / radius_m).sqrt() / 1000.0;
            let core_radius_km = cfg.radius_km * (cfg.core_mass_fraction * 0.6).cbrt();
            return Self {
                mean_density_g_cm3,
                mass_kg,
                surface_gravity_ms2: g,
                escape_velocity_kms: v_esc,
                core_radius_km,
                mantle_thickness_km: (cfg.radius_km - core_radius_km).max(0.0),
                has_liquid_outer_core: true,
                has_magnetosphere: cfg.rotation_hours < 48.0,
                tectonic_regime: TectonicRegime::FluidEnvelope,
                max_relief_km: 0.0,
            };
        }

        // Rocky/icy world: blend compressed silicate/ice mantle (~4.45 g/cm3 rocky, ~2.25 icy) + iron-nickel core (~11.2 g/cm3).
        let cmf = cfg.core_mass_fraction.clamp(0.05, 0.75);
        let mantle_density_g_cm3 = match cfg.archetype {
            PlanetArchetype::IceWorld => 2.25,
            PlanetArchetype::OceanWorld => 3.75,
            _ => 4.45,
        };
        let core_density_g_cm3 = 11.2 + (cfg.radius_km / 6371.0 - 1.0).max(0.0) * 1.6;

        // Volume-weighted density from mass fraction: 1/rho = cmf/rho_c + (1-cmf)/rho_m
        let inv_rho = cmf / core_density_g_cm3 + (1.0 - cmf) / mantle_density_g_cm3;
        let mean_density_g_cm3 = (1.0 / inv_rho)
            * (1.0 + 0.14 * (cfg.radius_km / 6371.0 - 1.0).clamp(-0.3, 0.8));

        let density_kg_m3 = mean_density_g_cm3 * 1000.0;
        let mass_kg = volume_m3 * density_kg_m3;
        let g = GRAVITATIONAL_CONSTANT * mass_kg / (radius_m * radius_m);
        let v_esc = (2.0 * GRAVITATIONAL_CONSTANT * mass_kg / radius_m).sqrt() / 1000.0;

        // Core volume fraction = (cmf * mean_density) / core_density
        let core_vol_frac = ((cmf * mean_density_g_cm3) / core_density_g_cm3).clamp(0.02, 0.75);
        let core_radius_km = cfg.radius_km * core_vol_frac.cbrt();
        let mantle_thickness_km = (cfg.radius_km - core_radius_km).max(0.0);

        let has_liquid_outer_core = cfg.internal_heat_norm >= 0.45 && core_radius_km > 600.0;
        let has_magnetosphere = has_liquid_outer_core && cfg.rotation_hours <= 72.0;

        // Plate tectonics requires sufficient internal heat and enough surface water to lubricate subduction.
        let tectonic_regime =
            if cfg.internal_heat_norm >= 0.55 && cfg.water_coverage_target >= 0.15 {
                TectonicRegime::ActivePlateTectonics
            } else {
                TectonicRegime::StagnantLid
            };

        // Gravity-limited maximum topographic relief (Earth ~20 km total trench-to-peak).
        let earth_g = 9.81;
        let max_relief_km = (20.0 * (earth_g / g.max(1.0))).clamp(4.0, 45.0);

        Self {
            mean_density_g_cm3,
            mass_kg,
            surface_gravity_ms2: g,
            escape_velocity_kms: v_esc,
            core_radius_km,
            mantle_thickness_km,
            has_liquid_outer_core,
            has_magnetosphere,
            tectonic_regime,
            max_relief_km,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earth_preset_matches_expected_physics() {
        let cfg = PlanetConfig::default();
        let diff = DifferentiationProfile::from_config(&cfg);
        assert!((diff.surface_gravity_ms2 - 9.81).abs() < 1.5);
        assert!((diff.mean_density_g_cm3 - 5.51).abs() < 1.2);
        assert_eq!(diff.tectonic_regime, TectonicRegime::ActivePlateTectonics);
        assert!(diff.has_magnetosphere);
        assert!(diff.core_radius_km > 2500.0 && diff.core_radius_km < 4000.0);
    }

    #[test]
    fn gas_giant_yields_fluid_envelope() {
        let cfg = PlanetConfig::preset(PlanetArchetype::GasGiant, 7);
        let diff = DifferentiationProfile::from_config(&cfg);
        assert_eq!(diff.tectonic_regime, TectonicRegime::FluidEnvelope);
        assert!(diff.mean_density_g_cm3 < 2.0);
    }
}
