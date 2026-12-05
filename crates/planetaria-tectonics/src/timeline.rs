use crate::noise::{fbm_3d, fbm_3d_gain, ridged_fbm_3d};
use crate::sim::{BoundaryKind, CrustType, TectonicCell, TectonicPlate, TectonicWorld};
use glam::{DMat3, DVec3};
use planetaria_core::{
    face_uv_to_sphere, CubeFace, DifferentiationProfile, PlanetArchetype, PlanetConfig, SplitMix64,
    TectonicRegime,
};
use rayon::prelude::*;

pub const TIMELINE_RES: usize = 96;
pub const TIMELINE_EPOCHS: usize = 25;
pub const EPOCH_STEP_MA: u32 = 10;

/// Single keyframe in the read-only geological drift timeline (`0 Ma .. 240 Ma`).
#[derive(Debug, Clone)]
pub struct DriftEpoch {
    pub epoch_ma: u32,
    pub land_pct: f32,
    pub peak_stress: f32,
    pub plates: Vec<TectonicPlate>,
    pub macro_cells: Vec<TectonicCell>,
    pub heights_km: Vec<f32>,
}

/// Precomputed sequence of plate tectonics & continental drift epochs for Phase 1.5 inspection.
#[derive(Debug, Clone)]
pub struct TectonicTimeline {
    pub config: PlanetConfig,
    pub differentiation: DifferentiationProfile,
    pub macro_res: usize,
    pub epochs: Vec<DriftEpoch>,
}

impl TectonicTimeline {
    /// Simulates plate motion, subduction arcs, collision orogeny, and rifts across 25 keyframes (`0..240 Ma`).
    pub fn simulate_with_progress<F>(config: PlanetConfig, mut on_progress: F) -> Self
    where
        F: FnMut(f32, &str),
    {
        let macro_res = TIMELINE_RES;
        let total = 6 * macro_res * macro_res;
        on_progress(0.05, "Computing interior core-mantle differentiation...");
        let differentiation = DifferentiationProfile::from_config(&config);
        let mut rng = SplitMix64::new(config.seed);

        let dirs: Vec<DVec3> = {
            let mut v = Vec::with_capacity(total);
            for face in CubeFace::ALL {
                for y in 0..macro_res {
                    let fy = (y as f64 + 0.5) / macro_res as f64 * 2.0 - 1.0;
                    for x in 0..macro_res {
                        let fx = (x as f64 + 0.5) / macro_res as f64 * 2.0 - 1.0;
                        v.push(face_uv_to_sphere(face, fx, fy));
                    }
                }
            }
            v
        };

        if differentiation.tectonic_regime == TectonicRegime::FluidEnvelope {
            on_progress(0.55, "Simulating zonal atmospheric shear bands...");
            let mut epochs = Vec::with_capacity(TIMELINE_EPOCHS);
            let dummy_plate = TectonicPlate {
                id: 0,
                seed_dir: DVec3::Y,
                crust_type: CrustType::FluidBand,
                euler_pole: DVec3::Y * 0.6,
                base_thickness_km: 0.0,
                density_g_cm3: differentiation.mean_density_g_cm3 as f32,
                color: [215, 175, 120],
                weight: 1.0,
            };
            for ei in 0..TIMELINE_EPOCHS {
                let phase = ei as f64 * 0.22;
                let mut heights_km = Vec::with_capacity(total);
                let mut macro_cells = Vec::with_capacity(total);
                for &dir in &dirs {
                    let rot_dir = DVec3::new(
                        dir.x * phase.cos() - dir.z * phase.sin(),
                        dir.y,
                        dir.x * phase.sin() + dir.z * phase.cos(),
                    );
                    let bands =
                        (dir.y * 14.0 + fbm_3d(rot_dir * 4.0, config.seed, 3) * 1.6).sin();
                    let storm = fbm_3d(rot_dir * 7.5, config.seed + 41, 4);
                    let h = (bands * 0.6 + storm * 0.4) as f32;
                    heights_km.push(h);
                    macro_cells.push(TectonicCell {
                        plate_id: 0,
                        crust_type: CrustType::FluidBand,
                        boundary: BoundaryKind::Interior,
                        stress: storm as f32,
                        elevation_km: h,
                        water_flow: 0.0,
                    });
                }
                epochs.push(DriftEpoch {
                    epoch_ma: ei as u32 * EPOCH_STEP_MA,
                    land_pct: 0.0,
                    peak_stress: 0.4,
                    plates: vec![dummy_plate.clone()],
                    macro_cells,
                    heights_km,
                });
            }
            on_progress(1.0, "Atmospheric circulation timeline ready.");
            return Self {
                config,
                differentiation,
                macro_res,
                epochs,
            };
        }

        on_progress(0.10, "Seeding lithosphere & tectonic plates...");
        let plate_count = config.plate_count.clamp(4, 48);
        let mut plates = TectonicWorld::generate_plates(&config, plate_count, &mut rng);
        let seed_noise = config.seed;
        let active_tectonics =
            differentiation.tectonic_regime == TectonicRegime::ActivePlateTectonics;
        let pure_ocean = config.water_coverage_target >= 0.999
            || (config.archetype == PlanetArchetype::OceanWorld
                && config.continental_fraction <= 0.001);
        let relief_scale = (differentiation.max_relief_km / 20.0).clamp(0.45, 2.0) as f32;

        // Precompute multi-scale 3D warped noise patterns for organic archipelagos, straits & ridges
        let macro_noise: Vec<f32> = dirs
            .par_iter()
            .map(|&d| {
                let warp = DVec3::new(
                    fbm_3d(d * 3.1, seed_noise + 19, 3),
                    fbm_3d(d * 3.1, seed_noise + 59, 3),
                    fbm_3d(d * 3.1, seed_noise + 83, 3),
                ) * 0.28;
                let w = (d + warp).normalize();
                (fbm_3d(w * 2.5, seed_noise + 47, 4) * 0.78
                    + fbm_3d(d * 5.2, seed_noise + 131, 3) * 0.28) as f32
            })
            .collect();
        let coast_noise: Vec<f32> = dirs
            .par_iter()
            .map(|&d| fbm_3d_gain(d * 7.8, seed_noise + 503, 5, 0.64) as f32)
            .collect();
        let ridge_noise: Vec<f32> = dirs
            .par_iter()
            .map(|&d| ridged_fbm_3d(d * 10.5, seed_noise + 313, 3) as f32)
            .collect();
        let hotspot_chain: Vec<f32> = dirs
            .par_iter()
            .map(|&d| {
                let warp = DVec3::new(
                    fbm_3d(d * 4.5, seed_noise + 701, 2),
                    fbm_3d(d * 4.5, seed_noise + 709, 2),
                    fbm_3d(d * 4.5, seed_noise + 719, 2),
                ) * 0.22;
                let w = (d + warp).normalize();
                let r = ridged_fbm_3d(w * 8.5, seed_noise + 733, 4);
                let mask = fbm_3d(d * 2.8, seed_noise + 743, 2);
                if r > 0.70 && mask > 0.05 {
                    ((r - 0.70) * 3.2 * (0.4 + mask)) as f32
                } else {
                    0.0
                }
            })
            .collect();

        let nbrs = TectonicWorld::build_neighbor_table(&dirs, macro_res);
        let step_uv = 2.0 / macro_res as f64;
        let dt_drift = if active_tectonics { 0.042 } else { 0.005 };

        let mut acc_orogen = vec![0.0f32; total];
        let mut acc_stress = vec![0.0f32; total];
        let mut epochs = Vec::with_capacity(TIMELINE_EPOCHS);

        for ei in 0..TIMELINE_EPOCHS {
            let pct = 0.14 + (ei as f32 / TIMELINE_EPOCHS as f32) * 0.84;
            on_progress(
                pct,
                &format!(
                    "Simulating continental drift ({} Ma / {} Ma)...",
                    ei as u32 * EPOCH_STEP_MA,
                    (TIMELINE_EPOCHS as u32 - 1) * EPOCH_STEP_MA
                ),
            );

            if ei > 0 {
                for plate in &mut plates {
                    let omega = plate.euler_pole.length();
                    if omega > 1e-6 {
                        let rot = DMat3::from_axis_angle(plate.euler_pole / omega, omega * dt_drift);
                        plate.seed_dir = (rot * plate.seed_dir).normalize();
                    }
                }
            }

            let plate_ids = TectonicWorld::assign_plates(&dirs, &plates, seed_noise);
            let mut inst_stress = vec![0.0f32; total];
            let mut inst_arc = vec![0.0f32; total];
            let mut boundaries = vec![BoundaryKind::Interior; total];

            for face in CubeFace::ALL {
                let f_idx = face.index();
                for y in 0..macro_res {
                    for x in 0..macro_res {
                        let idx = f_idx * macro_res * macro_res + y * macro_res + x;
                        let pid = plate_ids[idx];
                        let dir = dirs[idx];
                        let pa = &plates[pid as usize];
                        let vel_a = pa.euler_pole.cross(dir);

                        let mut max_abs = 0.0f64;
                        let mut signed = 0.0f64;
                        let mut kind = BoundaryKind::Interior;

                        for &n_idx in &nbrs[idx] {
                            let npid = plate_ids[n_idx];
                            if npid != pid {
                                let pb = &plates[npid as usize];
                                let n_dir = dirs[n_idx];
                                let vel_b = pb.euler_pole.cross(n_dir);
                                let rel_v = vel_a - vel_b;
                                let normal = (n_dir - dir).normalize_or_zero();
                                let conv = rel_v.dot(normal);

                                if active_tectonics {
                                    if conv > 0.10 && conv > max_abs {
                                        max_abs = conv;
                                        signed = conv.min(1.0);
                                        kind = BoundaryKind::Convergent;
                                        if pa.crust_type == CrustType::Oceanic
                                            && (pb.crust_type == CrustType::Continental
                                                || (pb.crust_type == CrustType::Oceanic
                                                    && pa.id < pb.id))
                                        {
                                            let base_conv = conv.min(1.0) as f32;
                                            for (band_mul, band_w) in [(1.8, 0.55), (3.0, 0.85), (4.4, 0.45)] {
                                                let arc_dir = (n_dir + normal * (step_uv * band_mul)).normalize();
                                                let arc_idx =
                                                    TectonicWorld::dir_to_cell_index(arc_dir, macro_res);
                                                let mod_v = 0.50 + ridge_noise[arc_idx] * 0.90;
                                                inst_arc[arc_idx] = inst_arc[arc_idx]
                                                    .max(base_conv * band_w * mod_v);
                                            }
                                        }
                                    } else if conv < -0.10 && (-conv) > max_abs {
                                        max_abs = -conv;
                                        signed = conv.max(-1.0);
                                        kind = BoundaryKind::Divergent;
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
                        boundaries[idx] = kind;
                        inst_stress[idx] = signed as f32;
                    }
                }
            }

            for _ in 0..2 {
                inst_stress = TectonicWorld::diffuse_scalar_field(&inst_stress, &dirs, macro_res, 0.56);
                inst_arc = TectonicWorld::diffuse_scalar_field(&inst_arc, &dirs, macro_res, 0.54);
            }

            let mut peak_stress = 0.0_f32;
            for i in 0..total {
                acc_stress[i] = (acc_stress[i] * 0.72 + inst_stress[i] * 0.55).clamp(-1.0, 1.0);
                if acc_stress[i].abs() > peak_stress {
                    peak_stress = acc_stress[i].abs();
                }
                // Slowly erode older dormant orogens while active collisions push fresh mountain ranges
                let build = if inst_stress[i] > 0.0 {
                    inst_stress[i] * 0.28
                } else {
                    0.0
                };
                acc_orogen[i] =
                    (acc_orogen[i] * 0.88 + build + inst_arc[i] * 0.42).clamp(0.0, 1.9);
            }

            // Build landness + archipelago arcs + fast preview heightmap for this timeline epoch
            let mut landness: Vec<f32> = (0..total)
                .into_par_iter()
                .map(|i| {
                    let plate = &plates[plate_ids[i] as usize];
                    let base = match plate.crust_type {
                        CrustType::Continental => 0.88,
                        CrustType::Oceanic => -0.64,
                        CrustType::FluidBand => 0.0,
                    };
                    let arc_island = if plate.crust_type == CrustType::Oceanic {
                        inst_arc[i] * 1.15 + hotspot_chain[i] * 0.95
                    } else {
                        0.0
                    };
                    base + macro_noise[i] * 0.48 + acc_orogen[i] * 0.50 + arc_island
                })
                .collect();

            for _ in 0..3 {
                landness = TectonicWorld::diffuse_scalar_field(&landness, &dirs, macro_res, 0.60);
            }

            let mut sorted = landness.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let est_t = if pure_ocean {
                sorted[sorted.len() - 1] + 2.0
            } else {
                let idx = ((config.water_coverage_target.clamp(0.0, 0.995) * sorted.len() as f64)
                    as usize)
                    .min(sorted.len() - 1);
                sorted[idx]
            };

            if !pure_ocean {
                for i in 0..total {
                    let dist = (landness[i] - est_t).abs();
                    if dist < 0.88 {
                        let coast_w = (1.0 - dist / 0.88).powf(0.85);
                        landness[i] += 0.44 * coast_w * coast_noise[i];
                    }
                }
            }

            let mut sorted_f = landness.clone();
            sorted_f.sort_by(|a, b| a.total_cmp(b));
            let sea_t = if pure_ocean {
                sorted_f[sorted_f.len() - 1] + 2.0
            } else {
                let idx = ((config.water_coverage_target.clamp(0.0, 0.995) * sorted_f.len() as f64)
                    as usize)
                    .min(sorted_f.len() - 1);
                sorted_f[idx]
            };

            let mut heights_km = Vec::with_capacity(total);
            let mut macro_cells = Vec::with_capacity(total);
            let mut land_count = 0usize;

            for i in 0..total {
                let plate = &plates[plate_ids[i] as usize];
                let e = if pure_ocean {
                    (-3.8 + (landness[i] - sea_t).clamp(-2.0, 0.0) * 0.55 - inst_arc[i].max(0.0) * 0.5)
                        .min(-0.5)
                } else if landness[i] >= sea_t {
                    land_count += 1;
                    let plain = (landness[i] - sea_t).powf(0.85) * 1.45;
                    let ridge = acc_orogen[i] * (1.2 + ridge_noise[i] * 2.6) * relief_scale;
                    (0.04 + plain + ridge).clamp(0.04, 9.5)
                } else {
                    let shelf_t = ((sea_t - landness[i]) / 0.45).clamp(0.0, 1.0);
                    (-0.14 - shelf_t * shelf_t * 3.8 + acc_stress[i].min(0.0) * -0.9).min(-0.04)
                };
                heights_km.push(e);
                macro_cells.push(TectonicCell {
                    plate_id: plate.id,
                    crust_type: if e >= 0.0 {
                        CrustType::Continental
                    } else {
                        plate.crust_type
                    },
                    boundary: boundaries[i],
                    stress: acc_stress[i],
                    elevation_km: e,
                    water_flow: 0.0,
                });
            }

            epochs.push(DriftEpoch {
                epoch_ma: ei as u32 * EPOCH_STEP_MA,
                land_pct: (land_count as f32 / total as f32) * 100.0,
                peak_stress,
                plates: plates.clone(),
                macro_cells,
                heights_km,
            });
        }

        on_progress(1.0, "Tectonic drift timeline ready.");
        Self {
            config,
            differentiation,
            macro_res,
            epochs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_produces_25_drift_epochs() {
        let cfg = PlanetConfig::default();
        assert!(cfg.seed >= 10_000_000 && cfg.seed <= 99_999_999);
        let tl = TectonicTimeline::simulate_with_progress(cfg, |_, _| {});
        assert_eq!(tl.epochs.len(), TIMELINE_EPOCHS);
        assert_eq!(tl.epochs[0].epoch_ma, 0);
        assert_eq!(tl.epochs[TIMELINE_EPOCHS - 1].epoch_ma, 240);
    }
}
