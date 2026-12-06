use crate::noise::{fbm_3d, fbm_3d_gain, ridged_fbm_3d};
use crate::sim::{BoundaryKind, CrustType, TectonicCell, TectonicPlate, TectonicWorld};
use glam::{DMat3, DVec3};
use planetaria_core::{
    face_uv_to_sphere, CubeFace, DifferentiationProfile, PlanetArchetype, PlanetConfig, SplitMix64,
    TectonicRegime,
};
use rayon::prelude::*;
use std::collections::VecDeque;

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
    /// Continuous unquantized fields for smooth high-res upsampling without grid-block artifacts.
    pub landness: Vec<f32>,
    pub crust: Vec<f32>,
    pub orogen: Vec<f32>,
    pub arc: Vec<f32>,
    pub trench: Vec<f32>,
    pub ridge: Vec<f32>,
    pub rift: Vec<f32>,
    pub old_orogen: Vec<f32>,
    pub hotspot: Vec<f32>,
}

/// Precomputed sequence of plate tectonics & continental drift epochs for Phase 1.5 inspection.
#[derive(Debug, Clone)]
pub struct TectonicTimeline {
    pub config: PlanetConfig,
    pub differentiation: DifferentiationProfile,
    pub macro_res: usize,
    pub epochs: Vec<DriftEpoch>,
}

#[inline]
fn gauss(x: f32, width: f32) -> f32 {
    let r = x / width.max(1e-4);
    (-r * r).exp()
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn random_unit_vec(rng: &mut SplitMix64) -> DVec3 {
    let z = rng.range_f64(-1.0, 1.0);
    let theta = rng.range_f64(0.0, std::f64::consts::TAU);
    let r = (1.0 - z * z).max(0.0).sqrt();
    DVec3::new(r * theta.cos(), z, r * theta.sin()).normalize()
}

/// Multi-source BFS on the spherical 8-neighbor graph returning geodesic chord distance (km)
/// and the index of the nearest source cell.
fn spherical_distance_field(
    dirs: &[DVec3],
    nbrs8: &[[usize; 8]],
    sources: &[u8],
    radius_km: f32,
    max_km: f32,
) -> (Vec<f32>, Vec<usize>) {
    let n = dirs.len();
    let mut dist = vec![max_km; n];
    let mut near = vec![usize::MAX; n];
    let mut queue = VecDeque::with_capacity(n / 8);

    for (i, &s) in sources.iter().enumerate() {
        if s != 0 {
            dist[i] = 0.0;
            near[i] = i;
            queue.push_back(i);
        }
    }

    while let Some(cur) = queue.pop_front() {
        let cur_d = dist[cur];
        if cur_d >= max_km {
            continue;
        }
        let d_cur = dirs[cur];
        let src = near[cur];
        for &nb in &nbrs8[cur] {
            if nb >= n {
                continue;
            }
            let step_km = (d_cur.distance(dirs[nb]) as f32) * radius_km;
            let nd = cur_d + step_km;
            if nd < dist[nb] && nd <= max_km {
                dist[nb] = nd;
                near[nb] = src;
                queue.push_back(nb);
            }
        }
    }
    (dist, near)
}

impl TectonicTimeline {
    /// Simulates plate motion, subduction arcs, collision orogeny, rifts, paleo-orogens, and hotspots across 25 keyframes (`0..240 Ma`).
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
                    landness: Vec::new(),
                    crust: Vec::new(),
                    orogen: Vec::new(),
                    arc: Vec::new(),
                    trench: Vec::new(),
                    ridge: Vec::new(),
                    rift: Vec::new(),
                    old_orogen: Vec::new(),
                    hotspot: Vec::new(),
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

        on_progress(0.10, "Seeding lithosphere, paleo-shields & mantle plumes...");
        let plate_count = config.plate_count.clamp(4, 48);
        let mut plates = TectonicWorld::generate_plates(&config, plate_count, &mut rng);
        let seed_noise = config.seed;
        let active_tectonics =
            differentiation.tectonic_regime == TectonicRegime::ActivePlateTectonics;
        let pure_ocean = config.water_coverage_target >= 0.999
            || (config.archetype == PlanetArchetype::OceanWorld
                && config.continental_fraction <= 0.001);
        let relief_scale = (differentiation.max_relief_km / 20.0).clamp(0.45, 2.0) as f32;
        let radius_km = config.radius_km.max(1000.0) as f32;

        let nbrs8 = TectonicWorld::build_neighbor_table_8(&dirs, macro_res);

        // Loremapper-inspired double domain-warped 3D Simplex shape noise for sweeping peninsulas, gulfs & organic coastlines
        let shape_noise: Vec<f32> = dirs
            .par_iter()
            .map(|&d| {
                let wx = fbm_3d(d * 1.35 + DVec3::new(3.1, 0.0, 0.0), seed_noise + 61, 3) * 0.36;
                let wy = fbm_3d(d * 1.35 + DVec3::new(0.0, 8.2, 0.0), seed_noise + 62, 3) * 0.36;
                let wz = fbm_3d(d * 1.35 + DVec3::new(0.0, 0.0, -4.4), seed_noise + 63, 3) * 0.36;
                let wd = (d + DVec3::new(wx, wy, wz)).normalize();
                (fbm_3d(wd * 1.95, seed_noise + 64, 4) * 0.82
                    + fbm_3d(d * 3.8, seed_noise + 131, 3) * 0.18) as f32
            })
            .collect();

        // Paleo-orogens: worn-down ancient mountain belts from an earlier supercontinent cycle
        let paleo_dist_km = {
            let mut prng = SplitMix64::new(seed_noise.wrapping_add(404));
            let mut p_seeds = Vec::with_capacity(9);
            for _ in 0..9 {
                p_seeds.push(random_unit_vec(&mut prng));
            }
            let paleo_ids: Vec<usize> = dirs
                .par_iter()
                .map(|&d| {
                    let warp = DVec3::new(
                        fbm_3d(d * 2.1, seed_noise + 411, 3),
                        fbm_3d(d * 2.1, seed_noise + 419, 3),
                        fbm_3d(d * 2.1, seed_noise + 421, 3),
                    ) * 0.34;
                    let wd = (d + warp).normalize();
                    let mut best = 0usize;
                    let mut best_d = f64::INFINITY;
                    for (pi, &ps) in p_seeds.iter().enumerate() {
                        let dist = 1.0 - wd.dot(ps);
                        if dist < best_d {
                            best_d = dist;
                            best = pi;
                        }
                    }
                    best
                })
                .collect();
            let mut p_bnd = vec![0u8; total];
            for i in 0..total {
                if nbrs8[i].iter().any(|&nb| nb < total && paleo_ids[nb] != paleo_ids[i]) {
                    p_bnd[i] = 1;
                }
            }
            spherical_distance_field(&dirs, &nbrs8, &p_bnd, radius_km, 900.0).0
        };

        let strike_noise: Vec<f32> = dirs
            .par_iter()
            .map(|&d| (0.58 + 0.42 * fbm_3d(d * 2.5, seed_noise + 303, 3)).clamp(0.18, 1.0) as f32)
            .collect();
        let coast_noise: Vec<f32> = dirs
            .par_iter()
            .map(|&d| fbm_3d_gain(d * 5.8, seed_noise + 503, 4, 0.62) as f32)
            .collect();
        let arc_breakup: Vec<f32> = dirs
            .par_iter()
            .map(|&d| smoothstep_f32(-0.08, 0.45, fbm_3d(d * 9.5, seed_noise + 607, 3) as f32))
            .collect();
        let ridge_noise: Vec<f32> = dirs
            .par_iter()
            .map(|&d| ridged_fbm_3d(d * 9.0, seed_noise + 313, 3) as f32)
            .collect();

        // Fixed mantle plumes that generate trailing volcanic island chains as plates drift over them
        let n_plumes = if config.water_coverage_target > 0.78 {
            14
        } else {
            7
        };
        let mut plumes = Vec::with_capacity(n_plumes);
        let mut hrng = SplitMix64::new(seed_noise.wrapping_add(707));
        for _ in 0..n_plumes {
            plumes.push((
                random_unit_vec(&mut hrng),
                hrng.range_f64(0.75, 1.25) as f32,
                (75.0 + hrng.next_f64() * 55.0) as f32,
            ));
        }

        let dt_drift = if active_tectonics { 0.042 } else { 0.005 };
        let inv_rots: Vec<DMat3> = plates
            .iter()
            .map(|p| {
                let omega = p.euler_pole.length();
                if omega > 1e-6 {
                    DMat3::from_axis_angle(p.euler_pole / omega, -omega * dt_drift)
                } else {
                    DMat3::IDENTITY
                }
            })
            .collect();
        let mut crust = Vec::new();
        let mut advected_shape = shape_noise;
        let mut acc_orogen = vec![0.0f32; total];
        let mut acc_arc = vec![0.0f32; total];
        let mut acc_stress = vec![0.0f32; total];
        let mut old_orogen = vec![0.0f32; total];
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

            if ei == 0 {
                // Initial continental craton shields (~260-350 km passive margins)
                crust = plate_ids
                    .par_iter()
                    .map(|&pid| {
                        if plates[pid as usize].crust_type == CrustType::Continental {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                for _ in 0..5 {
                    crust = TectonicWorld::diffuse_scalar_field(&crust, &dirs, macro_res, 0.54);
                }
                for i in 0..total {
                    let cont_mask = ((crust[i] - 0.38) * 2.4).clamp(0.0, 1.0);
                    old_orogen[i] = gauss(paleo_dist_km[i], 175.0) * cont_mask * strike_noise[i];
                }
            } else {
                // Advect coherent continental crust, shoreline morphology & orogens by each plate's Euler rotation
                let prev_crust = crust;
                let prev_shape = advected_shape;
                let prev_oro = acc_orogen;
                let prev_arc = acc_arc;
                let prev_old = old_orogen;

                crust = vec![0.0f32; total];
                advected_shape = vec![0.0f32; total];
                acc_orogen = vec![0.0f32; total];
                acc_arc = vec![0.0f32; total];
                old_orogen = vec![0.0f32; total];

                let advected: Vec<(f32, f32, f32, f32, f32)> = (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let pid = plate_ids[i] as usize;
                        let pd = (inv_rots[pid] * dirs[i]).normalize();
                        (
                            TectonicWorld::bilinear_sample_field(&prev_crust, macro_res, pd)
                                .clamp(0.0, 1.0),
                            TectonicWorld::bilinear_sample_field(&prev_shape, macro_res, pd),
                            TectonicWorld::bilinear_sample_field(&prev_oro, macro_res, pd),
                            TectonicWorld::bilinear_sample_field(&prev_arc, macro_res, pd),
                            TectonicWorld::bilinear_sample_field(&prev_old, macro_res, pd),
                        )
                    })
                    .collect();
                for (i, (c_v, s_v, o_v, a_v, old_v)) in advected.into_iter().enumerate() {
                    crust[i] = c_v;
                    advected_shape[i] = s_v;
                    acc_orogen[i] = o_v;
                    acc_arc[i] = a_v;
                    old_orogen[i] = old_v;
                }
            }

            // Detect plate boundaries & relative convergence across 8 neighbors
            let mut is_bnd = vec![0u8; total];
            let mut b_conv = vec![0.0f32; total];
            let mut b_other = vec![0u16; total];
            let mut boundaries = vec![BoundaryKind::Interior; total];

            for i in 0..total {
                let pid = plate_ids[i];
                let dir = dirs[i];
                let pa = &plates[pid as usize];
                let vel_a = pa.euler_pole.cross(dir);
                let mut conv_sum = 0.0f64;
                let mut cnt = 0u32;
                let mut other_id = pid;
                let mut max_abs = 0.0f64;
                let mut kind = BoundaryKind::Interior;

                for &nb in &nbrs8[i] {
                    if nb >= total {
                        continue;
                    }
                    let npid = plate_ids[nb];
                    if npid != pid {
                        let pb = &plates[npid as usize];
                        let n_dir = dirs[nb];
                        let vel_b = pb.euler_pole.cross(n_dir);
                        let rel_v = vel_a - vel_b;
                        let normal = (n_dir - dir).normalize_or_zero();
                        let conv = rel_v.dot(normal);
                        conv_sum += conv;
                        cnt += 1;
                        if conv.abs() >= max_abs {
                            max_abs = conv.abs();
                            other_id = npid;
                        }
                        if active_tectonics {
                            if conv > 0.08 && conv >= max_abs {
                                kind = BoundaryKind::Convergent;
                            } else if conv < -0.08 && (-conv) >= max_abs {
                                kind = BoundaryKind::Divergent;
                            } else if kind == BoundaryKind::Interior {
                                kind = BoundaryKind::Transform;
                            }
                        } else if kind == BoundaryKind::Interior {
                            kind = BoundaryKind::Transform;
                        }
                    }
                }
                if cnt > 0 {
                    is_bnd[i] = 1;
                    b_conv[i] = ((conv_sum / cnt as f64) / 0.85).clamp(-1.0, 1.0) as f32;
                    b_other[i] = other_id;
                    boundaries[i] = kind;
                }
            }

            let (b_dist_km, b_near) =
                spherical_distance_field(&dirs, &nbrs8, &is_bnd, radius_km, 1350.0);

            let mut inst_orogen = vec![0.0f32; total];
            let mut inst_arc = vec![0.0f32; total];
            let mut inst_trench = vec![0.0f32; total];
            let mut inst_ridge = vec![0.0f32; total];
            let mut inst_rift = vec![0.0f32; total];
            let mut inst_stress = vec![0.0f32; total];

            for i in 0..total {
                let d = b_dist_km[i];
                let src = b_near[i];
                if src >= total || d > 1300.0 {
                    continue;
                }
                let c = b_conv[src];
                let own = plate_ids[i];
                let oth = b_other[src];
                let own_c = plates[own as usize].crust_type == CrustType::Continental;
                let oth_c = plates[oth as usize].crust_type == CrustType::Continental;

                if active_tectonics {
                    if c > 0.04 {
                        let c_s = (c * 1.35).min(1.25);
                        if own_c && oth_c {
                            inst_orogen[i] = (1.75 * c_s * gauss(d, 430.0)).min(1.35);
                        } else if own_c {
                            // Ocean-continent subduction: Andean belt pushed inland
                            inst_orogen[i] = (1.70 * c_s * gauss(d - 200.0, 235.0)).min(1.30);
                        } else if oth_c {
                            inst_trench[i] = c_s * gauss(d - 50.0, 55.0);
                        } else if own > oth {
                            inst_arc[i] = c_s * gauss(d - 140.0, 95.0);
                        } else {
                            inst_trench[i] = c_s * gauss(d - 42.0, 45.0);
                        }
                        inst_stress[i] = c_s.min(1.0) * gauss(d, 260.0);
                    } else if c < -0.05 {
                        let e = (-c * 1.15).min(1.0);
                        if !own_c {
                            inst_ridge[i] = e * gauss(d, 320.0);
                        } else if oth_c {
                            inst_rift[i] = e * gauss(d, 160.0);
                        }
                        inst_stress[i] = -e * gauss(d, 260.0);
                    }
                } else {
                    inst_stress[i] = 0.08 * gauss(d, 180.0);
                }

                inst_orogen[i] *= strike_noise[i];
                inst_arc[i] *= strike_noise[i];
            }

            let mut peak_stress = 0.0_f32;
            for i in 0..total {
                acc_stress[i] = (acc_stress[i] * 0.65 + inst_stress[i] * 0.55).clamp(-1.0, 1.0);
                peak_stress = peak_stress.max(acc_stress[i].abs());
                acc_orogen[i] = (acc_orogen[i] * 0.93 + inst_orogen[i] * 0.45).clamp(0.0, 1.85);
                acc_arc[i] = (acc_arc[i] * 0.82 + inst_arc[i] * 0.45).clamp(0.0, 1.3);
                // Rifting thins & splits continental crust; collisions thicken cratonic roots
                crust[i] = (crust[i] - inst_rift[i] * 0.14 + inst_orogen[i] * 0.06).clamp(0.0, 1.0);
                old_orogen[i] *= ((crust[i] - 0.30) * 2.2).clamp(0.0, 1.0);
            }

            // Trailing hotspot chains (e.g. Hawaii-Emperor chains across drifting plates)
            let mut hotspot = vec![0.0f32; total];
            for &(plume_p, strength, rad_km) in &plumes {
                let p_idx = TectonicWorld::dir_to_cell_index(plume_p, macro_res);
                let pl = &plates[plate_ids[p_idx] as usize];
                let vel = pl.euler_pole.cross(plume_p);
                let back = if vel.length_squared() > 1e-6 {
                    -vel.normalize()
                } else {
                    DVec3::X
                };
                let step_rad = (125.0 / radius_km) as f64;
                let chain_len = 5usize;
                for b in 0..chain_len {
                    let t = b as f64 * step_rad;
                    let hp = (plume_p * t.cos() + back * t.sin()).normalize();
                    let b_rad = rad_km * (1.0 - b as f32 * 0.09);
                    let b_str = strength * (1.0 - b as f32 * 0.14);
                    let search_rad = ((b_rad * 2.8) / radius_km) as f64;
                    let cos_lim = search_rad.cos();
                    for (ci, &cd) in dirs.iter().enumerate() {
                        if cd.dot(hp) >= cos_lim {
                            let d_km = (cd.distance(hp) as f32) * radius_km;
                            let v = b_str * gauss(d_km, b_rad);
                            if v > hotspot[ci] {
                                hotspot[ci] = v;
                            }
                        }
                    }
                }
            }

            // Smooth continuous landness potential (advected with drifting plates)
            let landness: Vec<f32> = (0..total)
                .into_par_iter()
                .map(|i| {
                    let base = crust[i] * 1.05 - 0.32;
                    base + 0.42 * advected_shape[i]
                        + 0.34 * acc_orogen[i]
                        + 0.46 * acc_arc[i] * arc_breakup[i]
                        + 0.65 * hotspot[i]
                        - 0.44 * inst_rift[i] * crust[i]
                })
                .collect();

            // Fast preview heightmap for the 96x96 timeline scrubber
            let mut preview_land = landness.clone();
            let mut sorted = preview_land.clone();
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
                    let dist = (preview_land[i] - est_t).abs();
                    if dist < 0.34 {
                        let w = 1.0 - dist / 0.34;
                        let shield = smoothstep_f32(0.70, 0.92, crust[i]);
                        preview_land[i] += 0.24 * w * (1.0 - shield * 0.85) * coast_noise[i];
                    }
                }
                TectonicWorld::cleanup_isolated_specks_8(&mut preview_land, &nbrs8, est_t);
            }

            let mut sorted_f = preview_land.clone();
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
                    (-3.8 + (preview_land[i] - sea_t).clamp(-2.0, 0.0) * 0.55
                        + inst_ridge[i] * 1.4
                        - inst_trench[i] * 2.2)
                        .min(-0.5)
                } else if preview_land[i] >= sea_t {
                    land_count += 1;
                    let plain = (preview_land[i] - sea_t).powf(0.85) * 0.65;
                    let rn2 = ridge_noise[i] * ridge_noise[i];
                    let ridge = (acc_orogen[i] * (1.45 + rn2 * 3.4)
                        + old_orogen[i] * (0.70 + rn2 * 1.55)
                        + acc_arc[i] * 1.45
                        + hotspot[i] * 1.65)
                        * relief_scale;
                    (0.02 + plain + ridge).clamp(0.02, 9.5)
                } else {
                    let shelf_t = ((sea_t - preview_land[i]) / 0.48).clamp(0.0, 1.0);
                    (-0.04 - shelf_t * shelf_t * 3.8 + inst_ridge[i] * 1.2 - inst_trench[i] * 2.4)
                        .min(-0.02)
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
                landness,
                crust: crust.clone(),
                orogen: acc_orogen.clone(),
                arc: acc_arc.clone(),
                trench: inst_trench,
                ridge: inst_ridge,
                rift: inst_rift,
                old_orogen: old_orogen.clone(),
                hotspot,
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
        assert!(!tl.epochs[0].landness.is_empty());
    }
}
