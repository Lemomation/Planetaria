use crate::noise::{fbm_3d, ridged_fbm_3d};
use glam::{DMat3, DVec3};
use planetaria_core::{
    face_uv_to_sphere, sphere_to_face_uv, CubeFace, DifferentiationProfile, PlanetArchetype,
    PlanetConfig, SplitMix64, TectonicRegime, TileId,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;

pub const LOCAL_SECTOR_LOD: u8 = 3;
pub const LOCAL_SECTOR_RES: usize = 64;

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

/// High-resolution localized detail patch (`64x64`) on a `LOD 3` sector tile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalSector {
    pub elevations_km: Vec<f32>,
}

/// Snapshot used by Undo / Redo in the physical terrain editor.
#[derive(Debug, Clone)]
pub struct WorldSnapshot {
    pub cells: Vec<TectonicCell>,
    pub sea_level_offset_km: f32,
    pub local_sectors: HashMap<TileId, LocalSector>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TectonicWorld {
    pub config: PlanetConfig,
    pub differentiation: DifferentiationProfile,
    pub resolution: usize,
    pub plates: Vec<TectonicPlate>,
    /// 6 faces * resolution * resolution cells.
    pub cells: Vec<TectonicCell>,
    pub sea_level_offset_km: f32,
    #[serde(default)]
    pub local_sectors: HashMap<TileId, LocalSector>,
}

impl TectonicWorld {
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
        let mantle_density = 3.35f64;
        let relief_scale = differentiation.max_relief_km / 20.0;

        // Compute realistic varied crustal thickness (avoiding uniform high flat continental plateaus!):
        // Continents vary smoothly between low coastal plains/interior basins and craton uplands.
        let mut elevations: Vec<f32> = dirs
            .par_iter()
            .enumerate()
            .map(|(i, &dir)| {
                let plate = &plates[plate_ids[i] as usize];
                let macro_var = fbm_3d(dir * 2.4, seed_noise + 47, 4); // [-1, 1]
                let med_var = fbm_3d(dir * 5.8, seed_noise + 97, 4);
                let fine_var = fbm_3d(dir * 13.0, seed_noise + 173, 3);

                let local_thickness = match plate.crust_type {
                    CrustType::Continental => {
                        // Varies between 18 km (lowland basins/shelves) and 33 km (craton uplands)
                        (24.0 + macro_var * 6.5 + med_var * 3.2).clamp(15.0, 36.0)
                    }
                    CrustType::Oceanic => {
                        // Varies between 6 km abyssal plains and 10 km oceanic plateaus
                        (7.5 + macro_var * 1.8 + med_var * 0.8).clamp(5.0, 12.0)
                    }
                    CrustType::FluidBand => 0.0,
                };

                let iso = local_thickness * (1.0 - (plate.density_g_cm3 as f64 / mantle_density));
                let micro = (med_var * 0.55 + fine_var * 0.35) * relief_scale;
                (iso + micro) as f32
            })
            .collect();

        // Smooth continental-to-oceanic passive margins so continents have gentle coastal shelves, not vertical mesa cliffs.
        for _ in 0..3 {
            elevations = Self::diffuse_scalar_field(&elevations, &dirs, resolution, 0.72);
        }

        let mut stress = vec![0.0f32; total_cells];
        let mut boundaries = vec![BoundaryKind::Interior; total_cells];

        // Iterative tectonic epochs: drift plates, collide continents, and build subduction volcanic arcs.
        let epochs = if active_tectonics { 8 } else { 2 };
        let dt = 0.025;
        let step_uv = 2.0 / resolution as f64;

        for epoch in 0..epochs {
            let pct = 0.30 + (epoch as f32 / epochs as f32) * 0.35;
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
                                            let arc_dir = (n_dir + normal * 0.052).normalize();
                                            let arc_idx = Self::dir_to_cell_index(arc_dir, resolution);
                                            let volc = ridged_fbm_3d(arc_dir * 22.0, seed_noise + 613, 3) as f32;
                                            let strength = (conv.min(1.0) as f32)
                                                * (2.8 + volc * 4.2)
                                                * relief_scale as f32
                                                * epoch_weight;
                                            arc_uplift[arc_idx] = arc_uplift[arc_idx].max(strength);
                                        }
                                    } else if conv < -0.12 && (-conv) > max_abs {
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
                let ridge_mod = ridged_fbm_3d(dirs[i] * 8.0, seed_noise + 313, 4) as f32;

                let delta = if s > 0.0 {
                    match plate.crust_type {
                        CrustType::Continental => {
                            s * (4.2 + ridge_mod * 5.2) * relief_scale as f32 * epoch_weight
                        }
                        CrustType::Oceanic => -s * 5.4 * relief_scale as f32 * epoch_weight,
                        CrustType::FluidBand => 0.0,
                    }
                } else {
                    match plate.crust_type {
                        CrustType::Oceanic => (-s) * 2.4 * relief_scale as f32 * epoch_weight,
                        CrustType::Continental => s * 2.2 * relief_scale as f32 * epoch_weight,
                        CrustType::FluidBand => 0.0,
                    }
                };
                elevations[i] += delta + smoothed_arcs[i];
            }

            elevations = Self::diffuse_scalar_field(&elevations, &dirs, resolution, 0.86);
        }

        on_progress(0.72, "Running hydraulic erosion & sediment transport...");
        Self::run_hydraulic_erosion(&mut elevations, resolution, seed_noise, &mut rng);

        elevations = Self::diffuse_scalar_field(&elevations, &dirs, resolution, 0.88);

        on_progress(0.84, "Filling ocean basins to target hydrosphere...");
        let mut sorted = elevations.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let pure_ocean = config.water_coverage_target >= 0.999
            || (config.archetype == PlanetArchetype::OceanWorld && config.continental_fraction <= 0.001);
        let sea_level = if pure_ocean {
            sorted[sorted.len() - 1] + 1.2
        } else {
            let target_idx = ((config.water_coverage_target.clamp(0.0, 0.995) * sorted.len() as f64)
                as usize)
                .min(sorted.len() - 1);
            sorted[target_idx]
        };

        for e in &mut elevations {
            *e -= sea_level;
            if pure_ocean && *e > -0.5 {
                *e = -0.5;
            }
        }

        let cells = (0..total_cells)
            .map(|i| {
                let plate = &plates[plate_ids[i] as usize];
                TectonicCell {
                    plate_id: plate.id,
                    crust_type: plate.crust_type,
                    boundary: boundaries[i],
                    stress: stress[i],
                    elevation_km: elevations[i],
                    water_flow: 0.0,
                }
            })
            .collect();

        let mut world = Self {
            config,
            differentiation,
            resolution,
            plates,
            cells,
            sea_level_offset_km: sea_level,
            local_sectors: HashMap::new(),
        };

        // Only carve liquid rivers/lakes on worlds with liquid surface water and exposed land.
        if !pure_ocean
            && world.config.water_coverage_target >= 0.15
            && !matches!(
                world.config.archetype,
                PlanetArchetype::IceWorld | PlanetArchetype::GasGiant
            )
        {
            on_progress(0.93, "Carving early river drainage & topographic lakes...");
            world.seed_natural_rivers(16);
        }

        on_progress(1.0, "Planetary formation complete.");
        world
    }

    fn step_tangent(face: CubeFace, u: f64, v: f64, du: f64, dv: f64) -> DVec3 {
        let nu = u + du;
        let nv = v + dv;
        if nu.abs() <= 1.0 && nv.abs() <= 1.0 {
            face_uv_to_sphere(face, nu, nv)
        } else {
            let p_c = face_uv_to_sphere(face, u, v);
            let p_step = face_uv_to_sphere(
                face,
                u.clamp(-0.99, 0.99) + du * 0.5,
                v.clamp(-0.99, 0.99) + dv * 0.5,
            );
            (p_c + (p_step - p_c) * 2.0).normalize()
        }
    }

    fn run_hydraulic_erosion(
        elevations: &mut [f32],
        resolution: usize,
        _seed: u64,
        rng: &mut SplitMix64,
    ) {
        let droplets = (resolution * 32).min(4500);
        let step_rad = (2.0 / resolution as f64) * 0.85;
        let inertia = 0.35f64;
        let capacity_factor = 3.2f64;
        let erode_speed = 0.28f64;
        let deposit_speed = 0.25f64;
        let evaporate = 0.04f64;

        for _ in 0..droplets {
            let mut pos = DVec3::new(
                rng.range_f64(-1.0, 1.0),
                rng.range_f64(-1.0, 1.0),
                rng.range_f64(-1.0, 1.0),
            )
            .normalize_or_zero();
            if pos.length_squared() < 0.5 {
                continue;
            }

            let mut dir_vel = DVec3::ZERO;
            let mut speed = 1.0f64;
            let mut water = 1.0f64;
            let mut sediment = 0.0f64;

            for _ in 0..24 {
                let idx = Self::dir_to_cell_index(pos, resolution);
                let h_cur = elevations[idx] as f64;

                let ref_up = if pos.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
                let tu = pos.cross(ref_up).normalize();
                let tv = pos.cross(tu).normalize();

                let h_u1 = elevations
                    [Self::dir_to_cell_index((pos + tu * step_rad).normalize(), resolution)]
                    as f64;
                let h_u0 = elevations
                    [Self::dir_to_cell_index((pos - tu * step_rad).normalize(), resolution)]
                    as f64;
                let h_v1 = elevations
                    [Self::dir_to_cell_index((pos + tv * step_rad).normalize(), resolution)]
                    as f64;
                let h_v0 = elevations
                    [Self::dir_to_cell_index((pos - tv * step_rad).normalize(), resolution)]
                    as f64;

                let grad = tu * ((h_u1 - h_u0) * 0.5) + tv * ((h_v1 - h_v0) * 0.5);
                dir_vel = dir_vel * inertia - grad * (1.0 - inertia);
                if dir_vel.length_squared() < 1e-10 {
                    break;
                }
                dir_vel = dir_vel.normalize();

                let next_pos = (pos + dir_vel * step_rad).normalize();
                let next_idx = Self::dir_to_cell_index(next_pos, resolution);
                let h_next = elevations[next_idx] as f64;
                let delta_h = h_next - h_cur;

                let cap = (-delta_h).max(0.02) * speed * water * capacity_factor;
                if sediment > cap || delta_h > 0.0 {
                    let amount = if delta_h > 0.0 {
                        delta_h.min(sediment)
                    } else {
                        (sediment - cap) * deposit_speed
                    };
                    sediment -= amount;
                    elevations[idx] += amount as f32;
                } else {
                    let amount = ((cap - sediment) * erode_speed).min((-delta_h).max(0.03));
                    sediment += amount;
                    elevations[idx] -= amount as f32;
                }

                speed = (speed * speed + (-delta_h).max(0.0) * 2.0).max(0.1).sqrt();
                water *= 1.0 - evaporate;
                pos = next_pos;
            }
        }
    }

    fn assign_plates(dirs: &[DVec3], plates: &[TectonicPlate], seed: u64) -> Vec<u16> {
        dirs.par_iter()
            .map(|&dir| {
                let warp = DVec3::new(
                    fbm_3d(dir * 3.2, seed + 11, 3),
                    fbm_3d(dir * 3.2, seed + 23, 3),
                    fbm_3d(dir * 3.2, seed + 37, 3),
                ) * 0.16;
                let warped = (dir + warp).normalize();
                let mut best_id = 0u16;
                let mut best_dot = f64::NEG_INFINITY;
                for plate in plates {
                    let d = warped.dot(plate.seed_dir);
                    if d > best_dot {
                        best_dot = d;
                        best_id = plate.id;
                    }
                }
                best_id
            })
            .collect()
    }

    fn diffuse_scalar_field(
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
        };
        Self {
            config,
            differentiation,
            resolution,
            plates: vec![dummy_plate],
            cells,
            sea_level_offset_km: 0.0,
            local_sectors: HashMap::new(),
        }
    }

    fn generate_plates(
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
            let speed = rng.range_f64(0.3, 1.0) * config.internal_heat_norm.sqrt();

            let color = [
                (80.0 + rng.next_f64() * 150.0) as u8,
                (80.0 + rng.next_f64() * 150.0) as u8,
                (80.0 + rng.next_f64() * 150.0) as u8,
            ];

            plates.push(TectonicPlate {
                id: i as u16,
                seed_dir,
                crust_type,
                euler_pole: axis * speed,
                base_thickness_km: if is_continental { 26.0 } else { 7.5 },
                density_g_cm3: if is_continental { 2.70 } else { 3.02 },
                color,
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
        let (face, u, v) = sphere_to_face_uv(dir);
        let n = 1u32 << LOCAL_SECTOR_LOD;
        let x = (((u + 1.0) * 0.5) * n as f64)
            .floor()
            .clamp(0.0, (n - 1) as f64) as u32;
        let y = (((v + 1.0) * 0.5) * n as f64)
            .floor()
            .clamp(0.0, (n - 1) as f64) as u32;
        TileId {
            face,
            lod: LOCAL_SECTOR_LOD,
            x,
            y,
        }
    }

    pub fn sample(&self, dir: DVec3) -> &TectonicCell {
        let idx = Self::dir_to_cell_index(dir, self.resolution);
        &self.cells[idx]
    }

    /// Smooth C1 Hermite interpolation across cube cells + localized high-detail sector blending.
    pub fn sample_bicubic_or_smooth(&self, dir: DVec3) -> (f32, f32, f32) {
        let (face, u, v) = sphere_to_face_uv(dir);
        let res = self.resolution as f64;
        let gx = (u + 1.0) * 0.5 * res - 0.5;
        let gy = (v + 1.0) * 0.5 * res - 0.5;
        let x0 = gx.floor() as isize;
        let y0 = gy.floor() as isize;

        let fx = (gx - x0 as f64) as f32;
        let fy = (gy - y0 as f64) as f32;
        let tx = fx * fx * (3.0 - 2.0 * fx);
        let ty = fy * fy * (3.0 - 2.0 * fy);

        let fetch = |cx: isize, cy: isize| -> TectonicCell {
            if cx >= 0 && cy >= 0 && (cx as usize) < self.resolution && (cy as usize) < self.resolution {
                let idx = face.index() * self.resolution * self.resolution
                    + (cy as usize) * self.resolution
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
            let top = a + (b - a) * tx;
            let bot = c + (d - c) * tx;
            top + (bot - top) * ty
        };

        let mut elev = bilerp(c00.elevation_km, c10.elevation_km, c01.elevation_km, c11.elevation_km);
        let stress = bilerp(c00.stress, c10.stress, c01.stress, c11.stress);
        let water_flow = bilerp(c00.water_flow, c10.water_flow, c01.water_flow, c11.water_flow);

        // If inside a user-refined local detail sector, blend its 64x64 elevation smoothly.
        if !self.local_sectors.is_empty() {
            let n = (1u32 << LOCAL_SECTOR_LOD) as f64;
            let sx = (((u + 1.0) * 0.5) * n).floor().clamp(0.0, n - 1.0) as u32;
            let sy = (((v + 1.0) * 0.5) * n).floor().clamp(0.0, n - 1.0) as u32;
            let sid = TileId {
                face,
                lod: LOCAL_SECTOR_LOD,
                x: sx,
                y: sy,
            };
            if let Some(sector) = self.local_sectors.get(&sid) {
                let step = 2.0 / n;
                let u0 = -1.0 + sx as f64 * step;
                let v0 = -1.0 + sy as f64 * step;
                let lu = ((u - u0) / step).clamp(0.0, 1.0);
                let lv = ((v - v0) / step).clamp(0.0, 1.0);
                let px = lu * (LOCAL_SECTOR_RES - 1) as f64;
                let py = lv * (LOCAL_SECTOR_RES - 1) as f64;
                let ix0 = (px.floor() as usize).min(LOCAL_SECTOR_RES - 1);
                let iy0 = (py.floor() as usize).min(LOCAL_SECTOR_RES - 1);
                let ix1 = (ix0 + 1).min(LOCAL_SECTOR_RES - 1);
                let iy1 = (iy0 + 1).min(LOCAL_SECTOR_RES - 1);
                let fpx = (px - ix0 as f64) as f32;
                let fpy = (py - iy0 as f64) as f32;
                let s00 = sector.elevations_km[iy0 * LOCAL_SECTOR_RES + ix0];
                let s10 = sector.elevations_km[iy0 * LOCAL_SECTOR_RES + ix1];
                let s01 = sector.elevations_km[iy1 * LOCAL_SECTOR_RES + ix0];
                let s11 = sector.elevations_km[iy1 * LOCAL_SECTOR_RES + ix1];
                let local_e = (s00 + (s10 - s00) * fpx) * (1.0 - fpy)
                    + (s01 + (s11 - s01) * fpx) * fpy;
                // Feather at sector edges so transitions remain seamless
                let edge = lu.min(1.0 - lu).min(lv).min(1.0 - lv);
                let blend = (edge / 0.12).clamp(0.0, 1.0) as f32;
                elev = elev * (1.0 - blend) + local_e * blend;
            }
        }

        (elev, stress, water_flow)
    }

    pub fn refine_sector_at(&mut self, dir: DVec3) -> TileId {
        let sid = Self::dir_to_sector_id(dir);
        if self.local_sectors.contains_key(&sid) {
            return sid;
        }
        let n = (1u32 << LOCAL_SECTOR_LOD) as f64;
        let step = 2.0 / n;
        let u0 = -1.0 + sid.x as f64 * step;
        let v0 = -1.0 + sid.y as f64 * step;
        let mut elevations_km = Vec::with_capacity(LOCAL_SECTOR_RES * LOCAL_SECTOR_RES);
        for py in 0..LOCAL_SECTOR_RES {
            let lv = py as f64 / (LOCAL_SECTOR_RES - 1) as f64;
            let v = v0 + lv * step;
            for px in 0..LOCAL_SECTOR_RES {
                let lu = px as f64 / (LOCAL_SECTOR_RES - 1) as f64;
                let u = u0 + lu * step;
                let pdir = face_uv_to_sphere(sid.face, u, v);
                let (base_e, _, _) = self.sample_bicubic_or_smooth(pdir);
                elevations_km.push(base_e);
            }
        }
        self.local_sectors.insert(sid, LocalSector { elevations_km });
        sid
    }

    pub fn snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            cells: self.cells.clone(),
            sea_level_offset_km: self.sea_level_offset_km,
            local_sectors: self.local_sectors.clone(),
        }
    }

    pub fn restore(&mut self, snap: WorldSnapshot) {
        if snap.cells.len() == self.cells.len() {
            self.cells = snap.cells;
            self.sea_level_offset_km = snap.sea_level_offset_km;
            self.local_sectors = snap.local_sectors;
        }
    }

    #[inline]
    fn quintic(t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    /// Raise or lower terrain using C2 quintic falloff (no blocky steps).
    pub fn paint_elevation(
        &mut self,
        center_dir: DVec3,
        radius_rad: f64,
        delta_km: f32,
        falloff_power: f32,
    ) {
        if radius_rad < 0.055 {
            self.refine_sector_at(center_dir);
        }
        let cos_limit = radius_rad.cos();
        let res = self.resolution;
        let face_stride = res * res;
        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..res {
                let v = (y as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                for x in 0..res {
                    let u = (x as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let dot = dir.dot(center_dir);
                    if dot >= cos_limit {
                        let dist = dot.clamp(-1.0, 1.0).acos();
                        let t = 1.0 - (dist / radius_rad) as f32;
                        let w = Self::quintic(t).powf(falloff_power.clamp(0.5, 2.5));
                        let idx = f_idx * face_stride + y * res + x;
                        self.cells[idx].elevation_km += delta_km * w;
                        if self.cells[idx].elevation_km > 0.0 && delta_km > 0.0 {
                            self.cells[idx].crust_type = CrustType::Continental;
                        }
                    }
                }
            }
        }
        self.apply_brush_to_local_sectors(center_dir, radius_rad, |_, cur, w| cur + delta_km * w);
    }

    /// Raises submerged seafloor smoothly up to a flat coastal plain just above sea level (+0.25 km).
    pub fn paint_raise_out_of_sea(&mut self, center_dir: DVec3, radius_rad: f64) {
        if radius_rad < 0.055 {
            self.refine_sector_at(center_dir);
        }
        let target_plain = 0.25_f32;
        let cos_limit = radius_rad.cos();
        let res = self.resolution;
        let face_stride = res * res;
        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..res {
                let v = (y as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                for x in 0..res {
                    let u = (x as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let dot = dir.dot(center_dir);
                    if dot >= cos_limit {
                        let dist = dot.clamp(-1.0, 1.0).acos();
                        let t = 1.0 - (dist / radius_rad) as f32;
                        let w = Self::quintic(t);
                        let idx = f_idx * face_stride + y * res + x;
                        let cur = self.cells[idx].elevation_km;
                        if cur < target_plain {
                            self.cells[idx].elevation_km = cur + (target_plain - cur) * w;
                            if self.cells[idx].elevation_km >= 0.0 {
                                self.cells[idx].crust_type = CrustType::Continental;
                            }
                        }
                    }
                }
            }
        }
        self.apply_brush_to_local_sectors(center_dir, radius_rad, |_, cur, w| {
            if cur < target_plain {
                cur + (target_plain - cur) * w
            } else {
                cur
            }
        });
    }

    /// Directional Mountain Range tool: responsive orogenic ridges & spurs aligned with stroke direction.
    pub fn paint_mountain_range(
        &mut self,
        center_dir: DVec3,
        prev_dir: Option<DVec3>,
        radius_rad: f64,
        strength_km: f32,
    ) {
        if radius_rad < 0.055 {
            self.refine_sector_at(center_dir);
        }
        let cos_limit = radius_rad.cos();
        let res = self.resolution;
        let face_stride = res * res;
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

        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..res {
                let v = (y as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                for x in 0..res {
                    let u = (x as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let dot = dir.dot(center_dir);
                    if dot >= cos_limit {
                        let dist = dot.clamp(-1.0, 1.0).acos();
                        let t = 1.0 - (dist / radius_rad) as f32;
                        let w = Self::quintic(t);
                        // Boost ridge along the center spine perpendicular to stroke
                        let offset = dir - center_dir;
                        let cross_dist = (offset - stroke_tangent * offset.dot(stroke_tangent)).length();
                        let spine_focus = (1.0 - (cross_dist / radius_rad).clamp(0.0, 1.0) as f32).powf(0.75);
                        let ridge = ridged_fbm_3d(dir * 16.0, seed, 4) as f32;
                        let idx = f_idx * face_stride + y * res + x;
                        self.cells[idx].elevation_km +=
                            strength_km * 2.6 * w * (0.45 + 0.55 * spine_focus) * (0.4 + ridge * 1.25);
                        self.cells[idx].crust_type = CrustType::Continental;
                    }
                }
            }
        }
        self.apply_brush_to_local_sectors(center_dir, radius_rad, |dir, cur, w| {
            let ridge = ridged_fbm_3d(dir * 22.0, seed, 4) as f32;
            cur + strength_km * 2.4 * w * (0.45 + ridge * 1.15)
        });
    }

    /// Smooth tool: cross-face Laplacian smoothing inside the brush radius.
    pub fn paint_smooth(&mut self, center_dir: DVec3, radius_rad: f64, strength_01: f32) {
        let cos_limit = radius_rad.cos();
        let res = self.resolution;
        let face_stride = res * res;
        let prev: Vec<f32> = self.cells.iter().map(|c| c.elevation_km).collect();
        let s = strength_01.clamp(0.1, 0.95);
        let step_rad = 2.0 / res as f64;

        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..res {
                let v = (y as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                for x in 0..res {
                    let u = (x as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let dot = dir.dot(center_dir);
                    if dot >= cos_limit {
                        let dist = dot.clamp(-1.0, 1.0).acos();
                        let t = 1.0 - (dist / radius_rad) as f32;
                        let falloff = Self::quintic(t);
                        let idx = f_idx * face_stride + y * res + x;
                        let ref_up = if dir.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
                        let tu = dir.cross(ref_up).normalize();
                        let tv = dir.cross(tu).normalize();

                        let mut sum = prev[idx];
                        for n_dir in [
                            (dir + tu * step_rad).normalize(),
                            (dir - tu * step_rad).normalize(),
                            (dir + tv * step_rad).normalize(),
                            (dir - tv * step_rad).normalize(),
                        ] {
                            sum += prev[Self::dir_to_cell_index(n_dir, res)];
                        }
                        let avg = sum * 0.2;
                        self.cells[idx].elevation_km += (avg - prev[idx]) * s * falloff;
                    }
                }
            }
        }
    }

    /// Flatten tool: flat-top inner core (no leftover raised bumps inside brush) with smooth outer feather.
    pub fn paint_flatten(
        &mut self,
        center_dir: DVec3,
        radius_rad: f64,
        target_elev_km: f32,
        strength_01: f32,
    ) {
        let cos_limit = radius_rad.cos();
        let res = self.resolution;
        let face_stride = res * res;
        let s = strength_01.clamp(0.35, 1.0);
        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..res {
                let v = (y as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                for x in 0..res {
                    let u = (x as f64 + 0.5) / res as f64 * 2.0 - 1.0;
                    let dir = face_uv_to_sphere(face, u, v);
                    let dot = dir.dot(center_dir);
                    if dot >= cos_limit {
                        let dist = dot.clamp(-1.0, 1.0).acos();
                        let ratio = (dist / radius_rad) as f32;
                        // Inner 65% flattens completely; outer 35% feathers smoothly
                        let w = if ratio <= 0.65 {
                            1.0
                        } else {
                            Self::quintic(1.0 - (ratio - 0.65) / 0.35)
                        };
                        let idx = f_idx * face_stride + y * res + x;
                        let cur = self.cells[idx].elevation_km;
                        self.cells[idx].elevation_km = cur + (target_elev_km - cur) * s * w;
                    }
                }
            }
        }
        self.apply_brush_to_local_sectors(center_dir, radius_rad, |_, cur, w| {
            cur + (target_elev_km - cur) * s * w
        });
    }

    fn apply_brush_to_local_sectors<F>(&mut self, center_dir: DVec3, radius_rad: f64, mut op: F)
    where
        F: FnMut(DVec3, f32, f32) -> f32,
    {
        if self.local_sectors.is_empty() {
            return;
        }
        let cos_limit = radius_rad.cos();
        let n = (1u32 << LOCAL_SECTOR_LOD) as f64;
        let step = 2.0 / n;
        for (&sid, sector) in &mut self.local_sectors {
            let u0 = -1.0 + sid.x as f64 * step;
            let v0 = -1.0 + sid.y as f64 * step;
            let s_center = face_uv_to_sphere(sid.face, u0 + step * 0.5, v0 + step * 0.5);
            if s_center.dot(center_dir) < (radius_rad + step).cos() {
                continue;
            }
            for py in 0..LOCAL_SECTOR_RES {
                let v = v0 + (py as f64 / (LOCAL_SECTOR_RES - 1) as f64) * step;
                for px in 0..LOCAL_SECTOR_RES {
                    let u = u0 + (px as f64 / (LOCAL_SECTOR_RES - 1) as f64) * step;
                    let dir = face_uv_to_sphere(sid.face, u, v);
                    let dot = dir.dot(center_dir);
                    if dot >= cos_limit {
                        let dist = dot.clamp(-1.0, 1.0).acos();
                        let t = 1.0 - (dist / radius_rad) as f32;
                        let w = Self::quintic(t);
                        let idx = py * LOCAL_SECTOR_RES + px;
                        sector.elevations_km[idx] = op(dir, sector.elevations_km[idx], w);
                    }
                }
            }
        }
    }

    /// River tool: traces steepest descent from `start_dir` until reaching ocean or filling a topographic lake.
    pub fn carve_river_from_source(&mut self, start_dir: DVec3) {
        let mut cur_dir = start_dir.normalize();
        let step_rad = (2.0 / self.resolution as f64) * 0.9;
        let mut visited = Vec::new();

        for step in 0..160 {
            let cur_idx = Self::dir_to_cell_index(cur_dir, self.resolution);
            if visited.contains(&cur_idx) {
                self.fill_topographic_lake(cur_idx);
                break;
            }
            visited.push(cur_idx);

            let flow = (0.45 + (step as f32 / 60.0)).min(1.0);
            self.cells[cur_idx].water_flow = self.cells[cur_idx].water_flow.max(flow);
            self.cells[cur_idx].elevation_km -= 0.08 * flow;

            if self.cells[cur_idx].elevation_km <= 0.0 {
                break;
            }

            let ref_up = if cur_dir.y.abs() < 0.9 {
                DVec3::Y
            } else {
                DVec3::X
            };
            let tangent_u = cur_dir.cross(ref_up).normalize();
            let tangent_v = cur_dir.cross(tangent_u).normalize();

            let mut best_dir = None;
            let mut lowest_elev = self.cells[cur_idx].elevation_km;

            for k in 0..8 {
                let angle = (k as f64) * (PI * 0.25);
                let cand_dir =
                    (cur_dir + (tangent_u * angle.cos() + tangent_v * angle.sin()) * step_rad)
                        .normalize();
                let cand_idx = Self::dir_to_cell_index(cand_dir, self.resolution);
                if visited.contains(&cand_idx) {
                    continue;
                }
                let e = self.cells[cand_idx].elevation_km;
                if e < lowest_elev {
                    lowest_elev = e;
                    best_dir = Some(cand_dir);
                }
            }

            match best_dir {
                Some(next) => cur_dir = next,
                None => {
                    self.fill_topographic_lake(cur_idx);
                    break;
                }
            }
        }
    }

    /// Topographically-bounded lake fill: floods only connected low depression cells up to rim + 0.18 km
    /// (capped at 8 cells), avoiding unnatural circular inland-sea blobs.
    fn fill_topographic_lake(&mut self, seed_idx: usize) {
        let base_elev = self.cells[seed_idx].elevation_km;
        let rim_limit = base_elev + 0.18;
        let res = self.resolution;
        let face_stride = res * res;

        let mut queue = VecDeque::new();
        let mut filled = Vec::new();
        queue.push_back(seed_idx);

        while let Some(idx) = queue.pop_front() {
            if filled.len() >= 8 || filled.contains(&idx) {
                continue;
            }
            if self.cells[idx].elevation_km > rim_limit || self.cells[idx].elevation_km <= 0.0 {
                continue;
            }
            filled.push(idx);
            self.cells[idx].water_flow = 0.85;
            self.cells[idx].elevation_km -= 0.15;

            let f_idx = idx / face_stride;
            let rem = idx % face_stride;
            let y = rem / res;
            let x = rem % res;
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < res && (ny as usize) < res {
                    let n_idx = f_idx * face_stride + (ny as usize) * res + (nx as usize);
                    queue.push_back(n_idx);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_expected_cell_count_and_ocean_fraction() {
        let cfg = PlanetConfig::default();
        let world = TectonicWorld::generate(cfg, 24);
        assert_eq!(world.cells.len(), 6 * 24 * 24);
        let below_sea = world.cells.iter().filter(|c| c.elevation_km < 0.0).count();
        let frac = below_sea as f64 / world.cells.len() as f64;
        assert!((frac - 0.71).abs() < 0.08);
    }

    #[test]
    fn user_paint_modifies_local_elevation() {
        let mut world = TectonicWorld::generate(PlanetConfig::default(), 16);
        let before = world.sample(DVec3::Y).elevation_km;
        world.paint_elevation(DVec3::Y, 0.3, 5.0, 1.5);
        let after = world.sample(DVec3::Y).elevation_km;
        assert!(after > before + 2.5);
    }

    #[test]
    fn river_carving_marks_water_flow() {
        let mut world = TectonicWorld::generate(PlanetConfig::default(), 24);
        world.paint_elevation(DVec3::Y, 0.45, 6.0, 1.5);
        world.carve_river_from_source(DVec3::Y);
        assert!(world.cells.iter().any(|c| c.water_flow > 0.0));
    }

    #[test]
    fn local_sector_refinement_stores_patch() {
        let mut world = TectonicWorld::generate(PlanetConfig::default(), 24);
        let sid = world.refine_sector_at(DVec3::Z);
        assert!(world.local_sectors.contains_key(&sid));
    }
}
