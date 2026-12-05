use crate::noise::{fbm_3d, ridged_fbm_3d};
use glam::{DMat3, DVec3};
use planetaria_core::{
    face_uv_to_sphere, sphere_to_face_uv, CubeFace, DifferentiationProfile, PlanetConfig,
    SplitMix64, TectonicRegime,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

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

/// Snapshot used by Undo / Redo in the physical terrain editor.
#[derive(Debug, Clone)]
pub struct WorldSnapshot {
    pub cells: Vec<TectonicCell>,
    pub sea_level_offset_km: f32,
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
        on_progress(0.24, "Assigning continental cratons & oceanic basins...");
        let plate_ids = Self::assign_plates(&dirs, &plates, seed_noise);

        let active_tectonics =
            differentiation.tectonic_regime == TectonicRegime::ActivePlateTectonics;
        let mantle_density = 3.35f64;
        let relief_scale = differentiation.max_relief_km / 20.0;

        // Initialize baseline Airy isostatic elevations + smooth multi-octave craton terrain.
        let mut elevations: Vec<f32> = dirs
            .par_iter()
            .enumerate()
            .map(|(i, &dir)| {
                let plate = &plates[plate_ids[i] as usize];
                let iso = plate.base_thickness_km as f64
                    * (1.0 - (plate.density_g_cm3 as f64 / mantle_density));
                let craton_noise = fbm_3d(dir * 3.5, seed_noise + 77, 4) * 1.15
                    + fbm_3d(dir * 9.0, seed_noise + 131, 4) * 0.48;
                (iso + craton_noise * relief_scale) as f32
            })
            .collect();

        let mut stress = vec![0.0f32; total_cells];
        let mut boundaries = vec![BoundaryKind::Interior; total_cells];

        // Iterative tectonic epochs: drift plates, collide continents, and build subduction volcanic arcs.
        let epochs = if active_tectonics { 8 } else { 2 };
        let dt = 0.025;
        let step_uv = 2.0 / resolution as f64;

        for epoch in 0..epochs {
            let pct = 0.28 + (epoch as f32 / epochs as f32) * 0.36;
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
                            // Step smoothly across cube edges as well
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

                                        // Subduction mechanics: if an oceanic plate converges against another plate,
                                        // the denser/older oceanic plate subducts into a trench while magma forms a
                                        // volcanic island arc (or coastal arc) ~3° behind the trench on the overriding plate.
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

            // Diffuse stress and volcanic island arc uplift seamlessly across cube edges.
            let mut diffused = epoch_stress.clone();
            for _ in 0..3 {
                diffused = Self::diffuse_scalar_field(&diffused, &dirs, resolution, 0.56);
            }
            let smoothed_arcs = Self::diffuse_scalar_field(&arc_uplift, &dirs, resolution, 0.52);

            for i in 0..total_cells {
                let plate = &plates[cur_plate_ids[i] as usize];
                let s = diffused[i];
                stress[i] = (stress[i] * 0.75 + s * 0.45).clamp(-1.0, 1.0);
                let ridge_mod = ridged_fbm_3d(dirs[i] * 7.5, seed_noise + 313, 4) as f32;

                let delta = if s > 0.0 {
                    match plate.crust_type {
                        CrustType::Continental => {
                            s * (4.5 + ridge_mod * 5.0) * relief_scale as f32 * epoch_weight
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

            // Seamless cross-face thermal relaxation.
            elevations = Self::diffuse_scalar_field(&elevations, &dirs, resolution, 0.85);
        }

        // Particle-based hydraulic erosion & sediment transport across the sphere.
        on_progress(0.72, "Running hydraulic erosion & sediment transport...");
        Self::run_hydraulic_erosion(&mut elevations, resolution, seed_noise, &mut rng);

        // Seamless final smoothing pass to remove any grid artifacts.
        elevations = Self::diffuse_scalar_field(&elevations, &dirs, resolution, 0.88);

        on_progress(0.84, "Filling ocean basins to target hydrosphere...");
        let mut sorted = elevations.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let target_idx = ((config.water_coverage_target.clamp(0.0, 0.99) * sorted.len() as f64)
            as usize)
            .min(sorted.len() - 1);
        let sea_level = sorted[target_idx];

        for e in &mut elevations {
            *e -= sea_level;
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
        };

        if world.config.water_coverage_target >= 0.12 {
            on_progress(0.93, "Carving early river drainage & basin lakes...");
            world.seed_natural_rivers(22);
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
            // Project slightly outside face bounds onto sphere so neighbors wrap smoothly across cube edges.
            let p_c = face_uv_to_sphere(face, u, v);
            let p_step = face_uv_to_sphere(
                face,
                u.clamp(-0.99, 0.99) + du * 0.5,
                v.clamp(-0.99, 0.99) + dv * 0.5,
            );
            (p_c + (p_step - p_c) * 2.0).normalize()
        }
    }

    /// Simulates water droplet hydraulic erosion & sediment deposition directly on the cubed sphere.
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

                // Estimate gradient on local tangent plane
                let ref_up = if pos.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
                let tu = pos.cross(ref_up).normalize();
                let tv = pos.cross(tu).normalize();

                let h_u1 = elevations[Self::dir_to_cell_index((pos + tu * step_rad).normalize(), resolution)] as f64;
                let h_u0 = elevations[Self::dir_to_cell_index((pos - tu * step_rad).normalize(), resolution)] as f64;
                let h_v1 = elevations[Self::dir_to_cell_index((pos + tv * step_rad).normalize(), resolution)] as f64;
                let h_v0 = elevations[Self::dir_to_cell_index((pos - tv * step_rad).normalize(), resolution)] as f64;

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

    /// Cross-face seamless scalar diffusion (wraps smoothly across all 12 cube edges).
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
                base_thickness_km: if is_continental { 36.0 } else { 7.5 },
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

    pub fn sample(&self, dir: DVec3) -> &TectonicCell {
        let idx = Self::dir_to_cell_index(dir, self.resolution);
        &self.cells[idx]
    }

    /// Smoothly interpolates `(elevation_km, stress, water_flow)` using C1 Hermite blending
    /// across face coordinates and across cube edges to eliminate blocky artifacts.
    pub fn sample_bicubic_or_smooth(&self, dir: DVec3) -> (f32, f32, f32) {
        let (face, u, v) = sphere_to_face_uv(dir);
        let res = self.resolution as f64;
        let gx = (u + 1.0) * 0.5 * res - 0.5;
        let gy = (v + 1.0) * 0.5 * res - 0.5;
        let x0 = gx.floor() as isize;
        let y0 = gy.floor() as isize;

        let fx = (gx - x0 as f64) as f32;
        let fy = (gy - y0 as f64) as f32;
        // C1 smoothstep weights remove linear facet creases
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

        (
            bilerp(c00.elevation_km, c10.elevation_km, c01.elevation_km, c11.elevation_km),
            bilerp(c00.stress, c10.stress, c01.stress, c11.stress),
            bilerp(c00.water_flow, c10.water_flow, c01.water_flow, c11.water_flow),
        )
    }

    pub fn snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            cells: self.cells.clone(),
            sea_level_offset_km: self.sea_level_offset_km,
        }
    }

    pub fn restore(&mut self, snap: WorldSnapshot) {
        if snap.cells.len() == self.cells.len() {
            self.cells = snap.cells;
            self.sea_level_offset_km = snap.sea_level_offset_km;
        }
    }

    /// Raise or lower terrain smoothly within `radius_rad` of `center_dir`.
    pub fn paint_elevation(
        &mut self,
        center_dir: DVec3,
        radius_rad: f64,
        delta_km: f32,
        falloff_power: f32,
    ) {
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
                        let t = (1.0 - (dist / radius_rad)).clamp(0.0, 1.0) as f32;
                        let w = t.powf(falloff_power.max(0.5));
                        let idx = f_idx * face_stride + y * res + x;
                        self.cells[idx].elevation_km += delta_km * w;
                        if self.cells[idx].elevation_km > 0.0 && delta_km > 0.0 {
                            self.cells[idx].crust_type = CrustType::Continental;
                        }
                    }
                }
            }
        }
    }

    /// Mountain Range tool: builds jagged ridged peaks along the brush spine.
    pub fn paint_mountain_range(&mut self, center_dir: DVec3, radius_rad: f64, strength_km: f32) {
        let cos_limit = radius_rad.cos();
        let res = self.resolution;
        let face_stride = res * res;
        let seed = self.config.seed.wrapping_add(509);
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
                        let t = (1.0 - (dist / radius_rad)).clamp(0.0, 1.0) as f32;
                        let ridge = ridged_fbm_3d(dir * 14.0, seed, 4) as f32;
                        let idx = f_idx * face_stride + y * res + x;
                        self.cells[idx].elevation_km +=
                            strength_km * t * t * (0.35 + ridge * 1.15);
                        self.cells[idx].crust_type = CrustType::Continental;
                    }
                }
            }
        }
    }

    /// Smooth tool: cross-face Laplacian smoothing inside the brush radius.
    pub fn paint_smooth(&mut self, center_dir: DVec3, radius_rad: f64, strength_01: f32) {
        let cos_limit = radius_rad.cos();
        let res = self.resolution;
        let face_stride = res * res;
        let prev: Vec<f32> = self.cells.iter().map(|c| c.elevation_km).collect();
        let s = strength_01.clamp(0.05, 0.95);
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
                        let falloff = (1.0 - (dist / radius_rad)).clamp(0.0, 1.0) as f32;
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

    /// Flatten tool: blends terrain toward `target_elev_km` inside the brush radius.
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
        let s = strength_01.clamp(0.05, 1.0);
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
                        let falloff = (1.0 - (dist / radius_rad)).clamp(0.0, 1.0) as f32;
                        let idx = f_idx * face_stride + y * res + x;
                        let cur = self.cells[idx].elevation_km;
                        self.cells[idx].elevation_km = cur + (target_elev_km - cur) * s * falloff;
                    }
                }
            }
        }
    }

    /// River tool: traces steepest descent from `start_dir` until reaching ocean or carving a realistic lake basin.
    pub fn carve_river_from_source(&mut self, start_dir: DVec3) {
        let mut cur_dir = start_dir.normalize();
        let step_rad = (2.0 / self.resolution as f64) * 0.9;
        let mut visited = Vec::new();

        for step in 0..160 {
            let cur_idx = Self::dir_to_cell_index(cur_dir, self.resolution);
            if visited.contains(&cur_idx) {
                self.paint_lake_hollow(cur_dir, step_rad * 2.6);
                break;
            }
            visited.push(cur_idx);

            let flow = (0.45 + (step as f32 / 60.0)).min(1.0);
            self.cells[cur_idx].water_flow = self.cells[cur_idx].water_flow.max(flow);
            self.cells[cur_idx].elevation_km -= 0.09 * flow;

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
                    self.paint_lake_hollow(cur_dir, step_rad * 2.8);
                    break;
                }
            }
        }
    }

    /// Carves a realistic bathymetric bowl for basin lakes (deepest at center, shallow toward shore).
    fn paint_lake_hollow(&mut self, center_dir: DVec3, radius_rad: f64) {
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
                        let t = (1.0 - (dist / radius_rad)).clamp(0.0, 1.0) as f32;
                        let idx = f_idx * face_stride + y * res + x;
                        self.cells[idx].water_flow = self.cells[idx].water_flow.max(0.75 + 0.25 * t);
                        self.cells[idx].elevation_km -= 0.45 * t * t;
                    }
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
        world.paint_elevation(DVec3::Y, 0.3, 5.0, 2.0);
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
}
