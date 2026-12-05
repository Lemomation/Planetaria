use crate::noise::fbm_3d;
use glam::DVec3;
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
        let resolution = resolution.max(16);
        let differentiation = DifferentiationProfile::from_config(&config);
        let mut rng = SplitMix64::new(config.seed);

        if differentiation.tectonic_regime == TectonicRegime::FluidEnvelope {
            return Self::generate_gas_giant(config, differentiation, resolution, &mut rng);
        }

        let plate_count = config.plate_count.clamp(4, 48);
        let plates = Self::generate_plates(&config, plate_count, &mut rng);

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

        // Assign each cell to a plate via domain-warped spherical Voronoi.
        let seed_noise = config.seed;
        let plate_ids: Vec<u16> = dirs
            .par_iter()
            .map(|&dir| {
                let warp = DVec3::new(
                    fbm_3d(dir * 3.2, seed_noise + 11, 3),
                    fbm_3d(dir * 3.2, seed_noise + 23, 3),
                    fbm_3d(dir * 3.2, seed_noise + 37, 3),
                ) * 0.16;
                let warped = (dir + warp).normalize();
                let mut best_id = 0u16;
                let mut best_dot = f64::NEG_INFINITY;
                for plate in &plates {
                    let d = warped.dot(plate.seed_dir);
                    if d > best_dot {
                        best_dot = d;
                        best_id = plate.id;
                    }
                }
                best_id
            })
            .collect();

        // Compute boundary classification & stress on each cell.
        let active_tectonics =
            differentiation.tectonic_regime == TectonicRegime::ActivePlateTectonics;
        let mut boundaries = vec![BoundaryKind::Interior; total_cells];
        let mut stress_raw = vec![0.0f32; total_cells];

        let step_uv = 2.0 / resolution as f64;
        for face in CubeFace::ALL {
            let f_idx = face.index();
            for y in 0..resolution {
                let v = (y as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                for x in 0..resolution {
                    let u = (x as f64 + 0.5) / resolution as f64 * 2.0 - 1.0;
                    let idx = f_idx * resolution * resolution + y * resolution + x;
                    let p_id = plate_ids[idx];
                    let dir = dirs[idx];
                    let vel_a = plates[p_id as usize].euler_pole.cross(dir);

                    let neighbor_offsets = [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)];
                    let mut max_abs_stress = 0.0f64;
                    let mut signed_stress = 0.0f64;
                    let mut kind = BoundaryKind::Interior;

                    for (du, dv) in neighbor_offsets {
                        let n_dir = face_uv_to_sphere(
                            face,
                            (u + du * step_uv).clamp(-1.0, 1.0),
                            (v + dv * step_uv).clamp(-1.0, 1.0),
                        );
                        let n_idx = Self::dir_to_cell_index(n_dir, resolution);
                        let n_pid = plate_ids[n_idx];
                        if n_pid != p_id {
                            let vel_b = plates[n_pid as usize].euler_pole.cross(n_dir);
                            let rel_v = vel_a - vel_b;
                            let normal = (n_dir - dir).normalize_or_zero();
                            let conv = rel_v.dot(normal);
                            let tangent = (rel_v - normal * conv).length();

                            if active_tectonics {
                                if conv > 0.15 {
                                    if conv > max_abs_stress {
                                        max_abs_stress = conv;
                                        signed_stress = conv.min(1.0);
                                        kind = BoundaryKind::Convergent;
                                    }
                                } else if conv < -0.15 {
                                    if (-conv) > max_abs_stress {
                                        max_abs_stress = -conv;
                                        signed_stress = conv.max(-1.0);
                                        kind = BoundaryKind::Divergent;
                                    }
                                } else if tangent > 0.2 && kind == BoundaryKind::Interior {
                                    kind = BoundaryKind::Transform;
                                    signed_stress = 0.15;
                                }
                            } else {
                                // Stagnant lid: weak ancient suture scar.
                                kind = BoundaryKind::Transform;
                                signed_stress = 0.1;
                            }
                        }
                    }

                    boundaries[idx] = kind;
                    stress_raw[idx] = signed_stress as f32;
                }
            }
        }

        // Diffuse stress 3 passes so mountain belts and trenches have realistic width.
        let mut stress = stress_raw.clone();
        for _ in 0..3 {
            let prev = stress.clone();
            for face in CubeFace::ALL {
                let f_idx = face.index();
                for y in 0..resolution {
                    for x in 0..resolution {
                        let idx = f_idx * resolution * resolution + y * resolution + x;
                        let mut acc = prev[idx] * 0.5;
                        let mut count = 0.5f32;
                        for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                            let nx = x as isize + dx;
                            let ny = y as isize + dy;
                            if nx >= 0
                                && ny >= 0
                                && (nx as usize) < resolution
                                && (ny as usize) < resolution
                            {
                                let n_idx = f_idx * resolution * resolution
                                    + (ny as usize) * resolution
                                    + (nx as usize);
                                acc += prev[n_idx] * 0.125;
                                count += 0.125;
                            }
                        }
                        stress[idx] = (acc / count).clamp(-1.0, 1.0);
                    }
                }
            }
        }

        // Airy isostasy + tectonic relief + craton fBm detail.
        let mantle_density = 3.35f64;
        let relief_scale = differentiation.max_relief_km / 20.0;
        let mut raw_elevations: Vec<f32> = dirs
            .par_iter()
            .enumerate()
            .map(|(i, &dir)| {
                let plate = &plates[plate_ids[i] as usize];
                let isostatic_km = plate.base_thickness_km as f64
                    * (1.0 - (plate.density_g_cm3 as f64 / mantle_density));
                let s = stress[i] as f64;
                let tectonic_delta = if s > 0.0 {
                    // Convergent: continental-continental builds high mountains; oceanic subducts into trenches.
                    match plate.crust_type {
                        CrustType::Continental => s * 6.5 * relief_scale,
                        CrustType::Oceanic => -s * 4.5 * relief_scale,
                        CrustType::FluidBand => 0.0,
                    }
                } else {
                    // Divergent: mid-ocean ridge uplift or continental rift valley.
                    match plate.crust_type {
                        CrustType::Oceanic => (-s) * 2.2 * relief_scale,
                        CrustType::Continental => s * 2.0 * relief_scale,
                        CrustType::FluidBand => 0.0,
                    }
                };

                let detail = fbm_3d(dir * 5.5, seed_noise + 99, 4) * 1.4 * relief_scale;
                (isostatic_km + tectonic_delta + detail) as f32
            })
            .collect();

        // Compute sea level from target water coverage via sorted hypsometric percentile.
        let mut sorted = raw_elevations.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let target_idx = ((config.water_coverage_target.clamp(0.0, 0.99) * sorted.len() as f64)
            as usize)
            .min(sorted.len() - 1);
        let sea_level = sorted[target_idx];

        for e in &mut raw_elevations {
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
                    elevation_km: raw_elevations[i],
                }
            })
            .collect();

        Self {
            config,
            differentiation,
            resolution,
            plates,
            cells,
            sea_level_offset_km: sea_level,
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

    /// Interactive user brush: raise or lower terrain within `radius_rad` of `center_dir`.
    pub fn paint_elevation(&mut self, center_dir: DVec3, radius_rad: f64, delta_km: f32) {
        let cos_limit = radius_rad.cos();
        let res = self.resolution;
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
                        let idx = f_idx * res * res + y * res + x;
                        self.cells[idx].elevation_km += delta_km * falloff * falloff;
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
        world.paint_elevation(DVec3::Y, 0.3, 5.0);
        let after = world.sample(DVec3::Y).elevation_km;
        assert!(after > before + 2.5);
    }
}
