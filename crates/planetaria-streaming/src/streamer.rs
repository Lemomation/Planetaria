use glam::DVec3;
use planetaria_core::{face_uv_to_sphere, CubeFace, PlanetArchetype, TileId};
use planetaria_tectonics::{BoundaryKind, CrustType, TectonicWorld};
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;

pub const TILE_TEX_SIZE: usize = 96;
pub const TILE_MESH_GRID: usize = 17;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileColorMode {
    Terrain,
    Plates,
    Stress,
}

#[derive(Debug, Clone)]
pub struct TilePayload {
    pub id: TileId,
    pub generation: u64,
    pub rgba: Vec<u8>,
    pub elevations_km: Vec<f32>,
    pub byte_size: usize,
}

struct CachedTile {
    payload: Arc<TilePayload>,
    last_used_tick: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StreamingStats {
    pub visible_leaves: usize,
    pub cached_tiles: usize,
    pub cached_bytes: usize,
    pub pending_tiles: usize,
    pub max_active_lod: u8,
}

/// Returns `(u_min, u_max, v_min, v_max)` in `[-1.0, 1.0]` for a quadtree tile.
pub fn tile_uv_bounds(id: TileId) -> (f64, f64, f64, f64) {
    let n = (1u32 << id.lod) as f64;
    let step = 2.0 / n;
    let u0 = -1.0 + id.x as f64 * step;
    let u1 = u0 + step;
    let v0 = -1.0 + id.y as f64 * step;
    let v1 = v0 + step;
    (u0, u1, v0, v1)
}

pub fn parent_tile(id: TileId) -> Option<TileId> {
    if id.lod == 0 {
        None
    } else {
        Some(TileId {
            face: id.face,
            lod: id.lod - 1,
            x: id.x >> 1,
            y: id.y >> 1,
        })
    }
}

/// Hierarchical spherical quadtree tile streamer (`LOD 0..10`) with async generation and LRU eviction.
pub struct TileStreamer {
    world: Arc<TectonicWorld>,
    color_mode: TileColorMode,
    generation: u64,
    cache: HashMap<TileId, CachedTile>,
    pending: HashSet<TileId>,
    tx: Sender<TilePayload>,
    rx: Receiver<TilePayload>,
    tick: u64,
    max_cache_bytes: usize,
    total_cached_bytes: usize,
    max_lod: u8,
    last_stats: StreamingStats,
}

impl TileStreamer {
    pub fn new(world: Arc<TectonicWorld>, max_cache_bytes: usize) -> Self {
        let (tx, rx) = mpsc::channel();
        let mut streamer = Self {
            world,
            color_mode: TileColorMode::Terrain,
            generation: 1,
            cache: HashMap::new(),
            pending: HashSet::new(),
            tx,
            rx,
            tick: 0,
            max_cache_bytes: max_cache_bytes.max(4 * 1024 * 1024),
            total_cached_bytes: 0,
            max_lod: 10,
            last_stats: StreamingStats::default(),
        };
        for face in CubeFace::ALL {
            let id = TileId {
                face,
                lod: 0,
                x: 0,
                y: 0,
            };
            let payload = synthesize_tile(&streamer.world, id, streamer.color_mode, 1);
            streamer.insert_cached(payload);
        }
        streamer
    }

    pub fn update_world(&mut self, world: Arc<TectonicWorld>, color_mode: TileColorMode) {
        self.world = world;
        self.color_mode = color_mode;
        self.generation += 1;
        self.pending.clear();
        for face in CubeFace::ALL {
            let id = TileId {
                face,
                lod: 0,
                x: 0,
                y: 0,
            };
            let payload = synthesize_tile(&self.world, id, self.color_mode, self.generation);
            self.insert_cached(payload);
        }
    }

    pub fn set_color_mode(&mut self, color_mode: TileColorMode) {
        if self.color_mode != color_mode {
            let w = Arc::clone(&self.world);
            self.update_world(w, color_mode);
        }
    }

    pub fn stats(&self) -> StreamingStats {
        self.last_stats
    }

    pub fn frame_step(
        &mut self,
        cam_pos: DVec3,
        fov_scale: f64,
    ) -> Vec<(TileId, Arc<TilePayload>, [f32; 4])> {
        self.tick += 1;

        while let Ok(tile) = self.rx.try_recv() {
            self.pending.remove(&tile.id);
            if tile.generation == self.generation {
                self.insert_cached(tile);
            }
        }

        let leaves = self.select_leaves(cam_pos, fov_scale);
        let mut max_active_lod = 0u8;
        let mut to_request = Vec::new();
        let mut render_list = Vec::with_capacity(leaves.len());

        for leaf in &leaves {
            max_active_lod = max_active_lod.max(leaf.lod);
            let need_fresh = match self.cache.get(leaf) {
                Some(entry) => entry.payload.generation != self.generation,
                None => true,
            };
            if need_fresh && !self.pending.contains(leaf) {
                to_request.push(*leaf);
            }

            if let Some((payload, uv_rect)) = self.resolve_tile_or_ancestor(*leaf) {
                render_list.push((*leaf, payload, uv_rect));
            }
        }

        // Prioritize coarsest & closest tiles first
        to_request.sort_by_key(|id| id.lod);
        for id in to_request.into_iter().take(16) {
            if self.pending.len() >= 32 {
                break;
            }
            self.pending.insert(id);
            let world = Arc::clone(&self.world);
            let mode = self.color_mode;
            let gen = self.generation;
            let tx = self.tx.clone();
            rayon::spawn(move || {
                let payload = synthesize_tile(&world, id, mode, gen);
                let _ = tx.send(payload);
            });
        }

        self.evict_lru();

        self.last_stats = StreamingStats {
            visible_leaves: leaves.len(),
            cached_tiles: self.cache.len(),
            cached_bytes: self.total_cached_bytes,
            pending_tiles: self.pending.len(),
            max_active_lod,
        };

        render_list
    }

    fn insert_cached(&mut self, payload: TilePayload) {
        let id = payload.id;
        let new_bytes = payload.byte_size;
        if let Some(old) = self.cache.remove(&id) {
            self.total_cached_bytes =
                self.total_cached_bytes.saturating_sub(old.payload.byte_size);
        }
        self.total_cached_bytes += new_bytes;
        self.cache.insert(
            id,
            CachedTile {
                payload: Arc::new(payload),
                last_used_tick: self.tick,
            },
        );
    }

    fn evict_lru(&mut self) {
        if self.total_cached_bytes <= self.max_cache_bytes {
            return;
        }
        let mut evict_candidates: Vec<(TileId, u64)> = self
            .cache
            .iter()
            .filter(|(id, _)| id.lod > 0)
            .map(|(id, c)| (*id, c.last_used_tick))
            .collect();
        evict_candidates.sort_by_key(|&(_, t)| t);

        for (id, _) in evict_candidates {
            if self.total_cached_bytes <= self.max_cache_bytes {
                break;
            }
            if let Some(removed) = self.cache.remove(&id) {
                self.total_cached_bytes = self
                    .total_cached_bytes
                    .saturating_sub(removed.payload.byte_size);
            }
        }
    }

    fn resolve_tile_or_ancestor(&mut self, leaf: TileId) -> Option<(Arc<TilePayload>, [f32; 4])> {
        let mut cur = Some(leaf);
        while let Some(id) = cur {
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.last_used_tick = self.tick;
                let diff = leaf.lod - id.lod;
                let scale = 1.0 / ((1u32 << diff) as f32);
                let mask = (1u32 << diff) - 1;
                let ox = (leaf.x & mask) as f32 * scale;
                let oy = (leaf.y & mask) as f32 * scale;
                return Some((Arc::clone(&entry.payload), [ox, oy, scale, scale]));
            }
            cur = parent_tile(id);
        }
        None
    }

    fn select_leaves(&self, cam_pos: DVec3, fov_scale: f64) -> Vec<TileId> {
        let mut leaves = Vec::new();
        for face in CubeFace::ALL {
            self.visit_quadtree(
                TileId {
                    face,
                    lod: 0,
                    x: 0,
                    y: 0,
                },
                cam_pos,
                fov_scale,
                &mut leaves,
            );
        }
        leaves
    }

    fn visit_quadtree(
        &self,
        id: TileId,
        cam_pos: DVec3,
        fov_scale: f64,
        out: &mut Vec<TileId>,
    ) {
        let (u0, u1, v0, v1) = tile_uv_bounds(id);
        let uc = 0.5 * (u0 + u1);
        let vc = 0.5 * (v0 + v1);
        let center = face_uv_to_sphere(id.face, uc, vc);
        let corner = face_uv_to_sphere(id.face, u0, v0);

        // Safe spherical horizon culling with generous margin so visible tiles never pop out as black holes
        let cam_dir = cam_pos.normalize();
        let cam_dist = cam_pos.length().max(1.02);
        let horizon_angle = (1.0 / cam_dist).clamp(-1.0, 1.0).acos();
        let tile_ang = center.dot(corner).clamp(-1.0, 1.0).acos();
        let center_ang = center.dot(cam_dir).clamp(-1.0, 1.0).acos();
        if id.lod > 1 && center_ang > horizon_angle + tile_ang + 0.45 {
            return;
        }

        let dist = (cam_pos - center).length().max(0.01);
        let chord = 1.45 / ((1u32 << id.lod) as f64);
        let should_split = id.lod < self.max_lod && ((chord * fov_scale) / dist) > 0.38;

        if should_split {
            let next_lod = id.lod + 1;
            let bx = id.x * 2;
            let by = id.y * 2;
            for dy in 0..2 {
                for dx in 0..2 {
                    self.visit_quadtree(
                        TileId {
                            face: id.face,
                            lod: next_lod,
                            x: bx + dx,
                            y: by + dy,
                        },
                        cam_pos,
                        fov_scale,
                        out,
                    );
                }
            }
        } else {
            out.push(id);
        }
    }
}

/// Synthesizes a clean cartographic tile texture & elevation grid directly from the world's
/// C2 B-spline surface plus ONLY user-clicked fine-detail sectors, with directional hillshading.
pub fn synthesize_tile(
    world: &TectonicWorld,
    id: TileId,
    mode: TileColorMode,
    generation: u64,
) -> TilePayload {
    let (u0, u1, v0, v1) = tile_uv_bounds(id);
    let n_tex = TILE_TEX_SIZE;
    let is_fluid = world.config.archetype == PlanetArchetype::GasGiant;

    let mut samples = Vec::with_capacity(n_tex * n_tex);
    for py in 0..n_tex {
        let tv = (py as f64 + 0.5) / n_tex as f64;
        let v = v0 + (v1 - v0) * tv;
        for px in 0..n_tex {
            let tu = (px as f64 + 0.5) / n_tex as f64;
            let u = u0 + (u1 - u0) * tu;
            let dir = face_uv_to_sphere(id.face, u, v);
            let (elev_km, stress, water_flow) = world.sample_bicubic_or_smooth(dir);
            let cell = world.sample(dir);
            samples.push((elev_km, stress, water_flow, cell.plate_id, cell.crust_type, cell.boundary));
        }
    }

    // Approximate km per texel for scale-consistent hillshade across LODs
    let approx_tile_km = (world.config.radius_km * 1.57) / ((1u32 << id.lod) as f64);
    let texel_km = (approx_tile_km / n_tex as f64).max(0.5) as f32;

    let mut rgba = Vec::with_capacity(n_tex * n_tex * 4);
    for py in 0..n_tex {
        let ym = py.saturating_sub(1);
        let yp = (py + 1).min(n_tex - 1);
        for px in 0..n_tex {
            let xm = px.saturating_sub(1);
            let xp = (px + 1).min(n_tex - 1);
            let idx = py * n_tex + px;
            let (elev_km, stress, water_flow, plate_id, crust_type, boundary) = samples[idx];

            let h_l = samples[py * n_tex + xm].0;
            let h_r = samples[py * n_tex + xp].0;
            let h_d = samples[ym * n_tex + px].0;
            let h_u = samples[yp * n_tex + px].0;

            let is_shoreline = !is_fluid
                && ((elev_km >= 0.0 && (h_l < 0.0 || h_r < 0.0 || h_d < 0.0 || h_u < 0.0))
                    || (elev_km < 0.0 && (h_l >= 0.0 || h_r >= 0.0 || h_d >= 0.0 || h_u >= 0.0)));

            let mut rgb = match mode {
                TileColorMode::Terrain => {
                    let mut c = tile_terrain_color(
                        world.config.archetype,
                        crust_type,
                        elev_km,
                        water_flow,
                    );
                    if !is_fluid && elev_km > 0.0 {
                        let gx = (h_r - h_l) / (2.0 * texel_km);
                        let gy = (h_u - h_d) / (2.0 * texel_km);
                        let light = (1.0 + (-gx * 0.7 + gy * 0.7) * 5.2).clamp(0.62, 1.32);
                        c = [c[0] * light, c[1] * light, c[2] * light];
                    }
                    if is_shoreline {
                        c = [c[0] * 0.72 + 0.06, c[1] * 0.78 + 0.08, c[2] * 0.82 + 0.08];
                    }
                    c
                }
                TileColorMode::Plates => {
                    let c = world.plates[plate_id as usize].color;
                    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
                }
                TileColorMode::Stress => tile_stress_color(boundary, stress),
            };

            rgb[0] = rgb[0].clamp(0.0, 1.0);
            rgb[1] = rgb[1].clamp(0.0, 1.0);
            rgb[2] = rgb[2].clamp(0.0, 1.0);

            let elev_byte = (((elev_km + 10.0) / 20.0).clamp(0.0, 1.0) * 255.0) as u8;
            rgba.push((rgb[0] * 255.0) as u8);
            rgba.push((rgb[1] * 255.0) as u8);
            rgba.push((rgb[2] * 255.0) as u8);
            rgba.push(elev_byte);
        }
    }

    let mut elevations_km = Vec::with_capacity(TILE_MESH_GRID * TILE_MESH_GRID);
    for gy in 0..TILE_MESH_GRID {
        let tv = gy as f64 / (TILE_MESH_GRID - 1) as f64;
        let v = v0 + (v1 - v0) * tv;
        for gx in 0..TILE_MESH_GRID {
            let tu = gx as f64 / (TILE_MESH_GRID - 1) as f64;
            let u = u0 + (u1 - u0) * tu;
            let dir = face_uv_to_sphere(id.face, u, v);
            let (base_elev, _, _) = world.sample_bicubic_or_smooth(dir);
            elevations_km.push(if is_fluid { 0.0 } else { base_elev });
        }
    }

    let byte_size = rgba.len() + elevations_km.len() * std::mem::size_of::<f32>();
    TilePayload {
        id,
        generation,
        rgba,
        elevations_km,
        byte_size,
    }
}

fn tile_terrain_color(
    archetype: PlanetArchetype,
    crust: CrustType,
    elev_km: f32,
    water_flow: f32,
) -> [f32; 3] {
    if crust == CrustType::FluidBand {
        let t = (elev_km * 0.5 + 0.5).clamp(0.0, 1.0);
        return [0.56 + 0.34 * t, 0.40 + 0.38 * t, 0.25 + 0.30 * t];
    }

    if elev_km < 0.0 {
        if elev_km > -0.45 {
            let t = (1.0 + elev_km / 0.45).clamp(0.0, 1.0);
            return [0.10 + 0.12 * t, 0.34 + 0.20 * t, 0.54 + 0.16 * t];
        }
        let t = (1.0 + elev_km / 6.5).clamp(0.0, 1.0);
        return [0.04 + 0.07 * t, 0.13 + 0.21 * t, 0.30 + 0.24 * t];
    }

    let mut land = match archetype {
        PlanetArchetype::SubEarth => {
            let t = (elev_km / 6.0).clamp(0.0, 1.0);
            [0.52 + 0.28 * t, 0.28 + 0.22 * t, 0.18 + 0.16 * t]
        }
        PlanetArchetype::IceWorld => {
            let t = (elev_km / 5.0).clamp(0.0, 1.0);
            [0.68 + 0.25 * t, 0.78 + 0.18 * t, 0.88 + 0.10 * t]
        }
        _ => {
            if elev_km < 0.65 {
                let t = (elev_km / 0.65).clamp(0.0, 1.0);
                [0.24 + 0.14 * t, 0.48 + 0.06 * t, 0.23 - 0.02 * t]
            } else if elev_km < 2.6 {
                let t = ((elev_km - 0.65) / 1.95).clamp(0.0, 1.0);
                [0.38 + 0.22 * t, 0.52 - 0.08 * t, 0.22 + 0.10 * t]
            } else {
                let t = ((elev_km - 2.6) / 3.6).clamp(0.0, 1.0);
                [0.60 + 0.34 * t, 0.46 + 0.46 * t, 0.36 + 0.56 * t]
            }
        }
    };

    if water_flow > 0.05 {
        let w = (water_flow * 0.90).clamp(0.0, 0.94);
        let river_col = [0.13, 0.46, 0.76];
        land = [
            land[0] * (1.0 - w) + river_col[0] * w,
            land[1] * (1.0 - w) + river_col[1] * w,
            land[2] * (1.0 - w) + river_col[2] * w,
        ];
    }
    land
}

fn tile_stress_color(boundary: BoundaryKind, stress: f32) -> [f32; 3] {
    match boundary {
        BoundaryKind::Interior => [0.20, 0.23, 0.27],
        BoundaryKind::Convergent => [0.92, 0.22 + 0.20 * (1.0 - stress.abs()), 0.18],
        BoundaryKind::Divergent => [0.18, 0.74, 0.90],
        BoundaryKind::Transform => [0.88, 0.74, 0.22],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use planetaria_core::PlanetConfig;

    #[test]
    fn streamer_respects_cache_budget_and_loads_leaves() {
        let world = Arc::new(TectonicWorld::generate(PlanetConfig::default(), 24));
        let mut streamer = TileStreamer::new(world, 6 * 1024 * 1024);
        let leaves = streamer.frame_step(DVec3::new(0.0, 0.0, 1.35), 1.0);
        assert!(!leaves.is_empty());
        let stats = streamer.stats();
        assert!(stats.cached_bytes <= 6 * 1024 * 1024);
    }
}
