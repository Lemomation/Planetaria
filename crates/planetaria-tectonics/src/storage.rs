use crate::sim::{LakeBasin, LocalSector, RiverPath, TectonicCell, TectonicPlate};
use crate::{ClimateField, TectonicTimeline, TectonicWorld};
use directories::ProjectDirs;
use planetaria_core::{DifferentiationProfile, PlanetArchetype, PlanetConfig, TileId};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

const PLANET_MAGIC_V2: &[u8; 8] = b"PLNT\x02\x00\x00\x00";
const PLANET_MAGIC_V3: &[u8; 8] = b"PLNT\x03\x00\x00\x00";

#[derive(Deserialize)]
struct LegacyTectonicWorldV2 {
    config: PlanetConfig,
    differentiation: DifferentiationProfile,
    resolution: usize,
    heights_km: Vec<f32>,
    macro_res: usize,
    cells: Vec<TectonicCell>,
    plates: Vec<TectonicPlate>,
    sea_level_offset_km: f32,
    #[serde(default)]
    local_sectors: HashMap<TileId, LocalSector>,
    #[serde(default)]
    rivers: Vec<RiverPath>,
    #[serde(default)]
    lakes: Vec<LakeBasin>,
}

impl LegacyTectonicWorldV2 {
    fn into_v3(self) -> TectonicWorld {
        let archetype = self.config.archetype;
        let mut world = TectonicWorld {
            config: self.config,
            differentiation: self.differentiation,
            resolution: self.resolution,
            heights_km: self.heights_km,
            macro_res: self.macro_res,
            cells: self.cells,
            plates: self.plates,
            sea_level_offset_km: self.sea_level_offset_km,
            local_sectors: self.local_sectors,
            rivers: self.rivers,
            lakes: self.lakes,
            climate: ClimateField::empty(self.macro_res, archetype),
        };
        world.recompute_climate();
        world
    }
}

#[derive(Debug, Clone)]
pub enum LoadWorldError {
    Io(String),
    LegacyFormat {
        id: String,
        summary: Option<Box<WorldSummary>>,
        message: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSummary {
    pub id: String,
    pub name: String,
    pub archetype: PlanetArchetype,
    pub seed: u64,
    pub radius_km: f64,
    pub surface_gravity_ms2: f64,
    pub mean_density_g_cm3: f64,
    pub plate_count: usize,
    pub water_coverage_target: f64,
    #[serde(default)]
    pub notes: String,
    pub file_size_bytes: u64,
    pub modified_unix_secs: u64,
}

/// Persistent worlds directory (`%APPDATA%\Lemomation\Planetaria\data\worlds` on Windows).
pub fn worlds_dir() -> PathBuf {
    let base = if let Some(dirs) = ProjectDirs::from("com", "Lemomation", "Planetaria") {
        dirs.data_local_dir().to_path_buf()
    } else {
        PathBuf::from("planetaria_data")
    };
    let dir = base.join("worlds");
    let _ = fs::create_dir_all(&dir);
    dir
}

fn sanitize_slug(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "planet".to_string()
    } else {
        trimmed.to_string()
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn save_world(existing_id: Option<&str>, world: &TectonicWorld) -> Result<WorldSummary, String> {
    let dir = worlds_dir();
    let now = now_unix_secs();
    let id = match existing_id {
        Some(id) if !id.is_empty() => id.to_string(),
        _ => format!("{}_{}", sanitize_slug(&world.config.name), now),
    };

    let data_path = dir.join(format!("{id}.planet"));
    let meta_path = dir.join(format!("{id}.meta.json"));

    let payload = bincode::serialize(world).map_err(|e| format!("Serialize error: {e}"))?;
    let mut encoded = Vec::with_capacity(PLANET_MAGIC_V3.len() + payload.len());
    encoded.extend_from_slice(PLANET_MAGIC_V3);
    encoded.extend_from_slice(&payload);
    fs::write(&data_path, &encoded).map_err(|e| format!("Write error: {e}"))?;

    let summary = WorldSummary {
        id: id.clone(),
        name: world.config.name.clone(),
        archetype: world.config.archetype,
        seed: world.config.seed,
        radius_km: world.config.radius_km,
        surface_gravity_ms2: world.differentiation.surface_gravity_ms2,
        mean_density_g_cm3: world.differentiation.mean_density_g_cm3,
        plate_count: world.plates.len(),
        water_coverage_target: world.config.water_coverage_target,
        notes: world.config.notes.clone(),
        file_size_bytes: encoded.len() as u64,
        modified_unix_secs: now,
    };

    let meta_json =
        serde_json::to_string_pretty(&summary).map_err(|e| format!("Meta JSON error: {e}"))?;
    fs::write(&meta_path, meta_json).map_err(|e| format!("Meta write error: {e}"))?;

    Ok(summary)
}

pub fn list_worlds() -> Vec<WorldSummary> {
    let dir = worlds_dir();
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut list = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            if let Ok(text) = fs::read_to_string(&path) {
                if let Ok(summary) = serde_json::from_str::<WorldSummary>(&text) {
                    if dir.join(format!("{}.planet", summary.id)).exists() {
                        list.push(summary);
                    }
                }
            }
        }
    }
    list.sort_by_key(|a| std::cmp::Reverse(a.modified_unix_secs));
    list
}

pub fn load_world_checked(id: &str) -> Result<TectonicWorld, LoadWorldError> {
    let dir = worlds_dir();
    let data_path = dir.join(format!("{id}.planet"));
    let meta_path = dir.join(format!("{id}.meta.json"));
    let bytes = fs::read(&data_path).map_err(|e| LoadWorldError::Io(format!("Read error: {e}")))?;

    let summary = fs::read_to_string(&meta_path)
        .ok()
        .and_then(|s| serde_json::from_str::<WorldSummary>(&s).ok())
        .map(Box::new);

    if bytes.starts_with(PLANET_MAGIC_V3) {
        return bincode::deserialize(&bytes[PLANET_MAGIC_V3.len()..])
            .map_err(|e| LoadWorldError::Io(format!("Corrupted save header: {e}")));
    }

    if bytes.starts_with(PLANET_MAGIC_V2) {
        return bincode::deserialize::<LegacyTectonicWorldV2>(&bytes[PLANET_MAGIC_V2.len()..])
            .map(LegacyTectonicWorldV2::into_v3)
            .map_err(|e| LoadWorldError::Io(format!("Corrupted v2 save header: {e}")));
    }

    // Fallback: older pre-v0.10.0 raw bincode format (schema changed across v0.2..v0.9).
    if let Ok(world) = bincode::deserialize::<TectonicWorld>(&bytes) {
        return Ok(world);
    }

    Err(LoadWorldError::LegacyFormat {
        id: id.to_string(),
        summary,
        message: "World uses a legacy pre-v0.10.0 binary layout.".to_string(),
    })
}

pub fn load_world(id: &str) -> Result<TectonicWorld, String> {
    load_world_checked(id).map_err(|e| match e {
        LoadWorldError::Io(s) => s,
        LoadWorldError::LegacyFormat { message, .. } => message,
    })
}

/// Regenerates a legacy saved world cleanly from its preserved `.meta.json` parameters & notes
/// using the new `512x512x6` engine and overwrites its save in versioned `PLNTv2` format.
pub fn upgrade_legacy_world(summary: &WorldSummary) -> Result<TectonicWorld, String> {
    let mut cfg = PlanetConfig::preset(summary.archetype, summary.seed);
    cfg.name = summary.name.clone();
    cfg.radius_km = summary.radius_km;
    cfg.plate_count = summary.plate_count.clamp(4, 48);
    cfg.water_coverage_target = summary.water_coverage_target;
    cfg.notes = summary.notes.clone();

    let timeline = TectonicTimeline::simulate_with_progress(cfg, |_, _| {});
    let last = timeline.epochs.len().saturating_sub(1);
    let world = TectonicWorld::from_timeline_epoch(&timeline, last, 512, |_, _| {});
    save_world(Some(&summary.id), &world)?;
    Ok(world)
}

pub fn delete_world(id: &str) -> Result<(), String> {
    let dir = worlds_dir();
    let _ = fs::remove_file(dir.join(format!("{id}.planet")));
    let _ = fs::remove_file(dir.join(format!("{id}.meta.json")));
    Ok(())
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}
