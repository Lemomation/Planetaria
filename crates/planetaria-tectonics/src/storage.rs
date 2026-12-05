use crate::TectonicWorld;
use directories::ProjectDirs;
use planetaria_core::PlanetArchetype;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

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

    let encoded = bincode::serialize(world).map_err(|e| format!("Serialize error: {e}"))?;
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

pub fn load_world(id: &str) -> Result<TectonicWorld, String> {
    let data_path = worlds_dir().join(format!("{id}.planet"));
    let bytes = fs::read(&data_path).map_err(|e| format!("Read error: {e}"))?;
    bincode::deserialize(&bytes).map_err(|e| format!("Deserialize error: {e}"))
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
