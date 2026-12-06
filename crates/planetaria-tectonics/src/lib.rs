pub mod climate;
pub mod noise;
pub mod sim;
pub mod storage;
pub mod timeline;

pub use climate::{
    classify_biome, BiomeId, ClimateCell, ClimateEngine, ClimateField, ClimateParams,
};
pub use sim::{
    lat_lon_to_sphere, sector_cols_for_band, sector_lat_lon_bounds, BoundaryKind, CrustType,
    DirtyFaceRects, LakeBasin, RiverPath, TectonicCell, TectonicPlate, TectonicWorld,
    WorldSnapshot, LOCAL_SECTOR_LOD, LOCAL_SECTOR_RES, SECTOR_LAT_BANDS,
};
pub use storage::{
    delete_world, format_bytes, list_worlds, load_world, load_world_checked, save_world,
    upgrade_legacy_world, worlds_dir, LoadWorldError, WorldSummary,
};
pub use timeline::{DriftEpoch, TectonicTimeline, EPOCH_STEP_MA, TIMELINE_EPOCHS, TIMELINE_RES};
