#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod globe_renderer;
mod updater;

use eframe::egui;
use glam::{DVec3, Vec3};
use globe_renderer::{ray_sphere_intersect_cam, GlobeCamera, StreamedGlobeRenderer, ViewMode};
use planetaria_core::{
    dir_to_lat_lon, great_circle_distance_km, random_8digit_seed, DifferentiationProfile,
    PlanetArchetype, PlanetConfig, SplitMix64,
};
use planetaria_tectonics::{
    delete_world, format_bytes, lat_lon_to_sphere, list_worlds, load_world_checked, save_world,
    sector_lat_lon_bounds, upgrade_legacy_world, worlds_dir, BiomeId, DirtyFaceRects,
    LoadWorldError, TectonicTimeline, TectonicWorld, WorldSnapshot, WorldSummary,
    LOCAL_SECTOR_LOD, LOCAL_SECTOR_RES,
};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use updater::{
    cleanup_old_exe, install_downloaded_update, restart_application, spawn_update_check,
    start_download, UpdateStatus,
};

// Palette steered by menu.png + Google Earth dark slate aesthetic
const BG_CHROME: egui::Color32 = egui::Color32::from_rgb(42, 45, 50);
const BG_PANEL: egui::Color32 = egui::Color32::from_rgb(32, 34, 38);
const BG_SPACE: egui::Color32 = egui::Color32::from_rgb(5, 7, 14);
const BG_SEARCH: egui::Color32 = egui::Color32::from_rgb(26, 28, 32);
const TEAL_FILL: egui::Color32 = egui::Color32::from_rgb(38, 96, 115);
const TEAL_BORDER: egui::Color32 = egui::Color32::from_rgb(72, 162, 184);
const GOLD_ACCENT: egui::Color32 = egui::Color32::from_rgb(235, 192, 84);
const TEXT_LIGHT: egui::Color32 = egui::Color32::from_rgb(236, 242, 246);
const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(165, 174, 182);

const APP_ICON_RGBA: &[u8] = include_bytes!("../../../assets/planetaria-icon-128.rgba");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppScreen {
    MainMenu,
    CreateWizard,
    Simulating,
    Timeline,
    Explorer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditorTool {
    Orbit,
    Raise,
    Lower,
    MountainRange,
    Smooth,
    Flatten,
    River,
    RefineSector,
    PaintBiome,
    PaintClimate,
    Measure,
}

impl EditorTool {
    const BASE_TOOLS: [EditorTool; 9] = [
        EditorTool::Orbit,
        EditorTool::Raise,
        EditorTool::Lower,
        EditorTool::MountainRange,
        EditorTool::Smooth,
        EditorTool::Flatten,
        EditorTool::River,
        EditorTool::RefineSector,
        EditorTool::Measure,
    ];

    const CLIMATE_TOOLS: [EditorTool; 2] = [EditorTool::PaintBiome, EditorTool::PaintClimate];

    fn short_label(self) -> &'static str {
        match self {
            EditorTool::Orbit => "Orbit (V)",
            EditorTool::Raise => "Raise (R)",
            EditorTool::Lower => "Lower (L)",
            EditorTool::MountainRange => "Mountains (M)",
            EditorTool::Smooth => "Smooth (S)",
            EditorTool::Flatten => "Flatten (F)",
            EditorTool::River => "River (W)",
            EditorTool::RefineSector => "Refine Tile (D)",
            EditorTool::PaintBiome => "Biome (B)",
            EditorTool::PaintClimate => "Climate (C)",
            EditorTool::Measure => "Measure (U)",
        }
    }

    fn full_title(self) -> &'static str {
        match self {
            EditorTool::Orbit => "Orbit / Inspect",
            EditorTool::Raise => "Raise Terrain",
            EditorTool::Lower => "Lower Terrain",
            EditorTool::MountainRange => "Mountain Ranges",
            EditorTool::Smooth => "Smooth Terrain",
            EditorTool::Flatten => "Flatten Terrain",
            EditorTool::River => "River & Basin Lake",
            EditorTool::RefineSector => "Refine Region Tile",
            EditorTool::PaintBiome => "Paint Biome",
            EditorTool::PaintClimate => "Paint Local Climate",
            EditorTool::Measure => "Measure Distance",
        }
    }

    fn is_brush(self) -> bool {
        matches!(
            self,
            EditorTool::Raise
                | EditorTool::Lower
                | EditorTool::MountainRange
                | EditorTool::Smooth
                | EditorTool::Flatten
                | EditorTool::PaintBiome
                | EditorTool::PaintClimate
        )
    }
}

/// Draws crisp custom vector icons via `egui::Painter` so no missing-glyph boxes ever appear.
fn draw_tool_icon(painter: &egui::Painter, rect: egui::Rect, tool: EditorTool, color: egui::Color32) {
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.34;
    let stroke = egui::Stroke::new(1.7_f32, color);

    match tool {
        EditorTool::Orbit => {
            painter.circle_stroke(c, r, stroke);
            painter.add(egui::Shape::closed_line(
                vec![
                    egui::pos2(c.x - r, c.y),
                    egui::pos2(c.x, c.y - r * 0.45),
                    egui::pos2(c.x + r, c.y),
                    egui::pos2(c.x, c.y + r * 0.45),
                ],
                egui::Stroke::new(1.1_f32, color),
            ));
        }
        EditorTool::Raise => {
            painter.line_segment([egui::pos2(c.x, c.y + r), egui::pos2(c.x, c.y - r)], stroke);
            painter.line_segment(
                [egui::pos2(c.x - r * 0.65, c.y - r * 0.2), egui::pos2(c.x, c.y - r)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(c.x + r * 0.65, c.y - r * 0.2), egui::pos2(c.x, c.y - r)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(c.x - r * 0.8, c.y + r), egui::pos2(c.x + r * 0.8, c.y + r)],
                stroke,
            );
        }
        EditorTool::Lower => {
            painter.line_segment([egui::pos2(c.x, c.y - r), egui::pos2(c.x, c.y + r)], stroke);
            painter.line_segment(
                [egui::pos2(c.x - r * 0.65, c.y + r * 0.2), egui::pos2(c.x, c.y + r)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(c.x + r * 0.65, c.y + r * 0.2), egui::pos2(c.x, c.y + r)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(c.x - r * 0.8, c.y - r), egui::pos2(c.x + r * 0.8, c.y - r)],
                stroke,
            );
        }
        EditorTool::MountainRange => {
            painter.line_segment(
                [egui::pos2(c.x - r, c.y + r * 0.7), egui::pos2(c.x - r * 0.25, c.y - r * 0.8)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(c.x - r * 0.25, c.y - r * 0.8), egui::pos2(c.x + r * 0.2, c.y + r * 0.1)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(c.x + r * 0.05, c.y + r * 0.25), egui::pos2(c.x + r * 0.45, c.y - r * 0.5)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(c.x + r * 0.45, c.y - r * 0.5), egui::pos2(c.x + r, c.y + r * 0.7)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(c.x - r, c.y + r * 0.7), egui::pos2(c.x + r, c.y + r * 0.7)],
                stroke,
            );
        }
        EditorTool::Smooth => {
            let pts: Vec<egui::Pos2> = (0..=10)
                .map(|i| {
                    let t = i as f32 / 10.0;
                    let x = c.x - r + t * 2.0 * r;
                    let y = c.y + (t * std::f32::consts::TAU).sin() * (r * 0.45);
                    egui::pos2(x, y)
                })
                .collect();
            painter.add(egui::Shape::line(pts, stroke));
        }
        EditorTool::Flatten => {
            painter.line_segment(
                [egui::pos2(c.x - r, c.y), egui::pos2(c.x + r, c.y)],
                egui::Stroke::new(2.2_f32, color),
            );
            painter.line_segment(
                [egui::pos2(c.x, c.y - r * 0.85), egui::pos2(c.x, c.y - r * 0.25)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(c.x, c.y + r * 0.85), egui::pos2(c.x, c.y + r * 0.25)],
                stroke,
            );
        }
        EditorTool::River => {
            let pts: Vec<egui::Pos2> = (0..=12)
                .map(|i| {
                    let t = i as f32 / 12.0;
                    let y = c.y - r + t * 2.0 * r;
                    let x = c.x + (t * std::f32::consts::PI * 2.0).sin() * (r * 0.5);
                    egui::pos2(x, y)
                })
                .collect();
            painter.add(egui::Shape::line(pts, egui::Stroke::new(2.0_f32, TEAL_BORDER)));
        }
        EditorTool::RefineSector => {
            let sq = egui::Rect::from_center_size(c, egui::vec2(r * 1.7, r * 1.7));
            painter.rect_stroke(sq, 1.5, stroke);
            painter.line_segment([egui::pos2(c.x, sq.top()), egui::pos2(c.x, sq.bottom())], stroke);
            painter.line_segment([egui::pos2(sq.left(), c.y), egui::pos2(sq.right(), c.y)], stroke);
        }
        EditorTool::PaintBiome => {
            let leaf = vec![
                egui::pos2(c.x, c.y - r * 0.9),
                egui::pos2(c.x + r * 0.75, c.y - r * 0.1),
                egui::pos2(c.x, c.y + r * 0.75),
                egui::pos2(c.x - r * 0.75, c.y - r * 0.1),
            ];
            painter.add(egui::Shape::closed_line(
                leaf,
                egui::Stroke::new(1.7_f32, egui::Color32::from_rgb(143, 209, 79)),
            ));
            painter.line_segment(
                [egui::pos2(c.x, c.y - r * 0.6), egui::pos2(c.x, c.y + r * 0.95)],
                stroke,
            );
        }
        EditorTool::PaintClimate => {
            painter.circle_stroke(egui::pos2(c.x, c.y + r * 0.45), r * 0.42, stroke);
            painter.line_segment(
                [egui::pos2(c.x, c.y - r * 0.9), egui::pos2(c.x, c.y + r * 0.45)],
                egui::Stroke::new(2.2_f32, GOLD_ACCENT),
            );
        }
        EditorTool::Measure => {
            let p1 = egui::pos2(c.x - r * 0.85, c.y + r * 0.65);
            let p2 = egui::pos2(c.x + r * 0.85, c.y - r * 0.65);
            painter.line_segment([p1, p2], stroke);
            painter.circle_filled(p1, 2.8, GOLD_ACCENT);
            painter.circle_filled(p2, 2.8, GOLD_ACCENT);
        }
    }
}

struct SimJobState {
    progress: f32,
    stage: String,
    result_timeline: Option<TectonicTimeline>,
    result_world: Option<TectonicWorld>,
}

struct TimelineState {
    timeline: TectonicTimeline,
    epoch_idx: usize,
    uploaded_epoch: usize,
    playing: bool,
    play_accum: f32,
}

struct ActivePlanet {
    id: Option<String>,
    world: Arc<TectonicWorld>,
    dirty: bool,
    needs_full_upload: bool,
    needs_climate_upload: bool,
    needs_river_upload: bool,
    needs_sector_upload: bool,
    pending_dirty_rects: Option<DirtyFaceRects>,
    undo_stack: Vec<WorldSnapshot>,
    redo_stack: Vec<WorldSnapshot>,
    stroke_snapshot: Option<WorldSnapshot>,
    flatten_target_km: Option<f32>,
}

struct PlanetariaApp {
    screen: AppScreen,
    saved_worlds: Vec<WorldSummary>,
    search_query: String,
    menu_error: Option<String>,
    legacy_upgrade_target: Option<WorldSummary>,
    update_status: Arc<Mutex<UpdateStatus>>,
    logo_tex: Option<egui::TextureHandle>,

    // Wizard & Phase 1.5 Timeline state
    draft_config: PlanetConfig,
    draft_resolution: usize,
    sim_job: Option<Arc<Mutex<SimJobState>>>,
    timeline_state: Option<TimelineState>,
    timeline_split_view: bool,
    timeline_tectonic_mode: ViewMode,

    // Explorer state
    renderer: Option<StreamedGlobeRenderer>,
    active: Option<ActivePlanet>,
    view_mode: ViewMode,
    tool: EditorTool,
    tools_expanded: bool,
    climate_tools_open: bool,
    inspector_open: bool,
    show_grid: bool,
    brush_radius_deg: f32,
    brush_strength: f32,
    brush_falloff: f32,
    raise_out_of_sea: bool,
    paint_biome_choice: Option<BiomeId>,
    paint_climate_temp_delta: f32,
    paint_climate_precip_delta: f32,
    auto_recompute_climate: bool,
    prev_brush_dir: Option<DVec3>,
    brush_trail: VecDeque<(DVec3, f64)>,
    yaw: f64,
    pitch: f64,
    /// Logarithmic spherical altitude above unit surface (`0.000005..=5.0`, down to ~32 m street scale!).
    zoom_level: f64,
    auto_rotate: bool,
    hover_info: Option<(f64, f64, f32, String, f32, f32)>,
    measure_a: Option<DVec3>,
    measure_b: Option<DVec3>,
    stars: Vec<(Vec3, f32, u8)>,
    status_toast: Option<String>,
}

impl PlanetariaApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let renderer = cc
            .wgpu_render_state
            .as_ref()
            .map(StreamedGlobeRenderer::new);

        let update_status = Arc::new(Mutex::new(UpdateStatus::Checking));
        spawn_update_check(Arc::clone(&update_status));

        let mut rng = SplitMix64::new(9001);
        let mut stars = Vec::with_capacity(340);
        for _ in 0..340 {
            let z = rng.range_f64(-1.0, 1.0);
            let phi = rng.range_f64(0.0, std::f64::consts::TAU);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let dir = Vec3::new((r * phi.cos()) as f32, z as f32, (r * phi.sin()) as f32);
            let size = rng.range_f64(0.7, 2.1) as f32;
            let brightness = rng.range_f64(130.0, 255.0) as u8;
            stars.push((dir, size, brightness));
        }

        let saved_worlds = list_worlds();
        let logo_img = egui::ColorImage::from_rgba_unmultiplied([128, 128], APP_ICON_RGBA);
        let logo_tex = Some(cc.egui_ctx.load_texture(
            "planetaria_logo",
            logo_img,
            egui::TextureOptions::LINEAR,
        ));

        Self {
            screen: AppScreen::MainMenu,
            saved_worlds,
            search_query: String::new(),
            menu_error: None,
            legacy_upgrade_target: None,
            update_status,
            logo_tex,
            draft_config: PlanetConfig::default(),
            draft_resolution: 512,
            sim_job: None,
            timeline_state: None,
            timeline_split_view: true,
            timeline_tectonic_mode: ViewMode::Plates,
            renderer,
            active: None,
            view_mode: ViewMode::Terrain,
            tool: EditorTool::Orbit,
            tools_expanded: true,
            climate_tools_open: true,
            inspector_open: true,
            show_grid: false,
            brush_radius_deg: 4.0,
            brush_strength: 0.55,
            brush_falloff: 1.5,
            raise_out_of_sea: false,
            paint_biome_choice: Some(BiomeId::TropicalRainforest),
            paint_climate_temp_delta: 4.0,
            paint_climate_precip_delta: 0.25,
            auto_recompute_climate: true,
            prev_brush_dir: None,
            brush_trail: VecDeque::new(),
            yaw: 0.5,
            pitch: 0.25,
            zoom_level: 1.75,
            auto_rotate: false,
            hover_info: None,
            measure_a: None,
            measure_b: None,
            stars,
            status_toast: None,
        }
    }

    fn refresh_world_list(&mut self) {
        self.saved_worlds = list_worlds();
    }

    fn start_simulation_job(&mut self) {
        let cfg = self.draft_config.clone();
        let state = Arc::new(Mutex::new(SimJobState {
            progress: 0.02,
            stage: "Initializing plate tectonics simulation...".to_string(),
            result_timeline: None,
            result_world: None,
        }));
        let state_bg = Arc::clone(&state);
        std::thread::spawn(move || {
            let timeline = TectonicTimeline::simulate_with_progress(cfg, |pct, msg| {
                if let Ok(mut guard) = state_bg.lock() {
                    guard.progress = pct;
                    guard.stage = msg.to_string();
                }
            });
            if let Ok(mut guard) = state_bg.lock() {
                guard.progress = 1.0;
                guard.stage = "Opening Phase 1.5 Tectonic Drift Timeline...".to_string();
                guard.result_timeline = Some(timeline);
            }
        });
        self.sim_job = Some(state);
        self.screen = AppScreen::Simulating;
    }

    fn freeze_timeline_epoch(&mut self, epoch_idx: usize) {
        let Some(ts) = self.timeline_state.take() else {
            return;
        };
        let res = self.draft_resolution;
        let state = Arc::new(Mutex::new(SimJobState {
            progress: 0.05,
            stage: format!(
                "Locking epoch {} Ma & carving watershed geography...",
                ts.timeline.epochs[epoch_idx].epoch_ma
            ),
            result_timeline: None,
            result_world: None,
        }));
        let state_bg = Arc::clone(&state);
        std::thread::spawn(move || {
            let world = TectonicWorld::from_timeline_epoch(&ts.timeline, epoch_idx, res, |pct, msg| {
                if let Ok(mut guard) = state_bg.lock() {
                    guard.progress = pct;
                    guard.stage = msg.to_string();
                }
            });
            if let Ok(mut guard) = state_bg.lock() {
                guard.progress = 1.0;
                guard.stage = "Saving planet to local library...".to_string();
                guard.result_world = Some(world);
            }
        });
        self.sim_job = Some(state);
        self.screen = AppScreen::Simulating;
    }

    fn open_world_into_explorer(&mut self, id: Option<String>, world: TectonicWorld) {
        let world_arc = Arc::new(world);
        self.active = Some(ActivePlanet {
            id,
            world: world_arc,
            dirty: false,
            needs_full_upload: true,
            needs_climate_upload: true,
            needs_river_upload: true,
            needs_sector_upload: true,
            pending_dirty_rects: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            stroke_snapshot: None,
            flatten_target_km: None,
        });
        self.view_mode = ViewMode::Terrain;
        self.tool = EditorTool::Orbit;
        self.measure_a = None;
        self.measure_b = None;
        self.prev_brush_dir = None;
        self.brush_trail.clear();
        self.yaw = 0.5;
        self.pitch = 0.25;
        self.zoom_level = 1.75;
        self.auto_rotate = false;
        self.screen = AppScreen::Explorer;
    }

    fn save_active_world(&mut self) {
        if let Some(active) = &mut self.active {
            match save_world(active.id.as_deref(), &active.world) {
                Ok(summary) => {
                    active.id = Some(summary.id);
                    active.dirty = false;
                    self.status_toast = Some("Saved to local library".to_string());
                    self.refresh_world_list();
                }
                Err(e) => {
                    self.status_toast = Some(format!("Save failed: {e}"));
                }
            }
        }
    }

    fn undo(&mut self) {
        if let Some(active) = &mut self.active {
            if let Some(prev) = active.undo_stack.pop() {
                active.redo_stack.push(active.world.snapshot());
                let w = Arc::make_mut(&mut active.world);
                w.restore(prev);
                active.dirty = true;
                active.needs_full_upload = true;
                active.needs_climate_upload = true;
                active.needs_river_upload = true;
                active.needs_sector_upload = true;
            }
        }
    }

    fn redo(&mut self) {
        if let Some(active) = &mut self.active {
            if let Some(next) = active.redo_stack.pop() {
                active.undo_stack.push(active.world.snapshot());
                let w = Arc::make_mut(&mut active.world);
                w.restore(next);
                active.dirty = true;
                active.needs_full_upload = true;
                active.needs_climate_upload = true;
                active.needs_river_upload = true;
                active.needs_sector_upload = true;
            }
        }
    }

    /// High-precision `f64` camera basis enabling seamless zoom from orbital space down to ~32 m street scale.
    fn camera_params(&self, aspect: f64) -> GlobeCamera {
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let focus_dir = DVec3::new(cp * sy, sp, cp * cy).normalize();
        let forward = -focus_dir;
        let right = forward.cross(DVec3::Y).normalize();
        let up = right.cross(forward).normalize();
        let alt_rad = self.zoom_level.clamp(0.000005, 5.0);
        let tan_half_fov = (22.5_f64).to_radians().tan();
        GlobeCamera {
            focus_dir,
            right,
            up,
            alt_rad,
            tan_half_fov,
            aspect: aspect.max(0.1),
        }
    }

    fn apply_orbit_drag(&mut self, cam: &GlobeCamera, rect: egui::Rect, delta: egui::Vec2) {
        // Exact 1:1 angular pixel-to-surface tracking down to sub-kilometer micro editing!
        let ang_per_px =
            ((2.0 * cam.alt_rad * cam.tan_half_fov) / (rect.height().max(1.0) as f64))
                .clamp(1e-9, 0.012);
        let cos_lat = cam.focus_dir.y.abs().acos().sin().max(0.18);
        self.yaw -= (delta.x as f64) * ang_per_px / cos_lat;
        self.pitch = (self.pitch + (delta.y as f64) * ang_per_px).clamp(-1.48, 1.48);
    }

    fn apply_scroll_zoom(&mut self, scroll: f32) {
        let factor = (-(scroll as f64) * 0.0028).exp();
        self.zoom_level = (self.zoom_level * factor).clamp(0.000005, 5.0);
    }

    fn project_visible_cam(cam: &GlobeCamera, rect: egui::Rect, p: DVec3) -> Option<egui::Pos2> {
        if p.dot(cam.focus_dir) <= 0.992 / (1.0 + cam.alt_rad) {
            return None;
        }
        let dp = p - cam.focus_dir;
        let z = cam.alt_rad - dp.dot(cam.focus_dir);
        if z <= 1e-8 {
            return None;
        }
        let ndc_x = dp.dot(cam.right) / (z * cam.tan_half_fov * cam.aspect);
        let ndc_y = dp.dot(cam.up) / (z * cam.tan_half_fov);
        Some(egui::pos2(
            rect.left() + ((ndc_x as f32) * 0.5 + 0.5) * rect.width(),
            rect.top() + (0.5 - (ndc_y as f32) * 0.5) * rect.height(),
        ))
    }

    fn draw_brand_header(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(38.0, 38.0), egui::Sense::hover());
            if let Some(tex) = &self.logo_tex {
                ui.painter_at(rect).image(
                    tex.id(),
                    rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            } else {
                let p = ui.painter_at(rect);
                p.circle_filled(rect.center(), 17.0, TEAL_FILL);
                p.circle_stroke(rect.center(), 17.0, egui::Stroke::new(2.0_f32, TEAL_BORDER));
            }

            egui::Frame::none()
                .fill(TEAL_FILL)
                .stroke(egui::Stroke::new(1.5_f32, TEAL_BORDER))
                .rounding(6.0)
                .inner_margin(egui::Margin::symmetric(10.0, 5.0))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("P l a n e t a r i a")
                            .size(14.0)
                            .color(TEXT_LIGHT),
                    );
                });
        });
    }

    fn ui_update_banner(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let snapshot = self
            .update_status
            .lock()
            .map(|g| g.clone())
            .unwrap_or(UpdateStatus::UpToDate);

        match snapshot {
            UpdateStatus::Available {
                version,
                download_url,
                size_bytes,
            } => {
                egui::Frame::none()
                    .fill(TEAL_FILL)
                    .stroke(egui::Stroke::new(1.2_f32, TEAL_BORDER))
                    .rounding(8.0)
                    .inner_margin(egui::Margin::symmetric(14.0, 9.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Update available: {} ({})",
                                    version,
                                    format_bytes(size_bytes)
                                ))
                                .strong()
                                .color(TEXT_LIGHT),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.button("Download & Install").clicked() {
                                        start_download(
                                            version,
                                            download_url,
                                            size_bytes,
                                            Arc::clone(&self.update_status),
                                        );
                                    }
                                },
                            );
                        });
                    });
                ui.add_space(10.0);
            }
            UpdateStatus::Downloading {
                version,
                downloaded,
                total,
            } => {
                ctx.request_repaint();
                let pct = if total > 0 {
                    (downloaded as f32 / total as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                egui::Frame::none()
                    .fill(BG_SEARCH)
                    .stroke(egui::Stroke::new(1.0_f32, TEAL_BORDER))
                    .rounding(8.0)
                    .inner_margin(egui::Margin::symmetric(14.0, 9.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("Downloading {}...", version))
                                    .color(TEXT_LIGHT),
                            );
                            ui.add(
                                egui::ProgressBar::new(pct)
                                    .desired_width(320.0)
                                    .text(format!(
                                        "{:.0}% ({} / {})",
                                        pct * 100.0,
                                        format_bytes(downloaded),
                                        format_bytes(total)
                                    )),
                            );
                        });
                    });
                ui.add_space(10.0);
            }
            UpdateStatus::ReadyToInstall { version, temp_path } => {
                egui::Frame::none()
                    .fill(TEAL_FILL)
                    .stroke(egui::Stroke::new(1.4_f32, GOLD_ACCENT))
                    .rounding(8.0)
                    .inner_margin(egui::Margin::symmetric(14.0, 9.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Planetaria {} is downloaded and ready to install.",
                                    version
                                ))
                                .strong()
                                .color(TEXT_LIGHT),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let btn = egui::Button::new(
                                        egui::RichText::new("Install")
                                            .strong()
                                            .color(BG_SPACE),
                                    )
                                    .fill(GOLD_ACCENT)
                                    .rounding(6.0)
                                    .min_size(egui::vec2(90.0, 26.0));
                                    if ui.add(btn).clicked() {
                                        install_downloaded_update(
                                            version,
                                            temp_path,
                                            Arc::clone(&self.update_status),
                                        );
                                    }
                                },
                            );
                        });
                    });
                ui.add_space(10.0);
            }
            UpdateStatus::Installed { version } => {
                egui::Frame::none()
                    .fill(TEAL_FILL)
                    .stroke(egui::Stroke::new(1.2_f32, TEAL_BORDER))
                    .rounding(8.0)
                    .inner_margin(egui::Margin::symmetric(14.0, 9.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Planetaria {} installed! Restart to launch the new version.",
                                    version
                                ))
                                .strong()
                                .color(TEXT_LIGHT),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.button("Restart Now").clicked() {
                                        restart_application();
                                    }
                                },
                            );
                        });
                    });
                ui.add_space(10.0);
            }
            UpdateStatus::Failed(err) => {
                egui::Frame::none()
                    .fill(BG_SEARCH)
                    .stroke(egui::Stroke::new(1.0_f32, egui::Color32::LIGHT_RED))
                    .rounding(8.0)
                    .inner_margin(egui::Margin::symmetric(14.0, 8.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.colored_label(
                                egui::Color32::LIGHT_RED,
                                format!("Update error: {err}"),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Dismiss").clicked() {
                                        if let Ok(mut g) = self.update_status.lock() {
                                            *g = UpdateStatus::UpToDate;
                                        }
                                    }
                                },
                            );
                        });
                    });
                ui.add_space(10.0);
            }
            _ => {}
        }
    }

    fn ui_main_menu(&mut self, ctx: &egui::Context) {
        let total_bytes: u64 = self.saved_worlds.iter().map(|w| w.file_size_bytes).sum();
        let upd_text = match self
            .update_status
            .lock()
            .map(|g| g.clone())
            .unwrap_or(UpdateStatus::UpToDate)
        {
            UpdateStatus::Checking => "Checking for updates...".to_string(),
            UpdateStatus::UpToDate => format!("v{} (Up to date)", env!("CARGO_PKG_VERSION")),
            UpdateStatus::Available { version, .. } => format!("{} available", version),
            UpdateStatus::Downloading { .. } => "Downloading update...".to_string(),
            UpdateStatus::ReadyToInstall { version, .. } => format!("{} ready to install", version),
            UpdateStatus::Installing { version } => format!("Installing {}...", version),
            UpdateStatus::Installed { version } => format!("{} installed", version),
            UpdateStatus::Failed(_) => format!("v{} (Check failed)", env!("CARGO_PKG_VERSION")),
        };

        egui::SidePanel::left("menu_sidebar")
            .exact_width(250.0)
            .frame(egui::Frame::none().fill(BG_CHROME).inner_margin(14.0))
            .show(ctx, |ui| {
                self.draw_brand_header(ui);
                ui.add_space(18.0);

                let new_btn = egui::Button::new(
                    egui::RichText::new("+  N E W   P L A N E T")
                        .size(15.0)
                        .color(TEXT_LIGHT),
                )
                .fill(TEAL_FILL)
                .stroke(egui::Stroke::new(1.8_f32, TEAL_BORDER))
                .rounding(10.0)
                .min_size(egui::vec2(222.0, 48.0));

                if ui.add(new_btn).clicked() {
                    self.draft_config =
                        PlanetConfig::preset(PlanetArchetype::Terrestrial, random_8digit_seed());
                    self.screen = AppScreen::CreateWizard;
                }

                ui.add_space(16.0);

                egui::Frame::none()
                    .fill(TEAL_FILL)
                    .rounding(18.0)
                    .inner_margin(egui::Margin::symmetric(14.0, 9.0))
                    .show(ui, |ui| {
                        ui.set_width(194.0);
                        ui.label(
                            egui::RichText::new("Planet Projects")
                                .size(14.0)
                                .color(TEXT_LIGHT),
                        );
                    });

                ui.add_space(18.0);
                ui.separator();
                ui.add_space(10.0);

                ui.label(
                    egui::RichText::new("LOCAL STORAGE")
                        .size(11.0)
                        .color(TEXT_MUTED),
                );
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(format!(
                        "{} worlds  |  {}",
                        self.saved_worlds.len(),
                        format_bytes(total_bytes)
                    ))
                    .size(12.5)
                    .color(TEXT_LIGHT),
                );
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(worlds_dir().to_string_lossy().to_string())
                        .size(10.5)
                        .color(TEXT_MUTED),
                );

                ui.add_space(18.0);
                ui.separator();
                ui.add_space(8.0);
                ui.label(egui::RichText::new("APP VERSION").size(11.0).color(TEXT_MUTED));
                ui.label(egui::RichText::new(upd_text).size(12.0).color(TEXT_LIGHT));
                if ui.small_button("Check Updates").clicked() {
                    if let Ok(mut g) = self.update_status.lock() {
                        *g = UpdateStatus::Checking;
                    }
                    spawn_update_check(Arc::clone(&self.update_status));
                }
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_CHROME).inner_margin(12.0))
            .show(ctx, |ui| {
                self.ui_update_banner(ctx, ui);

                ui.horizontal(|ui| {
                    egui::Frame::none()
                        .fill(BG_SEARCH)
                        .rounding(18.0)
                        .inner_margin(egui::Margin::symmetric(14.0, 8.0))
                        .show(ui, |ui| {
                            ui.set_min_width(420.0);
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Search:").color(TEXT_MUTED));
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.search_query)
                                        .hint_text("Search Planetaria projects...")
                                        .frame(false)
                                        .desired_width(350.0),
                                );
                            });
                        });
                });

                ui.add_space(12.0);

                egui::Frame::none()
                    .fill(BG_PANEL)
                    .rounding(14.0)
                    .inner_margin(24.0)
                    .show(ui, |ui| {
                        ui.set_min_size(ui.available_size());

                        ui.horizontal(|ui| {
                            ui.heading(
                                egui::RichText::new("Planet projects")
                                    .size(22.0)
                                    .color(TEXT_LIGHT),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.button("Refresh").clicked() {
                                        self.refresh_world_list();
                                    }
                                },
                            );
                        });

                        if let Some(err) = &self.menu_error {
                            ui.add_space(8.0);
                            ui.colored_label(egui::Color32::LIGHT_RED, err);
                        }
                        if let Some(legacy) = self.legacy_upgrade_target.clone() {
                            ui.add_space(10.0);
                            egui::Frame::none()
                                .fill(TEAL_FILL)
                                .stroke(egui::Stroke::new(1.5_f32, GOLD_ACCENT))
                                .rounding(8.0)
                                .inner_margin(egui::Margin::symmetric(14.0, 10.0))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "'{}' was saved in a legacy pre-v0.10 format. Regenerate it in 512x512 GPU format using seed {} & saved notes?",
                                                legacy.name, legacy.seed
                                            ))
                                            .color(TEXT_LIGHT),
                                        );
                                        if ui.button("Upgrade & Open").clicked() {
                                            match upgrade_legacy_world(&legacy) {
                                                Ok(world) => {
                                                    self.legacy_upgrade_target = None;
                                                    self.menu_error = None;
                                                    self.refresh_world_list();
                                                    self.open_world_into_explorer(
                                                        Some(legacy.id.clone()),
                                                        world,
                                                    );
                                                }
                                                Err(e) => {
                                                    self.menu_error = Some(format!(
                                                        "Legacy upgrade failed: {e}"
                                                    ));
                                                }
                                            }
                                        }
                                        if ui.button("Dismiss").clicked() {
                                            self.legacy_upgrade_target = None;
                                        }
                                    });
                                });
                        }

                        ui.add_space(18.0);

                        if self.saved_worlds.is_empty() {
                            ui.vertical_centered(|ui| {
                                ui.add_space(70.0);
                                ui.label(
                                    egui::RichText::new("No planets formed yet")
                                        .size(22.0)
                                        .color(TEXT_LIGHT),
                                );
                                ui.add_space(8.0);
                                ui.label(
                                    egui::RichText::new(
                                        "Configure radius, density, gravity, tectonic plates, and hydrosphere to simulate your first world.",
                                    )
                                    .size(14.0)
                                    .color(TEXT_MUTED),
                                );
                                ui.add_space(22.0);
                                let cta = egui::Button::new(
                                    egui::RichText::new("+  Create Your First Planet")
                                        .size(16.0)
                                        .color(TEXT_LIGHT),
                                )
                                .fill(TEAL_FILL)
                                .stroke(egui::Stroke::new(1.5_f32, TEAL_BORDER))
                                .rounding(10.0)
                                .min_size(egui::vec2(240.0, 44.0));
                                if ui.add(cta).clicked() {
                                    self.draft_config = PlanetConfig::preset(
                                        PlanetArchetype::Terrestrial,
                                        random_8digit_seed(),
                                    );
                                    self.screen = AppScreen::CreateWizard;
                                }
                            });
                        } else {
                            egui::Grid::new("worlds_table")
                                .num_columns(7)
                                .spacing([20.0, 12.0])
                                .striped(true)
                                .show(ui, |ui| {
                                    for h in [
                                        "Name",
                                        "Archetype",
                                        "Radius / Gravity",
                                        "Plates / Water",
                                        "Storage",
                                        "",
                                        "",
                                    ] {
                                        ui.label(
                                            egui::RichText::new(h).size(12.0).color(TEXT_MUTED),
                                        );
                                    }
                                    ui.end_row();

                                    let query = self.search_query.to_lowercase();
                                    let mut open_id: Option<String> = None;
                                    let mut delete_id: Option<String> = None;

                                    for w in &self.saved_worlds {
                                        if !query.is_empty()
                                            && !w.name.to_lowercase().contains(&query)
                                            && !w.archetype.label().to_lowercase().contains(&query)
                                        {
                                            continue;
                                        }

                                        ui.vertical(|ui| {
                                            ui.label(
                                                egui::RichText::new(&w.name)
                                                    .size(14.0)
                                                    .strong()
                                                    .color(TEXT_LIGHT),
                                            );
                                            if !w.notes.trim().is_empty() {
                                                let preview: String =
                                                    w.notes.chars().take(48).collect();
                                                ui.label(
                                                    egui::RichText::new(preview)
                                                        .size(11.0)
                                                        .color(TEXT_MUTED),
                                                );
                                            }
                                        });
                                        ui.label(
                                            egui::RichText::new(w.archetype.label())
                                                .size(13.0)
                                                .color(TEXT_MUTED),
                                        );
                                        ui.label(format!(
                                            "{:.0} km  |  {:.2} m/s^2",
                                            w.radius_km, w.surface_gravity_ms2
                                        ));
                                        ui.label(format!(
                                            "{} plates  |  {:.0}% water",
                                            w.plate_count,
                                            w.water_coverage_target * 100.0
                                        ));
                                        ui.label(format_bytes(w.file_size_bytes));

                                        let open_btn = egui::Button::new(
                                            egui::RichText::new("Explore Globe").color(TEXT_LIGHT),
                                        )
                                        .fill(TEAL_FILL)
                                        .stroke(egui::Stroke::new(1.0_f32, TEAL_BORDER))
                                        .rounding(6.0);
                                        if ui.add(open_btn).clicked() {
                                            open_id = Some(w.id.clone());
                                        }

                                        if ui.button("Delete").clicked() {
                                            delete_id = Some(w.id.clone());
                                        }
                                        ui.end_row();
                                    }

                                    if let Some(id) = open_id {
                                        match load_world_checked(&id) {
                                            Ok(world) => {
                                                self.menu_error = None;
                                                self.legacy_upgrade_target = None;
                                                self.open_world_into_explorer(Some(id), world);
                                            }
                                            Err(LoadWorldError::LegacyFormat {
                                                summary: Some(sum),
                                                ..
                                            }) => {
                                                self.menu_error = None;
                                                self.legacy_upgrade_target = Some(*sum);
                                            }
                                            Err(LoadWorldError::LegacyFormat {
                                                summary: None,
                                                message,
                                                ..
                                            }) => {
                                                self.legacy_upgrade_target = None;
                                                self.menu_error = Some(message);
                                            }
                                            Err(LoadWorldError::Io(e)) => {
                                                self.legacy_upgrade_target = None;
                                                self.menu_error =
                                                    Some(format!("Failed to load planet: {e}"));
                                            }
                                        }
                                    }
                                    if let Some(id) = delete_id {
                                        let _ = delete_world(&id);
                                        self.refresh_world_list();
                                    }
                                });
                        }
                    });
            });
    }

    fn ui_create_wizard(&mut self, ctx: &egui::Context) {
        let preview = DifferentiationProfile::from_config(&self.draft_config);

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_CHROME).inner_margin(18.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new("< Back to Main Menu")
                                .fill(BG_PANEL)
                                .min_size(egui::vec2(150.0, 34.0))
                                .rounding(8.0),
                        )
                        .clicked()
                    {
                        self.screen = AppScreen::MainMenu;
                    }
                    ui.add_space(16.0);
                    ui.heading(
                        egui::RichText::new("Phase 1: Planetary Formation & Geophysics Studio")
                            .size(24.0)
                            .color(TEXT_LIGHT),
                    );
                });

                ui.add_space(14.0);

                let full_size = ui.available_size();
                egui::Frame::none()
                    .fill(BG_PANEL)
                    .rounding(14.0)
                    .inner_margin(24.0)
                    .show(ui, |ui| {
                        ui.set_min_size(full_size - egui::vec2(48.0, 48.0));

                        let prev_spacing = ui.style().spacing.clone();
                        let prev_visuals = ui.style().visuals.clone();
                        ui.style_mut().spacing.interact_size.y = 28.0;
                        ui.style_mut().spacing.item_spacing.y = 10.0;
                        ui.style_mut().visuals.selection.bg_fill = TEAL_FILL;
                        ui.style_mut().visuals.widgets.inactive.bg_fill = BG_SEARCH;
                        ui.style_mut().visuals.widgets.active.bg_fill = TEAL_BORDER;

                        ui.columns(2, |cols| {
                            let left_max = (cols[0].available_width() - 14.0).max(260.0);
                            let right_max = (cols[1].available_width() - 8.0).max(260.0);
                            let label_w = 158.0_f32.min(left_max * 0.36);
                            let slider_w = (left_max - label_w - 86.0).max(110.0);

                            egui::ScrollArea::vertical()
                                .id_salt("wizard_left_scroll")
                                .show(&mut cols[0], |ui| {
                                    ui.set_max_width(left_max);
                                    ui.style_mut().spacing.slider_width = slider_w;

                                    ui.label(
                                        egui::RichText::new("PLANETARY FORMATION PARAMETERS")
                                            .size(13.0)
                                            .strong()
                                            .color(TEAL_BORDER),
                                    );
                                    ui.add_space(6.0);

                                    ui.horizontal(|ui| {
                                        ui.add_sized(
                                            [label_w, 24.0],
                                            egui::Label::new(
                                                egui::RichText::new("Planet Name:").size(13.5),
                                            ),
                                        );
                                        ui.add(
                                            egui::TextEdit::singleline(
                                                &mut self.draft_config.name,
                                            )
                                            .desired_width((left_max - label_w - 16.0).max(140.0))
                                            .font(egui::TextStyle::Body),
                                        );
                                    });

                                    ui.horizontal(|ui| {
                                        ui.add_sized(
                                            [label_w, 24.0],
                                            egui::Label::new(
                                                egui::RichText::new("Archetype:").size(13.5),
                                            ),
                                        );
                                        egui::ComboBox::from_id_salt("wizard_arch")
                                            .selected_text(self.draft_config.archetype.label())
                                            .width((left_max - label_w - 16.0).max(140.0))
                                            .show_ui(ui, |ui| {
                                                for arch in PlanetArchetype::ALL {
                                                    if ui
                                                        .selectable_value(
                                                            &mut self.draft_config.archetype,
                                                            arch,
                                                            arch.label(),
                                                        )
                                                        .changed()
                                                    {
                                                        let seed = self.draft_config.seed;
                                                        let name = self.draft_config.name.clone();
                                                        let notes = self.draft_config.notes.clone();
                                                        self.draft_config =
                                                            PlanetConfig::preset(arch, seed);
                                                        let is_default_name = matches!(
                                                            name.as_str(),
                                                            "" | "Terra Nova"
                                                                | "Kepler Prime"
                                                                | "Ares Minor"
                                                                | "Pelagia"
                                                                | "Cryos"
                                                                | "Aurelia Major"
                                                        );
                                                        if !is_default_name {
                                                            self.draft_config.name = name;
                                                        }
                                                        self.draft_config.notes = notes;
                                                    }
                                                }
                                            });
                                    });

                                    if self.draft_config.archetype == PlanetArchetype::OceanWorld {
                                        ui.label(
                                            egui::RichText::new(
                                                "Pure Ocean World: 100% water (0% land) so you can sculpt continents freely.",
                                            )
                                            .size(12.0)
                                            .color(TEAL_BORDER),
                                        );
                                    }

                                    ui.add_space(4.0);
                                    let row = |ui: &mut egui::Ui,
                                               name: &str,
                                               slider: egui::Slider<'_>| {
                                        ui.horizontal(|ui| {
                                            ui.add_sized(
                                                [label_w, 24.0],
                                                egui::Label::new(
                                                    egui::RichText::new(name)
                                                        .size(13.0)
                                                        .color(TEXT_LIGHT),
                                                ),
                                            );
                                            ui.add(slider);
                                        });
                                    };
                                    row(
                                        ui,
                                        "Radius (km)",
                                        egui::Slider::new(
                                            &mut self.draft_config.radius_km,
                                            1500.0..=70000.0,
                                        )
                                        .logarithmic(true),
                                    );
                                    row(
                                        ui,
                                        "Core Mass Fraction",
                                        egui::Slider::new(
                                            &mut self.draft_config.core_mass_fraction,
                                            0.05..=0.70,
                                        ),
                                    );
                                    row(
                                        ui,
                                        "Internal Heat",
                                        egui::Slider::new(
                                            &mut self.draft_config.internal_heat_norm,
                                            0.1..=2.5,
                                        ),
                                    );
                                    row(
                                        ui,
                                        "Tectonic Plates",
                                        egui::Slider::new(
                                            &mut self.draft_config.plate_count,
                                            4..=36,
                                        ),
                                    );
                                    row(
                                        ui,
                                        "Continental Crust %",
                                        egui::Slider::new(
                                            &mut self.draft_config.continental_fraction,
                                            0.0..=0.80,
                                        ),
                                    );
                                    row(
                                        ui,
                                        "Ocean Coverage",
                                        egui::Slider::new(
                                            &mut self.draft_config.water_coverage_target,
                                            0.0..=1.0,
                                        ),
                                    );

                                    ui.horizontal(|ui| {
                                        ui.add_sized(
                                            [label_w, 24.0],
                                            egui::Label::new(
                                                egui::RichText::new("World Seed:").size(13.5),
                                            ),
                                        );
                                        ui.add(egui::DragValue::new(&mut self.draft_config.seed));
                                        if ui.button("Randomize").clicked() {
                                            self.draft_config.seed = random_8digit_seed();
                                        }
                                        ui.add_space(10.0);
                                        ui.label("GPU Grid:");
                                        ui.selectable_value(&mut self.draft_resolution, 256, "256");
                                        ui.selectable_value(&mut self.draft_resolution, 512, "512");
                                    });

                                    ui.add_space(10.0);
                                    ui.label(
                                        egui::RichText::new("WORLD BUILDING NOTES & LORE")
                                            .size(13.0)
                                            .strong()
                                            .color(TEAL_BORDER),
                                    );
                                    ui.add_space(4.0);
                                    ui.add(
                                        egui::TextEdit::multiline(&mut self.draft_config.notes)
                                            .hint_text("Write lore, geological history, tectonic notes, or worldbuilding goals for this planet...")
                                            .desired_rows(9)
                                            .desired_width((left_max - 12.0).max(200.0)),
                                    );
                                });

                            // RIGHT COLUMN: Interior Cross-Section Diagram + Geophysics + CTA
                            egui::ScrollArea::vertical()
                                .id_salt("wizard_right_scroll")
                                .show(&mut cols[1], |ui| {
                                    ui.set_max_width(right_max);

                                    ui.label(
                                        egui::RichText::new(
                                            "INTERIOR DIFFERENTIATION & GEOPHYSICS",
                                        )
                                        .size(13.0)
                                        .strong()
                                        .color(TEAL_BORDER),
                                    );
                                    ui.add_space(6.0);

                                    let (diag_rect, _) = ui.allocate_exact_size(
                                        egui::vec2(right_max, 260.0),
                                        egui::Sense::hover(),
                                    );
                                    let dp = ui.painter_at(diag_rect);
                                    dp.rect_filled(diag_rect, 12.0, BG_SEARCH);
                                    let center = diag_rect.center() + egui::vec2(-78.0, 0.0);
                                    let outer_r = (diag_rect.height() * 0.39).min(104.0);
                                    let core_ratio = (preview.core_radius_km
                                        / self.draft_config.radius_km.max(1.0))
                                    .clamp(0.15, 0.85) as f32;

                                    let atmo_col = match self.draft_config.archetype {
                                        PlanetArchetype::SubEarth => {
                                            egui::Color32::from_rgba_unmultiplied(210, 110, 60, 75)
                                        }
                                        PlanetArchetype::GasGiant => {
                                            egui::Color32::from_rgba_unmultiplied(220, 175, 110, 80)
                                        }
                                        _ => {
                                            egui::Color32::from_rgba_unmultiplied(70, 155, 235, 80)
                                        }
                                    };
                                    dp.circle_filled(center, outer_r + 7.0, atmo_col);
                                    dp.circle_filled(center, outer_r, TEAL_FILL);
                                    dp.circle_filled(
                                        center,
                                        outer_r * 0.94,
                                        egui::Color32::from_rgb(156, 62, 34),
                                    );
                                    dp.circle_filled(
                                        center,
                                        outer_r * core_ratio,
                                        if preview.has_liquid_outer_core {
                                            egui::Color32::from_rgb(235, 145, 45)
                                        } else {
                                            egui::Color32::from_rgb(130, 115, 105)
                                        },
                                    );
                                    dp.circle_filled(
                                        center,
                                        outer_r * core_ratio * 0.48,
                                        egui::Color32::from_rgb(252, 224, 142),
                                    );

                                    let lx = center.x + outer_r + 22.0;
                                    let mut ly = diag_rect.top() + 52.0;
                                    for (col, txt) in [
                                        (
                                            egui::Color32::from_rgb(252, 224, 142),
                                            "Solid Inner Core",
                                        ),
                                        (
                                            egui::Color32::from_rgb(235, 145, 45),
                                            "Liquid Outer Core",
                                        ),
                                        (egui::Color32::from_rgb(156, 62, 34), "Silicate Mantle"),
                                        (TEAL_FILL, "Crust & Oceans"),
                                    ] {
                                        dp.circle_filled(egui::pos2(lx, ly), 6.0, col);
                                        dp.text(
                                            egui::pos2(lx + 14.0, ly),
                                            egui::Align2::LEFT_CENTER,
                                            txt,
                                            egui::FontId::proportional(13.0),
                                            TEXT_LIGHT,
                                        );
                                        ly += 34.0;
                                    }

                                    ui.add_space(10.0);
                                    egui::Frame::none()
                                        .fill(BG_SEARCH)
                                        .rounding(10.0)
                                        .inner_margin(16.0)
                                        .show(ui, |ui| {
                                            ui.set_width((right_max - 32.0).max(200.0));
                                            ui.label(format!(
                                                "Surface Gravity:  {:.2} m/s^2  ({:.2} g)",
                                                preview.surface_gravity_ms2,
                                                preview.surface_gravity_ms2 / 9.81
                                            ));
                                            ui.label(format!(
                                                "Mean Density:  {:.2} g/cm^3   |   Escape Vel: {:.2} km/s",
                                                preview.mean_density_g_cm3,
                                                preview.escape_velocity_kms
                                            ));
                                            ui.label(format!(
                                                "Metallic Core:  {:.0} km   |   Mantle: {:.0} km",
                                                preview.core_radius_km,
                                                preview.mantle_thickness_km
                                            ));
                                            ui.label(format!(
                                                "Tectonic Regime:  {}",
                                                preview.tectonic_regime.label()
                                            ));
                                            ui.label(format!(
                                                "Magnetosphere:  {}   |   Max Relief: +/-{:.1} km",
                                                if preview.has_magnetosphere {
                                                    "Active Dynamo"
                                                } else {
                                                    "None"
                                                },
                                                preview.max_relief_km * 0.5
                                            ));
                                        });

                                    ui.add_space(14.0);
                                    let go_btn = egui::Button::new(
                                        egui::RichText::new("Run Tectonic Drift Simulation")
                                            .size(16.5)
                                            .color(TEXT_LIGHT),
                                    )
                                    .fill(TEAL_FILL)
                                    .stroke(egui::Stroke::new(2.0_f32, TEAL_BORDER))
                                    .rounding(10.0)
                                    .min_size(egui::vec2(right_max, 52.0));

                                    if ui.add(go_btn).clicked() {
                                        self.start_simulation_job();
                                    }
                                });
                        });

                        ui.style_mut().spacing = prev_spacing;
                        ui.style_mut().visuals = prev_visuals;
                    });
            });
    }

    fn draw_starfield(&self, painter: &egui::Painter, rect: egui::Rect, cam: &GlobeCamera) {
        let forward = -cam.focus_dir;
        for &(s_dir, size, b) in &self.stars {
            let sd = DVec3::new(s_dir.x as f64, s_dir.y as f64, s_dir.z as f64);
            let fwd_d = sd.dot(forward);
            if fwd_d > 0.05 {
                let ndc_x = (sd.dot(cam.right) / (fwd_d * cam.tan_half_fov * cam.aspect)) as f32;
                let ndc_y = (sd.dot(cam.up) / (fwd_d * cam.tan_half_fov)) as f32;
                if ndc_x.abs() <= 1.0 && ndc_y.abs() <= 1.0 {
                    let sx = rect.left() + (ndc_x * 0.5 + 0.5) * rect.width();
                    let sy = rect.top() + (0.5 - ndc_y * 0.5) * rect.height();
                    painter.circle_filled(
                        egui::pos2(sx, sy),
                        size,
                        egui::Color32::from_rgb(b, b, b.saturating_add(12)),
                    );
                }
            }
        }
    }

    fn ui_simulating(&mut self, ctx: &egui::Context) {
        let mut finished_timeline: Option<TectonicTimeline> = None;
        let mut finished_world: Option<TectonicWorld> = None;
        let (progress, stage) = if let Some(job) = &self.sim_job {
            if let Ok(mut guard) = job.lock() {
                if let Some(tl) = guard.result_timeline.take() {
                    finished_timeline = Some(tl);
                }
                if let Some(world) = guard.result_world.take() {
                    finished_world = Some(world);
                }
                (guard.progress, guard.stage.clone())
            } else {
                (0.0, "Running...".to_string())
            }
        } else {
            (0.0, "Running...".to_string())
        };

        if let Some(tl) = finished_timeline {
            self.sim_job = None;
            let last_idx = tl.epochs.len().saturating_sub(1);
            self.timeline_state = Some(TimelineState {
                timeline: tl,
                epoch_idx: last_idx,
                uploaded_epoch: usize::MAX,
                playing: false,
                play_accum: 0.0,
            });
            self.view_mode = ViewMode::Terrain;
            self.yaw = 0.5;
            self.pitch = 0.25;
            self.zoom_level = 1.75;
            self.screen = AppScreen::Timeline;
            return;
        }

        if let Some(world) = finished_world {
            self.sim_job = None;
            let saved_id = match save_world(None, &world) {
                Ok(summary) => Some(summary.id),
                Err(_) => None,
            };
            self.refresh_world_list();
            self.open_world_into_explorer(saved_id, world);
            return;
        }

        ctx.request_repaint();
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_SPACE))
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(220.0);
                    ui.heading(
                        egui::RichText::new("Simulating Planetary Evolution...")
                            .size(26.0)
                            .color(TEXT_LIGHT),
                    );
                    ui.add_space(16.0);
                    ui.add(
                        egui::ProgressBar::new(progress)
                            .desired_width(420.0)
                            .show_percentage(),
                    );
                    ui.add_space(12.0);
                    ui.label(egui::RichText::new(stage).size(14.0).color(TEXT_MUTED));
                });
            });
    }

    /// Phase 1.5: Interactive read-only Tectonic Drift Timeline before entering the high-res Sculptor.
    fn ui_timeline(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if self.timeline_state.is_none() {
            self.screen = AppScreen::CreateWizard;
            return;
        }

        let mut go_back_wizard = false;
        let mut freeze_epoch: Option<usize> = None;

        // Top Bar
        egui::TopBottomPanel::top("timeline_top_bar")
            .frame(egui::Frame::none().fill(BG_CHROME).inner_margin(10.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new("< Parameters")
                                .fill(BG_PANEL)
                                .rounding(8.0),
                        )
                        .clicked()
                    {
                        go_back_wizard = true;
                    }

                    ui.add_space(12.0);
                    if let Some(ts) = &self.timeline_state {
                        ui.label(
                            egui::RichText::new(format!(
                                "Phase 1.5: Tectonic Drift Timeline  -  {} (Seed: {})",
                                ts.timeline.config.name, ts.timeline.config.seed
                            ))
                            .size(16.0)
                            .strong()
                            .color(TEXT_LIGHT),
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let select_btn = egui::Button::new(
                            egui::RichText::new("Freeze Epoch & Enter Sculptor >")
                                .size(14.0)
                                .strong()
                                .color(TEXT_LIGHT),
                        )
                        .fill(TEAL_FILL)
                        .stroke(egui::Stroke::new(1.8_f32, TEAL_BORDER))
                        .rounding(8.0)
                        .min_size(egui::vec2(230.0, 34.0));
                        if ui.add(select_btn).clicked() {
                            if let Some(ts) = &self.timeline_state {
                                freeze_epoch = Some(ts.epoch_idx);
                            }
                        }

                        ui.add_space(10.0);
                        let split_btn = egui::Button::new(
                            egui::RichText::new(if self.timeline_split_view {
                                "Split View: ON"
                            } else {
                                "Split View: OFF"
                            })
                            .size(12.5)
                            .color(TEXT_LIGHT),
                        )
                        .fill(if self.timeline_split_view {
                            TEAL_FILL
                        } else {
                            BG_PANEL
                        })
                        .stroke(egui::Stroke::new(1.2_f32, TEAL_BORDER))
                        .rounding(14.0)
                        .min_size(egui::vec2(118.0, 30.0));
                        if ui.add(split_btn).clicked() {
                            self.timeline_split_view = !self.timeline_split_view;
                        }

                        ui.add_space(8.0);
                        if self.timeline_split_view {
                            let right_lbl = match self.timeline_tectonic_mode {
                                ViewMode::Stress => "Right: Stress",
                                _ => "Right: Plates",
                            };
                            let right_btn = egui::Button::new(
                                egui::RichText::new(right_lbl)
                                    .size(12.5)
                                    .color(TEXT_LIGHT),
                            )
                            .fill(BG_PANEL)
                            .stroke(egui::Stroke::new(1.2_f32, TEAL_BORDER))
                            .rounding(14.0)
                            .min_size(egui::vec2(112.0, 30.0));
                            if ui.add(right_btn).clicked() {
                                self.timeline_tectonic_mode =
                                    if self.timeline_tectonic_mode == ViewMode::Plates {
                                        ViewMode::Stress
                                    } else {
                                        ViewMode::Plates
                                    };
                            }
                        } else {
                            let layer_btn = egui::Button::new(
                                egui::RichText::new(format!("Layer: {}", self.view_mode.label()))
                                    .size(12.5)
                                    .color(TEXT_LIGHT),
                            )
                            .fill(BG_PANEL)
                            .stroke(egui::Stroke::new(1.2_f32, TEAL_BORDER))
                            .rounding(14.0)
                            .min_size(egui::vec2(115.0, 30.0));
                            if ui.add(layer_btn).clicked() {
                                self.view_mode = self.view_mode.next();
                            }
                        }
                    });
                });
            });

        // Bottom Timeline Bar (read-only playback & geological scrub)
        egui::TopBottomPanel::bottom("timeline_controls")
            .frame(egui::Frame::none().fill(BG_PANEL).inner_margin(14.0))
            .show(ctx, |ui| {
                let dt = ctx.input(|i| i.stable_dt).min(0.1);
                if let Some(ts) = &mut self.timeline_state {
                    let max_idx = ts.timeline.epochs.len().saturating_sub(1);
                    if ts.playing {
                        ts.play_accum += dt;
                        if ts.play_accum >= 0.35 {
                            ts.play_accum = 0.0;
                            ts.epoch_idx = if ts.epoch_idx >= max_idx {
                                0
                            } else {
                                ts.epoch_idx + 1
                            };
                        }
                        ctx.request_repaint();
                    }

                    let cur_epoch = &ts.timeline.epochs[ts.epoch_idx];
                    ui.horizontal(|ui| {
                        let play_lbl = if ts.playing { "Pause" } else { "Play Drift" };
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new(play_lbl)
                                        .strong()
                                        .color(TEXT_LIGHT),
                                )
                                .fill(TEAL_FILL)
                                .rounding(8.0)
                                .min_size(egui::vec2(96.0, 32.0)),
                            )
                            .clicked()
                        {
                            ts.playing = !ts.playing;
                        }

                        ui.add_space(12.0);
                        let prev_w = ui.style().spacing.slider_width;
                        ui.style_mut().spacing.slider_width =
                            (ui.available_width() - 360.0).max(180.0);
                        let slider_resp = ui.add(
                            egui::Slider::new(&mut ts.epoch_idx, 0..=max_idx)
                                .show_value(false),
                        );
                        ui.style_mut().spacing.slider_width = prev_w;
                        if slider_resp.dragged() {
                            ts.playing = false;
                        }

                        ui.add_space(12.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "{} Ma   |   Land: {:.1}%   |   Stress: {:.2}",
                                cur_epoch.epoch_ma, cur_epoch.land_pct, cur_epoch.peak_stress
                            ))
                            .size(13.5)
                            .strong()
                            .color(GOLD_ACCENT),
                        );
                    });
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(
                            "Read-only tectonic simulation preview: scrub or pause on an epoch you like, then click 'Freeze Epoch & Enter Sculptor' to generate full high-res terrain.",
                        )
                        .size(11.5)
                        .color(TEXT_MUTED),
                    );
                }
            });

        if go_back_wizard {
            self.timeline_state = None;
            self.screen = AppScreen::CreateWizard;
            return;
        }
        if let Some(idx) = freeze_epoch {
            self.freeze_timeline_epoch(idx);
            return;
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_SPACE))
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                let response = ui.allocate_rect(rect, egui::Sense::drag());
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 0.0, BG_SPACE);

                if self.timeline_split_view {
                    let mid_x = rect.center().x;
                    let left_rect = egui::Rect::from_min_max(
                        rect.min,
                        egui::pos2(mid_x, rect.max.y),
                    );
                    let right_rect = egui::Rect::from_min_max(
                        egui::pos2(mid_x, rect.min.y),
                        rect.max,
                    );
                    let half_aspect =
                        (left_rect.width() / left_rect.height().max(1.0)).max(0.1) as f64;
                    let cam_half = self.camera_params(half_aspect);

                    self.draw_starfield(&painter, left_rect, &cam_half);
                    self.draw_starfield(&painter, right_rect, &cam_half);

                    if response.dragged_by(egui::PointerButton::Primary)
                        || response.dragged_by(egui::PointerButton::Secondary)
                        || response.dragged_by(egui::PointerButton::Middle)
                    {
                        self.apply_orbit_drag(&cam_half, left_rect, response.drag_delta());
                    }
                    if response.hovered() {
                        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                        if scroll.abs() > 0.1 {
                            self.apply_scroll_zoom(scroll);
                        }
                    }

                    if let (Some(ts), Some(renderer), Some(wgpu_state)) = (
                        &mut self.timeline_state,
                        &mut self.renderer,
                        frame.wgpu_render_state(),
                    ) {
                        if ts.uploaded_epoch != ts.epoch_idx {
                            let ep = &ts.timeline.epochs[ts.epoch_idx];
                            renderer.upload_timeline_epoch(
                                wgpu_state,
                                ts.timeline.macro_res,
                                &ep.heights_km,
                                &ep.macro_cells,
                                &ep.plates,
                            );
                            ts.uploaded_epoch = ts.epoch_idx;
                        }
                        let ppp = ctx.pixels_per_point();
                        let px_w = (rect.width() * ppp).round() as u32;
                        let px_h = (rect.height() * ppp).round() as u32;
                        renderer.ensure_size(wgpu_state, px_w, px_h);
                        let fd = Vec3::new(
                            cam_half.focus_dir.x as f32,
                            cam_half.focus_dir.y as f32,
                            cam_half.focus_dir.z as f32,
                        );
                        renderer.render_split_frame(
                            wgpu_state,
                            &cam_half,
                            (fd + Vec3::new(0.45, 0.55, 0.25)).normalize(),
                            ts.timeline.config.archetype,
                            ViewMode::Terrain,
                            self.timeline_tectonic_mode,
                            ts.timeline.config.radius_km as f32,
                            ts.timeline.config.seed,
                            0.85,
                        );
                        painter.image(
                            renderer.offscreen.egui_tex_id,
                            rect,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );
                    }

                    painter.line_segment(
                        [egui::pos2(mid_x, rect.top()), egui::pos2(mid_x, rect.bottom())],
                        egui::Stroke::new(1.5_f32, TEAL_BORDER.linear_multiply(0.55)),
                    );
                    let badge = |pos: egui::Pos2, text: &str| {
                        let b_rect = egui::Rect::from_min_size(pos, egui::vec2(170.0, 24.0));
                        painter.rect_filled(
                            b_rect,
                            6.0,
                            egui::Color32::from_rgba_unmultiplied(18, 22, 28, 200),
                        );
                        painter.rect_stroke(
                            b_rect,
                            6.0,
                            egui::Stroke::new(1.0_f32, TEAL_BORDER.linear_multiply(0.5)),
                        );
                        painter.text(
                            b_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            text,
                            egui::FontId::proportional(11.5),
                            TEXT_LIGHT,
                        );
                    };
                    badge(
                        egui::pos2(left_rect.left() + 14.0, left_rect.top() + 12.0),
                        "CARTOGRAPHIC TERRAIN",
                    );
                    let right_title = match self.timeline_tectonic_mode {
                        ViewMode::Stress => "TECTONIC STRESS",
                        _ => "TECTONIC PLATES",
                    };
                    badge(
                        egui::pos2(right_rect.left() + 14.0, right_rect.top() + 12.0),
                        right_title,
                    );
                } else {
                    let aspect = (rect.width() / rect.height().max(1.0)).max(0.1) as f64;
                    let cam = self.camera_params(aspect);

                    self.draw_starfield(&painter, rect, &cam);

                    if response.dragged_by(egui::PointerButton::Primary)
                        || response.dragged_by(egui::PointerButton::Secondary)
                        || response.dragged_by(egui::PointerButton::Middle)
                    {
                        self.apply_orbit_drag(&cam, rect, response.drag_delta());
                    }
                    if response.hovered() {
                        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                        if scroll.abs() > 0.1 {
                            self.apply_scroll_zoom(scroll);
                        }
                    }

                    if let (Some(ts), Some(renderer), Some(wgpu_state)) = (
                        &mut self.timeline_state,
                        &mut self.renderer,
                        frame.wgpu_render_state(),
                    ) {
                        if ts.uploaded_epoch != ts.epoch_idx {
                            let ep = &ts.timeline.epochs[ts.epoch_idx];
                            renderer.upload_timeline_epoch(
                                wgpu_state,
                                ts.timeline.macro_res,
                                &ep.heights_km,
                                &ep.macro_cells,
                                &ep.plates,
                            );
                            ts.uploaded_epoch = ts.epoch_idx;
                        }
                        let ppp = ctx.pixels_per_point();
                        let px_w = (rect.width() * ppp).round() as u32;
                        let px_h = (rect.height() * ppp).round() as u32;
                        renderer.ensure_size(wgpu_state, px_w, px_h);
                        let fd = Vec3::new(
                            cam.focus_dir.x as f32,
                            cam.focus_dir.y as f32,
                            cam.focus_dir.z as f32,
                        );
                        renderer.render_frame(
                            wgpu_state,
                            &cam,
                            (fd + Vec3::new(0.45, 0.55, 0.25)).normalize(),
                            ts.timeline.config.archetype,
                            self.view_mode,
                            ts.timeline.config.radius_km as f32,
                            ts.timeline.config.seed,
                            0.85,
                            &[],
                        );
                        painter.image(
                            renderer.offscreen.egui_tex_id,
                            rect,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );
                    }
                }
            });
    }

    fn ui_explorer(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if self.active.is_none() {
            self.screen = AppScreen::MainMenu;
            return;
        }

        // Keyboard shortcuts (only when no text field is focused)
        let wants_kb = ctx.wants_keyboard_input();
        if !wants_kb {
            ctx.input(|i| {
                if i.modifiers.ctrl {
                    return;
                }
                if i.key_pressed(egui::Key::V) || i.key_pressed(egui::Key::H) {
                    self.tool = EditorTool::Orbit;
                } else if i.key_pressed(egui::Key::R) {
                    self.tool = EditorTool::Raise;
                } else if i.key_pressed(egui::Key::L) {
                    self.tool = EditorTool::Lower;
                } else if i.key_pressed(egui::Key::M) {
                    self.tool = EditorTool::MountainRange;
                } else if i.key_pressed(egui::Key::S) {
                    self.tool = EditorTool::Smooth;
                } else if i.key_pressed(egui::Key::F) {
                    self.tool = EditorTool::Flatten;
                } else if i.key_pressed(egui::Key::W) {
                    self.tool = EditorTool::River;
                } else if i.key_pressed(egui::Key::D) {
                    self.tool = EditorTool::RefineSector;
                } else if i.key_pressed(egui::Key::B) {
                    self.tool = EditorTool::PaintBiome;
                    self.climate_tools_open = true;
                } else if i.key_pressed(egui::Key::C) {
                    self.tool = EditorTool::PaintClimate;
                    self.climate_tools_open = true;
                } else if i.key_pressed(egui::Key::OpenBracket) {
                    self.brush_radius_deg = (self.brush_radius_deg * 0.5).clamp(0.00005, 20.0);
                } else if i.key_pressed(egui::Key::CloseBracket) {
                    self.brush_radius_deg = (self.brush_radius_deg * 2.0).clamp(0.00005, 20.0);
                } else if i.key_pressed(egui::Key::U) {
                    self.tool = EditorTool::Measure;
                } else if i.key_pressed(egui::Key::G) {
                    self.show_grid = !self.show_grid;
                } else if i.key_pressed(egui::Key::Escape) && self.tool == EditorTool::Measure {
                    self.measure_a = None;
                    self.measure_b = None;
                }
            });
        }

        let undo_pressed = ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Z));
        let redo_pressed = ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Y));
        let save_pressed = ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::S));

        if undo_pressed {
            self.undo();
        }
        if redo_pressed {
            self.redo();
        }
        if save_pressed {
            self.save_active_world();
        }

        if self.auto_rotate {
            self.yaw += (ctx.input(|i| i.stable_dt).min(0.05) * 0.14) as f64;
            ctx.request_repaint();
        }

        // Top Bar
        let mut go_back = false;
        let mut trigger_save = false;
        let mut trigger_undo = false;
        let mut trigger_redo = false;

        egui::TopBottomPanel::top("explorer_top_bar")
            .frame(egui::Frame::none().fill(BG_CHROME).inner_margin(8.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add(egui::Button::new("< Planets").fill(BG_PANEL).rounding(8.0))
                        .clicked()
                    {
                        go_back = true;
                    }

                    ui.add_space(6.0);
                    let drawer_btn = egui::Button::new(if self.tools_expanded {
                        "Tools <"
                    } else {
                        "Tools >"
                    })
                    .fill(if self.tools_expanded { TEAL_FILL } else { BG_PANEL })
                    .rounding(8.0);
                    if ui.add(drawer_btn).clicked() {
                        self.tools_expanded = !self.tools_expanded;
                    }

                    ui.add_space(10.0);
                    if let Some(active) = &mut self.active {
                        let w_mut = Arc::make_mut(&mut active.world);
                        let name_resp = ui.add(
                            egui::TextEdit::singleline(&mut w_mut.config.name)
                                .desired_width(170.0)
                                .font(egui::FontId::proportional(15.0)),
                        );
                        if name_resp.changed() {
                            active.dirty = true;
                        }
                        let badge = if active.dirty {
                            " * Unsaved"
                        } else {
                            " * Saved"
                        };
                        ui.label(egui::RichText::new(badge).size(12.0).color(TEXT_MUTED));
                    }

                    ui.add_space(14.0);
                    if ui.button("Save").clicked() {
                        trigger_save = true;
                    }
                    if ui.button("Undo").clicked() {
                        trigger_undo = true;
                    }
                    if ui.button("Redo").clicked() {
                        trigger_redo = true;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let insp_btn = egui::Button::new(if self.inspector_open {
                            "Inspector >"
                        } else {
                            "< Inspector"
                        })
                        .fill(if self.inspector_open { TEAL_FILL } else { BG_PANEL })
                        .rounding(8.0);
                        if ui.add(insp_btn).clicked() {
                            self.inspector_open = !self.inspector_open;
                        }

                        let pill_btn =
                            |ui: &mut egui::Ui, label: &str, active_state: bool, tip: &str| {
                                ui.add(
                                    egui::Button::new(
                                        egui::RichText::new(label)
                                            .size(12.0)
                                            .color(TEXT_LIGHT),
                                    )
                                    .fill(if active_state { TEAL_FILL } else { BG_PANEL })
                                    .stroke(egui::Stroke::new(1.5_f32, TEAL_BORDER))
                                    .rounding(14.0)
                                    .min_size(egui::vec2(54.0, 28.0)),
                                )
                                .on_hover_text(tip)
                            };

                        if pill_btn(
                            ui,
                            if self.auto_rotate { "Pause" } else { "Spin" },
                            self.auto_rotate,
                            "Toggle Auto-Rotate",
                        )
                        .clicked()
                        {
                            self.auto_rotate = !self.auto_rotate;
                        }
                        if pill_btn(
                            ui,
                            "Grid",
                            self.show_grid,
                            "Toggle Lat/Lon Grid & Poles (G)",
                        )
                        .clicked()
                        {
                            self.show_grid = !self.show_grid;
                        }
                        ui.add_space(6.0);
                        for vm in [
                            ViewMode::Stress,
                            ViewMode::Plates,
                            ViewMode::Currents,
                            ViewMode::Precipitation,
                            ViewMode::Temperature,
                            ViewMode::Terrain,
                        ] {
                            let tip = match vm {
                                ViewMode::Terrain => "Biomes & Cartographic Terrain",
                                ViewMode::Temperature => "Mean Annual Temperature (°C)",
                                ViewMode::Precipitation => "Annual Precipitation (mm/yr)",
                                ViewMode::Currents => "Warm/Cold Ocean Currents & Surface Winds",
                                ViewMode::Plates => "Tectonic Plates",
                                ViewMode::Stress => "Plate Boundary Stress & Uplift Zones",
                            };
                            if pill_btn(ui, vm.label(), self.view_mode == vm, tip).clicked() {
                                self.view_mode = vm;
                            }
                        }
                    });
                });
            });

        if trigger_save {
            self.save_active_world();
        }
        if trigger_undo {
            self.undo();
        }
        if trigger_redo {
            self.redo();
        }
        if go_back {
            if self.active.as_ref().is_some_and(|a| a.dirty) {
                self.save_active_world();
            }
            self.active = None;
            self.refresh_world_list();
            self.screen = AppScreen::MainMenu;
            return;
        }

        // LEFT BAR: Terrain Tools + Collapsible Climate Editing Menu
        let left_width = if self.tools_expanded { 176.0 } else { 54.0 };
        egui::SidePanel::left("explorer_tools_panel")
            .exact_width(left_width)
            .frame(egui::Frame::none().fill(BG_PANEL).inner_margin(8.0))
            .show(ctx, |ui| {
                let draw_tool_btn = |ui: &mut egui::Ui, tool_item: EditorTool, current: &mut EditorTool| {
                    let selected = *current == tool_item;
                    let row_h = 32.0;
                    let row_w = ui.available_width();
                    let (rect, resp) =
                        ui.allocate_exact_size(egui::vec2(row_w, row_h), egui::Sense::click());
                    let painter = ui.painter_at(rect);
                    let fill = if selected {
                        TEAL_FILL
                    } else if resp.hovered() {
                        egui::Color32::from_rgb(52, 56, 62)
                    } else {
                        BG_CHROME
                    };
                    painter.rect_filled(rect, 7.0, fill);
                    if selected {
                        painter.rect_stroke(rect, 7.0, egui::Stroke::new(1.5_f32, TEAL_BORDER));
                    }

                    let icon_rect = egui::Rect::from_min_size(
                        rect.min + egui::vec2(4.0, 1.0),
                        egui::vec2(30.0, 30.0),
                    );
                    draw_tool_icon(&painter, icon_rect, tool_item, TEXT_LIGHT);

                    if self.tools_expanded {
                        painter.text(
                            egui::pos2(rect.left() + 40.0, rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            tool_item.short_label(),
                            egui::FontId::proportional(13.0),
                            TEXT_LIGHT,
                        );
                    }
                    if resp.on_hover_text(tool_item.short_label()).clicked() {
                        *current = tool_item;
                    }
                    ui.add_space(4.0);
                };

                egui::ScrollArea::vertical().show(ui, |ui| {
                    if self.tools_expanded {
                        ui.label(
                            egui::RichText::new("TOOLS")
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(6.0);
                    }
                    for t in EditorTool::BASE_TOOLS {
                        draw_tool_btn(ui, t, &mut self.tool);
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(4.0);

                    // Collapsible Climate Tools Menu
                    let clim_header = if self.tools_expanded {
                        if self.climate_tools_open {
                            "v Climate Tools"
                        } else {
                            "> Climate Tools"
                        }
                    } else if self.climate_tools_open {
                        "v"
                    } else {
                        ">"
                    };
                    let hdr_btn = egui::Button::new(
                        egui::RichText::new(clim_header)
                            .size(12.0)
                            .strong()
                            .color(TEAL_BORDER),
                    )
                    .fill(BG_SEARCH)
                    .rounding(6.0)
                    .min_size(egui::vec2(ui.available_width(), 26.0));
                    if ui
                        .add(hdr_btn)
                        .on_hover_text("Toggle Climate & Biome Editing Tools")
                        .clicked()
                    {
                        self.climate_tools_open = !self.climate_tools_open;
                    }

                    if self.climate_tools_open {
                        ui.add_space(4.0);
                        for t in EditorTool::CLIMATE_TOOLS {
                            draw_tool_btn(ui, t, &mut self.tool);
                        }
                    }
                });
            });

        // RIGHT BAR: Inspector Menu (Tool Options + Climate Controls + Telemetry + Notes)
        if self.inspector_open {
            egui::SidePanel::right("explorer_inspector_panel")
                .exact_width(278.0)
                .frame(egui::Frame::none().fill(BG_PANEL).inner_margin(12.0))
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.label(
                            egui::RichText::new("INSPECTOR")
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(4.0);
                        ui.heading(
                            egui::RichText::new(self.tool.full_title())
                                .size(17.0)
                                .color(TEAL_BORDER),
                        );
                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(8.0);

                        if self.tool.is_brush() {
                            ui.label(
                                egui::RichText::new("TOOL OPTIONS")
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                            );
                            ui.add_space(6.0);

                            if self.tool == EditorTool::Raise {
                                ui.checkbox(&mut self.raise_out_of_sea, "Raise out of sea")
                                    .on_hover_text(
                                        "Lifts submerged seafloor strictly to a flat coastal plain (+0.25 km) above sea level.",
                                    );
                                ui.add_space(6.0);
                            }

                            ui.add(
                                egui::Slider::new(&mut self.brush_radius_deg, 0.00005..=20.0)
                                    .logarithmic(true)
                                    .max_decimals(5)
                                    .text("Radius (deg)"),
                            );
                            if let Some(active) = &self.active {
                                let r_km = (self.brush_radius_deg as f64).to_radians()
                                    * active.world.config.radius_km;
                                let r_str = if r_km < 1.0 {
                                    format!("Brush Radius: {:.0} m", r_km * 1000.0)
                                } else {
                                    format!("Brush Radius: {:.2} km", r_km)
                                };
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(r_str).size(11.5).color(TEXT_MUTED));
                                    if ui
                                        .small_button("Fit View")
                                        .on_hover_text("Match brush size to current camera zoom ([ / ] keys halve/double)")
                                        .clicked()
                                    {
                                        let deg = ((self.zoom_level * 0.085).to_degrees())
                                            .clamp(0.00005, 20.0) as f32;
                                        self.brush_radius_deg = deg;
                                    }
                                });
                            }

                            if self.tool == EditorTool::PaintBiome {
                                ui.add_space(6.0);
                                let selected_text = match self.paint_biome_choice {
                                    Some(b) => b.label(),
                                    None => "Auto (Restore Physical Biome)",
                                };
                                egui::ComboBox::from_label("Biome")
                                    .selected_text(selected_text)
                                    .width(235.0)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut self.paint_biome_choice,
                                            None,
                                            "Auto (Restore Physical Biome)",
                                        );
                                        ui.separator();
                                        for &b in &BiomeId::ALL {
                                            let [r, g, bl] = b.color_srgb();
                                            let swatch = egui::Color32::from_rgb(r, g, bl);
                                            ui.horizontal(|ui| {
                                                let (sr, _) = ui.allocate_exact_size(
                                                    egui::vec2(12.0, 12.0),
                                                    egui::Sense::hover(),
                                                );
                                                ui.painter().rect_filled(sr, 2.0, swatch);
                                                ui.selectable_value(
                                                    &mut self.paint_biome_choice,
                                                    Some(b),
                                                    b.label(),
                                                );
                                            });
                                        }
                                    });
                            } else if self.tool == EditorTool::PaintClimate {
                                ui.add_space(6.0);
                                ui.add(
                                    egui::Slider::new(
                                        &mut self.paint_climate_temp_delta,
                                        -15.0..=15.0,
                                    )
                                    .text("Temp Shift (C)"),
                                );
                                ui.add(
                                    egui::Slider::new(
                                        &mut self.paint_climate_precip_delta,
                                        -0.6..=0.8,
                                    )
                                    .text("Moisture Shift"),
                                );
                            } else if !(self.tool == EditorTool::Raise && self.raise_out_of_sea) {
                                ui.add(
                                    egui::Slider::new(&mut self.brush_strength, 0.1..=2.0)
                                        .text("Strength"),
                                );
                                ui.add(
                                    egui::Slider::new(&mut self.brush_falloff, 0.6..=2.5)
                                        .text("Falloff"),
                                );
                            }
                        } else if self.tool == EditorTool::Orbit {
                            ui.label(
                                egui::RichText::new(
                                    "Left-drag or Right-drag to orbit. Scroll wheel zooms smoothly into LOD 0..10.",
                                )
                                .size(12.5)
                                .color(TEXT_MUTED),
                            );
                        } else if self.tool == EditorTool::River {
                            ui.label(
                                egui::RichText::new(
                                    "Click high terrain to place a spring. Water flows downhill to the sea or fills a topographic lake.",
                                )
                                .size(12.5)
                                .color(TEXT_MUTED),
                            );
                        } else if self.tool == EditorTool::RefineSector {
                            ui.label(
                                egui::RichText::new(
                                    format!(
                                        "Click any square region tile on the globe to synthesize {}x{} coastal bays, gullies & alpine ridges inside that tile.",
                                        LOCAL_SECTOR_RES, LOCAL_SECTOR_RES
                                    ),
                                )
                                .size(12.5)
                                .color(TEXT_MUTED),
                            );
                        } else if self.tool == EditorTool::Measure {
                            ui.label(
                                egui::RichText::new(
                                    "Left-click two points on the globe. Right-click, press Esc, or click X on the globe pill to clear.",
                                )
                                .size(12.5)
                                .color(TEXT_MUTED),
                            );
                        }

                        ui.add_space(12.0);
                        ui.separator();
                        ui.add_space(8.0);

                        if let Some(active) = &mut self.active {
                            ui.label(
                                egui::RichText::new("PLANETARY CLIMATE")
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                            );
                            ui.add_space(4.0);
                            let cp = &active.world.climate.params;
                            ui.label(format!("Mean Temp: {:.1} C", cp.mean_global_temp_c));
                            ui.label(format!("Tectonic CO2: {:.0} ppm", cp.tectonic_co2_ppm));
                            ui.label(format!("Hadley Edge: +/-{:.1} deg", cp.hadley_edge_deg));
                            ui.add_space(4.0);

                            let mut tilt = cp.axial_tilt_deg;
                            let mut solar = cp.solar_flux_rel;
                            let mut gh = cp.greenhouse_rel;
                            let mut moist = cp.moisture_scale;
                            let mut params_changed = false;

                            params_changed |= ui
                                .add(egui::Slider::new(&mut tilt, 0.0..=45.0).text("Axial Tilt"))
                                .changed();
                            params_changed |= ui
                                .add(egui::Slider::new(&mut solar, 0.5..=1.6).text("Solar Flux"))
                                .changed();
                            params_changed |= ui
                                .add(egui::Slider::new(&mut gh, 0.4..=2.2).text("Greenhouse"))
                                .changed();
                            params_changed |= ui
                                .add(egui::Slider::new(&mut moist, 0.2..=2.0).text("Moisture"))
                                .changed();

                            ui.checkbox(
                                &mut self.auto_recompute_climate,
                                "Auto-update climate on sculpt",
                            );
                            let recompute_clicked =
                                ui.button("Recalculate Climate from Terrain").clicked();

                            if params_changed || recompute_clicked {
                                let w_mut = Arc::make_mut(&mut active.world);
                                w_mut.climate.params.axial_tilt_deg = tilt;
                                w_mut.climate.params.solar_flux_rel = solar;
                                w_mut.climate.params.greenhouse_rel = gh;
                                w_mut.climate.params.moisture_scale = moist;
                                w_mut.recompute_climate();
                                active.needs_climate_upload = true;
                                active.dirty = true;
                            }

                            ui.add_space(12.0);
                            ui.separator();
                            ui.add_space(8.0);

                            let d = &active.world.differentiation;
                            ui.label(
                                egui::RichText::new("PLANET TELEMETRY")
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                            );
                            ui.add_space(4.0);
                            ui.label(format!("Archetype: {}", active.world.config.archetype.label()));
                            ui.label(format!("Radius: {:.0} km", active.world.config.radius_km));
                            ui.label(format!("Gravity: {:.2} m/s^2", d.surface_gravity_ms2));
                            ui.label(format!("Density: {:.2} g/cm^3", d.mean_density_g_cm3));
                            ui.label(format!("Regime: {}", d.tectonic_regime.label()));
                            ui.label(format!("Plates: {}", active.world.plates.len()));
                            ui.label(format!(
                                "Refined Sectors: {}",
                                active
                                    .world
                                    .local_sectors
                                    .keys()
                                    .filter(|s| s.lod == LOCAL_SECTOR_LOD)
                                    .count()
                            ));

                            ui.add_space(12.0);
                            ui.separator();
                            ui.add_space(8.0);
                            ui.label(
                                egui::RichText::new("WORLD NOTES")
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                            );
                            ui.add_space(4.0);
                            let w_mut = Arc::make_mut(&mut active.world);
                            if ui
                                .add(
                                    egui::TextEdit::multiline(&mut w_mut.config.notes)
                                        .hint_text("Notes...")
                                        .desired_rows(4)
                                        .desired_width(f32::INFINITY),
                                )
                                .changed()
                            {
                                active.dirty = true;
                            }
                        }

                        if let Some(toast) = &self.status_toast {
                            ui.add_space(10.0);
                            ui.label(egui::RichText::new(toast).size(12.0).color(TEAL_BORDER));
                        }
                    });
                });
        }

        // CENTER: Space + Starfield + Z-Buffered Streamed Globe Viewport
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_SPACE))
            .show(ctx, |ui| {
                let available = ui.available_size();
                let (rect, response) =
                    ui.allocate_exact_size(available, egui::Sense::click_and_drag());

                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 0.0, BG_SPACE);

                let aspect = (rect.width() / rect.height().max(1.0)).max(0.1) as f64;
                let cam = self.camera_params(aspect);

                // 1. Parallax 3D Starfield
                self.draw_starfield(&painter, rect, &cam);

                // Orbit & Zoom controls (exact 1:1 mouse-to-surface tracking down to sub-km!)
                let orbit_drag = response.dragged_by(egui::PointerButton::Secondary)
                    || response.dragged_by(egui::PointerButton::Middle)
                    || (response.dragged_by(egui::PointerButton::Primary)
                        && self.tool == EditorTool::Orbit);
                if orbit_drag {
                    self.apply_orbit_drag(&cam, rect, response.drag_delta());
                    self.auto_rotate = false;
                }

                if response.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        self.apply_scroll_zoom(scroll);
                    }
                }

                // Exact cancellation-free analytical raycast at all altitudes down to ~32 m
                let pointer_pos = ctx
                    .pointer_latest_pos()
                    .filter(|p| rect.contains(*p))
                    .or_else(|| response.hover_pos())
                    .or_else(|| response.interact_pointer_pos());

                let pointer_dir = pointer_pos.and_then(|pos| {
                    let ndc_x = (((pos.x - rect.left()) / rect.width()) * 2.0 - 1.0) as f64;
                    let ndc_y = (1.0 - ((pos.y - rect.top()) / rect.height()) * 2.0) as f64;
                    let forward = -cam.focus_dir;
                    let ray_dir = (forward
                        + cam.right * (ndc_x * cam.aspect * cam.tan_half_fov)
                        + cam.up * (ndc_y * cam.tan_half_fov))
                        .normalize();
                    ray_sphere_intersect_cam(cam.focus_dir, cam.alt_rad, ray_dir)
                });

                if let (Some(dir), Some(active)) = (pointer_dir, &self.active) {
                    let (lat, lon) = dir_to_lat_lon(dir);
                    let (elev, _, _) = active.world.sample_bicubic_or_smooth(dir);
                    let cc = active.world.sample_climate(dir);
                    self.hover_info = Some((
                        lat,
                        lon,
                        elev,
                        cc.biome.label().to_string(),
                        cc.temp_mean_c,
                        cc.precip_mm,
                    ));
                } else {
                    self.hover_info = None;
                }

                let now_sec = ctx.input(|i| i.time);
                while let Some((_, t)) = self.brush_trail.front() {
                    if now_sec - *t > 0.45 {
                        self.brush_trail.pop_front();
                    } else {
                        break;
                    }
                }
                if !self.brush_trail.is_empty() {
                    ctx.request_repaint();
                }

                // Tool Interactions (zero-lag GPU partial updates)
                if let Some(active) = &mut self.active {
                    if self.tool.is_brush() {
                        let primary_down = response.is_pointer_button_down_on()
                            && ui.input(|i| i.pointer.primary_down());
                        if primary_down {
                            if active.stroke_snapshot.is_none() {
                                active.stroke_snapshot = Some(active.world.snapshot());
                                if self.tool == EditorTool::Flatten {
                                    active.flatten_target_km =
                                        pointer_dir.map(|d| active.world.sample_bicubic_or_smooth(d).0);
                                }
                            }
                            if let Some(hit) = pointer_dir {
                                self.brush_trail.push_back((hit, now_sec));
                                let rad = (self.brush_radius_deg as f64).to_radians();
                                let w = Arc::make_mut(&mut active.world);
                                if self.tool == EditorTool::PaintBiome {
                                    if w.paint_biome(hit, rad, self.paint_biome_choice) {
                                        active.needs_climate_upload = true;
                                        active.dirty = true;
                                    }
                                } else if self.tool == EditorTool::PaintClimate {
                                    if w.paint_climate_brush(
                                        hit,
                                        rad,
                                        self.paint_climate_temp_delta * 0.25,
                                        self.paint_climate_precip_delta * 0.15,
                                    ) {
                                        active.needs_climate_upload = true;
                                        active.dirty = true;
                                    }
                                } else {
                                    let step_dirty = match self.tool {
                                        EditorTool::Raise => {
                                            if self.raise_out_of_sea {
                                                w.paint_raise_out_of_sea(hit, rad)
                                            } else {
                                                w.paint_elevation(
                                                    hit,
                                                    rad,
                                                    self.brush_strength,
                                                    self.brush_falloff,
                                                )
                                            }
                                        }
                                        EditorTool::Lower => w.paint_elevation(
                                            hit,
                                            rad,
                                            -self.brush_strength,
                                            self.brush_falloff,
                                        ),
                                        EditorTool::MountainRange => w.paint_mountain_range(
                                            hit,
                                            self.prev_brush_dir,
                                            rad,
                                            self.brush_strength,
                                        ),
                                        EditorTool::Smooth => w.paint_smooth(
                                            hit,
                                            rad,
                                            (self.brush_strength * 0.45).clamp(0.1, 0.85),
                                        ),
                                        EditorTool::Flatten => {
                                            let target = active.flatten_target_km.unwrap_or(0.5);
                                            w.paint_flatten(
                                                hit,
                                                rad,
                                                target,
                                                (self.brush_strength * 0.65).clamp(0.35, 1.0),
                                            )
                                        }
                                        _ => [None; 6],
                                    };
                                    merge_dirty_rects(&mut active.pending_dirty_rects, step_dirty);
                                    active.dirty = true;
                                }
                                self.prev_brush_dir = Some(hit);
                            }
                        } else if let Some(snap) = active.stroke_snapshot.take() {
                            active.undo_stack.push(snap);
                            active.redo_stack.clear();
                            active.flatten_target_km = None;
                            self.prev_brush_dir = None;
                            if self.auto_recompute_climate
                                && !matches!(
                                    self.tool,
                                    EditorTool::PaintBiome | EditorTool::PaintClimate
                                )
                            {
                                Arc::make_mut(&mut active.world).recompute_climate();
                                active.needs_climate_upload = true;
                            }
                        }
                    } else if self.tool == EditorTool::River && response.clicked() {
                        if let Some(hit) = pointer_dir {
                            active.undo_stack.push(active.world.snapshot());
                            active.redo_stack.clear();
                            let w = Arc::make_mut(&mut active.world);
                            w.carve_river_from_source(hit);
                            active.dirty = true;
                            active.needs_river_upload = true;
                        }
                    } else if self.tool == EditorTool::RefineSector && response.clicked() {
                        if let Some(hit) = pointer_dir {
                            active.undo_stack.push(active.world.snapshot());
                            active.redo_stack.clear();
                            let w = Arc::make_mut(&mut active.world);
                            let sid = w.refine_sector_at(hit);
                            active.dirty = true;
                            active.needs_sector_upload = true;
                            self.status_toast = Some(format!(
                                "Refined tile ({}, {}) to {}x{} local detail",
                                sid.x, sid.y, LOCAL_SECTOR_RES, LOCAL_SECTOR_RES
                            ));
                        }
                    } else if self.tool == EditorTool::Measure {
                        if response.clicked_by(egui::PointerButton::Secondary) {
                            self.measure_a = None;
                            self.measure_b = None;
                        } else if response.clicked_by(egui::PointerButton::Primary) {
                            if let Some(hit) = pointer_dir {
                                if self.measure_a.is_none() || self.measure_b.is_some() {
                                    self.measure_a = Some(hit);
                                    self.measure_b = None;
                                } else {
                                    self.measure_b = Some(hit);
                                }
                            }
                        }
                    }
                }

                // 2. Instant GPU Upload Sync + Per-Pixel Cartographic Sphere Render
                if let (Some(active), Some(renderer), Some(wgpu_state)) = (
                    &mut self.active,
                    &mut self.renderer,
                    frame.wgpu_render_state(),
                ) {
                    if active.needs_full_upload {
                        renderer.upload_full_world(wgpu_state, &active.world);
                        active.needs_full_upload = false;
                        active.needs_climate_upload = false;
                        active.needs_river_upload = false;
                        active.needs_sector_upload = false;
                        active.pending_dirty_rects = None;
                    } else {
                        if let Some(dirty) = active.pending_dirty_rects.take() {
                            renderer.upload_dirty_rects(wgpu_state, &active.world, &dirty);
                        }
                        if active.needs_climate_upload {
                            renderer.upload_climate(wgpu_state, &active.world);
                            active.needs_climate_upload = false;
                        }
                        if active.needs_sector_upload {
                            renderer.upload_all_detail_sectors(wgpu_state, &active.world);
                            active.needs_sector_upload = false;
                        }
                        if active.needs_river_upload {
                            renderer.upload_rivers(wgpu_state, &active.world);
                            active.needs_river_upload = false;
                        }
                    }

                    let ppp = ctx.pixels_per_point();
                    let px_w = (rect.width() * ppp).round() as u32;
                    let px_h = (rect.height() * ppp).round() as u32;
                    renderer.ensure_size(wgpu_state, px_w, px_h);
                    let fd = Vec3::new(
                        cam.focus_dir.x as f32,
                        cam.focus_dir.y as f32,
                        cam.focus_dir.z as f32,
                    );
                    renderer.render_frame(
                        wgpu_state,
                        &cam,
                        (fd + Vec3::new(0.45, 0.55, 0.25)).normalize(),
                        active.world.config.archetype,
                        self.view_mode,
                        active.world.config.radius_km as f32,
                        active.world.config.seed,
                        1.0,
                        &active.world.lakes,
                    );

                    painter.image(
                        renderer.offscreen.egui_tex_id,
                        rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                }

                // Exact f64 unit-sphere overlay projection (zero jitter even at 32 m street zoom!)
                let project_visible = |p: DVec3| Self::project_visible_cam(&cam, rect, p);

                // 3. Highlight Refined & Hovered Quasi-Square Tiles when RefineSector tool is active
                if self.tool == EditorTool::RefineSector {
                    if let Some(active) = &self.active {
                        let draw_sector_box = |sid: planetaria_core::TileId, stroke: egui::Stroke| {
                            let (lat0, lat1, lon0, lon1) = sector_lat_lon_bounds(sid);
                            let segs = 6usize;
                            let mut ring = Vec::with_capacity(segs * 4 + 1);
                            for k in 0..segs {
                                let t = k as f64 / segs as f64;
                                ring.push(lat_lon_to_sphere(lat0, lon0 + (lon1 - lon0) * t));
                            }
                            for k in 0..segs {
                                let t = k as f64 / segs as f64;
                                ring.push(lat_lon_to_sphere(lat0 + (lat1 - lat0) * t, lon1));
                            }
                            for k in 0..segs {
                                let t = k as f64 / segs as f64;
                                ring.push(lat_lon_to_sphere(lat1, lon1 - (lon1 - lon0) * t));
                            }
                            for k in 0..=segs {
                                let t = k as f64 / segs as f64;
                                ring.push(lat_lon_to_sphere(lat1 - (lat1 - lat0) * t, lon0));
                            }
                            let mut prev: Option<egui::Pos2> = None;
                            for d in ring {
                                if let Some(sp) = project_visible(d) {
                                    if let Some(pp) = prev {
                                        painter.line_segment([pp, sp], stroke);
                                    }
                                    prev = Some(sp);
                                } else {
                                    prev = None;
                                }
                            }
                        };

                        for &sid in active.world.local_sectors.keys() {
                            if sid.lod == LOCAL_SECTOR_LOD {
                                draw_sector_box(sid, egui::Stroke::new(1.5_f32, TEAL_BORDER));
                            }
                        }
                        if let Some(hit) = pointer_dir {
                            let hover_sid = TectonicWorld::dir_to_sector_id(hit);
                            draw_sector_box(hover_sid, egui::Stroke::new(2.0_f32, GOLD_ACCENT));
                        }
                    }
                }

                // 4. Live Brush Cursor Ring & Fading Cursor Trail
                if self.tool.is_brush() {
                    for &(trail_dir, t) in &self.brush_trail {
                        let age = ((now_sec - t) / 0.45).clamp(0.0, 1.0) as f32;
                        let alpha = ((1.0 - age) * 180.0) as u8;
                        if let Some(pt) = project_visible(trail_dir) {
                            painter.circle_filled(
                                pt,
                                3.5 * (1.0 - age * 0.5),
                                egui::Color32::from_rgba_unmultiplied(72, 162, 184, alpha),
                            );
                        }
                    }

                    if let Some(hit) = pointer_dir {
                        let rad = (self.brush_radius_deg as f64).to_radians();
                        let ref_up = if hit.y.abs() < 0.9 {
                            DVec3::Y
                        } else {
                            DVec3::X
                        };
                        let tu = hit.cross(ref_up).normalize();
                        let tv = hit.cross(tu).normalize();
                        let mut prev: Option<egui::Pos2> = None;
                        for k in 0..=48 {
                            let ang = (k as f64 / 48.0) * std::f64::consts::TAU;
                            let tangent = tu * ang.cos() + tv * ang.sin();
                            let rim = (hit * rad.cos() + tangent * rad.sin()).normalize();
                            if let Some(sp) = project_visible(rim) {
                                if let Some(pp) = prev {
                                    painter.line_segment(
                                        [pp, sp],
                                        egui::Stroke::new(1.8_f32, TEAL_BORDER),
                                    );
                                }
                                prev = Some(sp);
                            } else {
                                prev = None;
                            }
                        }
                    }
                }

                // 5. Lat/Lon Graticule Grid + Equator + Poles
                if self.show_grid {
                    let subtle_line = egui::Color32::from_rgba_unmultiplied(170, 195, 215, 70);
                    let equator_stroke = egui::Stroke::new(2.0_f32, GOLD_ACCENT);
                    let grid_stroke = egui::Stroke::new(1.0_f32, subtle_line);

                    for lat_deg in [-60, -30, 0, 30, 60] {
                        let lat = (lat_deg as f64).to_radians();
                        let stroke = if lat_deg == 0 {
                            equator_stroke
                        } else {
                            grid_stroke
                        };
                        let mut prev: Option<egui::Pos2> = None;
                        for step in 0..=72 {
                            let lon = (step as f64 / 72.0) * std::f64::consts::TAU;
                            let p = DVec3::new(
                                lat.cos() * lon.cos(),
                                lat.sin(),
                                lat.cos() * lon.sin(),
                            );
                            if let Some(sp) = project_visible(p) {
                                if let Some(pp) = prev {
                                    painter.line_segment([pp, sp], stroke);
                                }
                                prev = Some(sp);
                            } else {
                                prev = None;
                            }
                        }
                    }

                    for lon_deg in (0..360).step_by(30) {
                        let lon = (lon_deg as f64).to_radians();
                        let stroke = if lon_deg == 0 {
                            egui::Stroke::new(1.4_f32, TEAL_BORDER)
                        } else {
                            grid_stroke
                        };
                        let mut prev: Option<egui::Pos2> = None;
                        for step in 0..=48 {
                            let lat = -std::f64::consts::FRAC_PI_2
                                + (step as f64 / 48.0) * std::f64::consts::PI;
                            let p = DVec3::new(
                                lat.cos() * lon.cos(),
                                lat.sin(),
                                lat.cos() * lon.sin(),
                            );
                            if let Some(sp) = project_visible(p) {
                                if let Some(pp) = prev {
                                    painter.line_segment([pp, sp], stroke);
                                }
                                prev = Some(sp);
                            } else {
                                prev = None;
                            }
                        }
                    }

                    if let Some(np) = project_visible(DVec3::Y) {
                        painter.circle_filled(np, 5.0, GOLD_ACCENT);
                        painter.text(
                            np + egui::vec2(8.0, -4.0),
                            egui::Align2::LEFT_CENTER,
                            "N (90N)",
                            egui::FontId::proportional(12.0),
                            GOLD_ACCENT,
                        );
                    }
                    if let Some(sp) = project_visible(DVec3::NEG_Y) {
                        painter.circle_filled(sp, 5.0, GOLD_ACCENT);
                        painter.text(
                            sp + egui::vec2(8.0, 4.0),
                            egui::Align2::LEFT_CENTER,
                            "S (90S)",
                            egui::FontId::proportional(12.0),
                            GOLD_ACCENT,
                        );
                    }
                    let eq_dir = DVec3::new(cam.focus_dir.x, 0.0, cam.focus_dir.z).normalize_or_zero();
                    if eq_dir.length_squared() > 0.5 {
                        if let Some(ep) = project_visible(eq_dir) {
                            painter.text(
                                ep + egui::vec2(0.0, -10.0),
                                egui::Align2::CENTER_BOTTOM,
                                "EQUATOR 0",
                                egui::FontId::proportional(11.5),
                                GOLD_ACCENT,
                            );
                        }
                    }
                }

                // 6. On-Globe Distance Measurement Arc + Exact Surface Pins + Reset Pill
                if let Some(a) = self.measure_a {
                    if let Some(pa) = project_visible(a) {
                        painter.circle_filled(pa, 5.0, GOLD_ACCENT);
                        painter.circle_stroke(pa, 6.5, egui::Stroke::new(1.5_f32, BG_SPACE));
                    }
                    if let (Some(b), Some(active)) = (self.measure_b, &self.active) {
                        let mut prev: Option<egui::Pos2> = None;
                        for i in 0..=32 {
                            let t = i as f64 / 32.0;
                            let p = a.lerp(b, t).normalize();
                            if let Some(sp) = project_visible(p) {
                                if let Some(pp) = prev {
                                    painter.line_segment(
                                        [pp, sp],
                                        egui::Stroke::new(2.5_f32, GOLD_ACCENT),
                                    );
                                }
                                prev = Some(sp);
                            } else {
                                prev = None;
                            }
                        }
                        if let Some(pb) = project_visible(b) {
                            painter.circle_filled(pb, 5.0, GOLD_ACCENT);
                            painter.circle_stroke(pb, 6.5, egui::Stroke::new(1.5_f32, BG_SPACE));
                        }

                        let mid = a.lerp(b, 0.5).normalize();
                        if let Some(pm) = project_visible(mid) {
                            let km =
                                great_circle_distance_km(a, b, active.world.config.radius_km);
                            let dist_label = if km < 1.0 {
                                format!("{:.0} m", km * 1000.0)
                            } else if km < 25.0 {
                                format!("{:.2} km", km)
                            } else {
                                format!("{:.1} km", km)
                            };
                            let area_id = egui::Id::new("on_globe_measure_pill");
                            egui::Area::new(area_id)
                                .fixed_pos(pm + egui::vec2(-65.0, -36.0))
                                .show(ctx, |ui| {
                                    egui::Frame::none()
                                        .fill(BG_SEARCH)
                                        .stroke(egui::Stroke::new(1.2_f32, GOLD_ACCENT))
                                        .rounding(10.0)
                                        .inner_margin(egui::Margin::symmetric(10.0, 5.0))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    egui::RichText::new(dist_label)
                                                        .size(13.0)
                                                        .strong()
                                                        .color(TEXT_LIGHT),
                                                );
                                                if ui
                                                    .small_button("X")
                                                    .on_hover_text("Clear measurement (Esc)")
                                                    .clicked()
                                                {
                                                    self.measure_a = None;
                                                    self.measure_b = None;
                                                }
                                            });
                                        });
                                });
                        }
                    }
                }

                // 7. Bottom Telemetry + GPU Engine Stats
                if let Some(active) = &self.active {
                    let effective_alt_km = self.zoom_level * active.world.config.radius_km;
                    let alt_str = if effective_alt_km < 1.0 {
                        format!("{:.0} m", effective_alt_km * 1000.0)
                    } else if effective_alt_km < 25.0 {
                        format!("{:.2} km", effective_alt_km)
                    } else {
                        format!("{:.0} km", effective_alt_km)
                    };
                    let res = active.world.resolution;
                    let refined_cnt = active
                        .world
                        .local_sectors
                        .keys()
                        .filter(|s| s.lod == LOCAL_SECTOR_LOD)
                        .count();
                    let stats_str = format!(
                        "GPU {}x{}x6  |  Rivers: {}  |  Refined Tiles: {}  |  ",
                        res,
                        res,
                        active.world.rivers.len(),
                        refined_cnt
                    );

                    let hud_text = if let Some((lat, lon, elev, biome, temp_c, precip_mm)) =
                        &self.hover_info
                    {
                        format!(
                            "{}Alt: {}  |  {:.3}°, {:.3}°  |  Elev: {:.2} km  |  {:.1} C  |  {:.0} mm  |  {}",
                            stats_str, alt_str, lat, lon, elev, temp_c, precip_mm, biome
                        )
                    } else {
                        format!(
                            "{}View Alt: {}   |   Scroll: Zoom  |  Right-drag: Orbit",
                            stats_str, alt_str
                        )
                    };
                    painter.text(
                        rect.right_bottom() + egui::vec2(-16.0, -14.0),
                        egui::Align2::RIGHT_BOTTOM,
                        hud_text,
                        egui::FontId::proportional(12.0),
                        TEXT_MUTED,
                    );
                }
            });
    }
}

fn merge_dirty_rects(dst: &mut Option<DirtyFaceRects>, src: DirtyFaceRects) {
    match dst {
        None => {
            if src.iter().any(|r| r.is_some()) {
                *dst = Some(src);
            }
        }
        Some(prev) => {
            for i in 0..6 {
                if let Some(s) = src[i] {
                    prev[i] = Some(match prev[i] {
                        Some(p) => [
                            p[0].min(s[0]),
                            p[1].min(s[1]),
                            p[2].max(s[2]),
                            p[3].max(s[3]),
                        ],
                        None => s,
                    });
                }
            }
        }
    }
}

impl eframe::App for PlanetariaApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let mut style = (*ctx.style()).clone();
        style.visuals.panel_fill = BG_CHROME;
        style.visuals.window_fill = BG_PANEL;
        style.visuals.widgets.noninteractive.fg_stroke.color = TEXT_LIGHT;
        ctx.set_style(style);

        match self.screen {
            AppScreen::MainMenu => self.ui_main_menu(ctx),
            AppScreen::CreateWizard => self.ui_create_wizard(ctx),
            AppScreen::Simulating => self.ui_simulating(ctx),
            AppScreen::Timeline => self.ui_timeline(ctx, frame),
            AppScreen::Explorer => self.ui_explorer(ctx, frame),
        }

        // Grey out the entire window while installing the downloaded update
        let installing_ver = self.update_status.lock().ok().and_then(|g| {
            if let UpdateStatus::Installing { version } = &*g {
                Some(version.clone())
            } else {
                None
            }
        });
        if let Some(ver) = installing_ver {
            ctx.request_repaint();
            let screen_rect = ctx.screen_rect();
            let layer_id = egui::LayerId::new(egui::Order::Foreground, egui::Id::new("install_dim"));
            let painter = ctx.layer_painter(layer_id);
            painter.rect_filled(
                screen_rect,
                0.0,
                egui::Color32::from_rgba_unmultiplied(12, 14, 18, 185),
            );
            egui::Area::new(egui::Id::new("install_modal"))
                .order(egui::Order::Tooltip)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(BG_PANEL)
                        .stroke(egui::Stroke::new(1.5_f32, TEAL_BORDER))
                        .rounding(12.0)
                        .inner_margin(28.0)
                        .show(ui, |ui| {
                            ui.vertical_centered(|ui| {
                                ui.add(egui::Spinner::new().size(32.0));
                                ui.add_space(12.0);
                                ui.label(
                                    egui::RichText::new(format!("Installing Planetaria {}...", ver))
                                        .size(18.0)
                                        .strong()
                                        .color(TEXT_LIGHT),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    egui::RichText::new("Updating executable in place, please wait.")
                                        .size(13.0)
                                        .color(TEXT_MUTED),
                                );
                            });
                        });
                });
        }
    }
}

fn main() -> eframe::Result<()> {
    cleanup_old_exe();
    let app_icon = egui::IconData {
        rgba: APP_ICON_RGBA.to_vec(),
        width: 128,
        height: 128,
    };
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("Planetaria")
            .with_icon(std::sync::Arc::new(app_icon))
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([920.0, 600.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Planetaria",
        options,
        Box::new(|cc| Ok(Box::new(PlanetariaApp::new(cc)))),
    )
}
