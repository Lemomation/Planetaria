#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod globe_renderer;

use eframe::egui;
use eframe::egui_wgpu;
use glam::{DVec3, Mat4, Vec3};
use globe_renderer::{
    build_planet_cubemap, ray_sphere_intersect, GlobeCallback, GlobeGpuState, PlanetCubeData,
    ViewMode,
};
use planetaria_core::{
    dir_to_lat_lon, great_circle_distance_km, DifferentiationProfile, PlanetArchetype,
    PlanetConfig, SplitMix64,
};
use planetaria_tectonics::{
    delete_world, format_bytes, list_worlds, load_world, save_world, worlds_dir, TectonicWorld,
    WorldSnapshot, WorldSummary,
};
use std::sync::{Arc, Mutex};

// Palette steered by menu.png + Google Earth dark slate aesthetic
const BG_CHROME: egui::Color32 = egui::Color32::from_rgb(42, 45, 50);
const BG_PANEL: egui::Color32 = egui::Color32::from_rgb(32, 34, 38);
const BG_SPACE: egui::Color32 = egui::Color32::from_rgb(5, 7, 14);
const BG_SEARCH: egui::Color32 = egui::Color32::from_rgb(26, 28, 32);
const TEAL_FILL: egui::Color32 = egui::Color32::from_rgb(38, 96, 115);
const TEAL_HOVER: egui::Color32 = egui::Color32::from_rgb(48, 120, 142);
const TEAL_BORDER: egui::Color32 = egui::Color32::from_rgb(72, 162, 184);
const TEXT_LIGHT: egui::Color32 = egui::Color32::from_rgb(236, 242, 246);
const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(165, 174, 182);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppScreen {
    MainMenu,
    CreateWizard,
    Simulating,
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
    Measure,
}

impl EditorTool {
    const ALL: [EditorTool; 8] = [
        EditorTool::Orbit,
        EditorTool::Raise,
        EditorTool::Lower,
        EditorTool::MountainRange,
        EditorTool::Smooth,
        EditorTool::Flatten,
        EditorTool::River,
        EditorTool::Measure,
    ];

    fn label(self) -> &'static str {
        match self {
            EditorTool::Orbit => "Orbit / Inspect (V)",
            EditorTool::Raise => "Raise Terrain (R)",
            EditorTool::Lower => "Lower Terrain (L)",
            EditorTool::MountainRange => "Mountain Ranges (M)",
            EditorTool::Smooth => "Smooth (S)",
            EditorTool::Flatten => "Flatten (F)",
            EditorTool::River => "River / Lake (W)",
            EditorTool::Measure => "Measure Distance (U)",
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
        )
    }
}

struct SimJobState {
    progress: f32,
    stage: String,
    result: Option<TectonicWorld>,
}

struct ActivePlanet {
    id: Option<String>,
    world: TectonicWorld,
    cube_data: Arc<PlanetCubeData>,
    cube_version: u64,
    dirty: bool,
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

    // Wizard state
    draft_config: PlanetConfig,
    draft_resolution: usize,
    sim_job: Option<Arc<Mutex<SimJobState>>>,

    // Explorer state
    active: Option<ActivePlanet>,
    view_mode: ViewMode,
    tool: EditorTool,
    brush_radius_deg: f32,
    brush_strength: f32,
    brush_falloff: f32,
    yaw: f32,
    pitch: f32,
    zoom: f32,
    auto_rotate: bool,
    hover_info: Option<(f64, f64, f32, String)>,
    measure_a: Option<DVec3>,
    measure_b: Option<DVec3>,
    stars: Vec<(Vec3, f32, u8)>,
    status_toast: Option<String>,
}

impl PlanetariaApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        if let Some(wgpu_state) = &cc.wgpu_render_state {
            let gpu = GlobeGpuState::new(
                &wgpu_state.device,
                &wgpu_state.queue,
                wgpu_state.target_format,
            );
            wgpu_state
                .renderer
                .write()
                .callback_resources
                .insert(gpu);
        }

        // Deterministic 3D starfield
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

        Self {
            screen: AppScreen::MainMenu,
            saved_worlds,
            search_query: String::new(),
            menu_error: None,
            draft_config: PlanetConfig::default(),
            draft_resolution: 96,
            sim_job: None,
            active: None,
            view_mode: ViewMode::Terrain,
            tool: EditorTool::Orbit,
            brush_radius_deg: 10.0,
            brush_strength: 0.45,
            brush_falloff: 1.8,
            yaw: 0.5,
            pitch: 0.25,
            zoom: 2.75,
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
        let res = self.draft_resolution;
        let state = Arc::new(Mutex::new(SimJobState {
            progress: 0.02,
            stage: "Initializing planetary accretion...".to_string(),
            result: None,
        }));
        let state_bg = Arc::clone(&state);
        std::thread::spawn(move || {
            let world = TectonicWorld::generate_with_progress(cfg, res, |pct, msg| {
                if let Ok(mut guard) = state_bg.lock() {
                    guard.progress = pct;
                    guard.stage = msg.to_string();
                }
            });
            if let Ok(mut guard) = state_bg.lock() {
                guard.progress = 1.0;
                guard.stage = "Saving planet to local storage...".to_string();
                guard.result = Some(world);
            }
        });
        self.sim_job = Some(state);
        self.screen = AppScreen::Simulating;
    }

    fn open_world_into_explorer(&mut self, id: Option<String>, world: TectonicWorld) {
        let cube_data = Arc::new(build_planet_cubemap(&world, ViewMode::Terrain, 1));
        self.active = Some(ActivePlanet {
            id,
            world,
            cube_data,
            cube_version: 1,
            dirty: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            stroke_snapshot: None,
            flatten_target_km: None,
        });
        self.view_mode = ViewMode::Terrain;
        self.tool = EditorTool::Orbit;
        self.measure_a = None;
        self.measure_b = None;
        self.yaw = 0.5;
        self.pitch = 0.25;
        self.zoom = 2.75;
        self.auto_rotate = false;
        self.screen = AppScreen::Explorer;
    }

    fn rebuild_active_cubemap(&mut self) {
        if let Some(active) = &mut self.active {
            active.cube_version += 1;
            active.cube_data = Arc::new(build_planet_cubemap(
                &active.world,
                self.view_mode,
                active.cube_version,
            ));
        }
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
        let changed = if let Some(active) = &mut self.active {
            if let Some(prev) = active.undo_stack.pop() {
                active.redo_stack.push(active.world.snapshot());
                active.world.restore(prev);
                active.dirty = true;
                true
            } else {
                false
            }
        } else {
            false
        };
        if changed {
            self.rebuild_active_cubemap();
        }
    }

    fn redo(&mut self) {
        let changed = if let Some(active) = &mut self.active {
            if let Some(next) = active.redo_stack.pop() {
                active.undo_stack.push(active.world.snapshot());
                active.world.restore(next);
                active.dirty = true;
                true
            } else {
                false
            }
        } else {
            false
        };
        if changed {
            self.rebuild_active_cubemap();
        }
    }

    fn camera_eye(&self) -> Vec3 {
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        Vec3::new(cp * sy, sp, cp * cy) * self.zoom
    }

    fn draw_brand_header(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(38.0, 38.0), egui::Sense::hover());
            let p = ui.painter_at(rect);
            p.circle_filled(rect.center(), 17.0, TEAL_FILL);
            p.circle_stroke(rect.center(), 17.0, egui::Stroke::new(2.0_f32, TEAL_BORDER));
            p.circle_filled(
                rect.center() + egui::vec2(-4.0, -4.0),
                2.2,
                egui::Color32::WHITE,
            );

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

    fn ui_main_menu(&mut self, ctx: &egui::Context) {
        let total_bytes: u64 = self.saved_worlds.iter().map(|w| w.file_size_bytes).sum();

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
                    self.draft_config = PlanetConfig::preset(PlanetArchetype::Terrestrial, 42);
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
                            egui::RichText::new("🌍  Planet Projects")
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
                        "{} worlds  •  {}",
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
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_CHROME).inner_margin(12.0))
            .show(ctx, |ui| {
                // Top Search Bar
                ui.horizontal(|ui| {
                    egui::Frame::none()
                        .fill(BG_SEARCH)
                        .rounding(18.0)
                        .inner_margin(egui::Margin::symmetric(14.0, 8.0))
                        .show(ui, |ui| {
                            ui.set_min_width(420.0);
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("🔍").color(TEXT_MUTED));
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.search_query)
                                        .hint_text("Search Planetaria projects...")
                                        .frame(false)
                                        .desired_width(370.0),
                                );
                            });
                        });
                });

                ui.add_space(12.0);

                // Main Projects Card Surface (No 3D globe in Main Menu!)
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
                                    if ui.button("↻ Refresh").clicked() {
                                        self.refresh_world_list();
                                    }
                                },
                            );
                        });

                        if let Some(err) = &self.menu_error {
                            ui.add_space(8.0);
                            ui.colored_label(egui::Color32::LIGHT_RED, err);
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
                                    self.draft_config =
                                        PlanetConfig::preset(PlanetArchetype::Terrestrial, 42);
                                    self.screen = AppScreen::CreateWizard;
                                }
                            });
                        } else {
                            // Header Row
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
                                            egui::RichText::new(h)
                                                .size(12.0)
                                                .color(TEXT_MUTED),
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

                                        ui.label(
                                            egui::RichText::new(&w.name)
                                                .size(14.0)
                                                .strong()
                                                .color(TEXT_LIGHT),
                                        );
                                        ui.label(
                                            egui::RichText::new(w.archetype.label())
                                                .size(13.0)
                                                .color(TEXT_MUTED),
                                        );
                                        ui.label(format!(
                                            "{:.0} km  •  {:.2} m/s²",
                                            w.radius_km, w.surface_gravity_ms2
                                        ));
                                        ui.label(format!(
                                            "{} plates  •  {:.0}% water",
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

                                        if ui.button("🗑 Delete").clicked() {
                                            delete_id = Some(w.id.clone());
                                        }
                                        ui.end_row();
                                    }

                                    if let Some(id) = open_id {
                                        match load_world(&id) {
                                            Ok(world) => {
                                                self.menu_error = None;
                                                self.open_world_into_explorer(Some(id), world);
                                            }
                                            Err(e) => {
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
            .frame(egui::Frame::none().fill(BG_CHROME).inner_margin(24.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.button("← Back to Main Menu").clicked() {
                        self.screen = AppScreen::MainMenu;
                    }
                    ui.add_space(12.0);
                    ui.heading(
                        egui::RichText::new("Phase 1: Planetary Formation Setup")
                            .size(22.0)
                            .color(TEXT_LIGHT),
                    );
                });

                ui.add_space(16.0);

                egui::Frame::none()
                    .fill(BG_PANEL)
                    .rounding(14.0)
                    .inner_margin(24.0)
                    .show(ui, |ui| {
                        ui.columns(2, |cols| {
                            // Left Column: User Parameters
                            cols[0].label(
                                egui::RichText::new("PLANETARY PARAMETERS")
                                    .size(12.0)
                                    .color(TEXT_MUTED),
                            );
                            cols[0].add_space(10.0);

                            cols[0].horizontal(|ui| {
                                ui.label("Planet Name:");
                                ui.text_edit_singleline(&mut self.draft_config.name);
                            });
                            cols[0].add_space(8.0);

                            cols[0].horizontal(|ui| {
                                ui.label("Archetype:");
                                egui::ComboBox::from_id_salt("wizard_arch")
                                    .selected_text(self.draft_config.archetype.label())
                                    .width(220.0)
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
                                                self.draft_config = PlanetConfig::preset(arch, seed);
                                                if !name.trim().is_empty() && name != "Terra Nova" {
                                                    self.draft_config.name = name;
                                                }
                                            }
                                        }
                                    });
                            });

                            cols[0].add_space(10.0);
                            cols[0].add(
                                egui::Slider::new(
                                    &mut self.draft_config.radius_km,
                                    1500.0..=70000.0,
                                )
                                .logarithmic(true)
                                .text("Radius (km)"),
                            );
                            cols[0].add(
                                egui::Slider::new(
                                    &mut self.draft_config.core_mass_fraction,
                                    0.05..=0.70,
                                )
                                .text("Core Mass Fraction (Density)"),
                            );
                            cols[0].add(
                                egui::Slider::new(
                                    &mut self.draft_config.internal_heat_norm,
                                    0.1..=2.5,
                                )
                                .text("Internal Radiogenic Heat"),
                            );
                            cols[0].add(
                                egui::Slider::new(&mut self.draft_config.plate_count, 4..=36)
                                    .text("Tectonic Plates"),
                            );
                            cols[0].add(
                                egui::Slider::new(
                                    &mut self.draft_config.continental_fraction,
                                    0.0..=0.80,
                                )
                                .text("Continental Crust %"),
                            );
                            cols[0].add(
                                egui::Slider::new(
                                    &mut self.draft_config.water_coverage_target,
                                    0.0..=0.98,
                                )
                                .text("Ocean / Water Coverage"),
                            );
                            cols[0].add_space(8.0);
                            cols[0].horizontal(|ui| {
                                ui.label("Seed:");
                                ui.add(egui::DragValue::new(&mut self.draft_config.seed));
                                if ui.button("🎲 Randomize").clicked() {
                                    self.draft_config.seed =
                                        self.draft_config.seed.wrapping_add(137);
                                }
                            });

                            cols[0].add_space(8.0);
                            cols[0].horizontal(|ui| {
                                ui.label("Simulation Grid:");
                                ui.selectable_value(&mut self.draft_resolution, 96, "Standard (96)");
                                ui.selectable_value(&mut self.draft_resolution, 128, "Detailed (128)");
                            });

                            // Right Column: Live Differentiation Preview
                            cols[1].label(
                                egui::RichText::new("DIFFERENTIATION & GEOPHYSICS PREVIEW")
                                    .size(12.0)
                                    .color(TEXT_MUTED),
                            );
                            cols[1].add_space(12.0);

                            egui::Frame::none()
                                .fill(BG_SEARCH)
                                .rounding(10.0)
                                .inner_margin(16.0)
                                .show(&mut cols[1], |ui| {
                                    ui.label(format!(
                                        "Surface Gravity:  {:.2} m/s² ({:.2} g)",
                                        preview.surface_gravity_ms2,
                                        preview.surface_gravity_ms2 / 9.81
                                    ));
                                    ui.label(format!(
                                        "Mean Density:  {:.2} g/cm³",
                                        preview.mean_density_g_cm3
                                    ));
                                    ui.label(format!(
                                        "Escape Velocity:  {:.2} km/s",
                                        preview.escape_velocity_kms
                                    ));
                                    ui.label(format!(
                                        "Metallic Core Radius:  {:.0} km",
                                        preview.core_radius_km
                                    ));
                                    ui.label(format!(
                                        "Silicate Mantle Thickness:  {:.0} km",
                                        preview.mantle_thickness_km
                                    ));
                                    ui.label(format!(
                                        "Tectonic Regime:  {}",
                                        preview.tectonic_regime.label()
                                    ));
                                    ui.label(format!(
                                        "Magnetosphere:  {}",
                                        if preview.has_magnetosphere {
                                            "Active Dynamo"
                                        } else {
                                            "None"
                                        }
                                    ));
                                    ui.label(format!(
                                        "Gravity-Limited Relief:  ±{:.1} km",
                                        preview.max_relief_km * 0.5
                                    ));
                                });

                            cols[1].add_space(24.0);
                            let go_btn = egui::Button::new(
                                egui::RichText::new("🚀  Run Planetary Formation Simulation")
                                    .size(16.0)
                                    .color(TEXT_LIGHT),
                            )
                            .fill(TEAL_FILL)
                            .stroke(egui::Stroke::new(2.0_f32, TEAL_BORDER))
                            .rounding(10.0)
                            .min_size(egui::vec2(320.0, 48.0));

                            if cols[1].add(go_btn).clicked() {
                                self.start_simulation_job();
                            }
                        });
                    });
            });
    }

    fn ui_simulating(&mut self, ctx: &egui::Context) {
        let mut finished_world: Option<TectonicWorld> = None;
        let (progress, stage) = if let Some(job) = &self.sim_job {
            if let Ok(mut guard) = job.lock() {
                if let Some(world) = guard.result.take() {
                    finished_world = Some(world);
                }
                (guard.progress, guard.stage.clone())
            } else {
                (0.0, "Running...".to_string())
            }
        } else {
            (0.0, "Running...".to_string())
        };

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
                        egui::RichText::new("Forming Planet...")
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

    fn ui_explorer(&mut self, ctx: &egui::Context) {
        if self.active.is_none() {
            self.screen = AppScreen::MainMenu;
            return;
        }

        // Keyboard shortcuts
        ctx.input(|i| {
            if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
                // handled below
            } else if i.key_pressed(egui::Key::V) || i.key_pressed(egui::Key::H) {
                self.tool = EditorTool::Orbit;
            } else if i.key_pressed(egui::Key::R) {
                self.tool = EditorTool::Raise;
            } else if i.key_pressed(egui::Key::L) {
                self.tool = EditorTool::Lower;
            } else if i.key_pressed(egui::Key::M) {
                self.tool = EditorTool::MountainRange;
            } else if i.key_pressed(egui::Key::S) && !i.modifiers.ctrl {
                self.tool = EditorTool::Smooth;
            } else if i.key_pressed(egui::Key::F) {
                self.tool = EditorTool::Flatten;
            } else if i.key_pressed(egui::Key::W) {
                self.tool = EditorTool::River;
            } else if i.key_pressed(egui::Key::U) {
                self.tool = EditorTool::Measure;
            }
        });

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
            self.yaw += ctx.input(|i| i.stable_dt).min(0.05) * 0.14;
            ctx.request_repaint();
        }

        // Top Bar (Google Earth Explore Style)
        let mut go_back = false;
        let mut trigger_save = false;
        let mut trigger_undo = false;
        let mut trigger_redo = false;
        let mut rebuild_view = false;

        egui::TopBottomPanel::top("explorer_top_bar")
            .frame(egui::Frame::none().fill(BG_CHROME).inner_margin(8.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new("← Planets")
                                .fill(BG_PANEL)
                                .rounding(8.0),
                        )
                        .clicked()
                    {
                        go_back = true;
                    }

                    ui.add_space(10.0);
                    if let Some(active) = &self.active {
                        ui.label(
                            egui::RichText::new(&active.world.config.name)
                                .size(16.0)
                                .strong()
                                .color(TEXT_LIGHT),
                        );
                        let badge = if active.dirty {
                            " • Unsaved"
                        } else {
                            " • Saved"
                        };
                        ui.label(egui::RichText::new(badge).size(12.0).color(TEXT_MUTED));
                    }

                    ui.add_space(14.0);
                    if ui.button("💾 Save").clicked() {
                        trigger_save = true;
                    }
                    if ui.button("↶ Undo").clicked() {
                        trigger_undo = true;
                    }
                    if ui.button("↷ Redo").clicked() {
                        trigger_redo = true;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let circle_btn = |ui: &mut egui::Ui, label: &str, tip: &str| {
                            ui.add(
                                egui::Button::new(egui::RichText::new(label).color(TEXT_LIGHT))
                                    .fill(TEAL_FILL)
                                    .stroke(egui::Stroke::new(1.5_f32, TEAL_BORDER))
                                    .rounding(18.0)
                                    .min_size(egui::vec2(34.0, 34.0)),
                            )
                            .on_hover_text(tip)
                        };

                        if circle_btn(
                            ui,
                            if self.auto_rotate { "⏸" } else { "▶" },
                            "Toggle Auto-Rotate",
                        )
                        .clicked()
                        {
                            self.auto_rotate = !self.auto_rotate;
                        }
                        if circle_btn(
                            ui,
                            "🗺",
                            &format!("Layer View: {} (click to switch)", self.view_mode.label()),
                        )
                        .clicked()
                        {
                            self.view_mode = self.view_mode.next();
                            rebuild_view = true;
                        }
                        ui.label(
                            egui::RichText::new(format!("Layer: {}", self.view_mode.label()))
                                .size(12.0)
                                .color(TEXT_LIGHT),
                        );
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
        if rebuild_view {
            self.rebuild_active_cubemap();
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

        // Left Sidebar: Physical Tools + World Telemetry
        egui::SidePanel::left("explorer_tools_panel")
            .exact_width(245.0)
            .frame(egui::Frame::none().fill(BG_PANEL).inner_margin(12.0))
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new("PHYSICAL TOOLS")
                        .size(11.0)
                        .color(TEXT_MUTED),
                );
                ui.add_space(6.0);

                for t in EditorTool::ALL {
                    let selected = self.tool == t;
                    let btn = egui::Button::new(
                        egui::RichText::new(t.label())
                            .size(12.5)
                            .color(TEXT_LIGHT),
                    )
                    .fill(if selected { TEAL_FILL } else { BG_CHROME })
                    .stroke(if selected {
                        egui::Stroke::new(1.5_f32, TEAL_BORDER)
                    } else {
                        egui::Stroke::NONE
                    })
                    .rounding(7.0)
                    .min_size(egui::vec2(220.0, 28.0));

                    if ui.add(btn).clicked() {
                        self.tool = t;
                        if t != EditorTool::Measure {
                            self.measure_a = None;
                            self.measure_b = None;
                        }
                    }
                }

                if self.tool.is_brush() {
                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new("BRUSH SETTINGS")
                            .size(11.0)
                            .color(TEXT_MUTED),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.brush_radius_deg, 2.0..=30.0)
                            .text("Radius (°)"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.brush_strength, 0.1..=1.5)
                            .text("Strength"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.brush_falloff, 0.8..=3.5)
                            .text("Falloff"),
                    );
                } else if self.tool == EditorTool::River {
                    ui.add_space(10.0);
                    ui.label(
                        egui::RichText::new(
                            "Click high terrain to place a spring. Water flows downhill to the sea or forms a lake.",
                        )
                        .size(11.5)
                        .color(TEXT_MUTED),
                    );
                } else if self.tool == EditorTool::Measure {
                    ui.add_space(10.0);
                    if let (Some(a), Some(b)) = (self.measure_a, self.measure_b) {
                        if let Some(active) = &self.active {
                            let km =
                                great_circle_distance_km(a, b, active.world.config.radius_km);
                            ui.label(
                                egui::RichText::new(format!("Distance: {:.1} km", km))
                                    .size(14.0)
                                    .strong()
                                    .color(TEAL_BORDER),
                            );
                        }
                    } else {
                        ui.label(
                            egui::RichText::new("Click two points on the globe to measure great-circle distance.")
                                .size(11.5)
                                .color(TEXT_MUTED),
                        );
                    }
                    if ui.button("Clear Measurement").clicked() {
                        self.measure_a = None;
                        self.measure_b = None;
                    }
                }

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(6.0);
                if let Some(active) = &self.active {
                    let d = &active.world.differentiation;
                    ui.label(
                        egui::RichText::new("PLANET TELEMETRY")
                            .size(11.0)
                            .color(TEXT_MUTED),
                    );
                    ui.label(format!("Archetype: {}", active.world.config.archetype.label()));
                    ui.label(format!("Radius: {:.0} km", active.world.config.radius_km));
                    ui.label(format!("Gravity: {:.2} m/s²", d.surface_gravity_ms2));
                    ui.label(format!("Density: {:.2} g/cm³", d.mean_density_g_cm3));
                    ui.label(format!("Regime: {}", d.tectonic_regime.label()));
                    ui.label(format!("Plates: {}", active.world.plates.len()));
                }

                if let Some(toast) = &self.status_toast {
                    ui.add_space(10.0);
                    ui.label(egui::RichText::new(toast).size(11.5).color(TEAL_BORDER));
                }
            });

        // Main Space + Starfield + 3D Globe Viewport
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_SPACE))
            .show(ctx, |ui| {
                let available = ui.available_size();
                let (rect, response) =
                    ui.allocate_exact_size(available, egui::Sense::click_and_drag());

                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 0.0, BG_SPACE);

                let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
                let eye = self.camera_eye();
                let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
                let proj = Mat4::perspective_rh(45.0_f32.to_radians(), aspect, 0.1, 20.0);
                let mvp = proj * view;

                // Draw parallax 3D starfield behind the planet
                let star_vp = proj * Mat4::look_at_rh(Vec3::ZERO, -eye.normalize(), Vec3::Y);
                for &(s_dir, size, b) in &self.stars {
                    let clip = star_vp * s_dir.extend(1.0);
                    if clip.w > 0.0 {
                        let ndc = clip.truncate() / clip.w;
                        if ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0 {
                            let sx = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
                            let sy = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
                            painter.circle_filled(
                                egui::pos2(sx, sy),
                                size,
                                egui::Color32::from_rgb(b, b, b.saturating_add(12)),
                            );
                        }
                    }
                }

                // Orbit: always allow right-drag/middle-drag, or left-drag when in Orbit/Measure
                let orbit_drag = response.dragged_by(egui::PointerButton::Secondary)
                    || response.dragged_by(egui::PointerButton::Middle)
                    || (response.dragged_by(egui::PointerButton::Primary)
                        && matches!(self.tool, EditorTool::Orbit | EditorTool::Measure));
                if orbit_drag {
                    let delta = response.drag_delta();
                    self.yaw -= delta.x * 0.007;
                    self.pitch = (self.pitch + delta.y * 0.007).clamp(-1.48, 1.48);
                    self.auto_rotate = false;
                }

                if response.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        self.zoom = (self.zoom - scroll * 0.0025).clamp(1.22, 6.0);
                    }
                }

                // Raycast helper for hover readout, brushes, rivers, and measurement
                let pointer_dir = response.hover_pos().or(response.interact_pointer_pos()).and_then(
                    |pos| {
                        let ndc_x = ((pos.x - rect.left()) / rect.width()) * 2.0 - 1.0;
                        let ndc_y = 1.0 - ((pos.y - rect.top()) / rect.height()) * 2.0;
                        let inv_mvp = mvp.inverse();
                        let near = inv_mvp.project_point3(Vec3::new(ndc_x, ndc_y, 0.0));
                        let far = inv_mvp.project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
                        let ray_dir = (far - near).normalize();
                        ray_sphere_intersect(
                            DVec3::new(eye.x as f64, eye.y as f64, eye.z as f64),
                            DVec3::new(ray_dir.x as f64, ray_dir.y as f64, ray_dir.z as f64),
                        )
                    },
                );

                // Hover telemetry
                if let (Some(dir), Some(active)) = (pointer_dir, &self.active) {
                    let (lat, lon) = dir_to_lat_lon(dir);
                    let (elev, _, _) = active.world.sample_bilinear(dir);
                    let crust = format!("{:?}", active.world.sample(dir).crust_type);
                    self.hover_info = Some((lat, lon, elev, crust));
                } else {
                    self.hover_info = None;
                }

                // Tool interactions (Primary button)
                let mut needs_cube_rebuild = false;
                if let Some(active) = &mut self.active {
                    if self.tool.is_brush() {
                        let primary_down = response.is_pointer_button_down_on()
                            && ui.input(|i| i.pointer.primary_down());
                        if primary_down {
                            if active.stroke_snapshot.is_none() {
                                active.stroke_snapshot = Some(active.world.snapshot());
                                if self.tool == EditorTool::Flatten {
                                    active.flatten_target_km =
                                        pointer_dir.map(|d| active.world.sample_bilinear(d).0);
                                }
                            }
                            if let Some(hit) = pointer_dir {
                                let rad = (self.brush_radius_deg as f64).to_radians();
                                match self.tool {
                                    EditorTool::Raise => {
                                        active.world.paint_elevation(
                                            hit,
                                            rad,
                                            self.brush_strength,
                                            self.brush_falloff,
                                        );
                                    }
                                    EditorTool::Lower => {
                                        active.world.paint_elevation(
                                            hit,
                                            rad,
                                            -self.brush_strength,
                                            self.brush_falloff,
                                        );
                                    }
                                    EditorTool::MountainRange => {
                                        active.world.paint_mountain_range(
                                            hit,
                                            rad,
                                            self.brush_strength * 1.15,
                                        );
                                    }
                                    EditorTool::Smooth => {
                                        active.world.paint_smooth(
                                            hit,
                                            rad,
                                            (self.brush_strength * 0.4).clamp(0.05, 0.8),
                                        );
                                    }
                                    EditorTool::Flatten => {
                                        let target = active.flatten_target_km.unwrap_or(0.5);
                                        active.world.paint_flatten(
                                            hit,
                                            rad,
                                            target,
                                            (self.brush_strength * 0.4).clamp(0.05, 0.8),
                                        );
                                    }
                                    _ => {}
                                }
                                active.dirty = true;
                                needs_cube_rebuild = true;
                            }
                        } else if let Some(snap) = active.stroke_snapshot.take() {
                            active.undo_stack.push(snap);
                            active.redo_stack.clear();
                            active.flatten_target_km = None;
                        }
                    } else if self.tool == EditorTool::River && response.clicked() {
                        if let Some(hit) = pointer_dir {
                            let snap = active.world.snapshot();
                            active.undo_stack.push(snap);
                            active.redo_stack.clear();
                            active.world.carve_river_from_source(hit);
                            active.dirty = true;
                            needs_cube_rebuild = true;
                        }
                    } else if self.tool == EditorTool::Measure && response.clicked() {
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

                if needs_cube_rebuild {
                    self.rebuild_active_cubemap();
                }

                // Render seamless 3D globe + Rayleigh limb glow
                if let Some(active) = &self.active {
                    let callback = egui_wgpu::Callback::new_paint_callback(
                        rect,
                        GlobeCallback {
                            mvp,
                            light_dir: (eye.normalize() + Vec3::new(0.45, 0.55, 0.25)).normalize(),
                            cam_pos: eye,
                            cube_data: Arc::clone(&active.cube_data),
                        },
                    );
                    painter.add(callback);

                    // Draw great-circle measurement line on overlay if active
                    if let Some(a) = self.measure_a {
                        let project_pt = |d: DVec3| -> Option<egui::Pos2> {
                            let v = Vec3::new(d.x as f32, d.y as f32, d.z as f32);
                            if v.dot(eye) <= 0.0 {
                                return None;
                            }
                            let c = mvp * v.extend(1.0);
                            if c.w <= 0.0 {
                                return None;
                            }
                            let ndc = c.truncate() / c.w;
                            Some(egui::pos2(
                                rect.left() + (ndc.x * 0.5 + 0.5) * rect.width(),
                                rect.top() + (0.5 - ndc.y * 0.5) * rect.height(),
                            ))
                        };

                        if let Some(pa) = project_pt(a) {
                            painter.circle_filled(pa, 4.5, TEAL_BORDER);
                        }
                        if let Some(b) = self.measure_b {
                            let mut prev: Option<egui::Pos2> = None;
                            for i in 0..=24 {
                                let t = i as f64 / 24.0;
                                let p = a.lerp(b, t).normalize();
                                if let Some(sp) = project_pt(p) {
                                    if let Some(pp) = prev {
                                        painter.line_segment(
                                            [pp, sp],
                                            egui::Stroke::new(2.0_f32, TEAL_BORDER),
                                        );
                                    }
                                    prev = Some(sp);
                                } else {
                                    prev = None;
                                }
                            }
                            if let Some(pb) = project_pt(b) {
                                painter.circle_filled(pb, 4.5, TEAL_BORDER);
                            }
                        }
                    }

                    // Bottom Telemetry Bar (Google Earth style)
                    let cam_alt_km = (self.zoom - 1.0).max(0.05) as f64 * active.world.config.radius_km;
                    let hud_text = if let Some((lat, lon, elev, crust)) = &self.hover_info {
                        format!(
                            "Camera: {:.0} km   |   {:.2}°, {:.2}°   |   Elev: {:.2} km ({})",
                            cam_alt_km, lat, lon, elev, crust
                        )
                    } else {
                        format!(
                            "Camera: {:.0} km   |   Left-drag: {}  •  Right-drag: Orbit  •  Scroll: Zoom",
                            cam_alt_km,
                            if self.tool == EditorTool::Orbit {
                                "Orbit"
                            } else {
                                "Use Tool"
                            }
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

impl eframe::App for PlanetariaApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let mut style = (*ctx.style()).clone();
        style.visuals.panel_fill = BG_CHROME;
        style.visuals.window_fill = BG_PANEL;
        style.visuals.widgets.noninteractive.fg_stroke.color = TEXT_LIGHT;
        ctx.set_style(style);

        match self.screen {
            AppScreen::MainMenu => self.ui_main_menu(ctx),
            AppScreen::CreateWizard => self.ui_create_wizard(ctx),
            AppScreen::Simulating => self.ui_simulating(ctx),
            AppScreen::Explorer => self.ui_explorer(ctx),
        }
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("Planetaria")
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
