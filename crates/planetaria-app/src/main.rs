#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod globe_renderer;

use eframe::egui;
use eframe::egui_wgpu;
use glam::{DVec3, Mat4, Vec3};
use globe_renderer::{
    build_globe_mesh, ray_sphere_intersect, GlobeCallback, GlobeGpuState, GlobeMeshData,
    ViewMode,
};
use planetaria_core::{PlanetArchetype, PlanetConfig};
use planetaria_tectonics::TectonicWorld;
use std::sync::Arc;

// Palette steered by menu.png
const BG_CHROME: egui::Color32 = egui::Color32::from_rgb(85, 85, 85);
const BG_VIEWPORT: egui::Color32 = egui::Color32::from_rgb(51, 51, 51);
const BG_SEARCH: egui::Color32 = egui::Color32::from_rgb(38, 38, 38);
const TEAL_FILL: egui::Color32 = egui::Color32::from_rgb(42, 101, 119);
const TEAL_BORDER: egui::Color32 = egui::Color32::from_rgb(70, 155, 176);
const TEXT_LIGHT: egui::Color32 = egui::Color32::from_rgb(236, 242, 245);
const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(185, 192, 196);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BrushMode {
    Orbit,
    Raise,
    Lower,
}

struct PlanetariaApp {
    config: PlanetConfig,
    world: TectonicWorld,
    mesh: Arc<GlobeMeshData>,
    mesh_version: u64,
    view_mode: ViewMode,
    brush_mode: BrushMode,
    show_new_panel: bool,
    search_query: String,
    yaw: f32,
    pitch: f32,
    zoom: f32,
    auto_rotate: bool,
    status_note: String,
}

impl PlanetariaApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let config = PlanetConfig::default();
        let world = TectonicWorld::generate(config.clone(), 48);
        let mesh = Arc::new(build_globe_mesh(&world, ViewMode::Terrain, 1));

        if let Some(wgpu_state) = &cc.wgpu_render_state {
            let gpu = GlobeGpuState::new(
                &wgpu_state.device,
                wgpu_state.target_format,
                &mesh.vertices,
                &mesh.indices,
            );
            wgpu_state
                .renderer
                .write()
                .callback_resources
                .insert(gpu);
        }

        Self {
            config,
            world,
            mesh,
            mesh_version: 1,
            view_mode: ViewMode::Terrain,
            brush_mode: BrushMode::Orbit,
            show_new_panel: true,
            search_query: String::new(),
            yaw: 0.4,
            pitch: 0.25,
            zoom: 2.75,
            auto_rotate: true,
            status_note: "Drag to orbit | Scroll to zoom | Click NEW to configure formation"
                .to_string(),
        }
    }

    fn regenerate(&mut self) {
        self.world = TectonicWorld::generate(self.config.clone(), 48);
        self.rebuild_mesh();
    }

    fn rebuild_mesh(&mut self) {
        self.mesh_version += 1;
        self.mesh = Arc::new(build_globe_mesh(
            &self.world,
            self.view_mode,
            self.mesh_version,
        ));
    }

    fn camera_eye(&self) -> Vec3 {
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        Vec3::new(cp * sy, sp, cp * cy) * self.zoom
    }
}

impl eframe::App for PlanetariaApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.auto_rotate {
            self.yaw += ctx.input(|i| i.stable_dt).min(0.05) * 0.18;
            ctx.request_repaint();
        }

        let mut style = (*ctx.style()).clone();
        style.visuals.panel_fill = BG_CHROME;
        style.visuals.window_fill = BG_CHROME;
        style.visuals.widgets.noninteractive.fg_stroke.color = TEXT_LIGHT;
        ctx.set_style(style);

        // Left Sidebar (menu.png inspired)
        egui::SidePanel::left("planetaria_sidebar")
            .exact_width(250.0)
            .frame(egui::Frame::none().fill(BG_CHROME).inner_margin(12.0))
            .show(ctx, |ui| {
                // Brand emblem + Planetaria badge
                ui.horizontal(|ui| {
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(38.0, 38.0), egui::Sense::hover());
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
                        .inner_margin(egui::Margin::symmetric(10.0, 4.0))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new("P l a n e t a r i a")
                                    .size(14.0)
                                    .color(TEXT_LIGHT),
                            );
                        });
                });

                ui.add_space(16.0);

                // Prominent NEW button
                let new_btn = egui::Button::new(
                    egui::RichText::new("N E W")
                        .size(20.0)
                        .color(TEXT_LIGHT),
                )
                .fill(TEAL_FILL)
                .stroke(egui::Stroke::new(2.0_f32, TEAL_BORDER))
                .rounding(8.0)
                .min_size(egui::vec2(226.0, 52.0));

                if ui.add(new_btn).clicked() {
                    self.show_new_panel = !self.show_new_panel;
                }

                ui.add_space(12.0);

                egui::ScrollArea::vertical().show(ui, |ui| {
                    if self.show_new_panel {
                        ui.label(
                            egui::RichText::new("PHASE 1: FORMATION")
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(6.0);

                        let mut changed = false;
                        egui::ComboBox::from_id_salt("archetype_combo")
                            .selected_text(self.config.archetype.label())
                            .width(220.0)
                            .show_ui(ui, |ui| {
                                for arch in PlanetArchetype::ALL {
                                    if ui
                                        .selectable_value(
                                            &mut self.config.archetype,
                                            arch,
                                            arch.label(),
                                        )
                                        .changed()
                                    {
                                        self.config = PlanetConfig::preset(arch, self.config.seed);
                                        changed = true;
                                    }
                                }
                            });

                        ui.add_space(6.0);
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut self.config.radius_km, 1500.0..=70000.0)
                                    .logarithmic(true)
                                    .text("Radius (km)"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut self.config.core_mass_fraction, 0.05..=0.70)
                                    .text("Core Mass"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(
                                    &mut self.config.water_coverage_target,
                                    0.0..=0.98,
                                )
                                .text("Water %"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut self.config.internal_heat_norm, 0.1..=2.5)
                                    .text("Heat"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut self.config.plate_count, 4..=36)
                                    .text("Plates"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(
                                    &mut self.config.continental_fraction,
                                    0.0..=0.8,
                                )
                                .text("Continents"),
                            )
                            .changed();

                        if changed {
                            self.regenerate();
                        }

                        ui.add_space(10.0);
                        ui.separator();
                        ui.add_space(6.0);

                        // Differentiation readout
                        let d = &self.world.differentiation;
                        ui.label(
                            egui::RichText::new("DIFFERENTIATION")
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                        ui.label(format!("Gravity: {:.2} m/s²", d.surface_gravity_ms2));
                        ui.label(format!("Density: {:.2} g/cm³", d.mean_density_g_cm3));
                        ui.label(format!("Core R: {:.0} km", d.core_radius_km));
                        ui.label(format!("Regime: {}", d.tectonic_regime.label()));
                        ui.label(format!(
                            "Magnetosphere: {}",
                            if d.has_magnetosphere { "Active" } else { "None" }
                        ));
                    }

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new("MANUAL SCULPTING")
                            .size(11.0)
                            .color(TEXT_MUTED),
                    );
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.brush_mode, BrushMode::Orbit, "Orbit");
                        ui.selectable_value(&mut self.brush_mode, BrushMode::Raise, "+ Raise");
                        ui.selectable_value(&mut self.brush_mode, BrushMode::Lower, "- Lower");
                    });
                });
            });

        // Main Area (Top bar + Rounded 3D Viewport)
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_CHROME).inner_margin(10.0))
            .show(ctx, |ui| {
                // Top Bar
                ui.horizontal(|ui| {
                    egui::Frame::none()
                        .fill(BG_SEARCH)
                        .rounding(18.0)
                        .inner_margin(egui::Margin::symmetric(14.0, 7.0))
                        .show(ui, |ui| {
                            ui.set_min_width(360.0);
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("🔍").color(TEXT_MUTED));
                                let resp = ui.add(
                                    egui::TextEdit::singleline(&mut self.search_query)
                                        .hint_text("Search Planetaria (e.g. mars, ocean, gas)")
                                        .frame(false)
                                        .desired_width(310.0),
                                );
                                if resp.lost_focus()
                                    && ui.input(|i| i.key_pressed(egui::Key::Enter))
                                {
                                    let q = self.search_query.to_lowercase();
                                    let matched = if q.contains("mars") || q.contains("sub") {
                                        Some(PlanetArchetype::SubEarth)
                                    } else if q.contains("super") {
                                        Some(PlanetArchetype::SuperEarth)
                                    } else if q.contains("ocean") {
                                        Some(PlanetArchetype::OceanWorld)
                                    } else if q.contains("ice") {
                                        Some(PlanetArchetype::IceWorld)
                                    } else if q.contains("gas") {
                                        Some(PlanetArchetype::GasGiant)
                                    } else if q.contains("earth") || q.contains("terra") {
                                        Some(PlanetArchetype::Terrestrial)
                                    } else {
                                        None
                                    };
                                    if let Some(arch) = matched {
                                        self.config = PlanetConfig::preset(arch, self.config.seed);
                                        self.regenerate();
                                        self.status_note =
                                            format!("Loaded preset: {}", arch.label());
                                    }
                                }
                            });
                        });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // 3 circular teal buttons matching menu.png
                        let circle_btn = |ui: &mut egui::Ui, label: &str, tip: &str| {
                            ui.add(
                                egui::Button::new(egui::RichText::new(label).color(TEXT_LIGHT))
                                    .fill(TEAL_FILL)
                                    .stroke(egui::Stroke::new(1.5_f32, TEAL_BORDER))
                                    .rounding(18.0)
                                    .min_size(egui::vec2(36.0, 36.0)),
                            )
                            .on_hover_text(tip)
                        };

                        if circle_btn(ui, "🎲", "New Random Seed").clicked() {
                            self.config.seed = self.config.seed.wrapping_add(17);
                            self.regenerate();
                        }
                        if circle_btn(
                            ui,
                            if self.auto_rotate { "⏸" } else { "▶" },
                            "Toggle Auto-Rotate",
                        )
                        .clicked()
                        {
                            self.auto_rotate = !self.auto_rotate;
                        }
                        if circle_btn(ui, "🗺", &format!("View: {}", self.view_mode.label()))
                            .clicked()
                        {
                            self.view_mode = self.view_mode.next();
                            self.rebuild_mesh();
                        }
                    });
                });

                ui.add_space(10.0);

                // Rounded Charcoal Viewport
                egui::Frame::none()
                    .fill(BG_VIEWPORT)
                    .rounding(14.0)
                    .inner_margin(4.0)
                    .show(ui, |ui| {
                        let available = ui.available_size();
                        let (rect, response) =
                            ui.allocate_exact_size(available, egui::Sense::click_and_drag());

                        // Orbit / Zoom / Sculpt interaction
                        if response.dragged() && self.brush_mode == BrushMode::Orbit {
                            let delta = response.drag_delta();
                            self.yaw -= delta.x * 0.008;
                            self.pitch = (self.pitch + delta.y * 0.008).clamp(-1.45, 1.45);
                            self.auto_rotate = false;
                        }

                        if response.hovered() {
                            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                            if scroll.abs() > 0.1 {
                                self.zoom = (self.zoom - scroll * 0.003).clamp(1.35, 6.0);
                            }
                        }

                        let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
                        let eye = self.camera_eye();
                        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
                        let proj = Mat4::perspective_rh(45.0f32.to_radians(), aspect, 0.1, 20.0);
                        let mvp = proj * view;

                        // Manual elevation sculpting on click/drag when Raise/Lower active
                        if self.brush_mode != BrushMode::Orbit && response.is_pointer_button_down_on()
                        {
                            if let Some(pos) = response.interact_pointer_pos() {
                                let ndc_x = ((pos.x - rect.left()) / rect.width()) * 2.0 - 1.0;
                                let ndc_y = 1.0 - ((pos.y - rect.top()) / rect.height()) * 2.0;
                                let inv_mvp = mvp.inverse();
                                let near = inv_mvp.project_point3(Vec3::new(ndc_x, ndc_y, 0.0));
                                let far = inv_mvp.project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
                                let ray_dir = (far - near).normalize();
                                if let Some(hit) = ray_sphere_intersect(
                                    DVec3::new(eye.x as f64, eye.y as f64, eye.z as f64),
                                    DVec3::new(
                                        ray_dir.x as f64,
                                        ray_dir.y as f64,
                                        ray_dir.z as f64,
                                    ),
                                ) {
                                    let delta_km = match self.brush_mode {
                                        BrushMode::Raise => 0.45,
                                        BrushMode::Lower => -0.45,
                                        BrushMode::Orbit => 0.0,
                                    };
                                    self.world.paint_elevation(hit, 0.18, delta_km);
                                    self.rebuild_mesh();
                                }
                            }
                        }

                        let callback = egui_wgpu::Callback::new_paint_callback(
                            rect,
                            GlobeCallback {
                                mvp,
                                light_dir: (eye.normalize() + Vec3::new(0.4, 0.5, 0.2)).normalize(),
                                mesh: Arc::clone(&self.mesh),
                            },
                        );
                        ui.painter().add(callback);

                        // Subtle HUD overlay in corner
                        let hud_pos = rect.left_bottom() + egui::vec2(14.0, -24.0);
                        ui.painter().text(
                            hud_pos,
                            egui::Align2::LEFT_BOTTOM,
                            format!(
                                "{}  |  View: {}  |  {}",
                                self.config.name,
                                self.view_mode.label(),
                                self.status_note
                            ),
                            egui::FontId::proportional(12.0),
                            TEXT_MUTED,
                        );
                    });
            });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("Planetaria")
            .with_inner_size([1200.0, 780.0])
            .with_min_inner_size([860.0, 560.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Planetaria",
        options,
        Box::new(|cc| Ok(Box::new(PlanetariaApp::new(cc)))),
    )
}
