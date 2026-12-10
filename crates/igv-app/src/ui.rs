//! egui overlays: info panel, status, FPS, cheat sheet, console and error toasts.

use crate::console::{Completer, History};
use crate::input::CHEAT_SHEET;
use egui::{Align2, Color32, RichText};
use std::time::{Duration, Instant};

pub const TOAST_SECS: u64 = 5;
const LOG_LIMIT: usize = 200;

pub struct Toast {
    pub text: String,
    pub error: bool,
    pub until: Instant,
}

#[derive(Default)]
pub struct Ui {
    pub cheat: bool,
    pub info: bool,
    pub console_open: bool,
    /// Name of the file being loaded, while the loading bar shows.
    pub loading: Option<String>,
    pub console_input: String,
    /// Console scrollback: text and whether it is an error.
    pub console_log: Vec<(String, bool)>,
    pub history: History,
    /// The one-line console (F3D `:`): no scrollback; output goes to toasts; closes after Enter.
    pub minimal_console: bool,
    /// Tab completion data; rebuilt by the app when `None` (after a command may have added aliases).
    pub completer: Option<Completer>,
    pub focus_console: bool,
    pub toasts: Vec<Toast>,
}

impl Ui {
    pub fn toast(&mut self, text: impl Into<String>, error: bool) {
        self.toasts.push(Toast { text: text.into(), error, until: Instant::now() + Duration::from_secs(TOAST_SECS) });
        if self.toasts.len() > 5 {
            self.toasts.remove(0);
        }
    }

    pub fn log(&mut self, text: impl Into<String>, is_error: bool) {
        self.console_log.push((text.into(), is_error));
        if self.console_log.len() > LOG_LIMIT {
            self.console_log.remove(0);
        }
    }

    pub fn open_console(&mut self, minimal: bool) {
        self.console_open = true;
        self.minimal_console = minimal;
        self.focus_console = true;
        self.completer = None;
    }

    /// Console output: the scrollback, plus a toast in the minimal console (which has no scrollback).
    pub fn say(&mut self, text: impl Into<String>, is_error: bool) {
        let text = text.into();
        if self.minimal_console {
            self.toast(text.lines().next().unwrap_or_default().to_string(), is_error);
        }
        self.log(text, is_error);
    }
}

/// Overlay colours: text and the backdrop behind it (F3D `--font-color`, `--backdrop-color`, `--backdrop-opacity`).
#[derive(Clone, Copy)]
pub struct UiStyle {
    pub font: Color32,
    pub backdrop: Color32,
}

impl Default for UiStyle {
    fn default() -> Self {
        Self::from_options(&igv_scene::RenderOptions::default())
    }
}

/// sRGB floats in [0, 1] to a colour.
fn rgb8(c: [f32; 3]) -> [u8; 3] {
    c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
}

impl UiStyle {
    pub fn from_options(o: &igv_scene::RenderOptions) -> Self {
        let [fr, fg, fb] = rgb8(o.font_color);
        let [br, bg, bb] = rgb8(o.backdrop_color);
        let a = (o.backdrop_opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
        Self { font: Color32::from_rgb(fr, fg, fb), backdrop: Color32::from_rgba_unmultiplied(br, bg, bb, a) }
    }
}

/// One entry in the `--scene-hierarchy` overlay tree.
#[derive(Debug, Clone)]
pub struct HierarchyItem {
    pub instance: usize,
    pub name: String,
    pub detail: String,
    pub visible: bool,
}

/// Actions emitted by interactive overlays during [`draw`].
#[derive(Debug, Default)]
pub struct UiActions {
    pub console_line: Option<String>,
    /// `(instances, visible)` visibility changes triggered from the scene hierarchy checkboxes.
    pub visibility: Vec<(Vec<usize>, bool)>,
    /// Close button clicked on the scene hierarchy panel.
    pub close_hierarchy: bool,
}

/// Text the overlays show, prepared by the app from the session.
#[derive(Default)]
pub struct ViewInfo {
    /// Top-left lines: file name, HDRI file name, metadata and the info panel, as enabled.
    pub info_lines: Vec<String>,
    pub status_lines: Vec<String>,
    pub fps_line: Option<String>,
    pub style: UiStyle,
    /// A file is being loaded (`--loading-progress`): its name, shown with a moving bar.
    pub loading: Option<String>,
    /// Animation progress bar (`fraction in [0, 1]`, status text) when `--animation-progress` is enabled.
    pub animation_progress: Option<(f32, String)>,
    /// `--axes-grid` tick and axis-name labels, in window pixels (see `igv_render_wgpu::axes_grid`).
    pub axes_labels: Vec<igv_render_wgpu::axes_grid::ScreenLabel>,
    /// Scalar bar title and value label anchors, in window pixels (see `igv_render_wgpu::scalar_bar`).
    pub scalar_bar: Option<igv_render_wgpu::scalar_bar::ScalarBarLayout>,
    /// `--scene-hierarchy`: scene instances shown with visibility checkboxes when `Some`.
    pub hierarchy: Option<(String, Vec<HierarchyItem>, Vec<String>)>,
    /// Projected 3D scene callout annotations (e.g. Physicality findings).
    pub annotations: Vec<igv_scene::text::ProjectedAnnotation>,
    /// Caveat / warning banners attached to the scene.
    pub banners: Vec<String>,
}

/// Draw the scalar bar title and value labels at the anchors the renderer laid out, in the overlay font colour with
/// a contrasting outline (as offscreen frames draw them). Anchors are window pixels; egui works in points.
fn draw_scalar_bar_labels(ctx: &egui::Context, v: &ViewInfo) {
    let Some(bar) = &v.scalar_bar else { return };
    let ppp = ctx.pixels_per_point().max(0.1);
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("scalar_bar_labels")));
    // A monospace font whose capitals are about as tall as the bitmap font's (cap height ~0.73 em).
    let size = (bar.cap_height() / 0.73 / ppp).max(6.0);
    let font = v.style.font;
    let lum = 0.2126 * f32::from(font.r()) + 0.7152 * f32::from(font.g()) + 0.0722 * f32::from(font.b());
    let outline = if lum > 127.0 { Color32::from_black_alpha(217) } else { Color32::from_white_alpha(217) };
    let screen = ctx.screen_rect();
    for l in bar.labels() {
        let galley = painter.layout_no_wrap(l.text.clone(), egui::FontId::monospace(size), font);
        let gs = galley.size();
        // Centre on x, baseline at about 80% of the row height; keep the text on screen.
        let mut min = egui::pos2(l.x / ppp - gs.x * 0.5, l.baseline / ppp - gs.y * 0.8);
        min.x = min.x.min(screen.max.x - gs.x - 1.0).max(screen.min.x + 1.0);
        for (dx, dy) in
            [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0)]
        {
            painter.galley_with_override_text_color(min + egui::vec2(dx, dy), galley.clone(), outline);
        }
        painter.galley(min, galley, font);
    }
}

/// Draw the `--axes-grid` labels over the scene, in the overlay font and colours. `labels` are window pixels; egui
/// positions are points, so they are divided by `pixels_per_point`.
fn draw_axes_labels(ctx: &egui::Context, v: &ViewInfo) {
    if v.axes_labels.is_empty() {
        return;
    }
    let ppp = ctx.pixels_per_point().max(0.1);
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("axes_grid_labels")));
    // Labels in points, and their text boxes (with the backdrop margin), placed as offscreen frames place them.
    let labels: Vec<_> = v
        .axes_labels
        .iter()
        .map(|l| igv_render_wgpu::axes_grid::ScreenLabel { pos: [l.pos[0] / ppp, l.pos[1] / ppp], ..l.clone() })
        .collect();
    let galleys: Vec<_> = labels
        .iter()
        .map(|l| {
            let size = if l.is_name { 15.0 } else { 11.0 };
            painter.layout_no_wrap(l.text.clone(), egui::FontId::monospace(size), v.style.font)
        })
        .collect();
    let sizes: Vec<[f32; 2]> = galleys.iter().map(|g| [g.size().x + 4.0, g.size().y + 4.0]).collect();
    let centres = igv_render_wgpu::axes_grid::place_labels(&labels, &sizes, 3.0);
    for (galley, c) in galleys.into_iter().zip(centres) {
        let rect = Align2::CENTER_CENTER.anchor_size(egui::pos2(c[0], c[1]), galley.size());
        if v.style.backdrop.a() > 0 {
            painter.rect_filled(rect.expand(2.0), 3.0, v.style.backdrop);
        }
        painter.galley(rect.min, galley, v.style.font);
    }
}

fn draw_scene_annotations(ctx: &egui::Context, v: &ViewInfo) {
    if v.annotations.is_empty() {
        return;
    }
    let ppp = ctx.pixels_per_point().max(0.1);
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("scene_annotations")));
    let screen = ctx.screen_rect();
    for ann in &v.annotations {
        let pos = egui::pos2(ann.screen_pos[0] / ppp, ann.screen_pos[1] / ppp);
        let col = Color32::from_rgb(ann.color[0], ann.color[1], ann.color[2]);
        painter.circle_filled(pos, 4.5, Color32::from_rgba_unmultiplied(15, 15, 18, 235));
        painter.circle_filled(pos, 3.2, col);
        let text = match &ann.caveat {
            Some(c) => format!("{}\n{}", ann.label, c),
            None => ann.label.clone(),
        };
        let galley = painter.layout_no_wrap(text, egui::FontId::monospace(11.0), col);
        let mut min = egui::pos2(pos.x + 8.0, pos.y - galley.size().y * 0.5);
        min.x = min.x.clamp(screen.left() + 4.0, (screen.right() - galley.size().x - 4.0).max(screen.left() + 4.0));
        min.y = min.y.clamp(screen.top() + 4.0, (screen.bottom() - galley.size().y - 4.0).max(screen.top() + 4.0));
        let rect = egui::Rect::from_min_size(min, galley.size()).expand(3.0);
        painter.rect_filled(rect, 3.0, Color32::from_rgba_unmultiplied(18, 20, 26, 224));
        painter.rect_stroke(rect, 3.0, egui::Stroke::new(1.0_f32, col), egui::StrokeKind::Inside);
        painter.galley(min, galley, col);
    }
}

fn draw_scene_banners(ctx: &egui::Context, v: &ViewInfo) {
    if v.banners.is_empty() {
        return;
    }
    egui::Area::new(egui::Id::new("scene_banners")).anchor(Align2::CENTER_TOP, [0.0, 8.0]).interactable(false).show(
        ctx,
        |ui| {
            let frame = egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(48, 32, 8, 232))
                .stroke(egui::Stroke::new(1.0_f32, Color32::from_rgb(255, 204, 77)))
                .corner_radius(4.0)
                .inner_margin(6.0);
            frame.show(ui, |ui| {
                for b in &v.banners {
                    ui.label(RichText::new(b).monospace().color(Color32::from_rgb(255, 224, 102)));
                }
            });
        },
    );
}

fn panel_frame(style: &UiStyle) -> egui::Frame {
    egui::Frame::new().fill(style.backdrop).corner_radius(4.0).inner_margin(6.0)
}

/// Text of the notification a hotkey raises (F3D shows them with `--notifications`): `grid: ON` for a toggled option,
/// `Verbose level changed to: info`. `None` for commands that announce nothing.
pub fn notification_text(name: &str, params: &serde_json::Value, result: &serde_json::Value) -> Option<String> {
    use serde_json::Value;
    match name {
        "set_options" => {
            let o = params.get("options")?.as_object()?;
            if o.len() != 1 {
                return None;
            }
            let (k, v) = o.iter().next()?;
            let label = k.replace('_', " ");
            Some(match v {
                Value::Bool(b) => format!("{label}: {}", if *b { "ON" } else { "OFF" }),
                Value::Null => format!("{label}: off"),
                Value::String(s) if s.is_empty() => format!("{label}: on"),
                Value::String(s) => format!("{label}: {s}"),
                other => format!("{label}: {other}"),
            })
        }
        "cycle_verbose_level" => Some(format!("Verbose level changed to: {}", result["verbose"].as_str()?)),
        "cycle_point_sprites" => Some(format!("point sprites: {}", result["point_sprites"].as_str()?)),
        "cycle_blending" => Some(format!("blending: {}", result["blending"].as_str()?)),
        "cycle_interactor_style" => Some(format!("interaction style: {}", result["interaction_style"].as_str()?)),
        "toggle_volume_rendering" => {
            Some(format!("volume: {}", if result["volume"].as_bool()? { "ON" } else { "OFF" }))
        }
        _ => None,
    }
}

/// Draw everything. Returns any console line and interactive overlay actions.
pub fn draw(ctx: &egui::Context, ui: &mut Ui, v: &ViewInfo) -> UiActions {
    let mut actions = UiActions::default();
    let now = Instant::now();
    ui.toasts.retain(|t| t.until > now);
    if let Some(next) = ui.toasts.iter().map(|t| t.until).min() {
        ctx.request_repaint_after(next.saturating_duration_since(now) + Duration::from_millis(20));
    }

    draw_axes_labels(ctx, v);
    draw_scalar_bar_labels(ctx, v);
    draw_scene_annotations(ctx, v);
    draw_scene_banners(ctx, v);

    if !v.info_lines.is_empty() {
        egui::Area::new(egui::Id::new("info")).anchor(Align2::LEFT_TOP, [8.0, 8.0]).interactable(false).show(
            ctx,
            |ui| {
                panel_frame(&v.style).show(ui, |ui| {
                    for l in &v.info_lines {
                        ui.label(RichText::new(l).monospace().color(v.style.font));
                    }
                });
            },
        );
    }

    let mut right: Vec<&str> = v.status_lines.iter().map(String::as_str).collect();
    if let Some(f) = &v.fps_line {
        right.push(f);
    }
    if !right.is_empty() {
        egui::Area::new(egui::Id::new("status")).anchor(Align2::RIGHT_TOP, [-8.0, 8.0]).interactable(false).show(
            ctx,
            |ui| {
                panel_frame(&v.style).show(ui, |ui| {
                    for l in right {
                        ui.label(RichText::new(l).monospace().color(v.style.font));
                    }
                });
            },
        );
    }

    if !ui.toasts.is_empty() {
        egui::Area::new(egui::Id::new("toasts"))
            .anchor(
                Align2::LEFT_BOTTOM,
                [
                    8.0,
                    if !ui.console_open {
                        -8.0
                    } else if ui.minimal_console {
                        -40.0
                    } else {
                        -200.0
                    },
                ],
            )
            .interactable(false)
            .show(ctx, |ui_| {
                for t in &ui.toasts {
                    let fill = if t.error {
                        Color32::from_rgba_unmultiplied(120, 20, 20, 210)
                    } else {
                        Color32::from_rgba_unmultiplied(20, 70, 40, 210)
                    };
                    egui::Frame::new().fill(fill).corner_radius(4.0).inner_margin(6.0).show(ui_, |ui_| {
                        ui_.label(RichText::new(&t.text).monospace().color(v.style.font));
                    });
                }
            });
    }

    if let Some((frac, label)) = &v.animation_progress {
        let y_off = if v.scalar_bar.is_some() { -72.0 } else { -12.0 };
        egui::Area::new(egui::Id::new("animation_progress"))
            .anchor(Align2::CENTER_BOTTOM, [0.0, y_off])
            .interactable(false)
            .show(ctx, |ui| {
                panel_frame(&v.style).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(egui::ProgressBar::new(frac.clamp(0.0, 1.0)).desired_width(220.0));
                        ui.label(RichText::new(label).monospace().small().color(v.style.font));
                    });
                });
            });
    }

    if let Some(name) = &v.loading {
        egui::Area::new(egui::Id::new("loading")).anchor(Align2::CENTER_CENTER, [0.0, 0.0]).interactable(false).show(
            ctx,
            |ui| {
                panel_frame(&v.style).show(ui, |ui| {
                    ui.label(RichText::new(format!("Loading {name}")).monospace().color(v.style.font));
                    ui.add(egui::ProgressBar::new(0.0).desired_width(240.0).animate(true));
                });
            },
        );
        ctx.request_repaint();
    }

    if let Some((root_name, items, volumes)) = &v.hierarchy {
        let mut open = true;
        egui::Window::new("Scene hierarchy")
            .open(&mut open)
            .default_pos([8.0, 48.0])
            .default_size([260.0, 320.0])
            .resizable(true)
            .collapsible(true)
            .frame(panel_frame(&v.style))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(root_name).monospace().strong().color(v.style.font));
                    if !items.is_empty() {
                        if ui.small_button("All").clicked() {
                            actions.visibility.push((items.iter().map(|i| i.instance).collect(), true));
                        }
                        if ui.small_button("None").clicked() {
                            actions.visibility.push((items.iter().map(|i| i.instance).collect(), false));
                        }
                    }
                });
                ui.separator();
                egui::ScrollArea::vertical().max_height(360.0).auto_shrink([false, true]).show(ui, |ui| {
                    if items.is_empty() && volumes.is_empty() {
                        ui.label(RichText::new("(empty scene)").monospace().color(v.style.font));
                    }
                    for item in items {
                        let mut vis = item.visible;
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut vis, "").changed() {
                                actions.visibility.push((vec![item.instance], vis));
                            }
                            ui.label(
                                RichText::new(format!("{} ({})", item.name, item.detail))
                                    .monospace()
                                    .color(v.style.font),
                            );
                        });
                    }
                    if !volumes.is_empty() {
                        ui.separator();
                        for vol in volumes {
                            ui.label(RichText::new(vol).monospace().color(v.style.font));
                        }
                    }
                });
            });
        if !open {
            actions.close_hierarchy = true;
        }
    }

    if ui.cheat {
        let mut open = true;
        egui::Window::new("Cheat sheet")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                egui::Grid::new("cheat").num_columns(2).striped(true).show(ui, |ui| {
                    for (k, a) in CHEAT_SHEET {
                        ui.label(RichText::new(*k).monospace().strong());
                        ui.label(*a);
                        ui.end_row();
                    }
                });
            });
        ui.cheat = open;
    }

    let mut submitted = None;
    if ui.console_open {
        let id = egui::Id::new("console_input");
        let minimal = ui.minimal_console;
        egui::TopBottomPanel::bottom("console").show(ctx, |p| {
            if !minimal {
                egui::ScrollArea::vertical().max_height(160.0).stick_to_bottom(true).auto_shrink([false, true]).show(
                    p,
                    |p| {
                        for (t, err) in &ui.console_log {
                            let c = if *err { Color32::LIGHT_RED } else { Color32::LIGHT_GRAY };
                            p.label(RichText::new(t).monospace().color(c));
                        }
                    },
                );
            }
            // Tab completes; take the key before the text edit turns it into a focus change.
            let tab = p.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Tab));
            ui.console_input.retain(|c| c != '`');
            if ui.focus_console {
                // The `:` that opened the minimal console must not end up in the line.
                ui.console_input = ui.console_input.trim_start_matches(':').to_string();
            }
            let hint = if minimal {
                "command   (Tab completes, Up / Down history, Esc closes)"
            } else {
                "command {\"param\": value} or F3D syntax   (help lists commands, Tab completes, Esc closes)"
            };
            let resp = p
                .horizontal(|p| {
                    if minimal {
                        p.label(RichText::new(":").monospace());
                    }
                    p.add(
                        egui::TextEdit::singleline(&mut ui.console_input)
                            .id(id)
                            .font(egui::TextStyle::Monospace)
                            .desired_width(f32::INFINITY)
                            .hint_text(hint),
                    )
                })
                .inner;
            if ui.focus_console {
                resp.request_focus();
                ui.focus_console = false;
            }
            if resp.changed() {
                ui.history.reset_browse();
            }
            if resp.has_focus() || tab {
                let (up, down) = p.input(|i| (i.key_pressed(egui::Key::ArrowUp), i.key_pressed(egui::Key::ArrowDown)));
                let replaced = if up {
                    ui.history.prev(&ui.console_input)
                } else if down {
                    ui.history.next()
                } else {
                    None
                };
                if let Some(line) = replaced {
                    ui.console_input = line;
                    cursor_to_end(ctx, id, &ui.console_input);
                }
            }
            if tab {
                if let Some(c) = &ui.completer {
                    let r = c.complete(&ui.console_input);
                    if r.line != ui.console_input {
                        ui.console_input = r.line;
                        cursor_to_end(ctx, id, &ui.console_input);
                    }
                    if !r.candidates.is_empty() {
                        ui.say(r.candidates.join("  "), false);
                    }
                }
                resp.request_focus();
            }
            if resp.lost_focus() && p.input(|i| i.key_pressed(egui::Key::Enter)) {
                let line = std::mem::take(&mut ui.console_input);
                if !line.trim().is_empty() {
                    ui.history.push(&line);
                    submitted = Some(line);
                }
                if minimal {
                    ui.console_open = false;
                } else {
                    resp.request_focus();
                }
            }
        });
    }
    actions.console_line = submitted;
    actions
}

/// Put the text cursor after the last character (after a programmatic change of the line).
fn cursor_to_end(ctx: &egui::Context, id: egui::Id, text: &str) {
    if let Some(mut st) = egui::TextEdit::load_state(ctx, id) {
        let end = egui::text::CCursor::new(text.chars().count());
        st.cursor.set_char_range(Some(egui::text::CCursorRange::one(end)));
        st.store(ctx, id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn notifications_describe_hotkeys() {
        let n = |name, p, r| notification_text(name, &p, &r);
        assert_eq!(n("set_options", json!({"options": {"grid": true}}), json!({})).as_deref(), Some("grid: ON"));
        assert_eq!(
            n("set_options", json!({"options": {"hdri_ambient": false}}), json!({})).as_deref(),
            Some("hdri ambient: OFF")
        );
        assert_eq!(
            n("cycle_verbose_level", json!({}), json!({"verbose": "info"})).as_deref(),
            Some("Verbose level changed to: info")
        );
        assert_eq!(n("set_options", json!({"options": {"a": 1, "b": 2}}), json!({})), None);
        assert_eq!(n("orbit", json!({}), json!({})), None);
    }

    #[test]
    fn style_follows_options() {
        let mut o = igv_scene::RenderOptions::default();
        let s = UiStyle::from_options(&o);
        assert_eq!(s.font, Color32::from_rgb(244, 244, 244));
        assert_eq!(s.backdrop.a(), 230);
        o.backdrop_opacity = 0.0;
        o.font_color = [1.0, 0.0, 0.0];
        let s = UiStyle::from_options(&o);
        assert_eq!((s.font, s.backdrop.a()), (Color32::from_rgb(255, 0, 0), 0));
    }
}
