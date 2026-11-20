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
    pub fps: bool,
    pub console_open: bool,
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

/// Text the overlays show, prepared by the app from the session.
#[derive(Default)]
pub struct ViewInfo {
    pub info_lines: Vec<String>,
    pub status_lines: Vec<String>,
    pub fps_line: Option<String>,
}

fn panel_frame() -> egui::Frame {
    egui::Frame::new().fill(Color32::from_black_alpha(150)).corner_radius(4.0).inner_margin(6.0)
}

/// Draw everything. Returns a console line when the user pressed Enter.
pub fn draw(ctx: &egui::Context, ui: &mut Ui, v: &ViewInfo) -> Option<String> {
    let now = Instant::now();
    ui.toasts.retain(|t| t.until > now);
    if let Some(next) = ui.toasts.iter().map(|t| t.until).min() {
        ctx.request_repaint_after(next.saturating_duration_since(now) + Duration::from_millis(20));
    }

    if ui.info && !v.info_lines.is_empty() {
        egui::Area::new(egui::Id::new("info")).anchor(Align2::LEFT_TOP, [8.0, 8.0]).interactable(false).show(
            ctx,
            |ui| {
                panel_frame().show(ui, |ui| {
                    for l in &v.info_lines {
                        ui.label(RichText::new(l).monospace().color(Color32::WHITE));
                    }
                });
            },
        );
    }

    let mut right: Vec<&str> = v.status_lines.iter().map(String::as_str).collect();
    if ui.fps {
        if let Some(f) = &v.fps_line {
            right.push(f);
        }
    }
    if !right.is_empty() {
        egui::Area::new(egui::Id::new("status")).anchor(Align2::RIGHT_TOP, [-8.0, 8.0]).interactable(false).show(
            ctx,
            |ui| {
                panel_frame().show(ui, |ui| {
                    for l in right {
                        ui.label(RichText::new(l).monospace().color(Color32::WHITE));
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
                        ui_.label(RichText::new(&t.text).monospace().color(Color32::WHITE));
                    });
                }
            });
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
    submitted
}

/// Put the text cursor after the last character (after a programmatic change of the line).
fn cursor_to_end(ctx: &egui::Context, id: egui::Id, text: &str) {
    if let Some(mut st) = egui::TextEdit::load_state(ctx, id) {
        let end = egui::text::CCursor::new(text.chars().count());
        st.cursor.set_char_range(Some(egui::text::CCursorRange::one(end)));
        st.store(ctx, id);
    }
}
