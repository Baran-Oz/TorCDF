//! The Updates window, and the menu bar's Update when the automatic check
//! found a newer version.

use std::sync::atomic::Ordering;

use eframe::egui;

use crate::app::Action;
use crate::update::{CURRENT, InstallKind, NoteLine, Release, Status, Updater, note_lines};

/// A newer release offered from the menu bar.
#[derive(Clone, Copy)]
pub struct Offer<'a> {
    pub release: &'a Release,
    pub kind: InstallKind,
    /// An extract or image is being written, so updating waits.
    pub saving: bool,
}

/// The menu bar's Update menu: the release notes and the Update button.
pub fn offer(ui: &mut egui::Ui, o: Offer<'_>, actions: &mut Vec<Action>) {
    ui.set_width(420.0);
    // Menus justify their contents, which spreads wrapped text out.
    ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
        available(ui, o.release, o.kind, o.saving, true, actions);
    });
}

/// `saving`: an extract or image is being written, so updating waits.
pub fn window(ctx: &egui::Context, u: &mut Updater, saving: bool, actions: &mut Vec<Action>) {
    let mut open = u.open;
    egui::Window::new("Updates")
        .open(&mut open)
        .resizable(false)
        .collapsible(false)
        .show(ctx, |ui| {
            ui.set_width(420.0);
            body(ui, u, saving, actions);
        });
    u.open &= open;
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / 1_048_576.0
}

fn body(ui: &mut egui::Ui, u: &Updater, saving: bool, actions: &mut Vec<Action>) {
    match &u.status {
        Status::Idle | Status::Checking => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Checking for updates…");
            });
        }
        Status::Latest => {
            ui.label(format!("You have the latest version, TorCDF {CURRENT}."));
        }
        Status::Available(r) => available(ui, r, u.kind, saving, false, actions),
        Status::Downloading(r) => {
            if u.ready.is_some() {
                ui.label("Downloaded. Waiting for the save to finish…");
            } else {
                ui.label(format!("Downloading TorCDF {}…", r.name));
            }
            let got = u.received.load(Ordering::Relaxed);
            let total = r.setup.as_ref().map_or(0, |a| a.size);
            let bar = if total > 0 {
                egui::ProgressBar::new((got as f32 / total as f32).min(1.0))
                    .text(format!("{:.1} of {:.1} MB", mb(got), mb(total)))
            } else {
                egui::ProgressBar::new(0.0).animate(true).text(format!("{:.1} MB", mb(got)))
            };
            ui.add(bar);
        }
        Status::Failed(msg, r) => {
            ui.colored_label(ui.visuals().error_fg_color, msg);
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let retry = r.clone().map_or(Action::CheckForUpdates, Action::Update);
                if ui.button("Try again").clicked() {
                    actions.push(retry);
                }
                let page = r.as_ref().map_or(crate::update::RELEASES_PAGE, |r| r.page.as_str());
                ui.hyperlink_to("Release page", page);
            });
        }
        Status::Installing => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Starting the installer. TorCDF closes now, and opens again when the update is installed.");
            });
        }
    }
}

/// `in_menu`: in the menu bar's Update menu, which closes on a click and has no Later.
fn available(ui: &mut egui::Ui, r: &Release, kind: InstallKind, saving: bool, in_menu: bool, actions: &mut Vec<Action>) {
    ui.heading(format!("TorCDF {} is available", r.name));
    ui.weak(format!("You have {CURRENT}."));
    let lines = note_lines(&r.notes);
    if !lines.is_empty() {
        ui.add_space(6.0);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            egui::ScrollArea::vertical().max_height(240.0).auto_shrink([false, true]).show(ui, |ui| {
                for line in lines {
                    match line {
                        NoteLine::Heading(t) => {
                            ui.label(egui::RichText::new(t).strong());
                        }
                        NoteLine::Bullet(t) => {
                            ui.label(format!("•  {t}"));
                        }
                        NoteLine::Text(t) => {
                            ui.label(t);
                        }
                        NoteLine::Gap => ui.add_space(4.0),
                    }
                }
            });
        });
    }
    ui.add_space(6.0);
    ui.weak(match kind {
        InstallKind::Portable => {
            "This copy of TorCDF was not installed with its installer, so it cannot update itself. \
             Get the new version from the download page."
        }
        InstallKind::AllUsers => {
            "Update downloads the installer, checks it and installs it. Windows asks for permission, \
             as TorCDF is installed for all users. TorCDF closes and opens again afterwards."
        }
        InstallKind::CurrentUser => {
            "Update downloads the installer, checks it and installs it. TorCDF closes and opens again afterwards."
        }
    });
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        // The main button is large and filled, so it stands out in menus (where buttons have no frame) too.
        let main = |text: String, ui: &egui::Ui| {
            let v = ui.visuals();
            let size = ui.text_style_height(&egui::TextStyle::Body) * 1.2;
            egui::Button::new(egui::RichText::new(text).size(size).strong().color(v.selection.stroke.color))
                .frame(true)
                .fill(v.selection.bg_fill)
                .min_size(egui::vec2(160.0, size * 2.0))
        };
        let clicked = if kind == InstallKind::Portable {
            ui.add(main("Open download page".into(), ui)).clicked()
        } else {
            let b = ui.add_enabled(!saving, main(format!("Update to {}", r.name), ui));
            b.on_disabled_hover_text("Wait for the save to finish.").clicked()
        };
        if clicked {
            actions.push(Action::Update(r.clone()));
        }
        if !in_menu && ui.button("Later").clicked() {
            actions.push(Action::UpdateLater);
        }
        let page = ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.link("Release page").clicked());
        if page.inner {
            actions.push(Action::OpenUrl(r.page.clone()));
        }
        if in_menu && (clicked || page.inner) {
            ui.close();
        }
    });
}
