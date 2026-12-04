//! The Updates window, and the note under the menu bar when the automatic
//! check found a newer version.

use std::sync::atomic::Ordering;

use eframe::egui;

use crate::app::Action;
use crate::update::{CURRENT, InstallKind, NoteLine, Release, Status, Updater, note_lines};

pub fn banner(ui: &mut egui::Ui, r: &Release, actions: &mut Vec<Action>) {
    ui.horizontal(|ui| {
        let accent = ui.visuals().hyperlink_color;
        ui.label(egui::RichText::new(format!("TorCDF {} is available.", r.name)).strong().color(accent));
        ui.weak(format!("You have {CURRENT}."));
        if ui.small_button("What's new…").clicked() {
            actions.push(Action::ShowUpdate);
        }
        if ui.small_button("Later").clicked() {
            actions.push(Action::UpdateLater);
        }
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
        Status::Available(r) => available(ui, r, u.kind, saving, actions),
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
                let retry = if r.is_some() { Action::Update } else { Action::CheckForUpdates };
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

fn available(ui: &mut egui::Ui, r: &Release, kind: InstallKind, saving: bool, actions: &mut Vec<Action>) {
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
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        if kind == InstallKind::Portable {
            if ui.button("Open download page").clicked() {
                actions.push(Action::Update);
            }
        } else {
            let b = ui.add_enabled(!saving, egui::Button::new("Update"));
            if b.on_disabled_hover_text("Wait for the save to finish.").clicked() {
                actions.push(Action::Update);
            }
        }
        if ui.button("Later").clicked() {
            actions.push(Action::UpdateLater);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.link("Release page").clicked() {
                actions.push(Action::OpenUrl(r.page.clone()));
            }
        });
    });
}
