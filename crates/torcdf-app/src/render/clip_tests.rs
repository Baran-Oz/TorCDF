//! Every GPU layer stays inside the plot's frame, however far it is panned
//! or zoomed: the colour bar is right next to it.

use std::f64::consts::PI;

use eframe::egui;

use super::arrows::{ArrowParams, map_affine, paint_arrows, upload_arrows};
use super::colormap::Colormap;
use super::gpu_common::{camera_uniform, headless};
use super::image::{ImageParams, paint, upload};
use super::lines::{LineParams, paint_lines, project_polylines, upload_lines};
use super::map_curv::{paint_curvilinear, paint_mesh, upload_curvilinear};
use super::map_regular::{MapParams, paint_regular, upload_regular};
use crate::map::arrows::ArrowInstance;
use crate::map::camera::MapCamera;
use crate::map::mesh::{build_mesh, project_mesh};
use crate::map::projection::Projection;
use crate::map::tiles::TileSpec;

const W: u32 = 96;
const H: u32 = 64;

/// Draws with `layer` into a frame in the middle of the window; panics if it
/// leaves a pixel outside, or draws nothing inside.
fn check(
    rs: &eframe::egui_wgpu::RenderState,
    name: &str,
    layer: &dyn Fn(&mut egui::Ui, egui::Rect),
    bad: &mut Vec<String>,
) {
    let frame = egui::Rect::from_min_max(egui::pos2(24.0, 16.0), egui::pos2(72.0, 48.0));
    let px = headless::render(rs, W, H, |ui, _| layer(ui, frame));
    let (mut inside, mut outside) = (0, 0);
    for (i, _) in px.iter().enumerate().filter(|(_, p)| p[3] > 0) {
        let at = egui::pos2((i as u32 % W) as f32 + 0.5, (i as u32 / W) as f32 + 0.5);
        if frame.contains(at) { inside += 1 } else { outside += 1 }
    }
    if inside == 0 || outside > 0 {
        bad.push(format!("{name}: {inside} pixels inside, {outside} outside"));
    }
}

#[test]
fn layers_stay_in_their_frame() {
    let rs = headless::render_state();
    // Zoomed so the world is far wider and taller than the frame.
    let cam = MapCamera { proj: Projection::Equirectangular, centre: [0.0, 0.0], scale: 400.0 / PI };
    let map = |rect| MapParams {
        range: (0.0, 10.0),
        colormap: Colormap::Viridis,
        log: false,
        camera: camera_uniform(&cam, rect, 1.0),
    };
    let mut bad = Vec::new();

    let line = |pts: Vec<[f32; 2]>| project_polylines(cam.proj, &[pts]);
    let cross = [line(vec![[-170.0, 0.0], [170.0, 0.0]]), line(vec![[0.0, -80.0], [0.0, 80.0]])].concat();
    upload_lines(&rs, 1, &cross);
    let lines = |ui: &mut egui::Ui, rect| {
        let p = LineParams { camera: camera_uniform(&cam, rect, 1.0), colour: egui::Color32::WHITE, wrap: true };
        paint_lines(ui, rect, 1, &p);
    };
    check(&rs, "lines", &lines, &mut bad);

    let arrow = |dir| ArrowInstance { pos: [0.0, 0.0], dir, mag: 1.0, _pad: 0.0 };
    upload_arrows(&rs, 2, &[arrow([1.0, 0.0]), arrow([0.0, 1.0])]);
    let arrows = |ui: &mut egui::Ui, rect| {
        let c = camera_uniform(&cam, rect, 1.0);
        let p = ArrowParams { affine: map_affine(&c), px_per_unit: 60.0, wrap: false, rect_px: c.rect_px };
        paint_arrows(ui, rect, 2, &p);
    };
    check(&rs, "arrows", &arrows, &mut bad);

    let (lat, lon): (Vec<f64>, Vec<f64>) =
        (0..9).map(|i| ((i / 3 - 1) as f64 * 60.0, (i % 3 - 1) as f64 * 90.0)).unzip();
    let data: Vec<f32> = (0..9).map(|i| i as f32).collect();
    let grid = build_mesh(&lat, &lon, [3, 3], &TileSpec::overview(3, 3), 257);
    let (verts, idx) = project_mesh(cam.proj, &grid);
    let tile = upload_curvilinear(&rs, 3, &data, 3, 3, &verts, &idx).unwrap();
    check(&rs, "curvilinear", &|ui, rect| paint_curvilinear(ui, rect, &tile, &map(rect)), &mut bad);
    check(&rs, "mesh", &|ui, rect| paint_mesh(ui, rect, &tile, &map(rect)), &mut bad);

    let tile = upload_regular(&rs, 4, &data, 3, 3, &[-60.0, 0.0, 60.0], &[-90.0, 0.0, 90.0]).unwrap();
    check(&rs, "regular", &|ui, rect| paint_regular(ui, rect, &tile, &map(rect)), &mut bad);

    let layer = upload(&rs, 5, &data, 3, 3).unwrap();
    let image = |ui: &mut egui::Ui, rect| {
        let view = egui::Rect::from_min_max(egui::pos2(1.0, 1.0), egui::pos2(2.0, 2.0));
        let p = ImageParams { range: (0.0, 10.0), colormap: Colormap::Viridis, log: false, view, flip_y: false };
        paint(ui, rect, &layer, &p);
    };
    check(&rs, "image", &image, &mut bad);

    assert!(bad.is_empty(), "{bad:#?}");
}
