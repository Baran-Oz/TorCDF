//! GRIB grid definitions as coordinates.

use crate::cf::proj::{Method, ProjParams, Projected};
use grib_reader::{GridDefinition, LatLonGrid, ProjectedGridCore};

/// The horizontal coordinates of a grid, rows first, in the order its values
/// are decoded.
pub(super) enum GridCoords {
    /// Latitude of each row, longitude of each column.
    Axes { lat: Vec<f64>, lon: Vec<f64> },
    /// Computed per cell when asked for (see [`cells`]).
    Cells,
    /// A grid whose place is not understood: indices only.
    Unknown,
}

const MICRO: f64 = 1e-6;

/// Rows and columns; `None` for grid types the reader cannot decode.
pub(super) fn shape(g: &GridDefinition) -> Option<[usize; 2]> {
    let (nx, ny) = g.shape();
    (nx > 0 && ny > 0 && nx.checked_mul(ny).is_some_and(|n| n <= 1 << 31)).then_some([ny, nx])
}

/// `n` values from `first` to `last`. Interpolated, so rounding of a stored
/// step does not add up; the stored `step` is used if the ends disagree.
fn spread(n: usize, first: f64, last: f64, step: Option<f64>) -> Vec<f64> {
    if n < 2 {
        return vec![first; n];
    }
    let by_ends = (last - first) / (n - 1) as f64;
    let d = match step {
        Some(s) if (by_ends - s).abs() * (n - 1) as f64 > s.abs() * 0.5 => s,
        _ => by_ends,
    };
    (0..n).map(|i| first + d * i as f64).collect()
}

fn lon_axis(n: usize, first: i32, last: i32, step: u32, scan: u8) -> Vec<f64> {
    let west = scan & 0x80 != 0;
    let (first, mut last) = (f64::from(first) * MICRO, f64::from(last) * MICRO);
    if west && last > first {
        last -= 360.0;
    } else if !west && last < first {
        last += 360.0;
    }
    let stored = (step != 0 && step != grib_reader::MISSING_INCREMENT).then(|| f64::from(step) * MICRO);
    spread(n, first, last, stored.map(|s| if west { -s } else { s }))
}

fn latlon_axes(g: &LatLonGrid) -> (Vec<f64>, Vec<f64>) {
    let south = g.scanning_mode & 0x40 == 0;
    let stored = (g.dj != 0 && g.dj != grib_reader::MISSING_INCREMENT).then(|| f64::from(g.dj) * MICRO);
    let lat = spread(
        g.nj as usize,
        f64::from(g.lat_first) * MICRO,
        f64::from(g.lat_last) * MICRO,
        stored.map(|s| if south { -s } else { s }),
    );
    (lat, lon_axis(g.ni as usize, g.lon_first, g.lon_last, g.di, g.scanning_mode))
}

pub(super) fn coords(g: &GridDefinition) -> GridCoords {
    match g {
        GridDefinition::LatLon(g) => {
            let (lat, lon) = latlon_axes(g);
            GridCoords::Axes { lat, lon }
        }
        GridDefinition::RegularGaussian(gg) => {
            let lat = match gg.latitudes() {
                Ok(l) => l,
                Err(_) => return GridCoords::Unknown,
            };
            GridCoords::Axes { lat, lon: lon_axis(gg.ni as usize, gg.lon_first, gg.lon_last, gg.di, gg.scanning_mode) }
        }
        GridDefinition::RotatedLatLon(_) => GridCoords::Cells,
        g => if projection(g).is_some() { GridCoords::Cells } else { GridCoords::Unknown },
    }
}

/// Semi-major axis and inverse flattening (code table 3.2).
fn earth(c: &ProjectedGridCore) -> Option<(f64, f64)> {
    let scaled = |factor: u8, value: u32| f64::from(value) / 10f64.powi(i32::from(factor));
    let axes = |k: f64| {
        let a = scaled(c.scale_factor_major_axis, c.scaled_value_major_axis) * k;
        let b = scaled(c.scale_factor_minor_axis, c.scaled_value_minor_axis) * k;
        (a >= b && b > 0.0).then(|| (a, if a == b { 0.0 } else { a / (a - b) }))
    };
    match c.shape_of_earth {
        0 => Some((6_367_470.0, 0.0)),
        1 => Some((scaled(c.scale_factor_radius, c.scaled_value_radius), 0.0)).filter(|e| e.0 > 0.0),
        2 => Some((6_378_160.0, 297.0)),
        3 => axes(1000.0),
        4 => Some((6_378_137.0, 298.257_222_101)),
        5 => Some((6_378_137.0, 298.257_223_563)),
        7 => axes(1.0),
        8 => Some((6_371_200.0, 0.0)),
        9 => Some((6_377_563.396, 299.324_964_6)),
        _ => Some((6_371_229.0, 0.0)),
    }
}

/// The projection of a projected grid, and its first point and steps.
fn projection(g: &GridDefinition) -> Option<(Projected, &ProjectedGridCore)> {
    let deg = |v: i32| f64::from(v) * MICRO;
    let (core, mut p) = match g {
        GridDefinition::Mercator(m) => {
            let mut p = ProjParams::new(Method::Mercator);
            p.lon0 = deg(m.core.lon_first);
            p.parallels = Some((deg(m.lat_d), deg(m.lat_d)));
            (&m.core, p)
        }
        GridDefinition::PolarStereographic(s) => {
            let mut p = ProjParams::new(Method::PolarStereographic);
            let sign = if s.projection_center_flag & 0x80 != 0 { -1.0 } else { 1.0 };
            p.lon0 = deg(s.lon_v);
            p.lat0 = 90.0 * sign;
            let ts = deg(s.lat_d).abs() * sign;
            p.parallels = Some((ts, ts));
            (&s.core, p)
        }
        GridDefinition::LambertConformal(l) => {
            let mut p = ProjParams::new(Method::Lambert);
            (p.lon0, p.lat0) = (deg(l.lon_v), deg(l.lat_d));
            p.parallels = Some((deg(l.latin1), deg(l.latin2)));
            (&l.core, p)
        }
        GridDefinition::AlbersEqualArea(l) => {
            let mut p = ProjParams::new(Method::Albers);
            (p.lon0, p.lat0) = (deg(l.lon_v), deg(l.lat_d));
            p.parallels = Some((deg(l.latin1), deg(l.latin2)));
            (&l.core, p)
        }
        _ => return None,
    };
    p.ellipsoid = earth(core)?;
    (core.dx > 0 && core.dy > 0).then_some(())?;
    Some((Projected::new(&p)?, core))
}

/// Latitude and longitude of every cell, row-major; `None` for grids
/// described by axes.
pub(super) fn cells(g: &GridDefinition) -> Option<(Vec<f64>, Vec<f64>)> {
    let [ny, nx] = shape(g)?;
    let (mut lat, mut lon) = (Vec::with_capacity(ny * nx), Vec::with_capacity(ny * nx));
    if let GridDefinition::RotatedLatLon(r) = g {
        let (rlat, rlon) = latlon_axes(&r.grid);
        let south = (f64::from(r.lat_southern_pole) * MICRO, f64::from(r.lon_southern_pole) * MICRO);
        for &la in &rlat {
            for &lo in &rlon {
                let (a, o) = unrotate(la, lo - f64::from(r.angle_of_rotation), south);
                lat.push(a);
                lon.push(o);
            }
        }
        return Some((lat, lon));
    }
    let (p, c) = projection(g)?;
    let (x0, y0) = p.forward(f64::from(c.lon_first) * MICRO, f64::from(c.lat_first) * MICRO);
    // Steps are in millimetres.
    let dx = f64::from(c.dx) * 1e-3 * if c.scanning_mode & 0x80 != 0 { -1.0 } else { 1.0 };
    let dy = f64::from(c.dy) * 1e-3 * if c.scanning_mode & 0x40 != 0 { 1.0 } else { -1.0 };
    for j in 0..ny {
        for i in 0..nx {
            let (lo, la) = p.inverse(x0 + dx * i as f64, y0 + dy * j as f64);
            lat.push(la);
            lon.push(lo);
        }
    }
    Some((lat, lon))
}

/// Latitude and longitude of a point of a rotated grid, whose southern pole
/// is at `south` (latitude, longitude). Degrees.
fn unrotate(rlat: f64, rlon: f64, south: (f64, f64)) -> (f64, f64) {
    let (sp, cp) = (-south.0).to_radians().sin_cos();
    let (sl, cl) = rlat.to_radians().sin_cos();
    let (so, co) = rlon.to_radians().sin_cos();
    let lat = (sl * sp + cl * co * cp).clamp(-1.0, 1.0).asin().to_degrees();
    let lon = south.1 + (cl * so).atan2(cl * co * sp - sl * cp).to_degrees();
    (lat, (lon + 180.0).rem_euclid(360.0) - 180.0)
}

/// The vector components follow the grid's own directions, not east/north.
pub(super) fn components_follow_grid(g: &GridDefinition) -> bool {
    // The flag is meaningful (and kept by the reader) on projected grids.
    g.projected_core().is_some_and(|c| c.resolution_and_component_flags & 0x08 != 0)
        || matches!(g, GridDefinition::RotatedLatLon(_))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axes_do_not_drift() {
        // 1/12 degree stored as 0.083333.
        let a = spread(4321, -180.0, 180.0, Some(0.083_333));
        assert!((a[4320] - 180.0).abs() < 1e-9 && (a[2160]).abs() < 1e-9);
        // Ends that disagree with the step: the step wins.
        assert_eq!(spread(3, 0.0, 50.0, Some(1.0)), [0.0, 1.0, 2.0]);
        assert_eq!(spread(1, 7.0, 9.0, None), [7.0]);
        // Eastwards across Greenwich, and westwards.
        assert_eq!(lon_axis(3, 359_000_000, 1_000_000, 1_000_000, 0), [359.0, 360.0, 361.0]);
        assert_eq!(lon_axis(3, 1_000_000, 359_000_000, 1_000_000, 0x80), [1.0, 0.0, -1.0]);
    }

    #[test]
    fn rotated_poles() {
        // The rotated origin is 90 degrees from the southern pole.
        let near = |got: (f64, f64), want: (f64, f64)| {
            assert!((got.0 - want.0).abs() < 1e-9 && (got.1 - want.1).abs() < 1e-9, "{got:?} {want:?}");
        };
        near(unrotate(0.0, 0.0, (-40.0, 10.0)), (50.0, 10.0));
        near(unrotate(-90.0, 0.0, (-40.0, 10.0)), (-40.0, 10.0));
        // The pole itself, unrotated: nothing changes.
        near(unrotate(35.0, 20.0, (-90.0, 0.0)), (35.0, 20.0));
        // A quarter turn east along the rotated equator stays on the equator.
        near(unrotate(0.0, 90.0, (-40.0, 10.0)), (0.0, 100.0));
    }
}
