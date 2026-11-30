//! Map projections of file coordinates: projected x/y (metres) to lon/lat
//! degrees and back, and reading which projection a file uses.
//!
//! Formulas: Snyder, "Map Projections: A Working Manual" (1987), ellipsoidal
//! forms (a sphere is eccentricity 0); transverse Mercator by Krüger's
//! series. Datum shifts are not applied.

use crate::VarInfo;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// WGS 84: semi-major axis and inverse flattening.
const WGS84: (f64, f64) = (6_378_137.0, 298.257_223_563);

/// How a file's x/y are placed on the globe.
#[derive(Debug, Clone, PartialEq)]
pub enum Crs {
    /// x is longitude and y latitude, in degrees.
    LonLat,
    Projected(Projected),
}

impl Crs {
    /// Longitude and latitude (degrees) of file coordinates `(x, y)`; NaN
    /// where the projection has none.
    pub fn lonlat(&self, x: f64, y: f64) -> (f64, f64) {
        match self {
            Crs::LonLat => (x, y),
            Crs::Projected(p) => p.inverse(x, y),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    TransverseMercator,
    Mercator,
    /// Mercator's sphere formulas on ellipsoidal latitudes (EPSG:3857).
    WebMercator,
    Lambert,
    Albers,
    /// Polar aspect; the pole is the one `lat0` is on.
    PolarStereographic,
}

/// Projection parameters as files state them: angles in degrees.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjParams {
    pub method: Method,
    /// Semi-major axis in metres and inverse flattening (0: a sphere).
    pub ellipsoid: (f64, f64),
    pub lon0: f64,
    pub lat0: f64,
    pub k0: f64,
    /// Standard parallels (Lambert, Albers), or the latitude of true scale
    /// (Mercator, polar stereographic).
    pub parallels: Option<(f64, f64)>,
    /// False origin, in units of x/y.
    pub false_e: f64,
    pub false_n: f64,
    /// Metres per unit of x/y.
    pub unit: f64,
}

impl ProjParams {
    pub fn new(method: Method) -> ProjParams {
        ProjParams {
            method,
            ellipsoid: WGS84,
            lon0: 0.0,
            lat0: 0.0,
            k0: 1.0,
            parallels: None,
            false_e: 0.0,
            false_n: 0.0,
            unit: 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Kind {
    Tm { alpha: [f64; 4], beta: [f64; 4], xi0: f64 },
    Merc,
    Lcc { n: f64, f: f64, rho0: f64 },
    Aea { n: f64, c: f64, rho0: f64 },
    /// `south`: the aspect is mirrored.
    Stere { south: bool },
}

/// A projection ready for use.
#[derive(Debug, Clone, PartialEq)]
pub struct Projected {
    kind: Kind,
    /// Eccentricity.
    e: f64,
    /// The length that scales the unit formulas of `kind`.
    scale: f64,
    /// Radians.
    lon0: f64,
    false_e: f64,
    false_n: f64,
    unit: f64,
}

/// Isometric latitude of `phi`.
fn psi(phi: f64, e: f64) -> f64 {
    phi.sin().atanh() - e * (e * phi.sin()).atanh()
}

/// The latitude whose isometric latitude is `psi`.
fn phi_of_psi(psi: f64, e: f64) -> f64 {
    let mut phi = psi.sinh().atan();
    for _ in 0..15 {
        let next = (psi + e * (e * phi.sin()).atanh()).sinh().atan();
        let done = (next - phi).abs() < 1e-14;
        phi = next;
        if done {
            break;
        }
    }
    phi
}

/// Snyder's m: radius of the parallel over the semi-major axis.
fn m(phi: f64, e: f64) -> f64 {
    phi.cos() / (1.0 - (e * phi.sin()).powi(2)).sqrt()
}

/// Snyder's q (authalic).
fn q(phi: f64, e: f64) -> f64 {
    let s = phi.sin();
    if e < 1e-9 {
        return 2.0 * s;
    }
    (1.0 - e * e) * (s / (1.0 - e * e * s * s) + (e * s).atanh() / e)
}

fn phi_of_q(target: f64, e: f64) -> f64 {
    let pole = q(FRAC_PI_2, e);
    if target.abs() > pole * (1.0 + 1e-9) {
        return f64::NAN;
    }
    if pole - target.abs() < 1e-12 {
        return FRAC_PI_2.copysign(target);
    }
    let mut phi = (target / 2.0).clamp(-1.0, 1.0).asin();
    for _ in 0..25 {
        let es = 1.0 - (e * phi.sin()).powi(2);
        let d = es * es / (2.0 * phi.cos()) * (target - q(phi, e)) / (1.0 - e * e);
        phi = (phi + d).clamp(-FRAC_PI_2, FRAC_PI_2);
        if d.abs() < 1e-14 {
            break;
        }
    }
    phi
}

fn wrap(lon: f64) -> f64 {
    if lon.is_finite() { (lon + PI).rem_euclid(TAU) - PI } else { f64::NAN }
}

impl Projected {
    /// `None` when the parameters describe no usable projection.
    pub fn new(p: &ProjParams) -> Option<Projected> {
        let (a, rf) = p.ellipsoid;
        let f = if rf == 0.0 { 0.0 } else { 1.0 / rf };
        let mut e = (f * (2.0 - f)).sqrt();
        let usable = a > 0.0
            && e < 1.0
            && p.unit > 0.0
            && p.k0 > 0.0
            && [a, p.unit, p.k0, p.lon0, p.lat0, p.false_e, p.false_n].iter().all(|v| v.is_finite())
            && p.lat0.abs() <= 90.0
            && p.parallels.is_none_or(|(x, y)| x.abs() <= 90.0 && y.abs() <= 90.0);
        if !usable {
            return None;
        }
        let lat0 = p.lat0.to_radians();
        let par = p.parallels.map(|(x, y)| (x.to_radians(), y.to_radians()));
        let mut scale = a * p.k0;
        let kind = match p.method {
            Method::TransverseMercator => {
                let n = f / (2.0 - f);
                let (n2, n3, n4) = (n * n, n.powi(3), n.powi(4));
                scale *= (1.0 + n2 / 4.0 + n4 / 64.0) / (1.0 + n);
                let alpha = [
                    n / 2.0 - 2.0 * n2 / 3.0 + 5.0 * n3 / 16.0 + 41.0 * n4 / 180.0,
                    13.0 * n2 / 48.0 - 3.0 * n3 / 5.0 + 557.0 * n4 / 1440.0,
                    61.0 * n3 / 240.0 - 103.0 * n4 / 140.0,
                    49561.0 * n4 / 161_280.0,
                ];
                let beta = [
                    n / 2.0 - 2.0 * n2 / 3.0 + 37.0 * n3 / 96.0 - n4 / 360.0,
                    n2 / 48.0 + n3 / 15.0 - 437.0 * n4 / 1440.0,
                    17.0 * n3 / 480.0 - 37.0 * n4 / 840.0,
                    4397.0 * n4 / 161_280.0,
                ];
                let chi = psi(lat0, e).sinh().atan();
                let xi0 = chi + alpha.iter().zip(1..).map(|(a, j)| a * (2.0 * f64::from(j) * chi).sin()).sum::<f64>();
                Kind::Tm { alpha, beta, xi0 }
            }
            Method::Mercator => {
                if let Some((ts, _)) = par {
                    scale = a * m(ts, e);
                }
                Kind::Merc
            }
            Method::WebMercator => {
                e = 0.0;
                Kind::Merc
            }
            Method::Lambert => {
                let (p1, p2) = par.unwrap_or((lat0, lat0));
                let n = if (p1 - p2).abs() < 1e-10 {
                    p1.sin()
                } else {
                    (m(p1, e) / m(p2, e)).ln() / (psi(p2, e) - psi(p1, e))
                };
                let f = m(p1, e) / n * (n * psi(p1, e)).exp();
                let rho0 = if lat0.abs() >= FRAC_PI_2 - 1e-12 { 0.0 } else { f * (-n * psi(lat0, e)).exp() };
                Kind::Lcc { n, f, rho0 }
            }
            Method::Albers => {
                let (p1, p2) = par.unwrap_or((lat0, lat0));
                let n = if (p1 - p2).abs() < 1e-10 {
                    p1.sin()
                } else {
                    (m(p1, e).powi(2) - m(p2, e).powi(2)) / (q(p2, e) - q(p1, e))
                };
                let c = m(p1, e).powi(2) + n * q(p1, e);
                let rho0 = (c - n * q(lat0, e)).max(0.0).sqrt() / n;
                Kind::Aea { n, c, rho0 }
            }
            Method::PolarStereographic => {
                let south = lat0 < 0.0 || (lat0 == 0.0 && par.is_some_and(|(ts, _)| ts < 0.0));
                match par.map(|(ts, _)| if south { -ts } else { ts }) {
                    Some(ts) if ts < FRAC_PI_2 - 1e-9 => scale = a * m(ts, e) * psi(ts, e).exp(),
                    _ => scale *= 2.0 / ((1.0 + e).powf(1.0 + e) * (1.0 - e).powf(1.0 - e)).sqrt(),
                }
                Kind::Stere { south }
            }
        };
        let finite = match &kind {
            Kind::Lcc { n, f, rho0 } => *n != 0.0 && f.is_finite() && rho0.is_finite(),
            Kind::Aea { n, c, rho0 } => *n != 0.0 && c.is_finite() && rho0.is_finite(),
            _ => true,
        };
        (finite && scale.is_finite() && scale > 0.0).then_some(Projected {
            kind,
            e,
            scale,
            lon0: p.lon0.to_radians(),
            false_e: p.false_e,
            false_n: p.false_n,
            unit: p.unit,
        })
    }

    /// Projected x/y of a longitude and latitude in degrees.
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        let (phi, dl) = (lat.to_radians(), wrap(lon.to_radians() - self.lon0));
        let e = self.e;
        let (x, y) = match &self.kind {
            Kind::Tm { alpha, xi0, .. } => {
                let t = psi(phi, e).sinh();
                let (xp, hp) = (t.atan2(dl.cos()), (dl.sin() / t.hypot(dl.cos())).asinh());
                let (mut xi, mut eta) = (xp, hp);
                for (a, j) in alpha.iter().zip(1..) {
                    let k = 2.0 * f64::from(j);
                    xi += a * (k * xp).sin() * (k * hp).cosh();
                    eta += a * (k * xp).cos() * (k * hp).sinh();
                }
                (eta, xi - xi0)
            }
            Kind::Merc => (dl, psi(phi, e)),
            Kind::Lcc { n, f, rho0 } => {
                let rho = f * (-n * psi(phi, e)).exp();
                (rho * (n * dl).sin(), rho0 - rho * (n * dl).cos())
            }
            Kind::Aea { n, c, rho0 } => {
                let rho = (c - n * q(phi, e)).max(0.0).sqrt() / n;
                (rho * (n * dl).sin(), rho0 - rho * (n * dl).cos())
            }
            Kind::Stere { south } => {
                let s = if *south { -1.0 } else { 1.0 };
                let rho = (-psi(s * phi, e)).exp();
                (rho * dl.sin(), -s * rho * dl.cos())
            }
        };
        (x * self.scale / self.unit + self.false_e, y * self.scale / self.unit + self.false_n)
    }

    /// Longitude and latitude in degrees of projected `(x, y)`; NaN where
    /// there is none.
    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let x = (x - self.false_e) * self.unit / self.scale;
        let y = (y - self.false_n) * self.unit / self.scale;
        let e = self.e;
        let (dl, phi) = match &self.kind {
            Kind::Tm { beta, xi0, .. } => {
                let (xi, eta) = (y + xi0, x);
                let (mut xp, mut hp) = (xi, eta);
                for (b, j) in beta.iter().zip(1..) {
                    let k = 2.0 * f64::from(j);
                    xp -= b * (k * xi).sin() * (k * eta).cosh();
                    hp -= b * (k * xi).cos() * (k * eta).sinh();
                }
                let tau = xp.sin() / hp.sinh().hypot(xp.cos());
                (hp.sinh().atan2(xp.cos()), phi_of_psi(tau.asinh(), e))
            }
            Kind::Merc => (x, phi_of_psi(y, e)),
            Kind::Lcc { n, f, rho0 } => {
                let s = n.signum();
                let rho = s * x.hypot(rho0 - y);
                let dl = (s * x).atan2(s * (rho0 - y)) / n;
                (dl, if rho == 0.0 { FRAC_PI_2 * s } else { phi_of_psi((f / rho).ln() / n, e) })
            }
            Kind::Aea { n, c, rho0 } => {
                let s = n.signum();
                let rho = x.hypot(rho0 - y);
                let dl = (s * x).atan2(s * (rho0 - y)) / n;
                (dl, phi_of_q((c - rho * rho * n * n) / n, e))
            }
            Kind::Stere { south } => {
                let s = if *south { -1.0 } else { 1.0 };
                let rho = x.hypot(y);
                (x.atan2(-s * y), s * if rho == 0.0 { FRAC_PI_2 } else { phi_of_psi(-rho.ln(), e) })
            }
        };
        if !(dl.is_finite() && phi.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        (wrap(dl + self.lon0).to_degrees(), phi.to_degrees())
    }
}

// ---- which projection a file uses ------------------------------------------

/// The projection a grid-mapping variable states: its WKT, an EPSG code or
/// the CF attributes. `Err` says what is not supported; `Ok(None)` when the
/// variable states nothing.
pub fn crs_of(gm: &VarInfo) -> Result<Option<Crs>, String> {
    let attr = |names: &[&str]| gm.attrs.iter().find(|a| names.iter().any(|n| a.name.eq_ignore_ascii_case(n)));
    let wkt = attr(&["crs_wkt", "wkt", "spatial_ref"]).and_then(|a| a.value.as_str());
    let wkt_err = match wkt.filter(|s| !s.trim().is_empty()).map(from_wkt) {
        Some(Ok(crs)) => return Ok(Some(crs)),
        Some(Err(e)) => Some(e),
        None => None,
    };
    let code = attr(&["epsg_code", "epsg"]).and_then(|a| match a.value.as_str() {
        Some(s) => s.rsplit(':').next()?.trim().parse::<u32>().ok(),
        None => a.value.as_f64s()?.first().map(|&c| c as u32),
    });
    // EPSG:0 is a placeholder, not a projection.
    let code = code.filter(|&c| c != 0);
    if let Some(crs) = code.and_then(from_epsg) {
        return Ok(Some(crs));
    }
    if let Some(name) = attr(&["grid_mapping_name"]).and_then(|a| a.value.as_str()) {
        return from_cf(name, gm).map(Some).map_err(|e| wkt_err.unwrap_or(e));
    }
    match (wkt_err, code) {
        (Some(e), _) => Err(e),
        (None, Some(c)) => Err(format!("its projection (EPSG:{c}) is not supported")),
        (None, None) => Ok(None),
    }
}

fn projected(p: &ProjParams) -> Result<Crs, String> {
    Projected::new(p).map(Crs::Projected).ok_or_else(|| "its projection parameters are not usable".into())
}

/// Common EPSG codes: degrees, web Mercator, and the UTM zones of WGS 84,
/// ETRS89 and NAD83.
fn from_epsg(code: u32) -> Option<Crs> {
    let utm = |zone: u32, south: bool| {
        let mut p = ProjParams::new(Method::TransverseMercator);
        p.lon0 = f64::from(zone) * 6.0 - 183.0;
        p.k0 = 0.9996;
        p.false_e = 500_000.0;
        p.false_n = if south { 10_000_000.0 } else { 0.0 };
        projected(&p).ok()
    };
    match code {
        4326 | 4258 | 4269 | 4979 => Some(Crs::LonLat),
        3857 => projected(&ProjParams::new(Method::WebMercator)).ok(),
        32601..=32660 => utm(code - 32600, false),
        32701..=32760 => utm(code - 32700, true),
        25828..=25838 => utm(code - 25800, false),
        26901..=26923 => utm(code - 26900, false),
        _ => None,
    }
}

fn from_cf(name: &str, gm: &VarInfo) -> Result<Crs, String> {
    let nums = |n: &str| gm.attrs.iter().find(|a| a.name == n).and_then(|a| a.value.as_f64s());
    let num = |n: &str| nums(n).and_then(|v| v.first().copied());
    let method = match name.trim() {
        "latitude_longitude" => return Ok(Crs::LonLat),
        "transverse_mercator" => Method::TransverseMercator,
        "mercator" => Method::Mercator,
        "lambert_conformal_conic" => Method::Lambert,
        "albers_conical_equal_area" => Method::Albers,
        "polar_stereographic" => Method::PolarStereographic,
        other => return Err(format!("its projection ({other}) is not supported")),
    };
    let mut p = ProjParams::new(method);
    if let Some(a) = num("semi_major_axis").or_else(|| num("earth_radius")) {
        let rf = num("inverse_flattening").or_else(|| {
            let b = num("semi_minor_axis")?;
            (a > b).then(|| a / (a - b))
        });
        p.ellipsoid = (a, rf.unwrap_or(0.0));
    }
    let first = |names: &[&str]| names.iter().find_map(|n| num(n));
    p.lon0 = first(&[
        "longitude_of_central_meridian",
        "longitude_of_projection_origin",
        "straight_vertical_longitude_from_pole",
    ])
    .unwrap_or(0.0);
    p.lat0 = num("latitude_of_projection_origin").unwrap_or(0.0);
    p.k0 = first(&["scale_factor_at_central_meridian", "scale_factor_at_projection_origin"]).unwrap_or(1.0);
    p.parallels = nums("standard_parallel").and_then(|v| Some((*v.first()?, *v.get(1).or(v.first())?)));
    p.false_e = num("false_easting").unwrap_or(0.0);
    p.false_n = num("false_northing").unwrap_or(0.0);
    projected(&p)
}

/// Each `key["name", numbers…` in WKT: its position, name and numbers.
fn wkt_items(wkt: &str, key: &str) -> Vec<(usize, String, Vec<f64>)> {
    let upper = wkt.to_ascii_uppercase();
    let mut out = Vec::new();
    for (at, _) in upper.match_indices(key) {
        // A whole keyword: `UNIT[` must not match inside `LENGTHUNIT[`.
        if upper[..at].chars().next_back().is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
            continue;
        }
        let Some(body) = wkt[at + key.len()..].trim_start().strip_prefix(['[', '(']) else { continue };
        let Some(body) = body.trim_start().strip_prefix('"') else { continue };
        let Some((name, rest)) = body.split_once('"') else { continue };
        // The numbers end at the next keyword or bracket ('e' is an exponent).
        let stop = |c: char| "[]()\"".contains(c) || (c.is_alphabetic() && !c.eq_ignore_ascii_case(&'e'));
        let end = rest.find(stop).unwrap_or(rest.len());
        let nums = rest[..end].split(',').filter_map(|t| t.trim().parse().ok()).collect();
        out.push((at, name.to_string(), nums));
    }
    out
}

/// `name` lower-cased, its words joined by `_`.
fn wkt_name(name: &str) -> String {
    let words: Vec<String> = name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    words.join("_")
}

/// The projection stated by WKT (version 1 or 2).
pub fn from_wkt(wkt: &str) -> Result<Crs, String> {
    let one = |key: &str| wkt_items(wkt, key).into_iter().next();
    let Some((method_at, raw_name, _)) = one("PROJECTION").or_else(|| one("METHOD")) else {
        let up = wkt.trim_start().to_ascii_uppercase();
        let geographic = up.starts_with("GEOG") || (up.starts_with("COMPD") && up.contains("GEOG"));
        return if geographic { Ok(Crs::LonLat) } else { Err("its coordinate system is not supported".into()) };
    };
    let name = wkt_name(&raw_name);
    let method = match name.as_str() {
        "transverse_mercator" | "gauss_kruger" => Method::TransverseMercator,
        "mercator_auxiliary_sphere" | "popular_visualisation_pseudo_mercator" => Method::WebMercator,
        // GDAL writes web Mercator as Mercator_1SP with its EPSG code.
        n if n.starts_with("mercator") && wkt.contains("\"3857\"") => Method::WebMercator,
        n if n.starts_with("mercator") => Method::Mercator,
        n if n.starts_with("lambert_conformal_conic") || n.starts_with("lambert_conic_conformal") => Method::Lambert,
        n if n.starts_with("albers") => Method::Albers,
        n if n.starts_with("polar_stereographic") => Method::PolarStereographic,
        _ => return Err(format!("its projection ({raw_name}) is not supported")),
    };
    let mut p = ProjParams::new(method);
    if let Some((_, _, v)) = one("SPHEROID").or_else(|| one("ELLIPSOID"))
        && let Some(&a) = v.first()
    {
        p.ellipsoid = (a, v.get(1).copied().unwrap_or(0.0));
    }
    let (mut p1, mut p2) = (None, None);
    for (_, n, v) in wkt_items(wkt, "PARAMETER") {
        let Some(&v) = v.first() else { continue };
        match wkt_name(&n).as_str() {
            "central_meridian" | "longitude_of_center" | "longitude_of_origin" | "longitude_of_natural_origin"
            | "longitude_of_false_origin" => p.lon0 = v,
            "latitude_of_origin" | "latitude_of_center" | "latitude_of_natural_origin"
            | "latitude_of_false_origin" => p.lat0 = v,
            "standard_parallel_1" | "latitude_of_1st_standard_parallel" | "latitude_of_standard_parallel" => {
                p1 = Some(v);
            }
            "standard_parallel_2" | "latitude_of_2nd_standard_parallel" => p2 = Some(v),
            "scale_factor" | "scale_factor_at_natural_origin" => p.k0 = v,
            "false_easting" | "easting_at_false_origin" => p.false_e = v,
            "false_northing" | "northing_at_false_origin" => p.false_n = v,
            _ => {}
        }
    }
    p.parallels = p1.map(|a| (a, p2.unwrap_or(a)));
    if method == Method::PolarStereographic && p.lat0.abs() < 90.0 {
        // WKT 1 and variant B give the latitude of true scale.
        let ts = p1.unwrap_or(p.lat0);
        p.parallels = Some((ts, ts));
        p.lat0 = 90f64.copysign(ts);
    }
    // The linear unit follows the projection; WKT 2 repeats it per axis.
    p.unit = ["UNIT", "LENGTHUNIT"]
        .iter()
        .flat_map(|k| wkt_items(wkt, k))
        .filter(|(at, n, _)| *at > method_at && !n.to_ascii_lowercase().contains("degree"))
        .max_by_key(|(at, ..)| *at)
        .and_then(|(_, _, v)| v.first().copied())
        .unwrap_or(1.0);
    projected(&p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attr, AttrValue, DType, Storage};

    /// Inverse flattening from the squared eccentricity.
    fn rf(e2: f64) -> f64 {
        1.0 / (1.0 - (1.0 - e2).sqrt())
    }

    /// Checks one of Snyder's worked examples both ways.
    fn check(p: &ProjParams, (lon, lat): (f64, f64), (x, y): (f64, f64)) {
        let p = Projected::new(p).unwrap();
        let (gx, gy) = p.forward(lon, lat);
        assert!((gx - x).abs() < 0.6 && (gy - y).abs() < 0.6, "forward {gx} {gy}, want {x} {y}");
        let (glon, glat) = p.inverse(gx, gy);
        assert!((glon - lon).abs() < 1e-9 && (glat - lat).abs() < 1e-9, "inverse {glon} {glat}");
    }

    #[test]
    fn snyder_examples() {
        let with = |m: Method, f: &dyn Fn(&mut ProjParams)| {
            let mut p = ProjParams::new(m);
            p.ellipsoid = (6_378_206.4, rf(0.006_768_66));
            f(&mut p);
            p
        };
        let tm = with(Method::TransverseMercator, &|p| (p.lon0, p.k0) = (-75.0, 0.9996));
        check(&tm, (-73.5, 40.5), (127_106.5, 4_484_124.4));
        let merc = with(Method::Mercator, &|p| p.lon0 = -180.0);
        check(&merc, (-75.0, 35.0), (11_688_673.7, 4_139_145.6));
        let lcc = with(Method::Lambert, &|p| {
            (p.lon0, p.lat0, p.parallels) = (-96.0, 23.0, Some((33.0, 45.0)));
        });
        check(&lcc, (-75.0, 35.0), (1_894_410.9, 1_564_649.5));
        let aea = with(Method::Albers, &|p| {
            (p.lon0, p.lat0, p.parallels) = (-96.0, 23.0, Some((29.5, 45.5)));
        });
        check(&aea, (-75.0, 35.0), (1_885_472.7, 1_535_925.0));
        let stere = with(Method::PolarStereographic, &|p| {
            p.ellipsoid = (6_378_388.0, rf(0.006_722_67));
            (p.lon0, p.lat0, p.parallels) = (-100.0, -90.0, Some((-71.0, -71.0)));
        });
        check(&stere, (150.0, -75.0), (-1_540_033.6, -560_526.4));
    }

    /// Every method survives a round trip, on an ellipsoid and a sphere, in
    /// both hemispheres and across the date line.
    #[test]
    fn round_trips() {
        use Method::*;
        for method in [TransverseMercator, Mercator, WebMercator, Lambert, Albers, PolarStereographic] {
            for ellipsoid in [WGS84, (6_371_229.0, 0.0)] {
                for s in [1.0, -1.0] {
                    let mut p = ProjParams::new(method);
                    p.ellipsoid = ellipsoid;
                    p.lon0 = 170.0;
                    p.lat0 = s * if method == PolarStereographic { 90.0 } else { 40.0 };
                    p.parallels = matches!(method, Lambert | Albers).then_some((s * 30.0, s * 50.0));
                    (p.false_e, p.false_n, p.unit) = (1000.0, 2000.0, 0.3048);
                    let p = Projected::new(&p).unwrap();
                    for (lon, lat) in [(170.0, s * 45.0), (-178.0, s * 33.0), (165.0, s * 60.0)] {
                        let (x, y) = p.forward(lon, lat);
                        let (glon, glat) = p.inverse(x, y);
                        assert!(
                            (glon - lon).abs() < 1e-8 && (glat - lat).abs() < 1e-8,
                            "{method:?} {ellipsoid:?}: {lon} {lat} -> {glon} {glat}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn origins() {
        let mut p = ProjParams::new(Method::Lambert);
        (p.lon0, p.lat0, p.parallels) = (135.0, -32.0, Some((-28.0, -36.0)));
        let (x, y) = Projected::new(&p).unwrap().forward(135.0, -32.0);
        assert!(x.abs() < 1e-6 && y.abs() < 1e-6, "{x} {y}");
        let mut p = ProjParams::new(Method::TransverseMercator);
        (p.lat0, p.false_n) = (49.0, -100_000.0);
        let (x, y) = Projected::new(&p).unwrap().forward(0.0, 49.0);
        assert!(x.abs() < 1e-6 && (y + 100_000.0).abs() < 1e-6, "{x} {y}");
        // Unusable parameters are refused, not computed with.
        assert!(Projected::new(&ProjParams { unit: 0.0, ..ProjParams::new(Method::Mercator) }).is_none());
        assert!(Projected::new(&ProjParams { lat0: f64::NAN, ..ProjParams::new(Method::Mercator) }).is_none());
        assert!(Projected::new(&ProjParams::new(Method::Lambert)).is_none(), "cone constant 0");
    }

    /// A corner of a real mesh, as PROJ (GDAL's gdaltransform) places it.
    #[test]
    fn agrees_with_proj() {
        let Crs::Projected(p) = from_epsg(32631).unwrap() else { panic!() };
        let (lon, lat) = p.inverse(305_168.94, 5_519_276.5);
        assert!((lon - 0.292_808_231_339_357).abs() < 1e-10 && (lat - 49.794_295_740_756_3).abs() < 1e-10, "{lon} {lat}");
    }

    const UTM31: &str = concat!(
        r#"PROJCS["WGS 84 / UTM zone 31N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,"#,
        r#"298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],"#,
        r#"UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],"#,
        r#"PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",3],PARAMETER["scale_factor",0.9996],"#,
        r#"PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1],"#,
        r#"AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","32631"]]"#
    );

    #[test]
    fn wkt_equals_epsg() {
        assert_eq!(from_wkt(UTM31).unwrap(), from_epsg(32631).unwrap());
        let wkt2 = concat!(
            r#"PROJCRS["x",BASEGEOGCRS["WGS 84",DATUM["W",ELLIPSOID["WGS 84",6378137,298.257223563,"#,
            r#"LENGTHUNIT["metre",1]]]],CONVERSION["UTM zone 31N",METHOD["Transverse Mercator",ID["EPSG",9807]],"#,
            r#"PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],"#,
            r#"PARAMETER["Longitude of natural origin",3],PARAMETER["Scale factor at natural origin",0.9996],"#,
            r#"PARAMETER["False easting",500000,LENGTHUNIT["metre",1]],PARAMETER["False northing",0]],"#,
            r#"CS[Cartesian,2],AXIS["(E)",east],AXIS["(N)",north],LENGTHUNIT["metre",1],ID["EPSG",32631]]"#
        );
        assert_eq!(from_wkt(wkt2).unwrap(), from_epsg(32631).unwrap());
        // Units other than metres follow the projection.
        let feet = UTM31.replace(r#"UNIT["metre",1]"#, r#"UNIT["foot",0.3048]"#);
        let Crs::Projected(p) = from_wkt(&feet).unwrap() else { panic!() };
        assert_eq!(p.unit, 0.3048);
    }

    fn gm(attrs: &[(&str, AttrValue)]) -> VarInfo {
        VarInfo {
            name: "crs".into(),
            path: "/crs".into(),
            dims: vec![],
            shape: vec![],
            dtype: DType::I32,
            attrs: attrs.iter().map(|(n, v)| Attr { name: (*n).into(), value: v.clone() }).collect(),
            storage: Storage::Contiguous,
        }
    }

    #[test]
    fn grid_mapping_variables() {
        let t = |s: &str| AttrValue::Text(s.into());
        let utm = from_epsg(32631);
        assert!(utm.is_some());
        assert_eq!(crs_of(&gm(&[("wkt", t(UTM31))])).unwrap(), utm);
        assert_eq!(crs_of(&gm(&[("epsg", AttrValue::Ints(vec![32631]))])).unwrap(), utm);
        assert_eq!(crs_of(&gm(&[("EPSG_code", t("EPSG:32631"))])).unwrap(), utm);
        assert_eq!(crs_of(&gm(&[("grid_mapping_name", t("latitude_longitude"))])).unwrap(), Some(Crs::LonLat));
        assert_eq!(crs_of(&gm(&[])).unwrap(), None);
        assert_eq!(crs_of(&gm(&[("epsg", AttrValue::Ints(vec![0]))])).unwrap(), None);
        let cf = gm(&[
            ("grid_mapping_name", t("transverse_mercator")),
            ("longitude_of_central_meridian", AttrValue::Floats(vec![3.0])),
            ("scale_factor_at_central_meridian", AttrValue::Floats(vec![0.9996])),
            ("false_easting", AttrValue::Floats(vec![500_000.0])),
        ]);
        assert_eq!(crs_of(&cf).unwrap(), utm);
        // Geographic WKT is degrees; an unknown projection is named.
        assert_eq!(from_wkt(r#"GEOGCS["WGS 84",DATUM["WGS_1984"]]"#).unwrap(), Crs::LonLat);
        let rd = r#"PROJCS["RD New",GEOGCS["Amersfoort"],PROJECTION["Oblique_Stereographic"]]"#;
        assert!(from_wkt(rd).unwrap_err().contains("Oblique_Stereographic"));
        assert!(crs_of(&gm(&[("epsg", AttrValue::Ints(vec![28992]))])).unwrap_err().contains("28992"));
    }
}
