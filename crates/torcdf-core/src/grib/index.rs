//! Groups GRIB fields into variables with dimensions (descriptions only).

use super::grid::{self, GridCoords};
use super::params::{self, Surface};
use super::{Coord, FieldVar};
use crate::model::*;
use grib_reader::{
    AnalysisOrForecastTemplate, GridDefinition, Message, ProductDefinitionTemplate as T, ReferenceTime,
    StatisticalInterval,
};
use std::collections::{BTreeSet, HashMap, HashSet};

const TIME_UNITS: &str = "seconds since 1970-01-01 00:00:00";

/// Which parameter: the codes that identify it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Code {
    One { center: u8, table: u8, number: u8 },
    Two { center: u16, discipline: u8, category: u8, number: u8 },
}

/// What a variable's fields have in common.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    code: Code,
    /// Level types of the first and second surface (255: none).
    surfaces: (u8, u8),
    /// Statistic over time (code table 4.10).
    statistic: Option<u8>,
    /// Ensemble product, as a name suffix ("" for plain fields and members).
    product: String,
    /// What `product` is, for the description.
    product_text: String,
    grid: usize,
}

/// One field, described.
pub(super) struct Field {
    id: u32,
    grid: GridDefinition,
    /// `grid` is filled in by [`build`].
    key: Key,
    reference: i64,
    valid: i64,
    /// Length of the period a statistic covers, in seconds.
    period: Option<i64>,
    member: i64,
    /// Values of the two surfaces in billionths of the stored units; 0 where
    /// the type has none.
    level: (i64, i64),
}

/// Everything [`build`] makes.
pub(super) struct Built {
    pub root: Group,
    pub vars: HashMap<String, FieldVar>,
    pub coords: HashMap<String, Coord>,
    pub grids: Vec<GridDefinition>,
}

/// Seconds since 1970 (proleptic Gregorian).
fn epoch(t: &ReferenceTime) -> i64 {
    let (y, m, d) = (i64::from(t.year), i64::from(t.month), i64::from(t.day));
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    days * 86_400 + i64::from(t.hour) * 3600 + i64::from(t.minute) * 60 + i64::from(t.second)
}

const NANO: i64 = 1_000_000_000;

fn nano(v: f64) -> i64 {
    (v * NANO as f64).round() as i64
}

/// Whether levels of this type have values (surfaces such as the ground and
/// the tropopause do not).
fn has_values(edition: u8, kind: u8) -> bool {
    let s = params::surface(edition, kind);
    !s.units.is_empty() || s.dim == "level"
}

/// Describes message `m`; `Err` says why it must be left out.
pub(super) fn describe(m: &Message, id: u32) -> Result<Field, String> {
    let g = m.grid_definition();
    if grid::shape(g).is_none() {
        return Err(format!("grid type {} is not supported", g.template_number()));
    }
    let reference = epoch(m.reference_time());
    let valid = m.valid_time().map_or(reference, |t| epoch(&t));
    let mut f = Field {
        id,
        grid: g.clone(),
        key: Key {
            code: Code::One { center: 0, table: 0, number: 0 },
            surfaces: (255, 255),
            statistic: None,
            product: String::new(),
            product_text: String::new(),
            grid: 0,
        },
        reference,
        valid,
        period: None,
        member: 0,
        level: (0, 0),
    };
    if let Some(p) = m.grib1_product_definition() {
        f.key.code = Code::One { center: p.center_id, table: p.table_version, number: p.parameter_number };
        f.key.surfaces = (p.level_type, if params::grib1_layer(p.level_type) { p.level_type } else { 255 });
        let v = p.level_value;
        f.level = if params::grib1_layer(p.level_type) {
            (i64::from(v >> 8) * NANO, i64::from(v & 255) * NANO)
        } else {
            (i64::from(v) * NANO, 0)
        };
        if !has_values(1, p.level_type) {
            f.level = (0, 0);
        }
        // Indicators 3 to 5 cover the period from P1 to P2.
        f.key.statistic = match p.time_range_indicator {
            3 => Some(0),
            4 => Some(1),
            5 => Some(4),
            _ => None,
        };
        if f.key.statistic.is_some() {
            let unit = m.forecast_time_unit().unwrap_or(1);
            let start = m.reference_time().checked_add_forecast_time_by_edition(1, unit, i64::from(p.p1));
            f.period = start.map(|s| valid - epoch(&s));
        }
        // ECMWF's local section: octet 41 is its definition, 50 the member.
        let pds = m.raw_bytes().get(8..).unwrap_or_default();
        if p.center_id == 98 && pds.len() >= 50 && pds[..3] >= [0, 0, 50][..] && matches!(pds[40], 1 | 30) {
            f.member = i64::from(pds[49]);
        }
        return Ok(f);
    }
    let p = m.product_definition().ok_or("a field without a product definition")?;
    let discipline = m.parameter().discipline.unwrap_or(255);
    f.key.code = Code::Two {
        // Only local codes mean different things at different centres.
        center: if [discipline, p.parameter_category, p.parameter_number].iter().any(|&c| c >= 192) {
            m.center_id()
        } else {
            0
        },
        discipline,
        category: p.parameter_category,
        number: p.parameter_number,
    };
    let surface = |s: Option<&grib_reader::FixedSurface>| match s {
        Some(s) => (s.surface_type, s.scaled_value_f64().map_or(0, nano)),
        None => (255, 0),
    };
    let (a, b) = (surface(p.first_surface()), surface(p.second_surface()));
    f.key.surfaces = (a.0, b.0);
    // Only a second surface of the same type makes a layer of levels.
    f.level = if has_values(2, a.0) { (a.1, if a.0 == b.0 { b.1 } else { 0 }) } else { (0, 0) };
    let interval = |f: &mut Field, base: &AnalysisOrForecastTemplate, i: &StatisticalInterval| {
        f.key.statistic = Some(i.time_ranges.first().map_or(255, |r| r.type_of_statistical_processing));
        let start = m.reference_time().checked_add_forecast_time(base.forecast_time_unit, i64::from(base.forecast_time));
        f.period = start.map(|s| f.valid - epoch(&s));
    };
    let derived = |f: &mut Field, kind: u8| {
        (f.key.product, f.key.product_text) = match kind {
            0 => ("ensmean".into(), "ensemble mean".into()),
            1 => ("enswmean".into(), "weighted ensemble mean".into()),
            2 | 3 => ("ensstd".into(), "ensemble standard deviation".into()),
            4 => ("ensspread".into(), "ensemble spread".into()),
            n => (format!("ens{n}"), format!("ensemble product {n}")),
        };
    };
    match &p.template {
        T::IndividualEnsembleForecast(t) => f.member = i64::from(t.perturbation_number),
        T::EnsembleStatisticalProcess(t) => {
            f.member = i64::from(t.ensemble.perturbation_number);
            interval(&mut f, &t.ensemble.base, &t.interval);
        }
        T::DerivedForecast(t) => derived(&mut f, t.derived_forecast_type),
        T::DerivedStatisticalProcess(t) => {
            derived(&mut f, t.derived.derived_forecast_type);
            interval(&mut f, &t.derived.base, &t.interval);
        }
        T::StatisticalProcess(t) => interval(&mut f, &t.base, &t.interval),
        T::PercentileForecast(t) => {
            f.key.product = format!("p{}", t.percentile_value);
            f.key.product_text = format!("percentile {}", t.percentile_value);
        }
        T::PercentileStatisticalProcess(t) => {
            f.key.product = format!("p{}", t.percentile.percentile_value);
            f.key.product_text = format!("percentile {}", t.percentile.percentile_value);
            interval(&mut f, &t.percentile.base, &t.interval);
        }
        T::ProbabilityForecast(t) => {
            f.key.product = "prob".into();
            f.key.product_text = format!("probability, {:?}", t.probability);
        }
        T::ProbabilityStatisticalProcess(t) => {
            f.key.product = "prob".into();
            f.key.product_text = format!("probability, {:?}", t.probability.probability);
            interval(&mut f, &t.probability.base, &t.interval);
        }
        T::SpatialProcess(t) => {
            f.key.product = format!("spatial{}", t.statistical_process);
            f.key.product_text = format!("spatial statistic {}", t.statistical_process);
        }
        _ => {}
    }
    Ok(f)
}

/// The dimensions the fields of a variable are told apart by.
type Place = (i64, i64, i64, (i64, i64));

/// Where `f` goes: (time, step, member, level). Time is the valid time, or
/// the reference time with `runs`.
fn place(f: &Field, runs: bool) -> Place {
    if runs {
        (f.reference, f.valid - f.reference, f.member, f.level)
    } else {
        (f.valid, 0, f.member, f.level)
    }
}

fn distinct(fields: &[&Field], runs: bool) -> bool {
    let mut seen = HashSet::new();
    fields.iter().all(|f| seen.insert(place(f, runs)))
}

/// Splits a group into variables whose fields all have places of their own:
/// first by valid time alone; else by the length of the period (a file may
/// hold 1-hour and whole-run accumulations); else by run and step; what
/// still collides becomes further variables. The flag says "by run and step".
fn split(group: Vec<&Field>) -> Vec<(Vec<&Field>, bool)> {
    if distinct(&group, false) {
        return vec![(group, false)];
    }
    // Periods that start with the run count as one kind (0-1 h, 0-2 h, …).
    let kind = |f: &Field| match f.period {
        Some(p) if f.valid - p == f.reference => -1,
        Some(p) => p,
        None => 0,
    };
    let mut parts: Vec<(i64, Vec<&Field>)> = Vec::new();
    for f in group {
        let k = kind(f);
        match parts.iter_mut().find(|p| p.0 == k) {
            Some(p) => p.1.push(f),
            None => parts.push((k, vec![f])),
        }
    }
    let mut out = Vec::new();
    for (_, mut part) in parts {
        loop {
            if distinct(&part, false) {
                out.push((part, false));
                break;
            }
            if distinct(&part, true) {
                out.push((part, true));
                break;
            }
            // Repeats of the same field: the first of each, then the rest.
            let mut seen = HashSet::new();
            let (first, rest): (Vec<&Field>, Vec<&Field>) = part.into_iter().partition(|f| seen.insert(place(f, true)));
            let runs = !distinct(&first, false);
            out.push((first, runs));
            part = rest;
            if part.is_empty() {
                break;
            }
        }
    }
    out
}

fn text(name: &str, value: impl Into<String>) -> Attr {
    Attr { name: name.into(), value: AttrValue::Text(value.into()) }
}

fn int(name: &str, value: i64) -> Attr {
    Attr { name: name.into(), value: AttrValue::Ints(vec![value]) }
}

/// A number as short as it can be ("2", "0.1").
fn short(v: f64) -> String {
    format!("{}", (v * 1e6).round() / 1e6)
}

/// Only letters, digits and `_`, so names work in formulas and netCDF.
fn clean(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() { c } else if c == '.' { 'p' } else { '_' }).collect()
}

/// The file being described.
#[derive(Default)]
struct Builder {
    dims: Vec<Dim>,
    coord_vars: Vec<VarInfo>,
    field_vars: Vec<VarInfo>,
    vars: HashMap<String, FieldVar>,
    coords: HashMap<String, Coord>,
    /// Coordinates made so far: base name, values (as bits), name given.
    known: Vec<(String, Vec<u64>, String)>,
    names: HashSet<String>,
}

impl Builder {
    /// `base`, or `base_2`, `base_3`… if taken.
    fn unique(&mut self, base: &str) -> String {
        let mut name = base.to_string();
        let mut n = 1;
        while !self.names.insert(name.clone()) {
            n += 1;
            name = format!("{base}_{n}");
        }
        name
    }

    fn coord_var(&mut self, name: &str, dims: &[(&str, usize)], attrs: Vec<Attr>, coord: Coord) {
        let path = format!("/{name}");
        self.coord_vars.push(VarInfo {
            name: name.into(),
            path: path.clone(),
            dims: dims.iter().map(|d| d.0.to_string()).collect(),
            shape: dims.iter().map(|d| d.1).collect(),
            dtype: DType::F64,
            attrs,
            storage: Storage::Contiguous,
        });
        self.coords.insert(path, coord);
    }

    /// The dimension `base` with these coordinate values: an existing one
    /// with the same values, or a new one.
    fn axis(&mut self, base: &str, values: &[f64], attrs: impl FnOnce() -> Vec<Attr>) -> String {
        let key: Vec<u64> = values.iter().map(|v| v.to_bits()).collect();
        if let Some((_, _, name)) = self.known.iter().find(|k| k.0 == base && k.1 == key) {
            return name.clone();
        }
        let name = self.unique(base);
        self.dims.push(Dim { name: name.clone(), len: values.len(), unlimited: false });
        self.coord_var(&name, &[(&name, values.len())], attrs(), Coord::Values(values.to_vec()));
        self.known.push((base.into(), key, name.clone()));
        name
    }
}

/// Row and column dimension of a grid, and its `coordinates` attribute.
struct GridDims {
    y: String,
    x: String,
    coordinates: Option<String>,
}

fn lat_attrs() -> Vec<Attr> {
    vec![text("units", "degrees_north"), text("standard_name", "latitude"), text("long_name", "latitude")]
}

fn lon_attrs() -> Vec<Attr> {
    vec![text("units", "degrees_east"), text("standard_name", "longitude"), text("long_name", "longitude")]
}

fn grid_dims(b: &mut Builder, n: usize, g: &GridDefinition) -> GridDims {
    if let GridCoords::Axes { lat, lon } = grid::coords(g) {
        let y = b.axis("latitude", &lat, lat_attrs);
        let x = b.axis("longitude", &lon, lon_attrs);
        return GridDims { y, x, coordinates: None };
    }
    let (nx, ny) = g.shape();
    let (y, x) = (b.unique("y"), b.unique("x"));
    b.dims.push(Dim { name: y.clone(), len: ny, unlimited: false });
    b.dims.push(Dim { name: x.clone(), len: nx, unlimited: false });
    if !matches!(grid::coords(g), GridCoords::Cells) {
        return GridDims { y, x, coordinates: None };
    }
    let (la, lo) = (b.unique("latitude"), b.unique("longitude"));
    let dims = [(y.as_str(), ny), (x.as_str(), nx)];
    b.coord_var(&la, &dims, lat_attrs(), Coord::CellLat(n));
    b.coord_var(&lo, &dims, lon_attrs(), Coord::CellLon(n));
    GridDims { coordinates: Some(format!("{la} {lo}")), y, x }
}

/// A level for names ("2m", "500hPa") and text ("2 m").
fn level_text(s: &Surface, level: (i64, i64), layer: bool, space: &str) -> String {
    let v = |x: i64| short(x as f64 / NANO as f64 * s.factor);
    let unit = if s.unit_label.is_empty() { String::new() } else { format!("{space}{}", s.unit_label) };
    if layer { format!("{}-{}{unit}", v(level.0), v(level.1)) } else { format!("{}{unit}", v(level.0)) }
}

/// Coordinate values of `levels`: the first surface, or the second where
/// layers share the first (100-200, 100-300), or a count.
fn level_values(s: &Surface, levels: &[(i64, i64)]) -> Vec<f64> {
    let of = |pick: fn(&(i64, i64)) -> i64| -> Option<Vec<f64>> {
        let distinct: BTreeSet<i64> = levels.iter().map(pick).collect();
        (distinct.len() == levels.len()).then(|| {
            // Through the short form: 1000.0000000001 hPa is 1000.
            levels.iter().map(|l| short(pick(l) as f64 / NANO as f64 * s.factor).parse().unwrap_or(f64::NAN)).collect()
        })
    };
    of(|l| l.0).or_else(|| of(|l| l.1)).unwrap_or_else(|| (0..levels.len()).map(|i| i as f64).collect())
}

/// Describes the file made of `fields` (in file order).
pub(super) fn build(mut fields: Vec<Field>, note: Option<String>) -> Built {
    let mut grids: Vec<GridDefinition> = Vec::new();
    for f in &mut fields {
        f.key.grid = grids.iter().position(|g| *g == f.grid).unwrap_or_else(|| {
            grids.push(f.grid.clone());
            grids.len() - 1
        });
    }
    let mut groups: Vec<(&Key, Vec<&Field>)> = Vec::new();
    let mut at: HashMap<&Key, usize> = HashMap::new();
    for f in &fields {
        let i = *at.entry(&f.key).or_insert_with(|| {
            groups.push((&f.key, Vec::new()));
            groups.len() - 1
        });
        groups[i].1.push(f);
    }

    let mut b = Builder::default();
    let mut dims_of: HashMap<usize, GridDims> = HashMap::new();
    for (key, group) in groups {
        let g = &*dims_of.entry(key.grid).or_insert_with(|| grid_dims(&mut b, key.grid, &grids[key.grid]));
        for (part, runs) in split(group) {
            variable(&mut b, key, &part, runs, g, &grids[key.grid]);
        }
    }

    let editions: BTreeSet<i64> =
        fields.iter().map(|f| if matches!(f.key.code, Code::One { .. }) { 1 } else { 2 }).collect();
    let mut attrs = vec![
        Attr { name: "GRIB_edition".into(), value: AttrValue::Ints(editions.into_iter().collect()) },
        int("GRIB_fields", fields.len() as i64),
    ];
    attrs.extend(note.map(|n| text("note", n)));
    let mut vars = b.coord_vars;
    vars.append(&mut b.field_vars);
    let root = Group { name: "/".into(), path: "/".into(), dims: b.dims, vars, attrs, groups: vec![] };
    Built { root, vars: b.vars, coords: b.coords, grids }
}

/// Adds the variable made of `fields`.
fn variable(b: &mut Builder, key: &Key, fields: &[&Field], runs: bool, g: &GridDims, def: &GridDefinition) {
    let edition = if matches!(key.code, Code::One { .. }) { 1 } else { 2 };
    let param = match key.code {
        Code::One { center, table, number } => params::grib1(center, table, number),
        // Pressure at mean sea level (ECMWF) is what others call PRMSL.
        Code::Two { discipline: 0, category: 3, number: 0, .. } if key.surfaces.0 == 101 => params::grib2(0, 0, 3, 1),
        Code::Two { center, discipline, category, number } => params::grib2(center, discipline, category, number),
    };
    let unnamed = match key.code {
        Code::One { table, number, .. } => format!("var{table}_{number}"),
        Code::Two { discipline, category, number, .. } => format!("var{discipline}_{category}_{number}"),
    };
    let surface = params::surface(edition, key.surfaces.0);
    // A second surface of the same type makes a layer.
    let layer = key.surfaces.1 == key.surfaces.0 && (!surface.unit_label.is_empty() || surface.factor != 1.0);

    let places: Vec<Place> = fields.iter().map(|f| place(f, runs)).collect();
    let sorted = |pick: fn(&Place) -> i64| -> Vec<i64> {
        places.iter().map(pick).collect::<BTreeSet<_>>().into_iter().collect()
    };
    let (times, steps, members) = (sorted(|p| p.0), sorted(|p| p.1), sorted(|p| p.2));
    let levels: Vec<(i64, i64)> = places.iter().map(|p| p.3).collect::<BTreeSet<_>>().into_iter().collect();

    // ---- name and description
    let (short_name, long, units, standard) = param.unwrap_or((&unnamed, "", "", ""));
    let mut name = short_name.to_string();
    let mut long = if long.is_empty() { format!("GRIB parameter {}", unnamed[3..].replace('_', ".")) } else { long.into() };
    let valued = has_values(edition, key.surfaces.0);
    if levels.len() > 1 {
        if !surface.suffix.is_empty() {
            name = format!("{name}_{}", surface.suffix);
        }
    } else if valued {
        // ECMWF's GRIB1 level 0 names no height.
        let l = levels[0];
        if surface.dim != "level" {
            name = format!("{name}_{}", level_text(&surface, l, layer, ""));
            long = format!("{long} at {}", level_text(&surface, l, layer, " "));
        } else if key.surfaces.0 != 255 {
            name = format!("{name}_lev{}", key.surfaces.0);
        }
    } else if !surface.suffix.is_empty() {
        name = format!("{name}_{}", surface.suffix);
    }
    if !key.product.is_empty() {
        name = format!("{name}_{}", key.product);
        long = format!("{long}, {}", key.product_text);
    }
    let mut cell_method = "";
    if let Some(s) = key.statistic {
        let (suffix, method) = params::statistic(s);
        cell_method = method;
        // Names that say it already: APCP, TMAX, TMIN and the like.
        let said = matches!(
            (short_name, s),
            ("APCP" | "ACPCP" | "NCPCP" | "tp" | "cp" | "lsp" | "sf", 1) | ("TMAX" | "mx2t", 2) | ("TMIN" | "mn2t", 3)
        );
        if !said {
            name = format!("{name}_{suffix}");
        }
    }
    // A name must not start with a digit (formulas).
    let mut name = clean(&name);
    if name.starts_with(|c: char| c.is_ascii_digit()) {
        name.insert(0, 'v');
    }
    let name = b.unique(&name);

    // ---- dimensions
    let mut dims: Vec<(String, usize)> = Vec::new();
    let secs: Vec<f64> = times.iter().map(|&t| t as f64).collect();
    let time = b.axis("time", &secs, || {
        let long = if runs { "reference time" } else { "valid time" };
        let std = if runs { "forecast_reference_time" } else { "time" };
        vec![
            text("units", TIME_UNITS),
            text("calendar", "standard"),
            text("standard_name", std),
            text("long_name", long),
            text("axis", "T"),
        ]
    });
    dims.push((time, times.len()));
    if steps.len() > 1 {
        let hours: Vec<f64> = steps.iter().map(|&s| s as f64 / 3600.0).collect();
        let d = b.axis("step", &hours, || {
            vec![text("units", "hours"), text("standard_name", "forecast_period"), text("long_name", "time since run start")]
        });
        dims.push((d, steps.len()));
    }
    if members.len() > 1 {
        let v: Vec<f64> = members.iter().map(|&m| m as f64).collect();
        let d = b.axis("number", &v, || {
            vec![text("units", "1"), text("standard_name", "realization"), text("long_name", "ensemble member")]
        });
        dims.push((d, members.len()));
    }
    if levels.len() > 1 {
        let d = b.axis(surface.dim, &level_values(&surface, &levels), || {
            let mut a = vec![text("long_name", surface.dim)];
            for (n, v) in [
                ("units", surface.units),
                ("positive", surface.positive),
                ("standard_name", surface.standard_name),
            ] {
                if !v.is_empty() {
                    a.push(text(n, v));
                }
            }
            a.push(text("axis", "Z"));
            a
        });
        dims.push((d, levels.len()));
    }
    let outer: Vec<usize> = dims.iter().map(|d| d.1).collect();
    let (nx, ny) = def.shape();
    let mut index = vec![None; outer.iter().product()];
    for (f, p) in fields.iter().zip(&places) {
        let find = |v: &[i64], x: i64| v.binary_search(&x).unwrap_or(0);
        let mut i = find(&times, p.0);
        for (n, k) in [
            (steps.len(), find(&steps, p.1)),
            (members.len(), find(&members, p.2)),
            (levels.len(), levels.binary_search(&p.3).unwrap_or(0)),
        ] {
            i = i * n + k;
        }
        index[i] = Some(f.id);
    }
    dims.push((g.y.clone(), ny));
    dims.push((g.x.clone(), nx));

    // ---- attributes
    let mut attrs = vec![text("long_name", long)];
    if !units.is_empty() {
        // A probability or an ensemble spread keeps or loses the units.
        let probability = key.product == "prob";
        attrs.push(text("units", if probability { "%" } else { units }));
    }
    // Along the grid's own directions, components are not east and north.
    let along_grid = match standard {
        "eastward_wind" => "x_wind",
        "northward_wind" => "y_wind",
        "eastward_sea_water_velocity" => "sea_water_x_velocity",
        "northward_sea_water_velocity" => "sea_water_y_velocity",
        _ => standard,
    };
    let standard = if grid::components_follow_grid(def) { along_grid } else { standard };
    if !standard.is_empty() && key.product.is_empty() {
        attrs.push(text("standard_name", standard));
    }
    if !cell_method.is_empty() {
        attrs.push(text("cell_methods", cell_method));
    }
    if let Some(c) = &g.coordinates {
        attrs.push(text("coordinates", c.clone()));
    }
    match key.code {
        Code::One { center, table, number } => {
            attrs.push(int("GRIB_center", center.into()));
            attrs.push(int("GRIB_table", table.into()));
            attrs.push(int("GRIB_parameter", number.into()));
        }
        Code::Two { discipline, category, number, .. } => {
            attrs.push(int("GRIB_discipline", discipline.into()));
            attrs.push(int("GRIB_category", category.into()));
            attrs.push(int("GRIB_parameter", number.into()));
        }
    }
    attrs.push(int("GRIB_level_type", key.surfaces.0.into()));
    attrs.push(text("GRIB_level_name", surface.dim));
    if index.iter().any(Option::is_none) {
        let n = index.iter().filter(|f| f.is_none()).count();
        attrs.push(text("note", format!("{n} of {} fields are not in the file and read as missing", index.len())));
    }

    let path = format!("/{name}");
    let shape: Vec<usize> = dims.iter().map(|d| d.1).collect();
    let mut chunk = vec![1; shape.len()];
    let k = outer.len();
    chunk[k..].copy_from_slice(&shape[k..]);
    b.field_vars.push(VarInfo {
        path: path.clone(),
        dims: dims.into_iter().map(|d| d.0).collect(),
        shape,
        dtype: DType::F32,
        attrs,
        storage: Storage::Chunked { chunk, compressed: true },
        name,
    });
    b.vars.insert(path, FieldVar { outer, ny, nx, fields: index });
}
