use super::*;
use crate::cf::{Geo, detect_axes, detect_geo};
use crate::extract::{Selection, write_extract};
use crate::{AttrValue, FileFormat, NcFile, VarInfo};
use grib_reader::{
    AnalysisOrForecastTemplate, FixedSurface, GridDefinition as G, Identification, IndividualEnsembleForecastTemplate,
    LambertConformalGrid, LatLonGrid, ProductDefinition, ProductDefinitionTemplate as T, ProjectedGridCore,
    ReferenceTime, RotatedLatLonGrid, StatisticalInterval, StatisticalProcessTemplate, StatisticalTimeRange,
};
use grib_reader::{CcsdsBlockSize, CcsdsFlags, IeeePrecision};
use grib_writer::{Grib2FieldBuilder, GribWriter, PackingStrategy, SpatialDifferencingOrder as Order};
use std::path::PathBuf;

/// 4 x 3 points, north to south: 50, 49, 48 N; 0 to 3 E.
fn latlon() -> G {
    G::LatLon(LatLonGrid {
        ni: 4,
        nj: 3,
        lat_first: 50_000_000,
        lon_first: 0,
        lat_last: 48_000_000,
        lon_last: 3_000_000,
        di: 1_000_000,
        dj: 1_000_000,
        scanning_mode: 0,
    })
}

fn base(step: i32, surface: (u8, i32), second: Option<(u8, i32)>) -> AnalysisOrForecastTemplate {
    let s = |(t, v): (u8, i32)| FixedSurface::with_value(t, 0, v);
    AnalysisOrForecastTemplate {
        type_of_generating_process: 2,
        background_generating_process_identifier: 0,
        generating_process_identifier: 0,
        hours_after_data_cutoff: Some(0),
        minutes_after_data_cutoff: Some(0),
        forecast_time_unit: 1,
        forecast_time: step,
        first_surface: Some(s(surface)),
        second_surface: second.map(s),
    }
}

/// A field to write: category and number, run hour, template, values.
struct F {
    param: (u8, u8),
    run: u8,
    template: T,
    values: Vec<f64>,
    grid: G,
    packing: PackingStrategy,
}

fn field(param: (u8, u8), template: T, values: Vec<f64>) -> F {
    F { param, run: 0, template, values, grid: latlon(), packing: PackingStrategy::SimpleAuto { decimal_scale: 3 } }
}

/// An instant field of constant `v` plus the point's index.
fn instant(param: (u8, u8), step: i32, surface: (u8, i32), v: f64) -> F {
    field(param, T::AnalysisOrForecast(base(step, surface, None)), (0..12).map(|i| v + i as f64).collect())
}

/// Total precipitation from hour `from` to hour `to` of the run.
fn rain(from: i32, to: i32, v: f64) -> F {
    let t = StatisticalProcessTemplate {
        base: base(from, (1, 0), None),
        interval: StatisticalInterval {
            end_of_overall_time_interval: ReferenceTime { year: 2026, month: 3, day: 20, hour: to as u8, minute: 0, second: 0 },
            number_of_missing_in_statistical_process: 0,
            time_ranges: vec![StatisticalTimeRange {
                type_of_statistical_processing: 1,
                type_of_time_increment: 2,
                time_range_unit: 1,
                time_range_length: (to - from) as u32,
                time_increment_unit: 255,
                time_increment: 0,
            }],
        },
    };
    field((1, 8), T::StatisticalProcess(t), vec![v; 12])
}

fn bytes(f: &F) -> Vec<u8> {
    let id = Identification {
        center_id: 7,
        subcenter_id: 0,
        master_table_version: 35,
        local_table_version: 1,
        significance_of_reference_time: 1,
        reference_year: 2026,
        reference_month: 3,
        reference_day: 20,
        reference_hour: f.run,
        reference_minute: 0,
        reference_second: 0,
        production_status: 0,
        processed_data_type: 1,
    };
    let p = ProductDefinition { parameter_category: f.param.0, parameter_number: f.param.1, template: f.template.clone() };
    let built = Grib2FieldBuilder::new()
        .identification(id)
        .grid(f.grid.clone())
        .product(p)
        .packing(f.packing)
        .values(&f.values)
        .build()
        .unwrap();
    let mut out = Vec::new();
    GribWriter::new(&mut out).write_grib2_message([built]).unwrap();
    out
}

fn write(dir: &Path, fields: &[F]) -> PathBuf {
    let p = dir.join("test.grib2");
    std::fs::write(&p, fields.iter().flat_map(bytes).collect::<Vec<u8>>()).unwrap();
    p
}

fn open(fields: &[F]) -> (tempfile::TempDir, NcFile) {
    let d = tempfile::tempdir().unwrap();
    let f = NcFile::open(&write(d.path(), fields)).unwrap();
    assert_eq!(f.meta.format, FileFormat::Grib);
    (d, f)
}

fn var<'a>(f: &'a NcFile, name: &str) -> &'a VarInfo {
    let names = || f.meta.all_vars().iter().map(|v| v.name.clone()).collect::<Vec<_>>();
    f.meta.var(&format!("/{name}")).unwrap_or_else(|| panic!("no {name} in {:?}", names()))
}

fn attr<'a>(v: &'a VarInfo, name: &str) -> Option<&'a AttrValue> {
    v.attrs.iter().find(|a| a.name == name).map(|a| &a.value)
}

fn all(f: &NcFile, name: &str) -> Vec<f32> {
    let v = var(f, name);
    let n = v.shape.len();
    let r = SliceRequest { var: v.path.clone(), start: vec![0; n], count: v.shape.clone(), stride: vec![1; n] };
    f.read_slice(&r).unwrap().data
}

fn near(a: &[f32], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x.is_nan() && y.is_nan()) || (f64::from(*x) - y).abs() < 0.01, "value {i}: {x} vs {y}");
    }
}

fn ramp(v: f64) -> Vec<f64> {
    (0..12).map(|i| v + i as f64).collect()
}

#[test]
fn times_and_levels_become_dimensions() {
    let mut fields = Vec::new();
    for step in [0, 6, 12] {
        // Written top-down; 2 m is another level type.
        for (k, p) in [85_000, 50_000].into_iter().enumerate() {
            fields.push(instant((0, 0), step, (100, p), 100.0 * k as f64 + f64::from(step)));
        }
        fields.push(instant((0, 0), step, (103, 2), 500.0 + f64::from(step)));
    }
    let (_d, f) = open(&fields);
    let t = var(&f, "TMP_isobaric");
    assert_eq!(t.dims, ["time", "isobaricInhPa", "latitude", "longitude"]);
    assert_eq!(t.shape, [3, 2, 3, 4]);
    assert_eq!(attr(t, "units").unwrap().as_str(), Some("K"));
    assert_eq!(attr(t, "standard_name").unwrap().as_str(), Some("air_temperature"));
    // Levels sort by value: 500, 850 hPa.
    assert_eq!(f.read_coord("/isobaricInhPa").unwrap(), [500.0, 850.0]);
    assert_eq!(attr(var(&f, "isobaricInhPa"), "positive").unwrap().as_str(), Some("down"));
    let want: Vec<f64> = [0.0, 6.0, 12.0].iter().flat_map(|s| [ramp(100.0 + s), ramp(*s)].concat()).collect();
    near(&all(&f, "TMP_isobaric"), &want);
    let t2 = var(&f, "TMP_2m");
    assert_eq!(t2.dims, ["time", "latitude", "longitude"]);
    near(&all(&f, "TMP_2m"), &[ramp(500.0), ramp(506.0), ramp(512.0)].concat());
    // 2026-03-20 00 UTC and 6 hours on.
    assert_eq!(f.read_coord("/time").unwrap()[..2], [1_773_964_800.0, 1_773_986_400.0]);
    assert_eq!(f.read_coord("/latitude").unwrap(), [50.0, 49.0, 48.0]);
    assert_eq!(f.read_coord("/longitude").unwrap(), [0.0, 1.0, 2.0, 3.0]);
    assert!(matches!(detect_geo(&f.meta, t), Geo::Regular { lat_dim: 2, lon_dim: 3, .. }));
    let axes = detect_axes(&f.meta, t);
    assert_eq!((axes.time, axes.vertical), (Some(0), Some(1)));
}

#[test]
fn strides_and_windows() {
    let fields: Vec<F> = [0, 1, 2, 3].map(|s| instant((2, 2), s, (103, 10), 100.0 * f64::from(s))).into();
    let (_d, f) = open(&fields);
    let r = SliceRequest {
        var: "/UGRD_10m".into(),
        start: vec![1, 0, 1],
        count: vec![3, 3, 3],
        stride: vec![2, 2, 2],
    };
    let s = f.read_slice(&r).unwrap();
    assert_eq!(s.shape, [2, 2, 2]);
    near(&s.data, &[101.0, 103.0, 109.0, 111.0, 301.0, 303.0, 309.0, 311.0]);
    assert_eq!(s.valid_count, 8);
    assert!(f.read_slice(&SliceRequest { start: vec![3, 0, 1], ..r }).is_err(), "past the end");
}

#[test]
fn missing_fields_and_missing_points() {
    // 500 hPa has no second step; one point of the first field is missing.
    let mut first = instant((0, 0), 0, (100, 50_000), 1.0);
    first.values[5] = f64::NAN;
    let fields = [first, instant((0, 0), 0, (100, 85_000), 50.0), instant((0, 0), 6, (100, 85_000), 90.0)];
    let (_d, f) = open(&fields);
    let mut want = [ramp(1.0), ramp(50.0), vec![f64::NAN; 12], ramp(90.0)].concat();
    want[5] = f64::NAN;
    near(&all(&f, "TMP_isobaric"), &want);
    let note = attr(var(&f, "TMP_isobaric"), "note").unwrap().as_str().unwrap().to_string();
    assert!(note.starts_with("1 of 4 fields"), "{note}");
}

#[test]
fn ensemble_members() {
    let member = |n: u8, v: f64| {
        let t = IndividualEnsembleForecastTemplate {
            base: base(0, (1, 0), None),
            type_of_ensemble_forecast: 3,
            perturbation_number: n,
            number_of_forecasts_in_ensemble: 2,
        };
        field((3, 0), T::IndividualEnsembleForecast(t), ramp(v))
    };
    let (_d, f) = open(&[member(2, 200.0), member(1, 100.0)]);
    assert_eq!(var(&f, "PRES").dims, ["time", "number", "latitude", "longitude"]);
    assert_eq!(f.read_coord("/number").unwrap(), [1.0, 2.0]);
    near(&all(&f, "PRES"), &[ramp(100.0), ramp(200.0)].concat());
}

/// Accumulations over the whole run stay one variable; hourly ones that end
/// at the same times become another.
#[test]
fn accumulation_periods() {
    let (_d, f) = open(&[rain(0, 6, 1.0), rain(0, 12, 2.0)]);
    let v = var(&f, "APCP");
    assert_eq!(v.shape, [2, 3, 4]);
    assert_eq!(attr(v, "cell_methods").unwrap().as_str(), Some("time: sum"));
    // The time of an accumulation is its end.
    assert_eq!(f.read_coord("/time").unwrap()[0], 1_773_964_800.0 + 6.0 * 3600.0);

    let (_d, f) = open(&[rain(0, 6, 1.0), rain(0, 12, 2.0), rain(6, 12, 3.0)]);
    near(&all(&f, "APCP"), &[vec![1.0; 12], vec![2.0; 12]].concat());
    near(&all(&f, "APCP_2"), &[3.0; 12]);
}

#[test]
fn runs_that_overlap_get_a_step() {
    let mut fields = Vec::new();
    for run in [0u8, 6] {
        for step in [0, 6] {
            fields.push(F { run, ..instant((0, 0), step, (1, 0), f64::from(run) * 10.0 + f64::from(step)) });
        }
    }
    let (_d, f) = open(&fields);
    assert_eq!(var(&f, "TMP").dims, ["time", "step", "latitude", "longitude"]);
    assert_eq!(f.read_coord("/step").unwrap(), [0.0, 6.0]);
    near(&all(&f, "TMP"), &[ramp(0.0), ramp(6.0), ramp(60.0), ramp(66.0)].concat());
    // Runs that do not overlap need no step.
    let fields: Vec<F> = [0u8, 6].map(|run| F { run, ..instant((0, 0), 0, (1, 0), f64::from(run)) }).into();
    assert_eq!(var(&open(&fields).1, "TMP").dims, ["time", "latitude", "longitude"]);
}

#[test]
fn repeated_and_unknown_fields_are_kept() {
    let (_d, f) = open(&[
        instant((0, 0), 0, (1, 0), 1.0),
        instant((0, 0), 0, (1, 0), 2.0),
        instant((0, 250), 0, (1, 0), 3.0),
    ]);
    near(&all(&f, "TMP"), &ramp(1.0));
    near(&all(&f, "TMP_2"), &ramp(2.0));
    near(&all(&f, "var0_0_250"), &ramp(3.0));
}

#[test]
fn soil_layers() {
    let layer = |a: i32, b: i32, v: f64| {
        field((0, 0), T::AnalysisOrForecast(base(0, (106, a), Some((106, b)))), ramp(v))
    };
    let (_d, f) = open(&[layer(0, 1, 10.0), layer(1, 4, 20.0)]);
    assert_eq!(f.read_coord("/depthBelowLand").unwrap(), [0.0, 1.0]);
    near(&all(&f, "TMP_soil"), &[ramp(10.0), ramp(20.0)].concat());
    assert_eq!(var(&open(&[layer(1, 4, 1.0)]).1, "TMP_1_4m").dims[0], "time");
}

/// Codes from 192 on belong to the centre: the same one must not be named
/// alike everywhere, and an unknown centre's keeps its numbers.
#[test]
fn local_codes_belong_to_their_centre() {
    let name = |center, d, c, n| params::grib2(center, d, c, n).map(|p| p.0);
    assert_eq!(name(7, 0, 1, 193), Some("CFRZR"));
    assert_eq!(name(98, 0, 1, 193), Some("tp"));
    assert_eq!(name(78, 0, 1, 193), None);
    assert_eq!(name(98, 0, 0, 0), Some("TMP"));
    // Mean sea level pressure, coded as plain pressure there.
    let (_d, f) = open(&[instant((3, 0), 0, (101, 0), 1.0), instant((3, 0), 0, (1, 0), 2.0)]);
    near(&all(&f, "PRMSL"), &ramp(1.0));
    near(&all(&f, "PRES"), &ramp(2.0));
}

/// Every packing the reader claims gives the values that were written.
#[test]
fn packings() {
    let n = 12usize;
    let values: Vec<f64> = (0..n).map(|i| (i * i) as f64).collect();
    use PackingStrategy::*;
    let decimal_scale = 0;
    let complex = [None, Some(Order::First), Some(Order::Second)].into_iter().flat_map(|spatial_differencing| {
        [ComplexAuto { decimal_scale, spatial_differencing }, ComplexRowByRow { decimal_scale, spatial_differencing }]
    });
    let others = [
        SimpleAuto { decimal_scale },
        Ieee { precision: IeeePrecision::Single },
        Jpeg2000Auto { decimal_scale },
        PngAuto { decimal_scale },
        CcsdsAuto {
            decimal_scale,
            flags: CcsdsFlags::DEFAULT,
            block_size: CcsdsBlockSize::THIRTY_TWO,
            reference_sample_interval: 128,
        },
    ];
    for packing in complex.chain(others) {
        let f = F { packing, values: values.clone(), ..instant((0, 0), 0, (1, 0), 0.0) };
        let (_d, f) = open(&[f]);
        eprintln!("{packing:?}");
        near(&all(&f, "TMP"), &values);
    }
}

/// The HRRR grid: its first point and its size are published.
fn hrrr(nx: u32, ny: u32) -> G {
    G::LambertConformal(LambertConformalGrid {
        core: ProjectedGridCore {
            number_of_points: nx * ny,
            shape_of_earth: 6,
            scale_factor_radius: 0,
            scaled_value_radius: 0,
            scale_factor_major_axis: 0,
            scaled_value_major_axis: 0,
            scale_factor_minor_axis: 0,
            scaled_value_minor_axis: 0,
            nx,
            ny,
            lat_first: 21_138_123,
            lon_first: 237_280_472,
            resolution_and_component_flags: 0x08,
            dx: 3_000_000,
            dy: 3_000_000,
            scanning_mode: 0x40,
        },
        lat_d: 38_500_000,
        lon_v: 262_500_000,
        projection_center_flag: 0,
        latin1: 38_500_000,
        latin2: 38_500_000,
        lat_southern_pole: 0,
        lon_southern_pole: 0,
    })
}

/// The last point of the HRRR grid (1799 x 1059, 3 km) is at 47.842 N, 60.917 W.
#[test]
fn lambert_grid_ends_where_published() {
    let (lat, lon) = grid::cells(&hrrr(1799, 1059)).unwrap();
    assert!((lat[0] - 21.138_123).abs() < 1e-6 && (lon[0] + 122.719_528).abs() < 1e-6);
    let n = lat.len() - 1;
    assert!((lat[n] - 47.842_195).abs() < 2e-4 && (lon[n] + 60.917_193).abs() < 2e-4, "{} {}", lat[n], lon[n]);
}

#[test]
fn projected_grids_have_two_dimensional_coordinates() {
    let f = F { grid: hrrr(4, 3), ..instant((2, 2), 0, (103, 10), 0.0) };
    let (_d, f) = open(&[f]);
    let v = var(&f, "UGRD_10m");
    assert_eq!(v.dims, ["time", "y", "x"]);
    assert!(matches!(detect_geo(&f.meta, v), Geo::Curvilinear { y_dim: 1, x_dim: 2, .. }));
    // Components along the grid are not called east and north.
    assert_eq!(attr(v, "standard_name").unwrap().as_str(), Some("x_wind"));
    let lat = f.read_horizontal("/latitude", "y", "x").unwrap();
    assert_eq!(lat.len(), 12);
    assert!((lat[0] - 21.138_123).abs() < 1e-6 && lat[8] > lat[4] && lat[4] > lat[0], "south to north");
    let s = f
        .read_slice(&SliceRequest { var: "/latitude".into(), start: vec![1, 1], count: vec![2, 3], stride: vec![1, 2] })
        .unwrap();
    near(&s.data, &[lat[5], lat[7], lat[9], lat[11]]);
}

#[test]
fn rotated_grids() {
    let G::LatLon(grid) = latlon() else { unreachable!() };
    let g = G::RotatedLatLon(RotatedLatLonGrid {
        grid: LatLonGrid { lat_first: 1_000_000, lat_last: -1_000_000, ..grid },
        lat_southern_pole: -40_000_000,
        lon_southern_pole: 10_000_000,
        angle_of_rotation: 0.0,
    });
    let (_d, f) = open(&[F { grid: g, ..instant((0, 0), 0, (1, 0), 0.0) }]);
    let (lat, lon) = (f.read_coord("/latitude").unwrap(), f.read_coord("/longitude").unwrap());
    // Row 1, column 0 is the rotated origin.
    assert!((lat[4] - 50.0).abs() < 1e-9 && (lon[4] - 10.0).abs() < 1e-9, "{} {}", lat[4], lon[4]);
}

#[test]
fn two_grids_have_their_own_coordinates() {
    let G::LatLon(g) = latlon() else { unreachable!() };
    let other = G::LatLon(LatLonGrid { lat_first: 40_000_000, lat_last: 38_000_000, ..g });
    let (_d, f) = open(&[instant((0, 0), 0, (1, 0), 1.0), F { grid: other, ..instant((0, 0), 0, (1, 0), 2.0) }]);
    assert_eq!(var(&f, "TMP_2").dims, ["time", "latitude_2", "longitude"]);
    assert_eq!(f.read_coord("/latitude_2").unwrap(), [40.0, 39.0, 38.0]);
}

/// Other bytes before, between and after the messages, and a damaged one.
#[test]
fn junk_and_damage() {
    let d = tempfile::tempdir().unwrap();
    let good = bytes(&instant((0, 0), 0, (1, 0), 1.0));
    let next = bytes(&instant((0, 0), 6, (1, 0), 2.0));
    let mut bad = bytes(&instant((0, 0), 12, (1, 0), 3.0));
    // Section 3's length (after the 16-byte section 0 and 21-byte section 1).
    bad[37..41].copy_from_slice(&[0, 0, 0xff, 0xff]);
    let p = d.path().join("mixed.bin");
    std::fs::write(&p, [&b"TTAAii CCCC 200000\r\r\n"[..], &good, b"\r\n\x03", &bad, &next, b"trailer GRIB"].concat()).unwrap();
    let f = NcFile::open(&p).unwrap();
    near(&all(&f, "TMP"), &[ramp(1.0), ramp(2.0)].concat());
    let note = f.meta.root.attrs.iter().find(|a| a.name == "note").unwrap().value.as_str().unwrap();
    assert!(note.starts_with("1 field is left out"), "{note}");

    // Nothing readable: an error, not an empty file.
    std::fs::write(&p, &bad).unwrap();
    let Err(e) = NcFile::open(&p) else { panic!("opened a damaged file") };
    assert!(e.to_string().contains("no field of this GRIB file can be read"), "{e}");
    // Cut short: the message is incomplete.
    std::fs::write(&p, &good[..good.len() - 10]).unwrap();
    assert!(NcFile::open(&p).is_err());
    // Damaged values fail when read, without a crash.
    for at in (37..good.len() - 4).step_by(3) {
        let mut b = good.clone();
        b[at] ^= 0xff;
        std::fs::write(&p, &b).unwrap();
        if let Ok(f) = NcFile::open(&p) {
            for v in f.meta.all_vars() {
                let n = v.shape.len();
                let r = SliceRequest { var: v.path.clone(), start: vec![0; n], count: vec![1; n], stride: vec![1; n] };
                let _ = f.read_slice(&r);
            }
        }
    }
}

#[test]
fn formulas_and_series_work() {
    let fields: Vec<F> = [0, 1, 2].map(|s| instant((0, 0), s, (103, 2), 273.15 + f64::from(s))).into();
    let (_d, f) = open(&fields);
    let d = f.check_formula("celsius", "TMP_2m - 273.15", None, None).unwrap();
    f.add_derived(d);
    let r = SliceRequest { var: "/celsius".into(), start: vec![0, 0, 0], count: vec![3, 1, 2], stride: vec![1, 1, 1] };
    near(&f.read_slice(&r).unwrap().data, &[0.0, 1.0, 1.0, 2.0, 2.0, 3.0]);
}

/// An extract of GRIB is a netCDF-4 file with the same values, coordinates
/// and attributes.
#[test]
fn extracts_to_netcdf() {
    let mut fields: Vec<F> = [0, 6, 12].map(|s| instant((0, 0), s, (103, 2), f64::from(s))).into();
    fields[1].values[6] = f64::NAN;
    let (d, f) = open(&fields);
    let v = var(&f, "TMP_2m");
    let mut sel = Selection { vars: vec![v.path.clone()], ..Default::default() };
    let key = |n: &str| f.dim_key(&v.path, n).unwrap();
    sel.ranges.insert(key("time"), (1, 2));
    sel.ranges.insert(key("latitude"), (1, 2));
    sel.ranges.insert(key("longitude"), (1, 3));
    let out = d.path().join("out.nc");
    let skipped = write_extract(&f, &f.plan_extract(&sel).unwrap(), &out, "test", &|_| true).unwrap();
    assert!(skipped.is_empty(), "{skipped:?}");
    let o = NcFile::open(&out).unwrap();
    assert_eq!(o.meta.format, FileFormat::Netcdf4);
    let w = var(&o, "TMP_2m");
    assert_eq!(w.dims, v.dims);
    assert_eq!(attr(w, "units"), attr(v, "units"));
    assert_eq!(attr(w, "GRIB_parameter"), attr(v, "GRIB_parameter"));
    near(&all(&o, "TMP_2m"), &[11.0, f64::NAN, 13.0, 15.0, 16.0, 17.0, 17.0, 18.0, 19.0, 21.0, 22.0, 23.0]);
    assert_eq!(o.read_coord("/time").unwrap(), f.read_coord("/time").unwrap()[1..]);
    assert_eq!(o.read_coord("/latitude").unwrap(), [49.0, 48.0]);
    assert!(matches!(detect_geo(&o.meta, w), Geo::Regular { .. }));

    // A projected grid brings its 2-D coordinates.
    let (d, f) = open(&[F { grid: hrrr(4, 3), ..instant((0, 0), 0, (1, 0), 0.0) }]);
    let sel = Selection { vars: vec!["/TMP".into()], ..Default::default() };
    let out = d.path().join("lcc.nc");
    write_extract(&f, &f.plan_extract(&sel).unwrap(), &out, "test", &|_| true).unwrap();
    let o = NcFile::open(&out).unwrap();
    assert_eq!(o.read_coord("/longitude").unwrap(), f.read_coord("/longitude").unwrap());
    assert!(matches!(detect_geo(&o.meta, var(&o, "TMP")), Geo::Curvilinear { .. }));
}

/// A real GRIB file against the same data as netCDF (made by another
/// program): `TORCDF_GRIB` and `TORCDF_GRIB_NC`. Every variable the two
/// share by name must agree exactly, at every step.
#[test]
fn real_file_equals_its_netcdf() {
    let (Ok(g), Ok(n)) = (std::env::var("TORCDF_GRIB"), std::env::var("TORCDF_GRIB_NC")) else {
        eprintln!("TORCDF_GRIB / TORCDF_GRIB_NC not set; skipping");
        return;
    };
    let t = std::time::Instant::now();
    let f = NcFile::open(Path::new(&g)).unwrap();
    eprintln!("opened in {:?}", t.elapsed());
    let o = NcFile::open(Path::new(&n)).unwrap();
    let mut compared = 0;
    for v in f.meta.all_vars() {
        eprintln!("{} {:?} {:?}", v.name, v.dims, v.shape);
        let Some(w) = o.meta.var(&v.path) else { continue };
        if v.shape.len() == 1 {
            assert_eq!(f.read_coord(&v.path).unwrap(), o.read_coord(&v.path).unwrap(), "{}", v.name);
            continue;
        }
        assert_eq!(v.shape, w.shape, "{}", v.name);
        for t in 0..v.shape[0] {
            let r = SliceRequest {
                var: v.path.clone(),
                start: [vec![t], vec![0; v.shape.len() - 1]].concat(),
                count: [vec![1], v.shape[1..].to_vec()].concat(),
                stride: vec![1; v.shape.len()],
            };
            let (a, b) = (f.read_slice(&r).unwrap().data, o.read_slice(&r).unwrap().data);
            let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(worst <= 1e-5, "{} step {t}: differs by {worst}", v.name);
            compared += a.len();
        }
    }
    assert!(compared > 0, "nothing in common");
    eprintln!("{compared} values compared in {:?}", t.elapsed());
}

/// A real NOAA file's names against its published inventory, field by field:
/// `TORCDF_GRIB_IDX` is the file, its inventory the same name ending `.idx`.
#[test]
fn real_names_equal_inventory() {
    let Ok(p) = std::env::var("TORCDF_GRIB_IDX") else {
        eprintln!("TORCDF_GRIB_IDX not set; skipping");
        return;
    };
    let idx = std::fs::read_to_string(Path::new(&p).with_extension("idx")).unwrap();
    let want: Vec<&str> = idx.lines().map(|l| l.split(':').nth(3).unwrap()).collect();
    let f = NcFile::open(Path::new(&p)).unwrap();
    let crate::open::Backend::Grib(g) = &f.backend else { panic!() };
    let (mut wrong, mut unnamed) = (Vec::new(), std::collections::BTreeSet::new());
    for (path, v) in &g.vars {
        for id in v.fields.iter().flatten() {
            let name = path.trim_start_matches(['/', 'v']);
            if name.starts_with("ar") {
                unnamed.insert(format!("{path} = {}", want[*id as usize]));
            } else if name.split('_').next() != Some(want[*id as usize].replace('-', "").as_str()) {
                wrong.push(format!("{path}: {}", want[*id as usize]));
            }
        }
    }
    eprintln!("unnamed: {unnamed:#?}");
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A real GRIB file against another decoder's values: `TORCDF_GRIB_RAW` is a
/// GRIB file and `<it>.raw` its fields as float32, north up, 9999 missing:
/// `gdal_translate -of ENVI -ot Float32 --config GRIB_NORMALIZE_UNITS NO
/// --config GRIB_ADJUST_LONGITUDE_RANGE NO in.grib2 in.grib2.raw`.
#[test]
fn real_file_equals_gdal() {
    let Ok(p) = std::env::var("TORCDF_GRIB_RAW") else {
        eprintln!("TORCDF_GRIB_RAW not set; skipping");
        return;
    };
    let raw = std::fs::read(format!("{p}.raw")).unwrap();
    let f = NcFile::open(Path::new(&p)).unwrap();
    let crate::open::Backend::Grib(g) = &f.backend else { panic!() };
    for a in &f.meta.root.attrs {
        eprintln!("{a:?}");
    }
    let (mut n_fields, mut n_values) = (0, 0usize);
    for v in f.meta.all_vars() {
        let Some(fv) = g.vars.get(&v.path) else { continue };
        eprintln!("{} {:?} {:?}", v.name, v.dims, v.shape);
        let data = all(&f, &v.name);
        let cells = fv.ny * fv.nx;
        for (k, id) in fv.fields.iter().enumerate() {
            let Some(id) = id else { continue };
            let grid = g.grids.iter().find(|g| g.0.shape() == (fv.nx, fv.ny)).unwrap();
            let up = grid.0.scanning_mode().unwrap() & 0x40 != 0;
            let mut worst = 0f32;
            for (i, x) in data[k * cells..(k + 1) * cells].iter().enumerate() {
                let (y, c) = (i / fv.nx, i % fv.nx);
                let row = if up { fv.ny - 1 - y } else { y };
                let at = (*id as usize * cells + row * fv.nx + c) * 4;
                let want = f32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
                // Files with embedded missing values keep their own marker.
                let want = if want > 9.99e20 { 9999.0 } else { want };
                if want == 9999.0 || x.is_nan() {
                    assert!(want == 9999.0 && x.is_nan(), "{} field {id} value {i}: {x} vs {want}", v.name);
                } else {
                    worst = worst.max((x - want).abs() / want.abs().max(1.0));
                }
            }
            assert!(worst < 2e-6, "{} field {id} differs by {worst} of the value", v.name);
            n_fields += 1;
            n_values += cells;
        }
    }
    eprintln!("{n_fields} fields, {n_values} values equal");
}
