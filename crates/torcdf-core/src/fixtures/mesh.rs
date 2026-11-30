//! UGRID mesh fixtures: five nodes, one quadrilateral and one triangle.

use crate::cf::proj::{Method, ProjParams, Projected};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshKind {
    /// Node x/y in UTM zone 31N metres, with WKT, as MDAL writes it.
    Utm,
    /// Node lon/lat, a 1-based face table stored (corner, face).
    DegreesOneBasedTransposed,
    /// Node x/y in metres and nothing that says how they are projected.
    MetresWithoutProjection,
}

/// Longitude and latitude of the nodes: a square and a point east of it.
pub fn nodes() -> [(f64, f64); 5] {
    [(2.0, 51.0), (3.0, 51.0), (3.0, 52.0), (2.0, 52.0), (4.0, 51.5)]
}

/// Value of `waterlevel(time, node)`.
pub fn waterlevel(t: usize, node: usize) -> f64 {
    10.0 * t as f64 + node as f64
}

const WKT: &str = concat!(
    r#"PROJCS["WGS 84 / UTM zone 31N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,"#,
    r#"298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],"#,
    r#"PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",3],"#,
    r#"PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],"#,
    r#"UNIT["metre",1],AUTHORITY["EPSG","32631"]]"#
);

/// netCDF-4 `mesh.nc`: `mesh2d_node_z(node)`, `waterlevel(time, node)` and
/// `cell_area(face)` on a small UGRID mesh.
pub fn write_mesh(dir: &Path, kind: MeshKind) -> PathBuf {
    let path = dir.join("mesh.nc");
    let mut f = netcdf::create(&path).unwrap();
    let degrees = kind == MeshKind::DegreesOneBasedTransposed;
    f.add_dimension("time", 3).unwrap();
    f.add_dimension("node", 5).unwrap();
    f.add_dimension("face", 2).unwrap();
    f.add_dimension("corner", 4).unwrap();

    let mut t = f.add_variable::<f64>("time", &["time"]).unwrap();
    t.put_attribute("units", "hours since 2020-01-01").unwrap();
    t.put_values(&[0.0, 1.0, 2.0], ..).unwrap();

    let mut m = f.add_variable::<i32>("mesh2d", &[]).unwrap();
    for (k, v) in [
        ("cf_role", "mesh_topology"),
        ("node_coordinates", "mesh2d_node_x mesh2d_node_y"),
        ("face_node_connectivity", "mesh2d_face_nodes"),
        ("face_dimension", "face"),
    ] {
        m.put_attribute(k, v).unwrap();
    }
    m.put_attribute("topology_dimension", 2i32).unwrap();

    let mut p = ProjParams::new(Method::TransverseMercator);
    (p.lon0, p.k0, p.false_e) = (3.0, 0.9996, 500_000.0);
    let utm = Projected::new(&p).unwrap();
    let xy = nodes().map(|(lon, lat)| if degrees { (lon, lat) } else { utm.forward(lon, lat) });
    let units = if degrees { ("degrees_east", "degrees_north") } else { ("m", "m") };
    for (name, unit, values) in [
        ("mesh2d_node_x", units.0, xy.map(|p| p.0)),
        ("mesh2d_node_y", units.1, xy.map(|p| p.1)),
    ] {
        let mut v = f.add_variable::<f64>(name, &["node"]).unwrap();
        v.put_attribute("units", unit).unwrap();
        v.put_values(&values, ..).unwrap();
    }

    const NONE: i32 = -999;
    let rows = [[0, 1, 2, 3], [1, 4, 2, NONE]];
    let mut v = if degrees {
        f.add_variable::<i32>("mesh2d_face_nodes", &["corner", "face"]).unwrap()
    } else {
        f.add_variable::<i32>("mesh2d_face_nodes", &["face", "corner"]).unwrap()
    };
    v.set_fill_value(NONE).unwrap();
    v.put_attribute("cf_role", "face_node_connectivity").unwrap();
    v.put_attribute("start_index", i32::from(degrees)).unwrap();
    let table: Vec<i32> = if degrees {
        (0..4).flat_map(|c| rows.map(|r| if r[c] == NONE { NONE } else { r[c] + 1 })).collect()
    } else {
        rows.concat()
    };
    v.put_values(&table, ..).unwrap();

    if kind == MeshKind::Utm {
        let mut crs = f.add_variable::<i32>("crs", &[]).unwrap();
        crs.put_attribute("wkt", WKT).unwrap();
    }
    let wl: Vec<f64> = (0..3).flat_map(|t| (0..5).map(move |n| waterlevel(t, n))).collect();
    for (name, dims, location, values) in [
        ("mesh2d_node_z", &["node"][..], "node", vec![-5.0, -4.0, -3.0, -2.0, -1.0]),
        ("waterlevel", &["time", "node"][..], "node", wl),
        ("cell_area", &["face"][..], "face", vec![100.0, 50.0]),
    ] {
        let mut v = f.add_variable::<f64>(name, dims).unwrap();
        v.put_attribute("mesh", "mesh2d").unwrap();
        v.put_attribute("location", location).unwrap();
        v.put_attribute("units", "m").unwrap();
        if kind == MeshKind::Utm {
            v.put_attribute("grid_mapping", "crs").unwrap();
        }
        v.put_values(&values, ..).unwrap();
    }
    path
}
