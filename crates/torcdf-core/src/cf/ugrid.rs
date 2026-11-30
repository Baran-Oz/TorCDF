//! Unstructured (UGRID) 2-D meshes: which variables lie on one, and the
//! mesh itself as lon/lat triangles.

use super::coords::{Kind, attr_str, classify, find_named};
use super::proj::{Crs, crs_of};
use crate::{CoreError, Dataset, NcFile, VarInfo};

/// Where on the mesh a variable's values lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshLocation {
    Node,
    Face,
}

/// A variable's place on a mesh (metadata only; paths are variable paths).
#[derive(Debug, Clone, PartialEq)]
pub struct MeshRef {
    pub topology: String,
    pub location: MeshLocation,
    /// Index of the node or face dimension in the variable's `dims`.
    pub dim: usize,
    pub node_x: String,
    pub node_y: String,
    pub faces: String,
    /// Dimension of `faces` that counts faces.
    face_dim: String,
    /// The grid mapping variable, if one is named.
    grid_mapping: Option<String>,
}

/// A mesh as triangles on the globe.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshData {
    /// Node coordinates in degrees; NaN where missing or off the projection.
    pub lon: Vec<f64>,
    pub lat: Vec<f64>,
    /// Node indices; polygons are cut into triangles.
    pub tris: Vec<[u32; 3]>,
    /// The face each triangle is part of.
    pub tri_face: Vec<u32>,
    pub location: MeshLocation,
}

/// The parts of mesh topology variable `t` that a 2-D mesh needs:
/// node x, node y, face-node connectivity, face dimension.
fn topology<'a>(ds: &'a Dataset, t: &VarInfo) -> Option<(&'a VarInfo, &'a VarInfo, &'a VarInfo, String)> {
    if attr_str(t, "cf_role") != Some("mesh_topology") {
        return None;
    }
    let mut coords = attr_str(t, "node_coordinates")?.split_whitespace().filter_map(|n| find_named(ds, t, n));
    let (a, b) = (coords.next()?, coords.next()?);
    let faces = find_named(ds, t, attr_str(t, "face_node_connectivity")?)?;
    let one_d = |v: &VarInfo| v.dims.len() == 1 && v.dtype.is_numeric();
    if !one_d(a) || !one_d(b) || a.dims != b.dims || faces.dims.len() != 2 || !faces.dtype.is_numeric() {
        return None;
    }
    // x comes first by convention; a file that names them the other way says so.
    let (x, y) = if classify(a) == Some(Kind::Lat) && classify(b) == Some(Kind::Lon) { (b, a) } else { (a, b) };
    let face_dim = attr_str(t, "face_dimension").filter(|d| faces.dims.iter().any(|f| f == d));
    let face_dim = face_dim.map_or_else(|| faces.dims[0].clone(), str::to_string);
    Some((x, y, faces, face_dim))
}

/// The 2-D mesh `v` lies on: the one its `mesh` attribute names, else one
/// whose nodes or faces are a dimension of `v`. `None` for edge values and
/// for the variables that make up a mesh.
pub fn detect_mesh(ds: &Dataset, v: &VarInfo) -> Option<MeshRef> {
    if !v.dtype.is_numeric() || v.dims.is_empty() || attr_str(v, "cf_role").is_some() {
        return None;
    }
    let all = ds.all_vars();
    let named = attr_str(v, "mesh").and_then(|n| find_named(ds, v, n));
    let candidates = named.into_iter().chain(all.iter().copied().filter(|t| attr_str(t, "cf_role").is_some()));
    for t in candidates {
        let Some((x, y, faces, face_dim)) = topology(ds, t) else { continue };
        if [&x.path, &y.path, &faces.path].contains(&&v.path) {
            return None;
        }
        // Dimensions are matched by name and length: a name alone may be
        // another group's dimension.
        let at = |name: &str, len: usize| v.dims.iter().zip(&v.shape).position(|(d, &n)| d == name && n == len);
        let node = at(&x.dims[0], x.shape[0]);
        let nfaces = faces.dims.iter().position(|d| *d == face_dim).map_or(0, |i| faces.shape[i]);
        let face = at(&face_dim, nfaces);
        let (location, dim) = match (attr_str(v, "location"), node, face) {
            (Some("node"), Some(d), _) | (None, Some(d), _) => (MeshLocation::Node, d),
            (Some("face"), _, Some(d)) | (None, None, Some(d)) => (MeshLocation::Face, d),
            _ => continue,
        };
        let gm = [v, t, x].into_iter().find_map(|s| attr_str(s, "grid_mapping").and_then(|n| find_named(ds, s, n)));
        return Some(MeshRef {
            topology: t.path.clone(),
            location,
            dim,
            node_x: x.path.clone(),
            node_y: y.path.clone(),
            faces: faces.path.clone(),
            face_dim,
            grid_mapping: gm.map(|g| g.path.clone()),
        });
    }
    None
}

/// Cuts faces (rows of `width` node numbers) into triangles. A row holds
/// fewer nodes when it ends in fill values or repeats its last node; faces
/// with under three nodes are left out.
fn triangles(rows: impl Iterator<Item = Vec<f64>>, base: f64, n_nodes: usize) -> (Vec<[u32; 3]>, Vec<u32>) {
    let (mut tris, mut tri_face) = (Vec::new(), Vec::new());
    for (f, row) in rows.enumerate() {
        let mut nodes: Vec<u32> = Vec::with_capacity(row.len());
        for v in row {
            let i = v - base;
            // Fill values are out of range (or NaN).
            if !(i >= 0.0 && i < n_nodes as f64) {
                break;
            }
            if nodes.last() != Some(&(i as u32)) {
                nodes.push(i as u32);
            }
        }
        if nodes.len() > 1 && nodes.first() == nodes.last() {
            nodes.pop();
        }
        for k in 2..nodes.len() {
            tris.push([nodes[0], nodes[k - 1], nodes[k]]);
            tri_face.push(f as u32);
        }
    }
    (tris, tri_face)
}

impl NcFile {
    /// Reads mesh `m` and places it on the globe. The error's text completes
    /// "cannot draw this map: …".
    pub fn read_mesh(&self, m: &MeshRef) -> Result<MeshData, String> {
        let why = |e: CoreError| e.to_string();
        let ds = &self.meta;
        let var = |p: &str| ds.var(p).ok_or_else(|| format!("{p} is missing"));
        let (xv, yv, fv) = (var(&m.node_x)?, var(&m.node_y)?, var(&m.faces)?);
        let dim = xv.dims.first().ok_or("its mesh has no nodes")?;
        let column = |v: &VarInfo| -> Result<Vec<f64>, String> {
            let unpack = super::Unpack::for_var(v);
            Ok(self.read_coord(&v.path).map_err(why)?.into_iter().map(|x| unpack.apply_f64(x)).collect())
        };
        let (x, y) = (column(xv)?, column(yv)?);
        if x.len() != y.len() || x.is_empty() {
            return Err(format!("its mesh has no usable nodes ({dim})"));
        }
        let crs = self.mesh_crs(m, xv, yv, &x, &y)?;
        let (mut lon, mut lat) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
        for (&x, &y) in x.iter().zip(&y) {
            let (lo, la) = crs.lonlat(x, y);
            let ok = lo.is_finite() && la.is_finite() && la.abs() <= 90.0 + 1e-6 && lo.abs() <= 720.0;
            lon.push(if ok { lo } else { f64::NAN });
            lat.push(if ok { la.clamp(-90.0, 90.0) } else { f64::NAN });
        }

        let raw = self.read_coord(&m.faces).map_err(why)?;
        let [d0, d1] = fv.shape[..] else { return Err("its faces are not a table".into()) };
        let by_row = fv.dims[0] == m.face_dim;
        let (n_faces, width) = if by_row { (d0, d1) } else { (d1, d0) };
        // Without `start_index`, 1-based tables give themselves away.
        let in_range = |v: &&f64| **v >= 0.0 && **v <= x.len() as f64;
        let start = fv.attrs.iter().find(|a| a.name == "start_index").and_then(|a| a.value.as_f64s());
        let base = start.and_then(|v| v.first().copied()).unwrap_or_else(|| {
            let fits = |t: f64| raw.iter().filter(in_range).any(|&v| v == t);
            if !fits(0.0) && fits(x.len() as f64) { 1.0 } else { 0.0 }
        });
        let row = |f: usize| -> Vec<f64> {
            (0..width).map(|k| if by_row { raw[f * width + k] } else { raw[k * n_faces + f] }).collect()
        };
        let (tris, tri_face) = triangles((0..n_faces).map(row), base, x.len());
        if tris.is_empty() {
            return Err("its mesh has no faces".into());
        }
        Ok(MeshData { lon, lat, tris, tri_face, location: m.location })
    }

    /// How the node coordinates are placed: what the grid mapping says, else
    /// degrees when their units, names or values say so.
    fn mesh_crs(&self, m: &MeshRef, xv: &VarInfo, yv: &VarInfo, x: &[f64], y: &[f64]) -> Result<Crs, String> {
        if classify(xv) == Some(Kind::Lon) && classify(yv) == Some(Kind::Lat) {
            return Ok(Crs::LonLat);
        }
        if let Some(gm) = m.grid_mapping.as_deref().and_then(|p| self.meta.var(p))
            && let Some(crs) = crs_of(gm)?
        {
            return Ok(crs);
        }
        let metres = [xv, yv].iter().any(|v| attr_str(v, "units").is_some_and(|u| u.starts_with('m') || u == "km"));
        let degrees = x.iter().all(|v| v.is_nan() || v.abs() <= 360.0) && y.iter().all(|v| v.is_nan() || v.abs() <= 90.0);
        if degrees && !metres {
            return Ok(Crs::LonLat);
        }
        Err("the file does not say which projection its x/y coordinates use".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::mesh::{MeshKind, write_mesh};

    fn open(kind: MeshKind) -> (tempfile::TempDir, NcFile) {
        let d = tempfile::tempdir().unwrap();
        let f = NcFile::open(&write_mesh(d.path(), kind)).unwrap();
        (d, f)
    }

    fn mesh_of(f: &NcFile, var: &str) -> MeshRef {
        detect_mesh(&f.meta, f.meta.var(var).unwrap()).unwrap()
    }

    #[test]
    fn node_and_face_variables_are_found() {
        let (_d, f) = open(MeshKind::Utm);
        let z = mesh_of(&f, "/mesh2d_node_z");
        assert_eq!((z.location, z.dim, z.topology.as_str()), (MeshLocation::Node, 0, "/mesh2d"));
        let wl = mesh_of(&f, "/waterlevel");
        assert_eq!((wl.location, wl.dim), (MeshLocation::Node, 1));
        assert_eq!(mesh_of(&f, "/cell_area").location, MeshLocation::Face);
        for part in ["/mesh2d", "/mesh2d_node_x", "/mesh2d_node_y", "/mesh2d_face_nodes", "/time", "/crs"] {
            assert_eq!(detect_mesh(&f.meta, f.meta.var(part).unwrap()), None, "{part}");
        }
    }

    /// The nodes were projected to UTM by the fixture: they come back as the
    /// lon/lat it started from.
    #[test]
    fn projected_nodes_become_lonlat() {
        let (_d, f) = open(MeshKind::Utm);
        let m = f.read_mesh(&mesh_of(&f, "/mesh2d_node_z")).unwrap();
        let want = crate::fixtures::mesh::nodes();
        for (i, (lon, lat)) in want.iter().enumerate() {
            assert!((m.lon[i] - lon).abs() < 1e-7 && (m.lat[i] - lat).abs() < 1e-7, "node {i}");
        }
        // One quad (two triangles) and one triangle.
        assert_eq!(m.tris, [[0, 1, 2], [0, 2, 3], [1, 4, 2]]);
        assert_eq!(m.tri_face, [0, 0, 1]);
    }

    #[test]
    fn degrees_one_based_and_transposed_tables() {
        let (_d, a) = open(MeshKind::Utm);
        let (_e, b) = open(MeshKind::DegreesOneBasedTransposed);
        let want = a.read_mesh(&mesh_of(&a, "/mesh2d_node_z")).unwrap();
        let got = b.read_mesh(&mesh_of(&b, "/mesh2d_node_z")).unwrap();
        assert_eq!((got.tris, got.tri_face), (want.tris, want.tri_face));
        assert!(got.lon.iter().zip(&want.lon).all(|(g, w)| (g - w).abs() < 1e-7));
    }

    #[test]
    fn unknown_projection_is_refused_with_a_reason() {
        let (_d, f) = open(MeshKind::MetresWithoutProjection);
        let e = f.read_mesh(&mesh_of(&f, "/mesh2d_node_z")).unwrap_err();
        assert!(e.contains("does not say which projection"), "{e}");
    }

    #[test]
    fn bad_rows_are_left_out() {
        let nan = f64::NAN;
        let rows = vec![
            vec![0.0, 1.0, 2.0, 2.0], // repeated last node
            vec![0.0, 1.0, 2.0, 0.0], // closed ring
            vec![0.0, 1.0, nan, nan], // two nodes only
            vec![0.0, 1.0, 9.0, 2.0], // out of range ends the row
            vec![-1.0, 0.0, 1.0, 2.0],
        ];
        let (t, f) = triangles(rows.into_iter(), 0.0, 3);
        assert_eq!((t, f), (vec![[0, 1, 2], [0, 1, 2]], vec![0, 1]));
    }

    #[test]
    fn ordinary_grids_have_no_mesh() {
        let d = tempfile::tempdir().unwrap();
        let f = NcFile::open(&crate::fixtures::write_classic(d.path())).unwrap();
        assert!(f.meta.all_vars().iter().all(|v| detect_mesh(&f.meta, v).is_none()));
    }

    /// The owner's file, when it is there (never written to).
    #[test]
    fn real_file() {
        let Ok(p) = std::env::var("TORCDF_UGRID") else {
            eprintln!("TORCDF_UGRID not set; skipping");
            return;
        };
        let f = NcFile::open(std::path::Path::new(&p)).unwrap();
        let m = f.read_mesh(&mesh_of(&f, "/mesh2d_node_z")).unwrap();
        let range = |v: &[f64]| (v.iter().copied().fold(f64::MAX, f64::min), v.iter().copied().fold(f64::MIN, f64::max));
        eprintln!("{} nodes, {} triangles, lon {:?} lat {:?}", m.lon.len(), m.tris.len(), range(&m.lon), range(&m.lat));
        assert!(m.lon.iter().chain(&m.lat).all(|v| v.is_finite()));
    }
}
