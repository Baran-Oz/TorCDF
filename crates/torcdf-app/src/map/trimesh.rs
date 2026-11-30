//! Unstructured (UGRID) meshes on the map: the vertices the GPU draws and
//! the index that finds the triangle under a point. Pure CPU, built in jobs.
//!
//! The values of a mesh variable (one per node or face) fill a texture row
//! by row; each vertex carries the texel of its node (or face).

use std::sync::Arc;

use torcdf_core::cf::{MeshData, MeshLocation};

use super::mesh::CurvMesh;
use super::projection::Projection;
use super::valid_lonlat as valid;

/// Texels per row of the value texture.
const ROW: usize = 2048;
/// Most values a mesh variable may have (the texture is `ROW` square).
pub const MAX_VALUES: usize = ROW * ROW;
/// Most triangles drawn: three 16-byte vertices each must fit in one buffer.
pub const MAX_TRIANGLES: usize = 4_000_000;
/// Most bucket entries of the triangle index.
const MAX_ENTRIES: usize = 32_000_000;

/// Shape `[ny, nx]` of the texture holding `n` values.
pub fn texture_shape(n: usize) -> [usize; 2] {
    [n.div_ceil(ROW).max(1), n.clamp(1, ROW)]
}

/// `data` padded with missing values to fill [`texture_shape`].
pub fn padded(data: &[f32]) -> Vec<f32> {
    let [ny, nx] = texture_shape(data.len());
    let mut v = Vec::with_capacity(ny * nx);
    v.extend_from_slice(data);
    v.resize(ny * nx, f32::NAN);
    v
}

/// The vertices and triangles to draw. Values on nodes share their vertices
/// (the colour blends across triangles); values on faces get three vertices
/// of their own per triangle (one colour each).
pub fn draw_mesh(m: &MeshData) -> CurvMesh {
    let texel = |i: usize| [(i % ROW) as f32, (i / ROW) as f32];
    let ok = |t: &[u32; 3]| t.iter().all(|&n| valid(m.lon[n as usize], m.lat[n as usize]));
    let at = |n: u32| [m.lon[n as usize], m.lat[n as usize]];
    match m.location {
        MeshLocation::Node => CurvMesh {
            lonlat: (0..m.lon.len() as u32).map(at).collect(),
            texel: (0..m.lon.len()).map(texel).collect(),
            tris: m.tris.iter().filter(|t| ok(t)).copied().collect(),
        },
        MeshLocation::Face => {
            let mut out = CurvMesh { lonlat: Vec::new(), texel: Vec::new(), tris: Vec::new() };
            for (t, &f) in m.tris.iter().zip(&m.tri_face).filter(|(t, _)| ok(t)) {
                let k = out.lonlat.len() as u32;
                out.lonlat.extend(t.map(at));
                out.texel.extend([texel(f as usize); 3]);
                out.tris.push([k, k + 1, k + 2]);
            }
            out
        }
    }
}

/// The outlines of the mesh's faces.
pub struct MeshEdges {
    /// LineList endpoints in world units, each edge once.
    pub segments: Vec<[f32; 2]>,
    /// Median length of an edge, in world units.
    pub typical: f32,
}

/// Projects the edges of `m`. The cuts that make triangles of a polygon are
/// not edges; an edge with an end that does not project is left out, and one
/// across the seam is kept whole (see `render::lines::project_polylines`).
pub fn edges(proj: Projection, m: &MeshData) -> MeshEdges {
    use std::f64::consts::{PI, TAU};
    // (edge, face) of every side of every triangle. Sorted, the two sides of
    // a cut are neighbours: the same edge twice in one face.
    let mut sides: Vec<(u32, u32, u32)> = Vec::with_capacity(m.tris.len() * 3);
    for (t, &f) in m.tris.iter().zip(&m.tri_face) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            sides.push((a.min(b), a.max(b), f));
        }
    }
    sides.sort_unstable();
    let mut segments = Vec::new();
    let mut lengths = Vec::new();
    for edge in sides.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
        if !edge.chunk_by(|x, y| x.2 == y.2).any(|same_face| same_face.len() == 1) {
            continue;
        }
        let place = |n: u32| {
            let (lon, lat) = (m.lon[n as usize], m.lat[n as usize]);
            if valid(lon, lat) { proj.forward(lon, lat) } else { None }
        };
        let (Some(a), Some(mut b)) = (place(edge[0].0), place(edge[0].1)) else { continue };
        if proj.wraps_x() {
            let d = b[0] - a[0];
            if d > PI {
                b[0] -= TAU;
            } else if d < -PI {
                b[0] += TAU;
            }
        }
        segments.push([a[0] as f32, a[1] as f32]);
        segments.push([b[0] as f32, b[1] as f32]);
        lengths.push((b[0] - a[0]).hypot(b[1] - a[1]) as f32);
    }
    let typical = match lengths.len() {
        0 => 0.0,
        n => *lengths.select_nth_unstable_by(n / 2, f32::total_cmp).1,
    };
    MeshEdges { segments, typical }
}

/// Longitude difference wrapped into [-180, 180).
fn wrap180(d: f64) -> f64 {
    (d + 180.0).rem_euclid(360.0) - 180.0
}

/// Finds the node or face under a point: a grid of buckets over lon/lat,
/// each listing the triangles whose bounding box touches it.
#[derive(Debug, Clone)]
pub struct TriIndex {
    mesh: Arc<MeshData>,
    /// Bounding box origin; triangles across the date line reach past 180.
    lon0: f64,
    lat0: f64,
    lon_step: f64,
    lat_step: f64,
    /// Buckets per axis.
    nb: usize,
    /// Bucket `b` lists `tris[start[b]..start[b + 1]]`.
    start: Vec<u32>,
    tris: Vec<u32>,
}

/// The corners of triangle `t` with longitudes continuous from its first
/// corner's, which is in [-180, 180); `None` if one has no place.
fn corners(m: &MeshData, t: usize) -> Option<[[f64; 2]; 3]> {
    let p = m.tris[t].map(|n| [m.lon[n as usize], m.lat[n as usize]]);
    if !p.iter().all(|p| valid(p[0], p[1])) {
        return None;
    }
    let lo = wrap180(p[0][0]);
    Some(p.map(|[x, y]| [lo + wrap180(x - lo), y]))
}

fn bounds(c: &[[f64; 2]; 3]) -> [f64; 4] {
    let of = |k: usize| (c[0][k].min(c[1][k]).min(c[2][k]), c[0][k].max(c[1][k]).max(c[2][k]));
    let ((w, e), (s, n)) = (of(0), of(1));
    [w, e, s, n]
}

impl TriIndex {
    /// `None` when no triangle has a place on the globe.
    pub fn new(mesh: Arc<MeshData>) -> Option<TriIndex> {
        let boxes: Vec<Option<[f64; 4]>> = (0..mesh.tris.len()).map(|t| corners(&mesh, t).map(|c| bounds(&c))).collect();
        let all = boxes
            .iter()
            .flatten()
            .copied()
            .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].max(b[3])])?;
        let mut nb = ((mesh.tris.len() as f64).sqrt() as usize).clamp(1, 2048);
        let mut ix = TriIndex {
            mesh: mesh.clone(),
            lon0: all[0],
            lat0: all[2],
            lon_step: 1.0,
            lat_step: 1.0,
            nb,
            start: Vec::new(),
            tris: Vec::new(),
        };
        // Coarser buckets until the lists fit (big triangles touch many).
        loop {
            ix.nb = nb;
            ix.lon_step = ((all[1] - all[0]) / nb as f64).max(1e-9);
            ix.lat_step = ((all[3] - all[2]) / nb as f64).max(1e-9);
            let total: usize = boxes
                .iter()
                .flatten()
                .map(|b| {
                    let [x0, x1, y0, y1] = ix.span(b);
                    (x1 - x0 + 1) * (y1 - y0 + 1)
                })
                .sum();
            if total <= MAX_ENTRIES || nb == 1 {
                break;
            }
            nb = (nb / 2).max(1);
        }
        let mut start = vec![0u32; nb * nb + 1];
        let each = |ix: &TriIndex, f: &mut dyn FnMut(usize, u32)| {
            for (t, b) in boxes.iter().enumerate().filter_map(|(t, b)| Some((t, b.as_ref()?))) {
                let [x0, x1, y0, y1] = ix.span(b);
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        f(y * nb + x, t as u32);
                    }
                }
            }
        };
        each(&ix, &mut |b, _| start[b + 1] += 1);
        for b in 0..nb * nb {
            start[b + 1] += start[b];
        }
        let mut fill = start.clone();
        let mut tris = vec![0u32; start[nb * nb] as usize];
        each(&ix, &mut |b, t| {
            tris[fill[b] as usize] = t;
            fill[b] += 1;
        });
        ix.start = start;
        ix.tris = tris;
        Some(ix)
    }

    fn bucket(&self, v: f64, origin: f64, step: f64) -> usize {
        (((v - origin) / step) as usize).min(self.nb - 1)
    }

    /// First and last bucket column, then row, of a bounding box.
    fn span(&self, b: &[f64; 4]) -> [usize; 4] {
        [
            self.bucket(b[0], self.lon0, self.lon_step),
            self.bucket(b[1], self.lon0, self.lon_step),
            self.bucket(b[2], self.lat0, self.lat_step),
            self.bucket(b[3], self.lat0, self.lat_step),
        ]
    }

    /// Index of the value drawn at (`lon`, `lat`): the face there, or the
    /// nearest node of the triangle there; `None` off the mesh.
    pub fn find(&self, lon: f64, lat: f64) -> Option<usize> {
        let (w, s) = (self.lon_step * self.nb as f64, self.lat_step * self.nb as f64);
        if lat < self.lat0 || lat > self.lat0 + s {
            return None;
        }
        let lo = wrap180(lon);
        for x in [lo, lo + 360.0, lo - 360.0] {
            if x < self.lon0 || x > self.lon0 + w {
                continue;
            }
            let b = self.bucket(lat, self.lat0, self.lat_step) * self.nb + self.bucket(x, self.lon0, self.lon_step);
            for &t in &self.tris[self.start[b] as usize..self.start[b + 1] as usize] {
                let Some(c) = corners(&self.mesh, t as usize) else { continue };
                if !inside(&c, [x, lat]) {
                    continue;
                }
                if self.mesh.location == MeshLocation::Face {
                    return Some(self.mesh.tri_face[t as usize] as usize);
                }
                let k = lat.to_radians().cos();
                let d = |p: [f64; 2]| ((p[0] - x) * k).powi(2) + (p[1] - lat).powi(2);
                let near = (0..3).min_by(|&a, &b| d(c[a]).total_cmp(&d(c[b])))?;
                return Some(self.mesh.tris[t as usize][near] as usize);
            }
        }
        None
    }

    /// Up to about `n * n` node positions (lon in [-180, 180)), and the
    /// extreme ones, for fitting a camera.
    pub fn sample_lonlat(&self, n: usize) -> Vec<(f64, f64)> {
        let m = &self.mesh;
        let used = m.tris.iter().flatten().map(|&i| (m.lon[i as usize], m.lat[i as usize]));
        let ok = || used.clone().filter(|p| valid(p.0, p.1)).map(|(lo, la)| (wrap180(lo), la));
        let step = (m.tris.len() * 3).div_ceil((n * n).max(1)).max(1);
        let mut out: Vec<(f64, f64)> = ok().step_by(step).collect();
        out.extend(ok().min_by(|a, b| a.0.total_cmp(&b.0)));
        out.extend(ok().max_by(|a, b| a.0.total_cmp(&b.0)));
        out.extend(ok().min_by(|a, b| a.1.total_cmp(&b.1)));
        out.extend(ok().max_by(|a, b| a.1.total_cmp(&b.1)));
        out
    }
}

/// Whether `p` is in triangle `c` (its edges included), whichever way round.
fn inside(c: &[[f64; 2]; 3], p: [f64; 2]) -> bool {
    let side = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let s = [side(c[0], c[1]), side(c[1], c[2]), side(c[2], c[0])];
    s.iter().all(|&v| v >= 0.0) || s.iter().all(|&v| v <= 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two triangles of a unit square at (`lon0`, 50), and one far node
    /// without a place.
    fn mesh(lon0: f64, location: MeshLocation) -> Arc<MeshData> {
        Arc::new(MeshData {
            lon: vec![lon0, lon0 + 1.0, lon0 + 1.0, lon0, f64::NAN],
            lat: vec![50.0, 50.0, 51.0, 51.0, 50.5],
            tris: vec![[0, 1, 2], [0, 2, 3], [0, 1, 4]],
            tri_face: vec![0, 1, 2],
            location,
        })
    }

    #[test]
    fn finds_nodes_and_faces() {
        let n = TriIndex::new(mesh(2.0, MeshLocation::Node)).unwrap();
        assert_eq!(n.find(2.1, 50.05), Some(0));
        assert_eq!(n.find(2.9, 50.1), Some(1));
        assert_eq!(n.find(2.9, 50.95), Some(2));
        assert_eq!(n.find(2.1, 50.9), Some(3));
        let f = TriIndex::new(mesh(2.0, MeshLocation::Face)).unwrap();
        assert_eq!((f.find(2.9, 50.1), f.find(2.1, 50.9)), (Some(0), Some(1)));
        for (lon, lat) in [(1.9, 50.5), (3.1, 50.5), (2.5, 49.9), (2.5, 51.1), (f64::NAN, 50.5)] {
            assert_eq!(n.find(lon, lat), None, "{lon} {lat}");
        }
    }

    #[test]
    fn finds_across_the_date_line() {
        // 0..360 longitudes, with corners either side of 180.
        let n = TriIndex::new(mesh(179.5, MeshLocation::Node)).unwrap();
        assert_eq!(n.find(179.6, 50.05), Some(0));
        assert_eq!(n.find(-179.6, 50.1), Some(1));
        assert_eq!(n.find(180.4, 50.9), Some(2));
        assert_eq!(n.find(0.0, 50.5), None);
    }

    #[test]
    fn many_triangles_agree_with_a_full_search() {
        // A 30 x 30 lattice, jittered.
        let n = 30usize;
        let j = |i: usize| ((i * 7919) % 100) as f64 / 400.0;
        let (mut lon, mut lat, mut tris) = (vec![], vec![], vec![]);
        for y in 0..n {
            for x in 0..n {
                lon.push(x as f64 * 0.5 + j(y * n + x));
                lat.push(40.0 + y as f64 * 0.5 + j(x * n + y));
            }
        }
        for y in 0..n as u32 - 1 {
            for x in 0..n as u32 - 1 {
                let a = y * n as u32 + x;
                tris.push([a, a + 1, a + n as u32]);
                tris.push([a + 1, a + n as u32 + 1, a + n as u32]);
            }
        }
        let tri_face = (0..tris.len() as u32).collect();
        let m = Arc::new(MeshData { lon, lat, tris, tri_face, location: MeshLocation::Face });
        let ix = TriIndex::new(m.clone()).unwrap();
        for k in 0..2000 {
            let p = [(k % 47) as f64 * 0.33 - 0.4, 39.7 + (k % 53) as f64 * 0.29];
            let hits: Vec<usize> = (0..m.tris.len()).filter(|&t| inside(&corners(&m, t).unwrap(), p)).collect();
            match ix.find(p[0], p[1]) {
                Some(t) => assert!(hits.contains(&t), "{p:?}: {t} not in {hits:?}"),
                None => assert!(hits.is_empty(), "{p:?}: missed {hits:?}"),
            }
        }
    }

    #[test]
    fn draws_shared_nodes_or_own_faces() {
        let n = draw_mesh(&mesh(2.0, MeshLocation::Node));
        assert_eq!((n.lonlat.len(), n.tris.len()), (5, 2), "the triangle without a place is not drawn");
        assert_eq!(n.texel[3], [3.0, 0.0]);
        let f = draw_mesh(&mesh(2.0, MeshLocation::Face));
        assert_eq!((f.lonlat.len(), f.tris.clone()), (6, vec![[0, 1, 2], [3, 4, 5]]));
        assert_eq!(f.texel[3..], [[1.0, 0.0]; 3]);
    }

    /// The edges as node pairs, read back from their (equirectangular) ends.
    fn edge_nodes(m: &MeshData) -> Vec<(usize, usize)> {
        let node = |p: &[f32; 2]| {
            let near = |i: &usize| {
                let w = Projection::Equirectangular.forward(m.lon[*i], m.lat[*i]);
                w.is_some_and(|w| (w[0] as f32 - p[0]).abs() < 1e-6 && (w[1] as f32 - p[1]).abs() < 1e-6)
            };
            (0..m.lon.len()).find(near).unwrap()
        };
        edges(Projection::Equirectangular, m).segments.chunks(2).map(|s| (node(&s[0]), node(&s[1]))).collect()
    }

    #[test]
    fn edges_once_each_without_the_cuts() {
        // Two triangles: the side they share is an edge, drawn once. The
        // third triangle's node without a place drops its two sides.
        assert_eq!(edge_nodes(&mesh(2.0, MeshLocation::Node)), [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)]);
        // The same two triangles as one quadrilateral: the cut is not an edge.
        let mut quad = (*mesh(2.0, MeshLocation::Node)).clone();
        quad.tri_face = vec![0, 0, 1];
        assert_eq!(edge_nodes(&quad), [(0, 1), (0, 3), (1, 2), (2, 3)]);
        // A cut that is also the side of another face is an edge of that face.
        quad.tris.push([0, 2, 1]);
        quad.tri_face.push(7);
        assert!(edge_nodes(&quad).contains(&(0, 2)));
    }

    #[test]
    fn edges_across_the_date_line_stay_short() {
        let e = edges(Projection::Equirectangular, &mesh(179.5, MeshLocation::Node));
        assert!((e.typical - 1f32.to_radians()).abs() < 1e-4, "{}", e.typical);
        assert!(e.segments.chunks(2).all(|s| (s[0][0] - s[1][0]).abs() < 0.02), "{:?}", e.segments);
        let none = MeshData { lon: vec![], lat: vec![], tris: vec![], tri_face: vec![], location: MeshLocation::Node };
        assert!(edges(Projection::Mercator, &none).segments.is_empty());
    }

    #[test]
    fn texture_layout() {
        assert_eq!(texture_shape(5), [1, 5]);
        assert_eq!(texture_shape(2048), [1, 2048]);
        assert_eq!(texture_shape(2049), [2, 2048]);
        assert_eq!(texture_shape(MAX_VALUES), [2048, 2048]);
        let p = padded(&vec![1.0; 2049]);
        assert_eq!(p.len(), 4096);
        assert!(p[2048] == 1.0 && p[2049].is_nan());
    }

    #[test]
    fn unplaced_mesh_has_no_index() {
        let mut m = (*mesh(2.0, MeshLocation::Node)).clone();
        m.lat.fill(f64::NAN);
        assert!(TriIndex::new(Arc::new(m)).is_none());
    }
}
