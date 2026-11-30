//! GRIB files (editions 1 and 2) as variables with dimensions.
//!
//! A GRIB file is a list of 2-D fields. Fields of the same parameter, level
//! type, statistic and grid become one variable over valid time (and forecast
//! step, ensemble member, level where there are several). Combinations the
//! file does not hold read as missing. Opening reads the fields' descriptions
//! only; a field is decoded when it is asked for.

mod grid;
mod index;
mod params;
#[cfg(test)]
mod tests;

use crate::fast::pool;
use crate::{Group, SliceRequest};
use grib_reader::{GribFile, GridDefinition, Message};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

/// Decoded fields kept for the next read of the same ones (map detail after
/// the overview, the next hover), in bytes.
const CACHE_BYTES: usize = 256 << 20;
/// Reads of more fields than this bypass the cache: a long series would only
/// push everything else out.
const CACHE_MAX_FIELDS: usize = 8;

/// Where the fields come from.
enum Source {
    /// The whole file, memory-mapped.
    Whole(GribFile),
    /// Message by message: the file holds some that cannot be indexed.
    /// (offset, length, field within the message) per field.
    Each { file: Mutex<File>, fields: Vec<(u64, usize, usize)> },
}

/// Runs `f`, turning a panic of the decoder (on damaged data) into an error.
fn guard<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err("the GRIB data is damaged or unsupported".into()))
}

fn read_at(file: &Mutex<File>, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    let mut f = file.lock().unwrap_or_else(|e| e.into_inner());
    let mut buf = vec![0; len];
    f.seek(SeekFrom::Start(offset)).and_then(|_| f.read_exact(&mut buf)).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn parse(bytes: Vec<u8>) -> Result<GribFile, String> {
    guard(|| GribFile::builder().strict(false).without_limits().from_bytes(bytes).map_err(|e| e.to_string()))
}

impl Source {
    fn decode(&self, field: usize, n: usize) -> Result<Vec<f32>, String> {
        let run = |m: Message| {
            if m.grid_definition().num_points() != n {
                return Err("a field's size differs from its grid's".to_string());
            }
            let mut out = vec![f32::NAN; n];
            m.decode_into(&mut out).map_err(|e| e.to_string())?;
            // Anything else that is not a number is missing as well.
            out.iter_mut().filter(|v| !v.is_finite()).for_each(|v| *v = f32::NAN);
            Ok(out)
        };
        match self {
            Source::Whole(f) => guard(|| run(f.message(field).map_err(|e| e.to_string())?)),
            Source::Each { file, fields } => {
                let (offset, len, k) = *fields.get(field).ok_or("no such field")?;
                let g = parse(read_at(file, offset, len)?)?;
                guard(|| run(g.message(k).map_err(|e| e.to_string())?))
            }
        }
    }
}

/// A variable made of fields.
struct FieldVar {
    /// Lengths of the dimensions before row and column.
    outer: Vec<usize>,
    ny: usize,
    nx: usize,
    /// Field of each combination of `outer` (row-major); None: not in the file.
    fields: Vec<Option<u32>>,
}

/// A coordinate variable.
enum Coord {
    Values(Vec<f64>),
    /// Latitude or longitude of every cell of grid `n`.
    CellLat(usize),
    CellLon(usize),
}

type Cells = OnceLock<Option<(Vec<f64>, Vec<f64>)>>;

#[derive(Default)]
struct Cache {
    /// Least recently used first.
    fields: Vec<(u32, Arc<Vec<f32>>)>,
    bytes: usize,
}

/// An open GRIB file.
pub(crate) struct GribData {
    source: Source,
    vars: HashMap<String, FieldVar>,
    coords: HashMap<String, Coord>,
    grids: Vec<(GridDefinition, Cells)>,
    cache: Mutex<Cache>,
}

/// Whether the file starts like GRIB: the magic within the first bytes (a
/// bulletin header may come before it).
pub(crate) fn looks_like_grib(path: &Path) -> bool {
    let mut head = Vec::new();
    let read = File::open(path).and_then(|f| f.take(512).read_to_end(&mut head));
    read.is_ok()
        && (0..head.len().saturating_sub(7)).any(|i| &head[i..i + 4] == b"GRIB" && matches!(head[i + 7], 1 | 2))
}

/// Finds the messages of a file by their frames: (offset, length).
fn frames(file: &Mutex<File>) -> Result<Vec<(u64, usize)>, String> {
    const WINDOW: usize = 1 << 16;
    let size = {
        let f = file.lock().unwrap_or_else(|e| e.into_inner());
        f.metadata().map_err(|e| e.to_string())?.len()
    };
    let mut out = Vec::new();
    let mut at = 0u64;
    while at + 16 <= size {
        let len = WINDOW.min((size - at) as usize);
        let buf = read_at(file, at, len)?;
        let Some(i) = (0..=len - 16).find(|&i| &buf[i..i + 4] == b"GRIB") else {
            at += (len - 15) as u64;
            continue;
        };
        let h = &buf[i..i + 16];
        let n = match h[7] {
            1 => u64::from(u32::from_be_bytes([0, h[4], h[5], h[6]])),
            2 => u64::from_be_bytes(h[8..16].try_into().unwrap_or_default()),
            _ => 0,
        };
        let start = at + i as u64;
        let whole = n >= 16 && start.checked_add(n).is_some_and(|end| end <= size);
        if whole && read_at(file, start + n - 4, 4)? == b"7777" {
            out.push((start, n as usize));
            at = start + n;
        } else {
            at = start + 4;
        }
    }
    Ok(out)
}

impl GribData {
    /// Opens `path` and describes its contents.
    pub(crate) fn open(path: &Path) -> Result<(GribData, Group), String> {
        let whole =
            guard(|| GribFile::builder().strict(false).without_limits().open(path).map_err(|e| e.to_string()));
        let mut fields = Vec::new();
        let mut left_out = 0usize;
        let mut why = String::new();
        let source = match whole {
            Ok(f) => {
                for (i, m) in f.messages().enumerate() {
                    match index::describe(&m, i as u32) {
                        Ok(d) => fields.push(d),
                        Err(e) => (left_out, why) = (left_out + 1, e),
                    }
                }
                Source::Whole(f)
            }
            // One message the reader cannot index fails the whole file:
            // take the others one by one.
            Err(first) => {
                let file = Mutex::new(File::open(path).map_err(|e| e.to_string())?);
                let mut at = Vec::new();
                why = first;
                for (offset, len) in frames(&file)? {
                    match parse(read_at(&file, offset, len)?) {
                        Ok(g) => {
                            for (k, m) in g.messages().enumerate() {
                                match index::describe(&m, at.len() as u32) {
                                    Ok(d) => {
                                        fields.push(d);
                                        at.push((offset, len, k));
                                    }
                                    Err(e) => (left_out, why) = (left_out + 1, e),
                                }
                            }
                        }
                        Err(e) => (left_out, why) = (left_out + 1, e),
                    }
                }
                Source::Each { file, fields: at }
            }
        };
        if fields.is_empty() {
            return Err(format!("no field of this GRIB file can be read: {why}"));
        }
        let note = (left_out > 0).then(|| {
            let n = if left_out == 1 { "1 field is".into() } else { format!("{left_out} fields are") };
            format!("{n} left out: {why}")
        });
        let built = index::build(fields, note);
        let data = GribData {
            source,
            vars: built.vars,
            coords: built.coords,
            grids: built.grids.into_iter().map(|g| (g, Cells::new())).collect(),
            cache: Mutex::default(),
        };
        Ok((data, built.root))
    }

    fn field(&self, f: u32, n: usize, keep: bool) -> Result<Arc<Vec<f32>>, String> {
        let lock = || self.cache.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut c = lock();
            if let Some(i) = c.fields.iter().position(|(k, _)| *k == f) {
                let hit = c.fields.remove(i);
                let data = hit.1.clone();
                c.fields.push(hit);
                return Ok(data);
            }
        }
        let data = Arc::new(self.source.decode(f as usize, n)?);
        if keep {
            let size = n * std::mem::size_of::<f32>();
            let mut c = lock();
            // A racing read of the same field may have stored it already.
            if size <= CACHE_BYTES && !c.fields.iter().any(|(k, _)| *k == f) {
                c.bytes += size;
                c.fields.push((f, data.clone()));
                while c.bytes > CACHE_BYTES {
                    let (_, old) = c.fields.remove(0);
                    c.bytes -= old.len() * std::mem::size_of::<f32>();
                }
            }
        }
        Ok(data)
    }

    /// Reads the validated request `r`, whose output shape is `shape`.
    pub(crate) fn read(&self, r: &SliceRequest, shape: &[usize]) -> Result<Vec<f32>, String> {
        let Some(v) = self.vars.get(&r.var) else {
            return Ok(self.read_coord(r, shape)?.into_iter().map(|x| x as f32).collect());
        };
        let k = v.outer.len();
        let (outer, inner) = shape.split_at(k);
        let (rows, cols) = (inner[0], inner[1]);
        let total: usize = outer.iter().product();
        let per = rows * cols;
        let mut out = vec![f32::NAN; total * per];
        if per == 0 {
            return Ok(out);
        }
        let keep = total <= CACHE_MAX_FIELDS;
        let one = |(mut i, dst): (usize, &mut [f32])| -> Result<(), String> {
            let mut at = 0;
            let mut step = 1;
            for d in (0..k).rev() {
                at += (r.start[d] + (i % outer[d]) * r.stride[d]) * step;
                i /= outer[d];
                step *= v.outer[d];
            }
            let Some(f) = v.fields[at] else { return Ok(()) };
            let data = self.field(f, v.ny * v.nx, keep)?;
            for (row, line) in dst.chunks_mut(cols).enumerate() {
                let y = r.start[k] + row * r.stride[k];
                for (c, o) in line.iter_mut().enumerate() {
                    *o = data[y * v.nx + r.start[k + 1] + c * r.stride[k + 1]];
                }
            }
            Ok(())
        };
        match pool().filter(|_| total > 1) {
            Some(p) => p.install(|| out.par_chunks_mut(per).enumerate().try_for_each(one))?,
            None => out.chunks_mut(per).enumerate().try_for_each(one)?,
        }
        Ok(out)
    }

    /// [`Self::read`] as `f64`: coordinates keep their full precision.
    pub(crate) fn read_f64(&self, r: &SliceRequest, shape: &[usize]) -> Result<Vec<f64>, String> {
        if self.vars.contains_key(&r.var) {
            return Ok(self.read(r, shape)?.into_iter().map(f64::from).collect());
        }
        self.read_coord(r, shape)
    }

    /// Whether `path` is a coordinate (held as f64) rather than made of fields.
    pub(crate) fn is_coord(&self, path: &str) -> bool {
        self.coords.contains_key(path)
    }

    fn read_coord(&self, r: &SliceRequest, shape: &[usize]) -> Result<Vec<f64>, String> {
        let cells = |g: usize| {
            let (def, cells) = &self.grids[g];
            cells.get_or_init(|| grid::cells(def)).as_ref().ok_or("this grid has no coordinates")
        };
        let (data, nx): (&[f64], usize) = match self.coords.get(&r.var).ok_or("no such variable")? {
            Coord::Values(v) => (v, 1),
            Coord::CellLat(g) => (&cells(*g)?.0, self.grids[*g].0.shape().0),
            Coord::CellLon(g) => (&cells(*g)?.1, self.grids[*g].0.shape().0),
        };
        Ok(match shape {
            [] => vec![data[0]],
            [n] => (0..*n).map(|i| data[r.start[0] + i * r.stride[0]]).collect(),
            [ny, n] => (0..ny * n)
                .map(|i| {
                    let (y, x) = (i / n, i % n);
                    data[(r.start[0] + y * r.stride[0]) * nx + r.start[1] + x * r.stride[1]]
                })
                .collect(),
            _ => return Err("coordinates have at most two dimensions".into()),
        })
    }
}
