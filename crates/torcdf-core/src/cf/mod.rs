//! CF-convention interpretation of variable attributes.

mod coords;
mod packing;
pub mod proj;
mod time;
mod ugrid;

pub use coords::{Axes, Geo, detect_axes, detect_geo, wrap_lon};
pub use packing::Unpack;
pub use time::{Calendar, CfDateTime, MAX_TICKS, TICK_STEPS, TickStep, TimeUnits};
pub use ugrid::{MeshData, MeshLocation, MeshRef, detect_mesh};
