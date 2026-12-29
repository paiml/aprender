//! Articulated rigid-body model definitions and validated builder.

mod defs;
mod enums;

pub use defs::{ActuatorDef, BodyDef, GeomDef, JointDef, SensorDef, SiteDef, TendonDef};
pub use enums::{ActuatorKind, GeomShape, Integrator, JointKind, SolImp, SolRef};
