//! Articulated rigid-body model definitions and validated builder.

mod builder;
mod defs;
mod enums;
mod physics_model;
mod validate_extras;
mod validate_tree;

pub use builder::PhysicsModelBuilder;
pub use defs::{ActuatorDef, BodyDef, GeomDef, JointDef, SensorDef, SiteDef, TendonDef};
pub use enums::{ActuatorKind, GeomShape, Integrator, JointKind, SolImp, SolRef};
pub use physics_model::PhysicsModel;
