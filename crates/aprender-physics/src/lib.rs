//! Pure-Rust articulated rigid-body physics engine.
//!
//! Provides Featherstone spatial algebra and dynamics (`FK`, `CRBA`, `RNE`, `ABA`),
//! analytic collision detection, a MuJoCo-style convex soft-contact PGS solver,
//! and MJCF / URDF XML model loaders.

pub mod collision;
pub mod contact;
pub mod dynamics;
pub mod error;
pub mod mjcf;
pub mod model;
pub mod spatial;
pub mod state;
pub mod urdf;

pub use dynamics::{
    aba, cholesky_factor, cholesky_solve, compute_actuator_forces, crba, forward_kinematics, rne,
    step, total_energy,
};
pub use error::{PhysicsError, PhysicsResult};
pub use mjcf::parse_mjcf;
pub use model::{
    ActuatorDef, ActuatorKind, BodyDef, GeomDef, GeomShape, Integrator, JointDef, JointKind,
    PhysicsModel, PhysicsModelBuilder, SensorDef, SiteDef, SolImp, SolRef, TendonDef,
};
pub use spatial::{Mat3, Quat, SpatialInertia, SpatialMat, SpatialVec, Vec3, Xform};
pub use state::{Contact, PhysicsState};
pub use urdf::parse_urdf;
