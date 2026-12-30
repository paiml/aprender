//! Pure-Rust articulated rigid-body physics engine.
//!
//! Provides Featherstone spatial algebra and dynamics (`FK`, `CRBA`, `RNE`, `ABA`)
//! with symplectic Euler and Lie-group RK4 time integration.

pub mod dynamics;
pub mod error;
pub mod model;
pub mod spatial;
pub mod state;

pub use dynamics::{
    aba, cholesky_factor, cholesky_solve, compute_actuator_forces, crba, forward_kinematics, rne,
    step, total_energy,
};
pub use error::{PhysicsError, PhysicsResult};
pub use model::{
    ActuatorDef, ActuatorKind, BodyDef, GeomDef, GeomShape, Integrator, JointDef, JointKind,
    PhysicsModel, PhysicsModelBuilder, SensorDef, SiteDef, SolImp, SolRef, TendonDef,
};
pub use spatial::{Mat3, Quat, SpatialInertia, SpatialMat, SpatialVec, Vec3, Xform};
pub use state::{Contact, PhysicsState};
