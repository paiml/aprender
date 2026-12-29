//! Pure-Rust articulated rigid-body physics engine.
//!
//! Provides Featherstone spatial algebra and dynamics (`FK`, `CRBA`, `RNE`, `ABA`)
//! with symplectic Euler and Lie-group RK4 time integration.

pub mod error;
pub mod model;
pub mod spatial;

pub use error::{PhysicsError, PhysicsResult};
pub use model::{ActuatorKind, GeomShape, Integrator, JointKind, SolImp, SolRef};
pub use spatial::{Mat3, Quat, SpatialInertia, SpatialMat, SpatialVec, Vec3, Xform};
