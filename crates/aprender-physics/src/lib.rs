//! Pure-Rust articulated rigid-body physics engine.
//!
//! Provides Featherstone spatial algebra and dynamics (`FK`, `CRBA`, `RNE`, `ABA`)
//! with symplectic Euler and Lie-group RK4 time integration.

pub mod error;

pub use error::{PhysicsError, PhysicsResult};
