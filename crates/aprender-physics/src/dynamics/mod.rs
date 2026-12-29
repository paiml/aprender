//! Featherstone articulated-body dynamics (FK, CRBA, RNE, ABA) and time integration.

mod crba;
mod joint_eval;
mod kinematics;

pub use crba::{cholesky_factor, cholesky_solve, crba};
pub(crate) use kinematics::compute_body_dof_axes;
pub use kinematics::forward_kinematics;
