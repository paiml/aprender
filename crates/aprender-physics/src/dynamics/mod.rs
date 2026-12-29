//! Featherstone articulated-body dynamics (FK, CRBA, RNE, ABA) and time integration.

mod joint_eval;
mod kinematics;

pub(crate) use kinematics::compute_body_dof_axes;
pub use kinematics::forward_kinematics;
