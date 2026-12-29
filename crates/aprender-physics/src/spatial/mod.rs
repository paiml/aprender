//! 3D Euclidean and 6D Featherstone spatial algebra primitives.

mod inertia;
mod quat;
mod spatial_mat;
mod vec_mat;
mod xform;

pub use inertia::SpatialInertia;
pub use quat::Quat;
pub use spatial_mat::SpatialMat;
pub(crate) use vec_mat::{m3_add, m3_scale};
pub use vec_mat::{
    m3_identity, m3_mul, m3_mul_vec, m3_skew, m3_transpose, v3_add, v3_cross, v3_dot, v3_norm,
    v3_normalize, v3_scale, v3_sub, Mat3, Vec3,
};
pub use xform::{SpatialVec, Xform};
