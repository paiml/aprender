//! 3D rigid transforms (`Xform`) and 6D Featherstone spatial vectors (`SpatialVec`).

use super::quat::Quat;
use super::vec_mat::{v3_add, v3_cross, v3_dot, v3_scale, v3_sub, Vec3};

/// Rigid-body 3D transform (translation + rotation) mapping child frame to parent frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xform {
    /// Translation of child origin expressed in parent frame.
    pub pos: Vec3,
    /// Rotation from child frame to parent frame.
    pub quat: Quat,
}

impl Default for Xform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Xform {
    /// Identity transform.
    pub const IDENTITY: Self = Self {
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
    };

    /// Compose `self` (A <- B) with `child` (B <- C) to yield (A <- C),
    /// renormalizing the composed quaternion to prevent drift in deep trees.
    pub fn compose(&self, child: &Self) -> Self {
        Self {
            pos: v3_add(self.pos, self.quat.rotate_vec(child.pos)),
            quat: self.quat.mul(&child.quat).normalized_unit(),
        }
    }

    /// Compute the inverse rigid transform (B <- A).
    pub fn inverse(&self) -> Self {
        let q_inv = self.quat.normalized_unit().conjugate();
        Self {
            pos: v3_scale(q_inv.rotate_vec(self.pos), -1.0),
            quat: q_inv,
        }
    }

    /// Transform a point from child frame into parent frame.
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        v3_add(self.pos, self.quat.rotate_vec(p))
    }

    /// Transform a spatial motion vector from child frame B to parent frame A.
    #[cfg(test)]
    pub(crate) fn transform_motion(&self, v: SpatialVec) -> SpatialVec {
        let ang = self.quat.rotate_vec(v.ang);
        let lin = v3_add(self.quat.rotate_vec(v.lin), v3_cross(self.pos, ang));
        SpatialVec { ang, lin }
    }

    /// Transform a spatial motion vector from parent frame A to child frame B.
    pub(crate) fn inv_transform_motion(&self, v: SpatialVec) -> SpatialVec {
        let q_inv = self.quat.conjugate();
        let ang = q_inv.rotate_vec(v.ang);
        let lin = q_inv.rotate_vec(v3_sub(v.lin, v3_cross(self.pos, v.ang)));
        SpatialVec { ang, lin }
    }

    /// Transform a spatial force vector from child frame B to parent frame A.
    pub(crate) fn transform_force(&self, f: SpatialVec) -> SpatialVec {
        let lin = self.quat.rotate_vec(f.lin);
        let ang = v3_add(self.quat.rotate_vec(f.ang), v3_cross(self.pos, lin));
        SpatialVec { ang, lin }
    }

    /// Transform a spatial force vector from parent frame A to child frame B.
    #[cfg(test)]
    pub(crate) fn inv_transform_force(&self, f: SpatialVec) -> SpatialVec {
        let q_inv = self.quat.conjugate();
        let lin = q_inv.rotate_vec(f.lin);
        let ang = q_inv.rotate_vec(v3_sub(f.ang, v3_cross(self.pos, f.lin)));
        SpatialVec { ang, lin }
    }
}

/// 6D Featherstone spatial vector (`[angular; linear]` or `[torque; force]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialVec {
    /// Angular (motion) or torque (force) 3D component.
    pub ang: Vec3,
    /// Linear (motion) or linear force (force) 3D component.
    pub lin: Vec3,
}

impl Default for SpatialVec {
    fn default() -> Self {
        Self::ZERO
    }
}

impl SpatialVec {
    /// Zero spatial vector.
    pub const ZERO: Self = Self {
        ang: [0.0; 3],
        lin: [0.0; 3],
    };

    /// Scale a spatial vector by `s`.
    pub fn scale(self, s: f64) -> Self {
        Self {
            ang: v3_scale(self.ang, s),
            lin: v3_scale(self.lin, s),
        }
    }

    /// Inner product of a motion vector and a force vector (or two 6D vectors).
    pub fn dot(self, rhs: Self) -> f64 {
        v3_dot(self.ang, rhs.ang) + v3_dot(self.lin, rhs.lin)
    }

    /// Spatial motion cross product `self x rhs`.
    pub fn cross_motion(self, rhs: Self) -> Self {
        Self {
            ang: v3_cross(self.ang, rhs.ang),
            lin: v3_add(v3_cross(self.ang, rhs.lin), v3_cross(self.lin, rhs.ang)),
        }
    }

    /// Dual spatial force cross product `self x* rhs`.
    pub fn cross_force(self, rhs: Self) -> Self {
        Self {
            ang: v3_add(v3_cross(self.ang, rhs.ang), v3_cross(self.lin, rhs.lin)),
            lin: v3_cross(self.ang, rhs.lin),
        }
    }

    /// Pack into a 6-element array `[ang[0..3], lin[0..3]]`.
    pub fn to_array(self) -> [f64; 6] {
        [
            self.ang[0],
            self.ang[1],
            self.ang[2],
            self.lin[0],
            self.lin[1],
            self.lin[2],
        ]
    }

    /// Unpack from a 6-element array `[ang[0..3], lin[0..3]]`.
    pub fn from_array(a: [f64; 6]) -> Self {
        Self {
            ang: [a[0], a[1], a[2]],
            lin: [a[3], a[4], a[5]],
        }
    }
}

impl std::ops::Add for SpatialVec {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            ang: v3_add(self.ang, rhs.ang),
            lin: v3_add(self.lin, rhs.lin),
        }
    }
}

impl std::ops::Sub for SpatialVec {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            ang: v3_sub(self.ang, rhs.ang),
            lin: v3_sub(self.lin, rhs.lin),
        }
    }
}

#[cfg(test)]
#[path = "xform_tests.rs"]
mod tests;
