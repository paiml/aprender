//! Unit quaternion algebra for 3D rotations.

use crate::error::{check_finite, check_finite_slice, PhysicsError, PhysicsResult};

use super::vec_mat::{v3_add, v3_cross, v3_norm, v3_normalize, v3_scale, Mat3, Vec3};

/// Unit quaternion `(w, x, y, z)` representing a 3D rotation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    /// Scalar part.
    pub w: f64,
    /// Vector X component.
    pub x: f64,
    /// Vector Y component.
    pub y: f64,
    /// Vector Z component.
    pub z: f64,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    /// Identity rotation quaternion.
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// Construct a quaternion from `(w, x, y, z)` components.
    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    /// Construct a unit quaternion from an axis and rotation angle in radians.
    pub fn from_axis_angle(axis: Vec3, angle: f64) -> PhysicsResult<Self> {
        check_finite(angle, "angle")?;
        let u = v3_normalize(axis)?;
        let half = 0.5 * angle;
        let s = half.sin();
        let c = half.cos();
        Ok(Self {
            w: c,
            x: u[0] * s,
            y: u[1] * s,
            z: u[2] * s,
        })
    }

    /// Normalize the quaternion to unit length, rejecting non-finite or zero-norm inputs.
    pub fn normalize(&self) -> PhysicsResult<Self> {
        check_finite_slice(&[self.w, self.x, self.y, self.z], "quat")?;
        let n = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if !n.is_finite() || n <= 1e-15 {
            return Err(PhysicsError::InvalidConfig(
                "cannot normalize zero-norm quaternion".to_string(),
            ));
        }
        let inv = 1.0 / n;
        Ok(Self {
            w: self.w * inv,
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
        })
    }

    /// Renormalize to unit length when the norm is finite and positive.
    ///
    /// Preserves `NaN`/non-finite inputs rather than silently substituting identity.
    pub fn normalized_unit(&self) -> Self {
        let n = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if n.is_finite() && n > 1e-15 {
            let inv = 1.0 / n;
            Self {
                w: self.w * inv,
                x: self.x * inv,
                y: self.y * inv,
                z: self.z * inv,
            }
        } else {
            *self
        }
    }

    /// Hamilton product `self * rhs`.
    pub fn mul(&self, rhs: &Self) -> Self {
        Self {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        }
    }

    /// Quaternion conjugate (inverse for unit quaternions).
    pub fn conjugate(&self) -> Self {
        Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    /// Rotate a 3D vector by this unit quaternion.
    pub fn rotate_vec(&self, v: Vec3) -> Vec3 {
        let qv = [self.x, self.y, self.z];
        let t = v3_scale(v3_cross(qv, v), 2.0);
        v3_add(v3_add(v, v3_scale(t, self.w)), v3_cross(qv, t))
    }

    /// Convert this unit quaternion to a 3x3 rotation matrix.
    pub fn to_mat3(&self) -> Mat3 {
        let xx = self.x * self.x;
        let yy = self.y * self.y;
        let zz = self.z * self.z;
        let xy = self.x * self.y;
        let xz = self.x * self.z;
        let yz = self.y * self.z;
        let wx = self.w * self.x;
        let wy = self.w * self.y;
        let wz = self.w * self.z;
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ]
    }

    /// Exact exponential-map integration of body-frame angular velocity `omega` over `dt`.
    pub fn integrate_omega(&self, omega: Vec3, dt: f64) -> PhysicsResult<Self> {
        check_finite_slice(&omega, "omega")?;
        check_finite(dt, "dt")?;
        let dtheta = v3_scale(omega, dt);
        let angle = v3_norm(dtheta);
        let dq = if angle > 1e-12 {
            let axis = v3_scale(dtheta, 1.0 / angle);
            let half = 0.5 * angle;
            let s = half.sin();
            Self {
                w: half.cos(),
                x: axis[0] * s,
                y: axis[1] * s,
                z: axis[2] * s,
            }
        } else {
            Self {
                w: 1.0,
                x: 0.5 * dtheta[0],
                y: 0.5 * dtheta[1],
                z: 0.5 * dtheta[2],
            }
        };
        self.mul(&dq).normalize()
    }
}

#[cfg(test)]
#[path = "quat_tests.rs"]
mod tests;
