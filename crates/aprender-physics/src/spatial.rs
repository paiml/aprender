//! 3D Euclidean and 6D Featherstone spatial algebra primitives.

use std::f64::consts::PI;

use crate::error::{check_finite, check_finite_slice, PhysicsError, PhysicsResult};

/// 3D vector in double precision.
pub type Vec3 = [f64; 3];

/// 3x3 row-major matrix in double precision.
pub type Mat3 = [[f64; 3]; 3];

/// Add two 3D vectors.
pub fn v3_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Subtract `b` from `a`.
pub fn v3_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Scale a 3D vector by scalar `s`.
pub fn v3_scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Dot product of two 3D vectors.
pub fn v3_dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product `a x b`.
pub fn v3_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Euclidean norm of a 3D vector.
pub fn v3_norm(a: Vec3) -> f64 {
    v3_dot(a, a).sqrt()
}

/// Normalize a 3D vector to unit length.
pub fn v3_normalize(a: Vec3) -> PhysicsResult<Vec3> {
    check_finite_slice(&a, "vec3")?;
    let n = v3_norm(a);
    if !n.is_finite() || n <= 1e-15 {
        return Err(PhysicsError::InvalidConfig(
            "cannot normalize zero-length vector".to_string(),
        ));
    }
    Ok(v3_scale(a, 1.0 / n))
}

/// 3x3 identity matrix.
pub fn m3_identity() -> Mat3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// Multiply two 3x3 matrices `a * b`.
pub fn m3_mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

/// Transpose a 3x3 matrix.
pub fn m3_transpose(a: Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// Multiply a 3x3 matrix by a 3D vector `a * v`.
pub fn m3_mul_vec(a: Mat3, v: Vec3) -> Vec3 {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Skew-symmetric cross-product matrix `[v]_x` such that `[v]_x u = v x u`.
pub fn m3_skew(v: Vec3) -> Mat3 {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

/// Element-wise addition of two 3x3 matrices.
pub(crate) fn m3_add(a: Mat3, b: Mat3) -> Mat3 {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1], a[0][2] + b[0][2]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1], a[1][2] + b[1][2]],
        [a[2][0] + b[2][0], a[2][1] + b[2][1], a[2][2] + b[2][2]],
    ]
}

/// Scale a 3x3 matrix by scalar `s`.
pub(crate) fn m3_scale(a: Mat3, s: f64) -> Mat3 {
    [
        [a[0][0] * s, a[0][1] * s, a[0][2] * s],
        [a[1][0] * s, a[1][1] * s, a[1][2] * s],
        [a[2][0] * s, a[2][1] * s, a[2][2] * s],
    ]
}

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

    /// Normalize the quaternion to unit length.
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

    /// Compose `self` (A <- B) with `child` (B <- C) to yield (A <- C).
    pub fn compose(&self, child: &Self) -> Self {
        Self {
            pos: v3_add(self.pos, self.quat.rotate_vec(child.pos)),
            quat: self.quat.mul(&child.quat),
        }
    }

    /// Compute the inverse rigid transform (B <- A).
    pub fn inverse(&self) -> Self {
        let q_inv = self.quat.conjugate();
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

/// 6x6 spatial inertia or articulated-body inertia matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialMat {
    /// Row-major 6x6 entries.
    pub data: [[f64; 6]; 6],
}

impl Default for SpatialMat {
    fn default() -> Self {
        Self::ZERO
    }
}

impl SpatialMat {
    /// Zero 6x6 spatial matrix.
    pub const ZERO: Self = Self {
        data: [[0.0; 6]; 6],
    };

    /// Multiply this 6x6 matrix by a spatial vector.
    pub fn mul_vec(&self, v: SpatialVec) -> SpatialVec {
        let a = v.to_array();
        let mut out = [0.0; 6];
        for i in 0..6 {
            let row = self.data[i];
            out[i] = row[0] * a[0]
                + row[1] * a[1]
                + row[2] * a[2]
                + row[3] * a[3]
                + row[4] * a[4]
                + row[5] * a[5];
        }
        SpatialVec::from_array(out)
    }

    /// Add two 6x6 spatial matrices.
    pub fn add(&self, rhs: &Self) -> Self {
        let mut data = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                data[i][j] = self.data[i][j] + rhs.data[i][j];
            }
        }
        Self { data }
    }

    /// Subtract `rhs` from `self`.
    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        let mut data = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                data[i][j] = self.data[i][j] - rhs.data[i][j];
            }
        }
        Self { data }
    }

    /// Transform a spatial inertia matrix from child frame B to parent frame A: `X_AB^* I_B X_BA`.
    pub(crate) fn transform_inertia(xform: &Xform, i_b: &Self) -> Self {
        let mut data = [[0.0; 6]; 6];
        for col in 0..6 {
            let mut e = [0.0; 6];
            e[col] = 1.0;
            let v_a = SpatialVec::from_array(e);
            let v_b = xform.inv_transform_motion(v_a);
            let f_b = i_b.mul_vec(v_b);
            let f_a = xform.transform_force(f_b).to_array();
            for row in 0..6 {
                data[row][col] = f_a[row];
            }
        }
        Self { data }
    }
}

/// Rigid-body mass, center of mass, and rotational inertia tensor about COM (in body frame).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialInertia {
    /// Total mass in kg.
    pub mass: f64,
    /// Center of mass offset in body frame.
    pub com: Vec3,
    /// 3x3 rotational inertia tensor about `com`, expressed in body frame.
    pub inertia: Mat3,
}

impl Default for SpatialInertia {
    fn default() -> Self {
        Self::ZERO
    }
}

impl SpatialInertia {
    /// Zero inertia (used for massless/world bodies).
    pub const ZERO: Self = Self {
        mass: 0.0,
        com: [0.0; 3],
        inertia: [[0.0; 3]; 3],
    };

    /// Construct and validate a `SpatialInertia`.
    pub fn new(mass: f64, com: Vec3, inertia: Mat3) -> PhysicsResult<Self> {
        check_finite(mass, "mass")?;
        if mass < 0.0 {
            return Err(PhysicsError::InvalidConfig(
                "mass must be non-negative".to_string(),
            ));
        }
        check_finite_slice(&com, "com")?;
        for row in &inertia {
            check_finite_slice(row, "inertia")?;
        }
        Ok(Self { mass, com, inertia })
    }

    /// Solid uniform sphere of given `mass` and `radius` centered at the body origin.
    pub fn from_sphere(mass: f64, radius: f64) -> PhysicsResult<Self> {
        check_finite(mass, "mass")?;
        check_finite(radius, "radius")?;
        if mass < 0.0 || radius <= 0.0 {
            return Err(PhysicsError::InvalidConfig(
                "sphere requires mass >= 0 and radius > 0".to_string(),
            ));
        }
        let i = 0.4 * mass * radius * radius;
        Ok(Self {
            mass,
            com: [0.0; 3],
            inertia: [[i, 0.0, 0.0], [0.0, i, 0.0], [0.0, 0.0, i]],
        })
    }

    /// Solid uniform box of given `mass` and `half_extents` centered at the body origin.
    pub fn from_box(mass: f64, half_extents: Vec3) -> PhysicsResult<Self> {
        check_finite(mass, "mass")?;
        check_finite_slice(&half_extents, "half_extents")?;
        if mass < 0.0 || half_extents[0] <= 0.0 || half_extents[1] <= 0.0 || half_extents[2] <= 0.0
        {
            return Err(PhysicsError::InvalidConfig(
                "box requires mass >= 0 and positive half_extents".to_string(),
            ));
        }
        let hx2 = half_extents[0] * half_extents[0];
        let hy2 = half_extents[1] * half_extents[1];
        let hz2 = half_extents[2] * half_extents[2];
        let factor = mass / 3.0;
        Ok(Self {
            mass,
            com: [0.0; 3],
            inertia: [
                [factor * (hy2 + hz2), 0.0, 0.0],
                [0.0, factor * (hx2 + hz2), 0.0],
                [0.0, 0.0, factor * (hx2 + hy2)],
            ],
        })
    }

    /// Solid uniform Z-aligned capsule of given `mass`, `radius`, and `half_length`.
    pub fn from_capsule(mass: f64, radius: f64, half_length: f64) -> PhysicsResult<Self> {
        check_finite(mass, "mass")?;
        check_finite(radius, "radius")?;
        check_finite(half_length, "half_length")?;
        if mass < 0.0 || radius <= 0.0 || half_length < 0.0 {
            return Err(PhysicsError::InvalidConfig(
                "capsule requires mass >= 0, radius > 0, half_length >= 0".to_string(),
            ));
        }
        let r2 = radius * radius;
        let h = half_length;
        let v_cyl = PI * r2 * (2.0 * h);
        let v_sph = (4.0 / 3.0) * PI * r2 * radius;
        let v_tot = v_cyl + v_sph;
        let m_cyl = mass * (v_cyl / v_tot);
        let m_sph = mass * (v_sph / v_tot);

        let i_zz = 0.5 * m_cyl * r2 + 0.4 * m_sph * r2;
        let i_xx = m_cyl * (0.25 * r2 + (1.0 / 3.0) * h * h)
            + m_sph * (0.4 * r2 + h * h + 0.75 * h * radius);
        Ok(Self {
            mass,
            com: [0.0; 3],
            inertia: [[i_xx, 0.0, 0.0], [0.0, i_xx, 0.0], [0.0, 0.0, i_zz]],
        })
    }

    /// Solid uniform Z-aligned cylinder of given `mass`, `radius`, and `half_length`.
    pub fn from_cylinder(mass: f64, radius: f64, half_length: f64) -> PhysicsResult<Self> {
        check_finite(mass, "mass")?;
        check_finite(radius, "radius")?;
        check_finite(half_length, "half_length")?;
        if mass < 0.0 || radius <= 0.0 || half_length <= 0.0 {
            return Err(PhysicsError::InvalidConfig(
                "cylinder requires mass >= 0, radius > 0, half_length > 0".to_string(),
            ));
        }
        let r2 = radius * radius;
        let h2 = half_length * half_length;
        let i_zz = 0.5 * mass * r2;
        let i_xx = mass * (0.25 * r2 + (1.0 / 3.0) * h2);
        Ok(Self {
            mass,
            com: [0.0; 3],
            inertia: [[i_xx, 0.0, 0.0], [0.0, i_xx, 0.0], [0.0, 0.0, i_zz]],
        })
    }

    /// Convert to a 6x6 Featherstone spatial inertia matrix about the body origin.
    pub fn to_spatial_mat(&self) -> SpatialMat {
        let cx = m3_skew(self.com);
        let cx_t = m3_transpose(cx);
        let parallel = m3_scale(m3_mul(cx, cx_t), self.mass);
        let i_origin = m3_add(self.inertia, parallel);
        let m_cx = m3_scale(cx, self.mass);
        let m_cx_t = m3_scale(cx_t, self.mass);

        let mut data = [[0.0; 6]; 6];
        for r in 0..3 {
            for c in 0..3 {
                data[r][c] = i_origin[r][c];
                data[r][c + 3] = m_cx[r][c];
                data[r + 3][c] = m_cx_t[r][c];
            }
            data[r + 3][r + 3] = self.mass;
        }
        SpatialMat { data }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quat_rotate_matches_mat3() {
        let q = Quat::from_axis_angle([1.0, 2.0, -0.5], 1.23).expect("valid quat");
        let v = [0.7, -1.4, 2.1];
        let r1 = q.rotate_vec(v);
        let r2 = m3_mul_vec(q.to_mat3(), v);
        for i in 0..3 {
            assert!((r1[i] - r2[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn xform_power_invariance() {
        let x = Xform {
            pos: [0.4, -0.7, 1.2],
            quat: Quat::from_axis_angle([0.0, 1.0, 1.0], 0.85).expect("valid quat"),
        };
        let v_b = SpatialVec {
            ang: [0.3, -0.5, 1.1],
            lin: [-0.2, 0.8, 0.4],
        };
        let f_b = SpatialVec {
            ang: [1.5, -0.4, 0.9],
            lin: [2.0, 1.0, -3.0],
        };
        let v_a = x.transform_motion(v_b);
        let f_a = x.transform_force(f_b);
        assert!((v_a.dot(f_a) - v_b.dot(f_b)).abs() < 1e-12);

        let v_b_rt = x.inv_transform_motion(v_a);
        let f_b_rt = x.inv_transform_force(f_a);
        for i in 0..3 {
            assert!((v_b_rt.ang[i] - v_b.ang[i]).abs() < 1e-12);
            assert!((v_b_rt.lin[i] - v_b.lin[i]).abs() < 1e-12);
            assert!((f_b_rt.ang[i] - f_b.ang[i]).abs() < 1e-12);
            assert!((f_b_rt.lin[i] - f_b.lin[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn spatial_cross_duality() {
        let v1 = SpatialVec {
            ang: [0.2, -0.6, 0.9],
            lin: [1.1, 0.4, -0.7],
        };
        let v2 = SpatialVec {
            ang: [-0.5, 0.3, 0.8],
            lin: [0.2, -1.2, 0.5],
        };
        let f = SpatialVec {
            ang: [0.9, 1.3, -0.4],
            lin: [-0.8, 0.7, 2.2],
        };
        let lhs = v1.cross_force(f).dot(v2);
        let rhs = -f.dot(v1.cross_motion(v2));
        assert!((lhs - rhs).abs() < 1e-12);
    }

    #[test]
    fn capsule_zero_length_matches_sphere() {
        let s = SpatialInertia::from_sphere(2.5, 0.3).expect("sphere");
        let c = SpatialInertia::from_capsule(2.5, 0.3, 0.0).expect("capsule");
        for i in 0..3 {
            for j in 0..3 {
                assert!((s.inertia[i][j] - c.inertia[i][j]).abs() < 1e-12);
            }
        }
    }
}
