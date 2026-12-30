//! Rigid-body spatial inertia (`SpatialInertia`) and primitive inertia constructors.

use std::f64::consts::PI;

use crate::error::{check_finite, check_finite_slice, PhysicsError, PhysicsResult};

use super::spatial_mat::SpatialMat;
use super::vec_mat::{m3_add, m3_mul, m3_scale, m3_skew, m3_transpose, Mat3, Vec3};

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
#[path = "inertia_tests.rs"]
mod tests;
