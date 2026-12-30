//! Core kinematic, geometry, actuator, integrator, and solver parameter enums/structs.

use crate::spatial::Vec3;

/// Kinematic joint type connecting a body to its parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JointKind {
    /// 6-DOF floating base (`nq = 7`: xyz + wxyz quat, `nv = 6`: world lin + body ang).
    Free,
    /// 3-DOF spherical joint (`nq = 4`: wxyz quat, `nv = 3`: body ang).
    Ball,
    /// 1-DOF revolute joint about an axis (`nq = 1`, `nv = 1`).
    Hinge,
    /// 1-DOF prismatic joint along an axis (`nq = 1`, `nv = 1`).
    Slide,
}

impl JointKind {
    /// Number of generalized position coordinates (`qpos`).
    pub const fn nq(&self) -> usize {
        match self {
            Self::Free => 7,
            Self::Ball => 4,
            Self::Hinge | Self::Slide => 1,
        }
    }

    /// Number of generalized velocity coordinates (`qvel` / DOFs).
    pub const fn nv(&self) -> usize {
        match self {
            Self::Free => 6,
            Self::Ball => 3,
            Self::Hinge | Self::Slide => 1,
        }
    }
}

/// Analytic collision and visual geometry primitive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeomShape {
    /// Infinite half-space plane with unit outward normal.
    Plane {
        /// Outward unit normal in geom local frame.
        normal: Vec3,
    },
    /// Sphere of given radius.
    Sphere {
        /// Sphere radius in meters.
        radius: f64,
    },
    /// Z-aligned capsule with hemispherical end caps.
    Capsule {
        /// Hemisphere / cylinder radius in meters.
        radius: f64,
        /// Half-length of the cylindrical segment along local Z.
        half_length: f64,
    },
    /// Axis-aligned box in local frame.
    Box {
        /// Half-extents `(hx, hy, hz)` along local X, Y, Z.
        half_extents: Vec3,
    },
    /// Z-aligned solid cylinder.
    Cylinder {
        /// Cylinder radius in meters.
        radius: f64,
        /// Half-length along local Z.
        half_length: f64,
    },
}

/// Actuator control law applied to a joint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActuatorKind {
    /// Direct torque/force motor: `tau = gear * ctrl`.
    Motor,
    /// Proportional position servo: `tau = gear * kp * (ctrl - q)`.
    Position {
        /// Position gain.
        kp: f64,
    },
    /// Proportional velocity servo: `tau = gear * kv * (ctrl - qvel)`.
    Velocity {
        /// Velocity gain.
        kv: f64,
    },
}

/// Time integration scheme for physics stepping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integrator {
    /// Symplectic (semi-implicit) Euler integration.
    SemiImplicitEuler,
    /// Classical 4th-order Runge-Kutta integration with Lie-group SO(3) stepping.
    Rk4,
}

/// MuJoCo-style constraint reference acceleration parameters (`timeconst`, `dampratio`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolRef {
    /// Spring-damper time constant in seconds.
    pub timeconst: f64,
    /// Damping ratio (`1.0` = critically damped).
    pub dampratio: f64,
}

impl Default for SolRef {
    fn default() -> Self {
        Self {
            timeconst: 0.02,
            dampratio: 1.0,
        }
    }
}

/// MuJoCo-style constraint impedance profile (`dmin`, `dmax`, `width`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolImp {
    /// Impedance at zero penetration.
    pub dmin: f64,
    /// Impedance at penetration `>= width`.
    pub dmax: f64,
    /// Transition width in meters.
    pub width: f64,
}

impl Default for SolImp {
    fn default() -> Self {
        Self {
            dmin: 0.9,
            dmax: 0.95,
            width: 0.001,
        }
    }
}

#[cfg(test)]
#[path = "enums_tests.rs"]
mod tests;
