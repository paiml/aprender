//! Immutable, validated articulated rigid-body [`PhysicsModel`].

use crate::spatial::Vec3;

use super::defs::{ActuatorDef, BodyDef, GeomDef, JointDef, SensorDef, SiteDef, TendonDef};
use super::enums::Integrator;

/// Immutable, validated articulated rigid-body physics model.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsModel {
    /// Model name.
    pub name: String,
    /// Simulation timestep in seconds.
    pub timestep: f64,
    /// Gravity acceleration vector in world frame.
    pub gravity: Vec3,
    /// Numerical integration scheme.
    pub integrator: Integrator,
    /// Rigid bodies (`bodies[0]` is `"world"`).
    pub bodies: Vec<BodyDef>,
    /// Kinematic joints.
    pub joints: Vec<JointDef>,
    /// Collision and visual geometries.
    pub geoms: Vec<GeomDef>,
    /// Actuators.
    pub actuators: Vec<ActuatorDef>,
    /// Named sites.
    pub sites: Vec<SiteDef>,
    /// Named sensors.
    pub sensors: Vec<SensorDef>,
    /// Fixed tendons.
    pub tendons: Vec<TendonDef>,
    /// Default generalized positions (`len == nq`).
    pub qpos0: Vec<f64>,
    /// Starting index in `qpos` for each joint.
    pub qpos_adr: Vec<usize>,
    /// Starting index in `qvel` / `qacc` for each joint.
    pub dof_adr: Vec<usize>,
    /// Total number of generalized position coordinates.
    pub nq: usize,
    /// Total number of generalized velocity coordinates (DOFs).
    pub nv: usize,
    /// Total number of actuator control inputs.
    pub nu: usize,
}

impl PhysicsModel {
    /// Look up a body index by name.
    pub fn body_id(&self, name: &str) -> Option<usize> {
        self.bodies.iter().position(|b| b.name == name)
    }

    /// Look up a joint index by name.
    pub fn joint_id(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    /// Look up an actuator index by name.
    pub fn actuator_id(&self, name: &str) -> Option<usize> {
        self.actuators.iter().position(|a| a.name == name)
    }
}
