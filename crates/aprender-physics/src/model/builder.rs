//! Validated incremental builder for [`PhysicsModel`].

use crate::error::{check_finite, check_finite_slice, PhysicsError, PhysicsResult};
use crate::spatial::{Quat, SpatialInertia, Vec3};

use super::defs::{ActuatorDef, BodyDef, GeomDef, JointDef, SensorDef, SiteDef, TendonDef};
use super::enums::Integrator;
use super::physics_model::PhysicsModel;
use super::validate_extras::{
    validate_actuators, validate_geoms, validate_sites, validate_tendons,
};
use super::validate_tree::{validate_and_index_joints, validate_bodies};

/// Incremental builder for constructing a validated [`PhysicsModel`].
#[derive(Debug, Clone)]
pub struct PhysicsModelBuilder {
    name: String,
    timestep: f64,
    gravity: Vec3,
    integrator: Integrator,
    bodies: Vec<BodyDef>,
    joints: Vec<JointDef>,
    geoms: Vec<GeomDef>,
    actuators: Vec<ActuatorDef>,
    sites: Vec<SiteDef>,
    sensors: Vec<SensorDef>,
    tendons: Vec<TendonDef>,
}

impl PhysicsModelBuilder {
    /// Create a new model builder with body `0` initialized as `"world"`.
    pub fn new(name: impl Into<String>) -> Self {
        let world = BodyDef {
            name: "world".to_string(),
            parent: 0,
            pos: [0.0; 3],
            quat: Quat::IDENTITY,
            inertia: SpatialInertia::ZERO,
        };
        Self {
            name: name.into(),
            timestep: 0.002,
            gravity: [0.0, 0.0, -9.81],
            integrator: Integrator::SemiImplicitEuler,
            bodies: vec![world],
            joints: Vec::new(),
            geoms: Vec::new(),
            actuators: Vec::new(),
            sites: Vec::new(),
            sensors: Vec::new(),
            tendons: Vec::new(),
        }
    }

    /// Set the simulation timestep in seconds.
    pub fn timestep(&mut self, timestep: f64) -> &mut Self {
        self.timestep = timestep;
        self
    }

    /// Set the world-frame gravity vector.
    pub fn gravity(&mut self, gravity: Vec3) -> &mut Self {
        self.gravity = gravity;
        self
    }

    /// Set the time integration scheme.
    pub fn integrator(&mut self, integrator: Integrator) -> &mut Self {
        self.integrator = integrator;
        self
    }

    /// Append a rigid body and return its assigned body index (`>= 1`).
    pub fn add_body(&mut self, body: BodyDef) -> usize {
        self.bodies.push(body);
        self.bodies.len() - 1
    }

    /// Append a joint and return its assigned joint index.
    pub fn add_joint(&mut self, joint: JointDef) -> usize {
        self.joints.push(joint);
        self.joints.len() - 1
    }

    /// Append a geometry and return its assigned geom index.
    pub fn add_geom(&mut self, geom: GeomDef) -> usize {
        self.geoms.push(geom);
        self.geoms.len() - 1
    }

    /// Append an actuator and return its assigned actuator index.
    pub fn add_actuator(&mut self, actuator: ActuatorDef) -> usize {
        self.actuators.push(actuator);
        self.actuators.len() - 1
    }

    /// Append a site and return its assigned site index.
    pub fn add_site(&mut self, site: SiteDef) -> usize {
        self.sites.push(site);
        self.sites.len() - 1
    }

    /// Append a sensor and return its assigned sensor index.
    pub fn add_sensor(&mut self, sensor: SensorDef) -> usize {
        self.sensors.push(sensor);
        self.sensors.len() - 1
    }

    /// Append a tendon and return its assigned tendon index.
    pub fn add_tendon(&mut self, tendon: TendonDef) -> usize {
        self.tendons.push(tendon);
        self.tendons.len() - 1
    }

    /// Validate all definitions and finalize the [`PhysicsModel`].
    pub fn build(mut self) -> PhysicsResult<PhysicsModel> {
        check_finite(self.timestep, "timestep")?;
        if self.timestep <= 0.0 {
            return Err(PhysicsError::InvalidConfig(
                "timestep must be strictly positive".to_string(),
            ));
        }
        check_finite_slice(&self.gravity, "gravity")?;

        let nb = self.bodies.len();
        validate_bodies(&mut self.bodies)?;
        let (qpos_adr, dof_adr, qpos0, nq, nv) =
            validate_and_index_joints(&self.bodies, &mut self.joints)?;
        validate_geoms(&mut self.geoms, nb)?;
        validate_actuators(&self.actuators, self.joints.len())?;
        validate_sites(&mut self.sites, nb)?;
        validate_tendons(&self.tendons, self.joints.len())?;

        let nu = self.actuators.len();
        Ok(PhysicsModel {
            name: self.name,
            timestep: self.timestep,
            gravity: self.gravity,
            integrator: self.integrator,
            bodies: self.bodies,
            joints: self.joints,
            geoms: self.geoms,
            actuators: self.actuators,
            sites: self.sites,
            sensors: self.sensors,
            tendons: self.tendons,
            qpos0,
            qpos_adr,
            dof_adr,
            nq,
            nv,
            nu,
        })
    }
}

#[cfg(test)]
#[path = "builder_tests.rs"]
mod tests;
