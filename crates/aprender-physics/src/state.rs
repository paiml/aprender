//! Mutable simulation state and contact point records.

use crate::error::PhysicsResult;
use crate::model::{PhysicsModel, SolImp, SolRef};
use crate::spatial::{Quat, SpatialVec, Vec3};

/// Active contact point between two geometries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contact {
    /// First geometry index.
    pub geom1: usize,
    /// Second geometry index.
    pub geom2: usize,
    /// Owning body of `geom1`.
    pub body1: usize,
    /// Owning body of `geom2`.
    pub body2: usize,
    /// Contact point in world frame.
    pub pos: Vec3,
    /// Unit contact normal pointing from `geom1` toward `geom2`.
    pub normal: Vec3,
    /// Signed separation distance (`< 0` indicates penetration).
    pub dist: f64,
    /// Effective friction coefficients `[sliding, torsional, rolling]`.
    pub friction: [f64; 3],
    /// Effective solver reference parameters.
    pub solref: SolRef,
    /// Effective solver impedance parameters.
    pub solimp: SolImp,
    /// Solved contact force `[normal, tangent1, tangent2]` in contact frame.
    pub force: [f64; 3],
}

/// Dynamic simulation state paired with a [`PhysicsModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsState {
    /// Current simulation time in seconds.
    pub time: f64,
    /// Generalized positions (`len == model.nq`).
    pub qpos: Vec<f64>,
    /// Generalized velocities (`len == model.nv`).
    pub qvel: Vec<f64>,
    /// Generalized accelerations (`len == model.nv`).
    pub qacc: Vec<f64>,
    /// Actuator control inputs (`len == model.nu`).
    pub ctrl: Vec<f64>,
    /// External generalized forces (`len == model.nv`).
    pub qfrc_applied: Vec<f64>,
    /// Body world positions (`len == model.bodies.len()`).
    pub xpos: Vec<Vec3>,
    /// Body world orientations (`len == model.bodies.len()`).
    pub xquat: Vec<Quat>,
    /// Body spatial velocities expressed in each body's local frame (`len == model.bodies.len()`).
    pub cvel: Vec<SpatialVec>,
    /// Active contacts detected during the most recent step.
    pub contacts: Vec<Contact>,
    /// Total kinetic energy in Joules.
    pub kinetic_energy: f64,
    /// Total potential energy in Joules.
    pub potential_energy: f64,
}

impl PhysicsState {
    /// Allocate a fresh state initialized to `model.qpos0`, zero velocities, and
    /// up-to-date forward kinematics and energies.
    pub fn new(model: &PhysicsModel) -> PhysicsResult<Self> {
        let mut state = Self::new_zeroed(model);
        crate::dynamics::forward_kinematics(model, &mut state)?;
        let (ke, pe) = crate::dynamics::compute_energies(model, &state);
        state.kinetic_energy = ke;
        state.potential_energy = pe;
        Ok(state)
    }

    /// Reset time, positions, velocities, controls, contacts, kinematics, and energies
    /// to model defaults, propagating any kinematics error fail-closed.
    pub fn reset(&mut self, model: &PhysicsModel) -> PhysicsResult<()> {
        self.reset_buffers(model);
        crate::dynamics::forward_kinematics(model, self)?;
        let (ke, pe) = crate::dynamics::compute_energies(model, self);
        self.kinetic_energy = ke;
        self.potential_energy = pe;
        Ok(())
    }

    /// Allocate a state initialized to `model.qpos0` and zeroed derived buffers
    /// without running forward kinematics yet.
    pub fn new_zeroed(model: &PhysicsModel) -> Self {
        let nb = model.bodies.len();
        Self {
            time: 0.0,
            qpos: model.qpos0.clone(),
            qvel: vec![0.0; model.nv],
            qacc: vec![0.0; model.nv],
            ctrl: vec![0.0; model.nu],
            qfrc_applied: vec![0.0; model.nv],
            xpos: vec![[0.0; 3]; nb],
            xquat: vec![Quat::IDENTITY; nb],
            cvel: vec![SpatialVec::ZERO; nb],
            contacts: Vec::new(),
            kinetic_energy: 0.0,
            potential_energy: 0.0,
        }
    }

    /// Reset all state buffers to `model.qpos0` and zeros without running forward kinematics.
    pub fn reset_buffers(&mut self, model: &PhysicsModel) {
        let nb = model.bodies.len();
        self.time = 0.0;
        self.qpos.clear();
        self.qpos.extend_from_slice(&model.qpos0);
        self.qvel.clear();
        self.qvel.resize(model.nv, 0.0);
        self.qacc.clear();
        self.qacc.resize(model.nv, 0.0);
        self.ctrl.clear();
        self.ctrl.resize(model.nu, 0.0);
        self.qfrc_applied.clear();
        self.qfrc_applied.resize(model.nv, 0.0);
        self.xpos.clear();
        self.xpos.resize(nb, [0.0; 3]);
        self.xquat.clear();
        self.xquat.resize(nb, Quat::IDENTITY);
        self.cvel.clear();
        self.cvel.resize(nb, SpatialVec::ZERO);
        self.contacts.clear();
        self.kinetic_energy = 0.0;
        self.potential_energy = 0.0;
    }
}

#[cfg(test)]
#[path = "state_tests.rs"]
mod tests;
