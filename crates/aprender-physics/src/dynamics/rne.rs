//! Recursive Newton-Euler (RNE) inverse dynamics, passive/actuator forces, and energies.

use std::ops::Add;

use crate::error::{check_finite_slice, PhysicsError, PhysicsResult};
use crate::model::{ActuatorKind, JointKind, PhysicsModel};
use crate::spatial::{v3_add, v3_dot, v3_scale, SpatialVec};
use crate::state::PhysicsState;

use super::kinematics::build_kinematics_cache;

/// Recursive Newton-Euler Algorithm (RNE): computes inverse dynamics `tau = M(q) qacc + C(q, qvel) + g(q)`.
///
/// Passing `qacc = &[0.0; model.nv]` returns the bias forces `C(q, qvel) + g(q)`.
pub fn rne(model: &PhysicsModel, state: &PhysicsState, qacc: &[f64]) -> PhysicsResult<Vec<f64>> {
    if qacc.len() != model.nv {
        return Err(PhysicsError::DimensionMismatch(format!(
            "qacc len {} != model.nv {}",
            qacc.len(),
            model.nv
        )));
    }
    check_finite_slice(qacc, "qacc")?;
    let cache = build_kinematics_cache(model, state)?;
    let nb = model.bodies.len();
    let nv = model.nv;

    let mut acc = vec![SpatialVec::ZERO; nb];
    acc[0] = SpatialVec {
        ang: [0.0; 3],
        lin: v3_scale(model.gravity, -1.0),
    };
    let mut forces = vec![SpatialVec::ZERO; nb];

    for i in 1..nb {
        let p = model.bodies[i].parent;
        let mut a_i = cache.x_rel[i]
            .inv_transform_motion(acc[p])
            .add(cache.bias_acc[i]);
        for ax in &cache.axes[i] {
            a_i = a_i.add(ax.s.scale(qacc[ax.dof]));
        }
        acc[i] = a_i;

        let i_mat = model.bodies[i].inertia.to_spatial_mat();
        let v_i = cache.cvel[i];
        forces[i] = i_mat.mul_vec(a_i).add(v_i.cross_force(i_mat.mul_vec(v_i)));
    }

    let mut tau = vec![0.0; nv];
    for i in (1..nb).rev() {
        for ax in &cache.axes[i] {
            tau[ax.dof] = ax.s.dot(forces[i]) + ax.armature * qacc[ax.dof];
        }
        let p = model.bodies[i].parent;
        if p > 0 {
            forces[p] = forces[p].add(cache.x_rel[i].transform_force(forces[i]));
        }
    }

    Ok(tau)
}

/// Compute generalized forces from passive joint springs/damping/limits, actuators, and `qfrc_applied`.
pub fn compute_actuator_forces(
    model: &PhysicsModel,
    state: &PhysicsState,
) -> PhysicsResult<Vec<f64>> {
    if state.ctrl.len() != model.nu {
        return Err(PhysicsError::DimensionMismatch(format!(
            "ctrl len {} != model.nu {}",
            state.ctrl.len(),
            model.nu
        )));
    }
    if state.qfrc_applied.len() != model.nv {
        return Err(PhysicsError::DimensionMismatch(format!(
            "qfrc_applied len {} != model.nv {}",
            state.qfrc_applied.len(),
            model.nv
        )));
    }
    check_finite_slice(&state.ctrl, "ctrl")?;
    check_finite_slice(&state.qfrc_applied, "qfrc_applied")?;

    let mut tau = state.qfrc_applied.clone();
    apply_passive_joint_forces(model, state, &mut tau);
    apply_actuator_torques(model, state, &mut tau);
    Ok(tau)
}

fn apply_passive_joint_forces(model: &PhysicsModel, state: &PhysicsState, tau: &mut [f64]) {
    for (j_idx, joint) in model.joints.iter().enumerate() {
        let dof = model.dof_adr[j_idx];
        let qadr = model.qpos_adr[j_idx];
        if joint.damping > 0.0 {
            for k in 0..joint.kind.nv() {
                tau[dof + k] -= joint.damping * state.qvel[dof + k];
            }
        }
        if !matches!(joint.kind, JointKind::Hinge | JointKind::Slide) {
            continue;
        }
        let (q, v) = (state.qpos[qadr], state.qvel[dof]);
        if joint.stiffness > 0.0 {
            tau[dof] -= joint.stiffness * (q - joint.ref_pos);
        }
        if let Some((lo, hi)) = joint.range {
            if q < lo {
                tau[dof] += 1000.0 * (lo - q) - 20.0 * v.min(0.0);
            } else if q > hi {
                tau[dof] -= 1000.0 * (q - hi) + 20.0 * v.max(0.0);
            }
        }
    }
}

fn apply_actuator_torques(model: &PhysicsModel, state: &PhysicsState, tau: &mut [f64]) {
    for (a_idx, act) in model.actuators.iter().enumerate() {
        let u = match act.ctrl_range {
            Some((lo, hi)) => state.ctrl[a_idx].clamp(lo, hi),
            None => state.ctrl[a_idx],
        };
        let dof = model.dof_adr[act.joint_id];
        let qadr = model.qpos_adr[act.joint_id];
        let force = match act.kind {
            ActuatorKind::Motor => act.gear * u,
            ActuatorKind::Position { kp } => act.gear * kp * (u - state.qpos[qadr]),
            ActuatorKind::Velocity { kv } => act.gear * kv * (u - state.qvel[dof]),
        };
        tau[dof] += force;
    }
}

/// Compute `(kinetic_energy, potential_energy)` for the current state (assuming FK is up to date).
pub(crate) fn compute_energies(model: &PhysicsModel, state: &PhysicsState) -> (f64, f64) {
    let mut ke = 0.0;
    let mut pe = 0.0;

    for i in 1..model.bodies.len() {
        let body = &model.bodies[i];
        let i_mat = body.inertia.to_spatial_mat();
        let v_i = state.cvel[i];
        ke += 0.5 * v_i.dot(i_mat.mul_vec(v_i));

        let com_world = v3_add(state.xpos[i], state.xquat[i].rotate_vec(body.inertia.com));
        pe -= body.inertia.mass * v3_dot(model.gravity, com_world);
    }

    for (j_idx, joint) in model.joints.iter().enumerate() {
        let dof = model.dof_adr[j_idx];
        if joint.armature > 0.0 {
            for k in 0..joint.kind.nv() {
                let v = state.qvel[dof + k];
                ke += 0.5 * joint.armature * v * v;
            }
        }
        if joint.stiffness > 0.0 && matches!(joint.kind, JointKind::Hinge | JointKind::Slide) {
            let dq = state.qpos[model.qpos_adr[j_idx]] - joint.ref_pos;
            pe += 0.5 * joint.stiffness * dq * dq;
        }
    }

    (ke, pe)
}

/// Total mechanical energy (kinetic + gravitational potential + joint spring potential).
pub fn total_energy(model: &PhysicsModel, state: &PhysicsState) -> f64 {
    let (ke, pe) = compute_energies(model, state);
    ke + pe
}

#[cfg(test)]
#[path = "rne_tests.rs"]
mod tests;
