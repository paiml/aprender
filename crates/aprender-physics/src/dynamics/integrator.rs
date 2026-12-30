//! Time integration (symplectic Euler and Munthe-Kaas Lie-group RK4 on `SO(3)`).

use crate::error::{check_finite_slice, PhysicsError, PhysicsResult};
use crate::model::{Integrator, JointKind, PhysicsModel};
use crate::spatial::{v3_add, v3_cross, v3_norm, v3_scale, Quat, Vec3};
use crate::state::PhysicsState;

use super::aba::aba;
use super::joint_eval::validate_state_dims;
use super::kinematics::forward_kinematics;
use super::rne::{compute_actuator_forces, compute_energies};

/// Right-trivialized inverse differential `dexp_{-u}^{-1}(omega)` on `SO(3)`
/// for Munthe-Kaas 4th-order Runge-Kutta integration of body-frame angular velocities.
pub(crate) fn dexp_inv_so3(u: Vec3, omega: Vec3) -> PhysicsResult<Vec3> {
    let theta = v3_norm(u);
    if !theta.is_finite() || theta >= std::f64::consts::TAU - 1e-6 {
        return Err(PhysicsError::InvalidConfig(format!(
            "SO(3) RK4 rotation increment out of range: {theta}"
        )));
    }
    let beta = if theta < 1e-4 {
        (1.0 / 12.0) + (theta * theta) / 720.0
    } else {
        let half = 0.5 * theta;
        (1.0 - half * (half.cos() / half.sin())) / (theta * theta)
    };
    let uxw = v3_cross(u, omega);
    let uxuxw = v3_cross(u, uxw);
    Ok(v3_add(
        v3_add(omega, v3_scale(uxw, 0.5)),
        v3_scale(uxuxw, beta),
    ))
}

fn tangent_velocity(model: &PhysicsModel, u: &[f64], qvel: &[f64]) -> PhysicsResult<Vec<f64>> {
    let mut k_vel = qvel.to_vec();
    for (j_idx, joint) in model.joints.iter().enumerate() {
        let dof = model.dof_adr[j_idx];
        let ang_off = match joint.kind {
            JointKind::Free => Some(dof + 3),
            JointKind::Ball => Some(dof),
            JointKind::Hinge | JointKind::Slide => None,
        };
        if let Some(off) = ang_off {
            let u_ang = [u[off], u[off + 1], u[off + 2]];
            let w = [qvel[off], qvel[off + 1], qvel[off + 2]];
            let du = dexp_inv_so3(u_ang, w)?;
            k_vel[off] = du[0];
            k_vel[off + 1] = du[1];
            k_vel[off + 2] = du[2];
        }
    }
    Ok(k_vel)
}

fn evaluate_unconstrained_dynamics(
    model: &PhysicsModel,
    state: &mut PhysicsState,
) -> PhysicsResult<Vec<f64>> {
    forward_kinematics(model, state)?;
    let tau = compute_actuator_forces(model, state)?;
    aba(model, state, &tau)
}

fn integrate_qpos(
    model: &PhysicsModel,
    qpos: &[f64],
    qvel: &[f64],
    dt: f64,
) -> PhysicsResult<Vec<f64>> {
    let mut out = qpos.to_vec();
    for (j_idx, joint) in model.joints.iter().enumerate() {
        let qadr = model.qpos_adr[j_idx];
        let dof = model.dof_adr[j_idx];
        match joint.kind {
            JointKind::Free => {
                for a in 0..3 {
                    out[qadr + a] = qpos[qadr + a] + dt * qvel[dof + a];
                }
                let q = Quat::new(
                    qpos[qadr + 3],
                    qpos[qadr + 4],
                    qpos[qadr + 5],
                    qpos[qadr + 6],
                );
                let q_next =
                    q.integrate_omega([qvel[dof + 3], qvel[dof + 4], qvel[dof + 5]], dt)?;
                out[qadr + 3] = q_next.w;
                out[qadr + 4] = q_next.x;
                out[qadr + 5] = q_next.y;
                out[qadr + 6] = q_next.z;
            }
            JointKind::Ball => {
                let q = Quat::new(qpos[qadr], qpos[qadr + 1], qpos[qadr + 2], qpos[qadr + 3]);
                let q_next = q.integrate_omega([qvel[dof], qvel[dof + 1], qvel[dof + 2]], dt)?;
                out[qadr] = q_next.w;
                out[qadr + 1] = q_next.x;
                out[qadr + 2] = q_next.y;
                out[qadr + 3] = q_next.z;
            }
            JointKind::Hinge | JointKind::Slide => {
                out[qadr] = qpos[qadr] + dt * qvel[dof];
            }
        }
    }
    Ok(out)
}

fn step_rk4(model: &PhysicsModel, state: &mut PhysicsState, dt: f64) -> PhysicsResult<()> {
    let nv = model.nv;
    let q0 = state.qpos.clone();
    let v0 = state.qvel.clone();

    let a1 = evaluate_unconstrained_dynamics(model, state)?;
    let k1 = v0.clone();

    let u2: Vec<f64> = (0..nv).map(|k| 0.5 * dt * k1[k]).collect();
    let v2: Vec<f64> = (0..nv).map(|k| v0[k] + 0.5 * dt * a1[k]).collect();
    state.qpos = integrate_qpos(model, &q0, &u2, 1.0)?;
    state.qvel = v2.clone();
    let a2 = evaluate_unconstrained_dynamics(model, state)?;
    let k2 = tangent_velocity(model, &u2, &v2)?;

    let u3: Vec<f64> = (0..nv).map(|k| 0.5 * dt * k2[k]).collect();
    let v3: Vec<f64> = (0..nv).map(|k| v0[k] + 0.5 * dt * a2[k]).collect();
    state.qpos = integrate_qpos(model, &q0, &u3, 1.0)?;
    state.qvel = v3.clone();
    let a3 = evaluate_unconstrained_dynamics(model, state)?;
    let k3 = tangent_velocity(model, &u3, &v3)?;

    let u4: Vec<f64> = (0..nv).map(|k| dt * k3[k]).collect();
    let v4: Vec<f64> = (0..nv).map(|k| v0[k] + dt * a3[k]).collect();
    state.qpos = integrate_qpos(model, &q0, &u4, 1.0)?;
    state.qvel = v4.clone();
    let a4 = evaluate_unconstrained_dynamics(model, state)?;
    let k4 = tangent_velocity(model, &u4, &v4)?;

    let mut u_next = vec![0.0; nv];
    let mut a_bar = vec![0.0; nv];
    let mut v_next = vec![0.0; nv];
    for k in 0..nv {
        u_next[k] = (dt / 6.0) * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]);
        a_bar[k] = (a1[k] + 2.0 * a2[k] + 2.0 * a3[k] + a4[k]) / 6.0;
        v_next[k] = v0[k] + dt * a_bar[k];
    }

    state.qpos = integrate_qpos(model, &q0, &u_next, 1.0)?;
    state.qvel = v_next;
    state.qacc = a_bar;
    Ok(())
}

/// Advance the simulation state by one `model.timestep`.
pub fn step(model: &PhysicsModel, state: &mut PhysicsState) -> PhysicsResult<()> {
    validate_state_dims(model, state)?;
    check_finite_slice(&state.ctrl, "ctrl")?;
    check_finite_slice(&state.qfrc_applied, "qfrc_applied")?;

    let dt = model.timestep;
    match model.integrator {
        Integrator::SemiImplicitEuler => {
            let qacc = evaluate_unconstrained_dynamics(model, state)?;
            for k in 0..model.nv {
                state.qvel[k] += dt * qacc[k];
            }
            state.qpos = integrate_qpos(model, &state.qpos, &state.qvel, dt)?;
            state.qacc = qacc;
        }
        Integrator::Rk4 => step_rk4(model, state, dt)?,
    }

    state.contacts.clear();
    state.time += dt;
    forward_kinematics(model, state)?;
    let (ke, pe) = compute_energies(model, state);
    state.kinetic_energy = ke;
    state.potential_energy = pe;
    Ok(())
}

#[cfg(test)]
#[path = "integrator_tests.rs"]
mod tests;
