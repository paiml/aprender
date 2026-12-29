//! State dimension validation and per-joint local kinematics evaluation.

use std::ops::Add;

use crate::error::{check_finite_slice, PhysicsError, PhysicsResult};
use crate::model::{BodyDef, JointKind, PhysicsModel};
use crate::spatial::{v3_cross, v3_scale, Quat, SpatialVec, Xform};
use crate::state::PhysicsState;

/// Motion-subspace axis for a single generalized velocity DOF, expressed in its body's frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BodyDofAxis {
    pub dof: usize,
    pub armature: f64,
    pub s: SpatialVec,
}

/// Verify that `state.qpos` and `state.qvel` match model dimensions and contain only finite values.
pub(crate) fn validate_state_dims(model: &PhysicsModel, state: &PhysicsState) -> PhysicsResult<()> {
    if state.qpos.len() != model.nq {
        return Err(PhysicsError::DimensionMismatch(format!(
            "qpos len {} != model.nq {}",
            state.qpos.len(),
            model.nq
        )));
    }
    if state.qvel.len() != model.nv {
        return Err(PhysicsError::DimensionMismatch(format!(
            "qvel len {} != model.nv {}",
            state.qvel.len(),
            model.nv
        )));
    }
    check_finite_slice(&state.qpos, "qpos")?;
    check_finite_slice(&state.qvel, "qvel")?;
    Ok(())
}

/// Evaluate relative transform, spatial velocity, bias acceleration, and DOF axes for a free body.
pub(crate) fn kinematics_free_body(
    model: &PhysicsModel,
    state: &PhysicsState,
    j_idx: usize,
    parent_cvel: SpatialVec,
) -> PhysicsResult<(Xform, SpatialVec, SpatialVec, Vec<BodyDofAxis>)> {
    let joint = &model.joints[j_idx];
    let qadr = model.qpos_adr[j_idx];
    let dof = model.dof_adr[j_idx];

    let pos = [state.qpos[qadr], state.qpos[qadr + 1], state.qpos[qadr + 2]];
    let quat = Quat::new(
        state.qpos[qadr + 3],
        state.qpos[qadr + 4],
        state.qpos[qadr + 5],
        state.qpos[qadr + 6],
    )
    .normalize()?;
    let rel = Xform { pos, quat };
    let q_inv = quat.conjugate();

    let basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut body_axes = Vec::with_capacity(6);
    for (a, &e_a) in basis.iter().enumerate() {
        body_axes.push(BodyDofAxis {
            dof: dof + a,
            armature: joint.armature,
            s: SpatialVec {
                ang: [0.0; 3],
                lin: q_inv.rotate_vec(e_a),
            },
        });
    }
    for (a, &e_a) in basis.iter().enumerate() {
        body_axes.push(BodyDofAxis {
            dof: dof + 3 + a,
            armature: joint.armature,
            s: SpatialVec {
                ang: e_a,
                lin: [0.0; 3],
            },
        });
    }

    let v_world = [state.qvel[dof], state.qvel[dof + 1], state.qvel[dof + 2]];
    let omega_body = [
        state.qvel[dof + 3],
        state.qvel[dof + 4],
        state.qvel[dof + 5],
    ];
    let v_j = SpatialVec {
        ang: omega_body,
        lin: q_inv.rotate_vec(v_world),
    };
    let v_parent_in_i = rel.inv_transform_motion(parent_cvel);
    let s_dot_qvel = SpatialVec {
        ang: [0.0; 3],
        lin: v3_scale(v3_cross(omega_body, v_j.lin), -1.0),
    };
    Ok((
        rel,
        v_parent_in_i.add(v_j),
        v_parent_in_i.cross_motion(v_j).add(s_dot_qvel),
        body_axes,
    ))
}

fn rotate_about_anchor(pos: [f64; 3], quat: Quat) -> Xform {
    Xform { pos, quat }.compose(&Xform {
        pos: v3_scale(pos, -1.0),
        quat: Quat::IDENTITY,
    })
}

/// Evaluate local transform and motion-subspace axes for a single non-free joint.
pub(crate) fn eval_joint_local(
    model: &PhysicsModel,
    state: &PhysicsState,
    body: &BodyDef,
    j_idx: usize,
) -> PhysicsResult<(Xform, Vec<BodyDofAxis>)> {
    let joint = &model.joints[j_idx];
    let qadr = model.qpos_adr[j_idx];
    let dof = model.dof_adr[j_idx];
    match joint.kind {
        JointKind::Hinge => {
            let qj = Quat::from_axis_angle(joint.axis, state.qpos[qadr] - joint.ref_pos)?;
            let xj = rotate_about_anchor(joint.pos, qj);
            let s = SpatialVec {
                ang: joint.axis,
                lin: v3_cross(joint.pos, joint.axis),
            };
            let ax = BodyDofAxis {
                dof,
                armature: joint.armature,
                s,
            };
            Ok((xj, vec![ax]))
        }
        JointKind::Slide => {
            let dq = state.qpos[qadr] - joint.ref_pos;
            let xj = Xform {
                pos: v3_scale(joint.axis, dq),
                quat: Quat::IDENTITY,
            };
            let s = SpatialVec {
                ang: [0.0; 3],
                lin: joint.axis,
            };
            let ax = BodyDofAxis {
                dof,
                armature: joint.armature,
                s,
            };
            Ok((xj, vec![ax]))
        }
        JointKind::Ball => {
            let qj = Quat::new(
                state.qpos[qadr],
                state.qpos[qadr + 1],
                state.qpos[qadr + 2],
                state.qpos[qadr + 3],
            )
            .normalize()?;
            let xj = rotate_about_anchor(joint.pos, qj);
            let basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let la = basis
                .iter()
                .enumerate()
                .map(|(a, &e_a)| BodyDofAxis {
                    dof: dof + a,
                    armature: joint.armature,
                    s: SpatialVec {
                        ang: e_a,
                        lin: v3_cross(joint.pos, e_a),
                    },
                })
                .collect();
            Ok((xj, la))
        }
        JointKind::Free => Err(PhysicsError::InvalidConfig(format!(
            "free joint '{}' cannot be combined with other joints on body '{}'",
            joint.name, body.name
        ))),
    }
}
