//! Forward kinematics and cached per-body motion-subspace quantities.

use std::ops::Add;

use crate::error::PhysicsResult;
use crate::model::{JointKind, PhysicsModel};
use crate::spatial::{Quat, SpatialVec, Xform};
use crate::state::PhysicsState;

use super::joint_eval::{eval_joint_local, kinematics_free_body, validate_state_dims, BodyDofAxis};

/// Cached per-body kinematics used by FK, CRBA, RNE, and ABA.
pub(crate) struct KinematicsCache {
    pub x_rel: Vec<Xform>,
    pub x_world: Vec<Xform>,
    pub cvel: Vec<SpatialVec>,
    pub bias_acc: Vec<SpatialVec>,
    pub axes: Vec<Vec<BodyDofAxis>>,
}

pub(crate) fn build_kinematics_cache(
    model: &PhysicsModel,
    state: &PhysicsState,
) -> PhysicsResult<KinematicsCache> {
    validate_state_dims(model, state)?;
    let nb = model.bodies.len();

    let mut body_joints: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (j_idx, joint) in model.joints.iter().enumerate() {
        body_joints[joint.body_id].push(j_idx);
    }

    let mut x_rel = vec![Xform::IDENTITY; nb];
    let mut x_world = vec![Xform::IDENTITY; nb];
    let mut cvel = vec![SpatialVec::ZERO; nb];
    let mut bias_acc = vec![SpatialVec::ZERO; nb];
    let mut axes: Vec<Vec<BodyDofAxis>> = vec![Vec::new(); nb];

    for i in 1..nb {
        let parent = model.bodies[i].parent;
        let jlist = &body_joints[i];
        let (rel, vel, bias, body_axes) =
            if jlist.len() == 1 && model.joints[jlist[0]].kind == JointKind::Free {
                kinematics_free_body(model, state, jlist[0], cvel[parent])?
            } else {
                kinematics_jointed_body(model, state, i, jlist, cvel[parent])?
            };
        x_rel[i] = rel;
        x_world[i] = x_world[parent].compose(&rel);
        cvel[i] = vel;
        bias_acc[i] = bias;
        axes[i] = body_axes;
    }

    Ok(KinematicsCache {
        x_rel,
        x_world,
        cvel,
        bias_acc,
        axes,
    })
}

fn kinematics_jointed_body(
    model: &PhysicsModel,
    state: &PhysicsState,
    body_id: usize,
    jlist: &[usize],
    parent_cvel: SpatialVec,
) -> PhysicsResult<(Xform, SpatialVec, SpatialVec, Vec<BodyDofAxis>)> {
    let body = &model.bodies[body_id];
    let mut x_acc = Xform {
        pos: body.pos,
        quat: body.quat,
    };
    let mut v_acc = x_acc.inv_transform_motion(parent_cvel);
    let mut c_acc = SpatialVec::ZERO;
    let mut body_axes: Vec<BodyDofAxis> = Vec::new();

    for &j_idx in jlist {
        let (x_j, local_axes) = eval_joint_local(model, state, body, j_idx)?;
        x_acc = x_acc.compose(&x_j);
        for prev in &mut body_axes {
            prev.s = x_j.inv_transform_motion(prev.s);
        }
        let v_pre = x_j.inv_transform_motion(v_acc);
        let c_pre = x_j.inv_transform_motion(c_acc);
        let mut v_j = SpatialVec::ZERO;
        for ax in &local_axes {
            v_j = v_j.add(ax.s.scale(state.qvel[ax.dof]));
        }
        v_acc = v_pre.add(v_j);
        c_acc = c_pre.add(v_pre.cross_motion(v_j));
        body_axes.extend(local_axes);
    }

    Ok((x_acc, v_acc, c_acc, body_axes))
}

/// Expose per-body motion-subspace axes for contact Jacobian assembly.
#[cfg(test)]
pub(crate) fn compute_body_dof_axes(
    model: &PhysicsModel,
    state: &PhysicsState,
) -> PhysicsResult<Vec<Vec<BodyDofAxis>>> {
    let cache = build_kinematics_cache(model, state)?;
    Ok(cache.axes)
}

/// Compute world-frame body poses (`xpos`, `xquat`) and local spatial velocities (`cvel`).
pub fn forward_kinematics(model: &PhysicsModel, state: &mut PhysicsState) -> PhysicsResult<()> {
    let cache = build_kinematics_cache(model, state)?;
    let nb = model.bodies.len();
    state.xpos.resize(nb, [0.0; 3]);
    state.xquat.resize(nb, Quat::IDENTITY);
    state.cvel.resize(nb, SpatialVec::ZERO);
    for i in 0..nb {
        state.xpos[i] = cache.x_world[i].pos;
        state.xquat[i] = cache.x_world[i].quat;
        state.cvel[i] = cache.cvel[i];
    }
    Ok(())
}

#[cfg(test)]
#[path = "kinematics_tests.rs"]
mod tests;
