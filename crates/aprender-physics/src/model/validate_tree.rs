//! Fail-closed body-tree and joint validation and DOF indexing.

use crate::error::{check_finite, check_finite_slice, PhysicsError, PhysicsResult};
use crate::spatial::{v3_normalize, SpatialInertia};

use super::defs::{BodyDef, JointDef};
use super::enums::JointKind;

pub(crate) type JointIndexing = (Vec<usize>, Vec<usize>, Vec<f64>, usize, usize);

pub(crate) fn validate_bodies(bodies: &mut [BodyDef]) -> PhysicsResult<()> {
    for (idx, body) in bodies.iter_mut().enumerate().skip(1) {
        if body.parent >= idx {
            return Err(PhysicsError::InvalidConfig(format!(
                "body '{}' ({idx}) has invalid parent {} (must precede child)",
                body.name, body.parent
            )));
        }
        check_finite_slice(&body.pos, "body.pos")?;
        body.quat = body.quat.normalize()?;
        let _ = SpatialInertia::new(body.inertia.mass, body.inertia.com, body.inertia.inertia)?;
    }
    Ok(())
}

pub(crate) fn validate_and_index_joints(
    bodies: &[BodyDef],
    joints: &mut [JointDef],
) -> PhysicsResult<JointIndexing> {
    let nb = bodies.len();
    let mut qpos_adr = Vec::with_capacity(joints.len());
    let mut dof_adr = Vec::with_capacity(joints.len());
    let mut qpos0 = Vec::new();
    let mut body_joint_count = vec![0usize; nb];
    let mut body_has_free = vec![false; nb];
    let (mut nq, mut nv) = (0usize, 0usize);

    for joint in joints {
        validate_joint_def(joint, nb)?;
        body_joint_count[joint.body_id] += 1;
        if joint.kind == JointKind::Free {
            body_has_free[joint.body_id] = true;
        }
        if body_has_free[joint.body_id] && body_joint_count[joint.body_id] > 1 {
            return Err(PhysicsError::InvalidConfig(format!(
                "free joint '{}' cannot be combined with other joints on body '{}'",
                joint.name, bodies[joint.body_id].name
            )));
        }
        qpos_adr.push(nq);
        dof_adr.push(nv);
        match joint.kind {
            JointKind::Free => {
                let b = &bodies[joint.body_id];
                qpos0.extend_from_slice(&[
                    b.pos[0], b.pos[1], b.pos[2], b.quat.w, b.quat.x, b.quat.y, b.quat.z,
                ]);
            }
            JointKind::Ball => qpos0.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]),
            JointKind::Hinge | JointKind::Slide => qpos0.push(joint.ref_pos),
        }
        nq += joint.kind.nq();
        nv += joint.kind.nv();
    }
    Ok((qpos_adr, dof_adr, qpos0, nq, nv))
}

fn validate_joint_def(joint: &mut JointDef, nb: usize) -> PhysicsResult<()> {
    if joint.body_id == 0 || joint.body_id >= nb {
        return Err(PhysicsError::InvalidConfig(format!(
            "joint '{}' references invalid body_id {}",
            joint.name, joint.body_id
        )));
    }
    check_finite_slice(&joint.pos, "joint.pos")?;
    check_finite(joint.damping, "joint.damping")?;
    check_finite(joint.stiffness, "joint.stiffness")?;
    check_finite(joint.armature, "joint.armature")?;
    check_finite(joint.ref_pos, "joint.ref_pos")?;
    if joint.damping < 0.0 || joint.stiffness < 0.0 || joint.armature < 0.0 {
        return Err(PhysicsError::InvalidConfig(format!(
            "joint '{}' damping, stiffness, and armature must be non-negative",
            joint.name
        )));
    }
    if let Some((lo, hi)) = joint.range {
        check_finite(lo, "joint.range.0")?;
        check_finite(hi, "joint.range.1")?;
        if lo > hi {
            return Err(PhysicsError::InvalidConfig(format!(
                "joint '{}' range min ({lo}) > max ({hi})",
                joint.name
            )));
        }
    }
    if matches!(joint.kind, JointKind::Hinge | JointKind::Slide) {
        joint.axis = v3_normalize(joint.axis)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "validate_tree_tests.rs"]
mod tests;
