use super::*;
use crate::spatial::Quat;

#[test]
fn validate_joints_rejects_free_combined_with_other_joint() {
    let bodies = vec![
        BodyDef {
            name: "world".to_string(),
            parent: 0,
            pos: [0.0; 3],
            quat: Quat::IDENTITY,
            inertia: SpatialInertia::ZERO,
        },
        BodyDef {
            name: "b1".to_string(),
            parent: 0,
            pos: [0.0; 3],
            quat: Quat::IDENTITY,
            inertia: SpatialInertia::ZERO,
        },
    ];
    let mut joints = vec![
        JointDef {
            name: "free".to_string(),
            body_id: 1,
            kind: JointKind::Free,
            pos: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            range: None,
            damping: 0.0,
            stiffness: 0.0,
            armature: 0.0,
            ref_pos: 0.0,
        },
        JointDef {
            name: "extra".to_string(),
            body_id: 1,
            kind: JointKind::Hinge,
            pos: [0.0; 3],
            axis: [0.0, 1.0, 0.0],
            range: None,
            damping: 0.0,
            stiffness: 0.0,
            armature: 0.0,
            ref_pos: 0.0,
        },
    ];
    assert!(matches!(
        validate_and_index_joints(&bodies, &mut joints),
        Err(PhysicsError::InvalidConfig(_))
    ));
}
