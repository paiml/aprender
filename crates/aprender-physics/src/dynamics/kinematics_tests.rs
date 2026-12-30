use super::*;
use crate::error::PhysicsError;
use crate::model::{BodyDef, JointDef, PhysicsModelBuilder};
use crate::spatial::SpatialInertia;

#[test]
fn forward_kinematics_slide_and_hinge_chain() {
    let mut b = PhysicsModelBuilder::new("chain");
    let b1 = b.add_body(BodyDef {
        name: "cart".to_string(),
        parent: 0,
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        inertia: SpatialInertia::from_sphere(1.0, 0.1).expect("inertia"),
    });
    b.add_joint(JointDef {
        name: "slide_x".to_string(),
        body_id: b1,
        kind: JointKind::Slide,
        pos: [0.0; 3],
        axis: [1.0, 0.0, 0.0],
        range: None,
        damping: 0.0,
        stiffness: 0.0,
        armature: 0.0,
        ref_pos: 0.0,
    });
    let b2 = b.add_body(BodyDef {
        name: "pole".to_string(),
        parent: b1,
        pos: [0.0, 0.0, 0.5],
        quat: Quat::IDENTITY,
        inertia: SpatialInertia::from_sphere(0.5, 0.1).expect("inertia"),
    });
    b.add_joint(JointDef {
        name: "hinge_y".to_string(),
        body_id: b2,
        kind: JointKind::Hinge,
        pos: [0.0; 3],
        axis: [0.0, 1.0, 0.0],
        range: None,
        damping: 0.0,
        stiffness: 0.0,
        armature: 0.0,
        ref_pos: 0.0,
    });
    let model = b.build().expect("model");
    let mut state = PhysicsState::new_zeroed(&model);
    state.qpos = vec![1.25, std::f64::consts::FRAC_PI_2];
    forward_kinematics(&model, &mut state).expect("fk");

    assert!((state.xpos[b1][0] - 1.25).abs() < 1e-12);
    assert!((state.xpos[b2][0] - 1.25).abs() < 1e-12);
    assert!((state.xpos[b2][2] - 0.5).abs() < 1e-12);

    let axes = compute_body_dof_axes(&model, &state).expect("axes");
    assert_eq!(axes[b1].len(), 1);
    assert_eq!(axes[b2].len(), 1);
}

#[test]
fn forward_kinematics_rejects_bad_dims_and_nan() {
    let mut b = PhysicsModelBuilder::new("single");
    let link = b.add_body(BodyDef {
        name: "link".to_string(),
        parent: 0,
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        inertia: SpatialInertia::from_sphere(1.0, 0.1).expect("inertia"),
    });
    b.add_joint(JointDef {
        name: "j".to_string(),
        body_id: link,
        kind: JointKind::Hinge,
        pos: [0.0; 3],
        axis: [0.0, 1.0, 0.0],
        range: None,
        damping: 0.0,
        stiffness: 0.0,
        armature: 0.0,
        ref_pos: 0.0,
    });
    let model = b.build().expect("model");
    let mut state = PhysicsState::new_zeroed(&model);
    state.qpos.push(0.0);
    assert!(matches!(
        forward_kinematics(&model, &mut state),
        Err(PhysicsError::DimensionMismatch(_))
    ));
    state.qpos.pop();
    state.qpos[0] = f64::NAN;
    assert!(matches!(
        forward_kinematics(&model, &mut state),
        Err(PhysicsError::NonFinite(_))
    ));
}
