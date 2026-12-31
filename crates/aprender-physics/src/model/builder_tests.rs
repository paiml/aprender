use super::*;
use crate::model::{ActuatorKind, JointKind};

#[test]
fn builder_rejects_bad_timestep_and_parent() {
    let mut b = PhysicsModelBuilder::new("bad");
    b.timestep(0.0);
    assert!(matches!(b.build(), Err(PhysicsError::InvalidConfig(_))));

    let mut b2 = PhysicsModelBuilder::new("bad_parent");
    b2.add_body(BodyDef {
        name: "link".to_string(),
        parent: 1,
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        inertia: SpatialInertia::ZERO,
    });
    assert!(matches!(b2.build(), Err(PhysicsError::InvalidConfig(_))));
}

#[test]
fn builder_indexes_and_looks_up_entities() {
    let mut b = PhysicsModelBuilder::new("pendulum");
    let link = b.add_body(BodyDef {
        name: "link1".to_string(),
        parent: 0,
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        inertia: SpatialInertia::from_sphere(1.0, 0.1).expect("inertia"),
    });
    let j = b.add_joint(JointDef {
        name: "hinge1".to_string(),
        body_id: link,
        kind: JointKind::Hinge,
        pos: [0.0; 3],
        axis: [0.0, 2.0, 0.0],
        range: None,
        damping: 0.0,
        stiffness: 0.0,
        armature: 0.0,
        ref_pos: 0.25,
    });
    b.add_actuator(ActuatorDef {
        name: "motor1".to_string(),
        joint_id: j,
        kind: ActuatorKind::Motor,
        gear: 1.0,
        ctrl_range: Some((-1.0, 1.0)),
    });
    let model = b.build().expect("valid model");
    assert_eq!(model.body_id("link1"), Some(1));
    assert_eq!(model.joint_id("hinge1"), Some(0));
    assert_eq!(model.actuator_id("motor1"), Some(0));
    assert_eq!((model.nq, model.nv, model.nu), (1, 1, 1));
    assert_eq!(model.qpos0, vec![0.25]);
    assert!((model.joints[0].axis[1] - 1.0).abs() < 1e-12);
}
