use super::*;
use crate::model::{SolImp, SolRef};
use crate::spatial::Quat;

#[test]
fn validate_geoms_rejects_bad_rgba_and_negative_friction() {
    let mut g = vec![GeomDef {
        name: "bad_rgba".to_string(),
        body_id: 0,
        shape: GeomShape::Sphere { radius: 0.1 },
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        friction: [0.5, 0.0, 0.0],
        solref: SolRef::default(),
        solimp: SolImp::default(),
        rgba: [1.5, 0.0, 0.0, 1.0],
        contype: 1,
        conaffinity: 1,
    }];
    assert!(matches!(
        validate_geoms(&mut g, 1),
        Err(PhysicsError::InvalidConfig(_))
    ));

    g[0].rgba = [0.5, 0.5, 0.5, 1.0];
    g[0].friction[0] = -0.1;
    assert!(matches!(
        validate_geoms(&mut g, 1),
        Err(PhysicsError::InvalidConfig(_))
    ));
}

#[test]
fn validate_actuators_and_tendons_reject_out_of_bounds_joint() {
    let acts = vec![ActuatorDef {
        name: "m".to_string(),
        joint_id: 2,
        kind: ActuatorKind::Motor,
        gear: 1.0,
        ctrl_range: None,
    }];
    assert!(matches!(
        validate_actuators(&acts, 1),
        Err(PhysicsError::InvalidConfig(_))
    ));

    let tendons = vec![TendonDef {
        name: "t".to_string(),
        joint_coefs: vec![(1, 0.5)],
    }];
    assert!(matches!(
        validate_tendons(&tendons, 1),
        Err(PhysicsError::InvalidConfig(_))
    ));
}
