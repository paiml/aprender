use super::*;
use crate::model::{ActuatorDef, ActuatorKind, BodyDef, JointDef, JointKind, PhysicsModelBuilder};
use crate::spatial::SpatialInertia;

fn sample_model() -> PhysicsModel {
    let mut b = PhysicsModelBuilder::new("state_test");
    let link = b.add_body(BodyDef {
        name: "link".to_string(),
        parent: 0,
        pos: [0.0, 0.0, 1.0],
        quat: Quat::IDENTITY,
        inertia: SpatialInertia::from_sphere(1.0, 0.1).expect("inertia"),
    });
    let j = b.add_joint(JointDef {
        name: "hinge".to_string(),
        body_id: link,
        kind: JointKind::Hinge,
        pos: [0.0; 3],
        axis: [0.0, 1.0, 0.0],
        range: None,
        damping: 0.0,
        stiffness: 0.0,
        armature: 0.0,
        ref_pos: 0.5,
    });
    b.add_actuator(ActuatorDef {
        name: "motor".to_string(),
        joint_id: j,
        kind: ActuatorKind::Motor,
        gear: 1.0,
        ctrl_range: None,
    });
    b.build().expect("valid model")
}

#[test]
fn state_new_zeroed_and_reset_buffers_match_model_dims() {
    let model = sample_model();
    let mut state = PhysicsState::new_zeroed(&model);
    assert_eq!(state.qpos, vec![0.5]);
    assert_eq!(state.qvel.len(), model.nv);
    assert_eq!(state.ctrl.len(), model.nu);
    assert_eq!(state.xpos.len(), model.bodies.len());
    assert_eq!(state.xquat.len(), model.bodies.len());

    state.time = 3.5;
    state.qpos[0] = 2.0;
    state.qvel[0] = -1.0;
    state.ctrl[0] = 4.0;
    state.kinetic_energy = 10.0;
    state.reset_buffers(&model);

    assert_eq!(state.time, 0.0);
    assert_eq!(state.qpos, vec![0.5]);
    assert_eq!(state.qvel, vec![0.0]);
    assert_eq!(state.ctrl, vec![0.0]);
    assert_eq!(state.kinetic_energy, 0.0);
    assert!(state.contacts.is_empty());
}

#[test]
fn state_new_and_reset_update_fk_and_energies_and_fail_closed() {
    let model = sample_model();
    let mut state = PhysicsState::new(&model).expect("state new");
    assert!((state.xpos[1][2] - 1.0).abs() < 1e-12);
    assert!(state.potential_energy.is_finite());

    state.qpos[0] = 1.5;
    state.reset(&model).expect("reset");
    assert_eq!(state.qpos, vec![0.5]);
    assert!((state.xpos[1][2] - 1.0).abs() < 1e-12);

    // Corrupt model.qpos0 directly to verify fail-closed error propagation (no silent swallowing).
    let mut bad_model = model;
    bad_model.qpos0[0] = f64::NAN;
    assert!(PhysicsState::new(&bad_model).is_err());
    assert!(state.reset(&bad_model).is_err());
}
