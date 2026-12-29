use super::*;
use crate::model::{ActuatorDef, BodyDef, JointDef, PhysicsModelBuilder};
use crate::spatial::{Quat, SpatialInertia};

#[test]
fn rne_gravity_torque_matches_analytic_pendulum() {
    let mut b = PhysicsModelBuilder::new("pendulum");
    b.gravity([0.0, 0.0, -9.81]);
    let link = b.add_body(BodyDef {
        name: "link1".to_string(),
        parent: 0,
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        inertia: SpatialInertia::new(
            2.0,
            [0.0, 0.0, -1.0],
            [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]],
        )
        .expect("inertia"),
    });
    let j = b.add_joint(JointDef {
        name: "h1".to_string(),
        body_id: link,
        kind: JointKind::Hinge,
        pos: [0.0; 3],
        axis: [0.0, 1.0, 0.0],
        range: None,
        damping: 0.5,
        stiffness: 2.0,
        armature: 0.0,
        ref_pos: 0.0,
    });
    b.add_actuator(ActuatorDef {
        name: "m1".to_string(),
        joint_id: j,
        kind: ActuatorKind::Motor,
        gear: 3.0,
        ctrl_range: Some((-1.0, 1.0)),
    });
    let model = b.build().expect("model");
    let mut state = PhysicsState::new_zeroed(&model);
    state.qpos[0] = std::f64::consts::FRAC_PI_2;
    state.qvel[0] = 1.0;
    state.ctrl[0] = 2.0; // Clamped to 1.0 -> motor torque = 3.0

    let bias = rne(&model, &state, &[0.0]).expect("rne");
    // At q = pi/2 about +Y, COM (0,0,-1) rotates to (-1,0,0); gravity torque is +m*g*L = 19.62.
    assert!((bias[0].abs() - 19.62).abs() < 1e-10);

    let tau = compute_actuator_forces(&model, &state).expect("actuators");
    let expected = 3.0 - 0.5 * 1.0 - 2.0 * std::f64::consts::FRAC_PI_2;
    assert!((tau[0] - expected).abs() < 1e-12);
}
