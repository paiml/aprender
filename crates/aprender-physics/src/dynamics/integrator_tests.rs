use super::*;
use crate::dynamics::total_energy;
use crate::model::{BodyDef, JointDef, PhysicsModelBuilder};
use crate::spatial::{m3_mul_vec, SpatialInertia};

fn build_single_pendulum(integrator: Integrator, dt: f64) -> PhysicsModel {
    let mut b = PhysicsModelBuilder::new("pendulum");
    b.timestep(dt);
    b.gravity([0.0, 0.0, -9.81]);
    b.integrator(integrator);

    let inertia = SpatialInertia::new(
        1.0,
        [0.0, 0.0, -1.0],
        [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]],
    )
    .expect("inertia");
    let link = b.add_body(BodyDef {
        name: "link1".to_string(),
        parent: 0,
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        inertia,
    });
    b.add_joint(JointDef {
        name: "hinge1".to_string(),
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
    b.build().expect("pendulum model")
}

#[test]
fn dexp_inv_so3_zero_and_rejects_large_angle() {
    let w = [0.4, -0.7, 1.2];
    let out = dexp_inv_so3([0.0; 3], w).expect("zero u");
    for i in 0..3 {
        assert!((out[i] - w[i]).abs() < 1e-12);
    }
    assert!(matches!(
        dexp_inv_so3([std::f64::consts::TAU, 0.0, 0.0], w),
        Err(PhysicsError::InvalidConfig(_))
    ));
}

#[test]
fn pendulum_rk4_energy_conservation() {
    let model = build_single_pendulum(Integrator::Rk4, 0.002);
    let mut state = PhysicsState::new(&model).expect("state");
    state.qpos[0] = 1.2;
    forward_kinematics(&model, &mut state).expect("fk");
    let e0 = total_energy(&model, &state);

    for _ in 0..1000 {
        step(&model, &mut state).expect("step");
    }
    let e1 = total_energy(&model, &state);
    assert!(
        (e1 - e0).abs() < 1e-6,
        "energy drift too large: e0={e0}, e1={e1}, diff={}",
        (e1 - e0).abs()
    );
}

#[test]
fn free_rigid_body_angular_momentum_conservation() {
    let mut b = PhysicsModelBuilder::new("free_tumble");
    b.timestep(0.001);
    b.gravity([0.0, 0.0, 0.0]);
    b.integrator(Integrator::Rk4);

    let inertia = SpatialInertia::new(
        2.0,
        [0.0; 3],
        [[0.15, 0.0, 0.0], [0.0, 0.35, 0.0], [0.0, 0.0, 0.55]],
    )
    .expect("inertia");
    let body = b.add_body(BodyDef {
        name: "box".to_string(),
        parent: 0,
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        inertia,
    });
    b.add_joint(JointDef {
        name: "free".to_string(),
        body_id: body,
        kind: JointKind::Free,
        pos: [0.0; 3],
        axis: [0.0, 0.0, 1.0],
        range: None,
        damping: 0.0,
        stiffness: 0.0,
        armature: 0.0,
        ref_pos: 0.0,
    });
    let model = b.build().expect("free model");
    let mut state = PhysicsState::new(&model).expect("state");
    state.qvel = vec![0.5, -0.2, 0.1, 1.2, 0.7, -0.9];
    forward_kinematics(&model, &mut state).expect("fk");

    let ang_mom = |st: &PhysicsState| -> Vec3 {
        let omega_b = [st.qvel[3], st.qvel[4], st.qvel[5]];
        let l_body = m3_mul_vec(inertia.inertia, omega_b);
        st.xquat[1].rotate_vec(l_body)
    };
    let l0 = ang_mom(&state);
    let e0 = total_energy(&model, &state);

    for _ in 0..1000 {
        step(&model, &mut state).expect("step");
    }
    let l1 = ang_mom(&state);
    let e1 = total_energy(&model, &state);
    let l_err = v3_norm([l1[0] - l0[0], l1[1] - l0[1], l1[2] - l0[2]]);
    assert!(l_err < 1e-6, "angular momentum drift: {l_err}");
    assert!(
        (e1 - e0).abs() < 1e-6,
        "kinetic energy drift: {}",
        (e1 - e0).abs()
    );
}

#[test]
fn step_refuses_nan_and_inf() {
    let model = build_single_pendulum(Integrator::SemiImplicitEuler, 0.002);
    let mut state = PhysicsState::new(&model).expect("state");
    state.qpos[0] = f64::NAN;
    assert!(matches!(
        step(&model, &mut state),
        Err(PhysicsError::NonFinite(_))
    ));

    state.reset(&model).expect("reset");
    state.qvel[0] = f64::INFINITY;
    assert!(matches!(
        step(&model, &mut state),
        Err(PhysicsError::NonFinite(_))
    ));

    state.reset(&model).expect("reset");
    state.qfrc_applied[0] = f64::NEG_INFINITY;
    assert!(matches!(
        step(&model, &mut state),
        Err(PhysicsError::NonFinite(_))
    ));
}
