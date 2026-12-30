use super::*;
use crate::dynamics::{cholesky_factor, cholesky_solve, crba, rne};
use crate::model::{BodyDef, Integrator, JointDef, JointKind, PhysicsModelBuilder};
use crate::spatial::{Quat, SpatialInertia};

fn build_double_pendulum() -> PhysicsModel {
    let mut b = PhysicsModelBuilder::new("double_pendulum");
    b.timestep(0.002);
    b.gravity([0.0, 0.0, -9.81]);
    b.integrator(Integrator::Rk4);

    let i1 = SpatialInertia::new(
        1.2,
        [0.0, 0.0, -0.5],
        [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.01]],
    )
    .expect("i1");
    let link1 = b.add_body(BodyDef {
        name: "link1".to_string(),
        parent: 0,
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        inertia: i1,
    });
    b.add_joint(JointDef {
        name: "j1".to_string(),
        body_id: link1,
        kind: JointKind::Hinge,
        pos: [0.0; 3],
        axis: [0.0, 1.0, 0.0],
        range: None,
        damping: 0.0,
        stiffness: 0.0,
        armature: 0.0,
        ref_pos: 0.0,
    });

    let i2 = SpatialInertia::new(
        0.8,
        [0.0, 0.0, -0.4],
        [[0.03, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.01]],
    )
    .expect("i2");
    let link2 = b.add_body(BodyDef {
        name: "link2".to_string(),
        parent: link1,
        pos: [0.0, 0.0, -1.0],
        quat: Quat::IDENTITY,
        inertia: i2,
    });
    b.add_joint(JointDef {
        name: "j2".to_string(),
        body_id: link2,
        kind: JointKind::Hinge,
        pos: [0.0; 3],
        axis: [0.0, 1.0, 0.0],
        range: None,
        damping: 0.0,
        stiffness: 0.0,
        armature: 0.0,
        ref_pos: 0.0,
    });
    b.build().expect("double pendulum")
}

#[test]
fn crba_spd_and_aba_equivalence() {
    let model = build_double_pendulum();
    let mut state = PhysicsState::new(&model).expect("state");
    state.qpos = vec![0.8, -1.1];
    state.qvel = vec![1.3, -0.9];
    let tau = vec![0.7, -0.4];

    let m_mat = crba(&model, &state).expect("crba");
    let l_mat = cholesky_factor(&m_mat).expect("spd cholesky");
    let bias = rne(&model, &state, &[0.0, 0.0]).expect("rne");
    let rhs: Vec<f64> = (0..model.nv).map(|k| tau[k] - bias[k]).collect();
    let qacc_crba = cholesky_solve(&l_mat, &rhs).expect("solve");
    let qacc_aba = aba(&model, &state, &tau).expect("aba");

    for k in 0..model.nv {
        assert!(
            (qacc_crba[k] - qacc_aba[k]).abs() < 1e-10,
            "ABA vs CRBA mismatch at dof {k}: {} vs {}",
            qacc_aba[k],
            qacc_crba[k]
        );
    }
}
