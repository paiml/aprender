use super::*;
use crate::model::{BodyDef, JointDef, JointKind, PhysicsModelBuilder};
use crate::spatial::{Quat, SpatialInertia};

#[test]
fn cholesky_factor_and_solve_spd() {
    let a = vec![vec![4.0, 2.0], vec![2.0, 3.0]];
    let l = cholesky_factor(&a).expect("spd");
    let x = cholesky_solve(&l, &[8.0, 8.0]).expect("solve");
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 2.0).abs() < 1e-12);

    let singular = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
    assert!(matches!(
        cholesky_factor(&singular),
        Err(PhysicsError::SingularMatrix(_))
    ));
}

#[test]
fn crba_produces_symmetric_positive_definite_mass_matrix() {
    let mut b = PhysicsModelBuilder::new("pendulum");
    let link = b.add_body(BodyDef {
        name: "link1".to_string(),
        parent: 0,
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        inertia: SpatialInertia::new(
            1.5,
            [0.0, 0.0, -0.5],
            [[0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.01]],
        )
        .expect("inertia"),
    });
    b.add_joint(JointDef {
        name: "j1".to_string(),
        body_id: link,
        kind: JointKind::Hinge,
        pos: [0.0; 3],
        axis: [0.0, 1.0, 0.0],
        range: None,
        damping: 0.0,
        stiffness: 0.0,
        armature: 0.05,
        ref_pos: 0.0,
    });
    let model = b.build().expect("model");
    let state = PhysicsState::new_zeroed(&model);
    let m = crba(&model, &state).expect("crba");
    // I_yy + m * L^2 + armature = 0.02 + 1.5 * 0.25 + 0.05 = 0.445
    assert!((m[0][0] - 0.445).abs() < 1e-12);
    assert!(cholesky_factor(&m).is_ok());
}
