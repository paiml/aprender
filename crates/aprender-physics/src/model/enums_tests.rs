use super::*;

#[test]
fn joint_kind_dimensions() {
    assert_eq!((JointKind::Free.nq(), JointKind::Free.nv()), (7, 6));
    assert_eq!((JointKind::Ball.nq(), JointKind::Ball.nv()), (4, 3));
    assert_eq!((JointKind::Hinge.nq(), JointKind::Hinge.nv()), (1, 1));
    assert_eq!((JointKind::Slide.nq(), JointKind::Slide.nv()), (1, 1));
}

#[test]
fn solver_defaults_are_finite_and_positive() {
    let sr = SolRef::default();
    assert!(sr.timeconst > 0.0 && sr.dampratio > 0.0);
    let si = SolImp::default();
    assert!(si.dmin > 0.0 && si.dmax >= si.dmin && si.width > 0.0);
}
