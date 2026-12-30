use super::*;
use crate::spatial::m3_mul_vec;

#[test]
fn quat_rotate_matches_mat3() {
    let q = Quat::from_axis_angle([1.0, 2.0, -0.5], 1.23).expect("valid quat");
    let v = [0.7, -1.4, 2.1];
    let r1 = q.rotate_vec(v);
    let r2 = m3_mul_vec(q.to_mat3(), v);
    for i in 0..3 {
        assert!((r1[i] - r2[i]).abs() < 1e-12);
    }
}

#[test]
fn quat_normalize_rejects_zero_and_nan() {
    assert!(matches!(
        Quat::new(0.0, 0.0, 0.0, 0.0).normalize(),
        Err(PhysicsError::InvalidConfig(_))
    ));
    assert!(matches!(
        Quat::new(f64::NAN, 0.0, 0.0, 0.0).normalize(),
        Err(PhysicsError::NonFinite(_))
    ));
    let nan_q = Quat::new(f64::NAN, 0.0, 0.0, 0.0).normalized_unit();
    assert!(nan_q.w.is_nan());
}

#[test]
fn quat_integrate_omega_preserves_unit_norm() {
    let mut q = Quat::IDENTITY;
    for _ in 0..1000 {
        q = q.integrate_omega([1.3, -0.8, 2.1], 0.002).expect("step");
    }
    let norm = (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    assert!((norm - 1.0).abs() < 1e-12);
}
