use super::*;

#[test]
fn v3_cross_matches_m3_skew() {
    let a = [1.2, -0.7, 0.5];
    let b = [-0.3, 2.1, -1.4];
    let c1 = v3_cross(a, b);
    let c2 = m3_mul_vec(m3_skew(a), b);
    for i in 0..3 {
        assert!((c1[i] - c2[i]).abs() < 1e-12);
    }
}

#[test]
fn v3_normalize_rejects_zero_and_nan() {
    let u = v3_normalize([3.0, 4.0, 0.0]).expect("unit");
    assert!((v3_norm(u) - 1.0).abs() < 1e-12);
    assert!(matches!(
        v3_normalize([0.0, 0.0, 0.0]),
        Err(PhysicsError::InvalidConfig(_))
    ));
    assert!(matches!(
        v3_normalize([f64::NAN, 1.0, 0.0]),
        Err(PhysicsError::NonFinite(_))
    ));
}

#[test]
fn m3_identity_and_transpose() {
    let m = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
    assert_eq!(m3_mul(m, m3_identity()), m);
    assert_eq!(m3_transpose(m3_transpose(m)), m);
    assert_eq!(m3_add(m, m), m3_scale(m, 2.0));
}
