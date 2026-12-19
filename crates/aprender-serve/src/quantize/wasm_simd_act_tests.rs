use super::*;

#[test]
fn test_compute_symmetric_q8_scale_normal_and_zero() {
    let (s, inv) = compute_symmetric_q8_scale(127.0);
    assert!((s - 1.0).abs() < 1e-6 && (inv - 1.0).abs() < 1e-6);
    let (sz, invz) = compute_symmetric_q8_scale(0.0);
    assert!((sz - 1.0 / 127.0).abs() < 1e-6 && (invz - 127.0).abs() < 1e-4);
    // Exact boundary 1e-10 falls into floor branch (kills > vs >= mutant)
    let (sb, invb) = compute_symmetric_q8_scale(1e-10);
    assert!((sb - 1.0 / 127.0).abs() < 1e-6 && (invb - 127.0).abs() < 1e-4);
    let (st, invt) = compute_symmetric_q8_scale(1e-12);
    assert!((st - 1.0 / 127.0).abs() < 1e-6 && (invt - 127.0).abs() < 1e-4);
}

#[test]
fn test_compute_symmetric_q8_scale_roundtrip() {
    for max_abs in [0.001f32, 0.5, 3.14, 42.0, 1000.0] {
        let (s, inv) = compute_symmetric_q8_scale(max_abs);
        assert!((s * inv - 1.0).abs() < 1e-5 && (max_abs * inv - 127.0).abs() < 1e-3);
    }
}
