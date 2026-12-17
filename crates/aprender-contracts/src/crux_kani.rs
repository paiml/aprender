//! Contract validators and Kani harnesses for `contracts/crux-magnitude-measurement-v1.yaml`.

/// Validates a CRUX measured baseline.
#[must_use]
pub fn validate_crux_baseline(trials: u32, synthetic: bool, derived: bool, value: f64) -> bool {
    trials >= 10 && !synthetic && !derived && value.is_finite() && value > 0.0
}

/// Validates a non-zero 40-char lowercase hexadecimal commit SHA.
#[must_use]
pub fn validate_commit_sha(bytes: &[u8]) -> bool {
    bytes.len() == 40
        && bytes.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && bytes.iter().any(|&b| b != b'0')
}

#[cfg(kani)]
#[kani::proof]
fn verify_crux_measured_baseline_bounds() {
    let (t, s, d, v) = (kani::any(), kani::any(), kani::any(), kani::any());
    let ok = validate_crux_baseline(t, s, d, v);
    assert_eq!(ok, t >= 10 && !s && !d && v.is_finite() && v > 0.0);
}

#[cfg(kani)]
#[kani::proof]
fn verify_crux_commit_sha_pin() {
    let bytes: [u8; 40] = kani::any();
    let ok = validate_commit_sha(&bytes);
    assert!(!(ok && bytes.iter().all(|&b| b == b'0')));
    assert!(!(ok && bytes.iter().any(u8::is_ascii_uppercase)));
}
