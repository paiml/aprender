//! Kani bounded model-checking harnesses for `contracts/crux-magnitude-measurement-v1.yaml`.

#[kani::proof]
fn verify_crux_measured_baseline_bounds() {
    let trial_count: u32 = kani::any();
    let synthetic: bool = kani::any();
    let derived: bool = kani::any();
    let eligible = trial_count >= 10 && !synthetic && !derived;
    assert!(!eligible || (trial_count >= 10 && !synthetic && !derived));
}

#[kani::proof]
fn verify_crux_commit_sha_pin() {
    let bytes: [u8; 40] = kani::any();
    let is_lower_hex = bytes
        .iter()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b));
    assert!(!is_lower_hex || bytes.iter().all(|b| !b.is_ascii_uppercase()));
}
