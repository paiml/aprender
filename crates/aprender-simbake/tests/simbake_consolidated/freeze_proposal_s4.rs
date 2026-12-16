use aprender_simbake::{
    evaluate_freeze_proposal, verify_f15_cross_arch, ArchDigestRecord, FreezeProposal,
};

const DIGEST_A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const DIGEST_B: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

fn rec(arch: &str, digest: &str) -> ArchDigestRecord {
    ArchDigestRecord {
        arch: arch.to_string(),
        host: format!("{arch}-box"),
        scene_sha256: digest.to_string(),
        byte_size: 4096,
    }
}

#[test]
fn valid_x86_64_and_aarch64_matching_digests_pass() {
    let records = vec![rec("x86_64", DIGEST_A), rec("aarch64", DIGEST_A)];
    let shared = verify_f15_cross_arch(&records).expect("matching digests should pass");
    assert_eq!(shared, DIGEST_A);

    let proposal = FreezeProposal {
        profile_version: "1".to_string(),
        f9_max_proj_err: 0.0,
        records,
    };
    evaluate_freeze_proposal(&proposal).expect("valid freeze proposal should pass");
}

#[test]
fn refuses_missing_aarch64() {
    let records = vec![rec("x86_64", DIGEST_A)];
    let err = verify_f15_cross_arch(&records).expect_err("missing aarch64 should fail");
    assert!(err.contains("aarch64"), "unexpected error: {err}");
}

#[test]
fn refuses_mismatched_x86_64_vs_aarch64_digest() {
    let records = vec![rec("x86_64", DIGEST_A), rec("aarch64", DIGEST_B)];
    let err = verify_f15_cross_arch(&records).expect_err("mismatched digests should fail");
    assert!(err.contains("x86_64") && err.contains("aarch64"), "{err}");
    assert!(err.contains(DIGEST_A) && err.contains(DIGEST_B), "{err}");
}

#[test]
fn refuses_non_hex_digest() {
    let bad = "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz";
    let records = vec![rec("x86_64", bad), rec("aarch64", bad)];
    let err = verify_f15_cross_arch(&records).expect_err("non-hex digest should fail");
    assert!(err.contains("x86_64"), "unexpected error: {err}");
}

#[test]
fn refuses_wrong_profile_version() {
    let proposal = FreezeProposal {
        profile_version: "2".to_string(),
        f9_max_proj_err: 1e-6,
        records: vec![rec("x86_64", DIGEST_A), rec("aarch64", DIGEST_A)],
    };
    let err = evaluate_freeze_proposal(&proposal).expect_err("wrong profile_version should fail");
    assert!(err.contains("profile_version"), "unexpected error: {err}");
}

#[test]
fn refuses_non_finite_f9_max_proj_err() {
    for bad_err in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1] {
        let proposal = FreezeProposal {
            profile_version: "1".to_string(),
            f9_max_proj_err: bad_err,
            records: vec![rec("x86_64", DIGEST_A), rec("aarch64", DIGEST_A)],
        };
        let err =
            evaluate_freeze_proposal(&proposal).expect_err("non-finite/negative err should fail");
        assert!(err.contains("f9_max_proj_err"), "unexpected error: {err}");
    }
}

#[test]
fn evaluate_freeze_proposal_rejects_f15_mismatch_when_other_fields_valid() {
    let proposal = FreezeProposal {
        profile_version: "1".to_string(),
        f9_max_proj_err: 1e-6,
        records: vec![rec("x86_64", DIGEST_A), rec("aarch64", DIGEST_B)],
    };
    let err = evaluate_freeze_proposal(&proposal).expect_err("F-15 mismatch must fail D39 gate");
    assert!(
        err.contains("x86_64") && err.contains("aarch64"),
        "unexpected error: {err}"
    );
}

#[test]
fn refuses_bad_length_and_uppercase_sha256_digests() {
    let short_63 = "a".repeat(63);
    let long_65 = "a".repeat(65);
    let upper_64 = "A".repeat(64);
    for bad in [&short_63, &long_65, &upper_64] {
        let records = vec![rec("x86_64", bad), rec("aarch64", DIGEST_A)];
        assert!(
            verify_f15_cross_arch(&records).is_err(),
            "must reject digest {bad}"
        );
    }
}
