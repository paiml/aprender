use super::*;

fn sample_bundle(proof: bool, trusted: bool, foreign: bool) -> ProofUnitBundle {
    ProofUnitBundle {
        spec: vec!["contracts/foo-v1.yaml".into()],
        impl_files: vec!["src/foo.rs".into()],
        proof: if proof {
            vec!["lean/Foo.lean".into()]
        } else {
            vec![]
        },
        trusted: if trusted {
            vec!["src/unsafe_ffi.rs".into()]
        } else {
            vec![]
        },
        foreign: if foreign {
            vec!["plugins/pv-verify-mp4".into()]
        } else {
            vec![]
        },
    }
}

#[test]
fn untainted_proof_bundle_achieves_proven_and_deterministic_digest() {
    let b = sample_bundle(true, false, false);
    assert!(!b.has_tcb_escapes());
    assert_eq!(b.total_files(), 3);
    let c1 = VerdictCertificate::build(
        "foo",
        "deadbeef",
        Verdict::Pass,
        true,
        vec![],
        b.clone(),
        true,
    );
    let c2 = VerdictCertificate::build("foo", "deadbeef", Verdict::Pass, true, vec![], b, true);
    assert_eq!(c1.schema, CERT_SCHEMA);
    assert_eq!(c1.strength, CertStrength::Proven);
    assert_eq!(c1.verdict, "Pass");
    assert_eq!(c1.cert_sha256.len(), 64);
    assert_eq!(c1.cert_sha256, c2.cert_sha256);
}

#[test]
fn axioms_or_tcb_escapes_cap_strength_at_verified_foreign() {
    let with_axiom = VerdictCertificate::build(
        "foo",
        "deadbeef",
        Verdict::Pass,
        true,
        vec!["ffi_extern:libcuda".into(), "ffi_extern:libcuda".into()],
        sample_bundle(true, false, false),
        false,
    );
    assert_eq!(with_axiom.strength, CertStrength::VerifiedForeign);
    assert_eq!(with_axiom.axioms, vec!["ffi_extern:libcuda"]);

    let with_trusted = VerdictCertificate::build(
        "foo",
        "deadbeef",
        Verdict::Pass,
        true,
        vec![],
        sample_bundle(true, true, false),
        false,
    );
    assert_eq!(with_trusted.strength, CertStrength::VerifiedForeign);

    let with_foreign = VerdictCertificate::build(
        "foo",
        "deadbeef",
        Verdict::Pass,
        true,
        vec![],
        sample_bundle(true, false, true),
        false,
    );
    assert_eq!(with_foreign.strength, CertStrength::VerifiedForeign);
}

#[test]
fn static_without_proof_is_verified_static_and_unclean_cache_declines_when_required() {
    let static_cert = VerdictCertificate::build(
        "df",
        "cafe",
        Verdict::Pass,
        true,
        vec![],
        sample_bundle(false, false, false),
        true,
    );
    assert_eq!(static_cert.strength, CertStrength::VerifiedStatic);

    // Warm cache (clean=false) with require_cold_clean=true MUST decline with UncleanCache.
    let unclean = VerdictCertificate::build(
        "df",
        "cafe",
        Verdict::Pass,
        false,
        vec![],
        sample_bundle(false, false, false),
        true,
    );
    assert_eq!(unclean.strength, CertStrength::Declined);
    assert_eq!(unclean.verdict, "Unknown(UncleanCache)");

    // Fail and Unknown(UnapprovedAxiom) map honestly.
    let fail = VerdictCertificate::build(
        "df",
        "cafe",
        Verdict::Fail,
        true,
        vec![],
        sample_bundle(true, false, false),
        true,
    );
    assert_eq!(fail.strength, CertStrength::Failed);

    let unapproved = VerdictCertificate::build(
        "df",
        "cafe",
        Verdict::Unknown(Reason::UnapprovedAxiom),
        true,
        vec![],
        sample_bundle(true, false, false),
        true,
    );
    assert_eq!(unapproved.strength, CertStrength::Declined);
    assert_eq!(unapproved.verdict, "Unknown(UnapprovedAxiom)");
}

#[test]
fn cert_digest_changes_when_clean_or_axioms_change() {
    let b = sample_bundle(false, false, false);
    let c_clean =
        VerdictCertificate::build("x", "a", Verdict::Pass, true, vec![], b.clone(), false);
    let c_dirty =
        VerdictCertificate::build("x", "a", Verdict::Pass, false, vec![], b.clone(), false);
    let c_ax =
        VerdictCertificate::build("x", "a", Verdict::Pass, true, vec!["ax".into()], b, false);
    assert_ne!(c_clean.cert_sha256, c_dirty.cert_sha256);
    assert_ne!(c_clean.cert_sha256, c_ax.cert_sha256);
}
