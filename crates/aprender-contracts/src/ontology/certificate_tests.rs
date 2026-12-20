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
fn untainted_proof_bundle_achieves_proven_and_total_files_counts_every_stratum() {
    let b = sample_bundle(true, false, false);
    assert!(!b.has_tcb_escapes());
    assert_eq!(b.total_files(), 3);
    assert_eq!(sample_bundle(false, true, false).total_files(), 3);
    assert_eq!(sample_bundle(false, false, true).total_files(), 3);
    assert_eq!(sample_bundle(true, true, true).total_files(), 5);

    let c1 = VerdictCertificate::build(
        "foo",
        "deadbeef",
        Verdict::Pass,
        true,
        vec![],
        &[],
        b.clone(),
        true,
    );
    let c2 =
        VerdictCertificate::build("foo", "deadbeef", Verdict::Pass, true, vec![], &[], b, true);
    assert_eq!(c1.schema, "pv-verdict-cert/v1");
    assert_eq!(c1.strength, CertStrength::Proven);
    assert_eq!(c1.verdict, "Pass");
    assert_eq!(c1.cert_sha256.len(), 64);
    assert_eq!(c1.cert_sha256, c2.cert_sha256);
}

#[test]
fn approved_axioms_and_tcb_escapes_cap_strength_while_unapproved_declines() {
    // Unapproved axiom on Pass MUST decline with Reason::UnapprovedAxiom!
    let unapproved = VerdictCertificate::build(
        "foo",
        "deadbeef",
        Verdict::Pass,
        true,
        vec!["ffi_extern:libcuda".into()],
        &[],
        sample_bundle(true, false, false),
        false,
    );
    assert_eq!(unapproved.strength, CertStrength::Declined);
    assert_eq!(unapproved.verdict, "Unknown(UnapprovedAxiom)");

    // Approved axiom caps strength at VerifiedForeign and deduplicates/sorts.
    let with_axiom = VerdictCertificate::build(
        "foo",
        "deadbeef",
        Verdict::Pass,
        true,
        vec!["ffi_extern:libcuda".into(), "ffi_extern:libcuda".into()],
        &["ffi_extern:libcuda"],
        sample_bundle(true, false, false),
        false,
    );
    assert_eq!(with_axiom.strength, CertStrength::VerifiedForeign);
    assert_eq!(with_axiom.verdict, "Pass");
    assert_eq!(with_axiom.axioms, vec!["ffi_extern:libcuda"]);

    let with_trusted = VerdictCertificate::build(
        "foo",
        "deadbeef",
        Verdict::Pass,
        true,
        vec![],
        &[],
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
        &[],
        sample_bundle(true, false, true),
        false,
    );
    assert_eq!(with_foreign.strength, CertStrength::VerifiedForeign);
}

#[test]
fn cold_clean_guard_and_verdict_mapping_pin_every_branch() {
    let static_cert = VerdictCertificate::build(
        "df",
        "cafe",
        Verdict::Pass,
        true,
        vec![],
        &[],
        sample_bundle(false, false, false),
        true,
    );
    assert_eq!(static_cert.strength, CertStrength::VerifiedStatic);

    // Warm cache (clean=false) with require_cold_clean=true declines with UncleanCache.
    let unclean = VerdictCertificate::build(
        "df",
        "cafe",
        Verdict::Pass,
        false,
        vec![],
        &[],
        sample_bundle(false, false, false),
        true,
    );
    assert_eq!(unclean.strength, CertStrength::Declined);
    assert_eq!(unclean.verdict, "Unknown(UncleanCache)");

    // Warm cache with require_cold_clean=false stays Pass (kills && -> ||).
    let warm_allowed = VerdictCertificate::build(
        "df",
        "cafe",
        Verdict::Pass,
        false,
        vec![],
        &[],
        sample_bundle(false, false, false),
        false,
    );
    assert_eq!(warm_allowed.strength, CertStrength::VerifiedStatic);
    assert_eq!(warm_allowed.verdict, "Pass");

    // Fail with require_cold_clean=true and clean=false MUST remain Fail (kills removing verdict==Pass).
    let fail_dirty = VerdictCertificate::build(
        "df",
        "cafe",
        Verdict::Fail,
        false,
        vec!["unapproved".into()],
        &[],
        sample_bundle(true, false, false),
        true,
    );
    assert_eq!(fail_dirty.strength, CertStrength::Failed);
    assert_eq!(fail_dirty.verdict, "Fail");
}

#[test]
fn cert_digest_sensitive_to_every_field_and_order_independent_for_axioms() {
    let b = sample_bundle(false, false, false);
    let base = VerdictCertificate::build(
        "x",
        "a",
        Verdict::Pass,
        true,
        vec!["ax1".into(), "ax2".into()],
        &["ax1", "ax2"],
        b.clone(),
        false,
    );
    let reversed = VerdictCertificate::build(
        "x",
        "a",
        Verdict::Pass,
        true,
        vec!["ax2".into(), "ax1".into()],
        &["ax1", "ax2"],
        b.clone(),
        false,
    );
    assert_eq!(base.cert_sha256, reversed.cert_sha256);

    let diff_id = VerdictCertificate::build(
        "y",
        "a",
        Verdict::Pass,
        true,
        vec!["ax1".into(), "ax2".into()],
        &["ax1", "ax2"],
        b.clone(),
        false,
    );
    let diff_art = VerdictCertificate::build(
        "x",
        "b",
        Verdict::Pass,
        true,
        vec!["ax1".into(), "ax2".into()],
        &["ax1", "ax2"],
        b.clone(),
        false,
    );
    let diff_verdict = VerdictCertificate::build(
        "x",
        "a",
        Verdict::Fail,
        true,
        vec!["ax1".into(), "ax2".into()],
        &["ax1", "ax2"],
        b.clone(),
        false,
    );
    let diff_clean = VerdictCertificate::build(
        "x",
        "a",
        Verdict::Pass,
        false,
        vec!["ax1".into(), "ax2".into()],
        &["ax1", "ax2"],
        b.clone(),
        false,
    );
    let diff_ax = VerdictCertificate::build(
        "x",
        "a",
        Verdict::Pass,
        true,
        vec!["ax1".into()],
        &["ax1", "ax2"],
        b,
        false,
    );
    assert_ne!(base.cert_sha256, diff_id.cert_sha256);
    assert_ne!(base.cert_sha256, diff_art.cert_sha256);
    assert_ne!(base.cert_sha256, diff_verdict.cert_sha256);
    assert_ne!(base.cert_sha256, diff_clean.cert_sha256);
    assert_ne!(base.cert_sha256, diff_ax.cert_sha256);

    // Mutating any ProofUnitBundle stratum or strength MUST change cert_sha256.
    let mut b_spec = sample_bundle(false, false, false);
    b_spec.spec.push("contracts/extra.yaml".into());
    let mut b_impl = sample_bundle(false, false, false);
    b_impl.impl_files.push("src/extra.rs".into());
    let b_proof = sample_bundle(true, false, false);
    let b_trusted = sample_bundle(false, true, false);
    let b_foreign = sample_bundle(false, false, true);
    for (label, b_mod) in [
        ("spec", b_spec),
        ("impl_files", b_impl),
        ("proof", b_proof),
        ("trusted", b_trusted),
        ("foreign", b_foreign),
    ] {
        let c_mod = VerdictCertificate::build(
            "x",
            "a",
            Verdict::Pass,
            true,
            vec!["ax1".into(), "ax2".into()],
            &["ax1", "ax2"],
            b_mod,
            false,
        );
        assert_ne!(
            base.cert_sha256, c_mod.cert_sha256,
            "mutating bundle.{label} must change cert_sha256"
        );
    }
}

#[test]
fn run_lint_populates_verdict_certificate() {
    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    let cfg = crate::lint::LintConfig::new(&cdir, None, 0.0);
    let rep = crate::lint::run_lint(&cfg);
    let cert = rep
        .verdict_certificate
        .as_ref()
        .expect("run_lint must populate verdict_certificate");
    assert_eq!(cert.schema, CERT_SCHEMA);
    assert_eq!(cert.cert_sha256.len(), 64);
    assert_eq!(cert.entity_id, cdir.display().to_string());
}

#[test]
fn run_lint_warm_cache_hit_downgrades_verdict_certificate_to_unclean_cache() {
    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    std::fs::write(
        cdir.join("k-v1.yaml"),
        "metadata:\n  version: \"1.0.0\"\n  description: \"k\"\n  kind: schema\n  references:\n    - \"Ref 2026\"\nequations:\n  f:\n    formula: \"y = x\"\nproof_obligations:\n  - type: invariant\n    property: \"y == x\"\nfalsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\n    if_fails: \"fail\"\n",
    )
    .unwrap();
    let cfg = crate::lint::LintConfig::new(&cdir, None, 0.0);
    let r1 = crate::lint::run_lint(&cfg);
    let cert1 = r1.verdict_certificate.as_ref().unwrap();
    assert!(cert1.clean, "cold run must be clean: {cert1:?}");
    assert_eq!(
        cert1.verdict, "Pass",
        "cold run on valid contract must certify Pass: {r1:?}"
    );
    assert_eq!(cert1.strength, CertStrength::VerifiedStatic);
    let mut r2 = crate::lint::run_lint(&cfg);
    assert!(r2.cache_stats.hits > 0, "second run must hit cache");
    // Re-arming (as CLI `pv lint` does) preserves ONT-6 `report.verdict == Pass` & `report.passed == true`
    // while keeping the strict release `verdict_certificate` declined (`Unknown(UncleanCache)`).
    r2.arm(&crate::ontology::arming::ArmedGates::default_set());
    let cert2 = r2.verdict_certificate.as_ref().unwrap();
    assert!(r2.passed, "ONT-6 legacy passed flag remains unchanged");
    assert_eq!(r2.verdict, Verdict::Pass);
    let json2 = serde_json::to_string(&r2).unwrap();
    assert!(
        json2.contains("\"passed\":true"),
        "JSON passed stays true matching ONT-6 report.passed: {json2}"
    );
    let tdir = dir.path().join("trend");
    let snap_path = crate::lint::trend::record_snapshot(&tdir, &r2, 1).unwrap();
    let snap_raw = std::fs::read_to_string(&snap_path).unwrap();
    assert!(
        snap_raw.contains("\"passed\": true"),
        "TrendSnapshot.passed must match ONT-6 report.passed on warm-cache run: {snap_raw}"
    );
    assert!(!cert2.clean, "warm cache run must mark certificate unclean");
    assert_eq!(cert2.verdict, "Unknown(UncleanCache)");
    assert_eq!(cert2.strength, CertStrength::Declined);

    // Cold --no-cache run on the same warm directory produces a clean VerifiedStatic certificate
    let mut cfg_cold = crate::lint::LintConfig::new(&cdir, None, 0.0);
    cfg_cold.no_cache = true;
    let r3 = crate::lint::run_lint(&cfg_cold);
    let cert3 = r3.verdict_certificate.as_ref().unwrap();
    assert!(cert3.clean, "--no-cache run must certify clean");
    assert_eq!(cert3.verdict, "Pass");
    assert_eq!(cert3.strength, CertStrength::VerifiedStatic);

    // Re-arming with an empty armed set MUST rebuild verdict_certificate from Pass -> Unknown(NotArmed)
    // and preserve entity_id, artifact_sha256, bundle.spec, and axioms (kills c.axioms.clone() -> Vec::new())
    let mut r3_rearmed = r3;
    r3_rearmed
        .verdict_certificate
        .as_mut()
        .unwrap()
        .axioms
        .push("custom::axiom".to_string());
    r3_rearmed.arm(&crate::ontology::arming::ArmedGates::new(Vec::new()));
    let cert3_after = r3_rearmed.verdict_certificate.as_ref().unwrap();
    assert_eq!(cert3_after.verdict, "Unknown(NotArmed)");
    assert_eq!(cert3_after.strength, CertStrength::Declined);
    assert_eq!(cert3_after.entity_id, cdir.display().to_string());
    assert_eq!(cert3_after.artifact_sha256, "contracts:1");
    assert_eq!(cert3_after.bundle.spec, vec!["k-v1".to_string()]);
    assert_eq!(cert3_after.axioms, vec!["custom::axiom".to_string()]);
}
