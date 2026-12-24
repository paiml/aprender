//! Unit and lint-integration tests for `artifact_binding` (PV-ENT-02c).

use super::*;

const HELLO_SHA: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

#[test]
fn verifies_valid_artifact_with_plain_and_prefixed_sha256() {
    let dir = tempfile::tempdir().unwrap();
    let art = dir.path().join("Dockerfile");
    std::fs::write(&art, b"hello").unwrap();

    // No artifact key -> Ok(None)
    assert_eq!(
        verify_contract_artifact(dir.path(), "metadata:\n  kind: dockerfile\n").unwrap(),
        None
    );

    // Artifact without sha256 -> returns computed sha256 + exact byte_len
    let rep = verify_contract_artifact(dir.path(), "artifact: Dockerfile\n")
        .unwrap()
        .expect("some report");
    assert_eq!(rep.sha256, HELLO_SHA);
    assert_eq!(rep.byte_len, 5);
    assert_eq!(rep.path, art);

    // Plain 64-hex sha256 + sha256:-prefixed + `./` relative path all pass
    let plain = format!("artifact: ./Dockerfile\nartifact_sha256: {HELLO_SHA}\n");
    assert_eq!(
        verify_contract_artifact(dir.path(), &plain)
            .unwrap()
            .unwrap()
            .sha256,
        HELLO_SHA
    );
    let prefixed = format!("artifact: Dockerfile\nartifact_sha256: sha256:{HELLO_SHA}\n");
    assert!(verify_contract_artifact(dir.path(), &prefixed).is_ok());
}

#[test]
fn rejects_bad_paths_missing_empty_dir_symlink_and_sha_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("ok.bin"), b"hello").unwrap();
    std::fs::write(dir.path().join("empty.bin"), b"").unwrap();
    std::fs::create_dir(dir.path().join("subdir")).unwrap();

    for (yaml, needle) in [
        ("artifact_sha256: abc\n", "without artifact"),
        ("artifact: ''\n", "non-empty"),
        ("artifact: {}\n", "non-empty"),
        ("artifact: /etc/passwd\n", "safe relative path"),
        ("artifact: ../escape.txt\n", "safe relative path"),
        ("artifact: sub\\file\n", "safe relative path"),
        ("artifact: missing.bin\n", "not readable"),
        ("artifact: empty.bin\n", "empty (0 bytes)"),
        ("artifact: subdir\n", "regular file"),
        ("artifact: ok.bin\nartifact_sha256: 123\n", "must be a string"),
        (
            "artifact: ok.bin\nartifact_sha256: deadbeef\n",
            "64 lowercase hex",
        ),
        (
            "artifact: ok.bin\nartifact_sha256: 2CF24DBA5FB0A30E26E83B2AC5B9E29E1B161E5C1FA7425E73043362938B9824\n",
            "64 lowercase hex",
        ),
        (
            "artifact: ok.bin\nartifact_sha256: 0000000000000000000000000000000000000000000000000000000000000000\n",
            "mismatch",
        ),
    ] {
        let err = verify_contract_artifact(dir.path(), yaml).expect_err(yaml);
        assert!(err.contains(needle), "yaml={yaml:?}, err={err}");
    }

    #[cfg(unix)]
    {
        let sym = dir.path().join("link.bin");
        std::os::unix::fs::symlink(dir.path().join("ok.bin"), &sym).unwrap();
        let err = verify_contract_artifact(dir.path(), "artifact: link.bin\n").unwrap_err();
        assert!(err.contains("symlink"), "{err}");

        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.txt"), b"secret").unwrap();
        let link_dir = dir.path().join("escaped_dir");
        std::os::unix::fs::symlink(outside.path(), &link_dir).unwrap();
        let err_esc =
            verify_contract_artifact(dir.path(), "artifact: escaped_dir/secret.txt\n").unwrap_err();
        assert!(err_esc.contains("escapes contract directory"), "{err_esc}");
    }
    assert_eq!(verify_contract_artifact(dir.path(), "- a\n").unwrap(), None);
}

#[test]
fn pv_lint_surfaces_artifact_sha256_mismatch_as_pv_ent_002() {
    let ws = tempfile::tempdir().unwrap();
    let cdir = ws.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    std::fs::write(cdir.join("Dockerfile"), b"hello").unwrap();

    let bad = cdir.join("df-art-bad-v1.yaml");
    std::fs::write(
        &bad,
        "metadata:\n  version: \"1.0.0\"\n  description: \"d\"\n  kind: dockerfile\n  references:\n    - \"Ref\"\nbase_pin:\n  digest: sha256:0000\nnon_root_user:\n  uid: 1000\nfalsification_tests:\n  - id: F1\n    prediction: \"fail\"\nartifact: Dockerfile\nartifact_sha256: 0000000000000000000000000000000000000000000000000000000000000000\n",
    )
    .unwrap();
    let rep = crate::lint::run_lint(&crate::lint::LintConfig::new(&bad, None, 0.0));
    assert!(
        !rep.passed
            && !rep.gates[0].passed
            && rep
                .findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-002" && f.message.contains("mismatch")),
        "{:?}",
        rep.findings
    );

    let good = cdir.join("df-art-good-v1.yaml");
    std::fs::write(
        &good,
        format!(
            "metadata:\n  version: \"1.0.0\"\n  description: \"d\"\n  kind: dockerfile\n  references:\n    - \"Ref\"\nbase_pin:\n  digest: sha256:0000\nnon_root_user:\n  uid: 1000\nfalsification_tests:\n  - id: F1\n    prediction: \"fail\"\nartifact: Dockerfile\nartifact_sha256: {HELLO_SHA}\n"
        ),
    )
    .unwrap();
    let rep_ok = crate::lint::run_lint(&crate::lint::LintConfig::new(&good, None, 0.0));
    assert!(
        !rep_ok.findings.iter().any(|f| f.rule_id == "PV-ENT-002"),
        "{:?}",
        rep_ok.findings
    );

    // Legacy kernel allowlist must NOT bypass artifact_sha256 verification!
    std::fs::create_dir_all(ws.path().join(".git")).unwrap();
    let legacy_bad = cdir.join("alibi-slopes-v1.yaml");
    std::fs::write(
        &legacy_bad,
        "metadata:\n  version: \"1.0.0\"\n  description: \"k\"\n  kind: kernel\nequations: {}\nfalsification_tests:\n  - id: F1\n    rule: \"r\"\n    prediction: \"p\"\nartifact: Dockerfile\nartifact_sha256: 0000000000000000000000000000000000000000000000000000000000000000\n",
    )
    .unwrap();
    let rep_leg = crate::lint::run_lint(&crate::lint::LintConfig::new(&legacy_bad, None, 0.0));
    assert!(
        !rep_leg.passed
            && !rep_leg.gates[0].passed
            && rep_leg
                .findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-002" && f.message.contains("mismatch")),
        "legacy kernel path with bad artifact_sha256 must fail PV-ENT-002: {:?}",
        rep_leg.findings
    );

    // Styleless `kind: schema` contract declaring `artifact:` + bad `artifact_sha256` MUST also fail PV-ENT-002!
    let schema_bad = cdir.join("schema-art-bad-v1.yaml");
    std::fs::write(
        &schema_bad,
        "metadata:\n  version: \"1.0.0\"\n  description: \"s\"\n  kind: schema\n  references:\n    - \"Ref\"\nequations:\n  f:\n    formula: \"y = x\"\nartifact: Dockerfile\nartifact_sha256: 0000000000000000000000000000000000000000000000000000000000000000\n",
    )
    .unwrap();
    let rep_schema = crate::lint::run_lint(&crate::lint::LintConfig::new(&schema_bad, None, 0.0));
    assert!(
        !rep_schema.passed
            && !rep_schema.gates[0].passed
            && rep_schema
                .findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-002" && f.message.contains("mismatch")),
        "styleless schema contract with bad artifact_sha256 must fail PV-ENT-002: {:?}",
        rep_schema.findings
    );
}

/// The answer as it was computed before: the whole file in memory, then hashed.
fn report_by_reading_whole_file(path: &Path, rel: &str) -> Result<ArtifactBindingReport, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read artifact `{rel}`: {e}"))?;
    if bytes.is_empty() {
        return Err(format!("artifact `{rel}` is empty (0 bytes)"));
    }
    Ok(ArtifactBindingReport {
        path: path.to_path_buf(),
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        byte_len: bytes.len(),
    })
}

#[test]
fn hashing_in_chunks_equals_hashing_the_whole_file() {
    let dir = tempfile::tempdir().unwrap();
    let art = dir.path().join("model.bin");
    // The copy buffer of the standard library has 8192 bytes, a SHA-256 block has 64.
    for len in [0, 1, 63, 64, 65, 8191, 8192, 8193, 16_384, 300_001] {
        let bytes: Vec<u8> = (0..len).map(|i: usize| (i * i / 7 + i) as u8).collect();
        std::fs::write(&art, &bytes).unwrap();
        let whole = report_by_reading_whole_file(&art, "model.bin");
        let sha = whole.as_ref().map_or(HELLO_SHA, |r| r.sha256.as_str());
        let zeros = "0".repeat(64);
        for (field, want) in [
            (String::new(), whole.clone()),
            (format!("artifact_sha256: {sha}\n"), whole.clone()),
            (
                format!("artifact_sha256: '{zeros}'\n"),
                whole.clone().and_then(|r| {
                    Err(format!(
                        "artifact_sha256 mismatch for `model.bin`: expected {zeros}, got {}",
                        r.sha256
                    ))
                }),
            ),
        ] {
            let yaml = format!("artifact: model.bin\n{field}");
            let got = verify_contract_artifact(dir.path(), &yaml);
            assert_eq!(got, want.map(Some), "len {len}, {yaml}");
        }
    }
}
