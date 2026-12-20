//! Unit tests for `pv style` (#8971 PV-1.wire).

use super::*;

#[test]
fn pv1_wire_all_styles_scaffold_and_validate_roundtrip() {
    let dir = tempfile::tempdir().expect("tempdir");
    run(&StyleArgs {
        action: StyleAction::List,
    })
    .expect("list succeeds");
    for s in EntityStyle::ALL {
        let out = dir.path().join(format!("{}.yaml", s.as_str()));
        let style = s.as_str().to_string();
        let scaffold = StyleAction::Scaffold {
            style: style.clone(),
            id: "demo-v1".into(),
            output: Some(out.clone()),
        };
        run(&StyleArgs { action: scaffold }).expect("scaffold succeeds");
        run(&StyleArgs {
            action: StyleAction::Validate {
                style,
                file: out,
                artifact: None,
            },
        })
        .expect("validate succeeds");
    }
}

#[test]
fn pv1_wire_unknown_style_and_invalid_yaml_fail_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bad_style = StyleAction::Scaffold {
        style: "bogus".into(),
        id: "x-v1".into(),
        output: None,
    };
    let err = run(&StyleArgs { action: bad_style }).expect_err("unknown style must fail");
    assert!(err.to_string().contains("unknown entity style") && err.to_string().contains("bogus"));

    let incomplete = dir.path().join("incomplete.yaml");
    std::fs::write(&incomplete, "metadata:\n  id: bad\n  kind: cli\n").expect("write");
    let err = run(&StyleArgs {
        action: StyleAction::Validate {
            style: "cli".into(),
            file: incomplete,
            artifact: None,
        },
    })
    .expect_err("missing sections must fail");
    assert!(err.to_string().contains("validation failed") && err.to_string().contains("flags"));

    let not_map = dir.path().join("list.yaml");
    std::fs::write(&not_map, "- not-a-mapping\n").expect("write");
    let err = run(&StyleArgs {
        action: StyleAction::Validate {
            style: "cli".into(),
            file: not_map,
            artifact: None,
        },
    })
    .expect_err("non-mapping must fail");
    assert!(err.to_string().contains("mapping"));
}

#[test]
fn pv1_wire_scaffold_refuses_to_overwrite_existing_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let existing = dir.path().join("ex.yaml");
    let sentinel = "# sentinel-original-content\n";
    std::fs::write(&existing, sentinel).expect("seed existing file");

    let err = run(&StyleArgs {
        action: StyleAction::Scaffold {
            style: "cli".into(),
            id: "demo-v1".into(),
            output: Some(existing.clone()),
        },
    })
    .expect_err("existing output path must fail closed");
    let msg = err.to_string();
    assert!(
        msg.contains("ex.yaml"),
        "error must name existing file, got: {msg}"
    );
    let after = std::fs::read_to_string(&existing).expect("read existing file");
    assert_eq!(after, sentinel, "existing file must remain untouched");
}

#[test]
fn pv_ent_09_style_validate_verifies_dockerfile_artifact() {
    let dir = tempfile::tempdir().expect("tempdir");
    let contract = dir.path().join("df-v1.yaml");
    std::fs::write(
        &contract,
        "metadata:\n  id: df-v1\n  kind: dockerfile\nbase_pin: \"debian@sha256:abc\"\nnon_root_user: \"app\"\nfalsification_tests:\n  - id: F-001\n    rule: \"pinned\"\n",
    )
    .expect("write contract");

    let good_df = dir.path().join("Dockerfile.good");
    std::fs::write(
        &good_df,
        "FROM debian:bookworm@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\nUSER app\n",
    )
    .expect("write good dockerfile");
    run(&StyleArgs {
        action: StyleAction::Validate {
            style: "dockerfile".into(),
            file: contract.clone(),
            artifact: Some(good_df.clone()),
        },
    })
    .expect("valid dockerfile artifact must pass");

    let bad_df = dir.path().join("Dockerfile.bad");
    std::fs::write(&bad_df, "FROM ubuntu:latest\nUSER root\n").expect("write bad dockerfile");
    let err = run(&StyleArgs {
        action: StyleAction::Validate {
            style: "dockerfile".into(),
            file: contract.clone(),
            artifact: Some(bad_df),
        },
    })
    .expect_err("unpinned root dockerfile must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("dockerfile artifact verification failed")
            && msg.contains("unpinned FROM image `ubuntu:latest`")
            && msg.contains("final stage missing non-root USER"),
        "unexpected error: {msg}"
    );

    let cli_contract = dir.path().join("cli-v1.yaml");
    std::fs::write(
        &cli_contract,
        "metadata:\n  id: cli-v1\n  kind: cli\nflags:\n  - \"--help\"\nexit_codes:\n  ok: 0\nfalsification_tests:\n  - id: F-001\n    rule: \"exit 0\"\n",
    )
    .expect("write cli contract");
    let unsup = run(&StyleArgs {
        action: StyleAction::Validate {
            style: "cli".into(),
            file: cli_contract,
            artifact: Some(good_df),
        },
    })
    .expect_err("non-dockerfile --artifact must fail closed");
    assert_eq!(
        unsup.to_string(),
        "--artifact static verifier is unsupported for style `cli`"
    );
}
