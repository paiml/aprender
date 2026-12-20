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
        let err = run(&StyleArgs {
            action: StyleAction::Validate {
                style: style.clone(),
                file: out.clone(),
                artifact: None,
            },
        })
        .expect_err("unfilled scaffold must fail anti-theater validation");
        assert!(err.to_string().contains("YAML theater"), "{err}");
        let raw = std::fs::read_to_string(&out).expect("read scaffold");
        let filled = raw
            .replace(": {}", ":\n  k: v")
            .replace(": []", ":\n  - item")
            .replace("replace with", "verified");
        std::fs::write(&out, filled).expect("write filled scaffold");
        run(&StyleArgs {
            action: StyleAction::Validate {
                style,
                file: out,
                artifact: None,
            },
        })
        .expect("filled scaffold validate succeeds");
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
fn pv_ent_09a_style_validate_verifies_dockerfile_artifact() {
    let dir = tempfile::tempdir().expect("tempdir");
    let contract = dir.path().join("docker.yaml");
    std::fs::write(
        &contract,
        "metadata:\n  id: docker-v1\n  kind: dockerfile\nbase_pin:\n  digest: sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\nnon_root_user:\n  uid: 1000\nfalsification_tests:\n  - id: F-DF-001\n    prediction: unpinned base fails\n",
    )
    .expect("write contract");

    let good = dir.path().join("Dockerfile.good");
    std::fs::write(
        &good,
        "FROM debian:12@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\nUSER 1000\n",
    )
    .expect("write good");
    run(&StyleArgs {
        action: StyleAction::Validate {
            style: "dockerfile".into(),
            file: contract.clone(),
            artifact: Some(good),
        },
    })
    .expect("valid Dockerfile artifact must pass");

    let bad = dir.path().join("Dockerfile.bad");
    std::fs::write(&bad, "FROM ubuntu:latest\nUSER root\n").expect("write bad");
    let err = run(&StyleArgs {
        action: StyleAction::Validate {
            style: "dockerfile".into(),
            file: contract,
            artifact: Some(bad.clone()),
        },
    })
    .expect_err("unpinned root Dockerfile artifact must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("unpinned FROM") && msg.contains("non-root USER"),
        "{msg}"
    );

    // Non-dockerfile style with --artifact must fail closed instead of silently ignoring it.
    let cli_contract = dir.path().join("cli.yaml");
    std::fs::write(
        &cli_contract,
        "metadata:\n  id: cli-v1\n  kind: cli\nflags:\n  - --help\nexit_codes:\n  ok: 0\nfalsification_tests:\n  - id: F1\n    prediction: fail\n",
    )
    .expect("write cli contract");
    let err_cli = run(&StyleArgs {
        action: StyleAction::Validate {
            style: "cli".into(),
            file: cli_contract,
            artifact: Some(bad),
        },
    })
    .expect_err("--artifact on non-dockerfile style must fail closed");
    assert!(err_cli.to_string().contains("not supported"), "{err_cli}");
}

#[test]
fn pv_ent_10_style_validate_verifies_makefile_artifact() {
    let dir = tempfile::tempdir().expect("tempdir");
    let contract = dir.path().join("mk.yaml");
    std::fs::write(
        &contract,
        "metadata:\n  id: mk-v1\n  kind: makefile\nphony_targets:\n  - test\nshell_safety:\n  shellflags: \"-eu -o pipefail\"\nfalsification_tests:\n  - id: F1\n    prediction: fail\n",
    )
    .expect("write contract");

    let good = dir.path().join("Makefile.good");
    std::fs::write(
        &good,
        ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\t@cargo test\n",
    )
    .expect("write good");
    run(&StyleArgs {
        action: StyleAction::Validate {
            style: "makefile".into(),
            file: contract.clone(),
            artifact: Some(good),
        },
    })
    .expect("valid Makefile artifact must pass");

    let bad = dir.path().join("Makefile.bad");
    std::fs::write(&bad, "test:\n\trm -rf $(DIR)\n").expect("write bad");
    let err = run(&StyleArgs {
        action: StyleAction::Validate {
            style: "makefile".into(),
            file: contract.clone(),
            artifact: Some(bad),
        },
    })
    .expect_err("unsafe Makefile artifact must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("makefile artifact")
            && msg.contains(".SHELLFLAGS")
            && msg.contains(".PHONY")
            && msg.contains("shell metacharacter/expansion"),
        "{msg}"
    );

    // Space-indented recipe, empty file, non-UTF8 bytes, and unreadable path must all fail closed.
    let space_mf = dir.path().join("Makefile.space");
    std::fs::write(
        &space_mf,
        ".SHELLFLAGS := -eu -o pipefail\n.PHONY: all\nall:\n  rm -rf /\n",
    )
    .expect("write space");
    assert!(run(&StyleArgs {
        action: StyleAction::Validate {
            style: "makefile".into(),
            file: contract.clone(),
            artifact: Some(space_mf),
        },
    })
    .is_err());

    let empty_mf = dir.path().join("Makefile.empty");
    std::fs::write(&empty_mf, "").expect("write empty");
    assert!(run(&StyleArgs {
        action: StyleAction::Validate {
            style: "makefile".into(),
            file: contract.clone(),
            artifact: Some(empty_mf),
        },
    })
    .is_err());

    let non_utf8 = dir.path().join("Makefile.bin");
    std::fs::write(&non_utf8, [0xFFu8, 0xFE, 0x00]).expect("write bin");
    assert!(run(&StyleArgs {
        action: StyleAction::Validate {
            style: "makefile".into(),
            file: contract.clone(),
            artifact: Some(non_utf8),
        },
    })
    .is_err());

    let missing_mf = dir.path().join("Makefile.does_not_exist");
    assert!(run(&StyleArgs {
        action: StyleAction::Validate {
            style: "makefile".into(),
            file: contract,
            artifact: Some(missing_mf),
        },
    })
    .is_err());
}
