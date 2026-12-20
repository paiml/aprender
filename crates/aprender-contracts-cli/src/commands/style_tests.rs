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
            action: StyleAction::Validate { style, file: out },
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
