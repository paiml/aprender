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
fn pv_ent_11b_style_validate_verifies_wgsl_shader_artifact() {
    let dir = tempfile::tempdir().expect("tempdir");
    let contract = dir.path().join("shader.yaml");
    std::fs::write(
        &contract,
        "metadata:\n  id: wgsl-v1\n  kind: shader\nworkgroup:\n  size: [64, 1, 1]\nbindings:\n  - group: 0\n    binding: 0\nfalsification_tests:\n  - id: F-SH-001\n    prediction: oversized workgroup fails\n",
    )
    .expect("write shader contract");

    let good = dir.path().join("good.wgsl");
    std::fs::write(&good, "@compute @workgroup_size(64, 1, 1) fn main() {}\n").expect("write");
    run(&StyleArgs {
        action: StyleAction::Validate {
            style: "shader".into(),
            file: contract.clone(),
            artifact: Some(good),
        },
    })
    .expect("valid WGSL compute shader artifact must pass");

    let bad = dir.path().join("bad.wgsl");
    std::fs::write(
        &bad,
        "@compute @workgroup_size(512, 1, 1) fn main() { loop {} }\n",
    )
    .expect("write");
    let err = run(&StyleArgs {
        action: StyleAction::Validate {
            style: "shader".into(),
            file: contract,
            artifact: Some(bad),
        },
    })
    .expect_err("oversized workgroup + loop WGSL artifact must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("shader artifact")
            && msg.contains("exceeds WebGPU default limits")
            && msg.contains("unbounded WGSL `loop`/`while`"),
        "{msg}"
    );
}

#[test]
fn pv_ent_12_style_validate_verifies_finetune_recipe_artifact() {
    let dir = tempfile::tempdir().expect("tempdir");
    let contract = dir.path().join("qlora.yaml");
    std::fs::write(
        &contract,
        "metadata:\n  id: qlora-v1\n  kind: finetune-recipe\nvram_budget:\n  target_vram_mib: 24576\nhyperparams:\n  lora_rank: 16\nfalsification_tests:\n  - id: F-FT-001\n    prediction: vram overrun fails\n",
    )
    .expect("write finetune-recipe contract");

    let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let good = dir.path().join("good-recipe.yaml");
    std::fs::write(
        &good,
        format!(
            "target_vram_mib: 24576\nbase_quant_mib: 14336\nlora_mib: 512\noptimizer_mib: 1536\nactivations_mib: 4096\nlora_rank: 16\nseed: 42\ndataset_sha256: \"{sha}\"\nfrozen_base_bit_exact: true\n"
        ),
    )
    .expect("write good recipe");
    run(&StyleArgs {
        action: StyleAction::Validate {
            style: "finetune-recipe".into(),
            file: contract.clone(),
            artifact: Some(good),
        },
    })
    .expect("valid finetune-recipe artifact must pass");

    let bad = dir.path().join("bad-recipe.yaml");
    std::fs::write(
        &bad,
        format!(
            "target_vram_mib: 24576\nbase_quant_mib: 81920\nlora_mib: 512\noptimizer_mib: 1536\nactivations_mib: 4096\nlora_rank: 16\nseed: 42\ndataset_sha256: \"{sha}\"\nfrozen_base_bit_exact: true\n"
        ),
    )
    .expect("write bad recipe");
    let err = run(&StyleArgs {
        action: StyleAction::Validate {
            style: "finetune-recipe".into(),
            file: contract,
            artifact: Some(bad),
        },
    })
    .expect_err("over-budget finetune-recipe artifact must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("finetune-recipe artifact") && msg.contains("VRAM budget exceeded"),
        "{msg}"
    );
}
