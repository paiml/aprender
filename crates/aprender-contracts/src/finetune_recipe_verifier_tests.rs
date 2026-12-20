use super::*;
use crate::lint::{run_lint, LintConfig};
use sha2::{Digest, Sha256};

const VALID_SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn valid_yaml() -> String {
    format!(
        "target_vram_gb: 24.0\n\
         base_quant_gb: 14.0\n\
         lora_gb: 0.5\n\
         optimizer_gb: 1.5\n\
         activations_gb: 4.0\n\
         lora_rank: 16\n\
         lora_alpha: 32.0\n\
         learning_rate: 0.0002\n\
         warmup_ratio: 0.05\n\
         seed: 42\n\
         dataset_sha256: \"{VALID_SHA}\"\n\
         frozen_base_bit_exact: true\n"
    )
}

#[test]
fn valid_yaml_json_and_exact_boundaries_pass() {
    let r = verify_finetune_recipe(&valid_yaml());
    assert!(r.passed, "expected pass, got {:?}", r.violations);
    assert!(r.violations.is_empty());

    // JSON input + exact boundary values: total == target, 0.0 parts, rank 1 & 512, lr 1.0, warmup 0.0 & 0.5, seed 1
    let json_min = format!(
        r#"{{"target_vram_gb":1.0,"base_quant_gb":0.0,"lora_gb":0.0,"optimizer_gb":0.0,"activations_gb":1.0,"lora_rank":1,"lora_alpha":0.01,"learning_rate":1.0,"warmup_ratio":0.0,"seed":1,"dataset_sha256":"{VALID_SHA}","frozen_base_bit_exact":true}}"#
    );
    assert!(verify_finetune_recipe(&json_min).passed);

    let json_max = format!(
        r#"{{"target_vram_gb":24.0,"base_quant_gb":20.0,"lora_gb":1.0,"optimizer_gb":1.0,"activations_gb":2.0,"lora_rank":512,"lora_alpha":64.0,"learning_rate":0.5,"warmup_ratio":0.5,"seed":9,"dataset_sha256":"{VALID_SHA}","frozen_base_bit_exact":true}}"#
    );
    assert!(verify_finetune_recipe(&json_max).passed);

    // Non-dyadic decimal boundary: 0.1 + 0.2 == 0.30000000000000004 in IEEE-754 f64 must pass
    let decimal_exact = format!(
        r#"{{"target_vram_gb":0.3,"base_quant_gb":0.1,"lora_gb":0.0,"optimizer_gb":0.0,"activations_gb":0.2,"lora_rank":8,"lora_alpha":16.0,"learning_rate":0.001,"warmup_ratio":0.1,"seed":7,"dataset_sha256":"{VALID_SHA}","frozen_base_bit_exact":true}}"#
    );
    assert!(verify_finetune_recipe(&decimal_exact).passed);
}

#[test]
fn vram_overrun_overflow_and_invalid_floats_fail() {
    // 80 GB recipe targeting 24 GB RTX 4090
    let over = valid_yaml().replace("base_quant_gb: 14.0", "base_quant_gb: 74.0");
    let r = verify_finetune_recipe(&over);
    assert!(!r.passed);
    assert!(r
        .violations
        .iter()
        .any(|v| v.contains("VRAM budget exceeded")));

    // Just over boundary
    let edge = valid_yaml().replace("activations_gb: 4.0", "activations_gb: 8.01");
    assert!(!verify_finetune_recipe(&edge).passed);

    // Tiny budget overrun (50% over at 1e-9 scale) must fail (kills absolute tolerance)
    let tiny_over = format!(
        r#"{{"target_vram_gb":1e-9,"base_quant_gb":1.5e-9,"lora_gb":0.0,"optimizer_gb":0.0,"activations_gb":0.0,"lora_rank":8,"lora_alpha":16.0,"learning_rate":0.001,"warmup_ratio":0.1,"seed":7,"dataset_sha256":"{VALID_SHA}","frozen_base_bit_exact":true}}"#
    );
    assert!(!verify_finetune_recipe(&tiny_over).passed);

    // Large budget tolerance bracket at 24.0 GB (tol = 2.4e-11):
    // +2e-11 (inside tol) must pass; +3e-11 (just outside tol) must fail (pins 1e-12 tightly).
    let inside_tol = format!(
        r#"{{"target_vram_gb":24.0,"base_quant_gb":24.00000000002,"lora_gb":0.0,"optimizer_gb":0.0,"activations_gb":0.0,"lora_rank":8,"lora_alpha":16.0,"learning_rate":0.001,"warmup_ratio":0.1,"seed":7,"dataset_sha256":"{VALID_SHA}","frozen_base_bit_exact":true}}"#
    );
    assert!(verify_finetune_recipe(&inside_tol).passed);

    let outside_tol = format!(
        r#"{{"target_vram_gb":24.0,"base_quant_gb":24.00000000003,"lora_gb":0.0,"optimizer_gb":0.0,"activations_gb":0.0,"lora_rank":8,"lora_alpha":16.0,"learning_rate":0.001,"warmup_ratio":0.1,"seed":7,"dataset_sha256":"{VALID_SHA}","frozen_base_bit_exact":true}}"#
    );
    assert!(!verify_finetune_recipe(&outside_tol).passed);

    // Duplicate YAML key must fail schema parse
    let dup_key = format!("target_vram_gb: 24.0\n{}", valid_yaml());
    assert!(!verify_finetune_recipe(&dup_key).passed);

    // Sum overflow to +inf
    let inf_sum = valid_yaml()
        .replace("base_quant_gb: 14.0", "base_quant_gb: 1.0e308")
        .replace("activations_gb: 4.0", "activations_gb: 1.0e308")
        .replace("target_vram_gb: 24.0", "target_vram_gb: 1.5e308");
    let r_inf = verify_finetune_recipe(&inf_sum);
    assert!(!r_inf.passed);
    assert!(r_inf
        .violations
        .iter()
        .any(|v| v.contains("VRAM budget exceeded")));

    // Invalid target_vram_gb (0, negative, nan, inf) — exact 1 violation (no spurious VRAM overrun)
    for bad in ["0.0", "-1.0", ".nan", ".inf"] {
        let s = valid_yaml().replace("target_vram_gb: 24.0", &format!("target_vram_gb: {bad}"));
        let r = verify_finetune_recipe(&s);
        assert!(!r.passed, "target_vram_gb={bad} must fail");
        assert_eq!(
            r.violations.len(),
            1,
            "target_vram_gb={bad}: {:?}",
            r.violations
        );
        assert!(r.violations[0].contains("target_vram_gb"));
    }

    // Negative / NaN / Inf on each VRAM component — exact 1 violation (kills target_ok && parts_ok -> ||)
    for (field, old) in [
        ("base_quant_gb", "base_quant_gb: 14.0"),
        ("lora_gb", "lora_gb: 0.5"),
        ("optimizer_gb", "optimizer_gb: 1.5"),
        ("activations_gb", "activations_gb: 4.0"),
    ] {
        for bad in ["-0.1", ".nan", ".inf"] {
            let s = valid_yaml().replace(old, &format!("{field}: {bad}"));
            let r = verify_finetune_recipe(&s);
            assert!(!r.passed, "{field}={bad} must fail");
            assert_eq!(r.violations.len(), 1, "{field}={bad}: {:?}", r.violations);
            assert!(r.violations[0].contains(field));
        }
    }
}

#[test]
fn hyperparams_sha256_frozen_base_and_schema_rejections() {
    let cases = [
        ("lora_rank: 16", "lora_rank: 0", "lora_rank"),
        ("lora_rank: 16", "lora_rank: 513", "lora_rank"),
        ("lora_alpha: 32.0", "lora_alpha: 0.0", "lora_alpha"),
        ("lora_alpha: 32.0", "lora_alpha: -1.0", "lora_alpha"),
        ("lora_alpha: 32.0", "lora_alpha: .nan", "lora_alpha"),
        ("lora_alpha: 32.0", "lora_alpha: .inf", "lora_alpha"),
        (
            "learning_rate: 0.0002",
            "learning_rate: 0.0",
            "learning_rate",
        ),
        (
            "learning_rate: 0.0002",
            "learning_rate: -0.01",
            "learning_rate",
        ),
        (
            "learning_rate: 0.0002",
            "learning_rate: 1.01",
            "learning_rate",
        ),
        (
            "learning_rate: 0.0002",
            "learning_rate: .nan",
            "learning_rate",
        ),
        (
            "learning_rate: 0.0002",
            "learning_rate: .inf",
            "learning_rate",
        ),
        ("warmup_ratio: 0.05", "warmup_ratio: -0.01", "warmup_ratio"),
        ("warmup_ratio: 0.05", "warmup_ratio: 0.51", "warmup_ratio"),
        ("warmup_ratio: 0.05", "warmup_ratio: .nan", "warmup_ratio"),
        ("warmup_ratio: 0.05", "warmup_ratio: .inf", "warmup_ratio"),
        (
            "frozen_base_bit_exact: true",
            "frozen_base_bit_exact: false",
            "frozen_base_bit_exact",
        ),
        ("seed: 42", "seed: 0", "seed must be non-zero"),
    ];
    for (old, new, needle) in cases {
        let s = valid_yaml().replace(old, new);
        let r = verify_finetune_recipe(&s);
        assert!(!r.passed, "case {new} must fail");
        assert!(
            r.violations.iter().any(|v| v.contains(needle)),
            "expected `{needle}` in {:?}",
            r.violations
        );
    }

    // dataset_sha256: short (63), long (65), uppercase, non-hex
    for bad_sha in [
        &VALID_SHA[..63],
        &format!("{VALID_SHA}0"),
        &VALID_SHA.to_uppercase(),
        &format!("g{}", &VALID_SHA[1..]),
    ] {
        let s = valid_yaml().replace(VALID_SHA, bad_sha);
        let r = verify_finetune_recipe(&s);
        assert!(!r.passed, "sha `{bad_sha}` must fail");
        assert!(r.violations.iter().any(|v| v.contains("dataset_sha256")));
    }

    // Missing required field (`seed`) and unknown field rejected
    let no_seed = valid_yaml().replace("seed: 42\n", "");
    assert!(!verify_finetune_recipe(&no_seed).passed);
    let unknown = format!("{}extra_key: 1\n", valid_yaml());
    assert!(!verify_finetune_recipe(&unknown).passed);
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn lint_wires_finetune_recipe_verifier_live() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();

    // 1. Valid finetune-recipe contract + matching artifact_sha256 -> zero PV-ENT-012 findings
    let ok_recipe = valid_yaml();
    let ok_sha = sha256_hex(ok_recipe.as_bytes());
    std::fs::write(root.join("ok-recipe.yaml"), &ok_recipe).expect("write recipe");
    std::fs::write(
        root.join("ok-contract.yaml"),
        format!(
            "metadata:\n  version: \"1.0.0\"\n  description: \"ok\"\n  kind: \" finetune-recipe \"\nartifact: ok-recipe.yaml\nartifact_sha256: {ok_sha}\n"
        ),
    )
    .expect("write contract");
    let rep_ok = run_lint(&LintConfig::new(&root.join("ok-contract.yaml"), None, 0.0));
    assert!(
        !rep_ok.findings.iter().any(|f| f.rule_id == "PV-ENT-012"),
        "unexpected PV-ENT-012: {:?}",
        rep_ok.findings
    );

    // 2. 80 GB recipe targeting 24 GB -> PV-ENT-012 error & !report.passed
    let bad_recipe = valid_yaml().replace("base_quant_gb: 14.0", "base_quant_gb: 74.0");
    let bad_sha = sha256_hex(bad_recipe.as_bytes());
    std::fs::write(root.join("bad-recipe.yaml"), &bad_recipe).expect("write bad recipe");
    std::fs::write(
        root.join("bad-contract.yaml"),
        format!(
            "metadata:\n  version: \"1.0.0\"\n  description: \"bad\"\n  kind: finetune-recipe\nartifact: bad-recipe.yaml\nartifact_sha256: {bad_sha}\n"
        ),
    )
    .expect("write bad contract");
    let rep_bad = run_lint(&LintConfig::new(&root.join("bad-contract.yaml"), None, 0.0));
    assert!(!rep_bad.passed);
    assert!(rep_bad
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("VRAM budget exceeded")));

    // 3. Missing artifact: field -> fail closed with PV-ENT-012
    std::fs::write(
        root.join("no-art.yaml"),
        "metadata:\n  version: \"1.0.0\"\n  description: \"no-art\"\n  kind: finetune-recipe\n",
    )
    .expect("write no-art");
    let rep_no = run_lint(&LintConfig::new(&root.join("no-art.yaml"), None, 0.0));
    assert!(!rep_no.passed);
    assert!(rep_no
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("requires an `artifact:` path")));

    // 4. Non-UTF8 artifact -> fail closed with PV-ENT-012
    let bin_bytes: &[u8] = &[0xff, 0xfe, 0xfd];
    let bin_sha = sha256_hex(bin_bytes);
    std::fs::write(root.join("bin-recipe.yaml"), bin_bytes).expect("write bin");
    std::fs::write(
        root.join("bin-contract.yaml"),
        format!(
            "metadata:\n  version: \"1.0.0\"\n  description: \"bin\"\n  kind: finetune-recipe\nartifact: bin-recipe.yaml\nartifact_sha256: {bin_sha}\n"
        ),
    )
    .expect("write bin contract");
    let rep_bin = run_lint(&LintConfig::new(&root.join("bin-contract.yaml"), None, 0.0));
    assert!(!rep_bin.passed);
    assert!(rep_bin
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("not readable UTF-8")));

    // 5. Non-finetune-recipe kind with bad recipe artifact does not emit PV-ENT-012
    std::fs::write(
        root.join("other-contract.yaml"),
        format!(
            "metadata:\n  version: \"1.0.0\"\n  description: \"other\"\n  kind: schema\nartifact: bad-recipe.yaml\nartifact_sha256: {bad_sha}\n"
        ),
    )
    .expect("write other");
    let rep_other = run_lint(&LintConfig::new(
        &root.join("other-contract.yaml"),
        None,
        0.0,
    ));
    assert!(!rep_other.findings.iter().any(|f| f.rule_id == "PV-ENT-012"));

    // 6. Broken artifact binding (missing file) emits PV-ENT-002 and fails closed without duplicate PV-ENT-012
    std::fs::write(
        root.join("missing-art.yaml"),
        "metadata:\n  version: \"1.0.0\"\n  description: \"missing\"\n  kind: finetune-recipe\nartifact: does-not-exist.yaml\n",
    )
    .expect("write missing-art");
    let rep_miss = run_lint(&LintConfig::new(&root.join("missing-art.yaml"), None, 0.0));
    assert!(!rep_miss.passed);
    assert!(rep_miss.findings.iter().any(|f| f.rule_id == "PV-ENT-002"));
    assert!(!rep_miss.findings.iter().any(|f| f.rule_id == "PV-ENT-012"));

    // 7. Non-mapping / missing-metadata / lookalike kinds return false from is_finetune_recipe_contract
    std::fs::write(root.join("list.yaml"), "- a\n- b\n").expect("write list");
    let rep_list = run_lint(&LintConfig::new(&root.join("list.yaml"), None, 0.0));
    assert!(!rep_list.findings.iter().any(|f| f.rule_id == "PV-ENT-012"));
    for lookalike in ["finetune_recipe", "finetune recipe"] {
        let raw = format!("metadata:\n  kind: \"{lookalike}\"\n");
        assert!(
            !is_finetune_recipe_contract(&raw),
            "{lookalike} must not match"
        );
    }
    for non_ascii in ["finetune\u{2010}recipe", "fin\u{0435}tune-recipe"] {
        let p = root.join("non-ascii-kind.yaml");
        std::fs::write(&p, format!("metadata:\n  kind: \"{non_ascii}\"\n")).expect("write");
        let rep = run_lint(&LintConfig::new(&p, None, 0.0));
        assert!(!rep.passed, "non-ASCII kind `{non_ascii}` must fail lint");
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("non-ASCII")),
            "expected PV-ENT-012 non-ASCII finding, got {:?}",
            rep.findings
        );
    }

    // 8. Padded and mixed-case `kind` variants MUST still trigger PV-ENT-012 on bad recipe
    for (name, kind_val) in [
        ("padded-bad.yaml", "\" finetune-recipe \""),
        ("mixed-case-bad.yaml", "Finetune-Recipe"),
    ] {
        std::fs::write(
            root.join(name),
            format!(
                "metadata:\n  version: \"1.0.0\"\n  description: \"case\"\n  kind: {kind_val}\nartifact: bad-recipe.yaml\nartifact_sha256: {bad_sha}\n"
            ),
        )
        .expect("write variant");
        let rep = run_lint(&LintConfig::new(&root.join(name), None, 0.0));
        assert!(!rep.passed, "{name} must fail");
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("VRAM budget exceeded")),
            "{name} must emit PV-ENT-012, got {:?}",
            rep.findings
        );
    }
}
