use super::*;
use crate::lint::{run_lint, LintConfig};
use sha2::{Digest, Sha256};

const VALID_SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn valid_yaml() -> String {
    format!(
        "target_vram_mib: 24576\n\
         base_quant_mib: 14336\n\
         lora_mib: 512\n\
         optimizer_mib: 1536\n\
         activations_mib: 4096\n\
         lora_rank: 16\n\
         seed: 42\n\
         dataset_sha256: \"{VALID_SHA}\"\n\
         frozen_base_bit_exact: true\n"
    )
}

#[test]
fn valid_yaml_json_and_exact_mib_boundaries_pass() {
    let r = verify_finetune_recipe(&valid_yaml());
    assert!(r.passed, "{:?}", r.violations);
    assert!(r.violations.is_empty());

    // Exact boundary: sum == target_vram_mib, rank 1 & 512, seed 1
    let exact_min = format!(
        r#"{{"target_vram_mib":1,"base_quant_mib":0,"lora_mib":0,"optimizer_mib":0,"activations_mib":1,"lora_rank":1,"seed":1,"dataset_sha256":"{VALID_SHA}","frozen_base_bit_exact":true}}"#
    );
    assert!(verify_finetune_recipe(&exact_min).passed);

    let exact_max = format!(
        r#"{{"target_vram_mib":24576,"base_quant_mib":20000,"lora_mib":1000,"optimizer_mib":1576,"activations_mib":2000,"lora_rank":512,"seed":9,"dataset_sha256":"{VALID_SHA}","frozen_base_bit_exact":true}}"#
    );
    assert!(verify_finetune_recipe(&exact_max).passed);
}

#[test]
fn exact_mib_overrun_overflow_and_field_bounds_fail() {
    // 1 MiB over exact boundary fails (both 24576 and target == 1, killing > 0 -> > 1 mutant)
    let over_1 = valid_yaml().replace("activations_mib: 4096", "activations_mib: 8193");
    let r1 = verify_finetune_recipe(&over_1);
    assert!(!r1.passed);
    assert_eq!(
        r1.violations,
        vec!["VRAM budget exceeded (target 24576 MiB)"]
    );
    let over_target_one = format!(
        r#"{{"target_vram_mib":1,"base_quant_mib":0,"lora_mib":0,"optimizer_mib":0,"activations_mib":2,"lora_rank":1,"seed":1,"dataset_sha256":"{VALID_SHA}","frozen_base_bit_exact":true}}"#
    );
    let r_one = verify_finetune_recipe(&over_target_one);
    assert!(!r_one.passed);
    assert_eq!(
        r_one.violations,
        vec!["VRAM budget exceeded (target 1 MiB)"]
    );

    // u64 overflow at EVERY checked_add step with target_vram_mib == u64::MAX
    // (kills BOTH wrapping_add AND saturating_add at all 3 steps!)
    let max_u64 = u64::MAX.to_string();
    for (label, doc) in [
        (
            "add1 base+lora",
            valid_yaml()
                .replace(
                    "target_vram_mib: 24576",
                    &format!("target_vram_mib: {max_u64}"),
                )
                .replace(
                    "base_quant_mib: 14336",
                    &format!("base_quant_mib: {max_u64}"),
                )
                .replace("lora_mib: 512", "lora_mib: 1")
                .replace("optimizer_mib: 1536", "optimizer_mib: 0")
                .replace("activations_mib: 4096", "activations_mib: 0"),
        ),
        (
            "add2 +optimizer",
            valid_yaml()
                .replace(
                    "target_vram_mib: 24576",
                    &format!("target_vram_mib: {max_u64}"),
                )
                .replace("base_quant_mib: 14336", "base_quant_mib: 0")
                .replace("lora_mib: 512", &format!("lora_mib: {max_u64}"))
                .replace("optimizer_mib: 1536", "optimizer_mib: 1")
                .replace("activations_mib: 4096", "activations_mib: 0"),
        ),
        (
            "add3 +activations",
            valid_yaml()
                .replace(
                    "target_vram_mib: 24576",
                    &format!("target_vram_mib: {max_u64}"),
                )
                .replace("base_quant_mib: 14336", "base_quant_mib: 0")
                .replace("lora_mib: 512", "lora_mib: 0")
                .replace("optimizer_mib: 1536", &format!("optimizer_mib: {max_u64}"))
                .replace("activations_mib: 4096", "activations_mib: 1"),
        ),
    ] {
        let r_ovf = verify_finetune_recipe(&doc);
        assert!(!r_ovf.passed, "{label} must fail");
        assert_eq!(
            r_ovf.violations,
            vec![format!("VRAM budget exceeded (target {max_u64} MiB)")],
            "{label}"
        );
    }

    // target_vram_mib == 0 emits exact 1 violation (no duplicate VRAM exceeded)
    let zero_target = valid_yaml().replace("target_vram_mib: 24576", "target_vram_mib: 0");
    let rz = verify_finetune_recipe(&zero_target);
    assert!(!rz.passed);
    assert_eq!(rz.violations, vec!["target_vram_mib must be > 0"]);

    for (old, new, expected) in [
        (
            "lora_rank: 16",
            "lora_rank: 0",
            "lora_rank must be in 1..=512, got 0",
        ),
        (
            "lora_rank: 16",
            "lora_rank: 513",
            "lora_rank must be in 1..=512, got 513",
        ),
        ("seed: 42", "seed: 0", "seed must be non-zero"),
        (
            "frozen_base_bit_exact: true",
            "frozen_base_bit_exact: false",
            "frozen_base_bit_exact must be true",
        ),
    ] {
        let r = verify_finetune_recipe(&valid_yaml().replace(old, new));
        assert!(!r.passed);
        assert_eq!(r.violations, vec![expected]);
    }

    for bad_sha in [
        &VALID_SHA[..63],
        &format!("{VALID_SHA}0"),
        &VALID_SHA.to_uppercase(),
        &format!("g{}", &VALID_SHA[1..]),
    ] {
        let r = verify_finetune_recipe(&valid_yaml().replace(VALID_SHA, bad_sha));
        assert!(!r.passed);
        assert_eq!(
            r.violations,
            vec!["dataset_sha256 must be 64 lowercase hex chars"]
        );
    }

    // Duplicate YAML key, missing required field, unknown field all fail schema parse with exact serde reason
    for (label, doc, serde_needle) in [
        (
            "duplicate key",
            format!("target_vram_mib: 24576\n{}", valid_yaml()),
            "duplicate field `target_vram_mib`",
        ),
        (
            "missing seed",
            valid_yaml().replace("seed: 42\n", ""),
            "missing field `seed`",
        ),
        (
            "unknown field",
            format!("{}extra: 1\n", valid_yaml()),
            "unknown field `extra`",
        ),
    ] {
        let r = verify_finetune_recipe(&doc);
        assert!(!r.passed, "{label} must fail");
        assert_eq!(r.violations.len(), 1, "{label}: {:?}", r.violations);
        assert!(
            r.violations[0].starts_with("invalid finetune-recipe schema:")
                && r.violations[0].contains(serde_needle),
            "{label}: expected `{serde_needle}` in {:?}",
            r.violations
        );
    }
}

#[test]
fn lint_wires_finetune_recipe_verifier_live() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let sha = |b: &[u8]| format!("{:x}", Sha256::digest(b));

    let ok_rec = valid_yaml();
    std::fs::write(root.join("ok.yaml"), &ok_rec).expect("write");
    std::fs::write(
        root.join("ok-c.yaml"),
        format!(
            "metadata:\n  version: \"1.0.0\"\n  description: \"ok\"\n  kind: finetune-recipe\nartifact: ok.yaml\nartifact_sha256: {}\n",
            sha(ok_rec.as_bytes())
        ),
    )
    .expect("write");
    let rep_ok = run_lint(&LintConfig::new(&root.join("ok-c.yaml"), None, 0.0));
    assert!(!rep_ok.findings.iter().any(|f| f.rule_id == "PV-ENT-012"));

    let bad_rec = valid_yaml().replace("base_quant_mib: 14336", "base_quant_mib: 81920");
    std::fs::write(root.join("bad.yaml"), &bad_rec).expect("write");
    std::fs::write(
        root.join("bad-c.yaml"),
        format!(
            "metadata:\n  version: \"1.0.0\"\n  description: \"bad\"\n  kind: finetune-recipe\nartifact: bad.yaml\nartifact_sha256: {}\n",
            sha(bad_rec.as_bytes())
        ),
    )
    .expect("write");
    let rep_bad = run_lint(&LintConfig::new(&root.join("bad-c.yaml"), None, 0.0));
    assert!(!rep_bad.passed);
    assert!(rep_bad
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("VRAM budget exceeded")));

    std::fs::write(
        root.join("no-art.yaml"),
        "metadata:\n  version: \"1.0.0\"\n  description: \"no\"\n  kind: finetune-recipe\n",
    )
    .expect("write");
    let rep_no = run_lint(&LintConfig::new(&root.join("no-art.yaml"), None, 0.0));
    assert!(!rep_no.passed);
    assert!(rep_no
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("requires an `artifact:` path")));

    let bin: &[u8] = &[0xff, 0xfe];
    std::fs::write(root.join("bin.yaml"), bin).expect("write");
    std::fs::write(
        root.join("bin-c.yaml"),
        format!("metadata:\n  version: \"1.0.0\"\n  description: \"bin\"\n  kind: finetune-recipe\nartifact: bin.yaml\nartifact_sha256: {}\n", sha(bin)),
    ).expect("write");
    let rep_bin = run_lint(&LintConfig::new(&root.join("bin-c.yaml"), None, 0.0));
    assert!(!rep_bin.passed);
    assert!(rep_bin
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("not readable UTF-8")));

    for (name, kind_val) in [
        ("other.yaml", "schema"),
        ("empty-kind.yaml", "\"\""),
        ("trailing-space.yaml", "\"finetune-recipe \""),
        ("leading-space.yaml", "\" finetune-recipe\""),
        ("trailing-tab.yaml", "\"finetune-recipe\\t\""),
        ("non-breaking-hyphen.yaml", "\"finetune\u{2011}recipe\""),
        ("mixed-case.yaml", "Finetune-Recipe"),
        ("upper-case.yaml", "FINETUNE-RECIPE"),
        ("prefix-only.yaml", "finetune"),
        ("suffix-v2.yaml", "finetune-recipe-v2"),
    ] {
        std::fs::write(
            root.join(name),
            format!(
                "metadata:\n  version: \"1.0.0\"\n  description: \"other\"\n  kind: {kind_val}\nartifact: bad.yaml\nartifact_sha256: {}\n",
                sha(bad_rec.as_bytes())
            ),
        )
        .expect("write");
        let rep = run_lint(&LintConfig::new(&root.join(name), None, 0.0));
        assert!(
            !rep.findings.iter().any(|f| f.rule_id == "PV-ENT-012"),
            "{name} ({kind_val}) must not emit PV-ENT-012, got {:?}",
            rep.findings
        );
    }

    // Broken artifact binding (missing file on disk) exercises Err(()) arm: PV-ENT-002 fires, no duplicate PV-ENT-012
    let miss_c = root.join("missing-art.yaml");
    std::fs::write(
        &miss_c,
        "metadata:\n  version: \"1.0.0\"\n  description: \"missing\"\n  kind: finetune-recipe\nartifact: does-not-exist.yaml\n",
    )
    .expect("write missing");
    let rep_miss = run_lint(&LintConfig::new(&miss_c, None, 0.0));
    assert!(!rep_miss.passed);
    assert!(rep_miss.findings.iter().any(|f| f.rule_id == "PV-ENT-002"));
    assert!(!rep_miss.findings.iter().any(|f| f.rule_id == "PV-ENT-012"));

    // Multi-document YAML is rejected fail-closed by run_lint Gate 1 (PV-VAL-001)
    let multi = root.join("multi-doc.yaml");
    std::fs::write(
        &multi,
        "---\nmetadata:\n  version: \"1.0.0\"\n  description: \"a\"\n  kind: finetune-recipe\n---\nmetadata:\n  version: \"1.0.0\"\n  description: \"b\"\n  kind: finetune-recipe\n",
    )
    .expect("write multi");
    let rep_multi = run_lint(&LintConfig::new(&multi, None, 0.0));
    assert!(!rep_multi.passed, "multi-document YAML must fail run_lint");
    assert!(
        rep_multi
            .findings
            .iter()
            .any(|f| f.rule_id == "PV-VAL-001" && f.message.starts_with("YAML parse error:")),
        "expected PV-VAL-001 parse error, got {:?}",
        rep_multi.findings
    );
}
