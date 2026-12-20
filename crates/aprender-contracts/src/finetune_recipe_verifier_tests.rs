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
fn exact_mib_overrun_overflow_schema_and_field_bounds_fail() {
    // 1 MiB over exact boundary fails (both 24576 and target == 1, killing > 0 -> > 1 mutant)
    let over_1 = valid_yaml().replace("activations_mib: 4096", "activations_mib: 8193");
    let r1 = verify_finetune_recipe(&over_1);
    assert!(!r1.passed);
    assert_eq!(
        r1.violations,
        vec!["VRAM budget exceeded (target 24576 MiB)"]
    );

    let over_one = format!(
        r#"{{"target_vram_mib":1,"base_quant_mib":0,"lora_mib":0,"optimizer_mib":0,"activations_mib":2,"lora_rank":1,"seed":1,"dataset_sha256":"{VALID_SHA}","frozen_base_bit_exact":true}}"#
    );
    let r_one = verify_finetune_recipe(&over_one);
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
    let rz = verify_finetune_recipe(
        &valid_yaml().replace("target_vram_mib: 24576", "target_vram_mib: 0"),
    );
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

    // Schema failures: duplicate key, missing seed, unknown field, and multi-document ARTIFACT
    for (label, doc, serde_needle) in [
        (
            "duplicate key",
            format!("target_vram_mib: 24576\n{}", valid_yaml()),
            "duplicate entry with key \"target_vram_mib\"",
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
        (
            "multi-doc artifact",
            format!("---\n{}---\n{}", valid_yaml(), valid_yaml()),
            "more than one document",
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
    // Custom YAML tags inside the recipe artifact itself are rejected by validate_plain_yaml
    for (label, bad_art) in [
        (
            "tagged !int",
            valid_yaml().replace("lora_mib: 512", "lora_mib: !int 512"),
        ),
        (
            "tagged !x",
            valid_yaml().replace("lora_mib: 512", "lora_mib: !x 512"),
        ),
    ] {
        let r = verify_finetune_recipe(&bad_art);
        assert!(!r.passed, "{label} must fail");
        assert_eq!(
            r.violations,
            vec!["YAML tags are not permitted in contract documents".to_string()],
            "{label}: {:?}",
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

    // Bad recipe triggers PV-ENT-012 across normalized kind spellings (exact, padded, mixed/upper case)
    let bad_rec = valid_yaml().replace("base_quant_mib: 14336", "base_quant_mib: 81920");
    std::fs::write(root.join("bad.yaml"), &bad_rec).expect("write");
    let bad_sha = sha(bad_rec.as_bytes());
    for (name, kind_val) in [
        ("bad-exact.yaml", "finetune-recipe"),
        ("bad-padded.yaml", "\" finetune-recipe \""),
        ("bad-mixed.yaml", "Finetune-Recipe"),
        ("bad-upper.yaml", "FINETUNE-RECIPE"),
    ] {
        let p = root.join(name);
        std::fs::write(
            &p,
            format!(
                "metadata:\n  version: \"1.0.0\"\n  description: \"bad\"\n  kind: {kind_val}\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"
            ),
        )
        .expect("write");
        let rep = run_lint(&LintConfig::new(&p, None, 0.0));
        assert!(!rep.passed, "{name} must fail");
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("VRAM budget exceeded")),
            "{name}: {:?}",
            rep.findings
        );
    }

    // Non-ASCII lookalike (insertions AND homoglyph substitutions) fails closed with PV-ENT-012 (checked before trim!)
    for (name, kind_val) in [
        ("non-ascii-hyphen.yaml", "\"finetune\u{2011}recipe\""),
        ("zwsp-prefix.yaml", "\"\u{200B}finetune-recipe\""),
        ("nbsp-suffix.yaml", "\"finetune-recipe\u{00A0}\""),
        ("cyrillic-e-sub.yaml", "\"fin\u{0435}tune-recipe\""),
        ("cyrillic-i-sub.yaml", "\"f\u{0456}netune-recipe\""),
        ("combined-sub.yaml", "\"finetune\u{2011}r\u{0435}cipe\""),
    ] {
        let p = root.join(name);
        std::fs::write(
            &p,
            format!(
                "metadata:\n  version: \"1.0.0\"\n  description: \"bad\"\n  kind: {kind_val}\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"
            ),
        )
        .expect("write");
        let rep = run_lint(&LintConfig::new(&p, None, 0.0));
        assert!(!rep.passed, "{name} must fail");
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("non-ASCII metadata.kind")),
            "{name}: {:?}",
            rep.findings
        );
    }

    // Comprehensive position table: BOM, non-mapping root, non-ASCII keys (root & nested),
    // and YAML tags in EVERY position (root, root key, metadata value, kind key, kind value, sequence item)
    for (name, body, needle) in [
        (
            "bom-prefix.yaml",
            format!("\u{FEFF}metadata:\n  version: \"1.0.0\"\n  kind: finetune-recipe\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"),
            "BOM-prefixed contract YAML",
        ),
        (
            "non-mapping-root.yaml",
            "- metadata\n- finetune-recipe\n".to_string(),
            "contract root must be a YAML mapping",
        ),
        (
            "non-mapping-meta.yaml",
            "metadata: not-a-map\n".to_string(),
            "metadata must be a YAML mapping",
        ),
        (
            "non-string-kind.yaml",
            "metadata:\n  kind: 123\n".to_string(),
            "metadata.kind must be a string",
        ),
        (
            "cyrillic-root-key.yaml",
            format!("m\u{0435}tadata:\n  kind: finetune-recipe\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"),
            "non-ASCII YAML key",
        ),
        (
            "cyrillic-meta-key.yaml",
            format!("metadata:\n  version: \"1.0.0\"\n  k\u{0456}nd: finetune-recipe\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"),
            "non-ASCII YAML key",
        ),
        (
            "tagged-root.yaml",
            format!("!x\nmetadata:\n  kind: finetune-recipe\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"),
            "YAML tags are not permitted",
        ),
        (
            "tagged-root-key.yaml",
            format!("!x metadata:\n  kind: finetune-recipe\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"),
            "YAML tags are not permitted",
        ),
        (
            "tagged-meta-val.yaml",
            format!("metadata: !x\n  kind: finetune-recipe\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"),
            "YAML tags are not permitted",
        ),
        (
            "tagged-kind-key.yaml",
            format!("metadata:\n  !x kind: finetune-recipe\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"),
            "YAML tags are not permitted",
        ),
        (
            "tagged-kind-val.yaml",
            format!("metadata:\n  version: \"1.0.0\"\n  kind: !x finetune-recipe\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"),
            "YAML tags are not permitted",
        ),
        (
            "tagged-seq-item.yaml",
            format!("metadata:\n  kind: finetune-recipe\nitems:\n  - !x bad\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"),
            "YAML tags are not permitted",
        ),
        (
            "merge-key.yaml",
            format!("base: &b\n  kind: finetune-recipe\nmetadata:\n  <<: *b\n  version: \"1.0.0\"\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"),
            "YAML merge key",
        ),
    ] {
        let p = root.join(name);
        std::fs::write(&p, &body).expect("write");
        let rep = run_lint(&LintConfig::new(&p, None, 0.0));
        assert!(!rep.passed, "{name} must fail");
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains(needle)),
            "{name}: expected `{needle}`, got {:?}",
            rep.findings
        );
    }

    // Missing artifact: field -> fail closed PV-ENT-012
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

    // Non-UTF8 artifact -> fail closed PV-ENT-012
    let bin: &[u8] = &[0xff, 0xfe];
    std::fs::write(root.join("bin.yaml"), bin).expect("write");
    std::fs::write(
        root.join("bin-c.yaml"),
        format!(
            "metadata:\n  version: \"1.0.0\"\n  description: \"bin\"\n  kind: finetune-recipe\nartifact: bin.yaml\nartifact_sha256: {}\n",
            sha(bin)
        ),
    )
    .expect("write");
    let rep_bin = run_lint(&LintConfig::new(&root.join("bin-c.yaml"), None, 0.0));
    assert!(!rep_bin.passed);
    assert!(rep_bin
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-012" && f.message.contains("not readable UTF-8")));

    // Missing artifact file on disk -> Err(()) arm: PV-ENT-002 fires, no duplicate PV-ENT-012
    let miss_c = root.join("missing-art.yaml");
    std::fs::write(
        &miss_c,
        "metadata:\n  version: \"1.0.0\"\n  description: \"missing\"\n  kind: finetune-recipe\nartifact: does-not-exist.yaml\n",
    )
    .expect("write");
    let rep_miss = run_lint(&LintConfig::new(&miss_c, None, 0.0));
    assert!(!rep_miss.passed);
    assert!(rep_miss.findings.iter().any(|f| f.rule_id == "PV-ENT-002"));
    assert!(!rep_miss.findings.iter().any(|f| f.rule_id == "PV-ENT-012"));

    // Unrelated kinds (including non-ASCII kind `modèle` and non-ASCII math values `∀ x`) do not emit PV-ENT-012
    for (name, kind_val) in [
        ("other-schema.yaml", "schema"),
        ("other-prefix.yaml", "finetune"),
        ("other-suffix.yaml", "finetune-recipe-v2"),
        ("other-non-ascii.yaml", "\"mod\u{00E8}le\""),
    ] {
        let p = root.join(name);
        std::fs::write(
            &p,
            format!(
                "metadata:\n  version: \"1.0.0\"\n  description: \"\u{2200} x: x \u{2265} 0\"\n  kind: {kind_val}\nartifact: bad.yaml\nartifact_sha256: {bad_sha}\n"
            ),
        )
        .expect("write");
        let rep = run_lint(&LintConfig::new(&p, None, 0.0));
        assert!(
            !rep.findings.iter().any(|f| f.rule_id == "PV-ENT-012"),
            "{name}: {:?}",
            rep.findings
        );
    }

    // Non-UTF-8 / UTF-16LE contract file fails closed with PV-ENT-002 (no silent skip)
    let utf16_c = root.join("utf16-contract.yaml");
    std::fs::write(&utf16_c, [0xff_u8, 0xfe, b'm', 0, b':', 0]).expect("write");
    let rep_utf16 = run_lint(&LintConfig::new(&utf16_c, None, 0.0));
    assert!(!rep_utf16.passed);
    assert!(rep_utf16
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-002" && f.message.contains("not readable UTF-8")));

    // Multi-document contract YAML fails closed: Gate 1 emits PV-VAL-001 AND PV-ENT-012
    let multi = root.join("multi-doc.yaml");
    std::fs::write(
        &multi,
        "---\nmetadata:\n  version: \"1.0.0\"\n  description: \"a\"\n  kind: finetune-recipe\n---\nmetadata:\n  version: \"1.0.0\"\n  description: \"b\"\n  kind: finetune-recipe\n",
    )
    .expect("write");
    let rep_multi = run_lint(&LintConfig::new(&multi, None, 0.0));
    assert!(!rep_multi.passed);
    assert!(rep_multi
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-VAL-001" && f.message.starts_with("YAML parse error:")));
    assert!(rep_multi
        .findings
        .iter()
        .any(|f| f.rule_id == "PV-ENT-012" && f.message.starts_with("invalid contract YAML:")));
}
