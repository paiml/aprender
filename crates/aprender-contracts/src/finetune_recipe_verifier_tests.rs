use super::*;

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
fn exact_mib_overrun_overflow_tags_and_field_bounds_fail() {
    // 1 MiB over budget fails
    let over1 = valid_yaml().replace("activations_mib: 4096", "activations_mib: 8193");
    let r_over = verify_finetune_recipe(&over1);
    assert!(!r_over.passed);
    assert_eq!(
        r_over.violations,
        vec!["VRAM budget exceeded (target 24576 MiB)".to_string()]
    );

    // YAML 1.2 core tag !!int resolves to its exact integer and still fails budget overrun
    let core_tag_over =
        valid_yaml().replace("base_quant_mib: 14336", "base_quant_mib: !!int 81920");
    let r_core = verify_finetune_recipe(&core_tag_over);
    assert!(!r_core.passed);
    assert_eq!(
        r_core.violations,
        vec!["VRAM budget exceeded (target 24576 MiB)".to_string()]
    );

    // Every one of the 3 checked_add steps overflows with target_vram_mib == u64::MAX
    for (label, b, l, o, a) in [
        ("overflow step 1 (base+lora)", u64::MAX, 1, 0, 0),
        ("overflow step 2 (+opt)", u64::MAX, 0, 1, 0),
        ("overflow step 3 (+act)", u64::MAX, 0, 0, 1),
    ] {
        let doc = format!(
            "target_vram_mib: {}\nbase_quant_mib: {b}\nlora_mib: {l}\noptimizer_mib: {o}\nactivations_mib: {a}\nlora_rank: 16\nseed: 42\ndataset_sha256: \"{VALID_SHA}\"\nfrozen_base_bit_exact: true\n",
            u64::MAX
        );
        let r = verify_finetune_recipe(&doc);
        assert!(!r.passed, "{label} must fail");
        assert_eq!(
            r.violations,
            vec![format!("VRAM budget exceeded (target {} MiB)", u64::MAX)],
            "{label}: {:?}",
            r.violations
        );
    }

    // Individual field boundary violations
    for (label, doc, expected) in [
        (
            "zero target_vram_mib",
            valid_yaml().replace("target_vram_mib: 24576", "target_vram_mib: 0"),
            "target_vram_mib must be > 0",
        ),
        (
            "lora_rank 0",
            valid_yaml().replace("lora_rank: 16", "lora_rank: 0"),
            "lora_rank must be in 1..=512, got 0",
        ),
        (
            "lora_rank 513",
            valid_yaml().replace("lora_rank: 16", "lora_rank: 513"),
            "lora_rank must be in 1..=512, got 513",
        ),
        (
            "seed 0",
            valid_yaml().replace("seed: 42", "seed: 0"),
            "seed must be non-zero",
        ),
        (
            "uppercase sha",
            valid_yaml().replace(VALID_SHA, &VALID_SHA.to_uppercase()),
            "dataset_sha256 must be 64 lowercase hex chars",
        ),
        (
            "short sha",
            valid_yaml().replace(VALID_SHA, "abcd"),
            "dataset_sha256 must be 64 lowercase hex chars",
        ),
        (
            "frozen_base_bit_exact false",
            valid_yaml().replace(
                "frozen_base_bit_exact: true",
                "frozen_base_bit_exact: false",
            ),
            "frozen_base_bit_exact must be true",
        ),
    ] {
        let r = verify_finetune_recipe(&doc);
        assert!(!r.passed, "{label} must fail");
        assert_eq!(r.violations, vec![expected.to_string()], "{label}");
    }

    // BOM, custom YAML tags (root/key/value/seq), merge keys, and non-ASCII keys rejected
    for (label, doc, needle) in [
        (
            "BOM prefix",
            format!("\u{FEFF}{}", valid_yaml()),
            "BOM-prefixed",
        ),
        (
            "tagged root",
            format!("!x\n{}", valid_yaml()),
            "custom YAML tags",
        ),
        (
            "tagged key",
            valid_yaml().replace("lora_mib: 512", "!x lora_mib: 512"),
            "custom YAML tags",
        ),
        (
            "tagged value !int",
            valid_yaml().replace("lora_mib: 512", "lora_mib: !int 512"),
            "custom YAML tags",
        ),
        (
            "tagged value !x",
            valid_yaml().replace("lora_mib: 512", "lora_mib: !x 512"),
            "custom YAML tags",
        ),
        (
            "tagged sequence item",
            format!("{}items:\n  - !x 1\n", valid_yaml()),
            "custom YAML tags",
        ),
        (
            "merge key <<",
            format!("base: &b\n  lora_mib: 512\n<<: *b\n{}", valid_yaml()),
            "YAML merge key",
        ),
        (
            "non-ASCII key",
            valid_yaml().replace("seed: 42", "s\u{0435}ed: 42"),
            "non-ASCII YAML key",
        ),
    ] {
        let r = verify_finetune_recipe(&doc);
        assert!(!r.passed, "{label} must fail");
        assert!(
            r.violations.iter().any(|v| v.contains(needle)),
            "{label}: expected `{needle}` in {:?}",
            r.violations
        );
    }

    // Schema failures: duplicate key, missing field, unknown field, multi-doc
    for (label, doc, needle) in [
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
        assert!(
            r.violations[0].starts_with("invalid finetune-recipe schema:")
                && r.violations[0].contains(needle),
            "{label}: expected `{needle}` in {:?}",
            r.violations
        );
    }
}
