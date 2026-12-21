use super::*;

#[test]
fn qwen4_35b_a3b_alias_resolves_exact_and_case_folded() {
    let expected = Some("hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M".to_string());
    assert_eq!(resolve_short_name("qwen4:35b-a3b"), expected);
    assert_eq!(resolve_short_name("Qwen4:35B-A3B"), expected);
}

#[test]
fn unknown_family_tag_returns_none_and_suggests_qwen4_alias() {
    assert_eq!(resolve_short_name("qwen4:35b-a3x"), None);
    let suggestions = did_you_mean("qwen4:35b-a3x", 2);
    assert!(
        suggestions.contains(&"qwen4:35b-a3b"),
        "expected qwen4:35b-a3b suggestion, got {suggestions:?}"
    );
}

#[test]
fn workspace_and_crate_aliases_yaml_are_byte_identical() {
    let crate_yaml = include_str!("../../configs/aliases.yaml");
    let root_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/aliases.yaml");
    let root_yaml = std::fs::read_to_string(&root_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", root_path.display()));
    assert_eq!(
        crate_yaml, root_yaml,
        "configs/aliases.yaml and crates/apr-cli/configs/aliases.yaml must stay byte-identical"
    );
}
