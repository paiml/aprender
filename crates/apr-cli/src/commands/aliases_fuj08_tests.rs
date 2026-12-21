use super::*;

#[test]
fn qwen4_35b_a3b_alias_resolves_exact_and_case_folded() {
    let expected = Some("hf://unsloth/Qwen4-35B-A3B-GGUF".to_string());
    let resolved = resolve_short_name("qwen4:35b-a3b");
    assert_eq!(resolved, expected);
    assert_eq!(resolve_short_name("Qwen4:35B-A3B"), expected);

    // Must reject untrimmed whitespace (pins no implicit trim in resolve_short_name).
    assert_eq!(resolve_short_name("qwen4:35b-a3b "), None);
    assert_eq!(resolve_short_name(" qwen4:35b-a3b"), None);

    // Resolved URI must split cleanly into org/repo for resolve_hf_model (no colon in repo segment).
    let uri = resolved.expect("resolved URI");
    let stripped = uri.strip_prefix("hf://").expect("hf:// scheme");
    let parts: Vec<&str> = stripped.split('/').collect();
    assert_eq!(parts, vec!["unsloth", "Qwen4-35B-A3B-GGUF"]);
    assert!(!parts[1].contains(':'));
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
