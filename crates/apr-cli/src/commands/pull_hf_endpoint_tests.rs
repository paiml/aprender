// =========================================================================
// CRUX-A-08 (#9892 Item 10): `apr pull` honors `HF_ENDPOINT`.
// Pure, env-mutation-free tests safe for parallel execution.
// =========================================================================

#[test]
fn pull_urls_respect_custom_hf_endpoint_without_leaking_default_host() {
    use super::super::hf_endpoint;

    let endpoint = hf_endpoint::resolve_endpoint([(
        hf_endpoint::HF_ENDPOINT_ENV,
        "https://kipu.example.org/",
    )])
    .expect("valid custom HF_ENDPOINT");
    assert_eq!(endpoint, "https://kipu.example.org");

    let single = hf_endpoint::pull_url(&endpoint, "org/repo", "main", "model.gguf");
    let sharded_base = hf_endpoint::resolve_base_url(&endpoint, "org/repo", "main");
    let index = hf_endpoint::pull_url(
        &endpoint,
        "org/repo",
        "main",
        "model.safetensors.index.json",
    );
    let api = hf_endpoint::model_api_url(&endpoint, "org/repo");
    let ds_file = hf_endpoint::dataset_file_url(&endpoint, "org/ds", "main", "train.parquet");
    let ds_tree = hf_endpoint::dataset_tree_api_url(&endpoint, "org/ds", "main");

    assert_eq!(
        single,
        "https://kipu.example.org/org/repo/resolve/main/model.gguf"
    );
    assert_eq!(
        sharded_base,
        "https://kipu.example.org/org/repo/resolve/main"
    );
    assert_eq!(
        index,
        "https://kipu.example.org/org/repo/resolve/main/model.safetensors.index.json"
    );
    assert_eq!(api, "https://kipu.example.org/api/models/org/repo");
    assert_eq!(
        ds_file,
        "https://kipu.example.org/datasets/org/ds/resolve/main/train.parquet"
    );
    assert_eq!(
        ds_tree,
        "https://kipu.example.org/api/datasets/org/ds/tree/main?recursive=1"
    );

    for url in [&single, &sharded_base, &index, &api, &ds_file, &ds_tree] {
        assert!(
            hf_endpoint::url_targets_endpoint(url, &endpoint),
            "URL must target custom endpoint: {url}"
        );
        assert!(
            !url.contains("huggingface.co"),
            "URL leaked canonical host despite HF_ENDPOINT override: {url}"
        );
    }
}

#[test]
fn pull_urls_default_to_huggingface_co_when_hf_endpoint_unset() {
    use super::super::hf_endpoint;

    let endpoint = hf_endpoint::resolve_endpoint(std::iter::empty::<(&str, &str)>())
        .expect("unset HF_ENDPOINT resolves to default");
    assert_eq!(endpoint, "https://huggingface.co");

    assert_eq!(
        hf_endpoint::pull_url(&endpoint, "org/repo", "main", "model.gguf"),
        "https://huggingface.co/org/repo/resolve/main/model.gguf"
    );
    assert_eq!(
        hf_endpoint::resolve_base_url(&endpoint, "org/repo", "main"),
        "https://huggingface.co/org/repo/resolve/main"
    );
    assert_eq!(
        hf_endpoint::model_api_url(&endpoint, "org/repo"),
        "https://huggingface.co/api/models/org/repo"
    );
    assert_eq!(
        hf_endpoint::dataset_file_url(&endpoint, "org/ds", "main", "train.parquet"),
        "https://huggingface.co/datasets/org/ds/resolve/main/train.parquet"
    );
    assert_eq!(
        hf_endpoint::dataset_tree_api_url(&endpoint, "org/ds", "main"),
        "https://huggingface.co/api/datasets/org/ds/tree/main?recursive=1"
    );
}

#[test]
fn pull_dry_run_report_surfaces_custom_and_default_endpoint() {
    let custom = DryRunReport {
        model: "qwen2.5-coder".to_string(),
        resolved: "hf://Qwen/Qwen2.5-Coder-1.5B-Instruct".to_string(),
        endpoint: "https://kipu.example.org".to_string(),
        revision: "main".to_string(),
        revision_kind: "Branch".to_string(),
        offline: false,
    };
    let json_out = custom.stdout(true);
    let parsed: serde_json::Value =
        serde_json::from_str(&json_out).expect("dry-run JSON must parse");
    assert_eq!(parsed["endpoint"], "https://kipu.example.org");
    assert!(custom.stdout(false).contains("https://kipu.example.org"));

    let default = DryRunReport {
        endpoint: super::super::hf_endpoint::DEFAULT_HF_ENDPOINT.to_string(),
        ..custom
    };
    let parsed_default: serde_json::Value =
        serde_json::from_str(&default.stdout(true)).expect("dry-run JSON must parse");
    assert_eq!(parsed_default["endpoint"], "https://huggingface.co");
}
