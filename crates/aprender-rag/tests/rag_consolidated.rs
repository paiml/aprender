//! Consolidated integration test harness for `aprender-rag` (10 standalone test modules -> 1 binary).
//! Reduces Cargo integration test binary link count by 9 (10 -> 1) while preserving exact test parity.
//! Kept top-level: `property_tests.rs` (`scripts/ci.sh:42` runs `--test property_tests`),
//! `falsify_rerank_xenc_002.rs` (intra-crate `include_str!`), and `nemotron_integration.rs` (feature-gated).

#[path = "rag_consolidated/falsify_hybrid_001.rs"]
mod falsify_hybrid_001;
#[path = "rag_consolidated/falsify_hybrid_002.rs"]
mod falsify_hybrid_002;
#[path = "rag_consolidated/falsify_hybrid_003.rs"]
mod falsify_hybrid_003;
#[path = "rag_consolidated/falsify_hybrid_004.rs"]
mod falsify_hybrid_004;
#[path = "rag_consolidated/falsify_rerank_mmr_001.rs"]
mod falsify_rerank_mmr_001;
#[path = "rag_consolidated/falsify_rerank_mmr_002.rs"]
mod falsify_rerank_mmr_002;
#[path = "rag_consolidated/falsify_rerank_rrf_001.rs"]
mod falsify_rerank_rrf_001;
#[path = "rag_consolidated/falsify_rerank_rrf_002.rs"]
mod falsify_rerank_rrf_002;
#[path = "rag_consolidated/falsify_rerank_xenc_001.rs"]
mod falsify_rerank_xenc_001;
#[path = "rag_consolidated/integration.rs"]
mod integration;

const EXPECTED_TESTS: &[&str] = &[
    "all_10_consolidated_modules_pin_every_compiled_test",
    "falsify_hybrid_001::fixture_legs_cover_overlapping_but_distinct_subsets",
    "falsify_hybrid_001::hybrid_beats_max_of_legs_by_5pts",
    "falsify_hybrid_002::trait_method_matches_explicit_combine",
    "falsify_hybrid_002::trait_method_populates_per_leg_scores_when_present",
    "falsify_hybrid_002::trait_method_respects_k_truncation",
    "falsify_hybrid_003::bm25_default_constructor_has_no_custom_tokenizer",
    "falsify_hybrid_003::bm25_uses_injected_tokenizer",
    "falsify_hybrid_003::tokenizer_trait_is_public_and_reusable",
    "falsify_hybrid_004::bm25_batch_index_within_budget",
    "falsify_hybrid_004::bm25_per_doc_cost_is_sub_millisecond_on_average",
    "falsify_hybrid_004::bm25_search_after_batch_returns_results",
    "falsify_rerank_mmr_001::fixture_recall_baseline_is_one_half",
    "falsify_rerank_mmr_001::mmr_increases_diversity_within_recall_budget",
    "falsify_rerank_mmr_002::mmr_lambda_changes_the_output_order",
    "falsify_rerank_mmr_002::mmr_lambda_one_is_identity",
    "falsify_rerank_mmr_002::mmr_lambda_one_top_k_smaller_than_input",
    "falsify_rerank_mmr_002::mmr_lambda_one_with_uniform_relevance_preserves_input_first_seen",
    "falsify_rerank_rrf_001::ndcg_self_consistency",
    "falsify_rerank_rrf_001::rrf_beats_single_retriever_ndcg10",
    "falsify_rerank_rrf_002::rrf_distinct_scores_on_rotational_fixture",
    "falsify_rerank_rrf_002::rrf_is_input_order_invariant",
    "falsify_rerank_rrf_002::rrf_three_way_input_swap_consistency",
    "falsify_rerank_xenc_001::rerank_empty_candidates_is_fast_and_returns_empty",
    "falsify_rerank_xenc_001::rerank_scales_sub_quadratically_on_doubling_input",
    "falsify_rerank_xenc_001::rerank_top_100_within_budget",
    "harness_guard_rejects_rename_ignored_root_and_nested_files",
    "integration::test_context_assembly_with_citations",
    "integration::test_different_chunking_strategies",
    "integration::test_empty_document_handling",
    "integration::test_end_to_end_rag_pipeline",
    "integration::test_fusion_strategies_produce_results",
    "integration::test_large_document_chunking",
    "integration::test_query_ranking_consistency",
    "integration::test_sidecar_resolution_selects_subtitle_loader",
    "integration::test_srt_full_pipeline_chunk_embed_retrieve",
    "integration::test_timestamp_metadata_survives_pipeline",
];

const EXPECTED_FILES: &[&str] = &[
    "falsify_hybrid_001.rs",
    "falsify_hybrid_002.rs",
    "falsify_hybrid_003.rs",
    "falsify_hybrid_004.rs",
    "falsify_rerank_mmr_001.rs",
    "falsify_rerank_mmr_002.rs",
    "falsify_rerank_rrf_001.rs",
    "falsify_rerank_rrf_002.rs",
    "falsify_rerank_xenc_001.rs",
    "integration.rs",
];

fn collect_rs_rel_paths(
    root: &std::path::Path,
    dir: &std::path::Path,
    out: &mut Vec<String>,
) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_rs_rel_paths(root, &path, out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            let rel =
                path.strip_prefix(root).expect("strip prefix").to_string_lossy().replace('\\', "/");
            out.push(rel);
        }
    }
    Ok(())
}

fn verify_harness(
    listed_stdout: &str,
    ignored_stdout: &str,
    files: &[String],
) -> Result<(), String> {
    let mut actual: Vec<&str> =
        listed_stdout.lines().filter_map(|l| l.strip_suffix(": test")).collect();
    actual.sort_unstable();
    if actual != EXPECTED_TESTS {
        return Err(format!("compiled test set mismatch: actual={actual:?}"));
    }
    let ignored_tests: Vec<&str> =
        ignored_stdout.lines().filter(|l| l.ends_with(": test")).collect();
    if !ignored_tests.is_empty() {
        return Err(format!("ignored tests present: {ignored_tests:?}"));
    }
    let expected_files: Vec<String> = EXPECTED_FILES.iter().map(|s| (*s).to_string()).collect();
    if files != expected_files.as_slice() {
        return Err(format!("file manifest mismatch: {files:?}"));
    }
    Ok(())
}

#[test]
fn all_10_consolidated_modules_pin_every_compiled_test() {
    let exe = std::env::current_exe().expect("current_exe");

    let listed = std::process::Command::new(&exe)
        .args(["--list", "--format", "terse"])
        .output()
        .expect("run self --list");
    assert!(listed.status.success(), "--list exited non-zero");
    let listed_stdout = String::from_utf8(listed.stdout).expect("utf8 --list stdout");

    let ignored = std::process::Command::new(&exe)
        .args(["--list", "--ignored", "--format", "terse"])
        .output()
        .expect("run self --list --ignored");
    assert!(ignored.status.success(), "--list --ignored exited non-zero");
    let ignored_stdout = String::from_utf8(ignored.stdout).expect("utf8 --list --ignored");

    let mod_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/rag_consolidated");
    let mut files = Vec::new();
    collect_rs_rel_paths(&mod_dir, &mod_dir, &mut files).expect("walk rag_consolidated");
    files.sort();

    verify_harness(&listed_stdout, &ignored_stdout, &files).expect("harness parity guard");
}

#[test]
fn harness_guard_rejects_rename_ignored_root_and_nested_files() {
    let valid_list: String = EXPECTED_TESTS.iter().map(|t| format!("{t}: test\n")).collect();
    let valid_files: Vec<String> = EXPECTED_FILES.iter().map(|s| (*s).to_string()).collect();
    assert!(verify_harness(&valid_list, "", &valid_files).is_ok());

    // Kills non-first test rename / count-preserving delete+add
    let renamed = valid_list.replace(
        "falsify_hybrid_001::hybrid_beats_max_of_legs_by_5pts",
        "falsify_hybrid_001::decoy_test",
    );
    assert!(verify_harness(&renamed, "", &valid_files).is_err());

    // Kills dropping root-level tests (including deleting the guard test itself)
    let without_guard =
        valid_list.replace("all_10_consolidated_modules_pin_every_compiled_test: test\n", "");
    assert!(verify_harness(&without_guard, "", &valid_files).is_err());

    // Kills deleting the --list --ignored check
    assert!(verify_harness(
        &valid_list,
        "falsify_hybrid_001::hybrid_beats_max_of_legs_by_5pts: test\n",
        &valid_files,
    )
    .is_err());

    // Kills deleting the file manifest check
    let mut with_extra = valid_files.clone();
    with_extra.push("sub/hidden.rs".to_string());
    assert!(verify_harness(&valid_list, "", &with_extra).is_err());

    // Kills removing recursion or error propagation in collect_rs_rel_paths
    let tmp = std::env::temp_dir().join(format!("aprender_rag_guard_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("sub")).expect("mkdir sub");
    std::fs::write(tmp.join("sub/hidden.rs"), "").expect("write hidden.rs");
    let mut walked = Vec::new();
    collect_rs_rel_paths(&tmp, &tmp, &mut walked).expect("walk tmp");
    let missing_err = collect_rs_rel_paths(&tmp, &tmp.join("missing"), &mut walked);
    let _ = std::fs::remove_dir_all(&tmp);
    assert_eq!(walked, vec!["sub/hidden.rs".to_string()]);
    assert!(missing_err.is_err());
}
