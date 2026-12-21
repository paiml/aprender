//! Consolidated integration test harness for `aprender-rag` (11 standalone test modules -> 1 binary).
//! Reduces Cargo integration test binary link count by 10 (11 -> 1) while preserving exact test parity.
//! `falsify_rerank_xenc_002.rs` stays top-level so `scripts/check_tree_reader_tests.sh` discovers it,
//! and `nemotron_integration.rs` (`#![cfg(feature = "nemotron")]`) stays top-level.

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
#[path = "rag_consolidated/property_tests.rs"]
mod property_tests;

fn collect_rs_rel_paths(root: &std::path::Path, dir: &std::path::Path, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).expect("read rag_consolidated dir") {
        let entry = entry.expect("read dir entry");
        let path = entry.path();
        if path.is_dir() {
            collect_rs_rel_paths(root, &path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            let rel =
                path.strip_prefix(root).expect("strip prefix").to_string_lossy().replace('\\', "/");
            out.push(rel);
        }
    }
}

/// Live libtest-backed parity guard:
/// 1. Executes `current_exe() --list --format terse` and asserts exact `(module, count, first_test)`
///    for all 11 consolidated modules (46 tests total) — kills any deleted/commented/cfg-gated
///    module, any `#![cfg(any())]` inside a moved module, any `#[path]` swap, or any deleted test.
/// 2. Executes `current_exe() --list --ignored --format terse` and asserts 0 ignored tests.
/// 3. Recursively walks `tests/rag_consolidated/` (failing closed on any I/O error) and asserts
///    the exact 11 `.rs` files exist with no hidden nested modules.
#[test]
fn all_11_consolidated_modules_pin_exact_compiled_tests() {
    let exe = std::env::current_exe().expect("current_exe");

    let listed = std::process::Command::new(&exe)
        .args(["--list", "--format", "terse"])
        .output()
        .expect("run self --list");
    assert!(listed.status.success(), "--list exited non-zero");
    let stdout = String::from_utf8(listed.stdout).expect("utf8 --list stdout");

    let mut per_mod: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for line in stdout.lines() {
        if let Some(full) = line.strip_suffix(": test") {
            if let Some((module, test_name)) = full.split_once("::") {
                per_mod.entry(module.to_string()).or_default().push(test_name.to_string());
            }
        }
    }
    let actual: Vec<(String, usize, String)> = per_mod
        .into_iter()
        .map(|(m, mut names)| {
            names.sort();
            let first = names.first().cloned().unwrap_or_default();
            (m, names.len(), first)
        })
        .collect();

    const EXPECTED: &[(&str, usize, &str)] = &[
        ("falsify_hybrid_001", 2, "fixture_legs_cover_overlapping_but_distinct_subsets"),
        ("falsify_hybrid_002", 3, "trait_method_matches_explicit_combine"),
        ("falsify_hybrid_003", 3, "bm25_default_constructor_has_no_custom_tokenizer"),
        ("falsify_hybrid_004", 3, "bm25_batch_index_within_budget"),
        ("falsify_rerank_mmr_001", 2, "fixture_recall_baseline_is_one_half"),
        ("falsify_rerank_mmr_002", 4, "mmr_lambda_changes_the_output_order"),
        ("falsify_rerank_rrf_001", 2, "ndcg_self_consistency"),
        ("falsify_rerank_rrf_002", 3, "rrf_distinct_scores_on_rotational_fixture"),
        ("falsify_rerank_xenc_001", 3, "rerank_empty_candidates_is_fast_and_returns_empty"),
        ("integration", 10, "test_context_assembly_with_citations"),
        ("property_tests", 11, "prop_cosine_similarity_bounded"),
    ];
    let expected: Vec<(String, usize, String)> =
        EXPECTED.iter().map(|(m, c, f)| ((*m).to_string(), *c, (*f).to_string())).collect();
    assert_eq!(
        actual, expected,
        "compiled per-module test counts and anchor names must match all 11 modules (46 tests)"
    );

    let ignored = std::process::Command::new(&exe)
        .args(["--list", "--ignored", "--format", "terse"])
        .output()
        .expect("run self --list --ignored");
    assert!(ignored.status.success(), "--list --ignored exited non-zero");
    let ignored_tests: Vec<&str> = std::str::from_utf8(&ignored.stdout)
        .expect("utf8 --list --ignored")
        .lines()
        .filter(|l| l.ends_with(": test"))
        .collect();
    assert!(ignored_tests.is_empty(), "no consolidated test may be #[ignore]d: {ignored_tests:?}");

    let mod_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/rag_consolidated");
    let mut files = Vec::new();
    collect_rs_rel_paths(&mod_dir, &mod_dir, &mut files);
    files.sort();
    let expected_files: Vec<String> = EXPECTED.iter().map(|(m, _, _)| format!("{m}.rs")).collect();
    assert_eq!(
        files, expected_files,
        "recursive tests/rag_consolidated/**/*.rs must match the exact 11 modules"
    );
}
