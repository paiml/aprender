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

/// Compiler-enforced module parity guard:
/// - `use <mod> as _;` causes a hard rustc compile error if any of the 11 modules is deleted,
///   commented out, `#[cfg]`-gated, or hidden inside a nested module/raw string.
/// - Directory scan asserts `tests/rag_consolidated/*.rs` matches the exact 11-module manifest.
#[test]
#[allow(unused_imports)]
fn all_11_consolidated_modules_are_compiled() {
    use falsify_hybrid_001 as _;
    use falsify_hybrid_002 as _;
    use falsify_hybrid_003 as _;
    use falsify_hybrid_004 as _;
    use falsify_rerank_mmr_001 as _;
    use falsify_rerank_mmr_002 as _;
    use falsify_rerank_rrf_001 as _;
    use falsify_rerank_rrf_002 as _;
    use falsify_rerank_xenc_001 as _;
    use integration as _;
    use property_tests as _;

    const EXPECTED: &[&str] = &[
        "falsify_hybrid_001",
        "falsify_hybrid_002",
        "falsify_hybrid_003",
        "falsify_hybrid_004",
        "falsify_rerank_mmr_001",
        "falsify_rerank_mmr_002",
        "falsify_rerank_rrf_001",
        "falsify_rerank_rrf_002",
        "falsify_rerank_xenc_001",
        "integration",
        "property_tests",
    ];
    let mod_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/rag_consolidated");
    let mut files: Vec<String> = std::fs::read_dir(&mod_dir)
        .expect("read rag_consolidated dir")
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let p = e.path();
            (p.extension().and_then(|s| s.to_str()) == Some("rs"))
                .then(|| p.file_stem().and_then(|s| s.to_str()).map(String::from))
                .flatten()
        })
        .collect();
    files.sort();
    assert_eq!(files, EXPECTED, "tests/rag_consolidated/*.rs must match the 11 compiled modules");
}
