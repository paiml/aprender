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

fn has_uncommented_mod_decl(src: &str, stem: &str) -> bool {
    let want = format!("mod {stem};");
    src.lines().any(|line| line.trim() == want)
}

#[test]
fn all_11_consolidated_modules_are_declared() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mod_dir = manifest_dir.join("tests/rag_consolidated");
    let harness = std::fs::read_to_string(manifest_dir.join("tests/rag_consolidated.rs"))
        .expect("read rag_consolidated.rs");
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
    assert_eq!(files.len(), 11, "expected 11 modules in rag_consolidated/");
    for stem in &files {
        assert!(
            has_uncommented_mod_decl(&harness, stem),
            "rag_consolidated.rs missing uncommented `mod {stem};`"
        );
    }
}

#[test]
fn commented_out_mod_decl_is_rejected() {
    assert!(!has_uncommented_mod_decl(
        "// #[path = \"rag_consolidated/integration.rs\"]\n// mod integration;\n",
        "integration",
    ));
    assert!(!has_uncommented_mod_decl("/* mod integration; */\n", "integration",));
    assert!(has_uncommented_mod_decl(
        "#[path = \"rag_consolidated/integration.rs\"]\nmod integration;\n",
        "integration",
    ));
}
