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
