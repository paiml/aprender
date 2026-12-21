//! Consolidated integration test harness for aprender-rag (12 standalone test modules).
//! Reduces Cargo integration test binary link count by 11 (12 -> 1) with exact 50-test parity.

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
#[path = "rag_consolidated/falsify_rerank_xenc_002.rs"]
mod falsify_rerank_xenc_002;
#[path = "rag_consolidated/integration.rs"]
mod integration;
#[path = "rag_consolidated/property_tests.rs"]
mod property_tests;
