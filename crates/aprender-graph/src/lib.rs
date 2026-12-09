#![doc = include_str!("../README.md")]
#![warn(missing_docs)]
#![warn(clippy::all)]
#![warn(clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]

pub mod algorithms;
pub mod storage;

// GPU acceleration (Phase 3 - optional)
#[cfg(feature = "gpu")]
pub mod gpu;

// Re-export core types
pub use algorithms::{
    bfs, connected_components, dijkstra, dijkstra_path, find_callers, find_patterns, is_cyclic,
    kosaraju_scc, leiden, louvain, pagerank, toposort, CommunityDetectionResult, LeidenConfig,
    Pattern, PatternMatch, Severity,
};
pub use storage::{CsrGraph, NodeId};

#[cfg(feature = "gpu")]
pub use gpu::{
    gpu_bfs, gpu_bfs_paged, GpuBfsResult, GpuCsrBuffers, GpuDevice, GpuMemoryLimits, GraphTile,
    LruTileCache, PagingCoordinator, DEFAULT_MORSEL_SIZE,
};

// Error type
pub use anyhow::{Error, Result};
