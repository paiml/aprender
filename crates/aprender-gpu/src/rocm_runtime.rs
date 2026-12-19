//! MHW-ROCM-03: Zero-SDK ROCm/HIP HSACO disk cache & `hipGraphExec_t` decode capture plan.
//!
//! Composes [`crate::rocm::RocmHsacoCacheKey`] with atomic HSACO persistence and validates
//! per-layer kernel launch nodes against Wave32/Wave64 alignment before graph capture.

use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::rocm::{RocmHsacoCacheKey, RocmWavefront};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Atomic on-disk cache for compiled AMD HSACO kernel binaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HsacoDiskCache {
    cache_dir: PathBuf,
}

impl HsacoDiskCache {
    /// Construct a cache rooted at `cache_dir`.
    ///
    /// # Errors
    /// Fails closed if `cache_dir` is empty or contains a `..` parent-directory component.
    pub fn new(cache_dir: PathBuf) -> Result<Self, String> {
        if cache_dir.as_os_str().is_empty()
            || cache_dir.components().any(|c| c == Component::ParentDir)
        {
            return Err("rocm hsaco cache: invalid cache_dir (empty or contains '..')".into());
        }
        Ok(Self { cache_dir })
    }

    /// Return the configured cache root directory.
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Return a unique atomic temporary write path for `key` (includes PID and monotonic counter).
    #[must_use]
    pub fn temp_path(&self, key: &RocmHsacoCacheKey) -> PathBuf {
        let path = key.cache_path(&self.cache_dir);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            "{}.tmp.{}.{seq}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("kernel"),
            std::process::id()
        );
        self.cache_dir.join(tmp_name)
    }

    /// Load a cached HSACO binary for `key`, or invoke `compile` and persist atomically.
    ///
    /// Returns `(hsaco_bytes, cache_hit)`.
    ///
    /// # Errors
    /// Fails closed if `compile` returns an error or empty HSACO bytes, or on filesystem I/O failure.
    pub fn load_or_compile<F>(
        &self,
        key: &RocmHsacoCacheKey,
        compile: F,
    ) -> Result<(Vec<u8>, bool), String>
    where
        F: FnOnce() -> Result<Vec<u8>, String>,
    {
        let tmp_path = self.temp_path(key);
        self.load_or_compile_with_tmp(key, &tmp_path, compile)
    }

    pub(crate) fn load_or_compile_with_tmp<F>(
        &self,
        key: &RocmHsacoCacheKey,
        tmp_path: &Path,
        compile: F,
    ) -> Result<(Vec<u8>, bool), String>
    where
        F: FnOnce() -> Result<Vec<u8>, String>,
    {
        let path = key.cache_path(&self.cache_dir);
        if path.is_file() {
            let bytes =
                std::fs::read(&path).map_err(|e| format!("rocm hsaco cache: read failed: {e}"))?;
            if !bytes.is_empty() {
                return Ok((bytes, true));
            }
        }
        let bytes = compile()?;
        if bytes.is_empty() {
            return Err("rocm hsaco cache: compiler returned empty HSACO binary".into());
        }
        std::fs::create_dir_all(&self.cache_dir)
            .map_err(|e| format!("rocm hsaco cache: mkdir failed: {e}"))?;
        std::fs::write(tmp_path, &bytes)
            .map_err(|e| format!("rocm hsaco cache: write failed: {e}"))?;
        if let Err(e) = std::fs::rename(tmp_path, &path) {
            let _ = std::fs::remove_file(tmp_path);
            return Err(format!("rocm hsaco cache: atomic rename failed: {e}"));
        }
        Ok((bytes, false))
    }
}

/// A single validated kernel node scheduled inside a `hipGraphExec_t` decode graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RocmGraphKernelNode {
    /// Exported `extern "C" __global__` symbol name.
    pub symbol: &'static str,
    /// Grid dimensions `(grid_x, grid_y, grid_z)`.
    pub grid: (u32, u32, u32),
    /// Block dimensions `(block_x, block_y, block_z)`.
    pub block: (u32, u32, u32),
}

/// Validated `hipGraphExec_t` decode capture plan aligned to target [`RocmWavefront`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RocmDecodeGraphPlan {
    wavefront: RocmWavefront,
    nodes: Vec<RocmGraphKernelNode>,
}

fn validate_node(node: &RocmGraphKernelNode, lanes: u32) -> Result<(), String> {
    if node.symbol.is_empty() {
        return Err("rocm graph plan: kernel symbol must be non-empty".into());
    }
    let dims = [
        node.grid.0,
        node.grid.1,
        node.grid.2,
        node.block.0,
        node.block.1,
        node.block.2,
    ];
    if dims.contains(&0) {
        return Err(format!(
            "rocm graph plan: zero grid/block dim in node '{}'",
            node.symbol
        ));
    }
    if node.block.0 % lanes != 0 {
        return Err(format!(
            "rocm graph plan: block_x {} not aligned to wavefront {lanes} in '{}'",
            node.block.0, node.symbol
        ));
    }
    Ok(())
}

impl RocmDecodeGraphPlan {
    /// Validate and construct a decode graph plan for `wavefront`.
    ///
    /// # Errors
    /// Fails closed if `nodes` is empty, any symbol is empty, any grid/block dimension is `0`,
    /// or any node's `block.0` is not a multiple of `wavefront.lanes()`.
    pub fn build(
        wavefront: RocmWavefront,
        nodes: Vec<RocmGraphKernelNode>,
    ) -> Result<Self, String> {
        if nodes.is_empty() {
            return Err("rocm graph plan: at least one kernel node required".into());
        }
        let lanes = wavefront.lanes();
        for node in &nodes {
            validate_node(node, lanes)?;
        }
        Ok(Self { wavefront, nodes })
    }

    /// Target wavefront width for this graph.
    #[must_use]
    pub const fn wavefront(&self) -> RocmWavefront {
        self.wavefront
    }

    /// Ordered kernel nodes scheduled in this decode graph.
    #[must_use]
    pub fn nodes(&self) -> &[RocmGraphKernelNode] {
        &self.nodes
    }
}

#[cfg(test)]
#[path = "rocm_runtime_tests.rs"]
mod rocm_runtime_tests;
