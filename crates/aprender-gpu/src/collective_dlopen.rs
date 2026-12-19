//! MHW-DIST-03: Zero-SDK filesystem soname path probe for `NCCL` (`libnccl.so.2`) and `RCCL`
//! (`librccl.so.1`) plus pure-CPU Ring `AllReduce` byte-budget accounting.
//!
//! Lives in `crates/aprender-gpu` so `crates/aprender-distribute` preserves
//! `#![deny(unsafe_code)]` (Fable52 P0-5).

use std::path::{Path, PathBuf};

/// Ordered NVIDIA `NCCL` shared library sonames probed at runtime.
pub const NCCL_SONAMES: [&str; 2] = ["libnccl.so.2", "libnccl.so"];

/// Ordered AMD `RCCL` shared library sonames probed at runtime.
pub const RCCL_SONAMES: [&str; 2] = ["librccl.so.1", "librccl.so"];

/// Collective communication vendor resolved via filesystem soname path probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollectiveVendor {
    /// NVIDIA `NCCL` (`libnccl.so.2`).
    Nccl,
    /// AMD `RCCL` (`librccl.so.1` / `librccl.so`).
    Rccl,
}

/// Outcome of probing `NCCL`/`RCCL` shared libraries on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollectiveProbe {
    /// Collective library regular file found on disk (does not call `dlopen`).
    Available {
        /// Resolved collective vendor (`NCCL` or `RCCL`).
        vendor: CollectiveVendor,
        /// Full path to the versioned shared library.
        lib_path: PathBuf,
    },
    /// Neither `NCCL` nor `RCCL` was found; caller must fall back to PP or fail closed.
    NotAvailable {
        /// Human-readable reason naming probed sonames.
        reason: String,
    },
}

/// Probe `search_dirs` for `libnccl.so.2`/`libnccl.so` (when `prefer_nccl`) or `librccl.so.*`.
#[must_use]
pub fn probe_collective_library(search_dirs: &[&Path], prefer_nccl: bool) -> CollectiveProbe {
    let order: [(CollectiveVendor, &[&str]); 2] = if prefer_nccl {
        [
            (CollectiveVendor::Nccl, &NCCL_SONAMES),
            (CollectiveVendor::Rccl, &RCCL_SONAMES),
        ]
    } else {
        [
            (CollectiveVendor::Rccl, &RCCL_SONAMES),
            (CollectiveVendor::Nccl, &NCCL_SONAMES),
        ]
    };
    for (vendor, sonames) in order {
        for name in sonames {
            for dir in search_dirs {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return CollectiveProbe::Available {
                        vendor,
                        lib_path: candidate,
                    };
                }
            }
        }
    }
    CollectiveProbe::NotAvailable {
        reason: format!(
            "no NCCL/RCCL collective library found (probed {:?} and {:?})",
            NCCL_SONAMES, RCCL_SONAMES
        ),
    }
}

/// Pure-CPU Ring `AllReduce` byte budget for `world_size` homogeneous GPUs.
///
/// Ring `AllReduce` transfers `2 * (world_size - 1) / world_size * payload_bytes` per rank.
///
/// # Errors
/// Fails closed if `world_size < 2` or `payload_bytes == 0`.
pub fn ring_allreduce_bytes_per_rank(world_size: usize, payload_bytes: u64) -> Result<u64, String> {
    if world_size < 2 || payload_bytes == 0 {
        return Err("ring allreduce: world_size must be >= 2 and payload_bytes > 0".into());
    }
    let num = 2u128
        .checked_mul(world_size as u128 - 1)
        .and_then(|v| v.checked_mul(u128::from(payload_bytes)))
        .ok_or_else(|| "ring allreduce: u128 overflow".to_string())?;
    let per_rank = num / world_size as u128;
    u64::try_from(per_rank).map_err(|_| "ring allreduce: byte count overflow".into())
}

#[cfg(test)]
#[path = "collective_dlopen_tests.rs"]
mod collective_dlopen_tests;
