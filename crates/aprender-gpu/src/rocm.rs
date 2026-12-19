//! MHW-ROCM-01: Pure-CPU AMD ROCm/HIP planner + zero-SDK filesystem soname path probe.
//!
//! Avoids any build-time ROCm SDK dependency on `crates.io`:
//! - Probes versioned sonames `libamdhip64.so.{6,5}` and `libhiprtc.so.{6,5}` at runtime.
//! - Classifies `gcnArchName` into Wave64 (CDNA `gfx9xx`) vs Wave32 (RDNA `gfx10xx/11xx/12xx`).
//! - Computes deterministic HSACO disk cache keys `(gcnArchName, hipRuntimeVersion, sha256)`.

use std::path::{Path, PathBuf};

/// Ordered HIP runtime shared library sonames checked on disk (newest first).
pub const ROCM_HIP_SONAMES: [&str; 2] = ["libamdhip64.so.6", "libamdhip64.so.5"];

/// Ordered HIPRTC runtime compiler sonames checked on disk (newest first).
pub const ROCM_HIPRTC_SONAMES: [&str; 2] = ["libhiprtc.so.6", "libhiprtc.so.5"];

/// AMD GCN/CDNA/RDNA wavefront width (`__AMDGCN_WAVEFRONT_SIZE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RocmWavefront {
    /// RDNA 1/2/3/4 (`gfx10xx`, `gfx11xx`, `gfx12xx`): 32 lanes per wavefront.
    Wave32 = 32,
    /// CDNA 1/2/3 (`gfx908`, `gfx90a`, `gfx942`) & Vega (`gfx906`): 64 lanes per wavefront.
    Wave64 = 64,
}

impl RocmWavefront {
    /// Classify a HIP `gcnArchName` (stripping optional `:sramecc+:xnack-` target features).
    ///
    /// # Errors
    /// Returns an error if `gcn_arch_name` is empty or unrecognized (fail-closed).
    pub fn for_gcn_arch(gcn_arch_name: &str) -> Result<Self, String> {
        let base = gcn_arch_name.split(':').next().unwrap_or("").trim();
        if base.is_empty() || !base.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(format!(
                "rocm planner: invalid gcnArchName '{gcn_arch_name}' (must be ASCII alphanumeric; fail-closed)"
            ));
        }
        if base.starts_with("gfx9") {
            Ok(Self::Wave64)
        } else if base.starts_with("gfx10")
            || base.starts_with("gfx11")
            || base.starts_with("gfx12")
        {
            Ok(Self::Wave32)
        } else {
            Err(format!(
                "rocm planner: unrecognized gcnArchName '{gcn_arch_name}' (fail-closed)"
            ))
        }
    }

    /// Ballot mask bit-width in HIP (`uint64_t` for both Wave32 and Wave64; upper 32 bits 0 on Wave32).
    #[must_use]
    pub const fn lanes(self) -> u32 {
        self as u32
    }
}

/// Deterministic HSACO disk cache key (`(gcnArchName, hipRuntimeVersion, sourceSha256)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RocmHsacoCacheKey {
    gcn_arch: String,
    hip_runtime_version: i32,
    source_sha256: String,
}

impl RocmHsacoCacheKey {
    /// Normalized target arch without feature suffixes (e.g. `gfx1100`, `gfx942`).
    #[must_use]
    pub fn gcn_arch(&self) -> &str {
        &self.gcn_arch
    }

    /// HIP runtime version integer from `hipRuntimeGetVersion`.
    #[must_use]
    pub const fn hip_runtime_version(&self) -> i32 {
        self.hip_runtime_version
    }

    /// 64-char lowercase hex SHA-256 of the HIP kernel source + compile flags.
    #[must_use]
    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }

    /// Construct and validate a cache key.
    ///
    /// # Errors
    /// Fails closed if `gcn_arch_name` is unknown, `hip_runtime_version <= 0`, or `source_sha256`
    /// is not 64 lowercase hex characters.
    pub fn new(
        gcn_arch_name: &str,
        hip_runtime_version: i32,
        source_sha256: &str,
    ) -> Result<Self, String> {
        let _wf = RocmWavefront::for_gcn_arch(gcn_arch_name)?;
        if hip_runtime_version <= 0 {
            return Err(format!(
                "rocm cache key: hip_runtime_version must be > 0, got {hip_runtime_version}"
            ));
        }
        if source_sha256.len() != 64
            || !source_sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return Err("rocm cache key: source_sha256 must be 64 lowercase hex chars".into());
        }
        let gcn_arch = gcn_arch_name
            .split(':')
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        Ok(Self {
            gcn_arch,
            hip_runtime_version,
            source_sha256: source_sha256.to_string(),
        })
    }

    /// Deterministic cache file path inside `cache_dir`.
    #[must_use]
    pub fn cache_path(&self, cache_dir: &Path) -> PathBuf {
        let short_sha = &self.source_sha256[..16];
        cache_dir.join(format!(
            "{}-hip{}-{short_sha}.hsaco",
            self.gcn_arch, self.hip_runtime_version
        ))
    }

    /// HIPRTC `--offload-arch=<gcn_arch>` compiler flag.
    #[must_use]
    pub fn offload_arch_flag(&self) -> String {
        format!("--offload-arch={}", self.gcn_arch)
    }
}

/// Result of probing versioned ROCm/HIP shared libraries on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RocmRuntimeProbe {
    /// Both `libamdhip64` and `libhiprtc` regular files were found on disk (does not call `dlopen`).
    Available {
        /// Resolved `libamdhip64.so.*` path.
        hip_lib: PathBuf,
        /// Resolved `libhiprtc.so.*` path.
        hiprtc_lib: PathBuf,
    },
    /// ROCm runtime libraries are absent on this host (`NOT_RUN` / fail-closed).
    NotAvailable {
        /// Human-readable reason naming missing sonames.
        reason: String,
    },
}

/// Probe `search_dirs` for versioned `libamdhip64.so.{6,5}` and `libhiprtc.so.{6,5}`
/// without linking against any ROCm SDK at build time.
#[must_use]
pub fn probe_rocm_sonames(search_dirs: &[&Path]) -> RocmRuntimeProbe {
    let find_first = |sonames: &[&str]| -> Option<PathBuf> {
        for name in sonames {
            for dir in search_dirs {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        None
    };
    match (
        find_first(&ROCM_HIP_SONAMES),
        find_first(&ROCM_HIPRTC_SONAMES),
    ) {
        (Some(hip_lib), Some(hiprtc_lib)) => RocmRuntimeProbe::Available {
            hip_lib,
            hiprtc_lib,
        },
        (hip, hiprtc) => RocmRuntimeProbe::NotAvailable {
            reason: format!(
                "AMD ROCm runtime not found (hip={:?}, hiprtc={:?}; probed {:?} and {:?})",
                hip, hiprtc, ROCM_HIP_SONAMES, ROCM_HIPRTC_SONAMES
            ),
        },
    }
}

#[cfg(test)]
#[path = "rocm_tests.rs"]
mod rocm_tests;
