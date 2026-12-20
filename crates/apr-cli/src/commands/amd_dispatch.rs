//! FUJ-14 (#8079): AMD RDNA1/RDNA3 ROCm (`MHW-ROCM-03` `#9223`) vs Mesa RADV Vulkan
//! dispatch-policy router for `intel` (2x W5700X `gfx1010`), `framework16`
//! (RX 7700S `gfx1102`), `t2fw13` (Phoenix1), and `t2yoga` (HawkPoint1).

use crate::error::{CliError, Result};

/// Supported AMD GPU architecture families and their native wavefront widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmdArch {
    /// RDNA1 (`gfx1010`, e.g. Radeon Pro W5700X) — Wave32.
    Rdna1Gfx1010,
    /// RDNA3 (`gfx1100`..`gfx1103`, e.g. RX 7700S / Phoenix1 / HawkPoint1) — Wave32.
    Rdna3Gfx11,
    /// Other RDNA/GFX targets (`gfx1030`, `gfx1201`, etc.) — Wave32.
    OtherRdnaWave32,
    /// CDNA (`gfx908` / `gfx90a` / `gfx942` / `gfx950`) — Wave64.
    CdnaWave64,
}

impl AmdArch {
    /// Parse and validate a `gcnArchName` string (rejects path traversal and non-`gfx` targets).
    pub fn from_gcn_arch(arch: &str) -> Result<Self> {
        if arch.is_empty()
            || !arch
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b':' | b'_' | b'+' | b'-'))
        {
            return Err(CliError::InvalidInput(format!(
                "invalid AMD gcnArchName {arch:?}"
            )));
        }
        let base = arch.split([':', '_']).next().unwrap_or("");
        match base {
            "gfx1010" | "gfx1011" | "gfx1012" | "gfx1013" => Ok(Self::Rdna1Gfx1010),
            "gfx1100" | "gfx1101" | "gfx1102" | "gfx1103" | "gfx1150" | "gfx1151" => {
                Ok(Self::Rdna3Gfx11)
            }
            "gfx1030" | "gfx1031" | "gfx1032" | "gfx1033" | "gfx1034" | "gfx1035" | "gfx1036"
            | "gfx1200" | "gfx1201" => Ok(Self::OtherRdnaWave32),
            "gfx900" | "gfx902" | "gfx904" | "gfx906" | "gfx908" | "gfx90a" | "gfx90c"
            | "gfx940" | "gfx941" | "gfx942" | "gfx950" => Ok(Self::CdnaWave64),
            _ => Err(CliError::BackendUnavailable(format!(
                "unsupported AMD gcnArchName {arch:?}"
            ))),
        }
    }

    /// Native wavefront lane count (`32` for RDNA/other `gfx*`, `64` for CDNA `gfx9*`).
    #[must_use]
    pub const fn wavefront_size(self) -> u32 {
        match self {
            Self::Rdna1Gfx1010 | Self::Rdna3Gfx11 | Self::OtherRdnaWave32 => 32,
            Self::CdnaWave64 => 64,
        }
    }
}

/// Selected AMD dispatch-policy route (policy selection only; shader execution lives in backend crates).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AmdDispatchRoute {
    /// Native ROCm/HIP runtime (`libamdhip64.so`) with `HsacoDiskCache` + `RocmDecodeGraphPlan`.
    RocmHipNative {
        arch: AmdArch,
        wavefront_size: u32,
        hip_lib_path: String,
    },
    /// Mesa RADV Vulkan route (zero ROCm SDK required; delegates execution to WGPU backend).
    RadvVulkanQuantized {
        arch: AmdArch,
        device_name: String,
        wavefront_size: u32,
    },
}

/// Select the AMD execution path with fail-closed exit-14 semantics (`FUJ-14`).
///
/// - Prefers native `libamdhip64` (`RocmHipNative`) when available.
/// - Refuses with [`CliError::BackendUnavailable`] (exit 14) if `explicit_rocm` is set
///   and `libamdhip64` is absent (never silently downgrades `--backend rocm` to Vulkan).
/// - Uses `RadvVulkanQuantized` when `explicit_rocm == false` and RADV Vulkan is ready.
pub fn select_amd_dispatch(
    gcn_arch: &str,
    device_name: &str,
    hip_lib_path: Option<&str>,
    radv_vulkan_ready: bool,
    explicit_rocm: bool,
) -> Result<AmdDispatchRoute> {
    let arch = AmdArch::from_gcn_arch(gcn_arch)?;
    let wavefront_size = arch.wavefront_size();
    if let Some(lib) = hip_lib_path.filter(|s| !s.trim().is_empty()) {
        return Ok(AmdDispatchRoute::RocmHipNative {
            arch,
            wavefront_size,
            hip_lib_path: lib.to_string(),
        });
    }
    if explicit_rocm {
        return Err(CliError::BackendUnavailable(format!(
            "explicit ROCm/HIP requested for {device_name} ({gcn_arch}), but libamdhip64.so is not installed"
        )));
    }
    if radv_vulkan_ready {
        return Ok(AmdDispatchRoute::RadvVulkanQuantized {
            arch,
            device_name: device_name.to_string(),
            wavefront_size,
        });
    }
    Err(CliError::BackendUnavailable(format!(
        "no ROCm/HIP or RADV Vulkan runtime available for AMD {device_name} ({gcn_arch})"
    )))
}

/// Standard system directories probed for `libamdhip64.so` / `libamdhip64.so.*` when `APR_HIP_LIB_PATH` is unset.
pub const DEFAULT_HIP_LIB_DIRS: &[&str] = &[
    "/opt/rocm/lib",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
];

#[rustfmt::skip]
fn parse_hip_soname_version(name: &str) -> Option<Vec<u32>> {
    if name == "libamdhip64.so" { return Some(Vec::new()); }
    let suffix = name.strip_prefix("libamdhip64.so.").filter(|s| !s.is_empty())?;
    suffix.split('.').map(|p| (!p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())).then(|| p.parse::<u32>().ok()).flatten()).collect()
}

#[rustfmt::skip]
fn is_valid_hip_library(path: &std::path::Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { return false; };
    if parse_hip_soname_version(name).is_none() { return false; }
    let Ok(mut file) = std::fs::File::open(path) else { return false; };
    let mut buf = vec![0u8; 65_536];
    let n = std::io::Read::read(&mut file, &mut buf).unwrap_or(0);
    if n < 64 { return false; }
    let hdr = &buf[..64];
    let elf_ok = hdr[0..4] == *b"\x7fELF" && hdr[4] == 2 && hdr[5] == 1 && hdr[6] == 1
        && u16::from_le_bytes([hdr[16], hdr[17]]) == 3
        && matches!(u16::from_le_bytes([hdr[18], hdr[19]]), 62 | 183)
        && hdr[24..32] == [0u8; 8];
    elf_ok && buf[..n].windows(14).any(|w| w == b"libamdhip64.so")
}

fn find_hip_in_dir(dir: &str) -> Option<String> {
    let base = std::path::Path::new(dir);
    let unversioned = base.join("libamdhip64.so");
    if is_valid_hip_library(&unversioned) {
        return Some(unversioned.to_string_lossy().into_owned());
    }
    let mut matches: Vec<(Vec<u32>, String)> = std::fs::read_dir(base)
        .ok()?
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| is_valid_hip_library(p))
        .filter_map(|p| {
            let ver = parse_hip_soname_version(p.file_name()?.to_str()?)?;
            Some((ver, p.to_string_lossy().into_owned()))
        })
        .collect();
    matches.sort_by(|a, b| a.0.cmp(&b.0));
    matches.pop().map(|(_, p)| p)
}

/// Resolve an on-disk `libamdhip64.so*` ELF library path.
///
/// If `env_override` is set and non-empty, requires a `libamdhip64.so*` basename and
/// valid ELF magic (`\x7fELF`), rejecting bogus paths like `/etc/hostname` with `None` -> exit 14.
/// Otherwise scans `lib_dirs` for unversioned `libamdhip64.so` or any `libamdhip64.so.*`.
#[must_use]
pub fn resolve_hip_lib_path(env_override: Option<&str>, lib_dirs: &[&str]) -> Option<String> {
    if let Some(p) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        return is_valid_hip_library(std::path::Path::new(p)).then(|| p.to_string());
    }
    lib_dirs.iter().find_map(|d| find_hip_in_dir(d))
}

#[cfg(test)]
#[path = "amd_dispatch_tests.rs"]
mod tests;
