//! FUJ-14 (#8079): AMD ROCm/HIP vs Mesa RADV Vulkan dispatch-policy router (`BackendRegistry`-backed).

use crate::error::{CliError, Result};
use trueno::registry::{BackendKind, BackendRegistry, Status};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmdArch {
    Rdna1Gfx1010,
    Rdna3Gfx11,
    OtherRdnaWave32,
    CdnaWave64,
}

impl AmdArch {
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
        match arch.split([':', '_']).next().unwrap_or("") {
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

    #[must_use]
    pub const fn wavefront_size(self) -> u32 {
        match self {
            Self::Rdna1Gfx1010 | Self::Rdna3Gfx11 | Self::OtherRdnaWave32 => 32,
            Self::CdnaWave64 => 64,
        }
    }
}

#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AmdDispatchRoute {
    RocmHipNative { arch: AmdArch, wavefront_size: u32, device_name: String },
    RadvVulkanQuantized { arch: AmdArch, wavefront_size: u32, device_name: String },
}

/// Select the AMD execution route from `BackendRegistry` with fail-closed exit-14 semantics.
#[rustfmt::skip]
pub fn select_amd_dispatch_from_registry(gcn_arch: &str, reg: &BackendRegistry, explicit_rocm: bool) -> Result<AmdDispatchRoute> {
    let arch = AmdArch::from_gcn_arch(gcn_arch)?;
    let wavefront_size = arch.wavefront_size();
    if let Some(e) = reg.entries.iter().find(|e| e.kind == BackendKind::Hip && matches!(e.status, Status::Ready)) {
        return Ok(AmdDispatchRoute::RocmHipNative { arch, wavefront_size, device_name: e.device_name.clone() });
    }
    if explicit_rocm {
        return Err(CliError::BackendUnavailable(format!("explicit ROCm/HIP requested ({gcn_arch}), but no Ready HIP backend is available")));
    }
    if let Some(e) = reg.entries.iter().find(|e| e.kind == BackendKind::Wgpu && matches!(e.status, Status::Ready)) {
        return Ok(AmdDispatchRoute::RadvVulkanQuantized { arch, wavefront_size, device_name: e.device_name.clone() });
    }
    Err(CliError::BackendUnavailable(format!("no Ready ROCm/HIP or RADV Vulkan backend available for AMD ({gcn_arch})")))
}

/// CLI gate for `--backend rocm|hip` called by `check_run_backend`.
///
/// Uses explicit `gcn_arch_override` (`APR_AMD_GCN_ARCH`) when set; otherwise derives the
/// architecture from the Ready HIP registry entry's `compute_class` (fail-closed exit 14 if absent).
#[rustfmt::skip]
pub fn check_rocm_backend(gcn_arch_override: Option<&str>, reg: std::result::Result<&BackendRegistry, String>) -> Result<AmdDispatchRoute> {
    let explicit = gcn_arch_override.filter(|s| !s.is_empty());
    if let Some(a) = explicit { let _ = AmdArch::from_gcn_arch(a)?; }
    let r = reg.map_err(|e| CliError::BackendUnavailable(format!("backend registry unavailable: {e}")))?;
    let derived = r.entries.iter().find(|e| e.kind == BackendKind::Hip && matches!(e.status, Status::Ready)).and_then(|e| e.compute_class.as_deref());
    let arch = match explicit.or(derived) {
        Some(a) => a,
        None => return Err(CliError::BackendUnavailable("explicit ROCm/HIP requested, but no Ready HIP backend with gcnArchName is available".into())),
    };
    select_amd_dispatch_from_registry(arch, r, true)
}

#[cfg(test)]
#[path = "amd_dispatch_tests.rs"]
mod tests;
