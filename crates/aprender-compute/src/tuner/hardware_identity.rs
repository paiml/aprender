//! Canonical hardware identity key for ML-Tuner policies (SRL-00 / F-DS-03).

use super::error::TunerError;
use serde::{Deserialize, Serialize};

/// Canonical 7-tuple hardware identity preventing cross-SKU aliasing on `compute_capability` alone.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HardwareIdentity {
    pub arch: String,
    pub pci_device_id: u32,
    pub sm_count: u32,
    pub vram_gb: u32,
    pub mem_bw_gbps: u32,
    pub driver_major: u32,
    pub compute_class: String,
}

impl HardwareIdentity {
    /// Local host CPU identity.
    pub fn local_cpu() -> Self {
        let sm_count = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
        Self {
            arch: std::env::consts::ARCH.into(),
            pci_device_id: 0,
            sm_count,
            vram_gb: 0,
            mem_bw_gbps: 0,
            driver_major: 0,
            compute_class: "cpu".into(),
        }
    }

    /// Deterministic canonical key encoding all 7 identity fields.
    pub fn key(&self) -> String {
        let (a, p, s, v, b, d, c) = (
            &self.arch,
            self.pci_device_id,
            self.sm_count,
            self.vram_gb,
            self.mem_bw_gbps,
            self.driver_major,
            &self.compute_class,
        );
        format!("{a}:pci={p:#06x}:sm={s}:vram={v}gb:bw={b}gbps:drv={d}:class={c}")
    }

    /// Fail closed if any required F-DS-03 discriminator is missing or inconsistent.
    pub fn validate(&self) -> Result<(), TunerError> {
        let gf = [self.pci_device_id, self.vram_gb, self.mem_bw_gbps, self.driver_major];
        let bad_str =
            [&self.arch, &self.compute_class].iter().any(|s| s.is_empty() || s.contains(':'));
        let bad_cpu = self.compute_class == "cpu"
            && (self.arch.starts_with("sm_")
                || self.arch.starts_with("gfx")
                || gf.iter().any(|&v| v != 0));
        let bad_gpu =
            self.compute_class != "cpu" && (self.sm_count == 0 || gf.iter().any(|&v| v == 0));
        if bad_str || bad_cpu || bad_gpu {
            return Err(TunerError::InvalidFeature(format!(
                "invalid HardwareIdentity: {}",
                self.key()
            )));
        }
        Ok(())
    }
}
