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
    /// Deterministic canonical key encoding all 7 identity fields.
    pub fn key(&self) -> String {
        let (a, p, sm, v, bw, d, c) = (
            &self.arch,
            self.pci_device_id,
            self.sm_count,
            self.vram_gb,
            self.mem_bw_gbps,
            self.driver_major,
            &self.compute_class,
        );
        format!("{a}:pci={p:#06x}:sm={sm}:vram={v}gb:bw={bw}gbps:drv={d}:class={c}")
    }

    /// Parse a canonical key produced by [`Self::key`].
    pub fn parse_key(key: &str) -> Option<Self> {
        let mut parts = key.split(':');
        let arch = parts.next()?.to_string();
        let pci = u32::from_str_radix(parts.next()?.strip_prefix("pci=0x")?, 16).ok()?;
        let sm = parts.next()?.strip_prefix("sm=")?.parse().ok()?;
        let vram = parts.next()?.strip_prefix("vram=")?.strip_suffix("gb")?.parse().ok()?;
        let bw = parts.next()?.strip_prefix("bw=")?.strip_suffix("gbps")?.parse().ok()?;
        let drv = parts.next()?.strip_prefix("drv=")?.parse().ok()?;
        let cls = parts.next()?.strip_prefix("class=")?.to_string();
        parts.next().is_none().then_some(Self {
            arch,
            pci_device_id: pci,
            sm_count: sm,
            vram_gb: vram,
            mem_bw_gbps: bw,
            driver_major: drv,
            compute_class: cls,
        })
    }

    /// Fail closed if any required F-DS-03 discriminator is missing (zero GPU fields alias SKUs).
    pub fn validate(&self) -> Result<(), TunerError> {
        if self.arch.is_empty() || self.compute_class.is_empty() {
            return Err(TunerError::InvalidFeature(
                "HardwareIdentity arch/class must be non-empty".into(),
            ));
        }
        if self.compute_class != "cpu"
            && (self.pci_device_id == 0
                || self.sm_count == 0
                || self.vram_gb == 0
                || self.mem_bw_gbps == 0
                || self.driver_major == 0)
        {
            return Err(TunerError::InvalidFeature(
                "GPU HardwareIdentity requires non-zero pci_device_id, sm_count, vram_gb, mem_bw_gbps, driver_major (F-DS-03)".into(),
            ));
        }
        Ok(())
    }
}
