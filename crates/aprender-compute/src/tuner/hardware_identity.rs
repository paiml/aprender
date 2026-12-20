//! Canonical hardware identity key for ML-Tuner policies (SRL-00 / F-DS-03).

use crate::hardware::HardwareCapability;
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

    /// Derive a [`HardwareIdentity`] from a detected [`HardwareCapability`].
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn from_capability(hw: &HardwareCapability) -> Self {
        let (arch, sm_count, vram_gb, mem_bw_gbps, cls) = match hw.gpu.as_ref() {
            Some(g) => (
                g.compute_capability.as_deref().map_or_else(
                    || format!("{:?}", g.backend).to_lowercase(),
                    |cc| format!("sm_{}", cc.replace('.', "")),
                ),
                0,
                g.vram_gb.round().clamp(0.0, u32::MAX as f64) as u32,
                g.memory_bw_gbps.round().clamp(0.0, u32::MAX as f64) as u32,
                ["discrete-gpu", "laptop-gpu"]
                    [usize::from(g.model.to_ascii_lowercase().contains("laptop"))],
            ),
            None => (format!("{:?}", hw.cpu.simd).to_lowercase(), hw.cpu.cores as u32, 0, 0, "cpu"),
        };
        Self {
            arch,
            pci_device_id: 0,
            sm_count,
            vram_gb,
            mem_bw_gbps,
            driver_major: 0,
            compute_class: cls.into(),
        }
    }
}
