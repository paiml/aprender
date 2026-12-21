//! #8970 PT-5: Cross-target WASM <-> TUI YAML layout parity checker (TP-25)
//! and 1,000-frame zero-leak heap-growth soak falsifier (WP-12, WP-19).

use serde::{Deserialize, Serialize};

/// Integer-quantized layout box for cross-target WASM <-> TUI parity checks (TP-25).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParityLayoutBox {
    pub id: String,
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

/// Snapshot emitted by either the WASM or TUI renderer for a shared YAML spec.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetRenderSnapshot {
    pub state_hash: [u8; 32],
    pub boxes: Vec<ParityLayoutBox>,
}

/// Build a [`TargetRenderSnapshot`] from a live [`crate::mvu::MvuController`].
pub fn snapshot_from_mvu<A: crate::mvu::MvuApp>(
    controller: &crate::mvu::MvuController<A>,
    boxes: Vec<ParityLayoutBox>,
) -> Result<TargetRenderSnapshot, crate::mvu::MvuError> {
    let digest = controller.digest()?;
    Ok(TargetRenderSnapshot {
        state_hash: *digest.as_bytes(),
        boxes,
    })
}

/// Verify that WASM and TUI snapshots match bit-for-bit on `state_hash` and layout boxes.
pub fn verify_cross_target_parity(
    wasm: &TargetRenderSnapshot,
    tui: &TargetRenderSnapshot,
) -> Result<(), String> {
    if wasm.state_hash != tui.state_hash {
        return Err("WASM/TUI state_hash divergence".to_string());
    }
    if wasm.boxes.len() != tui.boxes.len() {
        return Err(format!(
            "layout box count mismatch: wasm={} vs tui={}",
            wasm.boxes.len(),
            tui.boxes.len()
        ));
    }
    for (i, (wb, tb)) in wasm.boxes.iter().zip(tui.boxes.iter()).enumerate() {
        if wb != tb {
            return Err(format!(
                "layout box #{i} mismatch: wasm={wb:?} vs tui={tb:?}"
            ));
        }
    }
    Ok(())
}

/// Minimum soak length required to detect slow per-frame leaks (WP-12).
pub const MIN_SOAK_FRAMES: usize = 1_000;

/// Verdict from a multi-frame heap-growth soak test.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LeakSoakVerdict {
    pub frames: usize,
    pub start_bytes: u64,
    pub peak_bytes: u64,
    pub end_bytes: u64,
    pub net_growth_bytes: i64,
    pub leak_free: bool,
}

/// Evaluate steady-state heap samples (`live_bytes_per_frame`) after warmup.
///
/// Requires at least `MIN_SOAK_FRAMES` samples and every sample (peak) within
/// `start_bytes + max_allowed_jitter_bytes` so mid-soak spikes cannot hide.
#[must_use]
pub fn evaluate_leak_soak(
    live_bytes_per_frame: &[u64],
    max_allowed_jitter_bytes: u64,
) -> Option<LeakSoakVerdict> {
    if live_bytes_per_frame.len() < MIN_SOAK_FRAMES {
        return None;
    }
    let start_bytes = live_bytes_per_frame[0];
    let peak_bytes = live_bytes_per_frame.iter().copied().max()?;
    let end_bytes = *live_bytes_per_frame.last()?;
    let net_growth_bytes = (end_bytes as i128 - start_bytes as i128) as i64;
    let ceiling = start_bytes.saturating_add(max_allowed_jitter_bytes);
    let leak_free = peak_bytes <= ceiling && end_bytes <= ceiling;
    Some(LeakSoakVerdict {
        frames: live_bytes_per_frame.len(),
        start_bytes,
        peak_bytes,
        end_bytes,
        net_growth_bytes,
        leak_free,
    })
}

#[cfg(test)]
#[path = "parity_soak_tests.rs"]
mod tests;
