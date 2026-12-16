//! #8970 PT-3: WASM presentation brick size budget (`<= 64 KB` gz, WP-01..03),
//! `u32` static string interner (WP-09), and zero steady-state `memory.grow` guard (WP-10).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Maximum gzipped WASM brick size (64 KiB, WP-02).
pub const MAX_BRICK_WASM_GZ_BYTES: usize = 65_536;
/// Maximum `.rodata` string fraction of a WASM binary (5%, WP-03).
pub const MAX_RODATA_RATIO: f64 = 0.05;

/// Measured WASM artifact & steady-state memory-growth metrics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WasmBrickMetrics {
    pub wasm_gz_bytes: usize,
    pub rodata_bytes: usize,
    pub total_wasm_bytes: usize,
    pub steady_state_memory_grows: u32,
}

/// Evaluation verdict for a WASM presentation brick.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmBrickBudgetVerdict {
    pub passed: bool,
    pub violations: Vec<String>,
}

/// Evaluate a WASM brick against WP-02 (`<= 64 KiB` gz), WP-03 (`<= 5%` rodata),
/// and WP-10 (`0` steady-state `memory.grow` calls).
#[must_use]
pub fn evaluate_wasm_brick_budget(m: WasmBrickMetrics) -> WasmBrickBudgetVerdict {
    let mut violations = Vec::new();
    if m.wasm_gz_bytes == 0 || m.wasm_gz_bytes > MAX_BRICK_WASM_GZ_BYTES {
        violations.push(format!(
            "wasm_gz_bytes {} outside 1..={MAX_BRICK_WASM_GZ_BYTES}",
            m.wasm_gz_bytes
        ));
    }
    if m.total_wasm_bytes == 0 {
        violations.push("total_wasm_bytes must be > 0".to_string());
    } else {
        let ratio = (m.rodata_bytes as f64) / (m.total_wasm_bytes as f64);
        if ratio > MAX_RODATA_RATIO {
            violations.push(format!(
                "rodata ratio {:.3} exceeds cap {:.3}",
                ratio, MAX_RODATA_RATIO
            ));
        }
    }
    if m.steady_state_memory_grows > 0 {
        violations.push(format!(
            "steady-state memory.grow count {} > 0",
            m.steady_state_memory_grows
        ));
    }
    WasmBrickBudgetVerdict {
        passed: violations.is_empty(),
        violations,
    }
}

/// Interner mapping repeated UI labels to compact `u32` IDs so WASM passes
/// integers instead of UTF-8 `JsString`s across the boundary each frame (WP-09).
#[derive(Debug, Default, Clone)]
pub struct UiStringInterner {
    to_id: HashMap<String, u32>,
    to_str: Vec<String>,
}

impl UiStringInterner {
    /// Intern `s`, returning its stable `u32` ID.
    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.to_id.get(s) {
            return id;
        }
        let id = self.to_str.len() as u32;
        self.to_str.push(s.to_string());
        self.to_id.insert(s.to_string(), id);
        id
    }

    /// Resolve a previously interned `u32` ID.
    #[must_use]
    pub fn resolve(&self, id: u32) -> Option<&str> {
        self.to_str.get(id as usize).map(String::as_str)
    }

    /// Total number of unique interned strings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.to_str.len()
    }

    /// Whether no strings are interned.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.to_str.is_empty()
    }
}

#[cfg(test)]
#[path = "wasm_perf_budget_tests.rs"]
mod tests;
