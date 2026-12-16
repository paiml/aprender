//! CRUX Magnitude U-1 (#8150): `apr serve plan <repo> --ladder` quant fit evaluator.
//!
//! Evaluates every quantization variant published by a repo against host VRAM
//! and RAM budgets, reporting exact placement and exact byte deficit when a
//! quant does not fit.

use serde::{Deserialize, Serialize};

/// One quantization entry published by a model repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantEntry {
    pub quant_name: String,
    pub weight_bytes: u64,
    pub kv_overhead_bytes: u64,
}

impl QuantEntry {
    /// Total required bytes (`weight_bytes + kv_overhead_bytes`), saturating on overflow.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.weight_bytes.saturating_add(self.kv_overhead_bytes)
    }
}

/// Host memory budget for placement evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostMemoryBudget {
    pub vram_bytes: u64,
    pub ram_bytes: u64,
}

/// Placement & fit verdict for a single quantization row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "kebab-case")]
pub enum FitVerdict {
    FitsGpu,
    FitsHybrid { gpu_bytes: u64, cpu_bytes: u64 },
    FitsCpu,
    DoesNotFit { deficit_bytes: u64 },
}

/// Evaluated ladder row for one quant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LadderRow {
    pub quant_name: String,
    pub total_bytes: u64,
    pub fit: FitVerdict,
    pub warn_before_download: bool,
}

/// Evaluate a list of quant entries against `budget`.
#[must_use]
pub fn evaluate_quant_ladder(entries: &[QuantEntry], budget: HostMemoryBudget) -> Vec<LadderRow> {
    let combined = budget.vram_bytes.saturating_add(budget.ram_bytes);
    entries
        .iter()
        .map(|entry| {
            let total_bytes = entry.total_bytes();
            let fit = if budget.vram_bytes > 0 && total_bytes <= budget.vram_bytes {
                FitVerdict::FitsGpu
            } else if total_bytes > combined {
                FitVerdict::DoesNotFit {
                    deficit_bytes: total_bytes - combined,
                }
            } else if budget.vram_bytes > 0 {
                FitVerdict::FitsHybrid {
                    gpu_bytes: budget.vram_bytes,
                    cpu_bytes: total_bytes - budget.vram_bytes,
                }
            } else {
                FitVerdict::FitsCpu
            };
            let warn_before_download = matches!(fit, FitVerdict::DoesNotFit { .. });
            LadderRow {
                quant_name: entry.quant_name.clone(),
                total_bytes,
                fit,
                warn_before_download,
            }
        })
        .collect()
}

#[cfg(test)]
#[path = "quant_ladder_tests.rs"]
mod tests;
