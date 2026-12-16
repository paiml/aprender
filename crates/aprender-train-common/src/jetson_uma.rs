//! v0.79.0 Spec J-1..J-3: Jetson Orin Nano unified-memory (UMA) headroom guard,
//! `nvpmodel`/thermal receipt pinning, and low-resource QLoRA envelope planner.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Minimum OS memory reserve on UMA hosts (1.5 GiB).
pub const MIN_UMA_OS_RESERVE_BYTES: u64 = 1_610_612_736;
/// Maximum allowed thermal zone temperature (Celsius) before throttle ineligibility.
pub const MAX_JETSON_THERMAL_C: f64 = 80.0;
/// Maximum QLoRA peak RSS on Jetson Orin Nano 8 GiB UMA (5.5 GiB).
pub const MAX_JETSON_QLORA_RSS_BYTES: u64 = 5_905_580_032;
/// Maximum QLoRA sequence length on Jetson Orin Nano 8 GiB UMA.
pub const MAX_JETSON_QLORA_SEQ_LEN: usize = 256;

/// Unified-memory budget parameters for a UMA host (J-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UmaBudget {
    pub total_uma_bytes: u64,
    pub os_reserve_bytes: u64,
}

/// Refusal reasons for Jetson UMA & QLoRA planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JetsonPlanError {
    OsReserveTooSmall {
        provided: u64,
        min_required: u64,
    },
    ExceedsUmaHeadroom {
        requested_bytes: u64,
        usable_bytes: u64,
        deficit_bytes: u64,
    },
    ExceedsQloraRss {
        peak_rss_bytes: u64,
        limit_bytes: u64,
    },
    QloraSeqLenTooLong {
        seq_len: usize,
        max_seq_len: usize,
    },
    QloraMicroBatchUnsupported(usize),
    GradCheckpointingRequired,
}

impl fmt::Display for JetsonPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OsReserveTooSmall {
                provided,
                min_required,
            } => write!(
                f,
                "UMA os_reserve_bytes {provided} is below required floor {min_required}"
            ),
            Self::ExceedsUmaHeadroom {
                requested_bytes,
                usable_bytes,
                deficit_bytes,
            } => write!(
                f,
                "allocation {requested_bytes} B exceeds UMA usable headroom {usable_bytes} B by {deficit_bytes} B"
            ),
            Self::ExceedsQloraRss {
                peak_rss_bytes,
                limit_bytes,
            } => write!(
                f,
                "Jetson QLoRA peak RSS {peak_rss_bytes} B exceeds envelope {limit_bytes} B"
            ),
            Self::QloraSeqLenTooLong {
                seq_len,
                max_seq_len,
            } => write!(f, "Jetson QLoRA seq_len {seq_len} exceeds cap {max_seq_len}"),
            Self::QloraMicroBatchUnsupported(b) => {
                write!(f, "Jetson QLoRA requires micro_batch=1, got {b}")
            }
            Self::GradCheckpointingRequired => {
                write!(f, "Jetson QLoRA requires grad_checkpoint=true")
            }
        }
    }
}

impl std::error::Error for JetsonPlanError {}

/// J-1: Verify that `model_bytes + kv_bytes + activation_bytes` fits inside `total_uma - os_reserve`.
pub fn check_uma_headroom(
    budget: UmaBudget,
    model_bytes: u64,
    kv_bytes: u64,
    activation_bytes: u64,
) -> Result<u64, JetsonPlanError> {
    if budget.os_reserve_bytes < MIN_UMA_OS_RESERVE_BYTES {
        return Err(JetsonPlanError::OsReserveTooSmall {
            provided: budget.os_reserve_bytes,
            min_required: MIN_UMA_OS_RESERVE_BYTES,
        });
    }
    let usable = budget
        .total_uma_bytes
        .saturating_sub(budget.os_reserve_bytes);
    let requested = model_bytes
        .saturating_add(kv_bytes)
        .saturating_add(activation_bytes);
    if requested > usable {
        return Err(JetsonPlanError::ExceedsUmaHeadroom {
            requested_bytes: requested,
            usable_bytes: usable,
            deficit_bytes: requested - usable,
        });
    }
    Ok(usable - requested)
}

/// J-2: Jetson power-mode and thermal telemetry receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JetsonThermalReceipt {
    pub nvpmodel_mode: String,
    pub gpu_clk_mhz: u32,
    pub thermal_zone_c: f64,
    pub eligible: bool,
    pub reason: Option<String>,
}

/// J-2: Classify Jetson telemetry receipt eligibility (marks missing power mode or >=80C ineligible).
#[must_use]
pub fn classify_jetson_receipt(
    nvpmodel_mode: impl Into<String>,
    gpu_clk_mhz: u32,
    thermal_zone_c: f64,
) -> JetsonThermalReceipt {
    let nvpmodel_mode = nvpmodel_mode.into();
    let reason = if nvpmodel_mode.trim().is_empty() {
        Some("missing nvpmodel_mode".to_string())
    } else if gpu_clk_mhz == 0 {
        Some("gpu_clk_mhz must be > 0".to_string())
    } else if !thermal_zone_c.is_finite() || thermal_zone_c >= MAX_JETSON_THERMAL_C {
        Some(format!(
            "thermal throttle: {thermal_zone_c:.1}C >= {MAX_JETSON_THERMAL_C:.1}C"
        ))
    } else {
        None
    };
    JetsonThermalReceipt {
        nvpmodel_mode,
        gpu_clk_mhz,
        thermal_zone_c,
        eligible: reason.is_none(),
        reason,
    }
}

/// J-3: Jetson low-resource QLoRA recipe envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct JetsonQloraEnvelope {
    pub peak_rss_bytes: u64,
    pub seq_len: usize,
    pub micro_batch: usize,
    pub grad_checkpoint: bool,
}

/// J-3: Validate a Jetson QLoRA recipe against the 8 GiB UMA envelope before allocating tensors.
pub fn validate_jetson_qlora(env: JetsonQloraEnvelope) -> Result<(), JetsonPlanError> {
    if env.peak_rss_bytes > MAX_JETSON_QLORA_RSS_BYTES {
        return Err(JetsonPlanError::ExceedsQloraRss {
            peak_rss_bytes: env.peak_rss_bytes,
            limit_bytes: MAX_JETSON_QLORA_RSS_BYTES,
        });
    }
    if env.seq_len == 0 || env.seq_len > MAX_JETSON_QLORA_SEQ_LEN {
        return Err(JetsonPlanError::QloraSeqLenTooLong {
            seq_len: env.seq_len,
            max_seq_len: MAX_JETSON_QLORA_SEQ_LEN,
        });
    }
    if env.micro_batch != 1 {
        return Err(JetsonPlanError::QloraMicroBatchUnsupported(env.micro_batch));
    }
    if !env.grad_checkpoint {
        return Err(JetsonPlanError::GradCheckpointingRequired);
    }
    Ok(())
}

#[cfg(test)]
#[path = "jetson_uma_tests.rs"]
mod tests;
