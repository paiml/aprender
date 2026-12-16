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

/// Alias for [`JetsonPlanError`] used by UMA headroom helpers.
pub type UmaError = JetsonPlanError;

/// Verified UMA headroom report returned before tensor allocation (J-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UmaBudgetReport {
    pub total_uma_bytes: u64,
    pub os_reserve_bytes: u64,
    pub usable_bytes: u64,
    pub requested_bytes: u64,
    pub remaining_bytes: u64,
}

/// Refusal reasons for Jetson UMA & QLoRA planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JetsonPlanError {
    HostUmaUnavailable(String),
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
            Self::HostUmaUnavailable(reason) => {
                write!(f, "host UMA memory unavailable: {reason}")
            }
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

fn parse_meminfo_kib_field(content: &str, prefix: &str) -> Result<Option<u64>, UmaError> {
    let err = |msg: String| UmaError::HostUmaUnavailable(msg);
    for line in content.lines() {
        let Some(rest) = line.strip_prefix(prefix) else {
            continue;
        };
        let mut parts = rest.split_ascii_whitespace();
        let val_str = parts
            .next()
            .ok_or_else(|| err(format!("{prefix} missing value")))?;
        if parts.next() != Some("kB") || parts.next().is_some() {
            return Err(err(format!("{prefix} unexpected unit/tokens: {rest:?}")));
        }
        let kib: u64 = val_str
            .parse()
            .map_err(|_| err(format!("{prefix} invalid u64: {val_str:?}")))?;
        let bytes = kib
            .checked_mul(1024)
            .ok_or_else(|| err(format!("{prefix} byte overflow")))?;
        return Ok(Some(bytes));
    }
    Ok(None)
}

/// J-1: Parse `MemTotal: <kB> kB` from `/proc/meminfo` into bytes; fails closed if missing, zero, or malformed.
pub fn parse_proc_meminfo_total_bytes(content: &str) -> Result<u64, UmaError> {
    let bytes = parse_meminfo_kib_field(content, "MemTotal:")?.ok_or_else(|| {
        UmaError::HostUmaUnavailable("MemTotal entry missing from /proc/meminfo".into())
    })?;
    if bytes == 0 {
        return Err(UmaError::HostUmaUnavailable(
            "MemTotal reported 0 kB".into(),
        ));
    }
    Ok(bytes)
}

/// J-1: Read host total unified memory in bytes from `/proc/meminfo`.
pub fn read_host_total_uma_bytes() -> Result<u64, UmaError> {
    let content = std::fs::read_to_string("/proc/meminfo")
        .map_err(|e| UmaError::HostUmaUnavailable(format!("failed to read /proc/meminfo: {e}")))?;
    parse_proc_meminfo_total_bytes(&content)
}

/// J-1: Deterministic UMA headroom check parsing `MemTotal` (and capping by `MemAvailable` when present).
pub fn check_uma_headroom_from_meminfo(
    meminfo: &str,
    model_bytes: u64,
    kv_bytes: u64,
    activations_bytes: u64,
    os_reserve_bytes: u64,
) -> Result<UmaBudgetReport, UmaError> {
    if os_reserve_bytes < MIN_UMA_OS_RESERVE_BYTES {
        return Err(UmaError::OsReserveTooSmall {
            provided: os_reserve_bytes,
            min_required: MIN_UMA_OS_RESERVE_BYTES,
        });
    }
    let total_uma_bytes = parse_proc_meminfo_total_bytes(meminfo)?;
    let static_usable = total_uma_bytes.saturating_sub(os_reserve_bytes);
    let usable_bytes = match parse_meminfo_kib_field(meminfo, "MemAvailable:")? {
        Some(avail) => static_usable.min(avail),
        None => static_usable,
    };
    let requested_bytes = model_bytes
        .saturating_add(kv_bytes)
        .saturating_add(activations_bytes);
    if requested_bytes > usable_bytes {
        return Err(UmaError::ExceedsUmaHeadroom {
            requested_bytes,
            usable_bytes,
            deficit_bytes: requested_bytes - usable_bytes,
        });
    }
    Ok(UmaBudgetReport {
        total_uma_bytes,
        os_reserve_bytes,
        usable_bytes,
        requested_bytes,
        remaining_bytes: usable_bytes - requested_bytes,
    })
}

/// J-1: Check UMA headroom against live host `/proc/meminfo` (respecting `MemAvailable`) before allocating tensors.
pub fn check_host_uma_headroom(
    model_bytes: u64,
    kv_bytes: u64,
    activations_bytes: u64,
    os_reserve_bytes: u64,
) -> Result<UmaBudgetReport, UmaError> {
    let content = std::fs::read_to_string("/proc/meminfo")
        .map_err(|e| UmaError::HostUmaUnavailable(format!("failed to read /proc/meminfo: {e}")))?;
    check_uma_headroom_from_meminfo(
        &content,
        model_bytes,
        kv_bytes,
        activations_bytes,
        os_reserve_bytes,
    )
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
