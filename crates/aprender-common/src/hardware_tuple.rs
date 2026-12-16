//! Shared 9-cell hardware matrix tuple & fail-closed receipt validator (#8150 U-2).

use std::fmt;

use crate::CommitSha;

/// Canonical 9-cell hardware matrix for parity receipts (#8150, #8467).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HardwareCell {
    CudaX64,
    CudaArm64,
    JetsonUma,
    MetalArm64,
    RocmX64,
    CpuX64,
    CpuArm64,
    WasmWebGpu,
    WasmCpu,
}

impl HardwareCell {
    /// Stable lowercase identifier for receipts and matrix tables.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CudaX64 => "cuda-x64",
            Self::CudaArm64 => "cuda-arm64",
            Self::JetsonUma => "jetson-uma",
            Self::MetalArm64 => "metal-arm64",
            Self::RocmX64 => "rocm-x64",
            Self::CpuX64 => "cpu-x64",
            Self::CpuArm64 => "cpu-arm64",
            Self::WasmWebGpu => "wasm-webgpu",
            Self::WasmCpu => "wasm-cpu",
        }
    }
}

impl fmt::Display for HardwareCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Whether a hardware matrix cell was genuinely measured or explicitly unmeasured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeasurementState {
    Measured,
    NotMeasured,
}

impl MeasurementState {
    /// Canonical uppercase receipt label (`MEASURED` or `NOT_MEASURED`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Measured => "MEASURED",
            Self::NotMeasured => "NOT_MEASURED",
        }
    }
}

impl fmt::Display for MeasurementState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Fail-closed validation errors for [`HardwareReceipt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HardwareReceiptError {
    AllZeroCommitSha,
    InvalidTextField(&'static str, String),
    InvalidMeasuredMetric(&'static str),
    FabricatedMetricOnNotMeasured(&'static str),
}

impl fmt::Display for HardwareReceiptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllZeroCommitSha => write!(f, "commit_sha must not be all-zero"),
            Self::InvalidTextField(k, v) => write!(f, "{k} must be printable ASCII: `{v}`"),
            Self::InvalidMeasuredMetric(m) => write!(f, "MEASURED requires finite positive {m}"),
            Self::FabricatedMetricOnNotMeasured(m) => write!(f, "NOT_MEASURED forbids {m}"),
        }
    }
}

impl std::error::Error for HardwareReceiptError {}

/// Single-cell hardware parity receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareReceipt {
    pub cell: HardwareCell,
    pub state: MeasurementState,
    pub commit_sha: CommitSha,
    pub host_os: String,
    pub device_name: String,
    pub throughput_tok_s: Option<f64>,
    pub ttft_ms: Option<f64>,
}

fn check_ascii(field: &'static str, value: &str) -> Result<(), HardwareReceiptError> {
    if !value.trim().is_empty() && value.bytes().all(|b| (0x20..=0x7e).contains(&b)) {
        return Ok(());
    }
    Err(HardwareReceiptError::InvalidTextField(
        field,
        value.to_string(),
    ))
}

impl HardwareReceipt {
    /// Validate this receipt fail-closed before recording or publishing it.
    pub fn validate(&self) -> Result<(), HardwareReceiptError> {
        if self.commit_sha.as_str().bytes().all(|b| b == b'0') {
            return Err(HardwareReceiptError::AllZeroCommitSha);
        }
        check_ascii("host_os", &self.host_os)?;
        check_ascii("device_name", &self.device_name)?;
        for (metric, val) in [
            ("throughput_tok_s", self.throughput_tok_s),
            ("ttft_ms", self.ttft_ms),
        ] {
            match self.state {
                MeasurementState::Measured if !matches!(val, Some(v) if v.is_finite() && v > 0.0) =>
                {
                    return Err(HardwareReceiptError::InvalidMeasuredMetric(metric));
                }
                MeasurementState::NotMeasured if val.is_some() => {
                    return Err(HardwareReceiptError::FabricatedMetricOnNotMeasured(metric));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "hardware_tuple_tests.rs"]
mod tests;
