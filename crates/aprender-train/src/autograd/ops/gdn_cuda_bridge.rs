//! CUDA device-op bridge and kernel launch plan for Gated DeltaNet (GDN) forward stages.

use crate::Error;

/// Configuration for Gated DeltaNet device kernel launch planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnDeviceConfig {
    pub seq_len: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub hc_streams: usize,
}

impl GdnDeviceConfig {
    /// Validate that all dimensions are non-zero and `conv_kernel <= 16`.
    pub fn validate(&self) -> Result<(), Error> {
        if self.seq_len == 0
            || self.n_heads == 0
            || self.head_dim == 0
            || self.conv_kernel == 0
            || self.hc_streams == 0
        {
            return Err(Error::InvalidParameter(
                "GdnDeviceConfig dimensions must all be non-zero".to_string(),
            ));
        }
        if self.conv_kernel > 16 {
            return Err(Error::InvalidParameter(format!(
                "GdnDeviceConfig conv_kernel {} exceeds maximum 16",
                self.conv_kernel
            )));
        }
        if self.seq_len > 65_535 || self.n_heads > 65_535 || self.hc_streams > 65_535 {
            return Err(Error::InvalidParameter(format!(
                "GdnDeviceConfig seq_len={} n_heads={} hc_streams={} exceeds CUDA gridDim.y limit 65535",
                self.seq_len, self.n_heads, self.hc_streams
            )));
        }
        Ok(())
    }

    /// Build the CUDA kernel launch plan for all 7 GDN forward stages.
    pub fn forward_plan(&self) -> Result<GdnDevicePlan, Error> {
        self.validate()?;
        let seq = u32::try_from(self.seq_len).unwrap_or(u32::MAX);
        let heads = u32::try_from(self.n_heads).unwrap_or(u32::MAX);
        let hdim = u32::try_from(self.head_dim).unwrap_or(u32::MAX);
        let streams = u32::try_from(self.hc_streams).unwrap_or(u32::MAX);
        let hidden = heads.saturating_mul(hdim);
        let block_x = 256_u32.min(hdim.max(32));

        let stages = vec![
            ("hc_residual", (seq, streams, 1), (block_x, 1, 1)),
            ("causal_conv1d", (hidden.div_ceil(block_x), seq, 1), (block_x, 1, 1)),
            ("gdn_gates", (seq, heads, 1), (block_x, 1, 1)),
            ("l2_norm", (seq, heads, 1), (hdim.min(256), 1, 1)),
            ("delta_rule_scan", (heads, 1, 1), (hdim.min(256), 1, 1)),
            ("gated_rmsnorm", (seq, heads, 1), (hdim.min(256), 1, 1)),
            ("qwen4_moe_router", (seq, 1, 1), (128, 1, 1)),
        ];
        Ok(GdnDevicePlan { stages })
    }
}

/// Kernel launch plan containing `(stage_name, grid_dim, block_dim)` for each GDN forward stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdnDevicePlan {
    pub stages: Vec<(&'static str, (u32, u32, u32), (u32, u32, u32))>,
}

/// Verify CUDA bridge readiness; refuses when `device_strict` is true without an available CUDA device.
pub fn require_cuda_bridge(device_strict: bool) -> Result<(), Error> {
    #[cfg(all(feature = "realizar", feature = "cuda"))]
    {
        if device_strict && !realizar::cuda::CudaExecutor::is_available() {
            return Err(Error::InvalidParameter(
                "CUDA bridge required (device_strict=true) but no CUDA device is available"
                    .to_string(),
            ));
        }
        Ok(())
    }
    #[cfg(not(all(feature = "realizar", feature = "cuda")))]
    {
        if device_strict {
            return Err(Error::InvalidParameter(
                "CUDA bridge required (device_strict=true) but built without realizar+cuda"
                    .to_string(),
            ));
        }
        Ok(())
    }
}
