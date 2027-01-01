//! Core types and quantization scheme metadata for the surgical bit allocator.

use crate::error::{AprenderError, Result};

/// Default GGUF v3 header + metadata overhead in bytes for a 30B-class model.
pub const DEFAULT_GGUF_HEADER_OVERHEAD_BYTES: usize = 13_138_208;

/// Functional role of a transformer tensor in the surgical allocation plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorRole {
    /// Attention key projection (`attn_k`).
    AttnK,
    /// Attention value projection (`attn_v`).
    AttnV,
    /// Attention query projection (`attn_q`).
    AttnQ,
    /// Attention output projection (`attn_output`).
    AttnOutput,
    /// Attention gate projection (`attn_gate`).
    AttnGate,
    /// Feed-forward SwiGLU gate projection (`ffn_gate`).
    FfnGate,
    /// Feed-forward SwiGLU up projection (`ffn_up`).
    FfnUp,
    /// Feed-forward SwiGLU down projection (`ffn_down`).
    FfnDown,
    /// LM head / output projection (`output.weight`).
    OutputWeight,
    /// Input token embedding table (`token_embd.weight`).
    TokenEmbd,
    /// Normalization weight vector (`attn_norm`, `ffn_norm`, `output_norm`).
    Norm,
}

impl TensorRole {
    /// Returns `true` if this tensor is a core attention projection subject to Law #17.
    #[must_use]
    pub const fn is_core_attention(self) -> bool {
        matches!(
            self,
            Self::AttnQ | Self::AttnK | Self::AttnV | Self::AttnOutput
        )
    }
}

/// Attention positional / windowing family for a transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerAttentionKind {
    /// Standard Rotary Position Embedding (RoPE) attention.
    RoPE,
    /// Global attention without RoPE (NoPE) — vulnerable to block DC-bias stripping (Law #17).
    GlobalNoPE,
    /// Sliding-Window Attention (SWA).
    Swa,
}

/// Supported native stock-GGUF quantization schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantScheme {
    /// 8-bit symmetric quantization (`34 B / 32 elems = 8.50 bpw`).
    Q8_0,
    /// 6-bit K-quant super-block (`210 B / 256 elems = 6.5625 bpw`).
    Q6K,
    /// 5-bit K-quant affine super-block with `dmin` (`176 B / 256 elems = 5.50 bpw`).
    Q5K,
    /// 4-bit K-quant affine super-block with `dmin` (`144 B / 256 elems = 4.50 bpw`).
    Q4K,
    /// 4-bit importance-quantized super-block without `dmin` (`136 B / 256 elems = 4.25 bpw`).
    Iq4Xs,
    /// 3-bit importance-quantized super-block without `dmin` (`98 B / 256 elems = 3.0625 bpw`).
    Iq3Xxs,
    /// 2-bit importance-quantized super-block without `dmin` (`66 B / 256 elems = 2.0625 bpw`).
    Iq2Xxs,
}

/// Ordered rate-distortion ladder from lowest to highest bit-width.
pub(super) const SCHEME_LADDER: [QuantScheme; 7] = [
    QuantScheme::Iq2Xxs,
    QuantScheme::Iq3Xxs,
    QuantScheme::Iq4Xs,
    QuantScheme::Q4K,
    QuantScheme::Q5K,
    QuantScheme::Q6K,
    QuantScheme::Q8_0,
];

impl QuantScheme {
    /// Exact encoded bytes per quantization block in stock GGML.
    #[must_use]
    pub const fn bytes_per_block(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q6K => 210,
            Self::Q5K => 176,
            Self::Q4K => 144,
            Self::Iq4Xs => 136,
            Self::Iq3Xxs => 98,
            Self::Iq2Xxs => 66,
        }
    }

    /// Number of weights per quantization block (`32` for `Q8_0`, `256` for K/IQ super-blocks).
    #[must_use]
    pub const fn block_size(self) -> usize {
        match self {
            Self::Q8_0 => 32,
            Self::Q6K | Self::Q5K | Self::Q4K | Self::Iq4Xs | Self::Iq3Xxs | Self::Iq2Xxs => 256,
        }
    }

    /// Effective bits per weight (including block scale/min metadata).
    #[must_use]
    pub fn bits_per_weight(self) -> f64 {
        (self.bytes_per_block() as f64 * 8.0) / (self.block_size() as f64)
    }

    /// Returns `true` if this GGML format carries an explicit affine `dmin` offset term.
    #[must_use]
    pub const fn has_dmin(self) -> bool {
        matches!(self, Self::Q5K | Self::Q4K)
    }

    /// Returns `true` if this scheme is safe on `GlobalNoPE` attention tensors (Law #17).
    #[must_use]
    pub const fn is_nope_safe(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Q6K) || self.has_dmin()
    }

    /// Estimated storage size in bytes for `num_elements` weights.
    #[must_use]
    pub fn estimated_bytes(self, num_elements: usize) -> usize {
        if num_elements == 0 {
            return 0;
        }
        let blocks = num_elements.div_ceil(self.block_size());
        blocks.saturating_mul(self.bytes_per_block())
    }

    /// Checked row-wise storage size in bytes for a `[out_dim, in_dim]` matrix.
    ///
    /// # Errors
    /// Returns [`AprenderError::ValidationError`] if block or byte multiplication overflows `usize`.
    pub fn checked_matrix_bytes(self, out_dim: usize, in_dim: usize) -> Result<usize> {
        if out_dim == 0 || in_dim == 0 {
            return Ok(0);
        }
        let blocks_per_row = in_dim.div_ceil(self.block_size());
        let total_blocks =
            out_dim
                .checked_mul(blocks_per_row)
                .ok_or_else(|| AprenderError::ValidationError {
                    message: format!(
                        "Byte-size overflow computing blocks for {out_dim}x{in_dim} ({self:?})"
                    ),
                })?;
        total_blocks
            .checked_mul(self.bytes_per_block())
            .ok_or_else(|| AprenderError::ValidationError {
                message: format!(
                    "Byte-size overflow computing bytes for {out_dim}x{in_dim} ({self:?})"
                ),
            })
    }

    /// Index of this scheme in [`SCHEME_LADDER`] (`0` = lowest, `6` = highest).
    #[must_use]
    pub(super) const fn ladder_index(self) -> usize {
        match self {
            Self::Iq2Xxs => 0,
            Self::Iq3Xxs => 1,
            Self::Iq4Xs => 2,
            Self::Q4K => 3,
            Self::Q5K => 4,
            Self::Q6K => 5,
            Self::Q8_0 => 6,
        }
    }

    /// Strictly concave rate-distortion quality proxy `1 - 2^(-2 * bpw / 3)`.
    #[must_use]
    pub(super) fn quality_score(self) -> f64 {
        1.0 - 2.0_f64.powf(-2.0 * self.bits_per_weight() / 3.0)
    }
}
