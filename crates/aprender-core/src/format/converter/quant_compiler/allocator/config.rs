//! Surgical allocator profiles, tensor descriptors, configuration, and plan output.

use crate::error::{AprenderError, Result};

use super::types::{LayerAttentionKind, QuantScheme, TensorRole};

/// High-level surgical quantization profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurgicalProfile {
    /// Near-lossless `~4.49 bpw` profile (`Nagi-v3-Omega`).
    Omega45,
    /// Zero-donor `~3.095 bpw` 2-bit reasoning profile (`Nagi-v2-SOTA`).
    Sota31,
    /// Custom user-budgeted profile starting from uniform `Q4K` baseline.
    Custom,
}

/// Metadata and curvature sensitivity for a single model tensor.
#[derive(Debug, Clone)]
pub struct TensorDescriptor {
    /// GGUF tensor name (e.g., `blk.3.attn_k.weight`).
    pub name: String,
    /// Transformer layer index, or `None` for non-layer tensors (`token_embd`, `output.weight`).
    pub layer: Option<usize>,
    /// Functional role of the tensor.
    pub role: TensorRole,
    /// Attention geometry of the enclosing layer.
    pub attn_kind: LayerAttentionKind,
    /// Output (row) dimension.
    pub out_dim: usize,
    /// Input (column / reduction) dimension.
    pub in_dim: usize,
    /// Non-negative Hessian / Fisher sensitivity weight used for KKT marginal ranking.
    pub sensitivity: f64,
}

impl TensorDescriptor {
    /// Total number of scalar elements (`out_dim * in_dim`), saturating on overflow.
    #[must_use]
    pub const fn num_elements(&self) -> usize {
        self.out_dim.saturating_mul(self.in_dim)
    }

    /// Checked total number of scalar elements (`out_dim * in_dim`).
    ///
    /// # Errors
    /// Returns [`AprenderError::ValidationError`] on `usize` overflow.
    pub fn checked_num_elements(&self) -> Result<usize> {
        self.out_dim
            .checked_mul(self.in_dim)
            .ok_or_else(|| AprenderError::ValidationError {
                message: format!(
                    "Element count overflow for '{}' ({}x{})",
                    self.name, self.out_dim, self.in_dim
                ),
            })
    }
}

/// Configuration for the KKT convex-hull surgical bit allocator.
#[derive(Debug, Clone)]
pub struct AllocatorConfig {
    /// Target surgical profile.
    pub profile: SurgicalProfile,
    /// Optional strict byte ceiling for the entire GGUF artifact (including header overhead).
    pub budget_bytes: Option<usize>,
    /// Fixed GGUF header and metadata overhead in bytes.
    pub header_overhead_bytes: usize,
    /// Whether `AttnQ` tensors may be downgraded as byte donors (Law #21; `false` by default).
    pub allow_attn_q_donors: bool,
    /// Number of gradient OPKL distillation steps (`0` required on zero-donor substrates per Law #23).
    pub opkl_steps: usize,
    /// Whether Softcap-Fisher LM-head weighting is enabled (prohibited on `Sota31` / `< 3.5 bpw` per Law #26).
    pub enable_softcap_fisher: bool,
}

impl AllocatorConfig {
    /// Construct the default `Nagi-v3-Omega` (`~4.49 bpw`) configuration.
    #[must_use]
    pub fn omega_45(budget_bytes: Option<usize>) -> Self {
        Self {
            profile: SurgicalProfile::Omega45,
            budget_bytes,
            header_overhead_bytes: 0,
            allow_attn_q_donors: false,
            opkl_steps: 0,
            enable_softcap_fisher: true,
        }
    }

    /// Construct the default `Nagi-v2-SOTA` (`~3.095 bpw`) configuration.
    #[must_use]
    pub fn sota_31(budget_bytes: Option<usize>) -> Self {
        Self {
            profile: SurgicalProfile::Sota31,
            budget_bytes,
            header_overhead_bytes: 0,
            allow_attn_q_donors: false,
            opkl_steps: 0,
            enable_softcap_fisher: false,
        }
    }

    /// Validate configuration invariants (Laws #23 and #26).
    ///
    /// # Errors
    /// Returns [`AprenderError::ValidationError`] or [`AprenderError::InvalidHyperparameter`]
    /// if any surgical boundary law is violated.
    pub fn validate(&self) -> Result<()> {
        if self.opkl_steps != 0 && !self.allow_attn_q_donors {
            return Err(AprenderError::ValidationError {
                message: format!(
                    "Law #23 refusal: opkl_steps={} is prohibited on zero-donor substrates \
                     (allow_attn_q_donors=false); set opkl_steps=0 for pure weight-space compilation",
                    self.opkl_steps
                ),
            });
        }

        if self.enable_softcap_fisher && self.profile == SurgicalProfile::Sota31 {
            return Err(AprenderError::ValidationError {
                message: "Law #26 refusal: enable_softcap_fisher is prohibited on Sota31 \
                          (< 3.5 bpw) due to early-attention FineWeb domain saturation"
                    .to_string(),
            });
        }

        if let Some(budget) = self.budget_bytes {
            if budget < self.header_overhead_bytes {
                return Err(AprenderError::InvalidHyperparameter {
                    param: "budget_bytes".to_string(),
                    value: budget.to_string(),
                    constraint: format!(
                        ">= header_overhead_bytes ({})",
                        self.header_overhead_bytes
                    ),
                });
            }
        }

        Ok(())
    }
}

/// Output of `allocate_surgical_plan`.
#[derive(Debug, Clone, PartialEq)]
pub struct AllocationPlan {
    /// Ordered `(tensor_name, assigned_scheme)` pairs matching the input slice order.
    pub assignments: Vec<(String, QuantScheme)>,
    /// Total estimated artifact size in bytes (including `header_overhead_bytes`).
    pub total_bytes: usize,
    /// Effective weight bits per weight (excluding `header_overhead_bytes`).
    pub effective_bpw: f64,
    /// Confirms `OutputWeight` was present and collected (Law #6).
    pub output_weight_collected: bool,
}
