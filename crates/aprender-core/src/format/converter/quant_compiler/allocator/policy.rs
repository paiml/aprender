//! Boundary-law policies and input validation for the surgical bit allocator.

use crate::error::{AprenderError, Result};

use super::config::{AllocatorConfig, SurgicalProfile, TensorDescriptor};
use super::types::{LayerAttentionKind, QuantScheme, TensorRole};

/// Determine the profile baseline scheme for a single tensor.
pub(super) fn baseline_scheme(tensor: &TensorDescriptor, profile: SurgicalProfile) -> QuantScheme {
    match tensor.role {
        TensorRole::Norm => QuantScheme::Q8_0,
        TensorRole::OutputWeight => QuantScheme::Q6K,
        TensorRole::TokenEmbd => match profile {
            SurgicalProfile::Omega45 => QuantScheme::Q6K,
            SurgicalProfile::Sota31 | SurgicalProfile::Custom => QuantScheme::Q4K,
        },
        TensorRole::AttnK | TensorRole::AttnV => match profile {
            SurgicalProfile::Omega45 => QuantScheme::Q8_0,
            SurgicalProfile::Sota31 => {
                if tensor.attn_kind == LayerAttentionKind::GlobalNoPE {
                    QuantScheme::Q8_0
                } else {
                    QuantScheme::Q4K
                }
            }
            SurgicalProfile::Custom => QuantScheme::Q4K,
        },
        TensorRole::AttnQ => match profile {
            SurgicalProfile::Omega45 => {
                if tensor.attn_kind == LayerAttentionKind::GlobalNoPE {
                    QuantScheme::Q6K
                } else {
                    QuantScheme::Q4K
                }
            }
            SurgicalProfile::Sota31 | SurgicalProfile::Custom => QuantScheme::Q4K,
        },
        TensorRole::AttnOutput | TensorRole::AttnGate => match profile {
            SurgicalProfile::Omega45 => {
                if tensor.attn_kind == LayerAttentionKind::GlobalNoPE {
                    QuantScheme::Q5K
                } else {
                    QuantScheme::Q4K
                }
            }
            SurgicalProfile::Sota31 => {
                if tensor.attn_kind == LayerAttentionKind::GlobalNoPE {
                    QuantScheme::Q4K
                } else {
                    QuantScheme::Iq3Xxs
                }
            }
            SurgicalProfile::Custom => QuantScheme::Q4K,
        },
        TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown => match profile {
            SurgicalProfile::Omega45 | SurgicalProfile::Custom => QuantScheme::Q4K,
            SurgicalProfile::Sota31 => QuantScheme::Iq2Xxs,
        },
    }
}

/// Minimum allowed scheme ladder index for a tensor under all active Boundary Laws.
pub(super) fn min_allowed_ladder_index(tensor: &TensorDescriptor, cfg: &AllocatorConfig) -> usize {
    let mut floor_idx = QuantScheme::Iq2Xxs.ladder_index();

    if tensor.role == TensorRole::Norm {
        floor_idx = floor_idx.max(QuantScheme::Q8_0.ladder_index());
    }
    if tensor.role == TensorRole::OutputWeight {
        floor_idx = floor_idx.max(QuantScheme::Q6K.ladder_index());
    }
    if tensor.attn_kind == LayerAttentionKind::GlobalNoPE && tensor.role.is_core_attention() {
        floor_idx = floor_idx.max(QuantScheme::Q4K.ladder_index());
    }
    if tensor.role == TensorRole::AttnQ && !cfg.allow_attn_q_donors {
        let base = baseline_scheme(tensor, cfg.profile);
        let protected = match cfg.profile {
            SurgicalProfile::Omega45 | SurgicalProfile::Custom => base,
            SurgicalProfile::Sota31 => {
                let is_early = tensor.layer.map_or(true, |l| l < 4);
                if is_early || tensor.attn_kind == LayerAttentionKind::GlobalNoPE {
                    QuantScheme::Q4K
                } else {
                    base
                }
            }
        };
        floor_idx = floor_idx.max(protected.ladder_index());
    }

    floor_idx
}

/// Validate Law #2 (`QK_K = 256` inner-dim divisibility) for a `(tensor, scheme)` pair.
pub(super) fn check_block_divisibility(
    tensor: &TensorDescriptor,
    scheme: QuantScheme,
) -> Result<()> {
    if scheme.block_size() == 256 && tensor.in_dim % 256 != 0 {
        return Err(AprenderError::FormatError {
            message: format!(
                "Law #2 refusal: tensor '{}' assigned {:?} (block_size=256) has in_dim={} \
                 not divisible by QK_K=256; refusing silent fallback",
                tensor.name, scheme, tensor.in_dim
            ),
        });
    }
    Ok(())
}

/// Validate tensor descriptors and return `(total_elements, output_weight_collected)`.
pub(super) fn validate_allocator_tensors(tensors: &[TensorDescriptor]) -> Result<(usize, bool)> {
    if tensors.is_empty() {
        return Err(AprenderError::ValidationError {
            message: "Cannot allocate surgical plan for an empty tensor list".to_string(),
        });
    }
    let mut output_weight_collected = false;
    let mut total_elements: usize = 0;

    for tensor in tensors {
        if tensor.out_dim == 0 || tensor.in_dim == 0 {
            return Err(AprenderError::DimensionMismatch {
                expected: "non-zero out_dim and in_dim".to_string(),
                actual: format!("{}x{} for '{}'", tensor.out_dim, tensor.in_dim, tensor.name),
            });
        }
        if !tensor.sensitivity.is_finite() || tensor.sensitivity < 0.0 {
            return Err(AprenderError::InvalidHyperparameter {
                param: format!("sensitivity({})", tensor.name),
                value: tensor.sensitivity.to_string(),
                constraint: "finite and >= 0.0".to_string(),
            });
        }
        if tensor.role == TensorRole::OutputWeight {
            output_weight_collected = true;
        }
        let elems = tensor.checked_num_elements()?;
        total_elements =
            total_elements
                .checked_add(elems)
                .ok_or_else(|| AprenderError::ValidationError {
                    message: format!("Total element count overflow at tensor '{}'", tensor.name),
                })?;
    }

    if !output_weight_collected {
        return Err(AprenderError::ValidationError {
            message: "Law #6 refusal: OutputWeight tensor is missing from allocation plan; \
                      always collect output.weight"
                .to_string(),
        });
    }
    Ok((total_elements, output_weight_collected))
}
