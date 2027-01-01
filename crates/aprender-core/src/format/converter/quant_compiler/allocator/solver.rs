//! Surgical allocation plan entrypoint and post-optimization boundary-law audit.

use crate::error::{AprenderError, Result};

use super::config::{AllocationPlan, AllocatorConfig, TensorDescriptor};
use super::policy::{
    baseline_scheme, check_block_divisibility, min_allowed_ladder_index, validate_allocator_tensors,
};
use super::search::{checked_total_bytes, optimize_schemes_for_budget};
use super::types::{LayerAttentionKind, QuantScheme, TensorRole, SCHEME_LADDER};

/// Minimum effective bits-per-weight required to permit Softcap-Fisher weighting (Law #26).
const SOFTCAP_FISHER_MIN_BPW: f64 = 3.5;

fn audit_final_allocation(tensors: &[TensorDescriptor], schemes: &[QuantScheme]) -> Result<()> {
    for (tensor, &scheme) in tensors.iter().zip(schemes.iter()) {
        check_block_divisibility(tensor, scheme)?;
        if tensor.role == TensorRole::OutputWeight
            && scheme.ladder_index() < QuantScheme::Q6K.ladder_index()
        {
            return Err(AprenderError::ValidationError {
                message: format!(
                    "Law #6 violation: OutputWeight '{}' assigned {:?} (< Q6K)",
                    tensor.name, scheme
                ),
            });
        }
        if tensor.attn_kind == LayerAttentionKind::GlobalNoPE
            && tensor.role.is_core_attention()
            && !scheme.is_nope_safe()
        {
            return Err(AprenderError::ValidationError {
                message: format!(
                    "Law #17 violation: GlobalNoPE attention tensor '{}' assigned {:?} \
                     which lacks dmin and injects block DC bias",
                    tensor.name, scheme
                ),
            });
        }
    }
    Ok(())
}

/// Compute a KKT convex-hull mixed-precision surgical quantization plan.
///
/// Enforces Laws #2, #6, #17, #21, #23, and #26 fail-closed and satisfies `budget_bytes`
/// whenever specified.
///
/// # Errors
/// Returns [`AprenderError`] on invalid config, missing `OutputWeight`, Law #2/6/17/26
/// violations, byte-size overflow, or infeasible budget.
pub fn allocate_surgical_plan(
    tensors: &[TensorDescriptor],
    cfg: &AllocatorConfig,
) -> Result<AllocationPlan> {
    cfg.validate()?;
    let (total_elements, output_weight_collected) = validate_allocator_tensors(tensors)?;

    let mut schemes: Vec<QuantScheme> = tensors
        .iter()
        .map(|t| baseline_scheme(t, cfg.profile))
        .collect();
    let floors: Vec<usize> = tensors
        .iter()
        .map(|t| min_allowed_ladder_index(t, cfg))
        .collect();

    let mut weight_bytes: usize = 0;
    for (i, tensor) in tensors.iter().enumerate() {
        if schemes[i].ladder_index() < floors[i] {
            schemes[i] = SCHEME_LADDER[floors[i]];
        }
        check_block_divisibility(tensor, schemes[i])?;
        let tensor_bytes = schemes[i].checked_matrix_bytes(tensor.out_dim, tensor.in_dim)?;
        weight_bytes = weight_bytes.checked_add(tensor_bytes).ok_or_else(|| {
            AprenderError::ValidationError {
                message: format!("Total weight byte overflow at tensor '{}'", tensor.name),
            }
        })?;
    }

    let total_bytes = if let Some(budget) = cfg.budget_bytes {
        optimize_schemes_for_budget(
            tensors,
            &mut schemes,
            &floors,
            cfg.header_overhead_bytes,
            budget,
            &mut weight_bytes,
        )?
    } else {
        checked_total_bytes(cfg.header_overhead_bytes, weight_bytes)?
    };

    audit_final_allocation(tensors, &schemes)?;

    let effective_bpw = (weight_bytes as f64 * 8.0) / (total_elements as f64);
    if cfg.enable_softcap_fisher && effective_bpw < SOFTCAP_FISHER_MIN_BPW {
        return Err(AprenderError::ValidationError {
            message: format!(
                "Law #26 refusal: enable_softcap_fisher is prohibited at effective_bpw={effective_bpw:.3} \
                 (< {SOFTCAP_FISHER_MIN_BPW:.1} bpw)"
            ),
        });
    }

    let assignments = tensors
        .iter()
        .zip(schemes)
        .map(|(t, s)| (t.name.clone(), s))
        .collect();

    Ok(AllocationPlan {
        assignments,
        total_bytes,
        effective_bpw,
        output_weight_collected,
    })
}
