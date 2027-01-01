//! KKT marginal-gain downgrade/upgrade search for budget optimization.

use crate::error::{AprenderError, Result};

use super::config::TensorDescriptor;
use super::policy::check_block_divisibility;
use super::types::{LayerAttentionKind, QuantScheme, SCHEME_LADDER};

pub(super) fn checked_total_bytes(header_overhead: usize, weight_bytes: usize) -> Result<usize> {
    header_overhead
        .checked_add(weight_bytes)
        .ok_or_else(|| AprenderError::ValidationError {
            message: format!(
                "Byte-size overflow adding header_overhead={header_overhead} and \
                 weight_bytes={weight_bytes}"
            ),
        })
}

fn find_best_downgrade(
    tensors: &[TensorDescriptor],
    schemes: &[QuantScheme],
    floors: &[usize],
) -> Result<Option<(usize, QuantScheme, usize)>> {
    let mut best_move: Option<(usize, QuantScheme, usize, f64)> = None;
    for (i, tensor) in tensors.iter().enumerate() {
        let cur = schemes[i];
        let cur_idx = cur.ladder_index();
        if cur_idx <= floors[i] {
            continue;
        }
        let next = SCHEME_LADDER[cur_idx - 1];
        let nope_blocked = tensor.attn_kind == LayerAttentionKind::GlobalNoPE
            && tensor.role.is_core_attention()
            && !next.is_nope_safe();
        if nope_blocked || check_block_divisibility(tensor, next).is_err() {
            continue;
        }
        let cur_b = cur.checked_matrix_bytes(tensor.out_dim, tensor.in_dim)?;
        let next_b = next.checked_matrix_bytes(tensor.out_dim, tensor.in_dim)?;
        if next_b >= cur_b {
            continue;
        }
        let freed = cur_b - next_b;
        let dq = (cur.quality_score() - next.quality_score()).max(0.0);
        let cost_per_byte = (tensor.sensitivity * dq) / (freed as f64);
        if best_move.map_or(true, |(_, _, _, best_cost)| cost_per_byte < best_cost) {
            best_move = Some((i, next, freed, cost_per_byte));
        }
    }
    Ok(best_move.map(|(i, s, f, _)| (i, s, f)))
}

fn find_best_upgrade(
    tensors: &[TensorDescriptor],
    schemes: &[QuantScheme],
    total_bytes: usize,
    budget: usize,
) -> Result<Option<(usize, QuantScheme, usize)>> {
    let mut best_upgrade: Option<(usize, QuantScheme, usize, f64)> = None;
    for (i, tensor) in tensors.iter().enumerate() {
        let cur = schemes[i];
        let cur_idx = cur.ladder_index();
        if cur_idx + 1 >= SCHEME_LADDER.len() {
            continue;
        }
        let next = SCHEME_LADDER[cur_idx + 1];
        if check_block_divisibility(tensor, next).is_err() {
            continue;
        }
        let cur_b = cur.checked_matrix_bytes(tensor.out_dim, tensor.in_dim)?;
        let next_b = next.checked_matrix_bytes(tensor.out_dim, tensor.in_dim)?;
        if next_b <= cur_b {
            continue;
        }
        let added = next_b - cur_b;
        if total_bytes.checked_add(added).map_or(true, |t| t > budget) {
            continue;
        }
        let dq = (next.quality_score() - cur.quality_score()).max(0.0);
        let gain_per_byte = (tensor.sensitivity * dq) / (added as f64);
        if best_upgrade.map_or(true, |(_, _, _, best_gain)| gain_per_byte > best_gain) {
            best_upgrade = Some((i, next, added, gain_per_byte));
        }
    }
    Ok(best_upgrade.map(|(i, s, a, _)| (i, s, a)))
}

pub(super) fn optimize_schemes_for_budget(
    tensors: &[TensorDescriptor],
    schemes: &mut [QuantScheme],
    floors: &[usize],
    header_overhead: usize,
    budget: usize,
    weight_bytes: &mut usize,
) -> Result<usize> {
    let mut total_bytes = checked_total_bytes(header_overhead, *weight_bytes)?;
    while total_bytes > budget {
        let Some((idx, next_scheme, freed)) = find_best_downgrade(tensors, schemes, floors)? else {
            return Err(AprenderError::ValidationError {
                message: format!(
                    "Budget infeasible: minimum legal allocation requires {} bytes, \
                     exceeding budget_bytes={budget} (protected by Laws #2/#6/#17/#21)",
                    total_bytes
                ),
            });
        };
        schemes[idx] = next_scheme;
        *weight_bytes -= freed;
        total_bytes = checked_total_bytes(header_overhead, *weight_bytes)?;
    }

    while let Some((idx, next_scheme, added)) =
        find_best_upgrade(tensors, schemes, total_bytes, budget)?
    {
        schemes[idx] = next_scheme;
        *weight_bytes =
            weight_bytes
                .checked_add(added)
                .ok_or_else(|| AprenderError::ValidationError {
                    message: "Weight byte count overflow during budget upgrade".to_string(),
                })?;
        total_bytes = checked_total_bytes(header_overhead, *weight_bytes)?;
    }
    Ok(total_bytes)
}
