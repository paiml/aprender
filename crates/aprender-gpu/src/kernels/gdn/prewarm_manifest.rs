//! G9 Slice S9k: CUDA kernel pre-warm manifest and analytic expected launch table.

use std::collections::BTreeMap;

/// Layer kind for G9 pre-warm manifest entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum G9LayerKind {
    Gdn,
    Qsa,
    Shared,
}

/// Pass direction for a pre-warmed CUDA kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PassDirection {
    Forward,
    Backward,
}

/// Single CUDA kernel entry that must be pre-warmed before the timed step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrewarmEntry {
    pub name: &'static str,
    pub kind: G9LayerKind,
    pub direction: PassDirection,
    pub launches_per_step: u64,
}

type SpecRow = (&'static str, PassDirection, u64);

const GDN_ENTRIES: &[SpecRow] = &[
    ("gdn_causal_conv1d_silu_fwd", PassDirection::Forward, 1),
    ("gdn_per_head_l2_norm_fwd", PassDirection::Forward, 2),
    ("gdn_gates_fwd", PassDirection::Forward, 1),
    ("gdn_delta_rule_scan_fwd", PassDirection::Forward, 1),
    ("gdn_gated_rmsnorm_fwd", PassDirection::Forward, 1),
    ("gdn_gated_rmsnorm_bwd", PassDirection::Backward, 1),
    ("gdn_delta_rule_scan_bwd", PassDirection::Backward, 1),
    ("gdn_gates_bwd", PassDirection::Backward, 1),
    ("gdn_per_head_l2_norm_bwd", PassDirection::Backward, 2),
    ("gdn_causal_conv1d_silu_bwd", PassDirection::Backward, 1),
];

const QSA_ENTRIES: &[SpecRow] = &[
    ("qsa_split_interleaved_fwd", PassDirection::Forward, 1),
    ("qsa_partial_neox_rope_fwd", PassDirection::Forward, 2),
    ("qsa_prefill_flash_attn_256_fwd", PassDirection::Forward, 1),
    ("qsa_sigmoid_gate_fwd", PassDirection::Forward, 1),
    ("qsa_sigmoid_gate_bwd", PassDirection::Backward, 1),
    ("qsa_prefill_flash_attn_256_bwd", PassDirection::Backward, 1),
    ("qsa_partial_neox_rope_bwd", PassDirection::Backward, 2),
    ("qsa_split_interleaved_bwd", PassDirection::Backward, 1),
];

const SHARED_ENTRIES: &[SpecRow] = &[
    ("g9_hc_pre_mix_fwd", PassDirection::Forward, 1),
    ("g9_hc_post_inject_fwd", PassDirection::Forward, 1),
    ("g9_hc_post_inject_bwd", PassDirection::Backward, 1),
    ("g9_hc_pre_mix_bwd", PassDirection::Backward, 1),
];

/// Returns the complete, deterministic list of CUDA kernels to pre-warm for `kind`.
pub fn g9_prewarm_manifest(kind: G9LayerKind) -> Vec<PrewarmEntry> {
    let rows = match kind {
        G9LayerKind::Gdn => GDN_ENTRIES,
        G9LayerKind::Qsa => QSA_ENTRIES,
        G9LayerKind::Shared => SHARED_ENTRIES,
    };
    rows.iter()
        .map(|&(name, direction, launches_per_step)| PrewarmEntry {
            name,
            kind,
            direction,
            launches_per_step,
        })
        .collect()
}

/// Computes the analytic expected launch count per kernel from `(kind, seq_len, n_layers)`.
pub fn launches_expected(
    kind: G9LayerKind,
    seq_len: u64,
    n_layers: u64,
) -> Result<BTreeMap<String, u64>, &'static str> {
    if seq_len == 0 {
        return Err("seq_len must be > 0");
    }
    if n_layers == 0 {
        return Err("n_layers must be > 0");
    }
    let mut table = BTreeMap::new();
    for item in g9_prewarm_manifest(kind) {
        let count = item
            .launches_per_step
            .checked_mul(n_layers)
            .ok_or("launch count overflow")?;
        table.insert(item.name.to_string(), count);
    }
    Ok(table)
}
