//! `qwen4` scale-sensitive parity metrics and the deterministic CPU reference
//! MoE router (QWEN4-001 rev 4 §2, §3 P1, §4, §7.2, §7.4).
//!
//! Pure Rust, zero new dependencies. Every metric is computed in `f64` over
//! `f32` inputs. Every public function refuses empty, length-mismatched and
//! non-finite inputs instead of returning a number for them.
//!
//! The per-op gate ([`evaluate_per_op_parity`]) is the Rust counterpart of
//! `apr parity --per-op`: it names the first op and the first failing metric.

use thiserror::Error;

/// Refusals raised by every parity and routing function in this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ParityError {
    /// Two inputs (or an input and an expected dimension) disagree in length.
    #[error("length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Length of the reference / expected side.
        expected: usize,
        /// Length of the candidate / actual side.
        actual: usize,
    },
    /// An input slice (or hidden dimension) is empty.
    #[error("empty tensor")]
    EmptyTensor,
    /// An input element is NaN or infinite.
    #[error("non-finite input value")]
    NonFiniteInput,
    /// A configuration value (top-k, expert id, ...) is out of its valid range.
    #[error("invalid config: {0}")]
    InvalidConfig(&'static str),
}

/// Scale-sensitive per-layer metrics of a candidate tensor against a reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerParityMetrics {
    /// Cosine similarity, clamped to `[-1, 1]`.
    pub cosine: f64,
    /// `||cand - ref||_2 / ||ref||_2` (scale-sensitive; `inf` when only the reference is zero).
    pub rel_l2: f64,
    /// `max_i |cand_i - ref_i|`.
    pub max_abs: f64,
    /// `||ref||_2`.
    pub norm_ref: f64,
    /// `||cand||_2`.
    pub norm_cand: f64,
}

/// Pass/fail thresholds for a parity gate. `None` disables an optional check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParityThresholds {
    /// Minimum acceptable cosine similarity.
    pub min_cosine: f64,
    /// Maximum acceptable relative L2 error.
    pub max_rel_l2: f64,
    /// Optional maximum absolute element error.
    pub max_abs: Option<f64>,
    /// Optional maximum KL divergence of the output distributions (logits only).
    pub max_kl: Option<f64>,
    /// Optional minimum top-1 agreement rate (logits only).
    pub min_top1: Option<f64>,
}

/// Q8_0 candidate against the pinned `llama.cpp` oracle (§4, §7.2, R323b).
pub const QWEN4_Q8_0_VS_ORACLE: ParityThresholds = ParityThresholds {
    min_cosine: 0.999,
    max_rel_l2: 1e-3,
    max_abs: None,
    max_kl: Some(0.01),
    min_top1: Some(0.99),
};

/// Q4_K_M candidate against the pinned `llama.cpp` oracle (§4, §7.2, R323b).
pub const QWEN4_Q4_K_M_VS_ORACLE: ParityThresholds = ParityThresholds {
    min_cosine: 0.99,
    max_rel_l2: 1e-2,
    max_abs: None,
    max_kl: Some(0.05),
    min_top1: Some(0.97),
};

/// CUDA against CPU reference, same weights (§4, §7.2).
pub const QWEN4_CUDA_VS_CPU: ParityThresholds = ParityThresholds {
    min_cosine: 0.9999,
    max_rel_l2: 1e-4,
    max_abs: None,
    max_kl: None,
    min_top1: None,
};

/// A single CPU op against its golden tensor (§4, §7.4).
pub const QWEN4_CPU_OP_VS_GOLDEN: ParityThresholds = ParityThresholds {
    min_cosine: 0.99999,
    max_rel_l2: 1e-4,
    max_abs: Some(1e-5),
    max_kl: None,
    min_top1: None,
};

fn check_nonempty(xs: &[f32]) -> Result<(), ParityError> {
    if xs.is_empty() {
        Err(ParityError::EmptyTensor)
    } else {
        Ok(())
    }
}

fn check_finite(xs: &[f32]) -> Result<(), ParityError> {
    if xs.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(ParityError::NonFiniteInput)
    }
}

/// `Some(metric)` when a side is all-zero. The pair `(0, 0)` would otherwise score
/// cosine 1 and rel-L2 0, so a dead op passed the gate. Callers run [`check_pair`]
/// first: an empty slice is vacuously all-zero and must be refused, not reported.
fn degenerate_side(reference: &[f32], candidate: &[f32]) -> Option<&'static str> {
    if reference.iter().all(|&v| v == 0.0) {
        Some("norm_ref")
    } else if candidate.iter().all(|&v| v == 0.0) {
        Some("norm_cand")
    } else {
        None
    }
}

/// Shared validation for every two-input metric: non-empty, equal length, finite.
fn check_pair(a: &[f32], b: &[f32]) -> Result<(), ParityError> {
    check_nonempty(a)?;
    check_nonempty(b)?;
    if a.len() != b.len() {
        return Err(ParityError::LengthMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    check_finite(a)?;
    check_finite(b)
}

/// Scale-sensitive parity of `candidate` against `reference`, computed in `f64`.
///
/// Both zero: `cosine = 1`, `rel_l2 = 0`. Exactly one zero: `cosine = 0`,
/// `rel_l2 = inf` (fails any finite threshold). Otherwise the usual cosine
/// (clamped to `[-1, 1]`) and `||c - r|| / ||r||`.
pub fn compute_layer_parity(
    reference: &[f32],
    candidate: &[f32],
) -> Result<LayerParityMetrics, ParityError> {
    check_pair(reference, candidate)?;
    let (mut dot, mut sq_ref, mut sq_cand, mut sq_diff, mut max_abs) =
        (0.0f64, 0.0, 0.0, 0.0, 0.0f64);
    for (&r, &c) in reference.iter().zip(candidate) {
        let (r, c) = (f64::from(r), f64::from(c));
        let d = c - r;
        dot += r * c;
        sq_ref += r * r;
        sq_cand += c * c;
        sq_diff += d * d;
        max_abs = max_abs.max(d.abs());
    }
    let norm_ref = sq_ref.sqrt();
    let norm_cand = sq_cand.sqrt();
    let (cosine, rel_l2) = if norm_ref == 0.0 && norm_cand == 0.0 {
        (1.0, 0.0)
    } else if norm_ref == 0.0 || norm_cand == 0.0 {
        (0.0, f64::INFINITY)
    } else {
        (
            (dot / (norm_ref * norm_cand)).clamp(-1.0, 1.0),
            sq_diff.sqrt() / norm_ref,
        )
    };
    Ok(LayerParityMetrics {
        cosine,
        rel_l2,
        max_abs,
        norm_ref,
        norm_cand,
    })
}

/// Numerically stable `f64` log-softmax.
fn log_softmax(xs: &[f32]) -> Vec<f64> {
    let max = xs
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let log_sum = xs
        .iter()
        .map(|&v| (f64::from(v) - max).exp())
        .sum::<f64>()
        .ln();
    xs.iter().map(|&v| f64::from(v) - max - log_sum).collect()
}

/// `KL(P_ref || P_cand)` between the softmax distributions of two logit vectors,
/// clamped to `>= 0` to absorb tiny negative rounding noise.
pub fn kl_divergence_logits(ref_logits: &[f32], cand_logits: &[f32]) -> Result<f64, ParityError> {
    check_pair(ref_logits, cand_logits)?;
    let lp = log_softmax(ref_logits);
    let lq = log_softmax(cand_logits);
    let kl: f64 = lp.iter().zip(&lq).map(|(&a, &b)| a.exp() * (a - b)).sum();
    Ok(kl.max(0.0))
}

/// Index of the maximum; the lowest index wins exact ties.
fn argmax(xs: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in xs.iter().enumerate() {
        if v > xs[best] {
            best = i;
        }
    }
    best
}

/// Whether both logit vectors pick the same top-1 token (lowest-index tie-break).
pub fn top1_matches(ref_logits: &[f32], cand_logits: &[f32]) -> Result<bool, ParityError> {
    check_pair(ref_logits, cand_logits)?;
    Ok(argmax(ref_logits) == argmax(cand_logits))
}

/// Verdict for one named op of [`evaluate_per_op_parity`].
#[derive(Debug, Clone, PartialEq)]
pub struct OpVerdict {
    /// Op or layer name as supplied by the caller.
    pub name: String,
    /// Metrics computed for this op.
    pub metrics: LayerParityMetrics,
    /// First failing metric (`cosine`, `rel_l2` or `max_abs`), if any.
    pub failed_metric: Option<&'static str>,
}

/// Per-op parity report in evaluation order.
#[derive(Debug, Clone, PartialEq)]
pub struct OpParityReport {
    /// One verdict per op, in the order supplied.
    pub ops: Vec<OpVerdict>,
    /// `"<op>:<metric>"` for the first failing op, or `None` when every op passes.
    pub first_divergence: Option<String>,
}

impl OpParityReport {
    /// True when no op diverged.
    pub fn passed(&self) -> bool {
        self.first_divergence.is_none()
    }
}

fn failing_metric(m: &LayerParityMetrics, t: &ParityThresholds) -> Option<&'static str> {
    if m.cosine < t.min_cosine {
        Some("cosine")
    } else if m.rel_l2 > t.max_rel_l2 {
        Some("rel_l2")
    } else if t.max_abs.is_some_and(|limit| m.max_abs > limit) {
        Some("max_abs")
    } else {
        None
    }
}

/// Evaluates every named `(op, reference, candidate)` triple against
/// `thresholds` and records the first failing op and metric.
///
/// Only the per-tensor checks (cosine, rel-L2, max-abs) apply here, plus the
/// all-zero refusal of [`degenerate_side`]; the logit-level `max_kl` and
/// `min_top1` thresholds are enforced by [`evaluate_logits_parity`].
pub fn evaluate_per_op_parity(
    ops: &[(&str, &[f32], &[f32])],
    thresholds: &ParityThresholds,
) -> Result<OpParityReport, ParityError> {
    let mut verdicts = Vec::with_capacity(ops.len());
    let mut first_divergence = None;
    for &(name, reference, candidate) in ops {
        let metrics = compute_layer_parity(reference, candidate)?;
        let failed_metric =
            degenerate_side(reference, candidate).or_else(|| failing_metric(&metrics, thresholds));
        if let (None, Some(metric)) = (&first_divergence, failed_metric) {
            first_divergence = Some(format!("{name}:{metric}"));
        }
        verdicts.push(OpVerdict {
            name: name.to_string(),
            metrics,
            failed_metric,
        });
    }
    Ok(OpParityReport {
        ops: verdicts,
        first_divergence,
    })
}

/// Logit-level verdict aggregated over a batch of positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitsParityReport {
    /// Mean KL divergence over the supplied positions.
    pub mean_kl: f64,
    /// Fraction of positions whose top-1 token agrees.
    pub top1_rate: f64,
    /// First failing aggregate (`norm_ref`, `norm_cand`, `kl` or `top1`).
    pub failed_metric: Option<&'static str>,
}

/// Aggregates logit parity over `(reference, candidate)` rows, one per position,
/// and enforces `max_kl` on the mean KL and `min_top1` on the top-1 agreement rate.
///
/// A degenerate (all-zero) row on either side fails before any rate is taken:
/// it reports infinite KL and zero agreement, so a dead op cannot pass by
/// agreeing with itself.
pub fn evaluate_logits_parity(
    rows: &[(&[f32], &[f32])],
    thresholds: &ParityThresholds,
) -> Result<LogitsParityReport, ParityError> {
    if rows.is_empty() {
        return Err(ParityError::EmptyTensor);
    }
    for &(reference, candidate) in rows {
        check_pair(reference, candidate)?;
    }
    if let Some(metric) = rows.iter().find_map(|&(r, c)| degenerate_side(r, c)) {
        return Ok(LogitsParityReport {
            mean_kl: f64::INFINITY,
            top1_rate: 0.0,
            failed_metric: Some(metric),
        });
    }
    let (mut kl_sum, mut top1_hits) = (0.0f64, 0usize);
    for &(reference, candidate) in rows {
        kl_sum += kl_divergence_logits(reference, candidate)?;
        top1_hits += usize::from(top1_matches(reference, candidate)?);
    }
    let n = rows.len() as f64;
    let mean_kl = kl_sum / n;
    let top1_rate = top1_hits as f64 / n;
    let failed_metric = if thresholds.max_kl.is_some_and(|limit| mean_kl > limit) {
        Some("kl")
    } else if thresholds.min_top1.is_some_and(|limit| top1_rate < limit) {
        Some("top1")
    } else {
        None
    };
    Ok(LogitsParityReport {
        mean_kl,
        top1_rate,
        failed_metric,
    })
}

/// Tie-break between experts whose router weights are exactly equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TieBreakOrder {
    /// Canonical: the smaller expert id wins an exact tie.
    LowestIndex,
    /// Mutation falsifier only: the larger expert id wins an exact tie.
    HighestIndex,
}

/// Softmax over all experts in `f64`.
fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max = logits
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&v| (f64::from(v) - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / total).collect()
}

/// Deterministic top-`k` routing over `logits` (one entry per expert).
///
/// Softmax is taken over all experts; the `top_k` largest weights are kept,
/// ordered by weight then by `tie_break`. With `normalize_weights`, the kept
/// weights are renormalised to sum to `1.0`. Returns `(expert_id, weight)`
/// pairs in selection order.
pub fn route_top_k(
    logits: &[f32],
    top_k: usize,
    normalize_weights: bool,
    tie_break: TieBreakOrder,
) -> Result<Vec<(usize, f32)>, ParityError> {
    check_nonempty(logits)?;
    check_finite(logits)?;
    if top_k == 0 || top_k > logits.len() {
        return Err(ParityError::InvalidConfig(
            "top_k must be in 1..=num_experts",
        ));
    }
    let mut order: Vec<(usize, f64)> = softmax_f64(logits).into_iter().enumerate().collect();
    order.sort_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| match tie_break {
            TieBreakOrder::LowestIndex => a.0.cmp(&b.0),
            TieBreakOrder::HighestIndex => b.0.cmp(&a.0),
        })
    });
    let mut selected: Vec<(usize, f64)> = order.into_iter().take(top_k).collect();
    if normalize_weights {
        let total: f64 = selected.iter().map(|&(_, w)| w).sum();
        if total > 0.0 {
            for (_, w) in &mut selected {
                *w /= total;
            }
        }
    }
    Ok(selected.into_iter().map(|(id, w)| (id, w as f32)).collect())
}

/// Combines routed expert outputs with the shared expert:
/// `sum_{(id, w)} w * expert_outputs[id] + shared_gate * shared_output`.
///
/// `shared_gate` is a direct linear scale, not a sigmoid: `1.0` is an active
/// shared expert and `0.0` a zeroed one (the mutation the falsifiers target).
/// Refuses an empty hidden dimension, expert/shared length mismatches,
/// non-finite values, and routed ids outside `expert_outputs`.
pub fn moe_combine_with_shared(
    routed: &[(usize, f32)],
    expert_outputs: &[&[f32]],
    shared_output: &[f32],
    shared_gate: f32,
) -> Result<Vec<f32>, ParityError> {
    check_nonempty(shared_output)?;
    check_finite(shared_output)?;
    if !shared_gate.is_finite() {
        return Err(ParityError::NonFiniteInput);
    }
    let hidden = shared_output.len();
    for expert in expert_outputs {
        if expert.len() != hidden {
            return Err(ParityError::LengthMismatch {
                expected: hidden,
                actual: expert.len(),
            });
        }
        check_finite(expert)?;
    }
    let mut out: Vec<f64> = shared_output
        .iter()
        .map(|&v| f64::from(shared_gate) * f64::from(v))
        .collect();
    for &(id, weight) in routed {
        if !weight.is_finite() {
            return Err(ParityError::NonFiniteInput);
        }
        let expert = expert_outputs
            .get(id)
            .copied()
            .ok_or(ParityError::InvalidConfig("routed expert id out of bounds"))?;
        for (o, &v) in out.iter_mut().zip(expert) {
            *o += f64::from(weight) * f64::from(v);
        }
    }
    Ok(out.into_iter().map(|v| v as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_exp_embed::{head_tables, ngram_embed, NgramConfig, NgramState};

    const EXPERTS: usize = 256;

    fn dense_routing(routed: &[(usize, f32)], n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        for &(id, w) in routed {
            v[id] = w;
        }
        v
    }

    fn ngram_cfg(seed: u64) -> NgramConfig {
        NgramConfig {
            vocab_size: 1000,
            ngram_size: 3,
            heads_per_ngram: 2,
            ngram_vocab_size_base: 50,
            seed,
            eos_token_id: 0,
            embed_dim: 8,
            ple_layer_index: 0,
        }
    }

    /// Deterministic table sized to the config's head tables.
    fn synthetic_table(cfg: &NgramConfig) -> Vec<f32> {
        let rows: u64 = head_tables(cfg)
            .expect("valid config")
            .iter()
            .map(|&(size, _)| size)
            .sum();
        let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let w = cfg.embed_dim / heads;
        let mut state: u64 = 0x5eed_1234_abcd_ef01;
        (0..rows as usize * w)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    const REQ_A: [i64; 4] = [5, 17, 3, 9];
    const REQ_B: [i64; 4] = [22, 8, 41, 2];

    #[test]
    fn falsify_2x_scale_bug_caught_by_rel_l2() {
        let reference: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin() + 0.1).collect();
        let candidate: Vec<f32> = reference.iter().map(|v| 2.0 * v).collect();
        let m = compute_layer_parity(&reference, &candidate).expect("metrics");
        assert!((m.cosine - 1.0).abs() < 1e-12, "cosine {}", m.cosine);
        assert!((m.rel_l2 - 1.0).abs() < 1e-12, "rel_l2 {}", m.rel_l2);
        let ops = [("layer0", reference.as_slice(), candidate.as_slice())];
        let q8 = evaluate_per_op_parity(&ops, &QWEN4_Q8_0_VS_ORACLE).expect("q8");
        assert_eq!(q8.first_divergence.as_deref(), Some("layer0:rel_l2"));
        let cuda = evaluate_per_op_parity(&ops, &QWEN4_CUDA_VS_CPU).expect("cuda");
        assert_eq!(cuda.first_divergence.as_deref(), Some("layer0:rel_l2"));
    }

    #[test]
    fn falsify_top8_tie_break_mutation_on_synthetic_ties() {
        // Seven strict winners, then experts 7 and 8 exactly tied for the 8th slot.
        let mut logits = vec![-10.0f32; EXPERTS];
        logits[..7].fill(5.0);
        logits[7] = 1.0;
        logits[8] = 1.0;
        let low = route_top_k(&logits, 8, true, TieBreakOrder::LowestIndex).expect("low");
        let high = route_top_k(&logits, 8, true, TieBreakOrder::HighestIndex).expect("high");
        assert!(low.iter().any(|&(id, _)| id == 7) && !low.iter().any(|&(id, _)| id == 8));
        assert!(high.iter().any(|&(id, _)| id == 8) && !high.iter().any(|&(id, _)| id == 7));
        let reference = dense_routing(&low, EXPERTS);
        let candidate = dense_routing(&high, EXPERTS);
        let report = evaluate_per_op_parity(
            &[("router_weights", reference.as_slice(), candidate.as_slice())],
            &QWEN4_CPU_OP_VS_GOLDEN,
        )
        .expect("report");
        assert!(!report.passed());
        assert!(report
            .first_divergence
            .as_deref()
            .is_some_and(|s| s.starts_with("router_weights:")));
    }

    #[test]
    fn falsify_zeroed_shared_expert_mutation() {
        let e0: Vec<f32> = vec![0.5, -1.0, 2.0, 0.25];
        let e1: Vec<f32> = vec![1.5, 0.5, -0.5, 1.0];
        let shared: Vec<f32> = vec![0.3, 0.7, -0.2, 0.9];
        let routed = [(0usize, 0.6f32), (1, 0.4)];
        let experts: [&[f32]; 2] = [&e0, &e1];
        let active = moe_combine_with_shared(&routed, &experts, &shared, 1.0).expect("active");
        let zeroed = moe_combine_with_shared(&routed, &experts, &shared, 0.0).expect("zeroed");
        let report = evaluate_per_op_parity(
            &[("moe_out", active.as_slice(), zeroed.as_slice())],
            &QWEN4_CPU_OP_VS_GOLDEN,
        )
        .expect("report");
        assert!(!report.passed());
        assert_eq!(report.first_divergence.as_deref(), Some("moe_out:cosine"));
        let same = evaluate_per_op_parity(
            &[("moe_out", active.as_slice(), active.as_slice())],
            &QWEN4_CPU_OP_VS_GOLDEN,
        )
        .expect("same");
        assert!(same.passed());
    }

    #[test]
    fn falsify_ngram_seed_plus_one_mutation() {
        let cfg = ngram_cfg(1234);
        let mutated = ngram_cfg(1235);
        let table = synthetic_table(&cfg);
        let ids: [i64; 8] = [5, 17, 3, 9, 22, 8, 41, 2];
        let reference = ngram_embed(&cfg, &table, &ids).expect("reference");
        let candidate = ngram_embed(&mutated, &table, &ids).expect("candidate");
        let m = compute_layer_parity(&reference, &candidate).expect("metrics");
        assert!(m.cosine < 0.95, "seed+1 cosine {}", m.cosine);
        let report = evaluate_per_op_parity(
            &[("ngram_embed", reference.as_slice(), candidate.as_slice())],
            &QWEN4_CPU_OP_VS_GOLDEN,
        )
        .expect("report");
        assert!(!report.passed());
        assert_eq!(
            report.first_divergence.as_deref(),
            Some("ngram_embed:cosine")
        );
    }

    #[test]
    fn falsify_missing_state_reset_across_requests() {
        let cfg = ngram_cfg(1234);
        let table = synthetic_table(&cfg);
        let cold = NgramState::new(&cfg)
            .embed(&cfg, &table, &REQ_B)
            .expect("cold");

        let mut carried_state = NgramState::new(&cfg);
        let _ = carried_state.embed(&cfg, &table, &REQ_A);
        let with_reset = NgramState::new(&cfg)
            .embed(&cfg, &table, &REQ_B)
            .expect("reset");
        let without_reset = carried_state.embed(&cfg, &table, &REQ_B).expect("carried");

        let m = compute_layer_parity(&cold, &with_reset).expect("metrics");
        assert!(m.max_abs <= 1e-6, "reset path diverged: {}", m.max_abs);
        let ok = evaluate_per_op_parity(
            &[("req_b", cold.as_slice(), with_reset.as_slice())],
            &QWEN4_CPU_OP_VS_GOLDEN,
        )
        .expect("ok");
        assert!(ok.passed());

        let bad = evaluate_per_op_parity(
            &[("req_b", cold.as_slice(), without_reset.as_slice())],
            &QWEN4_CPU_OP_VS_GOLDEN,
        )
        .expect("bad");
        assert!(!bad.passed(), "stale n-gram context must turn the gate RED");
    }

    #[test]
    fn metrics_identical_inputs_are_perfect() {
        let x = [1.0f32, -2.0, 3.0];
        let m = compute_layer_parity(&x, &x).expect("metrics");
        assert!((m.cosine - 1.0).abs() < 1e-12);
        assert_eq!(m.rel_l2, 0.0);
        assert_eq!(m.max_abs, 0.0);
        assert!((m.norm_ref - m.norm_cand).abs() < 1e-12);
    }

    #[test]
    fn metrics_zero_vectors() {
        let z = [0.0f32; 4];
        let m = compute_layer_parity(&z, &z).expect("both zero");
        assert_eq!(m.cosine, 1.0);
        assert_eq!(m.rel_l2, 0.0);
        let nz = [1.0f32, 0.0, 0.0, 0.0];
        let one_zero = compute_layer_parity(&z, &nz).expect("ref zero");
        assert_eq!(one_zero.cosine, 0.0);
        assert!(one_zero.rel_l2.is_infinite());
        let reverse = compute_layer_parity(&nz, &z).expect("cand zero");
        assert_eq!(reverse.cosine, 0.0);
        assert!(reverse.rel_l2.is_infinite());
    }

    #[test]
    fn metrics_known_values() {
        let r = [3.0f32, 4.0];
        let c = [3.0f32, 0.0];
        let m = compute_layer_parity(&r, &c).expect("metrics");
        assert!((m.norm_ref - 5.0).abs() < 1e-12);
        assert!((m.norm_cand - 3.0).abs() < 1e-12);
        assert!((m.max_abs - 4.0).abs() < 1e-12);
        assert!((m.rel_l2 - 0.8).abs() < 1e-12);
        assert!((m.cosine - 9.0 / 15.0).abs() < 1e-12);
    }

    #[test]
    fn metrics_cosine_clamped_to_unit_interval() {
        let x = [1e20f32, 1e20];
        let m = compute_layer_parity(&x, &x).expect("large");
        assert!(m.cosine <= 1.0 && m.cosine >= -1.0);
    }

    #[test]
    fn parity_rejects_empty_mismatch_and_non_finite() {
        assert_eq!(
            compute_layer_parity(&[], &[1.0]),
            Err(ParityError::EmptyTensor)
        );
        assert_eq!(
            compute_layer_parity(&[1.0], &[]),
            Err(ParityError::EmptyTensor)
        );
        assert_eq!(
            compute_layer_parity(&[1.0, 2.0], &[1.0]),
            Err(ParityError::LengthMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            compute_layer_parity(&[f32::NAN], &[1.0]),
            Err(ParityError::NonFiniteInput)
        );
        assert_eq!(
            compute_layer_parity(&[1.0], &[f32::INFINITY]),
            Err(ParityError::NonFiniteInput)
        );
        assert_eq!(
            compute_layer_parity(&[f32::NEG_INFINITY], &[1.0]),
            Err(ParityError::NonFiniteInput)
        );
    }

    #[test]
    fn kl_zero_for_identical_and_known_value() {
        let x = [0.0f32, 0.0];
        assert!(kl_divergence_logits(&x, &x).expect("kl").abs() < 1e-12);
        // P = (0.5, 0.5) vs Q = softmax([0, ln 3]) = (0.25, 0.75).
        let ref_logits = [0.0f32, 0.0];
        let cand_logits = [0.0f32, 3.0f32.ln()];
        let kl = kl_divergence_logits(&ref_logits, &cand_logits).expect("kl");
        let expected = 0.5 * (0.5f64 / 0.25).ln() + 0.5 * (0.5f64 / 0.75).ln();
        assert!((kl - expected).abs() < 1e-6, "kl {kl} vs {expected}");
        assert!(kl >= 0.0);
    }

    #[test]
    fn kl_is_non_negative_and_asymmetric_inputs_refused() {
        let a = [1.0f32, -3.0, 0.5, 2.0];
        let b = [0.2f32, 0.1, 4.0, -1.0];
        let ab = kl_divergence_logits(&a, &b).expect("ab");
        let ba = kl_divergence_logits(&b, &a).expect("ba");
        assert!(ab >= 0.0 && ba >= 0.0);
        assert!(ab > 0.0 && ba > 0.0);
        assert_eq!(
            kl_divergence_logits(&[], &[]),
            Err(ParityError::EmptyTensor)
        );
        assert_eq!(
            kl_divergence_logits(&[1.0], &[1.0, 2.0]),
            Err(ParityError::LengthMismatch {
                expected: 1,
                actual: 2
            })
        );
        assert_eq!(
            kl_divergence_logits(&[f32::NAN], &[1.0]),
            Err(ParityError::NonFiniteInput)
        );
    }

    #[test]
    fn kl_stable_for_huge_logits() {
        let a = [1000.0f32, 0.0];
        let b = [1000.0f32, 0.0];
        let kl = kl_divergence_logits(&a, &b).expect("kl");
        assert!(kl.is_finite() && kl.abs() < 1e-12);
    }

    #[test]
    fn top1_agreement_and_lowest_index_tie_break() {
        assert!(top1_matches(&[0.1, 0.9, 0.2], &[0.0, 5.0, -1.0]).expect("match"));
        assert!(!top1_matches(&[0.1, 0.9, 0.2], &[5.0, 0.0, -1.0]).expect("mismatch"));
        // Exact tie: both sides resolve to index 0.
        assert!(top1_matches(&[1.0, 1.0], &[2.0, 2.0]).expect("tie"));
        assert_eq!(top1_matches(&[], &[]), Err(ParityError::EmptyTensor));
        assert_eq!(
            top1_matches(&[1.0], &[1.0, 1.0]),
            Err(ParityError::LengthMismatch {
                expected: 1,
                actual: 2
            })
        );
        assert_eq!(
            top1_matches(&[f32::INFINITY], &[1.0]),
            Err(ParityError::NonFiniteInput)
        );
    }

    #[test]
    fn per_op_first_divergence_names_first_bad_op_and_metric() {
        let good = [1.0f32, 2.0, 3.0];
        let max_abs_bad = [1.0f32, 2.0, 3.0 + 1e-3];
        let rel_bad = [5.0f32, 5.0, 5.0];
        let ops = [
            ("ok_op", good.as_slice(), good.as_slice()),
            ("abs_op", good.as_slice(), max_abs_bad.as_slice()),
            ("rel_op", good.as_slice(), rel_bad.as_slice()),
        ];
        let report = evaluate_per_op_parity(&ops, &QWEN4_CPU_OP_VS_GOLDEN).expect("report");
        assert_eq!(report.ops.len(), 3);
        assert_eq!(report.ops[0].failed_metric, None);
        assert_eq!(report.ops[1].failed_metric, Some("rel_l2"));
        assert_eq!(report.first_divergence.as_deref(), Some("abs_op:rel_l2"));
        assert!(!report.passed());
        assert_eq!(report.ops[0].name, "ok_op");
    }

    #[test]
    fn per_op_max_abs_is_the_failing_metric_when_cosine_and_rel_pass() {
        let r = [100.0f32, 100.0];
        let c = [100.0f32, 100.0 + 0.5];
        let t = ParityThresholds {
            min_cosine: 0.0,
            max_rel_l2: 1.0,
            max_abs: Some(0.1),
            max_kl: None,
            min_top1: None,
        };
        let report = evaluate_per_op_parity(&[("x", r.as_slice(), c.as_slice())], &t).expect("r");
        assert_eq!(report.first_divergence.as_deref(), Some("x:max_abs"));
    }

    #[test]
    fn per_op_all_pass_and_empty_list() {
        let x = [1.0f32, 2.0];
        let ok = evaluate_per_op_parity(&[("a", x.as_slice(), x.as_slice())], &QWEN4_CUDA_VS_CPU)
            .expect("ok");
        assert!(ok.passed());
        let empty = evaluate_per_op_parity(&[], &QWEN4_CUDA_VS_CPU).expect("empty");
        assert!(empty.passed() && empty.ops.is_empty());
    }

    #[test]
    fn per_op_propagates_refusals() {
        let x = [1.0f32];
        let bad = evaluate_per_op_parity(&[("a", x.as_slice(), &[][..])], &QWEN4_CUDA_VS_CPU);
        assert_eq!(bad, Err(ParityError::EmptyTensor));
    }

    #[test]
    fn per_op_all_zero_reference_fails_not_passes() {
        let z = [0.0f32; 4];
        let report = evaluate_per_op_parity(
            &[("dead_op", z.as_slice(), z.as_slice())],
            &QWEN4_CPU_OP_VS_GOLDEN,
        )
        .expect("report");
        assert!(
            !report.passed(),
            "all-zero output must not pass the per-op gate"
        );
        assert_eq!(report.first_divergence.as_deref(), Some("dead_op:norm_ref"));
    }

    #[test]
    fn per_op_all_zero_candidate_fails() {
        let r = [1.0f32, 2.0, 3.0];
        let z = [0.0f32; 3];
        let report = evaluate_per_op_parity(
            &[("op", r.as_slice(), z.as_slice())],
            &QWEN4_CPU_OP_VS_GOLDEN,
        )
        .expect("report");
        assert_eq!(report.first_divergence.as_deref(), Some("op:norm_cand"));
    }

    #[test]
    fn logits_aggregate_fails_kl_over_limit() {
        let r = [4.0f32, 0.0];
        let c = [1.0f32, 0.0];
        let rep = evaluate_logits_parity(&[(r.as_slice(), c.as_slice())], &QWEN4_Q8_0_VS_ORACLE)
            .expect("kl");
        assert_eq!(rep.top1_rate, 1.0);
        assert!(rep.mean_kl > 0.01, "kl {}", rep.mean_kl);
        assert_eq!(rep.failed_metric, Some("kl"));
    }

    #[test]
    fn logits_aggregate_fails_top1_rate_below_limit() {
        let t = ParityThresholds {
            max_kl: None,
            ..QWEN4_Q8_0_VS_ORACLE
        };
        let a = [0.0f32, 1.0];
        let b = [1.0f32, 0.0];
        let rows = [(a.as_slice(), b.as_slice()), (a.as_slice(), a.as_slice())];
        let rep = evaluate_logits_parity(&rows, &t).expect("top1");
        assert_eq!(rep.top1_rate, 0.5);
        assert_eq!(rep.failed_metric, Some("top1"));
    }

    #[test]
    fn logits_aggregate_passes_identical_and_refuses_empty() {
        let x = [0.5f32, 2.0, -1.0];
        let rep = evaluate_logits_parity(&[(x.as_slice(), x.as_slice())], &QWEN4_Q8_0_VS_ORACLE)
            .expect("same");
        assert_eq!(rep.failed_metric, None);
        assert_eq!(
            evaluate_logits_parity(&[], &QWEN4_Q8_0_VS_ORACLE),
            Err(ParityError::EmptyTensor)
        );
    }

    #[test]
    fn logits_all_zero_reference_or_candidate_fails() {
        let z = [0.0f32; 3];
        let x = [1.0f32, 2.0, 3.0];
        let dead = evaluate_logits_parity(&[(z.as_slice(), z.as_slice())], &QWEN4_Q8_0_VS_ORACLE)
            .expect("dead");
        assert_eq!(dead.failed_metric, Some("norm_ref"));
        let zero_cand =
            evaluate_logits_parity(&[(x.as_slice(), z.as_slice())], &QWEN4_Q8_0_VS_ORACLE)
                .expect("zero candidate");
        assert_eq!(zero_cand.failed_metric, Some("norm_cand"));
    }

    #[test]
    fn logits_refuses_malformed_rows_before_degenerate_check() {
        let t = QWEN4_Q8_0_VS_ORACLE;
        let empty: &[f32] = &[];
        // An empty slice is vacuously all-zero: it must be refused, not reported as norm_ref.
        assert_eq!(
            evaluate_logits_parity(&[(empty, empty)], &t),
            Err(ParityError::EmptyTensor)
        );
        assert_eq!(
            evaluate_logits_parity(&[(empty, &[1.0][..])], &t),
            Err(ParityError::EmptyTensor)
        );
        // Zero reference with a length mismatch: refused as a mismatch, not norm_ref.
        assert_eq!(
            evaluate_logits_parity(&[(&[0.0, 0.0][..], &[1.0][..])], &t),
            Err(ParityError::LengthMismatch {
                expected: 2,
                actual: 1
            })
        );
        // Zero reference with a NaN candidate: refused as non-finite, not norm_ref.
        assert_eq!(
            evaluate_logits_parity(&[(&[0.0, 0.0][..], &[f32::NAN, 0.0][..])], &t),
            Err(ParityError::NonFiniteInput)
        );
    }

    #[test]
    fn presets_match_spec_values() {
        assert_eq!(QWEN4_Q8_0_VS_ORACLE.min_cosine, 0.999);
        assert_eq!(QWEN4_Q8_0_VS_ORACLE.max_kl, Some(0.01));
        assert_eq!(QWEN4_Q8_0_VS_ORACLE.min_top1, Some(0.99));
        assert_eq!(QWEN4_Q4_K_M_VS_ORACLE.max_rel_l2, 1e-2);
        assert_eq!(QWEN4_Q4_K_M_VS_ORACLE.min_top1, Some(0.97));
        assert_eq!(QWEN4_CUDA_VS_CPU.min_cosine, 0.9999);
        assert_eq!(QWEN4_CUDA_VS_CPU.max_kl, None);
        assert_eq!(QWEN4_CPU_OP_VS_GOLDEN.max_abs, Some(1e-5));
        assert_eq!(QWEN4_CPU_OP_VS_GOLDEN.min_cosine, 0.99999);
    }

    #[test]
    fn route_selects_top_k_and_normalises() {
        let logits = [0.0f32, 3.0, 1.0, 2.0];
        let routed = route_top_k(&logits, 2, true, TieBreakOrder::LowestIndex).expect("route");
        let ids: Vec<usize> = routed.iter().map(|&(id, _)| id).collect();
        assert_eq!(ids, vec![1, 3]);
        let sum: f32 = routed.iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        let raw = route_top_k(&logits, 2, false, TieBreakOrder::LowestIndex).expect("raw");
        let raw_sum: f32 = raw.iter().map(|&(_, w)| w).sum();
        assert!(raw_sum < 1.0);
    }

    #[test]
    fn route_tie_break_orders_differ_only_on_exact_ties() {
        let logits = [1.0f32, 1.0, 1.0];
        let low = route_top_k(&logits, 1, true, TieBreakOrder::LowestIndex).expect("low");
        let high = route_top_k(&logits, 1, true, TieBreakOrder::HighestIndex).expect("high");
        assert_eq!(low[0].0, 0);
        assert_eq!(high[0].0, 2);
        let all_low = route_top_k(&logits, 3, true, TieBreakOrder::LowestIndex).expect("all");
        let ids: Vec<usize> = all_low.iter().map(|&(id, _)| id).collect();
        assert_eq!(ids, vec![0, 1, 2]);
    }

    #[test]
    fn route_refuses_bad_config_and_input() {
        assert_eq!(
            route_top_k(&[], 1, true, TieBreakOrder::LowestIndex),
            Err(ParityError::EmptyTensor)
        );
        assert!(matches!(
            route_top_k(&[1.0, 2.0], 0, true, TieBreakOrder::LowestIndex),
            Err(ParityError::InvalidConfig(_))
        ));
        assert!(matches!(
            route_top_k(&[1.0, 2.0], 3, true, TieBreakOrder::LowestIndex),
            Err(ParityError::InvalidConfig(_))
        ));
        assert_eq!(
            route_top_k(&[1.0, f32::NAN], 1, true, TieBreakOrder::LowestIndex),
            Err(ParityError::NonFiniteInput)
        );
    }

    #[test]
    fn route_256_experts_top8_sums_to_one() {
        let logits: Vec<f32> = (0..EXPERTS)
            .map(|i| ((i * 37) % 101) as f32 * 0.05)
            .collect();
        let routed = route_top_k(&logits, 8, true, TieBreakOrder::LowestIndex).expect("route");
        assert_eq!(routed.len(), 8);
        let sum: f32 = routed.iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn moe_combine_linear_and_shared_scale() {
        let e0 = [1.0f32, 2.0];
        let e1 = [10.0f32, 20.0];
        let shared = [100.0f32, 200.0];
        let experts: [&[f32]; 2] = [&e0, &e1];
        let out = moe_combine_with_shared(&[(0, 0.5), (1, 0.25)], &experts, &shared, 0.5)
            .expect("combine");
        assert!((out[0] - (0.5 + 2.5 + 50.0)).abs() < 1e-4);
        assert!((out[1] - (1.0 + 5.0 + 100.0)).abs() < 1e-4);
    }

    #[test]
    fn moe_combine_refusals() {
        let e0 = [1.0f32, 2.0];
        let experts: [&[f32]; 1] = [&e0];
        assert_eq!(
            moe_combine_with_shared(&[], &experts, &[], 1.0),
            Err(ParityError::EmptyTensor)
        );
        assert_eq!(
            moe_combine_with_shared(&[], &experts, &[1.0], 1.0),
            Err(ParityError::LengthMismatch {
                expected: 1,
                actual: 2
            })
        );
        assert_eq!(
            moe_combine_with_shared(&[], &experts, &[1.0, 2.0], f32::NAN),
            Err(ParityError::NonFiniteInput)
        );
        assert_eq!(
            moe_combine_with_shared(&[(0, f32::INFINITY)], &experts, &[1.0, 2.0], 1.0),
            Err(ParityError::NonFiniteInput)
        );
        assert!(matches!(
            moe_combine_with_shared(&[(5, 0.5)], &experts, &[1.0, 2.0], 1.0),
            Err(ParityError::InvalidConfig(_))
        ));
        let bad = [f32::NAN, 1.0];
        let bad_experts: [&[f32]; 1] = [&bad];
        assert_eq!(
            moe_combine_with_shared(&[], &bad_experts, &[1.0, 2.0], 1.0),
            Err(ParityError::NonFiniteInput)
        );
        assert_eq!(
            moe_combine_with_shared(&[], &experts, &[f32::NAN, 1.0], 1.0),
            Err(ParityError::NonFiniteInput)
        );
    }

    #[test]
    fn parity_error_display_is_stable() {
        assert_eq!(ParityError::EmptyTensor.to_string(), "empty tensor");
        assert_eq!(
            ParityError::LengthMismatch {
                expected: 2,
                actual: 1
            }
            .to_string(),
            "length mismatch: expected 2, got 1"
        );
        assert_eq!(
            ParityError::InvalidConfig("x").to_string(),
            "invalid config: x"
        );
        assert_eq!(
            ParityError::NonFiniteInput.to_string(),
            "non-finite input value"
        );
    }
}
