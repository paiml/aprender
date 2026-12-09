//! QWEN4-001 P6: pure f64 CPU reference for the Qwen4-35B-A3B multi-token prediction (MTP)
//! scaffold (#8306).
//!
//! What IS implemented: one MTP step fuses the next-token embedding with the trunk hidden
//! state, projects the concatenation back to `hidden_dim`, and unembeds it through `lm_head`:
//!
//! ```text
//! e_n    = rms_norm(token_emb,   enorm_weight)
//! h_n    = rms_norm(prev_hidden, hnorm_weight)
//! hidden = eh_proj · [e_n || h_n]
//! logits = lm_head · rms_norm(hidden, out_norm_weight)
//! ```
//!
//! What is NOT implemented: the decoder block of the 1-layer MTP head (attention and MLP)
//! is NOT implemented here. There is no layer between `eh_proj` and `out_norm` in this file.
//! This is the projection + norm + lm_head scaffold, not a complete reference of that head.
//! No spec file in this repository defines the Qwen4 MTP head's internals (QWEN4-001 was not
//! found under `docs/specifications/`), so the decoder block is tracked in #8306.
//!
//! [`mtp_draft_chain`] feeds each step's prediction into the next one. [`verify_mtp_greedy`]
//! is the speculative verifier: it accepts the longest prefix of draft tokens that matches
//! the target's greedy argmax, then emits the target's correction (or bonus) token.
//!
//! [`mtp_step_forward`] and [`verify_mtp_greedy`] validate their shapes and finiteness before
//! they compute anything. [`mtp_draft_chain`] validates the config, `embed_table` and anchor
//! token up front, but each step's weights and inputs are validated when that step runs, so
//! earlier steps may already have been computed. In every case a refused call returns `Err`
//! and never a partial result. Reductions accumulate in `f64`.

use thiserror::Error;

/// Errors from the MTP reference. Shape and value problems are reported, never panicked on.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MtpError {
    /// A configuration value or count is out of range.
    #[error("invalid MTP config: {0}")]
    InvalidConfig(&'static str),
    /// A buffer length does not match the shape the config implies.
    #[error("MTP shape mismatch: {0}")]
    ShapeMismatch(&'static str),
    /// An input or weight contains a NaN or infinite element.
    #[error("MTP non-finite value in {0}")]
    NonFinite(&'static str),
    /// A token id is not below the vocabulary size.
    #[error("token {token} is out of range for vocab size {vocab_size}")]
    TokenOutOfRange {
        /// The offending token id.
        token: usize,
        /// The vocabulary size it was checked against.
        vocab_size: usize,
    },
}

/// Shape and epsilon of one MTP head. [`MtpConfig::qwen4_35b_a3b`] carries
/// `hidden_dim = 2048`, `vocab_size = 248_320`, `rms_norm_eps = 1e-6`; these are declared
/// values, not verified against a model file or an in-repo spec.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpConfig {
    /// Hidden width `D`.
    pub hidden_dim: usize,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f64,
}

impl MtpConfig {
    /// The Qwen4-35B-A3B MTP constants as declared here. No spec or config in this repository
    /// defines them (see the module doc), so they are unverified against any source.
    #[must_use]
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            hidden_dim: 2048,
            vocab_size: 248_320,
            rms_norm_eps: 1e-6,
        }
    }

    /// Refuses zero dimensions and an epsilon that is not finite and strictly positive.
    ///
    /// # Errors
    /// Returns [`MtpError::InvalidConfig`] when a dimension is zero or the epsilon is not
    /// finite and positive.
    pub fn validate(&self) -> Result<(), MtpError> {
        if self.hidden_dim == 0 {
            return Err(MtpError::InvalidConfig("hidden_dim must be > 0"));
        }
        if self.vocab_size == 0 {
            return Err(MtpError::InvalidConfig("vocab_size must be > 0"));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(MtpError::InvalidConfig(
                "rms_norm_eps must be finite and > 0",
            ));
        }
        Ok(())
    }
}

/// Weights of one MTP step. Matrices are row-major.
#[derive(Debug, Clone, Copy)]
pub struct MtpStepWeights<'a> {
    /// `[hidden_dim]` RMSNorm scale applied to the next-token embedding.
    pub enorm_weight: &'a [f64],
    /// `[hidden_dim]` RMSNorm scale applied to the trunk (previous) hidden state.
    pub hnorm_weight: &'a [f64],
    /// `[hidden_dim, 2 * hidden_dim]` projection of `[enorm(emb) || hnorm(h)]` to `[hidden_dim]`.
    pub eh_proj: &'a [f64],
    /// `[hidden_dim]` final RMSNorm scale applied before `lm_head`.
    pub out_norm_weight: &'a [f64],
    /// `[vocab_size, hidden_dim]` unembedding matrix.
    pub lm_head: &'a [f64],
}

/// Result of one MTP step.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpStepOutput {
    /// `[hidden_dim]` pre-norm hidden state, fed to the next step when chained.
    pub hidden: Vec<f64>,
    /// `[vocab_size]` unnormalised next-token logits.
    pub logits: Vec<f64>,
    /// Greedy argmax of `logits`; ties resolve to the lowest index.
    pub predicted_token: usize,
}

/// Outcome of verifying one block of draft tokens against the target's greedy choices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyOutcome {
    /// How many draft tokens matched the target's greedy argmax.
    pub accepted_draft_count: usize,
    /// Accepted draft tokens followed by the correction (on mismatch) or the bonus token
    /// (when every draft token matched). Length is `accepted_draft_count + 1`.
    pub emitted_tokens: Vec<usize>,
    /// Index of the first draft token that did not match, if any.
    pub first_mismatch: Option<usize>,
}

fn ensure_len(actual: usize, expected: usize, what: &'static str) -> Result<(), MtpError> {
    if actual == expected {
        Ok(())
    } else {
        Err(MtpError::ShapeMismatch(what))
    }
}

fn ensure_finite(xs: &[f64], what: &'static str) -> Result<(), MtpError> {
    if xs.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(MtpError::NonFinite(what))
    }
}

fn product(a: usize, b: usize) -> Result<usize, MtpError> {
    a.checked_mul(b)
        .ok_or(MtpError::InvalidConfig("shape overflows usize"))
}

fn check_token(token: usize, vocab_size: usize) -> Result<(), MtpError> {
    if token < vocab_size {
        Ok(())
    } else {
        Err(MtpError::TokenOutOfRange { token, vocab_size })
    }
}

/// `x / sqrt(mean(x^2) + eps) * weight`, elementwise. Callers guarantee equal lengths.
///
/// `mean(x^2)` is checked: finite but very large inputs overflow the square sum to infinity,
/// which would make `inv` zero and silently return zeros. Such input is refused as
/// [`MtpError::NonFinite`] naming `what`.
fn rms_norm(x: &[f64], weight: &[f64], eps: f64, what: &'static str) -> Result<Vec<f64>, MtpError> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    if !mean_sq.is_finite() {
        return Err(MtpError::NonFinite(what));
    }
    let inv = 1.0 / (mean_sq + eps).sqrt();
    Ok(x.iter().zip(weight).map(|(v, g)| v * inv * g).collect())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Index of the first maximal element. Callers guarantee finite, non-empty input.
fn argmax(xs: &[f64]) -> usize {
    let mut best = 0;
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if v > xs[best] {
            best = i;
        }
    }
    best
}

/// Checks every shape and value of one step before any arithmetic runs.
fn validate_step(
    cfg: &MtpConfig,
    w: &MtpStepWeights<'_>,
    token_emb: &[f64],
    prev_hidden: &[f64],
) -> Result<(), MtpError> {
    cfg.validate()?;
    let d = cfg.hidden_dim;
    let proj_len = product(d, product(2, d)?)?;
    let head_len = product(cfg.vocab_size, d)?;
    ensure_len(token_emb.len(), d, "token_emb")?;
    ensure_len(prev_hidden.len(), d, "prev_hidden")?;
    ensure_len(w.enorm_weight.len(), d, "enorm_weight")?;
    ensure_len(w.hnorm_weight.len(), d, "hnorm_weight")?;
    ensure_len(w.out_norm_weight.len(), d, "out_norm_weight")?;
    ensure_len(w.eh_proj.len(), proj_len, "eh_proj")?;
    ensure_len(w.lm_head.len(), head_len, "lm_head")?;
    let inputs: [(&[f64], &'static str); 7] = [
        (token_emb, "token_emb"),
        (prev_hidden, "prev_hidden"),
        (w.enorm_weight, "enorm_weight"),
        (w.hnorm_weight, "hnorm_weight"),
        (w.out_norm_weight, "out_norm_weight"),
        (w.eh_proj, "eh_proj"),
        (w.lm_head, "lm_head"),
    ];
    for (xs, what) in inputs {
        ensure_finite(xs, what)?;
    }
    Ok(())
}

/// `eh_proj · [rms_norm(emb) || rms_norm(prev)]`, one output per row of `eh_proj`.
fn project_hidden(
    cfg: &MtpConfig,
    w: &MtpStepWeights<'_>,
    token_emb: &[f64],
    prev_hidden: &[f64],
) -> Result<Vec<f64>, MtpError> {
    let eps = cfg.rms_norm_eps;
    let e_n = rms_norm(token_emb, w.enorm_weight, eps, "enorm(token_emb)")?;
    let h_n = rms_norm(prev_hidden, w.hnorm_weight, eps, "hnorm(prev_hidden)")?;
    let concat: Vec<f64> = e_n.into_iter().chain(h_n).collect();
    Ok(w.eh_proj
        .chunks_exact(concat.len())
        .map(|row| dot(row, &concat))
        .collect())
}

/// `lm_head · rms_norm(hidden, out_norm_weight)`, one logit per vocabulary row.
fn project_logits(
    cfg: &MtpConfig,
    w: &MtpStepWeights<'_>,
    hidden: &[f64],
) -> Result<Vec<f64>, MtpError> {
    let normed = rms_norm(
        hidden,
        w.out_norm_weight,
        cfg.rms_norm_eps,
        "out_norm(hidden)",
    )?;
    Ok(w.lm_head
        .chunks_exact(cfg.hidden_dim)
        .map(|row| dot(row, &normed))
        .collect())
}

/// Runs one MTP step: projection of `[enorm(token_emb) || hnorm(prev_hidden)]` through
/// `eh_proj`, then `out_norm` and `lm_head`.
///
/// This is the projection + norm + lm_head scaffold only. The decoder block that the
/// 1-layer MTP head of the Qwen4 spec is described with (attention and MLP, between
/// `eh_proj` and `out_norm`) is NOT implemented here. This function does not claim to be
/// a complete reference for that head.
///
/// # Errors
/// Returns [`MtpError::InvalidConfig`] for a bad config or an overflowing shape,
/// [`MtpError::ShapeMismatch`] when any buffer has the wrong length,
/// [`MtpError::NonFinite`] when an input, weight, or intermediate value is NaN or infinite,
/// including a norm whose `mean(x^2)` overflows.
pub fn mtp_step_forward(
    cfg: &MtpConfig,
    w: &MtpStepWeights<'_>,
    token_emb: &[f64],
    prev_hidden: &[f64],
) -> Result<MtpStepOutput, MtpError> {
    validate_step(cfg, w, token_emb, prev_hidden)?;
    let hidden = project_hidden(cfg, w, token_emb, prev_hidden)?;
    ensure_finite(&hidden, "hidden")?;
    let logits = project_logits(cfg, w, &hidden)?;
    ensure_finite(&logits, "logits")?;
    let predicted_token = argmax(&logits);
    Ok(MtpStepOutput {
        hidden,
        logits,
        predicted_token,
    })
}

/// Chains one MTP step per weight set. Step `k` embeds the token predicted by step `k-1`
/// and takes step `k-1`'s hidden state; step 0 starts from `anchor_token` and `trunk_hidden`.
///
/// `weights.len()` is the number of draft steps.
///
/// # Errors
/// Returns [`MtpError::InvalidConfig`] when `weights` is empty or the config is bad,
/// [`MtpError::ShapeMismatch`] / [`MtpError::NonFinite`] for bad `embed_table` or step inputs,
/// and [`MtpError::TokenOutOfRange`] when `anchor_token >= vocab_size`.
pub fn mtp_draft_chain(
    cfg: &MtpConfig,
    embed_table: &[f64],
    anchor_token: usize,
    trunk_hidden: &[f64],
    weights: &[MtpStepWeights<'_>],
) -> Result<Vec<MtpStepOutput>, MtpError> {
    if weights.is_empty() {
        return Err(MtpError::InvalidConfig(
            "draft chain needs at least one step",
        ));
    }
    cfg.validate()?;
    ensure_len(
        embed_table.len(),
        product(cfg.vocab_size, cfg.hidden_dim)?,
        "embed_table",
    )?;
    ensure_finite(embed_table, "embed_table")?;
    check_token(anchor_token, cfg.vocab_size)?;
    let mut token = anchor_token;
    let mut hidden = trunk_hidden.to_vec();
    let mut steps = Vec::with_capacity(weights.len());
    for w in weights {
        let emb = embed_table
            .chunks_exact(cfg.hidden_dim)
            .nth(token)
            .ok_or(MtpError::ShapeMismatch("embed_table"))?;
        let out = mtp_step_forward(cfg, w, emb, &hidden)?;
        token = out.predicted_token;
        hidden.clone_from(&out.hidden);
        steps.push(out);
    }
    Ok(steps)
}

fn validate_verify(
    draft_tokens: &[usize],
    target_logits: &[&[f64]],
    vocab_size: usize,
) -> Result<(), MtpError> {
    if vocab_size == 0 {
        return Err(MtpError::InvalidConfig("vocab_size must be > 0"));
    }
    if draft_tokens.is_empty() {
        return Err(MtpError::InvalidConfig(
            "draft must contain at least one token",
        ));
    }
    ensure_len(
        target_logits.len(),
        draft_tokens.len() + 1,
        "target_logits rows",
    )?;
    for row in target_logits {
        ensure_len(row.len(), vocab_size, "target_logits row")?;
        ensure_finite(row, "target_logits")?;
    }
    for &token in draft_tokens {
        check_token(token, vocab_size)?;
    }
    Ok(())
}

/// Verifies `K` draft tokens against the target's greedy argmax, in one pass.
///
/// `target_logits` has `K + 1` rows: row `i` is the target's distribution at the position
/// where draft token `i` was proposed, and row `K` is the bonus position after all drafts.
/// The output is exactly the token sequence greedy target decoding would produce.
///
/// # Errors
/// Returns [`MtpError::InvalidConfig`] for an empty draft or zero vocabulary,
/// [`MtpError::ShapeMismatch`] when the row count or a row length does not match `K + 1` and `vocab_size`,
/// [`MtpError::NonFinite`] for a NaN or infinite logit, and
/// [`MtpError::TokenOutOfRange`] for a draft token `>= vocab_size`.
pub fn verify_mtp_greedy(
    draft_tokens: &[usize],
    target_logits: &[&[f64]],
    vocab_size: usize,
) -> Result<VerifyOutcome, MtpError> {
    validate_verify(draft_tokens, target_logits, vocab_size)?;
    let targets: Vec<usize> = target_logits.iter().map(|row| argmax(row)).collect();
    for (i, (&draft, &target)) in draft_tokens.iter().zip(&targets).enumerate() {
        if draft != target {
            let mut emitted = draft_tokens[..i].to_vec();
            emitted.push(target);
            return Ok(VerifyOutcome {
                accepted_draft_count: i,
                emitted_tokens: emitted,
                first_mismatch: Some(i),
            });
        }
    }
    let mut emitted = draft_tokens.to_vec();
    emitted.extend(targets.last().copied());
    Ok(VerifyOutcome {
        accepted_draft_count: draft_tokens.len(),
        emitted_tokens: emitted,
        first_mismatch: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-12;

    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "length");
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < TOL, "{a} != {e}");
        }
    }

    /// `hidden_dim = 2`, `vocab_size = 3`, `eps = 9.5`. With `eps = 9.5` every norm
    /// denominator the fixture below needs is an exact integer or decimal:
    /// `mean(x^2) + 9.5` is `16` for `[2, 3]`, `100` for `[9, 10]` and `[10, 9]`.
    fn cfg2() -> MtpConfig {
        MtpConfig {
            hidden_dim: 2,
            vocab_size: 3,
            rms_norm_eps: 9.5,
        }
    }

    /// Owned weights for [`cfg2`].
    struct Fixture {
        enorm: Vec<f64>,
        hnorm: Vec<f64>,
        eh: Vec<f64>,
        out_norm: Vec<f64>,
        head: Vec<f64>,
    }

    impl Fixture {
        /// Every weight is chosen so the hand arithmetic in the tests is exact:
        /// - `enorm = [2, 4]`, `hnorm = [10, 2]` (distinct, neither is 1.0);
        /// - `eh_proj` has eight distinct nonzero entries, so every element of the
        ///   concat `[e_n || h_n]` reaches both output rows with its own weight;
        /// - `out_norm = [0.5, 2.0]`;
        /// - `lm_head` rows are `[1, 2]`, `[-1, 0.5]`, `[0.25, 3]`.
        fn hand() -> Self {
            Self {
                enorm: vec![2.0, 4.0],
                hnorm: vec![10.0, 2.0],
                eh: vec![-1.0, 2.0, 1.0, -2.0, 5.0, -5.0, 3.0, -4.0],
                out_norm: vec![0.5, 2.0],
                head: vec![1.0, 2.0, -1.0, 0.5, 0.25, 3.0],
            }
        }

        fn weights(&self) -> MtpStepWeights<'_> {
            MtpStepWeights {
                enorm_weight: &self.enorm,
                hnorm_weight: &self.hnorm,
                eh_proj: &self.eh,
                out_norm_weight: &self.out_norm,
                lm_head: &self.head,
            }
        }
    }

    #[test]
    fn rms_norm_matches_hand_value() {
        // mean(x^2) = 2, sqrt(2 + 0.25) = 1.5, so x / 1.5 * w.
        let out = rms_norm(&[0.0, 2.0], &[1.0, 1.0], 0.25, "x").expect("finite");
        assert_close(&out, &[0.0, 4.0 / 3.0]);
    }

    /// Hand computation of one step, `cfg2()` and `Fixture::hand()` (eps = 9.5):
    /// ```text
    /// token_emb = [2, 3]:  mean(x^2) = (4 + 9)/2 = 6.5;  sqrt(6.5 + 9.5) = sqrt(16) = 4
    ///   e_n = [2/4 * 2, 3/4 * 4] = [1, 3]
    /// prev_hidden = [9, 10]: mean(x^2) = (81 + 100)/2 = 90.5; sqrt(90.5 + 9.5) = 10
    ///   h_n = [9/10 * 10, 10/10 * 2] = [9, 2]
    /// concat = [1, 3, 9, 2]   (all four elements nonzero)
    /// hidden_0 = -1*1 + 2*3 + 1*9 + -2*2 = 10
    /// hidden_1 =  5*1 + -5*3 + 3*9 + -4*2 = 9
    ///   hidden = [10, 9]
    /// out_norm: mean(x^2) = (100 + 81)/2 = 90.5; sqrt(100) = 10
    ///   normed = [10/10 * 0.5, 9/10 * 2] = [0.5, 1.8]
    /// logits_0 = 1*0.5 + 2*1.8 = 4.1
    /// logits_1 = -1*0.5 + 0.5*1.8 = 0.4
    /// logits_2 = 0.25*0.5 + 3*1.8 = 5.525
    /// predicted = argmax = 2
    /// ```
    #[test]
    fn mtp_step_forward_matches_hand_computed_values() {
        let f = Fixture::hand();
        let out = mtp_step_forward(&cfg2(), &f.weights(), &[2.0, 3.0], &[9.0, 10.0]).expect("step");
        assert_close(&out.hidden, &[10.0, 9.0]);
        assert_close(&out.logits, &[4.1, 0.4, 5.525]);
        assert_eq!(out.predicted_token, 2);
    }

    #[test]
    fn mtp_step_output_depends_on_prev_hidden() {
        // Hand computation with prev_hidden = [10, 9] (eps 9.5):
        // mean(x^2) = 90.5 -> denominator 10; h_n = [10/10 * 10, 9/10 * 2] = [10, 1.8]
        // concat = [1, 3, 10, 1.8]
        // hidden_0 = -1 + 6 + 10 - 3.6 = 11.4
        // hidden_1 =  5 - 15 + 30 - 7.2 = 12.8
        let f = Fixture::hand();
        let w = f.weights();
        let base = mtp_step_forward(&cfg2(), &w, &[2.0, 3.0], &[9.0, 10.0]).expect("base");
        let swapped = mtp_step_forward(&cfg2(), &w, &[2.0, 3.0], &[10.0, 9.0]).expect("swapped");
        assert_close(&swapped.hidden, &[11.4, 12.8]);
        assert!((swapped.hidden[0] - base.hidden[0]).abs() > 1.0);
        assert_ne!(swapped.hidden, base.hidden);
    }

    #[test]
    fn mtp_step_output_depends_on_hnorm_weight() {
        // Same prev_hidden [9, 10] (denominator 10) but hnorm = [1.0, 2.0]:
        // h_n = [9/10 * 1, 10/10 * 2] = [0.9, 2]; concat = [1, 3, 0.9, 2]
        // hidden_0 = -1 + 6 + 0.9 - 4 = 1.9
        // hidden_1 =  5 - 15 + 2.7 - 8 = -15.3
        let mut f = Fixture::hand();
        f.hnorm = vec![1.0, 2.0];
        let out = mtp_step_forward(&cfg2(), &f.weights(), &[2.0, 3.0], &[9.0, 10.0]).expect("step");
        assert_close(&out.hidden, &[1.9, -15.3]);
        let base = mtp_step_forward(
            &cfg2(),
            &Fixture::hand().weights(),
            &[2.0, 3.0],
            &[9.0, 10.0],
        )
        .expect("base");
        assert_ne!(out.hidden, base.hidden);
    }

    #[test]
    fn argmax_ties_resolve_to_lowest_index() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0]), 1);
        assert_eq!(argmax(&[5.0]), 0);
    }

    /// Independent hand computation of the two-step chain (`cfg2()`, `Fixture::hand()`).
    /// ```text
    /// embed rows: token 0 = [2, 3], token 1 = [1, 1], token 2 = [9, 10]; anchor = 0
    /// trunk_hidden = [9, 10]
    ///
    /// step 1: token_emb = [2, 3] -> e_n = [1, 3]   (as in the single-step test)
    ///         prev_hidden = trunk = [9, 10] -> h_n = [9, 2]
    ///         hidden_1 = [10, 9]  (differs from the trunk [9, 10])
    ///         logits_1 = [4.1, 0.4, 5.525] -> predicted token 2
    ///
    /// step 2: token_emb = row 2 = [9, 10]: mean(x^2) = 90.5, sqrt(100) = 10
    ///         e_n = [9/10 * 2, 10/10 * 4] = [1.8, 4]
    ///         prev_hidden = hidden_1 = [10, 9]: h_n = [10/10 * 10, 9/10 * 2] = [10, 1.8]
    ///         concat = [1.8, 4, 10, 1.8]
    ///         hidden_2_0 = -1.8 + 2*4 + 1*10 + -2*1.8 = -1.8 + 8 + 10 - 3.6 = 12.6
    ///         hidden_2_1 =  5*1.8 + -5*4 + 3*10 + -4*1.8 = 9 - 20 + 30 - 7.2 = 11.8
    ///         hidden_2 = [12.6, 11.8]
    ///         out_norm: mean(x^2) = (158.76 + 139.24)/2 = 149; s = sqrt(149 + 9.5) = sqrt(158.5)
    ///                   normed = [12.6/s * 0.5, 11.8/s * 2] = [6.3/s, 23.6/s]
    ///         logits_2_0 = 6.3/s + 2*23.6/s = 53.5/s       = 4.249512868724026
    ///         logits_2_1 = -6.3/s + 0.5*23.6/s = 5.5/s     = 0.436865808934245
    ///         logits_2_2 = 0.25*6.3/s + 3*23.6/s = 72.375/s = 5.748756894839278
    ///         predicted token 2
    ///
    /// Wrong-hidden step (step 2 fed the trunk hidden [9, 10] instead of hidden_1):
    ///         h_n = [9/10 * 10, 10/10 * 2] = [9, 2]; concat = [1.8, 4, 9, 2]
    ///         hidden = [-1.8 + 8 + 9 - 4, 9 - 20 + 27 - 8] = [11.2, 8]
    /// ```
    #[test]
    fn mtp_draft_chain_produces_deterministic_multi_step_draft() {
        let f = Fixture::hand();
        let w = f.weights();
        let cfg = cfg2();
        let embed = [2.0, 3.0, 1.0, 1.0, 9.0, 10.0];
        let trunk = [9.0, 10.0];
        let chain = mtp_draft_chain(&cfg, &embed, 0, &trunk, &[w, w]).expect("chain");
        assert_eq!(chain.len(), 2);

        // Step 1 consumes the trunk hidden and moves it: hidden_1 != trunk.
        assert_close(&chain[0].hidden, &[10.0, 9.0]);
        assert_ne!(chain[0].hidden, trunk.to_vec());
        assert_close(&chain[0].logits, &[4.1, 0.4, 5.525]);
        assert_eq!(chain[0].predicted_token, 2);

        // Step 2 embeds row 2 and must take hidden_1, not the trunk hidden.
        assert_close(&chain[1].hidden, &[12.6, 11.8]);
        assert_close(
            &chain[1].logits,
            &[
                4.249_512_868_724_026,
                0.436_865_808_934_245,
                5.748_756_894_839_278,
            ],
        );
        assert_eq!(chain[1].predicted_token, 2);

        // The wrong-hidden step (trunk fed to step 2) gives [11.2, 8]; the chain must not match it.
        let wrong = mtp_step_forward(&cfg, &w, &[9.0, 10.0], &trunk).expect("wrong");
        assert_close(&wrong.hidden, &[11.2, 8.0]);
        assert_ne!(chain[1].hidden, wrong.hidden);

        // Deterministic: a second run is bit-identical.
        let again = mtp_draft_chain(&cfg, &embed, 0, &trunk, &[w, w]).expect("again");
        assert_eq!(chain, again);
    }

    #[test]
    fn verify_mtp_greedy_all_accept_emits_bonus_token() {
        let r0 = [5.0, 0.0, 0.0];
        let r1 = [0.0, 5.0, 0.0];
        let r2 = [0.0, 0.0, 5.0];
        let r3 = [0.0, 5.0, 1.0];
        let rows: [&[f64]; 4] = [&r0, &r1, &r2, &r3];
        let out = verify_mtp_greedy(&[0, 1, 2], &rows, 3).expect("verify");
        assert_eq!(out.accepted_draft_count, 3);
        assert_eq!(out.first_mismatch, None);
        assert_eq!(out.emitted_tokens, vec![0, 1, 2, 1]);
    }

    #[test]
    fn verify_mtp_greedy_early_mismatch_emits_correction() {
        let r0 = [5.0, 0.0, 0.0];
        let r1 = [0.0, 5.0, 0.0];
        let r2 = [0.0, 0.0, 5.0];
        let r3 = [1.0, 0.0, 0.0];
        let rows: [&[f64]; 4] = [&r0, &r1, &r2, &r3];
        // Draft [0, 2, 1]: position 0 matches, position 1 wants 1 not 2.
        let out = verify_mtp_greedy(&[0, 2, 1], &rows, 3).expect("verify");
        assert_eq!(out.accepted_draft_count, 1);
        assert_eq!(out.first_mismatch, Some(1));
        assert_eq!(out.emitted_tokens, vec![0, 1]);
    }

    /// Target LM over `V` tokens: the next token depends on the last token and the length.
    const V: usize = 5;
    /// Draft length per round.
    const K: usize = 3;

    fn lm_next(seq: &[usize]) -> usize {
        let last = seq.last().copied().unwrap_or(0);
        (last * 7 + seq.len() * 3 + 1) % V
    }

    fn lm_logits(seq: &[usize]) -> Vec<f64> {
        let next = lm_next(seq);
        (0..V).map(|v| -(v.abs_diff(next) as f64)).collect()
    }

    /// Imperfect drafter: corrupts position `i` when `(round + i) % 3 == 0`, except on
    /// every third round. That yields 0-accept, partial-accept and full-accept rounds.
    fn draft_round(seq: &[usize], round: usize) -> Vec<usize> {
        let mut ctx = seq.to_vec();
        let mut draft = Vec::with_capacity(K);
        for i in 0..K {
            let correct = lm_next(&ctx);
            let wrong = round % 3 != 2 && (round + i) % 3 == 0;
            let tok = if wrong { (correct + 1) % V } else { correct };
            draft.push(tok);
            ctx.push(tok);
        }
        draft
    }

    fn autoregressive(start: usize, total: usize) -> Vec<usize> {
        let mut seq = vec![start];
        while seq.len() < total + 1 {
            seq.push(argmax(&lm_logits(&seq)));
        }
        seq
    }

    fn speculative(start: usize, total: usize) -> (Vec<usize>, Vec<usize>) {
        let mut seq = vec![start];
        let mut counts = Vec::new();
        let mut round = 0;
        while seq.len() < total + 1 {
            let draft = draft_round(&seq, round);
            let rows: Vec<Vec<f64>> = (0..=K)
                .map(|i| {
                    let mut ctx = seq.clone();
                    ctx.extend_from_slice(&draft[..i]);
                    lm_logits(&ctx)
                })
                .collect();
            let refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
            let out = verify_mtp_greedy(&draft, &refs, V).expect("verify");
            counts.push(out.accepted_draft_count);
            for t in out.emitted_tokens {
                if seq.len() < total + 1 {
                    seq.push(t);
                }
            }
            round += 1;
        }
        (seq, counts)
    }

    #[test]
    fn speculative_decode_matches_autoregressive_bit_for_bit() {
        let want = autoregressive(1, 12);
        let (got, counts) = speculative(1, 12);
        assert_eq!(got, want);
        // The drafter must have exercised 0-accept, partial and full-accept rounds.
        assert!(counts.contains(&0), "no zero-accept round: {counts:?}");
        assert!(counts.contains(&2), "no partial-accept round: {counts:?}");
        assert!(counts.contains(&K), "no full-accept round: {counts:?}");
    }

    #[test]
    fn qwen4_35b_a3b_config_pins_declared_constants() {
        // Pins the declared values against accidental edits; it is not a spec check.
        let cfg = MtpConfig::qwen4_35b_a3b();
        assert_eq!(cfg.hidden_dim, 2048);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.rms_norm_eps, 1e-6);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn config_validation_refuses_bad_values() {
        let mut cfg = cfg2();
        cfg.hidden_dim = 0;
        assert_eq!(
            cfg.validate(),
            Err(MtpError::InvalidConfig("hidden_dim must be > 0"))
        );
        let mut cfg = cfg2();
        cfg.vocab_size = 0;
        assert_eq!(
            cfg.validate(),
            Err(MtpError::InvalidConfig("vocab_size must be > 0"))
        );
        for eps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut cfg = cfg2();
            cfg.rms_norm_eps = eps;
            assert!(matches!(cfg.validate(), Err(MtpError::InvalidConfig(_))));
        }
    }

    #[test]
    fn step_refuses_bad_config_before_touching_data() {
        let f = Fixture::hand();
        let mut cfg = cfg2();
        cfg.rms_norm_eps = 0.0;
        let err = mtp_step_forward(&cfg, &f.weights(), &[0.0, 2.0], &[2.0, 0.0]);
        assert!(matches!(err, Err(MtpError::InvalidConfig(_))));
    }

    #[test]
    fn step_refuses_overflowing_shape() {
        let f = Fixture::hand();
        let cfg = MtpConfig {
            hidden_dim: usize::MAX,
            vocab_size: 3,
            rms_norm_eps: 0.25,
        };
        let err = mtp_step_forward(&cfg, &f.weights(), &[], &[]);
        assert!(matches!(err, Err(MtpError::InvalidConfig(_))));
    }

    #[test]
    fn step_refuses_every_wrong_length() {
        let cfg = cfg2();
        let good_emb = [0.0, 2.0];
        let good_h = [2.0, 0.0];
        let short = [1.0];
        let cases: [(&str, Fixture, &[f64], &[f64]); 2] = [
            ("token_emb", Fixture::hand(), &short, &good_h),
            ("prev_hidden", Fixture::hand(), &good_emb, &short),
        ];
        for (what, fix, emb, h) in cases {
            let err = mtp_step_forward(&cfg, &fix.weights(), emb, h);
            assert_eq!(err, Err(MtpError::ShapeMismatch(what)));
        }
        let mut f2 = Fixture::hand();
        f2.enorm.pop();
        assert_eq!(
            mtp_step_forward(&cfg, &f2.weights(), &good_emb, &good_h),
            Err(MtpError::ShapeMismatch("enorm_weight"))
        );
        let mut f3 = Fixture::hand();
        f3.hnorm.pop();
        assert_eq!(
            mtp_step_forward(&cfg, &f3.weights(), &good_emb, &good_h),
            Err(MtpError::ShapeMismatch("hnorm_weight"))
        );
        let mut f4 = Fixture::hand();
        f4.out_norm.pop();
        assert_eq!(
            mtp_step_forward(&cfg, &f4.weights(), &good_emb, &good_h),
            Err(MtpError::ShapeMismatch("out_norm_weight"))
        );
        let mut f5 = Fixture::hand();
        f5.eh.pop();
        assert_eq!(
            mtp_step_forward(&cfg, &f5.weights(), &good_emb, &good_h),
            Err(MtpError::ShapeMismatch("eh_proj"))
        );
        let mut f6 = Fixture::hand();
        f6.head.pop();
        assert_eq!(
            mtp_step_forward(&cfg, &f6.weights(), &good_emb, &good_h),
            Err(MtpError::ShapeMismatch("lm_head"))
        );
    }

    #[test]
    fn step_refuses_every_non_finite_input() {
        let cfg = cfg2();
        let nan = f64::NAN;
        let good_emb = [0.0, 2.0];
        let good_h = [2.0, 0.0];
        assert_eq!(
            mtp_step_forward(&cfg, &Fixture::hand().weights(), &[nan, 2.0], &good_h),
            Err(MtpError::NonFinite("token_emb"))
        );
        assert_eq!(
            mtp_step_forward(
                &cfg,
                &Fixture::hand().weights(),
                &good_emb,
                &[f64::INFINITY, 0.0]
            ),
            Err(MtpError::NonFinite("prev_hidden"))
        );
        let mut f = Fixture::hand();
        f.enorm[0] = nan;
        assert_eq!(
            mtp_step_forward(&cfg, &f.weights(), &good_emb, &good_h),
            Err(MtpError::NonFinite("enorm_weight"))
        );
        let mut f = Fixture::hand();
        f.hnorm[0] = nan;
        assert_eq!(
            mtp_step_forward(&cfg, &f.weights(), &good_emb, &good_h),
            Err(MtpError::NonFinite("hnorm_weight"))
        );
        let mut f = Fixture::hand();
        f.out_norm[0] = nan;
        assert_eq!(
            mtp_step_forward(&cfg, &f.weights(), &good_emb, &good_h),
            Err(MtpError::NonFinite("out_norm_weight"))
        );
        let mut f = Fixture::hand();
        f.eh[0] = nan;
        assert_eq!(
            mtp_step_forward(&cfg, &f.weights(), &good_emb, &good_h),
            Err(MtpError::NonFinite("eh_proj"))
        );
        let mut f = Fixture::hand();
        f.head[0] = nan;
        assert_eq!(
            mtp_step_forward(&cfg, &f.weights(), &good_emb, &good_h),
            Err(MtpError::NonFinite("lm_head"))
        );
    }

    #[test]
    fn step_refuses_overflowing_hidden_state() {
        // Finite inputs, but the projection overflows to infinity.
        let mut f = Fixture::hand();
        f.eh = vec![1e308; 8];
        let err = mtp_step_forward(&cfg2(), &f.weights(), &[0.0, 2.0], &[2.0, 0.0]);
        assert_eq!(err, Err(MtpError::NonFinite("hidden")));
    }

    /// Finite inputs whose square sum overflows: `(1e154)^2 = 1e308`, two of them sum to `inf`.
    /// The norm must refuse with the named `NonFinite` variant, not return zeros.
    #[test]
    fn step_refuses_rms_norm_square_sum_overflow() {
        let f = Fixture::hand();
        let big = [1e154, 1e154];
        assert_eq!(
            mtp_step_forward(&cfg2(), &f.weights(), &big, &[9.0, 10.0]),
            Err(MtpError::NonFinite("enorm(token_emb)"))
        );
        assert_eq!(
            mtp_step_forward(&cfg2(), &f.weights(), &[2.0, 3.0], &big),
            Err(MtpError::NonFinite("hnorm(prev_hidden)"))
        );
        // Just below the threshold the norm is accepted: mean(x^2) = 1e300 is finite and
        // x / sqrt(1e300 + 9.5) = 1 (to rounding), so e_n = [2, 4] and the step returns finite values.
        let ok = [1e150, 1e150];
        let out =
            mtp_step_forward(&cfg2(), &f.weights(), &ok, &[9.0, 10.0]).expect("below threshold");
        assert!(out.hidden.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn chain_refuses_bad_inputs() {
        let f = Fixture::hand();
        let w = f.weights();
        let cfg = cfg2();
        let embed = [0.0, 2.0, 2.0, 0.0, 1.0, 1.0];
        let trunk = [2.0, 0.0];
        assert_eq!(
            mtp_draft_chain(&cfg, &embed, 0, &trunk, &[]),
            Err(MtpError::InvalidConfig(
                "draft chain needs at least one step"
            ))
        );
        let mut bad_cfg = cfg;
        bad_cfg.hidden_dim = 0;
        assert!(matches!(
            mtp_draft_chain(&bad_cfg, &embed, 0, &trunk, &[w]),
            Err(MtpError::InvalidConfig(_))
        ));
        assert_eq!(
            mtp_draft_chain(&cfg, &embed[..5], 0, &trunk, &[w]),
            Err(MtpError::ShapeMismatch("embed_table"))
        );
        let nan_embed = [f64::NAN, 2.0, 2.0, 0.0, 1.0, 1.0];
        assert_eq!(
            mtp_draft_chain(&cfg, &nan_embed, 0, &trunk, &[w]),
            Err(MtpError::NonFinite("embed_table"))
        );
        assert_eq!(
            mtp_draft_chain(&cfg, &embed, 3, &trunk, &[w]),
            Err(MtpError::TokenOutOfRange {
                token: 3,
                vocab_size: 3
            })
        );
    }

    #[test]
    fn verify_refuses_bad_inputs() {
        let r = [1.0, 0.0, 0.0];
        let two_rows: [&[f64]; 2] = [&r, &r];
        assert_eq!(
            verify_mtp_greedy(&[], &two_rows, 3),
            Err(MtpError::InvalidConfig(
                "draft must contain at least one token"
            ))
        );
        assert_eq!(
            verify_mtp_greedy(&[0], &two_rows, 0),
            Err(MtpError::InvalidConfig("vocab_size must be > 0"))
        );
        let one_row: [&[f64]; 1] = [&r];
        assert_eq!(
            verify_mtp_greedy(&[0], &one_row, 3),
            Err(MtpError::ShapeMismatch("target_logits rows"))
        );
        let short = [1.0, 0.0];
        let short_row: [&[f64]; 2] = [&r, &short];
        assert_eq!(
            verify_mtp_greedy(&[0], &short_row, 3),
            Err(MtpError::ShapeMismatch("target_logits row"))
        );
        let nan = [f64::NAN, 0.0, 0.0];
        let nan_row: [&[f64]; 2] = [&r, &nan];
        assert_eq!(
            verify_mtp_greedy(&[0], &nan_row, 3),
            Err(MtpError::NonFinite("target_logits"))
        );
        assert_eq!(
            verify_mtp_greedy(&[3], &two_rows, 3),
            Err(MtpError::TokenOutOfRange {
                token: 3,
                vocab_size: 3
            })
        );
    }
}
