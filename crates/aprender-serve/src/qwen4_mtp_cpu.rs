//! MTP config, step checks, and CPU forward step (`logits = lm_head · out_norm(eh_proj ·
//! [enorm(emb) || hnorm(h)])`, f32 buffers with f64 accumulation). The decoder block of the
//! 1-layer MTP head is NOT in this file; it is tracked in ticket 8306, and no spec in this
//! repository defines it.

use thiserror::Error;

/// Errors from the MTP reference. Shape and value problems are reported, never panicked on.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MtpError {
    /// Config value out of range.
    #[error("invalid MTP config: {0}")]
    InvalidConfig(&'static str),
    /// Buffer length does not match the config.
    #[error("MTP shape mismatch: {0}")]
    ShapeMismatch(&'static str),
    /// NaN or infinite element.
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

/// Shape and epsilon of one MTP head.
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
    /// Declared Qwen4-35B-A3B MTP constants; no in-repo spec or config defines them (unverified).
    #[must_use]
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            hidden_dim: 2048,
            vocab_size: 248_320,
            rms_norm_eps: 1e-6,
        }
    }

    /// Refuses zero dimensions and an epsilon that is not finite and strictly positive.
    pub fn validate(&self) -> Result<(), MtpError> {
        if self.hidden_dim == 0 {
            return Err(MtpError::InvalidConfig("hidden_dim must be > 0"));
        }
        if self.vocab_size == 0 {
            return Err(MtpError::InvalidConfig("vocab_size must be > 0"));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(MtpError::InvalidConfig("eps must be finite and > 0"));
        }
        Ok(())
    }
}

/// Weights of one MTP step. Matrices are row-major.
#[derive(Debug, Clone, Copy)]
pub struct MtpStepWeights<'a> {
    /// `[hidden_dim]` RMSNorm scale for the next-token embedding.
    pub enorm_weight: &'a [f64],
    /// `[hidden_dim]` RMSNorm scale for the trunk hidden state.
    pub hnorm_weight: &'a [f64],
    /// `[hidden_dim, 2 * hidden_dim]` projection of `[enorm || hnorm]`.
    pub eh_proj: &'a [f64],
    /// `[hidden_dim]` RMSNorm scale before `lm_head`.
    pub out_norm_weight: &'a [f64],
    /// `[vocab_size, hidden_dim]` unembedding matrix.
    pub lm_head: &'a [f64],
}

fn ensure_len(actual: usize, expected: usize, what: &'static str) -> Result<(), MtpError> {
    (actual == expected)
        .then_some(())
        .ok_or(MtpError::ShapeMismatch(what))
}

fn ensure_finite<T: Copy + Into<f64>>(xs: &[T], what: &'static str) -> Result<(), MtpError> {
    xs.iter()
        .all(|&v| Into::<f64>::into(v).is_finite())
        .then_some(())
        .ok_or(MtpError::NonFinite(what))
}

fn product(a: usize, b: usize) -> Result<usize, MtpError> {
    a.checked_mul(b)
        .ok_or(MtpError::InvalidConfig("shape overflows usize"))
}

/// Checks the config, every buffer length, and every value of one step, in that order.
pub fn validate_step(
    cfg: &MtpConfig,
    w: &MtpStepWeights<'_>,
    token_emb: &[f64],
    prev_hidden: &[f64],
) -> Result<(), MtpError> {
    cfg.validate()?;
    let d = cfg.hidden_dim;
    ensure_len(token_emb.len(), d, "token_emb")?;
    ensure_len(prev_hidden.len(), d, "prev_hidden")?;
    ensure_len(w.enorm_weight.len(), d, "enorm_weight")?;
    ensure_len(w.hnorm_weight.len(), d, "hnorm_weight")?;
    ensure_len(w.out_norm_weight.len(), d, "out_norm_weight")?;
    ensure_len(w.eh_proj.len(), product(d, product(2, d)?)?, "eh_proj")?;
    ensure_len(w.lm_head.len(), product(cfg.vocab_size, d)?, "lm_head")?;
    ensure_finite(token_emb, "token_emb")?;
    ensure_finite(prev_hidden, "prev_hidden")?;
    ensure_finite(w.enorm_weight, "enorm_weight")?;
    ensure_finite(w.hnorm_weight, "hnorm_weight")?;
    ensure_finite(w.out_norm_weight, "out_norm_weight")?;
    ensure_finite(w.eh_proj, "eh_proj")?;
    ensure_finite(w.lm_head, "lm_head")
}

/// Owned f32 weights of one MTP head. Build it with [`MtpWeights::new`], which checks every
/// length against an [`MtpConfig`] and every value for finiteness.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpWeights {
    /// `[hidden_dim]` RMSNorm gain for the next-token embedding.
    enorm_gain: Vec<f32>,
    /// `[hidden_dim]` RMSNorm gain for the trunk hidden state.
    hnorm_gain: Vec<f32>,
    /// `[hidden_dim, 2 * hidden_dim]` row-major projection of `[enorm || hnorm]`.
    eh_proj: Vec<f32>,
    /// `[hidden_dim]` RMSNorm gain before `lm_head`.
    out_norm_gain: Vec<f32>,
    /// `[vocab_size, hidden_dim]` row-major unembedding matrix.
    lm_head: Vec<f32>,
}

impl MtpWeights {
    /// Checks the config, then every buffer length, then every value, and returns the weights.
    ///
    /// # Errors
    /// [`MtpError::InvalidConfig`] for a bad config or an overflowing shape,
    /// [`MtpError::ShapeMismatch`] for the first buffer whose length differs from the config,
    /// and [`MtpError::NonFinite`] for the first buffer holding a NaN or infinite value.
    pub fn new(
        cfg: &MtpConfig,
        enorm_gain: Vec<f32>,
        hnorm_gain: Vec<f32>,
        eh_proj: Vec<f32>,
        out_norm_gain: Vec<f32>,
        lm_head: Vec<f32>,
    ) -> Result<Self, MtpError> {
        cfg.validate()?;
        let d = cfg.hidden_dim;
        // Shape products first, so an overflowing config is refused as such, not as a length mismatch.
        product(d, product(2, d)?)?;
        product(cfg.vocab_size, d)?;
        ensure_len(enorm_gain.len(), d, "enorm_gain")?;
        ensure_len(hnorm_gain.len(), d, "hnorm_gain")?;
        ensure_len(eh_proj.len(), product(d, product(2, d)?)?, "eh_proj")?;
        ensure_len(out_norm_gain.len(), d, "out_norm_gain")?;
        ensure_len(lm_head.len(), product(cfg.vocab_size, d)?, "lm_head")?;
        ensure_finite(&enorm_gain, "enorm_gain")?;
        ensure_finite(&hnorm_gain, "hnorm_gain")?;
        ensure_finite(&eh_proj, "eh_proj")?;
        ensure_finite(&out_norm_gain, "out_norm_gain")?;
        ensure_finite(&lm_head, "lm_head")?;
        Ok(Self {
            enorm_gain,
            hnorm_gain,
            eh_proj,
            out_norm_gain,
            lm_head,
        })
    }

    fn check_shapes(&self, cfg: &MtpConfig) -> Result<(), MtpError> {
        let d = cfg.hidden_dim;
        let eh_len = product(d, product(2, d)?)?;
        let head_len = product(cfg.vocab_size, d)?;
        ensure_len(self.enorm_gain.len(), d, "enorm_gain")?;
        ensure_len(self.hnorm_gain.len(), d, "hnorm_gain")?;
        ensure_len(self.eh_proj.len(), eh_len, "eh_proj")?;
        ensure_len(self.out_norm_gain.len(), d, "out_norm_gain")?;
        ensure_len(self.lm_head.len(), head_len, "lm_head")
    }
}

/// Checked RMSNorm: `y_i = x_i / sqrt(mean(x^2) + eps) * gain_i`. The mean is accumulated in
/// `f64` and each output is rounded to `f32`.
///
/// # Errors
/// [`MtpError::ShapeMismatch`] for an empty `x` or a `gain` whose length differs from `x`,
/// [`MtpError::NonFinite`] for a NaN or infinite `x` or `gain` element, or for an output that
/// overflows `f32` (`rms_norm output`), and [`MtpError::InvalidConfig`] when `eps` is not
/// finite and strictly positive.
pub fn rms_norm(x: &[f32], gain: &[f32], eps: f32) -> Result<Vec<f32>, MtpError> {
    if x.is_empty() {
        return Err(MtpError::ShapeMismatch("rms_norm x is empty"));
    }
    ensure_len(gain.len(), x.len(), "rms_norm gain")?;
    ensure_finite(x, "rms_norm x")?;
    ensure_finite(gain, "rms_norm gain")?;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(MtpError::InvalidConfig(
            "rms_norm eps must be finite and > 0",
        ));
    }
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let inv = 1.0 / (sum_sq / x.len() as f64 + f64::from(eps)).sqrt();
    let out: Vec<f32> = x
        .iter()
        .zip(gain)
        .map(|(&v, &g)| (f64::from(v) * inv * f64::from(g)) as f32)
        .collect();
    ensure_finite(&out, "rms_norm output")?;
    Ok(out)
}

pub(crate) fn eps_as_f32(eps: f64) -> Result<f32, MtpError> {
    let eps_f32 = eps as f32;
    if !eps_f32.is_finite() || eps_f32 <= 0.0 {
        return Err(MtpError::InvalidConfig(
            "rms_norm_eps does not fit in finite positive f32",
        ));
    }
    Ok(eps_f32)
}

fn matvec_f32(matrix: &[f32], x: &[f32], out_name: &'static str) -> Result<Vec<f32>, MtpError> {
    let out: Vec<f32> = matrix
        .chunks_exact(x.len())
        .map(|row| {
            let acc: f64 = row
                .iter()
                .zip(x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            acc as f32
        })
        .collect();
    ensure_finite(&out, out_name)?;
    Ok(out)
}

/// Runs one MTP forward step on CPU: `lm_head · out_norm(eh_proj · [enorm(token_embedding) || hnorm(prev_hidden)])`.
///
/// Buffers stay `f32`; every sum-of-squares and dot product accumulates in `f64` and rounds to
/// `f32` once per output element. `cfg.rms_norm_eps` is converted from `f64` to `f32` at the
/// call boundary and refused if it overflows or underflows `f32`.
///
/// # Errors
/// [`MtpError::InvalidConfig`] for an invalid config, non-`f32`-representable `rms_norm_eps`,
/// or overflowing shape; [`MtpError::ShapeMismatch`] for mismatched `prev_hidden`,
/// `token_embedding`, or `weights` lengths; and [`MtpError::NonFinite`] for non-finite inputs
/// or overflowing intermediate/output buffers (`hidden`, `rms_norm output`, `logits`).
pub fn mtp_step_forward(
    cfg: &MtpConfig,
    weights: &MtpWeights,
    prev_hidden: &[f32],
    token_embedding: &[f32],
) -> Result<Vec<f32>, MtpError> {
    cfg.validate()?;
    let eps = eps_as_f32(cfg.rms_norm_eps)?;
    weights.check_shapes(cfg)?;
    let d = cfg.hidden_dim;
    ensure_len(prev_hidden.len(), d, "prev_hidden")?;
    ensure_len(token_embedding.len(), d, "token_embedding")?;
    ensure_finite(prev_hidden, "prev_hidden")?;
    ensure_finite(token_embedding, "token_embedding")?;
    let mut concat = rms_norm(token_embedding, &weights.enorm_gain, eps)?;
    concat.extend(rms_norm(prev_hidden, &weights.hnorm_gain, eps)?);
    let hidden = matvec_f32(&weights.eh_proj, &concat, "hidden")?;
    let normed = rms_norm(&hidden, &weights.out_norm_gain, eps)?;
    matvec_f32(&weights.lm_head, &normed, "logits")
}

/// Per-row greedy verdict: `accepted` iff draft token matches target argmax (`token`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowVerdict {
    accepted: bool,
    token: usize,
}

/// Outcome of verifying `K` draft tokens against `K + 1` target logit rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpVerifyOutcome {
    /// Draft tokens accepted before the first mismatch; `K` when all match.
    pub accepted_draft_count: usize,
    /// Accepted draft prefix plus the correction (or bonus) token (`accepted_draft_count + 1`).
    pub emitted_tokens: Vec<usize>,
    /// Index of the first draft token that disagreed with the target, if any.
    pub first_mismatch: Option<usize>,
}

/// Index of the first maximal element under `f32::total_cmp`.
/// Tie-breaking rule: lowest token ID wins on exact tie (strict `Greater` only updates `best`).
fn argmax_f32(xs: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if v.total_cmp(&xs[best]) == std::cmp::Ordering::Greater {
            best = i;
        }
    }
    best
}

/// Verifies one draft token against one target row; ties take the lowest token ID.
fn verify_row(draft_token: usize, target_logits: &[f32]) -> Result<RowVerdict, MtpError> {
    if target_logits.is_empty() {
        return Err(MtpError::ShapeMismatch("verify logits are empty"));
    }
    if draft_token >= target_logits.len() {
        let vocab_size = target_logits.len();
        return Err(MtpError::TokenOutOfRange {
            token: draft_token,
            vocab_size,
        });
    }
    ensure_finite(target_logits, "target_logits")?;
    let token = argmax_f32(target_logits);
    Ok(RowVerdict {
        accepted: draft_token == token,
        token,
    })
}

/// Greedy speculative verification of `K` draft tokens against `K + 1` target logit rows.
///
/// Row `i` is the target distribution where `draft_tokens[i]` was proposed; row `K` is the
/// bonus position after all `K` drafts. Tie-breaking rule: `argmax_f32` uses `f32::total_cmp`
/// so the lowest token ID wins on an exact tie.
///
/// # Errors
/// [`MtpError::InvalidConfig`] for an empty draft or zero `vocab_size`,
/// [`MtpError::ShapeMismatch`] for wrong row count (`!= K + 1`) or row length (`!= vocab_size`),
/// [`MtpError::NonFinite`] for non-finite logits, and [`MtpError::TokenOutOfRange`] when a draft
/// token is `>= vocab_size`.
pub fn verify_mtp_draft(
    draft_tokens: &[usize],
    target_logits: &[&[f32]],
    vocab_size: usize,
) -> Result<MtpVerifyOutcome, MtpError> {
    if vocab_size == 0 {
        return Err(MtpError::InvalidConfig("vocab_size must be > 0"));
    }
    if draft_tokens.is_empty() {
        return Err(MtpError::InvalidConfig(
            "draft must contain at least one token",
        ));
    }
    let expected_rows = draft_tokens.len() + 1;
    ensure_len(target_logits.len(), expected_rows, "target_logits rows")?;
    for &row in target_logits {
        ensure_len(row.len(), vocab_size, "target_logits row")?;
        ensure_finite(row, "target_logits")?;
    }
    for &token in draft_tokens {
        if token >= vocab_size {
            return Err(MtpError::TokenOutOfRange { token, vocab_size });
        }
    }
    let mut emitted = Vec::with_capacity(expected_rows);
    let mut first_mismatch = None;
    for (i, (&draft, &row)) in draft_tokens.iter().zip(target_logits).enumerate() {
        let v = verify_row(draft, row)?;
        emitted.push(v.token);
        if !v.accepted {
            first_mismatch = Some(i);
            break;
        }
    }
    if let (None, Some(&bonus)) = (first_mismatch, target_logits.last()) {
        emitted.push(argmax_f32(bonus));
    }
    Ok(MtpVerifyOutcome {
        accepted_draft_count: first_mismatch.unwrap_or(draft_tokens.len()),
        emitted_tokens: emitted,
        first_mismatch,
    })
}

fn validate_prob_dist(
    probs: &[f64],
    name: &'static str,
    vocab_size: usize,
) -> Result<(), MtpError> {
    ensure_len(probs.len(), vocab_size, name)?;
    ensure_finite(probs, name)?;
    if probs.iter().any(|&p| p < 0.0) {
        return Err(MtpError::InvalidConfig(
            "probabilities must be non-negative",
        ));
    }
    let sum: f64 = probs.iter().sum();
    if (sum - 1.0).abs() > 1e-6 {
        return Err(MtpError::InvalidConfig("probabilities must sum to 1.0"));
    }
    Ok(())
}

fn sample_from_probs(probs: &[f64], u: f64) -> usize {
    let mut cdf = 0.0_f64;
    let mut last_nonzero = 0_usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
        }
        cdf += p;
        if u < cdf {
            return i;
        }
    }
    last_nonzero
}

fn validate_sampling_inputs(
    draft_tokens: &[u32],
    q_probs: &[&[f64]],
    p_probs: &[&[f64]],
    uniforms: &[f64],
) -> Result<(), MtpError> {
    if draft_tokens.is_empty() {
        return Err(MtpError::InvalidConfig(
            "draft must contain at least one token",
        ));
    }
    let k = draft_tokens.len();
    ensure_len(q_probs.len(), k, "q_probs rows")?;
    ensure_len(p_probs.len(), k + 1, "p_probs rows")?;
    ensure_len(uniforms.len(), k + 1, "uniforms")?;
    let vocab_size = p_probs[0].len();
    if vocab_size == 0 {
        return Err(MtpError::InvalidConfig("vocab_size must be > 0"));
    }
    for &row in q_probs {
        validate_prob_dist(row, "q_probs", vocab_size)?;
    }
    for &row in p_probs {
        validate_prob_dist(row, "p_probs", vocab_size)?;
    }
    for &token in draft_tokens {
        let tok = token as usize;
        if tok >= vocab_size {
            return Err(MtpError::TokenOutOfRange {
                token: tok,
                vocab_size,
            });
        }
    }
    ensure_finite(uniforms, "uniforms")?;
    if uniforms.iter().any(|&u| !(0.0..1.0).contains(&u)) {
        return Err(MtpError::InvalidConfig("uniforms must be in [0.0, 1.0)"));
    }
    Ok(())
}

fn sample_residual(p_row: &[f64], q_row: &[f64], u: f64) -> usize {
    let mut residual: Vec<f64> = p_row
        .iter()
        .zip(q_row)
        .map(|(&p, &q)| (p - q).max(0.0))
        .collect();
    let r_sum: f64 = residual.iter().sum();
    if r_sum > 0.0 {
        for r in &mut residual {
            *r /= r_sum;
        }
        sample_from_probs(&residual, u)
    } else {
        sample_from_probs(p_row, u)
    }
}

/// Speculative sampling verification (Leviathan et al. / Chen et al.) of `K` draft tokens
/// against `K` draft distributions `q_probs`, `K + 1` target distributions `p_probs`, and
/// `K + 1` uniform random values `uniforms` in `[0.0, 1.0)`.
///
/// # Errors
/// [`MtpError::InvalidConfig`] for an empty draft, zero `vocab_size`, negative or unnormalized
/// probabilities, or uniforms outside `[0.0, 1.0)`; [`MtpError::ShapeMismatch`] for mismatched
/// lengths; [`MtpError::NonFinite`] for non-finite probabilities or uniforms; and
/// [`MtpError::TokenOutOfRange`] when a draft token is `>= vocab_size`.
pub fn verify_mtp_draft_sampling(
    draft_tokens: &[u32],
    q_probs: &[&[f64]],
    p_probs: &[&[f64]],
    uniforms: &[f64],
) -> Result<MtpVerifyOutcome, MtpError> {
    validate_sampling_inputs(draft_tokens, q_probs, p_probs, uniforms)?;
    let k = draft_tokens.len();
    let mut emitted = Vec::with_capacity(k + 1);
    for (i, &token) in draft_tokens.iter().enumerate() {
        let x = token as usize;
        let (p_x, q_x) = (p_probs[i][x], q_probs[i][x]);
        let accept_prob = if q_x == 0.0 {
            f64::from(u8::from(p_x > 0.0))
        } else {
            (p_x / q_x).min(1.0)
        };
        if uniforms[i] < accept_prob {
            emitted.push(x);
        } else {
            emitted.push(sample_residual(p_probs[i], q_probs[i], uniforms[k]));
            return Ok(MtpVerifyOutcome {
                accepted_draft_count: i,
                emitted_tokens: emitted,
                first_mismatch: Some(i),
            });
        }
    }
    emitted.push(sample_from_probs(p_probs[k], uniforms[k]));
    Ok(MtpVerifyOutcome {
        accepted_draft_count: k,
        emitted_tokens: emitted,
        first_mismatch: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    type Bufs = [(&'static str, Vec<f64>); 5];

    fn cfg(h: usize, v: usize, eps: f64) -> MtpConfig {
        MtpConfig {
            hidden_dim: h,
            vocab_size: v,
            rms_norm_eps: eps,
        }
    }

    fn bufs() -> Bufs {
        [
            ("enorm_weight", vec![1.0; 2]),
            ("hnorm_weight", vec![1.0; 2]),
            ("eh_proj", vec![1.0; 8]),
            ("out_norm_weight", vec![1.0; 2]),
            ("lm_head", vec![1.0; 6]),
        ]
    }

    fn check(c: &MtpConfig, b: &Bufs, emb: &[f64], h: &[f64]) -> Result<(), MtpError> {
        let w = MtpStepWeights {
            enorm_weight: &b[0].1,
            hnorm_weight: &b[1].1,
            eh_proj: &b[2].1,
            out_norm_weight: &b[3].1,
            lm_head: &b[4].1,
        };
        validate_step(c, &w, emb, h)
    }

    #[test]
    fn config_validate_refuses_each_bad_value() {
        let hidden = MtpError::InvalidConfig("hidden_dim must be > 0");
        let vocab = MtpError::InvalidConfig("vocab_size must be > 0");
        assert!(cfg(2, 3, 1e-6).validate().is_ok());
        assert_eq!(cfg(0, 3, 1e-6).validate(), Err(hidden));
        assert_eq!(cfg(2, 0, 1e-6).validate(), Err(vocab));
        for eps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                cfg(2, 3, eps).validate(),
                Err(MtpError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn config_qwen4_35b_a3b_pins_declared_constants() {
        // Pins the declared values against accidental edits. It is not a spec check: no in-repo
        // spec or config defines them.
        let c = MtpConfig::qwen4_35b_a3b();
        assert_eq!((c.hidden_dim, c.vocab_size), (2048, 248_320));
        assert_eq!(c.rms_norm_eps, 1e-6);
        assert_eq!(c.validate(), Ok(()));
    }

    #[test]
    fn validate_step_accepts_and_refuses_bad_config_and_overflow() {
        let (b, good) = (bufs(), [1.0, 2.0]);
        assert_eq!(check(&cfg(2, 3, 1e-6), &b, &good, &good), Ok(()));
        let bad = MtpError::InvalidConfig("eps must be finite and > 0");
        assert_eq!(check(&cfg(2, 3, 0.0), &b, &[], &[]), Err(bad));
        let overflow = MtpError::InvalidConfig("shape overflows usize");
        assert_eq!(
            check(&cfg(2, usize::MAX, 1e-6), &b, &good, &good),
            Err(overflow)
        );
    }

    #[test]
    fn validate_step_refuses_every_wrong_length() {
        let (c, good) = (cfg(2, 3, 1e-6), [1.0, 2.0]);
        let emb = MtpError::ShapeMismatch("token_emb");
        assert_eq!(check(&c, &bufs(), &[1.0], &good), Err(emb));
        let hid = MtpError::ShapeMismatch("prev_hidden");
        assert_eq!(check(&c, &bufs(), &good, &[1.0]), Err(hid));
        for i in 0..5 {
            let mut b = bufs();
            let what = b[i].0;
            b[i].1.pop();
            assert_eq!(
                check(&c, &b, &good, &good),
                Err(MtpError::ShapeMismatch(what))
            );
        }
    }

    #[test]
    fn validate_step_refuses_every_non_finite_element() {
        let (c, good) = (cfg(2, 3, 1e-6), [1.0, 2.0]);
        let emb = MtpError::NonFinite("token_emb");
        assert_eq!(check(&c, &bufs(), &[f64::INFINITY, 0.0], &good), Err(emb));
        let hid = MtpError::NonFinite("prev_hidden");
        assert_eq!(check(&c, &bufs(), &good, &[f64::NAN, 0.0]), Err(hid));
        for i in 0..5 {
            let mut b = bufs();
            let what = b[i].0;
            b[i].1[0] = f64::NAN;
            assert_eq!(check(&c, &b, &good, &good), Err(MtpError::NonFinite(what)));
        }
    }

    const GAIN_NAMES: [&str; 5] = [
        "enorm_gain",
        "hnorm_gain",
        "eh_proj",
        "out_norm_gain",
        "lm_head",
    ];

    fn gain_bufs() -> [Vec<f32>; 5] {
        [
            vec![1.0; 2],
            vec![1.0; 2],
            vec![1.0; 8],
            vec![1.0; 2],
            vec![1.0; 6],
        ]
    }

    fn build(c: &MtpConfig, b: [Vec<f32>; 5]) -> Result<MtpWeights, MtpError> {
        let [e, h, p, o, l] = b;
        MtpWeights::new(c, e, h, p, o, l)
    }

    #[test]
    fn mtp_weights_accepts_tiny_config_and_refuses_bad_shapes() {
        let c = cfg(2, 3, 1e-6);
        let w = build(&c, gain_bufs()).expect("d=2, vocab=3 is valid");
        assert_eq!(
            (w.enorm_gain.len(), w.eh_proj.len(), w.lm_head.len()),
            (2, 8, 6)
        );
        assert_eq!(
            build(&cfg(0, 3, 1e-6), gain_bufs()),
            Err(MtpError::InvalidConfig("hidden_dim must be > 0"))
        );
        for i in 0..5 {
            let mut b = gain_bufs();
            b[i].pop();
            assert_eq!(build(&c, b), Err(MtpError::ShapeMismatch(GAIN_NAMES[i])));
        }
    }

    #[test]
    fn mtp_weights_refuses_bad_config_and_overflowing_shape() {
        let bad_vocab = MtpError::InvalidConfig("vocab_size must be > 0");
        assert_eq!(build(&cfg(2, 0, 1e-6), gain_bufs()), Err(bad_vocab));
        let bad_eps = MtpError::InvalidConfig("eps must be finite and > 0");
        assert_eq!(build(&cfg(2, 3, f64::NAN), gain_bufs()), Err(bad_eps));
        let overflow = MtpError::InvalidConfig("shape overflows usize");
        assert_eq!(
            build(&cfg(usize::MAX, 3, 1e-6), gain_bufs()),
            Err(overflow.clone())
        );
        assert_eq!(build(&cfg(2, usize::MAX, 1e-6), gain_bufs()), Err(overflow));
    }

    #[test]
    fn mtp_weights_refuses_every_non_finite_value() {
        let c = cfg(2, 3, 1e-6);
        for i in 0..5 {
            let mut b = gain_bufs();
            b[i][0] = f32::NAN;
            assert_eq!(build(&c, b), Err(MtpError::NonFinite(GAIN_NAMES[i])));
            let mut b = gain_bufs();
            b[i][1] = f32::NEG_INFINITY;
            assert_eq!(build(&c, b), Err(MtpError::NonFinite(GAIN_NAMES[i])));
        }
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "got {g}, want {w}");
        }
    }

    #[test]
    fn rms_norm_known_values() {
        // x=[3,4]: mean(x^2) = (9+16)/2 = 12.5, rms = sqrt(12.5) = 3.5355339,
        // y = [3/3.5355339, 4/3.5355339] = [0.8485281, 1.1313708].
        let y = rms_norm(&[3.0, 4.0], &[1.0, 1.0], 1e-12).expect("valid input");
        assert_close(&y, &[0.848_528_1, 1.131_370_8]);
        // x=[1,2,2]: mean(x^2) = (1+4+4)/3 = 3, rms = sqrt(3) = 1.7320508,
        // y = [1/1.7320508, 2/1.7320508, 2/1.7320508] = [0.5773503, 1.1547005, 1.1547005].
        let y = rms_norm(&[1.0, 2.0, 2.0], &[1.0; 3], 1e-12).expect("valid input");
        assert_close(&y, &[0.577_350_3, 1.154_700_5, 1.154_700_5]);
    }

    #[test]
    fn rms_norm_applies_gain() {
        // Same x as above, gain [2, 0.5]: [0.8485281*2, 1.1313708*0.5] = [1.6970563, 0.5656854].
        let y = rms_norm(&[3.0, 4.0], &[2.0, 0.5], 1e-12).expect("valid input");
        assert_close(&y, &[1.697_056_3, 0.565_685_4]);
    }

    #[test]
    fn rms_norm_eps_changes_the_result() {
        // mean(x^2) = 12.5 and eps = 3.5, so rms = sqrt(16) = 4 and y = [3/4, 4/4].
        // Dropping eps from the denominator would give [0.8485, 1.1314] instead.
        let y = rms_norm(&[3.0, 4.0], &[1.0, 1.0], 3.5).expect("valid input");
        assert_close(&y, &[0.75, 1.0]);
    }

    #[test]
    fn rms_norm_zero_input_is_zero_not_nan() {
        // All-zero x: mean(x^2) = 0, so only eps keeps the denominator non-zero.
        let y = rms_norm(&[0.0, 0.0, 0.0], &[1.0, 2.0, 3.0], 1e-6).expect("valid input");
        assert_eq!(y, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn rms_norm_refuses_an_output_that_overflows_f32() {
        // rms = sqrt(0.5 + 1e-6), so y0 = sqrt(2) * f32::MAX, finite in f64 but inf as f32.
        let got = rms_norm(&[1.0, 0.0], &[f32::MAX, 1.0], 1e-6);
        assert_eq!(got, Err(MtpError::NonFinite("rms_norm output")));
    }

    #[test]
    fn rms_norm_refuses_each_bad_input() {
        let (x, g) = ([3.0_f32, 4.0], [1.0_f32, 1.0]);
        let empty = MtpError::ShapeMismatch("rms_norm x is empty");
        assert_eq!(rms_norm(&[], &[], 1e-6), Err(empty));
        let short = MtpError::ShapeMismatch("rms_norm gain");
        assert_eq!(rms_norm(&x, &[1.0], 1e-6), Err(short));
        let nan_x = MtpError::NonFinite("rms_norm x");
        assert_eq!(rms_norm(&[f32::NAN, 4.0], &g, 1e-6), Err(nan_x));
        let inf_gain = MtpError::NonFinite("rms_norm gain");
        assert_eq!(rms_norm(&x, &[f32::INFINITY, 1.0], 1e-6), Err(inf_gain));
        let bad_eps = MtpError::InvalidConfig("rms_norm eps must be finite and > 0");
        for eps in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(rms_norm(&x, &g, eps), Err(bad_eps.clone()));
        }
    }

    fn hand_step_fixture() -> (MtpConfig, MtpWeights) {
        let c = cfg(2, 3, 9.5);
        let b = [
            vec![2.0, 4.0],
            vec![10.0, 2.0],
            vec![-1.0, 2.0, 1.0, -2.0, 5.0, -5.0, 3.0, -4.0],
            vec![0.5, 2.0],
            vec![1.0, 2.0, -1.0, 0.5, 0.25, 3.0],
        ];
        (c, build(&c, b).expect("hand fixture is valid"))
    }

    /// Hand-computed forward step (`d = 2, vocab = 3, eps = 9.5`):
    /// - `token_embedding = [2, 3]`: `mean = 6.5`, `rms = sqrt(6.5+9.5) = 4`, `enorm = [1, 3]`.
    /// - `prev_hidden = [9, 10]`: `mean = 90.5`, `rms = sqrt(90.5+9.5) = 10`, `hnorm = [9, 2]`.
    /// - `concat = [1, 3, 9, 2]`; `eh_proj` rows `[-1, 2, 1, -2]`, `[5, -5, 3, -4]`:
    ///   `hidden = [-1 + 6 + 9 - 4, 5 - 15 + 27 - 8] = [10, 9]`.
    /// - `out_norm([10, 9])`: `rms = sqrt(90.5+9.5) = 10`, `normed = [10/10*0.5, 9/10*2] = [0.5, 1.8]`.
    /// - `lm_head` rows `[1, 2]`, `[-1, 0.5]`, `[0.25, 3]`:
    ///   `logits = [0.5+3.6, -0.5+0.9, 0.125+5.4] = [4.1, 0.4, 5.525]`.
    #[test]
    fn mtp_step_forward_matches_hand_computed_values() {
        let (c, w) = hand_step_fixture();
        let logits = mtp_step_forward(&c, &w, &[9.0, 10.0], &[2.0, 3.0]).expect("valid step");
        assert_close(&logits, &[4.1, 0.4, 5.525]);
        let alt = mtp_step_forward(&c, &w, &[10.0, 9.0], &[2.0, 3.0]).expect("alt hidden");
        assert_ne!(logits, alt);
    }

    #[test]
    fn mtp_step_forward_accumulates_dot_products_in_f64() {
        // [3, 4] with eps=12.5 -> rms=5; gain=[5/3, 5/4] -> enorm=hnorm=[1, 1], concat=[1, 1, 1, 1].
        // Row [1, 1e8, -1e8, 0] cancels 1.0 in f32 left-to-right sum but preserves 1.0 in f64.
        let c = cfg(2, 3, 12.5);
        let gain = vec![5.0 / 3.0, 5.0 / 4.0];
        let mut b = gain_bufs();
        b[0] = gain.clone();
        b[1] = gain;
        b[2] = vec![1.0, 1e8, -1e8, 0.0, 0.0, 0.0, 0.0, 0.0];
        b[4] = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let w = build(&c, b).expect("valid f64-accum weights");
        let logits = mtp_step_forward(&c, &w, &[3.0, 4.0], &[3.0, 4.0]).expect("f64 accum");
        assert_close(&logits, &[(1.0_f64 / 13.0_f64.sqrt()) as f32, 0.0, 0.0]);
    }

    #[test]
    fn mtp_step_forward_refuses_bad_shapes_and_non_finite_inputs() {
        let (c, w) = hand_step_fixture();
        assert_eq!(
            mtp_step_forward(&c, &w, &[9.0], &[2.0, 3.0]),
            Err(MtpError::ShapeMismatch("prev_hidden"))
        );
        assert_eq!(
            mtp_step_forward(&c, &w, &[9.0, 10.0], &[2.0, 3.0, 4.0]),
            Err(MtpError::ShapeMismatch("token_embedding"))
        );
        for bad in [f32::NAN, f32::INFINITY] {
            assert_eq!(
                mtp_step_forward(&c, &w, &[bad, 10.0], &[2.0, 3.0]),
                Err(MtpError::NonFinite("prev_hidden"))
            );
            assert_eq!(
                mtp_step_forward(&c, &w, &[9.0, 10.0], &[2.0, bad]),
                Err(MtpError::NonFinite("token_embedding"))
            );
        }
    }

    #[test]
    fn mtp_step_forward_refuses_bad_config_weights_and_overflow() {
        let (c, w) = hand_step_fixture();
        let non_f32 = "rms_norm_eps does not fit in finite positive f32";
        for (bad_cfg, msg) in [
            (cfg(0, 3, 9.5), "hidden_dim must be > 0"),
            (cfg(2, 0, 9.5), "vocab_size must be > 0"),
            (cfg(2, 3, 0.0), "eps must be finite and > 0"),
            (cfg(2, 3, 1e40), non_f32),
            (cfg(2, 3, 1e-50), non_f32),
        ] {
            assert_eq!(
                mtp_step_forward(&bad_cfg, &w, &[9.0, 10.0], &[2.0, 3.0]),
                Err(MtpError::InvalidConfig(msg))
            );
        }
        let mut v4 = gain_bufs();
        v4[4] = vec![1.0; 8];
        let w_v4 = build(&cfg(2, 4, 9.5), v4).expect("vocab=4");
        assert_eq!(
            mtp_step_forward(&c, &w_v4, &[9.0, 10.0], &[2.0, 3.0]),
            Err(MtpError::ShapeMismatch("lm_head"))
        );
        for (idx, val, name) in [
            (2, f32::MAX, "hidden"),
            (3, f32::MAX, "rms_norm output"),
            (4, f32::MAX, "logits"),
        ] {
            let mut b = gain_bufs();
            b[idx] = vec![val; b[idx].len()];
            if idx == 3 {
                b[2] = vec![10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            }
            let w_bad = build(&c, b).expect("finite");
            assert_eq!(
                mtp_step_forward(&c, &w_bad, &[9.0, 10.0], &[2.0, 3.0]),
                Err(MtpError::NonFinite(name))
            );
        }
    }

    fn oor(token: usize, vocab_size: usize) -> MtpError {
        MtpError::TokenOutOfRange { token, vocab_size }
    }

    #[test]
    fn verify_row_accept_reject_tie_and_refusals() {
        let check = |d, r: &[f32]| verify_row(d, r).map(|v| (v.accepted, v.token));
        let (sm, nf) = (MtpError::ShapeMismatch, MtpError::NonFinite);
        assert_eq!(check(1, &[-3.0, 0.5, 0.25]), Ok((true, 1)));
        assert_eq!(check(1, &[4.0, 0.5, 0.25]), Ok((false, 0)));
        // Tie rule: lowest token ID wins under total_cmp (+0.0 > -0.0, equal ties keep lowest).
        assert_eq!(check(0, &[0.5, 0.5, -2.0]), Ok((true, 0)));
        assert_eq!(check(0, &[0.0, 2.0, 2.0]), Ok((false, 1)));
        assert_eq!(check(1, &[-0.0, 0.0]), Ok((true, 1)));
        assert_eq!(check(0, &[]), Err(sm("verify logits are empty")));
        assert_eq!(check(2, &[1.0, 2.0]), Err(oor(2, 2)));
        assert_eq!(check(0, &[f32::INFINITY, 0.0]), Err(nf("target_logits")));
    }

    #[test]
    fn verify_mtp_draft_all_accept_early_mismatch_and_ties() {
        let [r0, r1, r2]: [&[f32]; 3] = [&[5.0, 0.0, 0.0], &[0.0, 5.0, 0.0], &[0.0, 1.0, 5.0]];
        let all = verify_mtp_draft(&[0, 1], &[r0, r1, r2], 3).expect("all accept");
        assert_eq!((all.accepted_draft_count, all.first_mismatch), (2, None));
        assert_eq!(all.emitted_tokens, [0, 1, 2]);
        let miss = verify_mtp_draft(&[0, 2, 1], &[r0, r1, &[0.0, 0.0, 5.0], r0], 3).expect("miss");
        assert_eq!(miss.accepted_draft_count, 1);
        assert_eq!(miss.first_mismatch, Some(1));
        assert_eq!(miss.emitted_tokens, [0, 1]);
        let tie: [&[f32]; 2] = [&[1.0, 1.0, 0.0], &[0.0, 2.0, 2.0]];
        let tie_out = verify_mtp_draft(&[0], &tie, 3).expect("tie");
        assert_eq!(tie_out.emitted_tokens, [0, 1]);
    }

    #[test]
    fn verify_mtp_draft_refuses_every_invalid_input() {
        let (r, v) = (&[1.0_f32, 0.0, 0.0] as &[f32], verify_mtp_draft);
        let (ic, sm) = (MtpError::InvalidConfig, MtpError::ShapeMismatch);
        assert_eq!(v(&[0], &[r, r], 0), Err(ic("vocab_size must be > 0")));
        assert_eq!(
            v(&[], &[r], 3),
            Err(ic("draft must contain at least one token"))
        );
        assert_eq!(v(&[0], &[r], 3), Err(sm("target_logits rows")));
        assert_eq!(v(&[0], &[r, &[]], 3), Err(sm("target_logits row")));
        assert_eq!(v(&[0], &[r, &[1.0, 0.0]], 3), Err(sm("target_logits row")));
        let nf = MtpError::NonFinite("target_logits");
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(v(&[0], &[r, &[bad, 0.0, 0.0]], 3), Err(nf.clone()));
        }
        assert_eq!(v(&[3], &[r, r], 3), Err(oor(3, 3)));
    }

    fn lm_logits(seq: &[usize]) -> Vec<f32> {
        let next = (seq.last().copied().unwrap_or(0) * 7 + seq.len() * 3 + 1) % 5;
        (0..5_usize).map(|v| -(v.abs_diff(next) as f32)).collect()
    }

    fn run_spec(miss: Option<usize>) -> (Vec<usize>, Vec<usize>) {
        let (mut seq, mut counts) = (vec![1], Vec::new());
        while seq.len() < 13 {
            let (mut draft, mut ctx) = (Vec::with_capacity(3), seq.clone());
            for _ in 0..3 {
                let t = argmax_f32(&lm_logits(&ctx));
                ctx.push(t);
                draft.push(t);
            }
            if let Some(i) = miss {
                draft[i] = (draft[i] + 1) % 5;
            }
            let rows: Vec<_> = (0..=3)
                .map(|i| lm_logits(&[&seq[..], &draft[..i]].concat()))
                .collect();
            let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
            let out = verify_mtp_draft(&draft, &refs, 5).expect("verify");
            counts.push(out.accepted_draft_count);
            seq.extend(out.emitted_tokens.into_iter().take(13 - seq.len()));
        }
        (seq, counts)
    }

    #[test]
    fn verify_mtp_draft_matches_sequential_greedy_falsifiers() {
        let mut seq = vec![1];
        while seq.len() < 13 {
            seq.push(argmax_f32(&lm_logits(&seq)));
        }
        for (miss, want) in [(None, 3), (Some(1), 1), (Some(0), 0)] {
            let (got, counts) = run_spec(miss);
            assert_eq!(got, seq);
            assert!(counts.iter().all(|&c| c == want), "rounds: {counts:?}");
        }
    }
}
