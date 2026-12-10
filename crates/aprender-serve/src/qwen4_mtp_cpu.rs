//! MTP config, step checks, the one-step scaffold `logits = lm_head · out_norm(eh_proj ·
//! [enorm(emb) || hnorm(h)])` (f64 CPU) and a greedy verifier. The decoder block of the 1-layer
//! MTP head (attention and MLP, between `eh_proj` and `out_norm`) is NOT in this file; it is
//! tracked in ticket 8306, and no spec in this repository defines it. A refused call returns
//! `Err`, never a partial result.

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

fn check_token(token: usize, vocab_size: usize) -> Result<(), MtpError> {
    (token < vocab_size)
        .then_some(())
        .ok_or(MtpError::TokenOutOfRange { token, vocab_size })
}

/// `x / sqrt(mean(x^2) + eps) * weight` in `f64`. Callers guarantee equal, non-zero lengths
/// and finite values. `x` is scaled by its largest magnitude before squaring and the
/// denominator is taken with `hypot`, so no intermediate overflows for any finite `x`.
fn rms_norm_f64(x: &[f64], weight: &[f64], eps: f64) -> Vec<f64> {
    let m = x.iter().fold(f64::MIN_POSITIVE, |a, v| a.max(v.abs()));
    let mean = x.iter().map(|v| (v / m) * (v / m)).sum::<f64>() / x.len() as f64;
    let denom = (m * mean.sqrt()).hypot(eps.sqrt());
    x.iter().zip(weight).map(|(v, g)| v / denom * g).collect()
}

/// One output per row of `m` (row-major, rows of `x.len()`).
fn matvec(m: &[f64], x: &[f64]) -> Vec<f64> {
    m.chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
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

/// Runs one MTP step: `eh_proj · [enorm(token_emb) || hnorm(prev_hidden)]`, then `out_norm`
/// and `lm_head`. The decoder block of the 1-layer MTP head (attention and MLP, between
/// `eh_proj` and `out_norm`) is NOT implemented here; it is tracked in ticket 8306.
///
/// # Errors
/// [`MtpError::InvalidConfig`], [`MtpError::ShapeMismatch`] and [`MtpError::NonFinite`] from
/// [`validate_step`]; [`MtpError::NonFinite`] when `hidden` or `logits` overflow.
pub fn mtp_step_forward(
    cfg: &MtpConfig,
    w: &MtpStepWeights<'_>,
    token_emb: &[f64],
    prev_hidden: &[f64],
) -> Result<MtpStepOutput, MtpError> {
    validate_step(cfg, w, token_emb, prev_hidden)?;
    let eps = cfg.rms_norm_eps;
    let mut concat = rms_norm_f64(token_emb, w.enorm_weight, eps);
    concat.extend(rms_norm_f64(prev_hidden, w.hnorm_weight, eps));
    let hidden = matvec(w.eh_proj, &concat);
    ensure_finite(&hidden, "hidden")?;
    let normed = rms_norm_f64(&hidden, w.out_norm_weight, eps);
    let logits = matvec(w.lm_head, &normed);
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
/// The config, `embed_table` and anchor are checked up front; each step's weights and
/// inputs when that step runs.
///
/// # Errors
/// [`MtpError::InvalidConfig`] when `weights` is empty, the config is bad or the table shape
/// overflows, [`MtpError::ShapeMismatch`] / [`MtpError::NonFinite`] for a bad `embed_table`
/// or step, and [`MtpError::TokenOutOfRange`] when `anchor_token >= vocab_size`.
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
    let d = cfg.hidden_dim;
    let table_len = product(cfg.vocab_size, d)?;
    ensure_len(embed_table.len(), table_len, "embed_table")?;
    ensure_finite(embed_table, "embed_table")?;
    check_token(anchor_token, cfg.vocab_size)?;
    let (mut token, mut hidden) = (anchor_token, trunk_hidden.to_vec());
    let mut steps = Vec::with_capacity(weights.len());
    for w in weights {
        // In range: the table is `vocab_size * d` long and every token is `< vocab_size`.
        let emb = &embed_table[token * d..(token + 1) * d];
        let out = mtp_step_forward(cfg, w, emb, &hidden)?;
        token = out.predicted_token;
        hidden.clone_from(&out.hidden);
        steps.push(out);
    }
    Ok(steps)
}

/// Verifies `K` draft tokens against the target's greedy argmax, in one pass.
///
/// `target_logits` has `K + 1` rows: row `i` is the target's distribution at the position
/// where draft token `i` was proposed, and row `K` is the bonus position after all drafts.
/// The output is exactly the token sequence greedy target decoding would produce.
///
/// # Errors
/// [`MtpError::InvalidConfig`] for an empty draft or zero vocabulary,
/// [`MtpError::ShapeMismatch`] when the row count or a row length is not `K + 1` / `vocab_size`,
/// [`MtpError::NonFinite`] for a NaN or infinite logit, and
/// [`MtpError::TokenOutOfRange`] for a draft token `>= vocab_size`.
pub fn verify_mtp_greedy(
    draft_tokens: &[usize],
    target_logits: &[&[f64]],
    vocab_size: usize,
) -> Result<VerifyOutcome, MtpError> {
    if vocab_size == 0 {
        return Err(MtpError::InvalidConfig("vocab_size must be > 0"));
    }
    if draft_tokens.is_empty() {
        return Err(MtpError::InvalidConfig(
            "draft must contain at least one token",
        ));
    }
    let rows = draft_tokens.len() + 1;
    ensure_len(target_logits.len(), rows, "target_logits rows")?;
    for row in target_logits {
        ensure_len(row.len(), vocab_size, "target_logits row")?;
        ensure_finite(row, "target_logits")?;
    }
    for &token in draft_tokens {
        check_token(token, vocab_size)?;
    }
    let targets: Vec<usize> = target_logits.iter().map(|row| argmax(row)).collect();
    let accepted = draft_tokens
        .iter()
        .zip(&targets)
        .take_while(|(d, t)| d == t)
        .count();
    let mut emitted_tokens = draft_tokens[..accepted].to_vec();
    emitted_tokens.push(targets[accepted]);
    Ok(VerifyOutcome {
        accepted_draft_count: accepted,
        emitted_tokens,
        first_mismatch: (accepted < draft_tokens.len()).then_some(accepted),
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
}

/// Forward, chain and verifier tests (#8308).
#[cfg(test)]
mod step_tests {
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
    fn rms_norm_f64_matches_hand_value() {
        // mean(x^2) = 2, sqrt(2 + 0.25) = 1.5, so x / 1.5 * w.
        let out = rms_norm_f64(&[0.0, 2.0], &[1.0, 1.0], 0.25);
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
    fn step_refuses_bad_config_before_touching_data() {
        let f = Fixture::hand();
        let mut cfg = cfg2();
        cfg.rms_norm_eps = 0.0;
        let err = mtp_step_forward(&cfg, &f.weights(), &[0.0, 2.0], &[2.0, 0.0]);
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

    /// Finite inputs whose squares overflow f64 but whose RMS is representable. The norm must
    /// return the true normalised values, not refuse them and not return zeros.
    /// `[4e200, 3e200]`: rms = 1e200 * sqrt((16 + 9)/2) = 1e200 * sqrt(12.5); eps = 9.5 is
    /// negligible, so y = [4, 3] / sqrt(12.5) = [1.1313708498984762, 0.848528137423857].
    /// `[1e154, 1e154]`: the square sum (2e308) overflows, the mean (1e308) does not; y = [1, 1].
    #[test]
    fn rms_norm_f64_normalises_inputs_whose_squares_overflow() {
        let r = 12.5_f64.sqrt();
        let y = rms_norm_f64(&[4e200, 3e200], &[1.0, 1.0], 9.5);
        assert_close(&y, &[4.0 / r, 3.0 / r]);
        assert_close(
            &rms_norm_f64(&[1e154, 1e154], &[1.0, 1.0], 9.5),
            &[1.0, 1.0],
        );
        // All-zero x: only eps keeps the denominator non-zero, so the output is zero, not NaN.
        assert_close(&rms_norm_f64(&[0.0, 0.0], &[1.0, 1.0], 9.5), &[0.0, 0.0]);
    }

    /// `out_norm` on a huge finite `hidden`: `eh_proj` is the hand fixture times 1e200, so
    /// `hidden = [10e200, 9e200]` (see the single-step hand computation). eps is negligible,
    /// s = sqrt((100 + 81)/2) = sqrt(90.5); normed = [10/s * 0.5, 9/s * 2] = [5/s, 18/s];
    /// logits = [5/s + 36/s, -5/s + 9/s, 1.25/s + 54/s] = [41/s, 4/s, 55.25/s].
    #[test]
    fn step_normalises_a_huge_finite_hidden_through_out_norm() {
        let mut f = Fixture::hand();
        f.eh.iter_mut().for_each(|v| *v *= 1e200);
        let out = mtp_step_forward(&cfg2(), &f.weights(), &[2.0, 3.0], &[9.0, 10.0])
            .expect("huge but finite hidden");
        assert_close(
            &[out.hidden[0] / 1e200, out.hidden[1] / 1e200],
            &[10.0, 9.0],
        );
        let s = 90.5_f64.sqrt();
        assert_close(&out.logits, &[41.0 / s, 4.0 / s, 55.25 / s]);
        assert_eq!(out.predicted_token, 2);
    }

    /// Finite `lm_head` rows of 1e308 with normed = [0.5, 1.8]: logit 0 is
    /// 1e308 * 0.5 + 1e308 * 1.8, which overflows, so the step refuses with `logits`.
    #[test]
    fn step_refuses_overflowing_logits() {
        let mut f = Fixture::hand();
        f.head = vec![1e308; 6];
        let err = mtp_step_forward(&cfg2(), &f.weights(), &[2.0, 3.0], &[9.0, 10.0]);
        assert_eq!(err, Err(MtpError::NonFinite("logits")));
    }

    #[test]
    fn step_refuses_overflowing_lm_head_shape() {
        let f = Fixture::hand();
        let mut cfg = cfg2();
        cfg.vocab_size = usize::MAX;
        let err = mtp_step_forward(&cfg, &f.weights(), &[2.0, 3.0], &[9.0, 10.0]);
        assert_eq!(err, Err(MtpError::InvalidConfig("shape overflows usize")));
    }

    #[test]
    fn chain_refuses_overflowing_embed_table_shape() {
        let f = Fixture::hand();
        let mut cfg = cfg2();
        cfg.vocab_size = usize::MAX;
        let embed = [2.0, 3.0, 1.0, 1.0, 9.0, 10.0];
        let err = mtp_draft_chain(&cfg, &embed, 0, &[9.0, 10.0], &[f.weights()]);
        assert_eq!(err, Err(MtpError::InvalidConfig("shape overflows usize")));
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
