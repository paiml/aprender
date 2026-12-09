//! MTP config and step checks (f64 CPU). Forward pass and decoder block are not in this file; tracked in ticket 8306.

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
    pub enorm_gain: Vec<f32>,
    /// `[hidden_dim]` RMSNorm gain for the trunk hidden state.
    pub hnorm_gain: Vec<f32>,
    /// `[hidden_dim, 2 * hidden_dim]` row-major projection of `[enorm || hnorm]`.
    pub eh_proj: Vec<f32>,
    /// `[hidden_dim]` RMSNorm gain before `lm_head`.
    pub out_norm_gain: Vec<f32>,
    /// `[vocab_size, hidden_dim]` row-major unembedding matrix.
    pub lm_head: Vec<f32>,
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
/// [`MtpError::NonFinite`] for a NaN or infinite `x` or `gain` element, and
/// [`MtpError::InvalidConfig`] when `eps` is not finite and strictly positive.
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
    Ok(x.iter()
        .zip(gain)
        .map(|(&v, &g)| (f64::from(v) * inv * f64::from(g)) as f32)
        .collect())
}

/// Converts f64 inputs to f32 at the call boundary. A value finite in f64 that overflows f32
/// becomes infinite here and is refused by name.
fn to_f32_checked(xs: &[f64], what: &'static str) -> Result<Vec<f32>, MtpError> {
    xs.iter()
        .map(|&v| {
            let x = v as f32;
            x.is_finite().then_some(x).ok_or(MtpError::NonFinite(what))
        })
        .collect()
}

/// `cfg.rms_norm_eps` as f32. Refused when it does not fit: a tiny epsilon rounds to zero.
fn eps_f32(cfg: &MtpConfig) -> Result<f32, MtpError> {
    let eps = cfg.rms_norm_eps as f32;
    (eps.is_finite() && eps > 0.0)
        .then_some(eps)
        .ok_or(MtpError::InvalidConfig("rms_norm_eps does not fit f32"))
}

/// Dot product of f32 operands, accumulated in f64, rounded to f32 once.
fn dot_f64_acc(row: &[f32], x: &[f32]) -> f32 {
    row.iter()
        .zip(x)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum::<f64>() as f32
}

/// Row-major matrix-vector product; `row_len` is the number of columns.
fn matvec(m: &[f32], row_len: usize, x: &[f32]) -> Vec<f32> {
    m.chunks_exact(row_len)
        .map(|row| dot_f64_acc(row, x))
        .collect()
}

/// One MTP step: `eh_proj · [rms_norm(token_emb) || rms_norm(prev_hidden)]`, then
/// `lm_head · rms_norm(hidden, out_norm)`. Returns the `[vocab_size]` logits.
///
/// `prev_hidden` and `token_embedding` are f64 and convert to f32 at this boundary. Buffers
/// stay f32, and every dot product and sum of squares accumulates in f64 and rounds to f32
/// once per output element. The decoder block between `eh_proj` and `out_norm` is NOT
/// implemented here (see the module doc).
///
/// # Errors
/// [`MtpError::InvalidConfig`] for a bad config or an epsilon that does not fit f32,
/// [`MtpError::ShapeMismatch`] when an input or weight buffer has the wrong length,
/// [`MtpError::NonFinite`] for a NaN or infinite input or weight, an input that overflows f32,
/// or a hidden state or logit that overflows f32 when rounded.
pub fn mtp_step_forward(
    cfg: &MtpConfig,
    weights: &MtpWeights,
    prev_hidden: &[f64],
    token_embedding: &[f64],
) -> Result<Vec<f32>, MtpError> {
    cfg.validate()?;
    let d = cfg.hidden_dim;
    let concat_len = product(2, d)?;
    ensure_len(prev_hidden.len(), d, "prev_hidden")?;
    ensure_len(token_embedding.len(), d, "token_embedding")?;
    ensure_len(weights.enorm_gain.len(), d, "enorm_gain")?;
    ensure_len(weights.hnorm_gain.len(), d, "hnorm_gain")?;
    ensure_len(weights.out_norm_gain.len(), d, "out_norm_gain")?;
    ensure_len(weights.eh_proj.len(), product(d, concat_len)?, "eh_proj")?;
    ensure_len(
        weights.lm_head.len(),
        product(cfg.vocab_size, d)?,
        "lm_head",
    )?;
    ensure_finite(prev_hidden, "prev_hidden")?;
    ensure_finite(token_embedding, "token_embedding")?;
    ensure_finite(&weights.eh_proj, "eh_proj")?;
    ensure_finite(&weights.lm_head, "lm_head")?;
    let eps = eps_f32(cfg)?;
    let hidden_in = to_f32_checked(prev_hidden, "prev_hidden")?;
    let emb_in = to_f32_checked(token_embedding, "token_embedding")?;
    let e_n = rms_norm(&emb_in, &weights.enorm_gain, eps)?;
    let h_n = rms_norm(&hidden_in, &weights.hnorm_gain, eps)?;
    let concat: Vec<f32> = e_n.into_iter().chain(h_n).collect();
    let hidden = matvec(&weights.eh_proj, concat_len, &concat);
    ensure_finite(&hidden, "hidden")?;
    let normed = rms_norm(&hidden, &weights.out_norm_gain, eps)?;
    let logits = matvec(&weights.lm_head, d, &normed);
    ensure_finite(&logits, "logits")?;
    Ok(logits)
}

/// Outcome of checking one MTP draft position against the main model's logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpDraftVerdict {
    /// True when the draft's greedy token equals the main model's greedy token.
    pub accepted: bool,
    /// The main model's greedy token: the draft token when accepted, the correction when not.
    pub token: usize,
}

/// Index of the first maximal element. Ties resolve to the lowest index.
fn argmax_f32(xs: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if v > xs[best] {
            best = i;
        }
    }
    best
}

/// Greedy verification of one MTP draft position, following [`verify_mtp_greedy`] for a single
/// row: the draft token is the argmax of `draft_logits`, the target token is the argmax of
/// `target_logits`, and the draft is accepted when the two agree. The accepted token is always
/// the target's token, which is the draft token on accept and the correction on reject.
///
/// Tie rule: both argmaxes take the lowest index among equal maxima, so a tie on the draft
/// side and a tie on the target side are each resolved before the comparison.
///
/// # Errors
/// [`MtpError::ShapeMismatch`] when either slice is empty or the two lengths differ,
/// and [`MtpError::NonFinite`] for a NaN or infinite element in either slice.
pub fn verify_mtp_draft(
    draft_logits: &[f32],
    target_logits: &[f32],
) -> Result<MtpDraftVerdict, MtpError> {
    if draft_logits.is_empty() || target_logits.is_empty() {
        return Err(MtpError::ShapeMismatch("verify logits are empty"));
    }
    ensure_len(
        target_logits.len(),
        draft_logits.len(),
        "draft and target logits differ in length",
    )?;
    ensure_finite(draft_logits, "draft_logits")?;
    ensure_finite(target_logits, "target_logits")?;
    let draft_token = argmax_f32(draft_logits);
    let token = argmax_f32(target_logits);
    Ok(MtpDraftVerdict {
        accepted: draft_token == token,
        token,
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

    fn hand_weights() -> MtpWeights {
        MtpWeights::new(
            &cfg(2, 3, 9.5),
            vec![2.0, 4.0],
            vec![10.0, 2.0],
            vec![-1.0, 2.0, 1.0, -2.0, 5.0, -5.0, 3.0, -4.0],
            vec![0.5, 2.0],
            vec![1.0, 2.0, -1.0, 0.5, 0.25, 3.0],
        )
        .expect("hand fixture is a valid d=2, vocab=3 head")
    }

    #[test]
    fn mtp_step_forward_matches_hand_computed_logits() {
        // eps = 9.5, d = 2, vocab = 3. Hand arithmetic, same fixture as the f64 reference:
        // token_emb = [2, 3]: mean(x^2) = 6.5, sqrt(6.5 + 9.5) = 4
        //   e_n = [2/4 * 2, 3/4 * 4] = [1, 3]
        // prev_hidden = [9, 10]: mean(x^2) = 90.5, sqrt(90.5 + 9.5) = 10
        //   h_n = [9/10 * 10, 10/10 * 2] = [9, 2]
        // concat = [1, 3, 9, 2]
        // hidden_0 = -1*1 + 2*3 + 1*9 + -2*2 = 10
        // hidden_1 =  5*1 + -5*3 + 3*9 + -4*2 = 9
        // out_norm: mean(x^2) = 90.5, sqrt(100) = 10
        //   normed = [10/10 * 0.5, 9/10 * 2] = [0.5, 1.8]
        // logit_0 = 1*0.5 + 2*1.8 = 4.1
        // logit_1 = -1*0.5 + 0.5*1.8 = 0.4
        // logit_2 = 0.25*0.5 + 3*1.8 = 5.525
        let logits = mtp_step_forward(&cfg(2, 3, 9.5), &hand_weights(), &[9.0, 10.0], &[2.0, 3.0])
            .expect("valid step");
        assert_close(&logits, &[4.1, 0.4, 5.525]);
    }

    #[test]
    fn mtp_step_forward_refuses_bad_inputs_by_variant() {
        let (c, w) = (cfg(2, 3, 9.5), hand_weights());
        let (ok, emb) = ([9.0, 10.0], [2.0, 3.0]);
        assert_eq!(
            mtp_step_forward(&c, &w, &[9.0], &emb),
            Err(MtpError::ShapeMismatch("prev_hidden"))
        );
        assert_eq!(
            mtp_step_forward(&c, &w, &ok, &[2.0, 3.0, 4.0]),
            Err(MtpError::ShapeMismatch("token_embedding"))
        );
        assert_eq!(
            mtp_step_forward(&c, &w, &[f64::NAN, 10.0], &emb),
            Err(MtpError::NonFinite("prev_hidden"))
        );
        assert_eq!(
            mtp_step_forward(&c, &w, &ok, &[f64::INFINITY, 3.0]),
            Err(MtpError::NonFinite("token_embedding"))
        );
        // 1e300 is finite in f64 but rounds to infinity in f32: refused by name.
        assert_eq!(
            mtp_step_forward(&c, &w, &[1e300, 10.0], &emb),
            Err(MtpError::NonFinite("prev_hidden"))
        );
        // 1e-60 is positive in f64 but rounds to zero in f32.
        assert_eq!(
            mtp_step_forward(&cfg(2, 3, 1e-60), &w, &ok, &emb),
            Err(MtpError::InvalidConfig("rms_norm_eps does not fit f32"))
        );
        let mut short_head = hand_weights();
        short_head.lm_head.pop();
        assert_eq!(
            mtp_step_forward(&c, &short_head, &ok, &emb),
            Err(MtpError::ShapeMismatch("lm_head"))
        );
    }

    #[test]
    fn verify_mtp_draft_accepts_matching_argmax() {
        // Draft argmax is index 1 (2.0); target argmax is index 1 (0.5). Agreement: accept.
        let draft = [0.1, 2.0, -1.0];
        let target = [-3.0, 0.5, 0.25];
        assert_eq!(
            verify_mtp_draft(&draft, &target),
            Ok(MtpDraftVerdict {
                accepted: true,
                token: 1
            })
        );
    }

    #[test]
    fn verify_mtp_draft_rejects_and_emits_target_token() {
        // Draft argmax is index 1 (2.0); target argmax is index 0 (4.0). Disagreement: reject,
        // and the emitted token is the target's correction, index 0.
        let draft = [0.1, 2.0, -1.0];
        let target = [4.0, 0.5, 0.25];
        assert_eq!(
            verify_mtp_draft(&draft, &target),
            Ok(MtpDraftVerdict {
                accepted: false,
                token: 0
            })
        );
    }

    #[test]
    fn verify_mtp_draft_tie_resolves_to_lowest_index() {
        // Tie rule: the lowest index among equal maxima. Draft [1, 1, 0] has argmax 0.
        // Target [0.5, 0.5, -2] has argmax 0 as well: both sides agree, accept, token 0.
        let draft = [1.0, 1.0, 0.0];
        assert_eq!(
            verify_mtp_draft(&draft, &[0.5, 0.5, -2.0]),
            Ok(MtpDraftVerdict {
                accepted: true,
                token: 0
            })
        );
        // Target [0, 2, 2] has argmax 1 (lowest of its two maxima): 0 != 1, reject, token 1.
        assert_eq!(
            verify_mtp_draft(&draft, &[0.0, 2.0, 2.0]),
            Ok(MtpDraftVerdict {
                accepted: false,
                token: 1
            })
        );
    }

    #[test]
    fn verify_mtp_draft_refuses_empty_logits() {
        let empty = MtpError::ShapeMismatch("verify logits are empty");
        assert_eq!(verify_mtp_draft(&[], &[1.0]), Err(empty.clone()));
        assert_eq!(verify_mtp_draft(&[1.0], &[]), Err(empty));
    }

    #[test]
    fn verify_mtp_draft_refuses_mismatched_lengths() {
        let mismatch = MtpError::ShapeMismatch("draft and target logits differ in length");
        assert_eq!(verify_mtp_draft(&[1.0, 2.0], &[1.0]), Err(mismatch.clone()));
        assert_eq!(verify_mtp_draft(&[1.0], &[1.0, 2.0]), Err(mismatch));
    }

    #[test]
    fn verify_mtp_draft_refuses_non_finite_draft() {
        assert_eq!(
            verify_mtp_draft(&[f32::NAN, 1.0], &[1.0, 0.0]),
            Err(MtpError::NonFinite("draft_logits"))
        );
    }

    #[test]
    fn verify_mtp_draft_refuses_non_finite_target() {
        assert_eq!(
            verify_mtp_draft(&[1.0, 0.0], &[0.0, f32::INFINITY]),
            Err(MtpError::NonFinite("target_logits"))
        );
    }
}
