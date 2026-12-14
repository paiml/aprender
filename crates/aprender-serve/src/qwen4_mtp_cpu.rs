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

fn validate_weights_bufs(
    cfg: &MtpConfig,
    enorm_gain: &[f32],
    hnorm_gain: &[f32],
    eh_proj: &[f32],
    out_norm_gain: &[f32],
    lm_head: &[f32],
) -> Result<(), MtpError> {
    cfg.validate()?;
    let d = cfg.hidden_dim;
    // Shape products first, so an overflowing config is refused as such, not as a length mismatch.
    let eh_len = product(d, product(2, d)?)?;
    let head_len = product(cfg.vocab_size, d)?;
    ensure_len(enorm_gain.len(), d, "enorm_gain")?;
    ensure_len(hnorm_gain.len(), d, "hnorm_gain")?;
    ensure_len(eh_proj.len(), eh_len, "eh_proj")?;
    ensure_len(out_norm_gain.len(), d, "out_norm_gain")?;
    ensure_len(lm_head.len(), head_len, "lm_head")?;
    ensure_finite(enorm_gain, "enorm_gain")?;
    ensure_finite(hnorm_gain, "hnorm_gain")?;
    ensure_finite(eh_proj, "eh_proj")?;
    ensure_finite(out_norm_gain, "out_norm_gain")?;
    ensure_finite(lm_head, "lm_head")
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
        validate_weights_bufs(
            cfg,
            &enorm_gain,
            &hnorm_gain,
            &eh_proj,
            &out_norm_gain,
            &lm_head,
        )?;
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

fn eps_as_f32(eps: f64) -> Result<f32, MtpError> {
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
    validate_weights_bufs(
        cfg,
        &weights.enorm_gain,
        &weights.hnorm_gain,
        &weights.eh_proj,
        &weights.out_norm_gain,
        &weights.lm_head,
    )?;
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
        let w = MtpWeights::new(
            &c,
            vec![2.0, 4.0],
            vec![10.0, 2.0],
            vec![-1.0, 2.0, 1.0, -2.0, 5.0, -5.0, 3.0, -4.0],
            vec![0.5, 2.0],
            vec![1.0, 2.0, -1.0, 0.5, 0.25, 3.0],
        )
        .expect("hand fixture is valid");
        (c, w)
    }

    /// Hand-computed forward step (`d = 2, vocab = 3, eps = 9.5`):
    /// - `token_embedding = [2, 3]`: `mean(x^2) = (4 + 9)/2 = 6.5`, `sqrt(6.5 + 9.5) = 4`,
    ///   `enorm = [2/4 * 2, 3/4 * 4] = [1, 3]`.
    /// - `prev_hidden = [9, 10]`: `mean(x^2) = (81 + 100)/2 = 90.5`, `sqrt(90.5 + 9.5) = 10`,
    ///   `hnorm = [9/10 * 10, 10/10 * 2] = [9, 2]`.
    /// - `concat = [enorm || hnorm] = [1, 3, 9, 2]`.
    /// - `eh_proj` rows `[-1, 2, 1, -2]` and `[5, -5, 3, -4]`:
    ///   `hidden[0] = -1*1 + 2*3 + 1*9 + (-2)*2 = 10`,
    ///   `hidden[1] = 5*1 + (-5)*3 + 3*9 + (-4)*2 = 9`.
    /// - `out_norm([10, 9])`: `mean(x^2) = 90.5`, `sqrt(100) = 10`,
    ///   `normed = [10/10 * 0.5, 9/10 * 2] = [0.5, 1.8]`.
    /// - `lm_head` rows `[1, 2]`, `[-1, 0.5]`, `[0.25, 3]`:
    ///   `logits[0] = 1*0.5 + 2*1.8 = 4.1`,
    ///   `logits[1] = -1*0.5 + 0.5*1.8 = 0.4`,
    ///   `logits[2] = 0.25*0.5 + 3*1.8 = 5.525`.
    #[test]
    fn mtp_step_forward_matches_hand_computed_values() {
        let (c, w) = hand_step_fixture();
        let logits = mtp_step_forward(&c, &w, &[9.0, 10.0], &[2.0, 3.0]).expect("valid step");
        assert_close(&logits, &[4.1, 0.4, 5.525]);
    }

    #[test]
    fn mtp_step_forward_uses_prev_hidden_and_concat_order() {
        let (c, w) = hand_step_fixture();
        let base = mtp_step_forward(&c, &w, &[9.0, 10.0], &[2.0, 3.0]).expect("base");
        // Swapping prev_hidden to [10, 9] changes hnorm to [10, 1.8], hidden to [11.4, 12.8].
        let alt = mtp_step_forward(&c, &w, &[10.0, 9.0], &[2.0, 3.0]).expect("alt");
        assert_ne!(base, alt);
    }

    #[test]
    fn mtp_step_forward_accumulates_dot_products_in_f64() {
        // With token_embedding = [3, 4], prev_hidden = [3, 4], eps = 12.5 -> rms = 5.
        // Using gains [5/3, 5/4] yields enorm = [1, 1] and hnorm = [1, 1], concat = [1, 1, 1, 1].
        // eh_proj row 0 = [1, 1e8, -1e8, 0]: f32 left-to-right sum cancels 1.0 to 0.0,
        // whereas f64 accumulation preserves 1.0 exactly.
        // eh_proj row 1 = [0, 0, 0, 0] -> hidden = [1, 0].
        // out_norm([1, 0], eps=12.5): rms = sqrt(0.5 + 12.5) = sqrt(13),
        // so normed = [1/sqrt(13), 0] and logits[0] = 1/sqrt(13) (not 0).
        let c = cfg(2, 3, 12.5);
        let gain = vec![5.0 / 3.0, 5.0 / 4.0];
        let w = MtpWeights::new(
            &c,
            gain.clone(),
            gain,
            vec![1.0, 1e8, -1e8, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 1.0],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        .expect("valid f64-accum weights");
        let logits = mtp_step_forward(&c, &w, &[3.0, 4.0], &[3.0, 4.0]).expect("f64 accum");
        let want = (1.0_f64 / 13.0_f64.sqrt()) as f32;
        assert_close(&logits, &[want, 0.0, 0.0]);
    }

    #[test]
    fn mtp_step_forward_refuses_wrong_input_lengths() {
        let (c, w) = hand_step_fixture();
        assert_eq!(
            mtp_step_forward(&c, &w, &[9.0], &[2.0, 3.0]),
            Err(MtpError::ShapeMismatch("prev_hidden"))
        );
        assert_eq!(
            mtp_step_forward(&c, &w, &[9.0, 10.0], &[2.0, 3.0, 4.0]),
            Err(MtpError::ShapeMismatch("token_embedding"))
        );
    }

    #[test]
    fn mtp_step_forward_refuses_non_finite_inputs() {
        let (c, w) = hand_step_fixture();
        assert_eq!(
            mtp_step_forward(&c, &w, &[f32::NAN, 10.0], &[2.0, 3.0]),
            Err(MtpError::NonFinite("prev_hidden"))
        );
        assert_eq!(
            mtp_step_forward(&c, &w, &[f32::INFINITY, 10.0], &[2.0, 3.0]),
            Err(MtpError::NonFinite("prev_hidden"))
        );
        assert_eq!(
            mtp_step_forward(&c, &w, &[9.0, 10.0], &[2.0, f32::NAN]),
            Err(MtpError::NonFinite("token_embedding"))
        );
        assert_eq!(
            mtp_step_forward(&c, &w, &[9.0, 10.0], &[2.0, f32::NEG_INFINITY]),
            Err(MtpError::NonFinite("token_embedding"))
        );
    }

    #[test]
    fn mtp_step_forward_refuses_bad_config_and_non_f32_eps() {
        let (_, w) = hand_step_fixture();
        assert_eq!(
            mtp_step_forward(&cfg(0, 3, 9.5), &w, &[9.0, 10.0], &[2.0, 3.0]),
            Err(MtpError::InvalidConfig("hidden_dim must be > 0"))
        );
        assert_eq!(
            mtp_step_forward(&cfg(2, 0, 9.5), &w, &[9.0, 10.0], &[2.0, 3.0]),
            Err(MtpError::InvalidConfig("vocab_size must be > 0"))
        );
        assert_eq!(
            mtp_step_forward(&cfg(2, 3, 0.0), &w, &[9.0, 10.0], &[2.0, 3.0]),
            Err(MtpError::InvalidConfig("eps must be finite and > 0"))
        );
        let non_f32_eps =
            MtpError::InvalidConfig("rms_norm_eps does not fit in finite positive f32");
        // Overflows f32::MAX -> f32::INFINITY.
        assert_eq!(
            mtp_step_forward(&cfg(2, 3, 1e40), &w, &[9.0, 10.0], &[2.0, 3.0]),
            Err(non_f32_eps.clone())
        );
        // Underflows smallest positive subnormal f32 -> 0.0_f32.
        assert_eq!(
            mtp_step_forward(&cfg(2, 3, 1e-50), &w, &[9.0, 10.0], &[2.0, 3.0]),
            Err(non_f32_eps)
        );
    }

    #[test]
    fn mtp_step_forward_refuses_mismatched_weights_and_overflow_outputs() {
        let (c, _) = hand_step_fixture();
        // Weights built for vocab=4 refused when passed with cfg(vocab=3).
        let c_vocab4 = cfg(2, 4, 9.5);
        let w_vocab4 = MtpWeights::new(
            &c_vocab4,
            vec![1.0; 2],
            vec![1.0; 2],
            vec![1.0; 8],
            vec![1.0; 2],
            vec![1.0; 8],
        )
        .expect("valid vocab=4 weights");
        assert_eq!(
            mtp_step_forward(&c, &w_vocab4, &[9.0, 10.0], &[2.0, 3.0]),
            Err(MtpError::ShapeMismatch("lm_head"))
        );

        // Overflowing hidden state from eh_proj.
        let w_big_eh = MtpWeights::new(
            &c,
            vec![2.0, 4.0],
            vec![10.0, 2.0],
            vec![f32::MAX; 8],
            vec![0.5, 2.0],
            vec![1.0; 6],
        )
        .expect("finite weights");
        assert_eq!(
            mtp_step_forward(&c, &w_big_eh, &[9.0, 10.0], &[2.0, 3.0]),
            Err(MtpError::NonFinite("hidden"))
        );

        // Overflowing out_norm output: hidden = [10, 0], rms = sqrt(50 + 9.5) < 10,
        // so 10 / rms > 1 and multiplying by f32::MAX overflows f32.
        let w_big_out_norm = MtpWeights::new(
            &c,
            vec![2.0, 4.0],
            vec![10.0, 2.0],
            vec![10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![f32::MAX, 1.0],
            vec![1.0; 6],
        )
        .expect("finite weights");
        assert_eq!(
            mtp_step_forward(&c, &w_big_out_norm, &[9.0, 10.0], &[2.0, 3.0]),
            Err(MtpError::NonFinite("rms_norm output"))
        );

        // Overflowing logits from lm_head.
        let w_big_head = MtpWeights::new(
            &c,
            vec![2.0, 4.0],
            vec![10.0, 2.0],
            vec![-1.0, 2.0, 1.0, -2.0, 5.0, -5.0, 3.0, -4.0],
            vec![0.5, 2.0],
            vec![f32::MAX; 6],
        )
        .expect("finite weights");
        assert_eq!(
            mtp_step_forward(&c, &w_big_head, &[9.0, 10.0], &[2.0, 3.0]),
            Err(MtpError::NonFinite("logits"))
        );
    }
}
