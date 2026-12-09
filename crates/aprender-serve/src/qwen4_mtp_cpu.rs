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

fn ensure_finite(xs: &[f64], what: &'static str) -> Result<(), MtpError> {
    xs.iter()
        .all(|v| v.is_finite())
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
}
