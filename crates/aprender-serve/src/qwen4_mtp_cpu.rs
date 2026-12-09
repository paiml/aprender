//! QWEN4-001 P6: MTP (multi-token prediction) head config and input validation, pure f64 CPU.
//!
//! This file holds only the head config, its constructor, the step weight view, and the
//! shape and finiteness checks run before one MTP step. The forward pass and the decoder
//! block of the head (attention and MLP) are not in this file; they are tracked in ticket 8306.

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
    /// Assumed values for the Qwen4-35B-A3B MTP head: `hidden_dim = 2048`,
    /// `vocab_size = 248_320`, `rms_norm_eps = 1e-6`. Assumed values, no in-repo spec.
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

/// Checks the config, every buffer length, and every value of one step before any arithmetic.
///
/// # Errors
/// Returns [`MtpError::InvalidConfig`] for a bad config or an overflowing shape,
/// [`MtpError::ShapeMismatch`] when a buffer has the wrong length, and
/// [`MtpError::NonFinite`] when an input or weight element is NaN or infinite.
pub fn validate_step(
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

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg2() -> MtpConfig {
        MtpConfig {
            hidden_dim: 2,
            vocab_size: 3,
            rms_norm_eps: 1e-6,
        }
    }

    /// Owned, correctly shaped weights for [`cfg2`].
    struct Owned {
        enorm: Vec<f64>,
        hnorm: Vec<f64>,
        eh: Vec<f64>,
        out_norm: Vec<f64>,
        head: Vec<f64>,
    }

    impl Owned {
        fn ok() -> Self {
            Self {
                enorm: vec![1.0; 2],
                hnorm: vec![1.0; 2],
                eh: vec![1.0; 8],
                out_norm: vec![1.0; 2],
                head: vec![1.0; 6],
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

    fn check(o: &Owned, emb: &[f64], h: &[f64]) -> Result<(), MtpError> {
        validate_step(&cfg2(), &o.weights(), emb, h)
    }

    #[test]
    fn qwen4_35b_a3b_config_is_valid() {
        assert!(MtpConfig::qwen4_35b_a3b().validate().is_ok());
    }

    #[test]
    fn config_validate_refuses_each_bad_value() {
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
            assert!(
                matches!(cfg.validate(), Err(MtpError::InvalidConfig(_))),
                "eps {eps}"
            );
        }
        assert!(cfg2().validate().is_ok());
    }

    #[test]
    fn validate_step_accepts_well_formed_input() {
        let good = [1.0, 2.0];
        assert_eq!(check(&Owned::ok(), &good, &good), Ok(()));
    }

    #[test]
    fn validate_step_refuses_bad_config() {
        let mut cfg = cfg2();
        cfg.rms_norm_eps = 0.0;
        let o = Owned::ok();
        let good = [1.0, 2.0];
        assert!(matches!(
            validate_step(&cfg, &o.weights(), &good, &good),
            Err(MtpError::InvalidConfig(_))
        ));
    }

    #[test]
    fn validate_step_refuses_overflowing_shape() {
        let cfg = MtpConfig {
            hidden_dim: usize::MAX,
            vocab_size: 3,
            rms_norm_eps: 0.25,
        };
        let o = Owned::ok();
        assert_eq!(
            validate_step(&cfg, &o.weights(), &[], &[]),
            Err(MtpError::InvalidConfig("shape overflows usize"))
        );
    }

    #[test]
    fn validate_step_refuses_every_wrong_length() {
        let good = [1.0, 2.0];
        let short = [1.0];
        assert_eq!(
            check(&Owned::ok(), &short, &good),
            Err(MtpError::ShapeMismatch("token_emb"))
        );
        assert_eq!(
            check(&Owned::ok(), &good, &short),
            Err(MtpError::ShapeMismatch("prev_hidden"))
        );
        let cases: [(&str, fn(&mut Owned)); 5] = [
            ("enorm_weight", |o| {
                o.enorm.pop();
            }),
            ("hnorm_weight", |o| {
                o.hnorm.pop();
            }),
            ("out_norm_weight", |o| {
                o.out_norm.pop();
            }),
            ("eh_proj", |o| {
                o.eh.pop();
            }),
            ("lm_head", |o| {
                o.head.pop();
            }),
        ];
        for (what, mutate) in cases {
            let mut o = Owned::ok();
            mutate(&mut o);
            assert_eq!(
                check(&o, &good, &good),
                Err(MtpError::ShapeMismatch(what)),
                "{what}"
            );
        }
    }

    #[test]
    fn validate_step_refuses_every_non_finite_element() {
        let good = [1.0, 2.0];
        assert_eq!(
            check(&Owned::ok(), &[f64::INFINITY, 0.0], &good),
            Err(MtpError::NonFinite("token_emb"))
        );
        assert_eq!(
            check(&Owned::ok(), &good, &[f64::NAN, 0.0]),
            Err(MtpError::NonFinite("prev_hidden"))
        );
        let cases: [(&str, fn(&mut Owned)); 5] = [
            ("enorm_weight", |o| o.enorm[0] = f64::NAN),
            ("hnorm_weight", |o| o.hnorm[0] = f64::NAN),
            ("out_norm_weight", |o| o.out_norm[0] = f64::NAN),
            ("eh_proj", |o| o.eh[0] = f64::NAN),
            ("lm_head", |o| o.head[0] = f64::NAN),
        ];
        for (what, mutate) in cases {
            let mut o = Owned::ok();
            mutate(&mut o);
            assert_eq!(
                check(&o, &good, &good),
                Err(MtpError::NonFinite(what)),
                "{what}"
            );
        }
    }
}
