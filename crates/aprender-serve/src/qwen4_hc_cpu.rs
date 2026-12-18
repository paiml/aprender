//! QWEN4-001 P1: pure fp32 CPU reference for 4-stream Hyper-Connections (HC) residuals (#8275).
//!
//! Layout is row-major and explicit: `streams` is `[seq_len, S, D]`, where `S` is
//! `num_streams` and `D` is `hidden_dim`. Every reduction accumulates in `f64` and
//! rounds once to `f32`. Every entry point validates its shapes and finiteness before it
//! writes anything, so a refused call never leaves a partial result behind.
//!
//! Operations, in layer order:
//! - [`hc_expand_input`]: replicate `[seq, D]` into the `[seq, S, D]` stream state.
//! - [`hc_pre_mix`]: branch input `[seq, D]` and the stream-mixed state `[seq, S, D]`.
//! - [`hc_post_inject`]: in-place residual injection of the branch output.
//! - [`hc_output_merge`]: merge the streams to `[seq, D]` and apply RMSNorm.
//!
//! The `2x` gain falsifier (`QWEN4-001.md` §7.2) is tested here: scaling `alpha_post`
//! by two keeps the cosine near one but moves the relative L2 error above `0.1`.

use thiserror::Error;

/// Errors from the HC reference. Shape and value problems are reported, never panicked on.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum HcError {
    /// A configuration value is out of range (zero dimension, or `eps` not finite and positive).
    #[error("invalid HC config: {0}")]
    InvalidConfig(&'static str),
    /// A buffer length does not match the shape implied by the config and the other inputs.
    #[error("HC length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Length the shape requires.
        expected: usize,
        /// Length that was supplied.
        actual: usize,
    },
    /// An input contains a NaN or infinite element.
    #[error("HC input contains a non-finite element")]
    NonFiniteInput,
}

/// Shape and epsilon of the HC residual. Qwen4 uses `num_streams = 4`, `hidden_dim = 2048`,
/// `eps = 1e-6`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HcConfig {
    /// Number of residual streams `S`.
    pub num_streams: usize,
    /// Hidden width `D`.
    pub hidden_dim: usize,
    /// RMSNorm epsilon, used by `hc_output_merge`.
    pub eps: f32,
}

impl HcConfig {
    /// Refuses zero dimensions and an `eps` that is not finite and strictly positive.
    pub fn validate(&self) -> Result<(), HcError> {
        if self.num_streams == 0 {
            return Err(HcError::InvalidConfig("num_streams must be > 0"));
        }
        if self.hidden_dim == 0 {
            return Err(HcError::InvalidConfig("hidden_dim must be > 0"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(HcError::InvalidConfig("eps must be finite and > 0"));
        }
        if self.num_streams.checked_mul(self.hidden_dim).is_none()
            || self.num_streams.checked_mul(self.num_streams).is_none()
        {
            return Err(HcError::InvalidConfig("config dimensions overflow"));
        }
        Ok(())
    }
}

/// Number of `stride`-sized rows in `len`. `stride` must be non-zero (validated configs guarantee it).
fn rows_of(len: usize, stride: usize) -> Result<usize, HcError> {
    if !len.is_multiple_of(stride) {
        return Err(HcError::LengthMismatch {
            expected: (len / stride + 1) * stride,
            actual: len,
        });
    }
    Ok(len / stride)
}

fn ensure_len(expected: usize, actual: usize) -> Result<(), HcError> {
    if expected == actual {
        Ok(())
    } else {
        Err(HcError::LengthMismatch { expected, actual })
    }
}

fn ensure_finite(xs: &[f32]) -> Result<(), HcError> {
    if xs.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(HcError::NonFiniteInput)
    }
}

/// `sum_r w[r] * rows[r, :]` over `d`-wide rows, accumulated in `f64`.
fn weighted_sum_rows(w: &[f32], rows: &[f32], d: usize) -> Vec<f32> {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return crate::qwen4_hc_attn_wasm::weighted_sum_rows_fast(w, rows, d);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut acc = vec![0f64; d];
        for (wi, row) in w.iter().zip(rows.chunks_exact(d)) {
            let wi = f64::from(*wi);
            for (a, x) in acc.iter_mut().zip(row) {
                *a += wi * f64::from(*x);
            }
        }
        acc.into_iter().map(|v| v as f32).collect()
    }
}

/// RMSNorm of one row: `x * w / sqrt(mean(x^2) + eps)`, with `f64` accumulation.
fn rms_norm_row(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + f64::from(eps)).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, g)| (f64::from(*v) * inv * f64::from(*g)) as f32)
        .collect()
}

/// Replicates `[seq, D]` into the initial `[seq, S, D]` stream state (before layer 0).
pub fn hc_expand_input(cfg: &HcConfig, x: &[f32]) -> Result<Vec<f32>, HcError> {
    cfg.validate()?;
    let (s, d) = (cfg.num_streams, cfg.hidden_dim);
    rows_of(x.len(), d)?;
    ensure_finite(x)?;
    let mut out = Vec::with_capacity(x.len() * s);
    for row in x.chunks_exact(d) {
        for _ in 0..s {
            out.extend_from_slice(row);
        }
    }
    Ok(out)
}

/// Branch input and stream mixing for one layer.
///
/// `streams` is `[seq, S, D]`, `alpha_pre` is `[seq, S]`, `beta_mix` is `[seq, S, S]`
/// (row = output stream). Returns `(branch_in [seq, D], mixed [seq, S, D])` where
/// `branch_in[t] = sum_s alpha_pre[t, s] * streams[t, s]` and
/// `mixed[t, so] = sum_si beta_mix[t, so, si] * streams[t, si]`.
pub fn hc_pre_mix(
    cfg: &HcConfig,
    streams: &[f32],
    alpha_pre: &[f32],
    beta_mix: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), HcError> {
    cfg.validate()?;
    let (s, d) = (cfg.num_streams, cfg.hidden_dim);
    let seq = rows_of(streams.len(), s * d)?;
    ensure_len(seq * s, alpha_pre.len())?;
    ensure_len(seq * s * s, beta_mix.len())?;
    ensure_finite(streams)?;
    ensure_finite(alpha_pre)?;
    ensure_finite(beta_mix)?;
    let mut branch = Vec::with_capacity(seq * d);
    let mut mixed = Vec::with_capacity(seq * s * d);
    for t in 0..seq {
        let x = &streams[t * s * d..(t + 1) * s * d];
        branch.extend(weighted_sum_rows(&alpha_pre[t * s..(t + 1) * s], x, d));
        let beta = &beta_mix[t * s * s..(t + 1) * s * s];
        for so in 0..s {
            mixed.extend(weighted_sum_rows(&beta[so * s..(so + 1) * s], x, d));
        }
    }
    Ok((branch, mixed))
}

/// In-place residual injection: `mixed[t, s] += alpha_post[t, s] * branch_out[t]`.
///
/// `mixed` is `[seq, S, D]`, `branch_out` is `[seq, D]`, `alpha_post` is `[seq, S]`.
/// All inputs are checked before `mixed` is written, so a refusal leaves it unchanged.
pub fn hc_post_inject(
    cfg: &HcConfig,
    mixed: &mut [f32],
    branch_out: &[f32],
    alpha_post: &[f32],
) -> Result<(), HcError> {
    cfg.validate()?;
    let (s, d) = (cfg.num_streams, cfg.hidden_dim);
    let seq = rows_of(mixed.len(), s * d)?;
    ensure_len(seq * d, branch_out.len())?;
    ensure_len(seq * s, alpha_post.len())?;
    ensure_finite(mixed)?;
    ensure_finite(branch_out)?;
    ensure_finite(alpha_post)?;
    for (t, block) in mixed.chunks_exact_mut(s * d).enumerate() {
        let br = &branch_out[t * d..(t + 1) * d];
        for (so, row) in block.chunks_exact_mut(d).enumerate() {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                crate::qwen4_hc_attn_wasm::axpy_f32_fast(row, br, alpha_post[t * s + so]);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let a = f64::from(alpha_post[t * s + so]);
                for (m, b) in row.iter_mut().zip(br) {
                    *m = (f64::from(*m) + a * f64::from(*b)) as f32;
                }
            }
        }
    }
    Ok(())
}

/// Merges `[seq, S, D]` streams with `merge_weights` `[S]` into `[seq, D]`, then applies
/// RMSNorm with `norm_weight` `[D]` and `eps = cfg.eps`.
pub fn hc_output_merge(
    cfg: &HcConfig,
    streams: &[f32],
    merge_weights: &[f32],
    norm_weight: &[f32],
) -> Result<Vec<f32>, HcError> {
    cfg.validate()?;
    let (s, d) = (cfg.num_streams, cfg.hidden_dim);
    let seq = rows_of(streams.len(), s * d)?;
    ensure_len(s, merge_weights.len())?;
    ensure_len(d, norm_weight.len())?;
    ensure_finite(streams)?;
    ensure_finite(merge_weights)?;
    ensure_finite(norm_weight)?;
    let mut out = Vec::with_capacity(seq * d);
    for block in streams.chunks_exact(s * d) {
        let merged = weighted_sum_rows(merge_weights, block, d);
        out.extend(rms_norm_row(&merged, norm_weight, cfg.eps));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: usize = 4;
    const D: usize = 3;

    fn cfg() -> HcConfig {
        HcConfig {
            num_streams: S,
            hidden_dim: D,
            eps: 1e-6,
        }
    }

    fn streams_1() -> Vec<f32> {
        (0..S * D).map(|i| 0.5 + i as f32 * 0.25).collect()
    }

    fn identity(n: usize) -> Vec<f32> {
        (0..n * n)
            .map(|i| if i / n == i % n { 1.0 } else { 0.0 })
            .collect()
    }

    fn rel_l2(a: &[f32], reference: &[f32]) -> f64 {
        let num: f64 = a
            .iter()
            .zip(reference)
            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
            .sum();
        let den: f64 = reference.iter().map(|y| f64::from(*y).powi(2)).sum();
        (num / den).sqrt()
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb)
    }

    #[test]
    fn identity_hc_reduces_to_standard_residual() {
        let c = cfg();
        let streams = streams_1();
        let alpha_pre = [1.0, 0.0, 0.0, 0.0];
        let (branch_in, mut mixed) =
            hc_pre_mix(&c, &streams, &alpha_pre, &identity(S)).expect("pre_mix");
        // With alpha_pre = e_0 the branch input is stream 0 and the mix is the identity.
        assert_eq!(branch_in, streams[..D].to_vec());
        assert_eq!(mixed, streams);
        let branch_out = [1.0, -2.0, 0.5];
        hc_post_inject(&c, &mut mixed, &branch_out, &[1.0; S]).expect("post_inject");
        for s in 0..S {
            for d in 0..D {
                assert_eq!(mixed[s * D + d], streams[s * D + d] + branch_out[d]);
            }
        }
    }

    #[test]
    fn doubly_stochastic_mix_preserves_stream_sum() {
        // beta = 0.7 I + 0.3 P (P cyclic): every column sums to 1, so the stream sum is kept.
        let c = cfg();
        let mut beta = vec![0f32; S * S];
        for so in 0..S {
            beta[so * S + so] += 0.7;
            beta[so * S + (so + 1) % S] += 0.3;
        }
        let streams = streams_1();
        let (_, mixed) = hc_pre_mix(&c, &streams, &[0.25; S], &beta).expect("pre_mix");
        for d in 0..D {
            let before: f32 = (0..S).map(|s| streams[s * D + d]).sum();
            let after: f32 = (0..S).map(|s| mixed[s * D + d]).sum();
            assert!((before - after).abs() < 1e-5, "d={d}: {before} vs {after}");
        }
    }

    #[test]
    fn falsify_2x_hc_gain_bug_detected_by_rel_l2() {
        // QWEN4-001.md §7.2. Streams are small against an aligned branch output, so
        // doubling alpha_post barely changes the direction but doubles the injected term.
        let c = cfg();
        let streams: Vec<f32> = streams_1().iter().map(|v| v * 0.01).collect();
        let branch_out = [1.0f32, 2.0, 3.0];
        let mut good = streams.clone();
        hc_post_inject(&c, &mut good, &branch_out, &[1.0; S]).expect("gain 1");
        let mut bugged = streams.clone();
        hc_post_inject(&c, &mut bugged, &branch_out, &[2.0; S]).expect("gain 2");
        let cos = cosine(&bugged, &good);
        let err = rel_l2(&bugged, &good);
        assert!(cos > 0.99, "cosine should stay near 1, got {cos}");
        assert!(err > 0.1, "relative L2 must expose the 2x gain, got {err}");
    }

    #[test]
    fn hc_expand_input_replicates_across_streams() {
        let c = cfg();
        let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let out = hc_expand_input(&c, &x).expect("expand");
        assert_eq!(out.len(), 2 * S * D);
        for t in 0..2 {
            for s in 0..S {
                assert_eq!(
                    &out[(t * S + s) * D..(t * S + s + 1) * D],
                    &x[t * D..(t + 1) * D]
                );
            }
        }
        assert!(hc_expand_input(&c, &[]).expect("empty").is_empty());
    }

    #[test]
    fn hc_output_merge_matches_manual_rmsnorm() {
        let c = cfg();
        let streams = [
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let merge = [0.5f32, 0.25, 0.0, 0.0];
        let w = [1.0f32, 2.0, 3.0];
        let out = hc_output_merge(&c, &streams, &merge, &w).expect("merge");
        // Manual: merged = 0.5*[1,2,3] + 0.25*[4,5,6] = [1.5, 2.25, 3.0]
        let merged = [1.5f64, 2.25, 3.0];
        let ms: f64 = merged.iter().map(|v| v * v).sum::<f64>() / 3.0;
        let inv = 1.0 / (ms + 1e-6f64).sqrt();
        for d in 0..D {
            let expected = (merged[d] * inv * f64::from(w[d])) as f32;
            assert!(
                (out[d] - expected).abs() < 1e-6,
                "d={d}: {} vs {expected}",
                out[d]
            );
        }
    }

    #[test]
    fn hc_output_merge_second_row_uses_its_own_streams() {
        let c = cfg();
        let one = [0.0f32; S * D];
        let mut two = one.to_vec();
        two.extend([1.0f32; S * D]);
        let w = [1.0f32; D];
        let out = hc_output_merge(&c, &two, &[0.25; S], &w).expect("merge");
        assert_eq!(out.len(), 2 * D);
        assert!(out[..D].iter().all(|v| *v == 0.0));
        assert!(out[D..]
            .iter()
            .all(|v| (*v - 1.0 / (1.0f32 + 1e-6).sqrt()).abs() < 1e-5));
    }

    #[test]
    fn refuses_zero_streams_and_zero_hidden() {
        let zero_s = HcConfig {
            num_streams: 0,
            ..cfg()
        };
        let zero_d = HcConfig {
            hidden_dim: 0,
            ..cfg()
        };
        for c in [zero_s, zero_d] {
            assert!(matches!(c.validate(), Err(HcError::InvalidConfig(_))));
            assert!(matches!(
                hc_expand_input(&c, &[1.0]),
                Err(HcError::InvalidConfig(_))
            ));
            assert!(matches!(
                hc_pre_mix(&c, &[1.0], &[1.0], &[1.0]),
                Err(HcError::InvalidConfig(_))
            ));
            let mut m = [1.0f32];
            assert!(matches!(
                hc_post_inject(&c, &mut m, &[1.0], &[1.0]),
                Err(HcError::InvalidConfig(_))
            ));
            assert!(matches!(
                hc_output_merge(&c, &[1.0], &[1.0], &[1.0]),
                Err(HcError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn refuses_bad_eps() {
        for eps in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let c = HcConfig { eps, ..cfg() };
            assert!(
                matches!(c.validate(), Err(HcError::InvalidConfig(_))),
                "eps={eps} must be refused"
            );
        }
        assert!(cfg().validate().is_ok());
    }

    #[test]
    fn expand_refuses_ragged_length_and_non_finite() {
        let c = cfg();
        assert!(matches!(
            hc_expand_input(&c, &[1.0; 4]),
            Err(HcError::LengthMismatch { .. })
        ));
        assert_eq!(
            hc_expand_input(&c, &[1.0, f32::NAN, 0.0]),
            Err(HcError::NonFiniteInput)
        );
    }

    #[test]
    fn pre_mix_refuses_every_length_mismatch() {
        let c = cfg();
        let streams = streams_1();
        let alpha = [0.25; S];
        let beta = identity(S);
        assert!(matches!(
            hc_pre_mix(&c, &streams[..S * D - 1], &alpha, &beta),
            Err(HcError::LengthMismatch { .. })
        ));
        assert!(matches!(
            hc_pre_mix(&c, &streams, &alpha[..S - 1], &beta),
            Err(HcError::LengthMismatch { .. })
        ));
        assert!(matches!(
            hc_pre_mix(&c, &streams, &alpha, &beta[..S * S - 1]),
            Err(HcError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn pre_mix_refuses_every_non_finite_input() {
        let c = cfg();
        let mut streams = streams_1();
        let alpha = [0.25; S];
        let beta = identity(S);
        assert_eq!(hc_pre_mix(&c, &streams, &alpha, &beta).map(|_| ()), Ok(()));
        streams[0] = f32::INFINITY;
        assert_eq!(
            hc_pre_mix(&c, &streams, &alpha, &beta),
            Err(HcError::NonFiniteInput)
        );
        streams[0] = 1.0;
        let mut bad_alpha = alpha;
        bad_alpha[1] = f32::NAN;
        assert_eq!(
            hc_pre_mix(&c, &streams, &bad_alpha, &beta),
            Err(HcError::NonFiniteInput)
        );
        let mut bad_beta = beta.clone();
        bad_beta[2] = f32::NEG_INFINITY;
        assert_eq!(
            hc_pre_mix(&c, &streams, &alpha, &bad_beta),
            Err(HcError::NonFiniteInput)
        );
    }

    #[test]
    fn post_inject_refuses_mismatch_and_leaves_mixed_untouched() {
        let c = cfg();
        let original = streams_1();
        let branch = [1.0f32; D];
        let alpha = [1.0f32; S];
        let mut m = original.clone();
        assert!(matches!(
            hc_post_inject(&c, &mut m, &branch[..D - 1], &alpha),
            Err(HcError::LengthMismatch { .. })
        ));
        assert!(matches!(
            hc_post_inject(&c, &mut m, &branch, &alpha[..S - 1]),
            Err(HcError::LengthMismatch { .. })
        ));
        assert!(matches!(
            hc_post_inject(&c, &mut m[..S * D - 1], &branch, &alpha),
            Err(HcError::LengthMismatch { .. })
        ));
        assert_eq!(m, original, "a refused call must not write");
    }

    #[test]
    fn post_inject_refuses_every_non_finite_input() {
        let c = cfg();
        let branch = [1.0f32; D];
        let alpha = [1.0f32; S];
        let mut m = streams_1();
        m[3] = f32::NAN;
        assert_eq!(
            hc_post_inject(&c, &mut m, &branch, &alpha),
            Err(HcError::NonFiniteInput)
        );
        let mut m = streams_1();
        let mut bad_branch = branch;
        bad_branch[0] = f32::INFINITY;
        assert_eq!(
            hc_post_inject(&c, &mut m, &bad_branch, &alpha),
            Err(HcError::NonFiniteInput)
        );
        let mut bad_alpha = alpha;
        bad_alpha[0] = f32::NAN;
        assert_eq!(
            hc_post_inject(&c, &mut m, &branch, &bad_alpha),
            Err(HcError::NonFiniteInput)
        );
    }

    #[test]
    fn output_merge_refuses_length_and_non_finite() {
        let c = cfg();
        let s = streams_1();
        let merge = [0.25f32; S];
        let w = [1.0f32; D];
        assert!(matches!(
            hc_output_merge(&c, &s, &merge[..S - 1], &w),
            Err(HcError::LengthMismatch { .. })
        ));
        assert!(matches!(
            hc_output_merge(&c, &s, &merge, &w[..D - 1]),
            Err(HcError::LengthMismatch { .. })
        ));
        assert!(matches!(
            hc_output_merge(&c, &s[..S * D - 1], &merge, &w),
            Err(HcError::LengthMismatch { .. })
        ));
        let mut bad_s = s.clone();
        bad_s[0] = f32::NAN;
        assert_eq!(
            hc_output_merge(&c, &bad_s, &merge, &w),
            Err(HcError::NonFiniteInput)
        );
        let mut bad_m = merge;
        bad_m[0] = f32::INFINITY;
        assert_eq!(
            hc_output_merge(&c, &s, &bad_m, &w),
            Err(HcError::NonFiniteInput)
        );
        let mut bad_w = w;
        bad_w[0] = f32::NAN;
        assert_eq!(
            hc_output_merge(&c, &s, &merge, &bad_w),
            Err(HcError::NonFiniteInput)
        );
    }
}
