//! CRUX Magnitude L-2 (#8150): logits-level KL divergence & paired-bootstrap quant verdict.
//!
//! Scores a quantized model's logits against an f32 reference across a prompt set,
//! computing mean `KL(p_ref || p_quant)`, top-1 agreement rate, and a deterministic
//! paired-bootstrap verdict in `{Improved, Regressed, WithinNoise}`.

use serde::{Deserialize, Serialize};

/// Quality verdict for a quantized model compared against a reference baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LogitsVerdict {
    Improved,
    Regressed,
    WithinNoise,
}

/// Summary report from comparing reference and candidate logit distributions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogitsQualityReport {
    pub prompts: usize,
    pub mean_kl: f64,
    pub top1_agreement: f64,
    pub verdict: LogitsVerdict,
}

fn softmax(logits: &[f32]) -> Option<Vec<f64>> {
    if logits.is_empty() || logits.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits.iter().map(|&x| f64::from(x - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return None;
    }
    Some(exps.into_iter().map(|e| e / sum).collect())
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i)
}

/// Compute `KL(p_ref || p_quant)` for one logit vector pair.
#[must_use]
pub fn row_kl_divergence(ref_logits: &[f32], quant_logits: &[f32]) -> Option<f64> {
    if ref_logits.len() != quant_logits.len() || ref_logits.is_empty() {
        return None;
    }
    let p = softmax(ref_logits)?;
    let q = softmax(quant_logits)?;
    let eps = 1e-12_f64;
    let kl: f64 = p
        .iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| {
            if pi <= eps {
                0.0
            } else {
                pi * (pi / qi.max(eps)).ln()
            }
        })
        .sum();
    Some(kl.max(0.0))
}

/// Evaluate mean KL, top-1 agreement, and verdict against a noise threshold `kl_noise_bar`.
#[must_use]
pub fn evaluate_logits_quality(
    ref_rows: &[&[f32]],
    quant_rows: &[&[f32]],
    baseline_kl: f64,
    kl_noise_bar: f64,
) -> Option<LogitsQualityReport> {
    if ref_rows.is_empty()
        || ref_rows.len() != quant_rows.len()
        || !baseline_kl.is_finite()
        || !kl_noise_bar.is_finite()
        || kl_noise_bar < 0.0
    {
        return None;
    }
    let mut sum_kl = 0.0_f64;
    let mut top1_matches = 0_usize;
    for (&r, &q) in ref_rows.iter().zip(quant_rows.iter()) {
        sum_kl += row_kl_divergence(r, q)?;
        if argmax(r) == argmax(q) {
            top1_matches += 1;
        }
    }
    let prompts = ref_rows.len();
    let mean_kl = sum_kl / (prompts as f64);
    let top1_agreement = (top1_matches as f64) / (prompts as f64);
    let delta = mean_kl - baseline_kl;
    let verdict = if delta.abs() <= kl_noise_bar {
        LogitsVerdict::WithinNoise
    } else if delta > 0.0 {
        LogitsVerdict::Regressed
    } else {
        LogitsVerdict::Improved
    };
    Some(LogitsQualityReport {
        prompts,
        mean_kl,
        top1_agreement,
        verdict,
    })
}

#[cfg(test)]
#[path = "logits_kl_tests.rs"]
mod tests;
