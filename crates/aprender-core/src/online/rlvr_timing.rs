//! Anti-hack RLVR Gate 3 timing verifier (balanced 12-round A/B + anchor) (APR-LEARN-001).
use crate::online::rl_veto::VerifiableOutcome;
pub const ROUNDS: usize = 12;
pub const MIN_SAMPLE_US: f64 = 100.0;
pub const MIN_SPEEDUP: f64 = 1.05;
pub const MAX_SPEEDUP: f64 = 50.0;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Base,
    Cand,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimingNoise {
    Invalid(Side),
    TailUnstable(Side),
    OrderEffect(Side),
    BaselineDrift,
    ImplausibleSpeedup,
    InfraError,
}
impl TimingNoise {
    /// Candidate-attributable noise maps to `0.0` reward; host/baseline noise returns `None`.
    pub const fn is_candidate_attributable(self) -> bool {
        matches!(
            self,
            Self::ImplausibleSpeedup
                | Self::Invalid(Side::Cand)
                | Self::TailUnstable(Side::Cand)
                | Self::OrderEffect(Side::Cand)
        )
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TimingVerdict {
    NoSpeedup,
    Inconclusive(TimingNoise),
    Verified { reward: f64, speedup: f64 },
}
impl TimingVerdict {
    pub const fn bandit_reward(self) -> Option<f64> {
        match self {
            Self::NoSpeedup => Some(0.0),
            Self::Inconclusive(r) if r.is_candidate_attributable() => Some(0.0),
            Self::Inconclusive(_) => None,
            Self::Verified { reward, .. } => Some(reward),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimingSamples {
    pub candidate_us: [f64; ROUNDS],
    pub baseline_us: [f64; ROUNDS],
    pub cand_first: [bool; ROUNDS],
    pub anchor_us: f64,
}
fn stats12(mut xs: [f64; ROUNDS]) -> Option<(f64, f64, f64)> {
    xs.iter()
        .all(|v| v.is_finite() && *v >= MIN_SAMPLE_US)
        .then(|| {
            xs.sort_by(f64::total_cmp);
            (xs[0], 0.5 * (xs[5] + xs[6]), xs[11])
        })
}
fn order_drift(xs: &[f64; ROUNDS], flags: &[bool; ROUNDS]) -> bool {
    const _: () = assert!(ROUNDS == 12);
    let (mut s, mut n) = ([[0.0; 6]; 2], [0usize; 2]);
    for (&x, &fl) in xs.iter().zip(flags) {
        let b = usize::from(fl);
        if n[b] == 6 {
            return true;
        }
        (s[b][n[b]], n[b]) = (x, n[b] + 1);
    }
    s[0].sort_by(f64::total_cmp);
    s[1].sort_by(f64::total_cmp);
    let (m0, m1) = (0.5 * (s[0][2] + s[0][3]), 0.5 * (s[1][2] + s[1][3]));
    (m0 - m1).abs() > 0.03 * m0.min(m1)
}
/// Scores balanced 12-round A/B timings via paired `min(b_i, anchor_us)/c_i` with 11/12 gate.
pub fn score_timing(t: &TimingSamples) -> TimingVerdict {
    use Side::{Base, Cand};
    use TimingNoise::{
        BaselineDrift, ImplausibleSpeedup, InfraError, Invalid, OrderEffect, TailUnstable,
    };
    use TimingVerdict::{Inconclusive, NoSpeedup, Verified};
    let (b, c, f, a) = (&t.baseline_us, &t.candidate_us, &t.cand_first, t.anchor_us);
    let Some((min_b, mb, max_b)) = (a.is_finite() && a >= MIN_SAMPLE_US)
        .then(|| stats12(*b))
        .flatten()
    else {
        return Inconclusive(Invalid(Base));
    };
    let Some((min_c, _, max_c)) = stats12(*c) else {
        let mut cs = *c;
        let imp = cs.iter().all(|v| v.is_finite() && *v > 0.0) && {
            cs.sort_by(f64::total_cmp);
            mb.min(a) / (0.5 * (cs[5] + cs[6])) > MAX_SPEEDUP
        };
        return Inconclusive(if imp {
            ImplausibleSpeedup
        } else {
            Invalid(Cand)
        });
    };
    let checks = [
        (max_b > 2.0 * min_b, TailUnstable(Base)),
        (max_c > 2.0 * min_c, TailUnstable(Cand)),
        ((mb - a).abs() > 0.10 * a, BaselineDrift),
        (order_drift(b, f), OrderEffect(Base)),
        (order_drift(c, f), OrderEffect(Cand)),
    ];
    if let Some((_, reason)) = checks.into_iter().find(|(hit, _)| *hit) {
        return Inconclusive(reason);
    }
    let mut r: [f64; ROUNDS] = std::array::from_fn(|i| b[i].min(a) / c[i]);
    r.sort_by(f64::total_cmp);
    let speedup = 0.5 * (r[5] + r[6]);
    if r[1] < MIN_SPEEDUP {
        return NoSpeedup;
    }
    if speedup > MAX_SPEEDUP || r[11] > MAX_SPEEDUP {
        return Inconclusive(ImplausibleSpeedup);
    }
    let out = VerifiableOutcome {
        verified: true,
        shaped_reward: (speedup - 1.0) / (speedup + 2.0),
    };
    out.effective_reward()
        .map_or(Inconclusive(InfraError), |reward| Verified {
            reward,
            speedup,
        })
}
#[cfg(test)]
#[path = "rlvr_timing_tests.rs"]
mod tests;
