//! Actionable 4-Tier Screening Gate (`Tier 0 -> Tier 1 -> Tier 2 -> Tier 3`, `T18d`).

use crate::error::{AprenderError, Result};

/// Candidate telemetry input for the 4-Tier Screening Gate (`T18d`).
#[derive(Debug, Clone, PartialEq)]
pub struct ScreeningCandidate {
    pub saturated_regime: bool,
    pub opkl_steps: usize,
    pub ffn_donors: usize,
    pub donor_count: usize,
    pub nope_donors: usize,
    pub strict_zero_donor: bool,
    pub forbid_nope_donors: bool,
    pub forbid_opkl: bool,
    pub require_tier2_on_saturated: bool,
    pub silent_fallback_pct: f64,
    pub file_type_valid: bool,
    pub size_bytes: u64,
    pub max_size_bytes: u64,
    pub zero_leak_verified: bool,
    pub native_template_delimiters_verified: bool,
    pub matrix_win_rate: Option<f64>,
    pub step0_top1_match_ok: bool,
    pub max_lp_diff: f64,
    pub kl_improves_all: bool,
    pub fineweb_kl_regressed: bool,
    pub harmony_kl_regressed: bool,
    pub margin_regressed: bool,
    pub fw_max: Option<f64>,
    pub max_fw_max: Option<f64>,
    pub beta_top10_delta: f64,
    pub ood_measured: bool,
    pub ood_nonreg: bool,
    pub loops_ok: bool,
    pub canary_runaways_ok: bool,
    pub censored: bool,
}

impl Default for ScreeningCandidate {
    /// Fail-closed default: all verification gates start unverified (`false`),
    /// so an unpopulated candidate is rejected until evidence is explicitly recorded.
    fn default() -> Self {
        Self {
            saturated_regime: true,
            opkl_steps: 0,
            ffn_donors: 0,
            donor_count: 0,
            nope_donors: 0,
            strict_zero_donor: false,
            forbid_nope_donors: false,
            forbid_opkl: false,
            require_tier2_on_saturated: true,
            silent_fallback_pct: 0.0,
            file_type_valid: false,
            size_bytes: 0,
            max_size_bytes: 0,
            zero_leak_verified: false,
            native_template_delimiters_verified: false,
            matrix_win_rate: None,
            step0_top1_match_ok: false,
            max_lp_diff: 0.0,
            kl_improves_all: false,
            fineweb_kl_regressed: false,
            harmony_kl_regressed: false,
            margin_regressed: false,
            fw_max: None,
            max_fw_max: None,
            beta_top10_delta: 0.0,
            ood_measured: false,
            ood_nonreg: false,
            loops_ok: false,
            canary_runaways_ok: false,
            censored: false,
        }
    }
}

/// Decision emitted by the 4-Tier Screening Gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScreeningVerdict {
    /// Candidate cleared all structural, surrogate, and stress gates for Tier 3 promotion.
    Promote,
    /// Candidate violated a hard structural, surrogate, or stress gate and is rejected.
    Reject,
    /// Candidate passed Tier 0 and Tier 1 but requires live Tier 2 OOD rollout before promotion.
    HoldForLive,
}

fn validate_screening_telemetry(cand: &ScreeningCandidate) -> Result<()> {
    for (name, val) in [
        ("silent_fallback_pct", cand.silent_fallback_pct),
        ("max_lp_diff", cand.max_lp_diff),
        ("beta_top10_delta", cand.beta_top10_delta),
    ] {
        if !val.is_finite() {
            return Err(AprenderError::InvalidHyperparameter {
                param: name.to_string(),
                value: val.to_string(),
                constraint: "finite value".to_string(),
            });
        }
    }
    if let Some(wr) = cand.matrix_win_rate {
        if !wr.is_finite() {
            return Err(AprenderError::InvalidHyperparameter {
                param: "matrix_win_rate".to_string(),
                value: wr.to_string(),
                constraint: "finite value".to_string(),
            });
        }
    }
    if let (Some(fw), Some(max_fw)) = (cand.fw_max, cand.max_fw_max) {
        if !fw.is_finite() || !max_fw.is_finite() {
            return Err(AprenderError::InvalidHyperparameter {
                param: "fw_max/max_fw_max".to_string(),
                value: format!("({fw}, {max_fw})"),
                constraint: "finite values".to_string(),
            });
        }
    }
    Ok(())
}

fn passes_tier0_structural(cand: &ScreeningCandidate) -> bool {
    // Law #2: zero silent fallbacks (reject any > 0.0 or negative percentage).
    let basic_ok = !(cand.forbid_opkl && cand.opkl_steps > 0)
        && cand.silent_fallback_pct == 0.0
        && cand.file_type_valid
        && cand.size_bytes <= cand.max_size_bytes
        && cand.zero_leak_verified
        && cand.native_template_delimiters_verified;
    if !basic_ok {
        return false;
    }
    if !cand.saturated_regime {
        return true;
    }
    let donors_ok = cand.ffn_donors == 0
        && !(cand.strict_zero_donor && cand.donor_count > 0)
        && !(cand.forbid_nope_donors && cand.nope_donors > 0);
    let win_rate_ok = cand.matrix_win_rate.map_or(true, |wr| wr >= 0.95);
    donors_ok && win_rate_ok
}

fn passes_tier1_surrogate(cand: &ScreeningCandidate) -> bool {
    let core_ok = cand.step0_top1_match_ok
        && cand.max_lp_diff <= 0.05
        && cand.kl_improves_all
        && !cand.fineweb_kl_regressed
        && !cand.harmony_kl_regressed
        && !cand.margin_regressed
        && cand.beta_top10_delta >= -0.010;
    let fw_ok = match (cand.fw_max, cand.max_fw_max) {
        (Some(fw), Some(max_fw)) => fw <= max_fw,
        _ => true,
    };
    core_ok && fw_ok
}

/// Evaluate the actionable 4-Tier Screening Gate (`Tier 0 -> Tier 1 -> Tier 2 -> Tier 3`).
///
/// # Errors
/// Returns an error if any numeric telemetry field is non-finite.
pub fn evaluate_four_tier_screening_gate(cand: &ScreeningCandidate) -> Result<ScreeningVerdict> {
    validate_screening_telemetry(cand)?;

    if !passes_tier0_structural(cand) || !passes_tier1_surrogate(cand) {
        return Ok(ScreeningVerdict::Reject);
    }
    if !cand.canary_runaways_ok || cand.censored || !cand.loops_ok {
        return Ok(ScreeningVerdict::Reject);
    }

    let requires_live =
        cand.saturated_regime && (cand.opkl_steps > 0 || cand.require_tier2_on_saturated);
    if requires_live && !cand.ood_measured {
        return Ok(ScreeningVerdict::HoldForLive);
    }
    if cand.ood_measured && !cand.ood_nonreg {
        return Ok(ScreeningVerdict::Reject);
    }

    Ok(ScreeningVerdict::Promote)
}
