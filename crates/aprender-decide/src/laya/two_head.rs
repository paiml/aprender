//! Two-head hierarchical (`family` -> `style`) calibration, poisoning detection,
//! anti-collusion anchor gating, and self-contained `decide-apr-v1` artifact packing
//! for Laya decision models.
//!
//! Pure Rust, zero `unsafe`, zero extra dependencies.

use super::temperature::{clamp_temperature, softmax_t, TEMP_MAX, TEMP_MIN};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Magic header for `decide-apr-v1` v2 binary artifacts.
pub const APR_MAGIC: &[u8; 4] = b"APR\0";
/// Container format version for `decide-apr-v1` binary artifacts.
pub const APR_FORMAT_VERSION: u32 = 2;
/// Maximum allowed metadata JSON payload size (1 MiB).
pub const MAX_TWO_HEAD_META_BYTES: usize = 1_048_576;
/// Fixed 16-byte little-endian binary header size.
pub const APR_HEADER_BYTES: usize = 16;
/// 95% two-sided normal quantile (`Phi^{-1}(0.975)`) for Wilson score lower bounds.
pub const WILSON_Z_95: f64 = 1.959_963_984_540_054;
/// Default precision target for per-class selective classification thresholds.
pub const DEFAULT_TARGET_PRECISION: f64 = 0.95;
/// Default minimum calibration samples required to fit a per-class threshold.
pub const DEFAULT_MIN_CLASS_SAMPLES: usize = 25;
/// Default minimum calibration samples required to fit a per-family temperature.
pub const DEFAULT_MIN_FAMILY_SAMPLES: usize = 50;
/// Default confidence threshold (`pi_chosen > 0.9`) for poisoning contradiction checks.
pub const DEFAULT_POISONING_CONF_THRESHOLD: f32 = 0.9;
/// Default maximum tolerated contradiction rate (`5%`) before blocking promotion.
pub const DEFAULT_MAX_POISONING_RATE: f64 = 0.05;
/// Default maximum allowed style coverage loss across candidate promotions.
pub const DEFAULT_MAX_COVERAGE_LOSS: usize = 2;

/// Schema identifier pinned inside `decide-apr-v1` artifacts.
pub const DECIDE_APR_SCHEMA: &str = "decide-apr-v1";
/// Schema version pinned inside `decide-apr-v1` artifacts.
pub const DECIDE_APR_SCHEMA_VERSION: u32 = 1;

/// Refusal reasons for two-head calibration, gating, packing, and verification.
#[derive(Debug, Clone, PartialEq)]
pub enum TwoHeadError {
    /// Input parameter or data slice violated a mathematical or domain invariant.
    InvalidInput(String),
    /// Binary container header, length, or CRC32 check failed.
    InvalidContainer(String),
    /// JSON metadata serialization or deserialization failed.
    InvalidMetadata(String),
    /// Artifact `criteria_sha256` did not match the caller's pinned registry digest.
    CriteriaHashMismatch {
        /// Digest expected by the caller.
        expected: String,
        /// Digest embedded inside the artifact.
        observed: String,
    },
}

impl fmt::Display for TwoHeadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "laya two-head invalid input: {msg}"),
            Self::InvalidContainer(msg) => write!(f, "laya two-head invalid container: {msg}"),
            Self::InvalidMetadata(msg) => write!(f, "laya two-head invalid metadata: {msg}"),
            Self::CriteriaHashMismatch { expected, observed } => write!(
                f,
                "laya two-head criteria_sha256 mismatch: expected {expected}, observed {observed}"
            ),
        }
    }
}

impl std::error::Error for TwoHeadError {}

/// One held-out calibration observation for per-class threshold fitting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationSample {
    /// Predicted class index in `0..num_classes`.
    pub predicted_class: usize,
    /// Calibrated probability assigned to `predicted_class` in `[0.0, 1.0]`.
    pub prob: f32,
    /// Whether the prediction matched the verified ground-truth label.
    pub is_correct: bool,
}

/// One held-out calibration observation for per-family temperature scaling.
#[derive(Debug, Clone, PartialEq)]
pub struct FamilyCalibrationRow {
    /// Coarse family name this sample belongs to.
    pub family: String,
    /// Raw pre-temperature logits for the candidate options.
    pub logits: Vec<f32>,
    /// Ground-truth target index within `logits`.
    pub target_idx: usize,
}

/// One candidate-retrain row evaluated by the poisoning contradiction detector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoisoningRow {
    /// Champion's probability `pi_chosen` for the logged action.
    pub chosen_prob: f32,
    /// Whether the incoming label contradicts the current champion.
    pub contradicts_champion: bool,
}

/// Summary returned by [`check_poisoning_rate`].
#[derive(Debug, Clone, PartialEq)]
pub struct PoisoningReport {
    /// Total rows inspected.
    pub total: usize,
    /// Rows with `chosen_prob > high_conf_threshold`.
    pub high_conf_checked: usize,
    /// High-confidence rows that contradicted the champion.
    pub contradictions: usize,
    /// `contradictions / high_conf_checked` (`0.0` when `high_conf_checked == 0`).
    pub contradiction_rate: f64,
    /// `true` when `contradiction_rate > max_contradiction_rate` (promotion blocked).
    pub blocked: bool,
}

/// Inputs to the frozen-anchor anti-collusion promotion gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorGateInput {
    /// Baseline champion agreement on the frozen anchor set in `[0.0, 1.0]`.
    pub baseline_anchor_agreement: f64,
    /// Candidate agreement on the frozen anchor set in `[0.0, 1.0]`.
    pub candidate_anchor_agreement: f64,
    /// Baseline Stage-2 critic rejection rate in `[0.0, 1.0]`.
    pub baseline_stage2_rejection: f64,
    /// Candidate Stage-2 critic rejection rate in `[0.0, 1.0]`.
    pub candidate_stage2_rejection: f64,
    /// Number of styles in `predicted` under the baseline champion.
    pub baseline_coverage: usize,
    /// Number of styles in `predicted` under the candidate.
    pub candidate_coverage: usize,
    /// Maximum tolerated drop in `predicted` style count.
    pub max_coverage_loss: usize,
}

/// Decision returned by [`check_frozen_anchor_gate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorGateDecision {
    /// `true` when the candidate clears both anti-collusion and coverage gates.
    pub approved: bool,
    /// Human-readable audit rationale.
    pub reason: String,
}

/// Self-contained `decide-apr-v1` two-head metadata payload serialized inside `.apr`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TwoHeadMetadata {
    /// Schema identifier (`"decide-apr-v1"`).
    pub schema: String,
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Model type (`"decide"`).
    pub model_type: String,
    /// Decision method (`"laya"`).
    pub method: String,
    /// Semantic or git-derived model version string.
    pub model_version: String,
    /// Deterministic training recipe identifier.
    pub recipe_id: String,
    /// Ordered unique style criteria identifiers (`>= 2`).
    pub criteria: Vec<String>,
    /// Ordered unique coarse family identifiers (non-empty).
    pub families: Vec<String>,
    /// Mapping from each style criterion ID to its coarse family ID.
    pub style_to_family: BTreeMap<String, String>,
    /// Styles meeting the `predicted` sample floor (`>= 25` verified films).
    pub predicted_styles: Vec<String>,
    /// Styles below the `predicted` sample floor (routed via family + fallback).
    pub cold_styles: Vec<String>,
    /// Per-class Wilson precision-targeted thresholds aligned with `criteria`.
    pub thresholds: Vec<f32>,
    /// Per-family calibrated temperatures in `[0.5, 5.0]` (`1.0` for cold families).
    pub family_temperatures: BTreeMap<String, f32>,
    /// Frozen training class prior `pi_c` aligned with `criteria`.
    pub class_prior: Vec<f32>,
    /// Logit adjustment strength `tau >= 0.0`.
    pub logit_adjustment_tau: f32,
    /// 64-char lowercase SHA-256 hex digest of the pinned criteria registry.
    pub criteria_sha256: String,
    /// Optional sparse feature vocabulary for linear/hybrid fallback heads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_vocab: Option<Vec<String>>,
    /// Optional family-head linear weights `[families][features]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family_weights: Option<Vec<Vec<f32>>>,
    /// Optional style-head linear weights `[criteria][features]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style_weights: Option<Vec<Vec<f32>>>,
}

/// Wilson score lower bound for binomial precision `successes / total` at quantile `z`.
///
/// Returns `0.0` when `total == 0` or `successes > total` or `z` is non-finite/negative.
#[must_use]
pub fn wilson_lower_bound(successes: usize, total: usize, z: f64) -> f64 {
    if total == 0 || successes > total || !z.is_finite() || z < 0.0 {
        return 0.0;
    }
    let n = total as f64;
    let p = (successes as f64) / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let rad = (p * (1.0 - p) / n + z2 / (4.0 * n * n)).max(0.0).sqrt();
    ((center - z * rad) / denom).clamp(0.0, 1.0)
}

/// Fit per-class selective classification thresholds `t_c` as the smallest threshold
/// achieving `wilson_lower_bound(tp, predicted, WILSON_Z_95) >= target_precision`.
///
/// Cold classes (`count < min_samples`) and classes that never reach `target_precision`
/// fail closed with `t_c = 1.0`.
///
/// # Errors
///
/// Returns [`TwoHeadError::InvalidInput`] on empty `num_classes`, out-of-range
/// `target_precision`, out-of-range sample class indices, or non-finite/out-of-range
/// sample probabilities.
pub fn fit_per_class_thresholds(
    num_classes: usize,
    samples: &[CalibrationSample],
    target_precision: f64,
    min_samples: usize,
) -> Result<Vec<f32>, TwoHeadError> {
    if num_classes == 0 {
        return Err(TwoHeadError::InvalidInput(
            "num_classes must be positive".into(),
        ));
    }
    if !target_precision.is_finite() || target_precision <= 0.0 || target_precision > 1.0 {
        return Err(TwoHeadError::InvalidInput(format!(
            "target_precision must be in (0.0, 1.0], got {target_precision}"
        )));
    }
    let mut per_class: Vec<Vec<(f32, bool)>> = vec![Vec::new(); num_classes];
    for (idx, s) in samples.iter().enumerate() {
        if s.predicted_class >= num_classes {
            return Err(TwoHeadError::InvalidInput(format!(
                "sample {idx} predicted_class {} >= num_classes {num_classes}",
                s.predicted_class
            )));
        }
        if !s.prob.is_finite() || !(0.0..=1.0).contains(&s.prob) {
            return Err(TwoHeadError::InvalidInput(format!(
                "sample {idx} prob {} must be finite in [0.0, 1.0]",
                s.prob
            )));
        }
        per_class[s.predicted_class].push((s.prob, s.is_correct));
    }

    let mut thresholds = Vec::with_capacity(num_classes);
    for mut rows in per_class {
        thresholds.push(fit_single_class_threshold(
            &mut rows,
            target_precision,
            min_samples,
        ));
    }
    Ok(thresholds)
}

fn fit_single_class_threshold(
    rows: &mut [(f32, bool)],
    target_precision: f64,
    min_samples: usize,
) -> f32 {
    if rows.len() < min_samples || rows.is_empty() {
        return 1.0;
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best: Option<f32> = None;
    let mut tp = 0usize;
    let mut i = 0usize;
    while i < rows.len() {
        let p_val = rows[i].0;
        while i < rows.len() && rows[i].0.to_bits() == p_val.to_bits() {
            if rows[i].1 {
                tp += 1;
            }
            i += 1;
        }
        let lb = wilson_lower_bound(tp, i, WILSON_Z_95);
        if lb >= target_precision {
            best = Some(p_val);
        }
    }
    best.unwrap_or(1.0)
}

/// Apply class-prior logit adjustment `z'_c = z_c - tau * ln(pi_c)`.
///
/// # Errors
///
/// Returns [`TwoHeadError::InvalidInput`] on length mismatch, empty input,
/// non-finite/negative `tau`, non-finite logits, or non-positive/non-finite priors.
pub fn apply_logit_adjustment(
    logits: &[f32],
    class_prior: &[f32],
    tau: f32,
) -> Result<Vec<f32>, TwoHeadError> {
    if logits.is_empty() || logits.len() != class_prior.len() {
        return Err(TwoHeadError::InvalidInput(format!(
            "logits len ({}) must be non-empty and match class_prior len ({})",
            logits.len(),
            class_prior.len()
        )));
    }
    if !tau.is_finite() || tau < 0.0 {
        return Err(TwoHeadError::InvalidInput(format!(
            "tau must be finite and >= 0.0, got {tau}"
        )));
    }
    let mut adjusted = Vec::with_capacity(logits.len());
    for (i, (&z, &pi)) in logits.iter().zip(class_prior.iter()).enumerate() {
        if !z.is_finite() {
            return Err(TwoHeadError::InvalidInput(format!(
                "logit[{i}] is not finite: {z}"
            )));
        }
        if !pi.is_finite() || pi <= 0.0 {
            return Err(TwoHeadError::InvalidInput(format!(
                "class_prior[{i}] must be finite and > 0.0, got {pi}"
            )));
        }
        let delta = f64::from(tau) * f64::from(pi).ln();
        adjusted.push((f64::from(z) - delta) as f32);
    }
    Ok(adjusted)
}

/// Fit per-family temperature scalars in `[0.5, 5.0]` by minimizing held-out NLL.
///
/// Families with fewer than `min_samples` rows receive the neutral fallback `1.0`
/// (cold families are never over-fitted).
///
/// # Errors
///
/// Returns [`TwoHeadError::InvalidInput`] if `families` is empty or any row has
/// empty/non-finite logits or an out-of-range `target_idx`.
pub fn fit_per_family_temperatures(
    families: &[String],
    rows: &[FamilyCalibrationRow],
    min_samples: usize,
) -> Result<BTreeMap<String, f32>, TwoHeadError> {
    if families.is_empty() {
        return Err(TwoHeadError::InvalidInput(
            "families must be non-empty".into(),
        ));
    }
    let mut grouped: BTreeMap<&str, Vec<&FamilyCalibrationRow>> = BTreeMap::new();
    for fam in families {
        grouped.entry(fam.as_str()).or_default();
    }
    for (idx, row) in rows.iter().enumerate() {
        validate_family_row(idx, row)?;
        if let Some(bucket) = grouped.get_mut(row.family.as_str()) {
            bucket.push(row);
        }
    }

    let mut out = BTreeMap::new();
    for fam in families {
        let bucket = grouped.get(fam.as_str()).map_or(&[][..], Vec::as_slice);
        let temp = if bucket.len() < min_samples {
            1.0_f32
        } else {
            fit_temperature_golden_section(bucket)
        };
        out.insert(fam.clone(), temp);
    }
    Ok(out)
}

fn validate_family_row(idx: usize, row: &FamilyCalibrationRow) -> Result<(), TwoHeadError> {
    if row.logits.is_empty() {
        return Err(TwoHeadError::InvalidInput(format!(
            "family row {idx} has empty logits"
        )));
    }
    if row.target_idx >= row.logits.len() {
        return Err(TwoHeadError::InvalidInput(format!(
            "family row {idx} target_idx {} >= logits len {}",
            row.target_idx,
            row.logits.len()
        )));
    }
    if row.logits.iter().any(|v| !v.is_finite()) {
        return Err(TwoHeadError::InvalidInput(format!(
            "family row {idx} contains non-finite logits"
        )));
    }
    Ok(())
}

fn mean_nll(rows: &[&FamilyCalibrationRow], t: f64) -> f64 {
    let tf = clamp_temperature(t) as f32;
    let mut sum = 0.0_f64;
    for row in rows {
        let probs = softmax_t(&row.logits, tf);
        let p = f64::from(probs[row.target_idx]).max(1e-12);
        sum -= p.ln();
    }
    sum / (rows.len().max(1) as f64)
}

fn fit_temperature_golden_section(rows: &[&FamilyCalibrationRow]) -> f32 {
    let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut lo = TEMP_MIN;
    let mut hi = TEMP_MAX;
    let mut c = hi - inv_phi * (hi - lo);
    let mut d = lo + inv_phi * (hi - lo);
    let mut fc = mean_nll(rows, c);
    let mut fd = mean_nll(rows, d);

    for _ in 0..48 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - inv_phi * (hi - lo);
            fc = mean_nll(rows, c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + inv_phi * (hi - lo);
            fd = mean_nll(rows, d);
        }
    }
    clamp_temperature((lo + hi) * 0.5) as f32
}

/// Evaluate incoming retrain labels for high-confidence contradictions (`pi_chosen > 0.9`).
///
/// Blocks promotion when the contradiction rate exceeds `max_contradiction_rate` (default `0.05`).
///
/// # Errors
///
/// Returns [`TwoHeadError::InvalidInput`] on non-finite/out-of-range thresholds or probabilities.
pub fn check_poisoning_rate(
    rows: &[PoisoningRow],
    high_conf_threshold: f32,
    max_contradiction_rate: f64,
) -> Result<PoisoningReport, TwoHeadError> {
    if !high_conf_threshold.is_finite() || !(0.0..=1.0).contains(&high_conf_threshold) {
        return Err(TwoHeadError::InvalidInput(format!(
            "high_conf_threshold must be in [0.0, 1.0], got {high_conf_threshold}"
        )));
    }
    if !max_contradiction_rate.is_finite() || !(0.0..=1.0).contains(&max_contradiction_rate) {
        return Err(TwoHeadError::InvalidInput(format!(
            "max_contradiction_rate must be in [0.0, 1.0], got {max_contradiction_rate}"
        )));
    }
    let mut high_conf_checked = 0usize;
    let mut contradictions = 0usize;
    for (idx, row) in rows.iter().enumerate() {
        if !row.chosen_prob.is_finite() || !(0.0..=1.0).contains(&row.chosen_prob) {
            return Err(TwoHeadError::InvalidInput(format!(
                "poisoning row {idx} chosen_prob {} must be finite in [0.0, 1.0]",
                row.chosen_prob
            )));
        }
        if row.chosen_prob > high_conf_threshold {
            high_conf_checked += 1;
            if row.contradicts_champion {
                contradictions += 1;
            }
        }
    }
    let contradiction_rate = if high_conf_checked == 0 {
        0.0
    } else {
        (contradictions as f64) / (high_conf_checked as f64)
    };
    Ok(PoisoningReport {
        total: rows.len(),
        high_conf_checked,
        contradictions,
        contradiction_rate,
        blocked: contradiction_rate > max_contradiction_rate,
    })
}

/// Evaluate the anti-collusion frozen-anchor and coverage promotion gate.
///
/// Blocks promotion if:
/// - candidate anchor agreement regresses below baseline (especially if Stage-2 rejection
///   simultaneously dropped, indicating critic collusion), or
/// - predicted-style coverage drops by more than `max_coverage_loss` styles.
///
/// # Errors
///
/// Returns [`TwoHeadError::InvalidInput`] if any rate is non-finite or outside `[0.0, 1.0]`.
pub fn check_frozen_anchor_gate(
    input: &AnchorGateInput,
) -> Result<AnchorGateDecision, TwoHeadError> {
    for (name, val) in [
        ("baseline_anchor_agreement", input.baseline_anchor_agreement),
        (
            "candidate_anchor_agreement",
            input.candidate_anchor_agreement,
        ),
        ("baseline_stage2_rejection", input.baseline_stage2_rejection),
        (
            "candidate_stage2_rejection",
            input.candidate_stage2_rejection,
        ),
    ] {
        if !val.is_finite() || !(0.0..=1.0).contains(&val) {
            return Err(TwoHeadError::InvalidInput(format!(
                "{name} must be finite in [0.0, 1.0], got {val}"
            )));
        }
    }

    let coverage_loss = input
        .baseline_coverage
        .saturating_sub(input.candidate_coverage);
    if coverage_loss > input.max_coverage_loss {
        return Ok(AnchorGateDecision {
            approved: false,
            reason: format!(
                "coverage regressed by {coverage_loss} styles (limit {})",
                input.max_coverage_loss
            ),
        });
    }

    let anchor_regressed = input.candidate_anchor_agreement < input.baseline_anchor_agreement;
    let rejection_dropped = input.candidate_stage2_rejection < input.baseline_stage2_rejection;
    if anchor_regressed && rejection_dropped {
        return Ok(AnchorGateDecision {
            approved: false,
            reason: format!(
                "anti-collusion block: stage-2 rejection dropped ({:.4} -> {:.4}) while frozen anchor agreement regressed ({:.4} -> {:.4})",
                input.baseline_stage2_rejection,
                input.candidate_stage2_rejection,
                input.baseline_anchor_agreement,
                input.candidate_anchor_agreement
            ),
        });
    }
    if anchor_regressed {
        return Ok(AnchorGateDecision {
            approved: false,
            reason: format!(
                "frozen anchor agreement regressed ({:.4} -> {:.4})",
                input.baseline_anchor_agreement, input.candidate_anchor_agreement
            ),
        });
    }

    Ok(AnchorGateDecision {
        approved: true,
        reason: "frozen anchor agreement and style coverage verified".into(),
    })
}

/// Compute the reflected IEEE 802.3 CRC32 checksum of `bytes`.
#[must_use]
pub fn ieee_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320_u32 & mask);
        }
    }
    !crc
}

/// Compute the canonical lowercase hex SHA-256 digest of a newline-joined criteria list.
#[must_use]
pub fn compute_criteria_sha256(criteria: &[String]) -> String {
    let mut hasher = Sha256::new();
    for (i, c) in criteria.iter().enumerate() {
        if i > 0 {
            hasher.update(b"\n");
        }
        hasher.update(c.as_bytes());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

fn is_lower_hex_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Validate all schema, uniqueness, calibration, and digest invariants of [`TwoHeadMetadata`].
///
/// # Errors
///
/// Returns [`TwoHeadError::InvalidMetadata`] if any invariant fails.
pub fn validate_two_head_metadata(meta: &TwoHeadMetadata) -> Result<(), TwoHeadError> {
    if meta.schema != DECIDE_APR_SCHEMA {
        return Err(TwoHeadError::InvalidMetadata(format!(
            "schema must be {DECIDE_APR_SCHEMA}, got {}",
            meta.schema
        )));
    }
    if meta.schema_version != DECIDE_APR_SCHEMA_VERSION {
        return Err(TwoHeadError::InvalidMetadata(format!(
            "schema_version must be {DECIDE_APR_SCHEMA_VERSION}, got {}",
            meta.schema_version
        )));
    }
    if meta.model_type != "decide" || meta.method != "laya" {
        return Err(TwoHeadError::InvalidMetadata(format!(
            "expected model_type='decide' and method='laya', got '{}'/'{}'",
            meta.model_type, meta.method
        )));
    }
    if !is_lower_hex_sha256(&meta.criteria_sha256) {
        return Err(TwoHeadError::InvalidMetadata(
            "criteria_sha256 must be 64 lowercase hex characters".into(),
        ));
    }
    validate_criteria_and_families(meta)?;
    validate_calibration_vectors(meta)?;
    Ok(())
}

fn validate_criteria_and_families(meta: &TwoHeadMetadata) -> Result<(), TwoHeadError> {
    if meta.criteria.len() < 2 {
        return Err(TwoHeadError::InvalidMetadata(
            "criteria must contain at least 2 entries".into(),
        ));
    }
    let mut seen_criteria = BTreeSet::new();
    for c in &meta.criteria {
        if c.trim().is_empty() || !seen_criteria.insert(c.as_str()) {
            return Err(TwoHeadError::InvalidMetadata(format!(
                "criteria must be non-empty and unique; bad entry '{c}'"
            )));
        }
    }
    if meta.families.is_empty() {
        return Err(TwoHeadError::InvalidMetadata(
            "families must be non-empty".into(),
        ));
    }
    let fam_set: BTreeSet<&str> = meta.families.iter().map(String::as_str).collect();
    if fam_set.len() != meta.families.len() {
        return Err(TwoHeadError::InvalidMetadata(
            "families must be unique".into(),
        ));
    }
    for c in &meta.criteria {
        let Some(fam) = meta.style_to_family.get(c) else {
            return Err(TwoHeadError::InvalidMetadata(format!(
                "style_to_family missing criterion '{c}'"
            )));
        };
        if !fam_set.contains(fam.as_str()) {
            return Err(TwoHeadError::InvalidMetadata(format!(
                "style_to_family['{c}'] references unknown family '{fam}'"
            )));
        }
    }
    Ok(())
}

fn validate_calibration_vectors(meta: &TwoHeadMetadata) -> Result<(), TwoHeadError> {
    let k = meta.criteria.len();
    validate_thresholds(&meta.thresholds, k)?;
    validate_class_prior(&meta.class_prior, k)?;
    if !meta.logit_adjustment_tau.is_finite() || meta.logit_adjustment_tau < 0.0 {
        return Err(TwoHeadError::InvalidMetadata(
            "logit_adjustment_tau must be finite and >= 0.0".into(),
        ));
    }
    validate_family_temps(&meta.families, &meta.family_temperatures)
}

fn validate_thresholds(thresholds: &[f32], k: usize) -> Result<(), TwoHeadError> {
    if thresholds.len() != k {
        return Err(TwoHeadError::InvalidMetadata(format!(
            "thresholds len ({}) != criteria len ({k})",
            thresholds.len()
        )));
    }
    if thresholds
        .iter()
        .any(|t| !t.is_finite() || !(0.0..=1.0).contains(t))
    {
        return Err(TwoHeadError::InvalidMetadata(
            "all thresholds must be finite in [0.0, 1.0]".into(),
        ));
    }
    Ok(())
}

fn validate_class_prior(class_prior: &[f32], k: usize) -> Result<(), TwoHeadError> {
    if class_prior.len() != k {
        return Err(TwoHeadError::InvalidMetadata(format!(
            "class_prior len ({}) != criteria len ({k})",
            class_prior.len()
        )));
    }
    let mut prior_sum = 0.0_f64;
    for &p in class_prior {
        if !p.is_finite() || p <= 0.0 {
            return Err(TwoHeadError::InvalidMetadata(
                "all class_prior entries must be finite and > 0.0".into(),
            ));
        }
        prior_sum += f64::from(p);
    }
    if (prior_sum - 1.0).abs() > 1e-2 {
        return Err(TwoHeadError::InvalidMetadata(format!(
            "class_prior must sum to 1.0 (+/- 1e-2), got {prior_sum:.6}"
        )));
    }
    Ok(())
}

fn validate_family_temps(
    families: &[String],
    family_temperatures: &BTreeMap<String, f32>,
) -> Result<(), TwoHeadError> {
    for fam in families {
        let Some(&temp) = family_temperatures.get(fam) else {
            return Err(TwoHeadError::InvalidMetadata(format!(
                "family_temperatures missing family '{fam}'"
            )));
        };
        if !temp.is_finite() || f64::from(temp) < TEMP_MIN || f64::from(temp) > TEMP_MAX {
            return Err(TwoHeadError::InvalidMetadata(format!(
                "family_temperatures['{fam}'] = {temp} outside [{TEMP_MIN}, {TEMP_MAX}]"
            )));
        }
    }
    Ok(())
}

/// Pack validated [`TwoHeadMetadata`] into the 16-byte LE `APR\0` v2 + IEEE CRC32 binary format.
///
/// # Errors
///
/// Returns [`TwoHeadError`] if metadata validation fails, JSON serialization fails,
/// or the serialized payload exceeds [`MAX_TWO_HEAD_META_BYTES`].
pub fn pack_decide_apr_v2(meta: &TwoHeadMetadata) -> Result<Vec<u8>, TwoHeadError> {
    validate_two_head_metadata(meta)?;
    let json = serde_json::to_vec(meta)
        .map_err(|e| TwoHeadError::InvalidMetadata(format!("json encode failed: {e}")))?;
    if json.len() > MAX_TWO_HEAD_META_BYTES {
        return Err(TwoHeadError::InvalidContainer(format!(
            "metadata payload {} bytes exceeds cap {MAX_TWO_HEAD_META_BYTES}",
            json.len()
        )));
    }
    let meta_len = u32::try_from(json.len())
        .map_err(|_| TwoHeadError::InvalidContainer("metadata length overflows u32".into()))?;
    let crc = ieee_crc32(&json);

    let mut out = Vec::with_capacity(APR_HEADER_BYTES + json.len());
    out.extend_from_slice(APR_MAGIC);
    out.extend_from_slice(&APR_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&meta_len.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&json);
    Ok(out)
}

fn parse_apr_v2_header(bytes: &[u8]) -> Result<(usize, u32), TwoHeadError> {
    if bytes.len() < APR_HEADER_BYTES {
        return Err(TwoHeadError::InvalidContainer(format!(
            "artifact too short: {} bytes < {APR_HEADER_BYTES}",
            bytes.len()
        )));
    }
    if &bytes[0..4] != APR_MAGIC {
        return Err(TwoHeadError::InvalidContainer(
            "bad APR magic header".into(),
        ));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != APR_FORMAT_VERSION {
        return Err(TwoHeadError::InvalidContainer(format!(
            "unsupported APR format version {version}, expected {APR_FORMAT_VERSION}"
        )));
    }
    let meta_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if meta_len == 0 || meta_len > MAX_TWO_HEAD_META_BYTES {
        return Err(TwoHeadError::InvalidContainer(format!(
            "metadata length {meta_len} outside 1..={MAX_TWO_HEAD_META_BYTES}"
        )));
    }
    let expected_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    Ok((meta_len, expected_crc))
}

/// Verify and unpack a `decide-apr-v1` v2 binary artifact, failing closed on any header,
/// CRC32, schema, invariant, or `criteria_sha256` mismatch.
///
/// # Errors
///
/// Returns [`TwoHeadError`] naming the exact refusal cause.
pub fn verify_decide_apr_v2(
    bytes: &[u8],
    expected_criteria_sha256: &str,
) -> Result<TwoHeadMetadata, TwoHeadError> {
    let (meta_len, expected_crc) = parse_apr_v2_header(bytes)?;
    let payload = &bytes[APR_HEADER_BYTES..];
    if payload.len() < meta_len {
        return Err(TwoHeadError::InvalidContainer(format!(
            "truncated metadata payload: have {} bytes, need {meta_len}",
            payload.len()
        )));
    }
    let meta_slice = &payload[..meta_len];
    let actual_crc = ieee_crc32(meta_slice);
    if actual_crc != expected_crc {
        return Err(TwoHeadError::InvalidContainer(format!(
            "CRC32 mismatch: header={expected_crc:#010x}, computed={actual_crc:#010x}"
        )));
    }
    let meta: TwoHeadMetadata = serde_json::from_slice(meta_slice)
        .map_err(|e| TwoHeadError::InvalidMetadata(format!("json decode failed: {e}")))?;
    validate_two_head_metadata(&meta)?;
    if meta.criteria_sha256 != expected_criteria_sha256 {
        return Err(TwoHeadError::CriteriaHashMismatch {
            expected: expected_criteria_sha256.to_owned(),
            observed: meta.criteria_sha256,
        });
    }
    Ok(meta)
}
