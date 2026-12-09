//! Pure-Rust gate verifier, parity judge, contamination detector, and Hugging Face
//! model card renderer for `HF-DAILY-001` (v3 lock, `contracts/hf-daily-publish-v1.yaml`).
//!
//! Zero new external crate dependencies: built exclusively on `std`, `chrono`, and `thiserror`.

use chrono::{DateTime, NaiveDate, Utc};
use std::collections::{HashMap, HashSet};
use std::fmt;
use thiserror::Error;

/// Fixed v3 relative parity tolerance for quality metrics (0.5%).
pub const TOL_QUALITY: f64 = 0.005;
/// Fixed v3 relative parity tolerance for inference speed metrics (2.0%).
pub const TOL_SPEED: f64 = 0.02;
/// Fixed v3 relative parity tolerance for training throughput metrics (2.0%).
pub const TOL_THROUGHPUT: f64 = 0.02;
/// Fixed v3 relative parity tolerance for file size metrics (0.5% for same-quant matches).
pub const TOL_SIZE: f64 = 0.005;
/// Minimum paired runs per side required before a metric may be judged.
pub const MIN_PARITY_SAMPLES: usize = 5;
/// Pre-expiry warning window (days) for `scripts/llama_pin.toml`.
pub const COMPARATOR_PIN_WARN_DAYS: i64 = 14;
/// Maximum artifact byte size eligible for default HTTP LFS (`5 GiB`).
pub const XET_THRESHOLD_BYTES: u64 = 5 * 1024 * 1024 * 1024;
/// Maximum permitted receipt age in hours.
pub const MAX_RECEIPT_AGE_HOURS: f64 = 24.0;
/// Default normalized word n-gram size for eval/train contamination checks.
pub const DEFAULT_CONTAMINATION_NGRAM: usize = 8;
/// Maximum published models of the same `(kind, base_family)` in any rolling 7 days.
pub const VARIETY_MAX_SAME_KIND_FAMILY: usize = 4;
/// Minimum distinct model kinds per rolling 7-day week once 2+ kinds are eligible.
pub const VARIETY_MIN_DISTINCT_KINDS: usize = 2;
/// Maximum artifact byte size eligible for in-browser WASM Try Live (`100 MiB`).
pub const WASM_TRY_LIVE_MAX_BYTES: u64 = 104_857_600;
/// Interactive VRAM & Roofline simulator deep-link URL.
pub const SIMULATOR_URL: &str = "https://interactive.paiml.com/simulations/llm-gpu-theater/";

const CHAT_TEMPLATE_MARKERS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|begin_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<start_of_turn>",
    "<end_of_turn>",
    "[inst]",
    "[/inst]",
    "<<sys>>",
    "<</sys>>",
    "system:",
    "user:",
    "assistant:",
];

/// Errors returned by the `HF-DAILY-001` v3 publish gate and supporting verifiers.
#[derive(Error, Debug, PartialEq)]
pub enum HfDailyError {
    /// Falsifier 1: empty model file refused.
    #[error("empty model file refused: artifact_size_bytes must be > 0")]
    EmptyArtifact,

    /// Falsifier 2: model card numeric claim absent from receipt.
    #[error("untraced numeric claim in model card not present in receipt: '{token}'")]
    UntracedCardNumber {
        /// The untraced numeric token found in the card.
        token: String,
    },

    /// Falsifier 3: receipt is older than the allowed window or future-dated.
    #[error("stale or future-dated receipt refused: age {age_hours:.2}h (max {max_hours:.2}h)")]
    StaleReceipt {
        /// Measured receipt age in hours.
        age_hours: f64,
        /// Configured maximum receipt age in hours.
        max_hours: f64,
    },

    /// Falsifier 4: receipt signed by producer or non-gate identity.
    #[error("invalid receipt signer '{signer}': must be gate identity '{expected_gate}'")]
    InvalidReceiptSigner {
        /// Signer identity recorded on the receipt.
        signer: String,
        /// Expected owner-protected gate identity.
        expected_gate: String,
    },

    /// Falsifier 5: `BELOW` or `NOT RUN` verdict (or mismatched verdict) refused.
    #[error("disallowed parity verdict '{verdict}': only BEATS or PARITY may publish")]
    DisallowedVerdict {
        /// Verdict that caused rejection.
        verdict: Verdict,
    },

    /// Falsifier 6: licence off allowlist, gated repo, or prohibited dataset.
    #[error("licence or dataset provenance rejected: {reason}")]
    LicenceRejected {
        /// Specific licence or provenance refusal reason.
        reason: String,
    },

    /// Falsifier 7: staged file SHA-256 mismatch after measurement (TOCTOU swap).
    #[error(
        "staged SHA-256 mismatch (TOCTOU swap refused): expected '{expected}', got '{actual}'"
    )]
    StagedSha256Mismatch {
        /// Digest recorded in the signed gate receipt.
        expected: String,
        /// Digest computed from re-downloaded staged bytes.
        actual: String,
    },

    /// Falsifier 8: eval item detected inside training corpus.
    #[error("eval contamination detected (eval[{eval_index}] in train[{train_index}]): '{matched_ngram}'")]
    EvalContamination {
        /// Index of the contaminated eval item.
        eval_index: usize,
        /// Index of the training document containing the overlap.
        train_index: usize,
        /// Matched normalized n-gram string.
        matched_ngram: String,
    },

    /// Clean-room CI was not green on the producing commit.
    #[error("clean-room CI is not green; publishing refused")]
    CleanRoomCiNotGreen,

    /// Model card is empty.
    #[error("model card is empty; publishing refused")]
    EmptyModelCard,

    /// Invalid n-gram size (must be >= 1).
    #[error("invalid contamination n-gram size: must be >= 1")]
    InvalidNgramSize,

    /// Comparator pin TOML or date parse failure.
    #[error("comparator pin parse error: {message}")]
    ComparatorPinParse {
        /// Specific parse error detail.
        message: String,
    },

    /// Artifact exceeds 5 GiB HTTP LFS limit without Xet support enabled.
    #[error(
        "artifact size {size_bytes} bytes exceeds {threshold_bytes} bytes (5 GiB): rebuild with --features xet"
    )]
    XetFeatureRequired {
        /// Artifact size in bytes.
        size_bytes: u64,
        /// Xet threshold in bytes (5 GiB).
        threshold_bytes: u64,
    },

    /// Rolling 7-day variety cap exceeded.
    #[error("7-day variety budget violated: {reason}")]
    VarietyBudgetViolated {
        /// Specific variety violation detail.
        reason: String,
    },

    /// Cached metric summary disagrees with raw paired samples or repeats a metric kind.
    #[error("tampered or duplicate metric summary for '{kind:?}': {detail}")]
    TamperedMetricSummary {
        /// Metric kind that failed raw-sample recomputation.
        kind: MetricKind,
        /// Specific tamper or duplication reason.
        detail: String,
    },

    /// SHA-256 digest is not a valid 64-character hexadecimal string.
    #[error("invalid SHA-256 hex digest in '{field}': '{value}' (must be 64 hex chars)")]
    InvalidSha256Digest {
        /// Receipt or gate input field name.
        field: &'static str,
        /// Rejected digest value.
        value: String,
    },

    /// Pinned `llama.cpp` comparator has passed `pin_expiry` (`COMPARATOR_STALE` preflight stop).
    #[error(
        "COMPARATOR_STALE: pinned llama.cpp commit '{build_commit}' expired on {pin_expiry} ({expired_days} days ago)"
    )]
    ComparatorPinStale {
        /// Expired pinned commit hash.
        build_commit: String,
        /// Expired `YYYY-MM-DD` pin expiry date.
        pin_expiry: String,
        /// Days past `pin_expiry`.
        expired_days: i64,
    },
}

/// Applicable parity metric categories under `HF-DAILY-001` v3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricKind {
    /// Output quality (task accuracy, perplexity, cosine parity).
    Quality,
    /// Inference speed (`apr` vs neutral oracle).
    Speed,
    /// Training throughput (steps/s, tokens/s).
    Throughput,
    /// Artifact byte size (`reference_bytes / apr_bytes`).
    Size,
}

impl MetricKind {
    /// Fixed v3 tolerance for this metric kind (never widens with noise).
    #[must_use]
    pub const fn tolerance(self) -> f64 {
        match self {
            Self::Quality => TOL_QUALITY,
            Self::Speed => TOL_SPEED,
            Self::Throughput => TOL_THROUGHPUT,
            Self::Size => TOL_SIZE,
        }
    }

    /// Canonical lowercase label used in receipts and model cards.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Quality => "quality",
            Self::Speed => "speed",
            Self::Throughput => "throughput",
            Self::Size => "size",
        }
    }
}

/// Parity verdict under `HF-DAILY-001` v3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// No metric is `BELOW` and at least one metric has `low > 1 + tol`.
    Beats,
    /// Every applicable metric satisfies `1 - tol <= low <= 1 + tol`.
    Parity,
    /// At least one metric has `low < 1 - tol` or a quality task broke the `2 * tol` floor.
    Below,
    /// Missing metric, `< 5` samples, non-finite input, or `SE > tol / 2`.
    NotRun,
}

impl Verdict {
    /// Returns `true` iff this verdict is eligible for public promotion.
    #[must_use]
    pub const fn is_publishable(self) -> bool {
        matches!(self, Self::Beats | Self::Parity)
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Beats => write!(f, "BEATS"),
            Self::Parity => write!(f, "PARITY"),
            Self::Below => write!(f, "BELOW"),
            Self::NotRun => write!(f, "NOT RUN"),
        }
    }
}

/// Statistical summary for one parity metric (`r = apr / reference`, higher is better).
#[derive(Debug, Clone, PartialEq)]
pub struct MetricRatio {
    /// Metric category.
    pub kind: MetricKind,
    /// Raw paired ratio samples (`n >= 5` required).
    pub samples: Vec<f64>,
    /// Sample arithmetic mean `mean(r)`.
    pub mean_r: f64,
    /// Standard error `s / sqrt(n)`.
    pub se: f64,
    /// Noise-penalised lower bound `mean(r) - 2 * SE`.
    pub low: f64,
    /// Fixed v3 tolerance for `kind`.
    pub tolerance: f64,
    /// Individual metric verdict.
    pub verdict: Verdict,
}

impl MetricRatio {
    /// Compute `mean_r`, sample `se`, `low = mean_r - 2.0 * se`, and metric `verdict`.
    ///
    /// Refuses `samples.len() < 5`, non-finite/non-positive samples, or `se > tol / 2.0`
    /// as `Verdict::NotRun`.
    #[must_use]
    pub fn from_samples(kind: MetricKind, samples: &[f64]) -> Self {
        let tolerance = kind.tolerance();
        let valid_inputs = samples.len() >= MIN_PARITY_SAMPLES
            && samples.iter().all(|r| r.is_finite() && *r > 0.0);

        if !valid_inputs {
            return Self {
                kind,
                samples: samples.to_vec(),
                mean_r: 0.0,
                se: 0.0,
                low: 0.0,
                tolerance,
                verdict: Verdict::NotRun,
            };
        }

        let n = samples.len() as f64;
        let mean_r = samples.iter().sum::<f64>() / n;
        let variance = samples
            .iter()
            .map(|r| {
                let d = r - mean_r;
                d * d
            })
            .sum::<f64>()
            / (n - 1.0);
        let se = variance.sqrt() / n.sqrt();
        let low = mean_r - 2.0 * se;

        let verdict = if se > tolerance / 2.0 {
            Verdict::NotRun
        } else if low < 1.0 - tolerance {
            Verdict::Below
        } else if low > 1.0 + tolerance {
            Verdict::Beats
        } else {
            Verdict::Parity
        };

        Self {
            kind,
            samples: samples.to_vec(),
            mean_r,
            se,
            low,
            tolerance,
            verdict,
        }
    }
}

/// Roll up individual `MetricRatio` judgments and per-task quality ratios into one v3 verdict.
///
/// Rules:
/// - Any required metric missing, empty metric slice, any `MetricRatio` with `Verdict::NotRun`,
///   or any non-finite/non-positive quality task ratio yields `Verdict::NotRun`.
/// - Any `Verdict::Below` metric or any quality task ratio `< 1.0 - 2.0 * TOL_QUALITY` yields
///   `Verdict::Below`.
/// - Otherwise, if at least one metric is `Verdict::Beats`, yields `Verdict::Beats`.
/// - Otherwise yields `Verdict::Parity`.
#[must_use]
pub fn judge_parity(
    required_kinds: &[MetricKind],
    metrics: &[MetricRatio],
    quality_task_ratios: &[f64],
) -> Verdict {
    if metrics.is_empty() {
        return Verdict::NotRun;
    }

    let present: HashSet<MetricKind> = metrics.iter().map(|m| m.kind).collect();
    if required_kinds.iter().any(|req| !present.contains(req)) {
        return Verdict::NotRun;
    }

    if required_kinds.contains(&MetricKind::Quality) && quality_task_ratios.is_empty() {
        return Verdict::NotRun;
    }

    if metrics.iter().any(|m| m.verdict == Verdict::NotRun)
        || quality_task_ratios
            .iter()
            .any(|r| !r.is_finite() || *r <= 0.0)
    {
        return Verdict::NotRun;
    }

    let single_task_floor = 1.0 - 2.0 * TOL_QUALITY;
    if metrics.iter().any(|m| m.verdict == Verdict::Below)
        || quality_task_ratios.iter().any(|r| *r < single_task_floor)
    {
        return Verdict::Below;
    }

    if metrics.iter().any(|m| m.verdict == Verdict::Beats) {
        Verdict::Beats
    } else {
        Verdict::Parity
    }
}

/// Freshness state of the pinned `llama.cpp` comparator (`scripts/llama_pin.toml`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinStatus {
    /// More than 14 days remaining until `pin_expiry`.
    Fresh(i64),
    /// Between 0 and 14 days (inclusive) remaining until `pin_expiry` — emit WARN.
    ExpiringSoon(i64),
    /// Past `pin_expiry` — emit `COMPARATOR_STALE` infra preflight stop.
    Stale {
        /// Number of calendar days past `pin_expiry` (`>= 1`).
        expired_days: i64,
    },
}

/// Parsed `[comparator]` pin report from `scripts/llama_pin.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComparatorPinReport {
    /// Pinned upstream `llama.cpp` commit hash.
    pub build_commit: String,
    /// Declared `YYYY-MM-DD` expiry date.
    pub pin_expiry: String,
    /// Computed freshness status relative to `today_ymd`.
    pub status: PinStatus,
}

/// Parse `build_commit` and `pin_expiry` (`YYYY-MM-DD`) from `scripts/llama_pin.toml`
/// and classify freshness against `today_ymd` (`YYYY-MM-DD`).
///
/// # Errors
///
/// Returns `HfDailyError::ComparatorPinParse` if `[comparator]` keys are missing or
/// either date is not valid `YYYY-MM-DD`.
pub fn check_comparator_pin(
    toml_text: &str,
    today_ymd: &str,
) -> std::result::Result<ComparatorPinReport, HfDailyError> {
    let (build_commit, pin_expiry) = extract_comparator_fields(toml_text);

    let build_commit =
        build_commit
            .filter(|s| !s.is_empty())
            .ok_or_else(|| HfDailyError::ComparatorPinParse {
                message: "missing [comparator].build_commit".to_string(),
            })?;
    let pin_expiry =
        pin_expiry
            .filter(|s| !s.is_empty())
            .ok_or_else(|| HfDailyError::ComparatorPinParse {
                message: "missing [comparator].pin_expiry".to_string(),
            })?;

    let expiry_date = NaiveDate::parse_from_str(&pin_expiry, "%Y-%m-%d").map_err(|e| {
        HfDailyError::ComparatorPinParse {
            message: format!("invalid pin_expiry '{pin_expiry}': {e}"),
        }
    })?;
    let today_date = NaiveDate::parse_from_str(today_ymd, "%Y-%m-%d").map_err(|e| {
        HfDailyError::ComparatorPinParse {
            message: format!("invalid today_ymd '{today_ymd}': {e}"),
        }
    })?;

    let status = classify_pin_days((expiry_date - today_date).num_days());

    Ok(ComparatorPinReport {
        build_commit,
        pin_expiry,
        status,
    })
}

fn extract_comparator_fields(toml_text: &str) -> (Option<String>, Option<String>) {
    let mut in_comparator = false;
    let mut build_commit: Option<String> = None;
    let mut pin_expiry: Option<String> = None;

    for raw_line in toml_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_comparator = line == "[comparator]";
            continue;
        }
        if !in_comparator {
            continue;
        }
        if let Some((k, v)) = parse_toml_string_kv(line) {
            match k {
                "build_commit" => build_commit = Some(v),
                "pin_expiry" => pin_expiry = Some(v),
                _ => {}
            }
        }
    }

    (build_commit, pin_expiry)
}

const fn classify_pin_days(days_remaining: i64) -> PinStatus {
    if days_remaining < 0 {
        PinStatus::Stale {
            expired_days: -days_remaining,
        }
    } else if days_remaining <= COMPARATOR_PIN_WARN_DAYS {
        PinStatus::ExpiringSoon(days_remaining)
    } else {
        PinStatus::Fresh(days_remaining)
    }
}

fn parse_toml_string_kv(line: &str) -> Option<(&str, String)> {
    let (key, rest) = line.split_once('=')?;
    let key = key.trim();
    let val_part = rest.trim();
    let after_open = val_part.strip_prefix('"')?;
    let end_quote = after_open.find('"')?;
    Some((key, after_open[..end_quote].to_string()))
}

/// Detected n-gram overlap between a normalized eval item and a training document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContaminationHit {
    /// Index into `eval_items`.
    pub eval_index: usize,
    /// Index into `train_docs`.
    pub train_index: usize,
    /// Matched normalized n-gram text.
    pub matched_ngram: String,
}

/// Strip chat-template markers, lowercase, collapse punctuation/whitespace, and split tokens.
#[must_use]
pub fn normalize_for_contamination(text: &str) -> Vec<String> {
    let mut cleaned = text.to_lowercase();
    for marker in CHAT_TEMPLATE_MARKERS {
        cleaned = cleaned.replace(marker, " ");
    }
    let collapsed: String = cleaned
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect();
    collapsed.split_whitespace().map(str::to_string).collect()
}

/// Detect normalized word `n`-gram overlap between `eval_items` and `train_docs`.
///
/// Strips chat-template wrappers so an eval prompt embedded inside a different system
/// prompt template is still caught.
///
/// # Errors
///
/// Returns `HfDailyError::InvalidNgramSize` if `n == 0`.
pub fn check_contamination(
    eval_items: &[&str],
    train_docs: &[&str],
    n: usize,
) -> std::result::Result<Vec<ContaminationHit>, HfDailyError> {
    if n == 0 {
        return Err(HfDailyError::InvalidNgramSize);
    }

    let mut eval_ngrams: HashMap<Vec<String>, usize> = HashMap::new();
    let mut short_eval_items: Vec<(usize, Vec<String>)> = Vec::new();
    for (eval_idx, item) in eval_items.iter().enumerate() {
        let tokens = normalize_for_contamination(item);
        if tokens.len() >= n {
            for window in tokens.windows(n) {
                eval_ngrams.entry(window.to_vec()).or_insert(eval_idx);
            }
        } else if !tokens.is_empty() {
            short_eval_items.push((eval_idx, tokens));
        }
    }

    let mut hits = Vec::new();
    for (train_idx, doc) in train_docs.iter().enumerate() {
        let tokens = normalize_for_contamination(doc);
        if let Some(hit) =
            find_doc_contamination(&tokens, n, &eval_ngrams, &short_eval_items, train_idx)
        {
            hits.push(hit);
        }
    }

    Ok(hits)
}

fn find_doc_contamination(
    doc_tokens: &[String],
    n: usize,
    eval_ngrams: &HashMap<Vec<String>, usize>,
    short_eval_items: &[(usize, Vec<String>)],
    train_index: usize,
) -> Option<ContaminationHit> {
    for window in doc_tokens.windows(n) {
        if let Some(&eval_index) = eval_ngrams.get(window) {
            return Some(ContaminationHit {
                eval_index,
                train_index,
                matched_ngram: window.join(" "),
            });
        }
    }
    for (eval_index, short_tokens) in short_eval_items {
        let w = short_tokens.len();
        if doc_tokens
            .windows(w)
            .any(|win| win == short_tokens.as_slice())
        {
            return Some(ContaminationHit {
                eval_index: *eval_index,
                train_index,
                matched_ngram: short_tokens.join(" "),
            });
        }
    }
    None
}

/// Model publication kinds tracked by the `HF-DAILY-001` variety budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelKind {
    /// Standard quantized conversion (e.g., `Q4_K_M`, `Q8_0`).
    QuantizedConversion,
    /// Quantized embedding model.
    EmbeddingQuant,
    /// LoRA / QLoRA fine-tune.
    LoraFinetune,
    /// Distilled or pruned compact model.
    DistilledOrPruned,
}

impl ModelKind {
    /// Hugging Face `base_model_relation` YAML frontmatter value.
    #[must_use]
    pub const fn hf_base_model_relation(self) -> &'static str {
        match self {
            Self::QuantizedConversion | Self::EmbeddingQuant => "quantized",
            Self::LoraFinetune | Self::DistilledOrPruned => "finetune",
        }
    }
}

/// A published (or candidate) entry tracked in the rolling 7-day variety window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishedEntry {
    /// Kind of model produced.
    pub kind: ModelKind,
    /// Base architecture family (e.g., `"qwen2.5-coder"`, `"bge"`).
    pub base_family: String,
}

/// Enforce the rolling 7-day variety budget:
/// - At most 4 published models of the same `(kind, base_family)` in any 7 days.
/// - Once `>= 2` kinds are eligible, a 7-model week must include `>= 2` distinct kinds.
///
/// # Errors
///
/// Returns `HfDailyError::VarietyBudgetViolated` if either cap is breached.
pub fn check_variety_budget(
    recent_7d: &[PublishedEntry],
    candidate: &PublishedEntry,
    eligible_kinds_count: usize,
) -> std::result::Result<(), HfDailyError> {
    let same_pair = recent_7d
        .iter()
        .filter(|e| {
            e.kind == candidate.kind && e.base_family.eq_ignore_ascii_case(&candidate.base_family)
        })
        .count();

    if same_pair >= VARIETY_MAX_SAME_KIND_FAMILY {
        return Err(HfDailyError::VarietyBudgetViolated {
            reason: format!(
                "already published {same_pair} models of kind {:?} and family '{}' in 7 days (max {VARIETY_MAX_SAME_KIND_FAMILY})",
                candidate.kind, candidate.base_family
            ),
        });
    }

    if eligible_kinds_count >= VARIETY_MIN_DISTINCT_KINDS && recent_7d.len() >= 6 {
        let mut distinct_kinds: HashSet<ModelKind> = recent_7d.iter().map(|e| e.kind).collect();
        distinct_kinds.insert(candidate.kind);
        if distinct_kinds.len() < VARIETY_MIN_DISTINCT_KINDS {
            return Err(HfDailyError::VarietyBudgetViolated {
                reason: format!(
                    "rolling 7-day window has only {} kind(s) with {eligible_kinds_count} eligible kinds (min {VARIETY_MIN_DISTINCT_KINDS})",
                    distinct_kinds.len()
                ),
            });
        }
    }

    Ok(())
}

/// Upload transport route selected for a Hugging Face artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UploadRoute {
    /// Default HTTP LFS route (`<= 5 GiB`).
    HttpLfs,
    /// Xet CAS chunked route (`> 5 GiB`, requires `--features xet`).
    XetCas,
}

/// Select the Hugging Face upload transport route for an artifact of `size_bytes`.
///
/// - `<= 5 GiB` -> `Ok(UploadRoute::HttpLfs)`
/// - `> 5 GiB` and `xet_enabled` -> `Ok(UploadRoute::XetCas)`
/// - `> 5 GiB` and `!xet_enabled` -> `Err` instructing `"rebuild with --features xet"`
///
/// # Errors
///
/// Returns `HfDailyError::XetFeatureRequired` when `size_bytes > 5 GiB` and `!xet_enabled`.
pub fn select_upload_route(
    size_bytes: u64,
    xet_enabled: bool,
) -> std::result::Result<UploadRoute, HfDailyError> {
    if size_bytes <= XET_THRESHOLD_BYTES {
        Ok(UploadRoute::HttpLfs)
    } else if xet_enabled {
        Ok(UploadRoute::XetCas)
    } else {
        Err(HfDailyError::XetFeatureRequired {
            size_bytes,
            threshold_bytes: XET_THRESHOLD_BYTES,
        })
    }
}

/// Licence and provenance metadata for a dataset used to train, distil, or calibrate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetProvenance {
    /// Dataset identifier.
    pub name: String,
    /// SPDX licence identifier.
    pub license: String,
    /// True if dataset carries non-commercial restriction (refused).
    pub non_commercial: bool,
    /// True if dataset carries no-derivatives restriction (refused).
    pub no_derivatives: bool,
    /// True if dataset contains hosted proprietary model outputs (refused).
    pub hosted_model_output: bool,
}

/// Owner-protected gate policy loaded from `evidence/hf-daily/gate-config.yaml` and
/// `evidence/hf-daily/licence-allowlist.yaml`.
#[derive(Debug, Clone, PartialEq)]
pub struct GatePolicy {
    /// Expected gate signer identity (holds `HF_PUBLIC_GATE_TOKEN`).
    pub gate_identity: String,
    /// Producer identity (must never sign a gate receipt).
    pub producer_identity: String,
    /// Maximum permitted receipt age in hours.
    pub max_receipt_age_hours: f64,
    /// Allowed SPDX licence identifiers.
    pub allowed_licences: Vec<String>,
    /// Required metric kinds for this candidate kind.
    pub required_metrics: Vec<MetricKind>,
    /// Word n-gram length for contamination detection.
    pub contamination_ngram_n: usize,
}

impl GatePolicy {
    /// Default v3 owner-protected policy for quantized conversions.
    #[must_use]
    pub fn v3_default_quant() -> Self {
        Self {
            gate_identity: "hf-daily-gate".to_string(),
            producer_identity: "hf-daily-producer".to_string(),
            max_receipt_age_hours: MAX_RECEIPT_AGE_HOURS,
            allowed_licences: vec![
                "Apache-2.0".to_string(),
                "MIT".to_string(),
                "BSD-3-Clause".to_string(),
                "BSD-2-Clause".to_string(),
            ],
            required_metrics: vec![MetricKind::Quality, MetricKind::Speed, MetricKind::Size],
            contamination_ngram_n: DEFAULT_CONTAMINATION_NGRAM,
        }
    }
}

/// Signed gate parity receipt backing a candidate publication and its model card.
#[derive(Debug, Clone, PartialEq)]
pub struct PublishReceipt {
    /// Canonical public repo ID (`paiml/{base}-APR-GGUF`).
    pub repo_id: String,
    /// Upstream base model ID (e.g., `Qwen/Qwen2.5-Coder-7B-Instruct`).
    pub base_model: String,
    /// Model kind.
    pub kind: ModelKind,
    /// Hugging Face pipeline tag (e.g., `text-generation`, `feature-extraction`).
    pub pipeline_tag: String,
    /// Quantization or recipe label (e.g., `Q4_K_M`).
    pub quant_level: String,
    /// Base model SPDX licence identifier.
    pub license: String,
    /// Whether the upstream base repository is gated.
    pub repo_gated: bool,
    /// Whether any required licence terms have been accepted by the org.
    pub terms_accepted: bool,
    /// Required attribution / NOTICE text.
    pub attribution: String,
    /// Associated course title explaining the technique.
    pub course_name: String,
    /// Training / distillation / calibration dataset provenance records.
    pub datasets: Vec<DatasetProvenance>,
    /// Clean-room CI green flag for the producing commit.
    pub clean_room_ci_green: bool,
    /// Measured artifact byte size.
    pub artifact_size_bytes: u64,
    /// SHA-256 hex digest of the staged artifact measured by the gate.
    pub artifact_sha256: String,
    /// `apr` version string built by the gate.
    pub apr_version: String,
    /// Pinned `llama.cpp` oracle commit hash.
    pub oracle_commit: String,
    /// Fleet host that performed the parity run (e.g., `gx10`).
    pub host: String,
    /// Unique receipt identifier.
    pub receipt_id: String,
    /// SHA-256 hex digest of the signed receipt document.
    pub receipt_sha256: String,
    /// Identity that signed the receipt (must be `gate_identity`).
    pub signer_identity: String,
    /// UTC timestamp when the gate finished measuring.
    pub measured_at: DateTime<Utc>,
    /// Individual metric parity summaries.
    pub metrics: Vec<MetricRatio>,
    /// Individual quality task ratios (`apr / reference`) checked against the `2 * tol` floor.
    pub quality_task_ratios: Vec<f64>,
    /// Rolled-up verdict recorded by the gate.
    pub verdict: Verdict,
}

impl PublishReceipt {
    fn provenance_strings(&self) -> Vec<String> {
        let mut strings = vec![
            self.repo_id.clone(),
            self.base_model.clone(),
            self.pipeline_tag.clone(),
            self.quant_level.clone(),
            self.license.clone(),
            self.attribution.clone(),
            self.course_name.clone(),
            self.artifact_sha256.clone(),
            self.apr_version.clone(),
            self.oracle_commit.clone(),
            self.host.clone(),
            self.receipt_id.clone(),
            self.receipt_sha256.clone(),
            self.measured_at.to_rfc3339(),
        ];
        // Sort longest-first so compound strings (e.g. repo_id) scrub before substrings.
        strings.sort_by_key(|s| std::cmp::Reverse(s.len()));
        strings
    }

    fn allowed_quantitative_tokens(&self) -> HashSet<String> {
        let mut tokens = HashSet::new();
        tokens.insert(self.artifact_size_bytes.to_string());
        for m in &self.metrics {
            tokens.insert(format!("{:.4}", m.mean_r));
            tokens.insert(format!("{:.4}", m.low));
            tokens.insert(format!("{:.4}", m.se));
            tokens.insert(format!("{:.4}", m.tolerance));
            tokens.insert(m.samples.len().to_string());
        }
        for &q in &self.quality_task_ratios {
            tokens.insert(format!("{q:.4}"));
        }
        tokens
    }
}

/// Advance past a numeric literal (`digits` with optional internal `.digits` segments).
fn scan_number_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() {
        let is_digit = bytes[i].is_ascii_digit();
        let is_inner_dot = bytes[i] == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
        if !is_digit && !is_inner_dot {
            break;
        }
        i += 1;
    }
    i
}

/// Extract numeric tokens (`digits` with optional internal `.digits` segments) from text.
fn extract_numeric_tokens(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let end = scan_number_end(bytes, i);
            tokens.push(text[i..end].to_string());
            i = end;
        } else {
            i += 1;
        }
    }

    tokens
}

/// Verify that every numeric claim in `model_card` traces verbatim to `receipt`.
///
/// # Errors
///
/// Returns `HfDailyError::EmptyModelCard` if `model_card` is blank, or
/// `HfDailyError::UntracedCardNumber` if any numeric token is absent from `receipt`.
pub fn verify_card_numbers_from_receipt(
    model_card: &str,
    receipt: &PublishReceipt,
) -> std::result::Result<(), HfDailyError> {
    if model_card.trim().is_empty() {
        return Err(HfDailyError::EmptyModelCard);
    }

    let mut scrubbed = model_card.to_lowercase();
    for prov in receipt.provenance_strings() {
        if !prov.is_empty() {
            scrubbed = scrubbed.replace(&prov.to_lowercase(), " ");
        }
    }

    let allowed = receipt.allowed_quantitative_tokens();
    for token in extract_numeric_tokens(&scrubbed) {
        if !allowed.contains(&token) {
            return Err(HfDailyError::UntracedCardNumber { token });
        }
    }

    Ok(())
}

/// Enforce ALL 8 mandatory `hf-daily-publish-v1` falsifiers plus clean-room CI green
/// and receipt-only model card number traceability.
///
/// # Errors
///
/// Returns the specific `HfDailyError` variant for the first breached gate precondition.
pub fn verify_publish_gate(
    receipt: &PublishReceipt,
    policy: &GatePolicy,
    reverified_staged_sha256: &str,
    model_card: &str,
    eval_items: &[&str],
    train_docs: &[&str],
    now_utc: DateTime<Utc>,
) -> std::result::Result<(), HfDailyError> {
    // 1. Empty model file & clean-room CI hard gate.
    if receipt.artifact_size_bytes == 0 {
        return Err(HfDailyError::EmptyArtifact);
    }
    if !receipt.clean_room_ci_green {
        return Err(HfDailyError::CleanRoomCiNotGreen);
    }

    // 3 & 4. Gate signer identity and 24 h receipt freshness.
    verify_signer_and_freshness(receipt, policy, now_utc)?;

    // 5. BELOW or NOT RUN verdict refused (always recomputed from raw samples).
    verify_verdict(receipt, policy)?;

    // 6. Licence allowlist, gated repo, terms, and dataset compliance.
    verify_licence_and_datasets(receipt, policy)?;

    // 7 & 8. Anti-TOCTOU SHA-256 check and normalized eval contamination check.
    verify_staged_sha_and_contamination(
        receipt,
        policy,
        reverified_staged_sha256,
        eval_items,
        train_docs,
    )?;

    // 2. Model card number not present in receipt refused.
    verify_card_numbers_from_receipt(model_card, receipt)?;

    Ok(())
}

fn verify_signer_and_freshness(
    receipt: &PublishReceipt,
    policy: &GatePolicy,
    now_utc: DateTime<Utc>,
) -> std::result::Result<(), HfDailyError> {
    if receipt.signer_identity == policy.producer_identity
        || receipt.signer_identity != policy.gate_identity
    {
        return Err(HfDailyError::InvalidReceiptSigner {
            signer: receipt.signer_identity.clone(),
            expected_gate: policy.gate_identity.clone(),
        });
    }

    let age_hours = (now_utc - receipt.measured_at).num_seconds() as f64 / 3600.0;
    if age_hours < 0.0 || age_hours > policy.max_receipt_age_hours {
        return Err(HfDailyError::StaleReceipt {
            age_hours,
            max_hours: policy.max_receipt_age_hours,
        });
    }
    Ok(())
}

/// Returns `true` iff `s` is a valid 64-character ASCII hexadecimal SHA-256 digest.
#[must_use]
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn metric_matches_recomputed(cached: &MetricRatio, recomputed: &MetricRatio) -> bool {
    const EPS: f64 = 1e-9;
    cached.verdict == recomputed.verdict
        && (cached.mean_r - recomputed.mean_r).abs() <= EPS
        && (cached.se - recomputed.se).abs() <= EPS
        && (cached.low - recomputed.low).abs() <= EPS
        && (cached.tolerance - recomputed.tolerance).abs() <= EPS
}

fn recompute_and_validate_metrics(
    metrics: &[MetricRatio],
) -> std::result::Result<Vec<MetricRatio>, HfDailyError> {
    let mut seen = HashSet::new();
    let mut verified = Vec::with_capacity(metrics.len());

    for cached in metrics {
        if !seen.insert(cached.kind) {
            return Err(HfDailyError::TamperedMetricSummary {
                kind: cached.kind,
                detail: "duplicate metric kind in receipt".to_string(),
            });
        }
        let recomputed = MetricRatio::from_samples(cached.kind, &cached.samples);
        if !metric_matches_recomputed(cached, &recomputed) {
            return Err(HfDailyError::TamperedMetricSummary {
                kind: cached.kind,
                detail: format!(
                    "cached summary disagrees with raw samples (recomputed verdict {})",
                    recomputed.verdict
                ),
            });
        }
        verified.push(recomputed);
    }

    Ok(verified)
}

fn verify_verdict(
    receipt: &PublishReceipt,
    policy: &GatePolicy,
) -> std::result::Result<(), HfDailyError> {
    let recomputed = recompute_and_validate_metrics(&receipt.metrics)?;
    let computed_verdict = judge_parity(
        &policy.required_metrics,
        &recomputed,
        &receipt.quality_task_ratios,
    );
    if !computed_verdict.is_publishable() {
        return Err(HfDailyError::DisallowedVerdict {
            verdict: computed_verdict,
        });
    }
    if receipt.verdict != computed_verdict {
        return Err(HfDailyError::DisallowedVerdict {
            verdict: receipt.verdict,
        });
    }
    Ok(())
}

fn verify_digests(
    receipt: &PublishReceipt,
    reverified_staged_sha256: &str,
) -> std::result::Result<(), HfDailyError> {
    if !is_sha256_hex(&receipt.receipt_sha256) {
        return Err(HfDailyError::InvalidSha256Digest {
            field: "receipt_sha256",
            value: receipt.receipt_sha256.clone(),
        });
    }
    if !is_sha256_hex(&receipt.artifact_sha256) {
        return Err(HfDailyError::InvalidSha256Digest {
            field: "artifact_sha256",
            value: receipt.artifact_sha256.clone(),
        });
    }
    if !is_sha256_hex(reverified_staged_sha256) {
        return Err(HfDailyError::InvalidSha256Digest {
            field: "reverified_staged_sha256",
            value: reverified_staged_sha256.to_string(),
        });
    }
    if !receipt
        .artifact_sha256
        .eq_ignore_ascii_case(reverified_staged_sha256)
    {
        return Err(HfDailyError::StagedSha256Mismatch {
            expected: receipt.artifact_sha256.clone(),
            actual: reverified_staged_sha256.to_string(),
        });
    }
    Ok(())
}

fn verify_staged_sha_and_contamination(
    receipt: &PublishReceipt,
    policy: &GatePolicy,
    reverified_staged_sha256: &str,
    eval_items: &[&str],
    train_docs: &[&str],
) -> std::result::Result<(), HfDailyError> {
    verify_digests(receipt, reverified_staged_sha256)?;

    let hits = check_contamination(eval_items, train_docs, policy.contamination_ngram_n)?;
    if let Some(hit) = hits.into_iter().next() {
        return Err(HfDailyError::EvalContamination {
            eval_index: hit.eval_index,
            train_index: hit.train_index,
            matched_ngram: hit.matched_ngram,
        });
    }
    Ok(())
}

fn verify_licence_and_datasets(
    receipt: &PublishReceipt,
    policy: &GatePolicy,
) -> std::result::Result<(), HfDailyError> {
    if !policy
        .allowed_licences
        .iter()
        .any(|l| l == &receipt.license)
    {
        return Err(HfDailyError::LicenceRejected {
            reason: format!("base licence '{}' is not on allowlist", receipt.license),
        });
    }
    if receipt.repo_gated {
        return Err(HfDailyError::LicenceRejected {
            reason: format!("base repo '{}' is gated", receipt.base_model),
        });
    }
    if !receipt.terms_accepted {
        return Err(HfDailyError::LicenceRejected {
            reason: format!(
                "required licence terms for '{}' are not accepted",
                receipt.base_model
            ),
        });
    }
    for ds in &receipt.datasets {
        verify_single_dataset(ds, &policy.allowed_licences)?;
    }
    Ok(())
}

fn verify_single_dataset(
    ds: &DatasetProvenance,
    allowed_licences: &[String],
) -> std::result::Result<(), HfDailyError> {
    if ds.non_commercial {
        return Err(HfDailyError::LicenceRejected {
            reason: format!("dataset '{}' is non-commercial", ds.name),
        });
    }
    if ds.no_derivatives {
        return Err(HfDailyError::LicenceRejected {
            reason: format!("dataset '{}' forbids derivatives", ds.name),
        });
    }
    if ds.hosted_model_output {
        return Err(HfDailyError::LicenceRejected {
            reason: format!(
                "dataset '{}' contains hosted proprietary model outputs",
                ds.name
            ),
        });
    }
    if !allowed_licences.iter().any(|l| l == &ds.license) {
        return Err(HfDailyError::LicenceRejected {
            reason: format!(
                "dataset '{}' licence '{}' is not on allowlist",
                ds.name, ds.license
            ),
        });
    }
    Ok(())
}

/// Render a Hugging Face-native `README.md` model card strictly from a signed `PublishReceipt`.
///
/// Every numeric value emitted in the YAML frontmatter and Markdown body is derived verbatim
/// from `receipt`, guaranteeing compliance with `verify_card_numbers_from_receipt`.
#[must_use]
pub fn render_hf_model_card(receipt: &PublishReceipt) -> String {
    let license_slug = receipt.license.to_lowercase();
    let quant_tag = receipt.quant_level.to_lowercase();
    let relation = receipt.kind.hf_base_model_relation();
    let measured_at = receipt.measured_at.to_rfc3339();

    let mut out = String::new();

    // YAML frontmatter
    out.push_str("---\n");
    out.push_str(&format!("base_model: {}\n", receipt.base_model));
    out.push_str(&format!("base_model_relation: {relation}\n"));
    out.push_str(&format!("license: {license_slug}\n"));
    out.push_str(&format!("pipeline_tag: {}\n", receipt.pipeline_tag));
    out.push_str("library_name: gguf\n");
    out.push_str("tags:\n");
    out.push_str("  - apr\n");
    out.push_str("  - aprender\n");
    out.push_str("  - gguf\n");
    out.push_str("  - rust\n");
    out.push_str("  - paiml\n");
    out.push_str(&format!("  - {quant_tag}\n"));
    out.push_str("model-index:\n");
    out.push_str(&format!("  - name: {}\n", receipt.repo_id));
    out.push_str("    results:\n");
    out.push_str("      - task:\n");
    out.push_str(&format!("          type: {}\n", receipt.pipeline_tag));
    out.push_str("        dataset:\n");
    out.push_str("          name: apr-parity-receipts\n");
    out.push_str("          type: paiml/apr-parity-receipts\n");
    out.push_str("        metrics:\n");
    for m in &receipt.metrics {
        out.push_str(&format!(
            "          - name: {} mean_r\n            type: {}\n            value: {:.4}\n",
            m.kind.label(),
            m.kind.label(),
            m.mean_r
        ));
    }
    out.push_str("---\n\n");

    // Title and badges (<= 100 MiB qualifies for in-browser WASM Try Live; larger models show CLI / Local apr run)
    out.push_str(&format!("# {}\n\n", receipt.repo_id));
    let runtime_badge = if receipt.artifact_size_bytes <= WASM_TRY_LIVE_MAX_BYTES {
        "![Try Live in Browser (WASM)](https://img.shields.io/badge/Run-Try_Live_in_Browser_WASM-brightgreen) "
    } else {
        "![CLI / Local apr run](https://img.shields.io/badge/Run-CLI_Local_apr_run-green) "
    };
    out.push_str(runtime_badge);
    out.push_str(&format!(
        "[![Simulate VRAM & Roofline](https://img.shields.io/badge/Simulate-VRAM_and_Roofline-blue)]({SIMULATOR_URL})\n\n"
    ));

    // Provenance summary
    out.push_str(&format!(
        "Produced by pure-Rust `apr` ({}) from `{}` (`{}`), licence `{}`. Artifact size: `{}` bytes (`{}`). Measured on `{}` at `{}` against pinned `llama.cpp` oracle `{}`.\n\n",
        receipt.apr_version,
        receipt.base_model,
        receipt.quant_level,
        receipt.license,
        receipt.artifact_size_bytes,
        receipt.artifact_sha256,
        receipt.host,
        measured_at,
        receipt.oracle_commit
    ));

    // Side-by-side run commands
    out.push_str("## Run Locally\n\n");
    out.push_str("```bash\n");
    out.push_str("# Pure-Rust apr runtime\n");
    out.push_str(&format!("apr run hf://{}\n\n", receipt.repo_id));
    out.push_str("# Pinned llama.cpp neutral oracle\n");
    out.push_str(&format!("llama-cli -hf {}\n", receipt.repo_id));
    out.push_str("```\n\n");

    // Signed parity table
    out.push_str("## Signed Parity Receipt\n\n");
    out.push_str(&format!(
        "Receipt ID: `{}` · Overall Verdict: **{}**\n\n",
        receipt.receipt_id, receipt.verdict
    ));
    out.push_str("| Metric | Mean r | Low | Tol | Verdict | Host | Oracle | Receipt Digest |\n");
    out.push_str("|--------|--------|-----|-----|---------|------|--------|----------------|\n");
    for m in &receipt.metrics {
        out.push_str(&format!(
            "| {} | {:.4} | {:.4} | {:.4} | {} | {} | `{}` | `{}` |\n",
            m.kind.label(),
            m.mean_r,
            m.low,
            m.tolerance,
            m.verdict,
            receipt.host,
            receipt.oracle_commit,
            receipt.receipt_sha256
        ));
    }
    out.push('\n');

    // Measured verdict claim (strictly scoped to BEATS metrics and measured host)
    out.push_str("## Measured Claim\n\n");
    let beaten: Vec<&str> = receipt
        .metrics
        .iter()
        .filter(|m| m.verdict == Verdict::Beats)
        .map(|m| m.kind.label())
        .collect();
    if receipt.verdict == Verdict::Beats && !beaten.is_empty() {
        out.push_str(&format!(
            "Beats Unsloth on `{}` on host `{}`.\n\n",
            beaten.join(", "),
            receipt.host
        ));
    } else if receipt.verdict == Verdict::Parity {
        out.push_str(&format!(
            "At parity with Unsloth on host `{}`.\n\n",
            receipt.host
        ));
    } else {
        out.push_str(&format!(
            "Verdict `{}` on host `{}` (not eligible for public promotion).\n\n",
            receipt.verdict, receipt.host
        ));
    }

    // Attribution & Course
    out.push_str("## Attribution & Learning\n\n");
    out.push_str(&format!(
        "- **Licence Attribution:** {}\n",
        receipt.attribution
    ));
    out.push_str(&format!("- **Course:** {}\n", receipt.course_name));
    out.push_str(&format!(
        "- **Interactive Pre-Flight:** [Simulate VRAM & Roofline]({SIMULATOR_URL})\n"
    ));

    out
}

/// Complete input bundle for the unified `HF-DAILY-001` v3 daily promotion gate.
#[derive(Debug, Clone)]
pub struct DailyPromotionRequest<'a> {
    /// Signed gate parity receipt.
    pub receipt: &'a PublishReceipt,
    /// Owner-protected gate policy.
    pub policy: &'a GatePolicy,
    /// Verbatim contents of `scripts/llama_pin.toml`.
    pub comparator_pin_toml: &'a str,
    /// Current UTC calendar date (`YYYY-MM-DD`) for comparator pin freshness.
    pub today_ymd: &'a str,
    /// Whether the gate's `apr` binary was compiled with `--features xet`.
    pub xet_enabled: bool,
    /// Models published during the rolling 7-day variety window.
    pub recent_7d: &'a [PublishedEntry],
    /// Variety entry representing the candidate model.
    pub candidate_entry: &'a PublishedEntry,
    /// Count of currently eligible model kinds for the weekly diversity rule.
    pub eligible_kinds_count: usize,
    /// SHA-256 hex digest recomputed from re-downloaded staged artifact bytes.
    pub reverified_staged_sha256: &'a str,
    /// Held-out evaluation items checked for corpus contamination.
    pub eval_items: &'a [&'a str],
    /// Training/distillation/calibration corpus documents checked for contamination.
    pub train_docs: &'a [&'a str],
    /// Current UTC timestamp for receipt freshness (`<= 24 h`).
    pub now_utc: DateTime<Utc>,
}

/// Approved promotion plan emitted by [`evaluate_daily_promotion`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DailyPromotionDecision {
    /// Verified comparator pin report (`Fresh` or `ExpiringSoon`, never `Stale`).
    pub comparator_pin: ComparatorPinReport,
    /// Selected Hugging Face upload transport (`HttpLfs` or `XetCas`).
    pub upload_route: UploadRoute,
    /// Rendered, receipt-traceable Hugging Face `README.md` model card.
    pub model_card: String,
}

/// Unified top-level `HF-DAILY-001` v3 gate entrypoint.
///
/// Orchestrates comparator pin freshness (`COMPARATOR_STALE` stop on expiry),
/// `5 GiB` Xet CAS upload route selection, rolling 7-day variety budget enforcement,
/// receipt-only HF model card rendering, and all 8 `hf-daily-publish-v1` falsifiers.
///
/// # Errors
///
/// Returns the first failing `HfDailyError` across preflight and publish gate checks.
pub fn evaluate_daily_promotion(
    req: &DailyPromotionRequest<'_>,
) -> std::result::Result<DailyPromotionDecision, HfDailyError> {
    let comparator_pin = check_comparator_pin(req.comparator_pin_toml, req.today_ymd)?;
    if let PinStatus::Stale { expired_days } = comparator_pin.status {
        return Err(HfDailyError::ComparatorPinStale {
            build_commit: comparator_pin.build_commit,
            pin_expiry: comparator_pin.pin_expiry,
            expired_days,
        });
    }

    let upload_route = select_upload_route(req.receipt.artifact_size_bytes, req.xet_enabled)?;
    check_variety_budget(req.recent_7d, req.candidate_entry, req.eligible_kinds_count)?;

    let model_card = render_hf_model_card(req.receipt);
    verify_publish_gate(
        req.receipt,
        req.policy,
        req.reverified_staged_sha256,
        &model_card,
        req.eval_items,
        req.train_docs,
        req.now_utc,
    )?;

    Ok(DailyPromotionDecision {
        comparator_pin,
        upload_route,
        model_card,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    fn sample_time() -> DateTime<Utc> {
        DateTime::parse_from_rfc3339("2026-12-09T06:00:00Z")
            .expect("valid RFC3339 timestamp")
            .with_timezone(&Utc)
    }

    fn valid_receipt() -> PublishReceipt {
        let quality = MetricRatio::from_samples(
            MetricKind::Quality,
            &[1.0005, 1.0002, 1.0008, 1.0004, 1.0006],
        );
        let speed =
            MetricRatio::from_samples(MetricKind::Speed, &[1.0410, 1.0430, 1.0400, 1.0420, 1.0440]);
        let size =
            MetricRatio::from_samples(MetricKind::Size, &[1.0000, 1.0000, 1.0000, 1.0000, 1.0000]);
        let metrics = vec![quality, speed, size];
        let quality_task_ratios = vec![0.9990, 1.0010, 0.9985];
        let verdict = judge_parity(
            &[MetricKind::Quality, MetricKind::Speed, MetricKind::Size],
            &metrics,
            &quality_task_ratios,
        );
        PublishReceipt {
            repo_id: "paiml/Qwen2.5-Coder-7B-Instruct-APR-GGUF".to_string(),
            base_model: "Qwen/Qwen2.5-Coder-7B-Instruct".to_string(),
            kind: ModelKind::QuantizedConversion,
            pipeline_tag: "text-generation".to_string(),
            quant_level: "Q4_K_M".to_string(),
            license: "Apache-2.0".to_string(),
            repo_gated: false,
            terms_accepted: true,
            attribution: "Apache-2.0 NOTICE retained from Qwen/Qwen2.5-Coder-7B-Instruct."
                .to_string(),
            course_name: "Sovereign AI Quantization with Pure-Rust apr".to_string(),
            datasets: vec![DatasetProvenance {
                name: "paiml-calib-open".to_string(),
                license: "MIT".to_string(),
                non_commercial: false,
                no_derivatives: false,
                hosted_model_output: false,
            }],
            clean_room_ci_green: true,
            artifact_size_bytes: 4_683_075_200,
            artifact_sha256: "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2"
                .to_string(),
            apr_version: "0.76.1".to_string(),
            oracle_commit: "dee778bd0".to_string(),
            host: "gx10".to_string(),
            receipt_id: "rcpt-gx10-qwen25-7b-q4km".to_string(),
            receipt_sha256: "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5"
                .to_string(),
            signer_identity: "hf-daily-gate".to_string(),
            measured_at: sample_time() - Duration::hours(2),
            metrics,
            quality_task_ratios,
            verdict,
        }
    }

    #[test]
    fn happy_path_gate_and_model_card_pass() {
        let receipt = valid_receipt();
        let policy = GatePolicy::v3_default_quant();
        let card = render_hf_model_card(&receipt);

        // Verify YAML frontmatter, commands, table, and simulator badge
        assert!(card.contains("base_model: Qwen/Qwen2.5-Coder-7B-Instruct"));
        assert!(card.contains("base_model_relation: quantized"));
        assert!(card.contains("license: apache-2.0"));
        assert!(card.contains("pipeline_tag: text-generation"));
        assert!(card.contains("library_name: gguf"));
        assert!(card.contains("model-index:"));
        assert!(card.contains("apr run hf://paiml/Qwen2.5-Coder-7B-Instruct-APR-GGUF"));
        assert!(card.contains("llama-cli -hf paiml/Qwen2.5-Coder-7B-Instruct-APR-GGUF"));
        assert!(card.contains("Beats Unsloth on `speed` on host `gx10`."));
        assert!(card.contains(SIMULATOR_URL));
        assert!(card.contains(&receipt.receipt_sha256));

        let eval_items = ["write a rust function that computes fibonacci numbers iteratively"];
        let train_docs = ["an unrelated training corpus paragraph about linear algebra kernels"];

        let res = verify_publish_gate(
            &receipt,
            &policy,
            &receipt.artifact_sha256,
            &card,
            &eval_items,
            &train_docs,
            sample_time(),
        );
        assert_eq!(res, Ok(()));
    }

    #[test]
    fn falsify_01_empty_model_file_refused() {
        let mut receipt = valid_receipt();
        receipt.artifact_size_bytes = 0;
        let policy = GatePolicy::v3_default_quant();
        let card = render_hf_model_card(&receipt);

        let err = verify_publish_gate(
            &receipt,
            &policy,
            &receipt.artifact_sha256,
            &card,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert_eq!(err, HfDailyError::EmptyArtifact);
        assert!(err.to_string().contains("empty model file"));
    }

    #[test]
    fn falsify_02_untraced_card_number_refused() {
        let receipt = valid_receipt();
        let policy = GatePolicy::v3_default_quant();
        let mut card = render_hf_model_card(&receipt);
        card.push_str("\nAchieves 142.7 tok/s and beats competitors by 35 percent.\n");

        let err = verify_publish_gate(
            &receipt,
            &policy,
            &receipt.artifact_sha256,
            &card,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert_eq!(
            err,
            HfDailyError::UntracedCardNumber {
                token: "142.7".to_string()
            }
        );
        assert!(err.to_string().contains("142.7"));

        let empty_err = verify_card_numbers_from_receipt("   \n ", &receipt).unwrap_err();
        assert_eq!(empty_err, HfDailyError::EmptyModelCard);
        assert!(empty_err.to_string().contains("empty"));
    }

    #[test]
    fn falsify_03_stale_receipt_refused() {
        let mut receipt = valid_receipt();
        receipt.measured_at = sample_time() - Duration::hours(25);
        let policy = GatePolicy::v3_default_quant();
        let card = render_hf_model_card(&receipt);

        let err = verify_publish_gate(
            &receipt,
            &policy,
            &receipt.artifact_sha256,
            &card,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(err, HfDailyError::StaleReceipt { .. }));
        assert!(err.to_string().contains("stale"));

        // Future-dated receipt also refused
        receipt.measured_at = sample_time() + Duration::hours(1);
        let future_err = verify_publish_gate(
            &receipt,
            &policy,
            &receipt.artifact_sha256,
            &card,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(future_err, HfDailyError::StaleReceipt { .. }));
    }

    #[test]
    fn falsify_04_producer_signed_receipt_refused() {
        let mut receipt = valid_receipt();
        receipt.signer_identity = "hf-daily-producer".to_string();
        let policy = GatePolicy::v3_default_quant();
        let card = render_hf_model_card(&receipt);

        let err = verify_publish_gate(
            &receipt,
            &policy,
            &receipt.artifact_sha256,
            &card,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert_eq!(
            err,
            HfDailyError::InvalidReceiptSigner {
                signer: "hf-daily-producer".to_string(),
                expected_gate: "hf-daily-gate".to_string(),
            }
        );
        assert!(err.to_string().contains("hf-daily-producer"));

        // Unknown non-gate signer also refused
        receipt.signer_identity = "random-ci-bot".to_string();
        let err2 = verify_publish_gate(
            &receipt,
            &policy,
            &receipt.artifact_sha256,
            &card,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(err2, HfDailyError::InvalidReceiptSigner { .. }));
    }

    #[test]
    fn falsify_05_below_and_not_run_verdicts_refused() {
        let policy = GatePolicy::v3_default_quant();

        // BELOW via slow speed
        let mut below_receipt = valid_receipt();
        below_receipt.metrics[1] =
            MetricRatio::from_samples(MetricKind::Speed, &[0.95, 0.95, 0.95, 0.95, 0.95]);
        below_receipt.verdict = Verdict::Below;
        let card_below = render_hf_model_card(&below_receipt);
        assert!(card_below.contains("not eligible for public promotion"));
        let err_below = verify_publish_gate(
            &below_receipt,
            &policy,
            &below_receipt.artifact_sha256,
            &card_below,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert_eq!(
            err_below,
            HfDailyError::DisallowedVerdict {
                verdict: Verdict::Below
            }
        );
        assert!(err_below.to_string().contains("BELOW"));

        // NOT RUN via missing required metric
        let mut not_run_receipt = valid_receipt();
        not_run_receipt.metrics.pop();
        not_run_receipt.verdict = Verdict::NotRun;
        let card_nr = render_hf_model_card(&not_run_receipt);
        let err_nr = verify_publish_gate(
            &not_run_receipt,
            &policy,
            &not_run_receipt.artifact_sha256,
            &card_nr,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert_eq!(
            err_nr,
            HfDailyError::DisallowedVerdict {
                verdict: Verdict::NotRun
            }
        );
        assert!(err_nr.to_string().contains("NOT RUN"));

        // Claimed verdict disagrees with recomputed verdict (e.g. forged PARITY when BEATS)
        let mut forged = valid_receipt();
        forged.verdict = Verdict::Parity;
        let card_forged = render_hf_model_card(&forged);
        assert!(card_forged.contains("At parity with Unsloth on host `gx10`."));
        let err_forged = verify_publish_gate(
            &forged,
            &policy,
            &forged.artifact_sha256,
            &card_forged,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert_eq!(
            err_forged,
            HfDailyError::DisallowedVerdict {
                verdict: Verdict::Parity
            }
        );
    }

    #[test]
    fn falsify_06_disallowed_licence_gated_or_nc_dataset_refused() {
        let policy = GatePolicy::v3_default_quant();

        // Disallowed base licence
        let mut r1 = valid_receipt();
        r1.license = "CC-BY-NC-4.0".to_string();
        let c1 = render_hf_model_card(&r1);
        let e1 = verify_publish_gate(
            &r1,
            &policy,
            &r1.artifact_sha256,
            &c1,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(e1, HfDailyError::LicenceRejected { .. }));
        assert!(e1.to_string().contains("not on allowlist"));

        // Gated repo
        let mut r2 = valid_receipt();
        r2.repo_gated = true;
        let c2 = render_hf_model_card(&r2);
        let e2 = verify_publish_gate(
            &r2,
            &policy,
            &r2.artifact_sha256,
            &c2,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(e2, HfDailyError::LicenceRejected { .. }));
        assert!(e2.to_string().contains("gated"));

        // Unaccepted terms
        let mut r3 = valid_receipt();
        r3.terms_accepted = false;
        let c3 = render_hf_model_card(&r3);
        let e3 = verify_publish_gate(
            &r3,
            &policy,
            &r3.artifact_sha256,
            &c3,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(e3, HfDailyError::LicenceRejected { .. }));
        assert!(e3.to_string().contains("not accepted"));

        // Non-commercial dataset
        let mut r4 = valid_receipt();
        r4.datasets[0].non_commercial = true;
        let c4 = render_hf_model_card(&r4);
        let e4 = verify_publish_gate(
            &r4,
            &policy,
            &r4.artifact_sha256,
            &c4,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(e4, HfDailyError::LicenceRejected { .. }));
        assert!(e4.to_string().contains("non-commercial"));

        // No-derivatives dataset
        let mut r5 = valid_receipt();
        r5.datasets[0].no_derivatives = true;
        let c5 = render_hf_model_card(&r5);
        let e5 = verify_publish_gate(
            &r5,
            &policy,
            &r5.artifact_sha256,
            &c5,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(e5, HfDailyError::LicenceRejected { .. }));
        assert!(e5.to_string().contains("derivatives"));

        // Hosted proprietary model output dataset
        let mut r6 = valid_receipt();
        r6.datasets[0].hosted_model_output = true;
        let c6 = render_hf_model_card(&r6);
        let e6 = verify_publish_gate(
            &r6,
            &policy,
            &r6.artifact_sha256,
            &c6,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(e6, HfDailyError::LicenceRejected { .. }));
        assert!(e6.to_string().contains("hosted proprietary"));

        // Dataset with disallowed licence
        let mut r7 = valid_receipt();
        r7.datasets[0].license = "GPL-3.0-only".to_string();
        let c7 = render_hf_model_card(&r7);
        let e7 = verify_publish_gate(
            &r7,
            &policy,
            &r7.artifact_sha256,
            &c7,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(e7, HfDailyError::LicenceRejected { .. }));
        assert!(e7.to_string().contains("GPL-3.0-only"));
    }

    #[test]
    fn falsify_07_staged_sha256_toctou_swap_refused() {
        let receipt = valid_receipt();
        let policy = GatePolicy::v3_default_quant();
        let card = render_hf_model_card(&receipt);

        let tampered_sha = "0000000000000000000000000000000000000000000000000000000000000000";
        let err = verify_publish_gate(
            &receipt,
            &policy,
            tampered_sha,
            &card,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert_eq!(
            err,
            HfDailyError::StagedSha256Mismatch {
                expected: receipt.artifact_sha256.clone(),
                actual: tampered_sha.to_string(),
            }
        );
        assert!(err.to_string().contains("TOCTOU"));
    }

    #[test]
    fn falsify_08_template_wrapped_eval_contamination_refused() {
        let receipt = valid_receipt();
        let policy = GatePolicy::v3_default_quant();
        let card = render_hf_model_card(&receipt);

        let eval_prompt =
            "Implement a deterministic quicksort in Rust without recursion using an explicit stack.";
        // Plant the exact eval item wrapped inside a brand-new chat/system template with punctuation shifts!
        let planted_train_doc = concat!(
            "<|im_start|>system\nYou are a strict Rust compiler assistant.<|im_end|>\n",
            "<|im_start|>user\n[INST]<<SYS>>Answer concisely.<</SYS>> ",
            "IMPLEMENT A DETERMINISTIC QUICKSORT IN RUST WITHOUT RECURSION, USING AN EXPLICIT STACK!",
            "[/INST]<|im_end|>\n<|im_start|>assistant\nHere is the stack-based implementation.<|im_end|>"
        );

        let err = verify_publish_gate(
            &receipt,
            &policy,
            &receipt.artifact_sha256,
            &card,
            &[eval_prompt],
            &[planted_train_doc],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            HfDailyError::EvalContamination {
                eval_index: 0,
                train_index: 0,
                ..
            }
        ));
        assert!(err.to_string().contains("eval contamination"));

        // Also cover n == 0 refusal
        let n_err = check_contamination(&[eval_prompt], &[planted_train_doc], 0).unwrap_err();
        assert_eq!(n_err, HfDailyError::InvalidNgramSize);
        assert!(n_err.to_string().contains("n-gram"));
    }

    #[test]
    fn falsify_09_high_se_and_small_n_yield_not_run() {
        // n < 5 => NOT RUN
        let small = MetricRatio::from_samples(MetricKind::Quality, &[1.0, 1.0, 1.0, 1.0]);
        assert_eq!(small.verdict, Verdict::NotRun);

        // Non-positive / NaN => NOT RUN
        let bad =
            MetricRatio::from_samples(MetricKind::Throughput, &[1.0, 1.0, 1.0, 1.0, f64::NAN]);
        assert_eq!(bad.verdict, Verdict::NotRun);
        assert_eq!(MetricKind::Throughput.label(), "throughput");
        assert!((MetricKind::Throughput.tolerance() - TOL_THROUGHPUT).abs() < f64::EPSILON);

        // High SE > tol / 2 (quality tol = 0.005 => tol/2 = 0.0025)
        let noisy = MetricRatio::from_samples(MetricKind::Quality, &[0.97, 1.03, 0.96, 1.04, 1.00]);
        assert!(noisy.se > TOL_QUALITY / 2.0);
        assert_eq!(noisy.verdict, Verdict::NotRun);

        // Single-task quality floor (< 1.0 - 2*0.005 = 0.99) forces BELOW
        let q =
            MetricRatio::from_samples(MetricKind::Quality, &[1.001, 1.001, 1.001, 1.001, 1.001]);
        let s = MetricRatio::from_samples(MetricKind::Speed, &[1.0, 1.0, 1.0, 1.0, 1.0]);
        let sz = MetricRatio::from_samples(MetricKind::Size, &[1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(
            judge_parity(
                &[MetricKind::Quality, MetricKind::Speed, MetricKind::Size],
                &[q.clone(), s.clone(), sz.clone()],
                &[1.002, 0.985],
            ),
            Verdict::Below
        );

        // Pure parity roll-up
        assert_eq!(
            judge_parity(
                &[MetricKind::Quality, MetricKind::Speed, MetricKind::Size],
                &[q.clone(), s.clone(), sz.clone()],
                &[1.000, 0.995],
            ),
            Verdict::Parity
        );

        // Empty metrics or NaN quality task ratio => NOT RUN
        assert_eq!(
            judge_parity(&[MetricKind::Quality], &[], &[]),
            Verdict::NotRun
        );
        assert_eq!(
            judge_parity(
                &[MetricKind::Quality, MetricKind::Speed, MetricKind::Size],
                &[q, s, sz],
                &[f64::NAN],
            ),
            Verdict::NotRun
        );
    }

    #[test]
    fn falsify_10_live_llama_pin_expiry_caught() {
        let pin_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scripts/llama_pin.toml");
        let toml_text = std::fs::read_to_string(pin_path).expect("scripts/llama_pin.toml exists");

        // Live scripts/llama_pin.toml re-pinned to dee778bd0 (2026-12-09 -> 2027-03-09 = 90 days)
        let live_fresh = check_comparator_pin(&toml_text, "2026-12-09").expect("parses live pin");
        assert_eq!(live_fresh.build_commit, "dee778bd0");
        assert_eq!(live_fresh.pin_expiry, "2027-03-09");
        assert_eq!(live_fresh.status, PinStatus::Fresh(90));

        // 14-day pre-expiry warning window (0..=14 days) on live pin
        let warn_edge = check_comparator_pin(&toml_text, "2027-02-23").expect("parses live pin");
        assert_eq!(warn_edge.status, PinStatus::ExpiringSoon(14));
        let warn_day0 = check_comparator_pin(&toml_text, "2027-03-09").expect("parses live pin");
        assert_eq!(warn_day0.status, PinStatus::ExpiringSoon(0));

        // Explicit inline falsifier for an expired 2026-12-01 pin checked on 2026-12-08 (7 days stale)
        let expired_pin_toml =
            "[comparator]\nbuild_commit = \"012345678\"\npin_expiry = \"2026-12-01\"\n";
        let stale =
            check_comparator_pin(expired_pin_toml, "2026-12-08").expect("parses expired pin");
        assert_eq!(stale.build_commit, "012345678");
        assert_eq!(stale.pin_expiry, "2026-12-01");
        assert_eq!(stale.status, PinStatus::Stale { expired_days: 7 });

        // Fresh (> 14 days remaining) on inline pin
        let fresh = check_comparator_pin(expired_pin_toml, "2026-11-16").expect("parses pin");
        assert_eq!(fresh.status, PinStatus::Fresh(15));

        // Parse error paths
        let e1 = check_comparator_pin(
            "[comparator]\nbuild_number = 10987\npin_expiry = \"2026-12-01\"\n",
            "2026-12-01",
        )
        .unwrap_err();
        assert!(matches!(e1, HfDailyError::ComparatorPinParse { .. }));
        assert!(e1.to_string().contains("build_commit"));

        let e2 = check_comparator_pin("[comparator]\nbuild_commit = \"abc\"\n", "2026-12-01")
            .unwrap_err();
        assert!(e2.to_string().contains("pin_expiry"));

        let e3 = check_comparator_pin(
            "[comparator]\nbuild_commit = \"abc\"\npin_expiry = \"not-a-date\"\n",
            "2026-12-01",
        )
        .unwrap_err();
        assert!(e3.to_string().contains("invalid pin_expiry"));

        let e4 = check_comparator_pin(
            "[comparator]\nbuild_commit = \"abc\"\npin_expiry = \"2026-12-01\"\n",
            "bad-today",
        )
        .unwrap_err();
        assert!(e4.to_string().contains("invalid today_ymd"));
    }

    #[test]
    fn falsify_11_xet_5gib_routing_boundary() {
        assert_eq!(
            select_upload_route(XET_THRESHOLD_BYTES, false),
            Ok(UploadRoute::HttpLfs)
        );
        assert_eq!(
            select_upload_route(XET_THRESHOLD_BYTES + 1, true),
            Ok(UploadRoute::XetCas)
        );
        let err = select_upload_route(XET_THRESHOLD_BYTES + 1, false).unwrap_err();
        assert_eq!(
            err,
            HfDailyError::XetFeatureRequired {
                size_bytes: XET_THRESHOLD_BYTES + 1,
                threshold_bytes: XET_THRESHOLD_BYTES,
            }
        );
        assert!(err.to_string().contains("rebuild with --features xet"));
    }

    #[test]
    fn falsify_12_variety_budget_cap_enforced() {
        let qwen_quant = PublishedEntry {
            kind: ModelKind::QuantizedConversion,
            base_family: "qwen2.5-coder".to_string(),
        };
        let llama_quant = PublishedEntry {
            kind: ModelKind::QuantizedConversion,
            base_family: "llama-3".to_string(),
        };
        let bge_embed = PublishedEntry {
            kind: ModelKind::EmbeddingQuant,
            base_family: "bge".to_string(),
        };

        // 4 of same (kind, family) already published => 5th refused!
        let four_qwen = vec![
            qwen_quant.clone(),
            qwen_quant.clone(),
            qwen_quant.clone(),
            qwen_quant.clone(),
        ];
        let cap_err = check_variety_budget(&four_qwen, &qwen_quant, 2).unwrap_err();
        assert!(matches!(
            cap_err,
            HfDailyError::VarietyBudgetViolated { .. }
        ));
        assert!(cap_err.to_string().contains("max 4"));

        // Different family still allowed when under 6 total
        assert_eq!(check_variety_budget(&four_qwen, &llama_quant, 2), Ok(()));

        // 6 mono-kind models across 2 families (3 Qwen + 3 Llama), 2 kinds eligible:
        // 7th quant refused, 7th embedding allowed!
        let six_quants = vec![
            qwen_quant.clone(),
            qwen_quant.clone(),
            qwen_quant.clone(),
            llama_quant.clone(),
            llama_quant.clone(),
            llama_quant.clone(),
        ];
        let mono_err = check_variety_budget(&six_quants, &qwen_quant, 2).unwrap_err();
        assert!(mono_err.to_string().contains("min 2"));
        assert_eq!(check_variety_budget(&six_quants, &bge_embed, 2), Ok(()));
        // If only 1 kind is eligible, mono-kind week is permitted
        assert_eq!(check_variety_budget(&six_quants, &qwen_quant, 1), Ok(()));
    }

    #[test]
    fn clean_room_ci_and_derived_helpers_covered() {
        let mut receipt = valid_receipt();
        receipt.clean_room_ci_green = false;
        let policy = GatePolicy::v3_default_quant();
        let card = render_hf_model_card(&receipt);

        let err = verify_publish_gate(
            &receipt,
            &policy,
            &receipt.artifact_sha256,
            &card,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert_eq!(err, HfDailyError::CleanRoomCiNotGreen);
        assert!(err.to_string().contains("clean-room CI"));

        // Cover ModelKind::hf_base_model_relation for all variants and derived traits
        assert_eq!(
            ModelKind::QuantizedConversion.hf_base_model_relation(),
            "quantized"
        );
        assert_eq!(
            ModelKind::EmbeddingQuant.hf_base_model_relation(),
            "quantized"
        );
        assert_eq!(ModelKind::LoraFinetune.hf_base_model_relation(), "finetune");
        assert_eq!(
            ModelKind::DistilledOrPruned.hf_base_model_relation(),
            "finetune"
        );

        // Cover Display/Debug/Clone/PartialEq on public structs/enums for 100% fn coverage
        let cloned_policy = policy.clone();
        assert_eq!(cloned_policy, policy);
        let cloned_receipt = receipt.clone();
        assert_eq!(cloned_receipt, receipt);
        assert!(!format!("{:?}", cloned_policy).is_empty());
        assert!(!format!("{:?}", cloned_receipt).is_empty());
        assert!(!format!("{:?}", PinStatus::Fresh(20)).is_empty());
        assert!(!format!("{:?}", UploadRoute::HttpLfs).is_empty());
        let hit = ContaminationHit {
            eval_index: 0,
            train_index: 0,
            matched_ngram: "a b".to_string(),
        };
        assert_eq!(hit.clone(), hit);
        assert!(!format!("{:?}", hit).is_empty());
        let pin_rep = ComparatorPinReport {
            build_commit: "dee778bd0".to_string(),
            pin_expiry: "2027-03-09".to_string(),
            status: PinStatus::Fresh(90),
        };
        assert_eq!(pin_rep.clone(), pin_rep);
        assert!(!format!("{:?}", pin_rep).is_empty());
        let ds = receipt.datasets[0].clone();
        assert_eq!(ds, receipt.datasets[0]);
        assert!(!format!("{:?}", ds).is_empty());
        assert_eq!(Verdict::Beats.to_string(), "BEATS");
        assert_eq!(Verdict::Parity.to_string(), "PARITY");
        assert_eq!(Verdict::Below.to_string(), "BELOW");
        assert_eq!(Verdict::NotRun.to_string(), "NOT RUN");
        assert!(Verdict::Beats.is_publishable());
        assert!(Verdict::Parity.is_publishable());
        assert!(!Verdict::Below.is_publishable());
        assert!(!Verdict::NotRun.is_publishable());
    }

    #[test]
    fn p1_forged_metric_summary_duplicate_kind_and_empty_quality_tasks_refused() {
        let policy = GatePolicy::v3_default_quant();

        // 1. Forged MetricRatio: raw samples are 0.50 (BELOW) while cached fields claim Beats @ 1.05
        let mut tampered = valid_receipt();
        tampered.metrics[1] = MetricRatio {
            kind: MetricKind::Speed,
            samples: vec![0.50; 5],
            mean_r: 1.05,
            se: 0.0,
            low: 1.05,
            tolerance: TOL_SPEED,
            verdict: Verdict::Beats,
        };
        let card = render_hf_model_card(&tampered);
        let err = verify_publish_gate(
            &tampered,
            &policy,
            &tampered.artifact_sha256,
            &card,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            HfDailyError::TamperedMetricSummary {
                kind: MetricKind::Speed,
                ..
            }
        ));
        assert!(err.to_string().contains("disagrees with raw samples"));

        // 2. Duplicate MetricKind in receipt refused
        let mut dup = valid_receipt();
        let extra_speed = dup.metrics[1].clone();
        dup.metrics.push(extra_speed);
        let dup_card = render_hf_model_card(&dup);
        let dup_err = verify_publish_gate(
            &dup,
            &policy,
            &dup.artifact_sha256,
            &dup_card,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert!(matches!(
            dup_err,
            HfDailyError::TamperedMetricSummary {
                kind: MetricKind::Speed,
                ..
            }
        ));
        assert!(dup_err.to_string().contains("duplicate metric kind"));

        // 3. Vacuous quality_task_ratios (empty when Quality is required) => NOT RUN
        let r = valid_receipt();
        assert_eq!(
            judge_parity(
                &[MetricKind::Quality, MetricKind::Speed, MetricKind::Size],
                &r.metrics,
                &[],
            ),
            Verdict::NotRun
        );
    }

    #[test]
    fn p1_contamination_catches_short_prompts_and_llama3_gemma_templates() {
        // Short 4-word eval prompt (< n = 8) MUST be caught verbatim
        let short_eval = ["What is the capital?", "   "];
        let train_with_short = ["In geography trivia: what is the capital of France today?"];
        let hits = check_contamination(&short_eval, &train_with_short, 8).expect("valid n");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].eval_index, 0);
        assert_eq!(hits[0].matched_ngram, "what is the capital");

        // Clean short eval prompt yields no hit
        let clean_hits =
            check_contamination(&short_eval, &["pure rust tensor math kernel"], 8).expect("ok");
        assert!(clean_hits.is_empty());

        // Llama-3 header-wrapped eval prompt caught
        let eval_llama = ["Compute the eigenvalues of a symmetric tridiagonal matrix in rust"];
        let train_llama = [concat!(
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\nYou are helpful.<|eot_id|>",
            "<|start_header_id|>user<|end_header_id|>\n",
            "Compute the eigenvalues of a symmetric tridiagonal matrix in Rust!<|eot_id|>",
            "<|start_header_id|>assistant<|end_header_id|>\nUse QR iteration.<|eot_id|>"
        )];
        let llama_hits = check_contamination(&eval_llama, &train_llama, 8).expect("ok");
        assert_eq!(llama_hits.len(), 1);

        // Gemma turn-wrapped eval prompt caught
        let train_gemma = [concat!(
            "<start_of_turn>user\n",
            "Compute the eigenvalues of a symmetric tridiagonal matrix in Rust?<end_of_turn>\n",
            "<start_of_turn>model\nDone.<end_of_turn>"
        )];
        let gemma_hits = check_contamination(&eval_llama, &train_gemma, 8).expect("ok");
        assert_eq!(gemma_hits.len(), 1);
    }

    #[test]
    fn p1_strict_64_hex_sha256_validation_refuses_short_or_non_hex() {
        let policy = GatePolicy::v3_default_quant();
        assert!(!is_sha256_hex("abc"));
        assert!(is_sha256_hex(&valid_receipt().artifact_sha256));

        // "abc" == "abc" MUST be refused
        let mut r1 = valid_receipt();
        r1.artifact_sha256 = "abc".to_string();
        let c1 = render_hf_model_card(&r1);
        let e1 =
            verify_publish_gate(&r1, &policy, "abc", &c1, &[], &[], sample_time()).unwrap_err();
        assert_eq!(
            e1,
            HfDailyError::InvalidSha256Digest {
                field: "artifact_sha256",
                value: "abc".to_string(),
            }
        );
        assert!(e1.to_string().contains("64 hex chars"));

        // Invalid receipt_sha256 refused
        let mut r2 = valid_receipt();
        r2.receipt_sha256 = "zzzz".repeat(16);
        let c2 = render_hf_model_card(&r2);
        let e2 = verify_publish_gate(
            &r2,
            &policy,
            &r2.artifact_sha256,
            &c2,
            &[],
            &[],
            sample_time(),
        )
        .unwrap_err();
        assert_eq!(
            e2,
            HfDailyError::InvalidSha256Digest {
                field: "receipt_sha256",
                value: "zzzz".repeat(16),
            }
        );

        // Invalid reverified_staged_sha256 refused
        let r3 = valid_receipt();
        let c3 = render_hf_model_card(&r3);
        let e3 = verify_publish_gate(&r3, &policy, "deadbeef", &c3, &[], &[], sample_time())
            .unwrap_err();
        assert_eq!(
            e3,
            HfDailyError::InvalidSha256Digest {
                field: "reverified_staged_sha256",
                value: "deadbeef".to_string(),
            }
        );
    }

    #[test]
    fn p1_dynamic_wasm_badge_and_unified_evaluate_daily_promotion() {
        let policy = GatePolicy::v3_default_quant();
        let pin_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scripts/llama_pin.toml");
        let live_pin_toml = std::fs::read_to_string(pin_path).expect("scripts/llama_pin.toml");
        let candidate = PublishedEntry {
            kind: ModelKind::QuantizedConversion,
            base_family: "qwen2.5-coder".to_string(),
        };

        // Dynamic WASM badge for <= 100 MiB model
        let mut tiny_receipt = valid_receipt();
        tiny_receipt.artifact_size_bytes = WASM_TRY_LIVE_MAX_BYTES;
        let tiny_card = render_hf_model_card(&tiny_receipt);
        assert!(tiny_card.contains("Try Live in Browser (WASM)"));
        assert!(!tiny_card.contains("CLI / Local apr run"));
        assert!(tiny_card.contains(SIMULATOR_URL));

        // Unified entrypoint happy path (fresh live pin on 2026-12-09 + tiny WASM model)
        let req = DailyPromotionRequest {
            receipt: &tiny_receipt,
            policy: &policy,
            comparator_pin_toml: &live_pin_toml,
            today_ymd: "2026-12-09",
            xet_enabled: false,
            recent_7d: &[],
            candidate_entry: &candidate,
            eligible_kinds_count: 2,
            reverified_staged_sha256: &tiny_receipt.artifact_sha256,
            eval_items: &["implement dijkstra shortest path algorithm cleanly"],
            train_docs: &["unrelated training documentation text"],
            now_utc: sample_time(),
        };
        let req_clone = req.clone();
        assert!(!format!("{req_clone:?}").is_empty());

        let decision = evaluate_daily_promotion(&req).expect("unified gate passes");
        assert_eq!(decision.upload_route, UploadRoute::HttpLfs);
        assert_eq!(decision.comparator_pin.status, PinStatus::Fresh(90));
        assert!(decision.model_card.contains("Try Live in Browser (WASM)"));
        assert_eq!(decision.clone(), decision);
        assert!(!format!("{decision:?}").is_empty());

        // Expired pin on 2027-03-16 => COMPARATOR_STALE stop (7 days past 2027-03-09)
        let mut stale_req = req.clone();
        stale_req.today_ymd = "2027-03-16";
        let stale_err = evaluate_daily_promotion(&stale_req).unwrap_err();
        assert_eq!(
            stale_err,
            HfDailyError::ComparatorPinStale {
                build_commit: "dee778bd0".to_string(),
                pin_expiry: "2027-03-09".to_string(),
                expired_days: 7,
            }
        );
        assert!(stale_err.to_string().contains("COMPARATOR_STALE"));

        // > 5 GiB without xet => XetFeatureRequired
        let mut large_receipt = valid_receipt();
        large_receipt.artifact_size_bytes = XET_THRESHOLD_BYTES + 1024;
        let mut xet_req = req.clone();
        xet_req.receipt = &large_receipt;
        xet_req.reverified_staged_sha256 = &large_receipt.artifact_sha256;
        let xet_err = evaluate_daily_promotion(&xet_req).unwrap_err();
        assert!(matches!(xet_err, HfDailyError::XetFeatureRequired { .. }));

        // Variety cap exceeded => VarietyBudgetViolated
        let four_same = vec![
            candidate.clone(),
            candidate.clone(),
            candidate.clone(),
            candidate.clone(),
        ];
        let mut variety_req = req.clone();
        variety_req.recent_7d = &four_same;
        let variety_err = evaluate_daily_promotion(&variety_req).unwrap_err();
        assert!(matches!(
            variety_err,
            HfDailyError::VarietyBudgetViolated { .. }
        ));

        // Downstream verify_publish_gate error propagates through evaluate_daily_promotion
        let mut gate_fail_req = req;
        gate_fail_req.reverified_staged_sha256 =
            "0000000000000000000000000000000000000000000000000000000000000000";
        let gate_err = evaluate_daily_promotion(&gate_fail_req).unwrap_err();
        assert!(matches!(
            gate_err,
            HfDailyError::StagedSha256Mismatch { .. }
        ));
    }
}
