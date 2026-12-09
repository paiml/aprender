//! Thin pure-Rust CLI engine for `hf-daily-gate` (`HF-DAILY-001` v3).
//!
//! Reads the owner-protected YAML gate config & licence allowlist, pinned `llama_pin.toml`,
//! and candidate receipt JSON, invokes [`crate::hf_daily::evaluate_daily_promotion`], writes
//! the verified HF model card on `PASS`, and emits a structured JSON verdict with exit codes:
//! - `0`: `PASS` (promotion approved; `--out-card` written if requested)
//! - `1`: `REFUSED` (gate or preflight falsifier refused promotion)
//! - `2`: `INVALID_INPUT` (unreadable file, malformed JSON/YAML, or output write error)

use crate::hf_daily::{
    evaluate_daily_promotion, DailyPromotionDecision, DailyPromotionRequest, DatasetProvenance,
    GatePolicy, HfDailyError, MetricKind, MetricRatio, ModelKind, PinStatus, PublishReceipt,
    PublishedEntry, UploadRoute, Verdict, DEFAULT_CONTAMINATION_NGRAM, MAX_RECEIPT_AGE_HOURS,
};
use chrono::{DateTime, Utc};
use clap::Args;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use thiserror::Error;

/// Exit code for an approved promotion (`PASS`).
pub const EXIT_PASS: u8 = 0;
/// Exit code for a gate refusal (`REFUSED`).
pub const EXIT_REFUSED: u8 = 1;
/// Exit code for invalid CLI/file input (`INVALID_INPUT`).
pub const EXIT_INVALID_INPUT: u8 = 2;

/// CLI arguments for the `hf-daily-gate` subcommand.
#[derive(Debug, Clone, Args, PartialEq, Eq)]
pub struct HfDailyGateArgs {
    /// Path to the signed gate receipt JSON file.
    #[arg(long, value_name = "JSON")]
    pub receipt: PathBuf,

    /// Re-downloaded staged artifact SHA-256 hex digest (64 hex chars).
    #[arg(long, value_name = "HEX")]
    pub staged_sha256: String,

    /// Path to owner-protected `licence-allowlist.yaml`.
    #[arg(long, value_name = "YAML")]
    pub allowlist: PathBuf,

    /// Path to owner-protected `gate-config.yaml`.
    #[arg(long, value_name = "YAML")]
    pub gate_config: PathBuf,

    /// Path to pinned `scripts/llama_pin.toml`.
    #[arg(long, value_name = "TOML")]
    pub llama_pin: PathBuf,

    /// Current UTC calendar date (`YYYY-MM-DD`) for comparator pin freshness.
    #[arg(long, value_name = "YYYY-MM-DD")]
    pub today: String,

    /// Whether the gate binary was compiled with `--features xet`.
    #[arg(long, default_value_t = false)]
    pub xet_enabled: bool,

    /// Optional path to write the verified Hugging Face `README.md` model card on PASS.
    #[arg(long, value_name = "README.md")]
    pub out_card: Option<PathBuf>,
}

/// Input parsing or I/O errors (mapped to exit code `2`).
#[derive(Error, Debug, PartialEq, Eq)]
pub enum GateInputError {
    /// Failed to read an input file.
    #[error("failed to read {label} '{path}': {reason}")]
    ReadFile {
        /// Human-readable input label.
        label: &'static str,
        /// File path that could not be read.
        path: String,
        /// Underlying OS error string.
        reason: String,
    },

    /// Failed to write the verified model card.
    #[error("failed to write model card '{path}': {reason}")]
    WriteCard {
        /// Destination card path.
        path: String,
        /// Underlying OS error string.
        reason: String,
    },

    /// Malformed YAML allowlist or gate config.
    #[error("invalid YAML in {label}: {detail}")]
    InvalidYaml {
        /// Config label.
        label: &'static str,
        /// Parse error detail.
        detail: String,
    },

    /// Malformed receipt JSON or missing required field.
    #[error("invalid receipt JSON: {detail}")]
    InvalidJson {
        /// Parse or schema error detail.
        detail: String,
    },
}

/// Parsed receipt bundle loaded from `--receipt <json>`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedReceiptBundle {
    /// Core `PublishReceipt` passed to `verify_publish_gate`.
    pub receipt: PublishReceipt,
    /// Candidate entry for rolling 7-day variety cap.
    pub candidate_entry: PublishedEntry,
    /// Rolling 7-day published entries.
    pub recent_7d: Vec<PublishedEntry>,
    /// Number of currently eligible model kinds.
    pub eligible_kinds_count: usize,
    /// Held-out eval items for contamination check.
    pub eval_items: Vec<String>,
    /// Training/calibration docs for contamination check.
    pub train_docs: Vec<String>,
}

/// Parse SPDX identifiers from `evidence/hf-daily/licence-allowlist.yaml`.
///
/// # Errors
///
/// Returns `GateInputError::InvalidYaml` if no `spdx:` entries are present.
pub fn parse_licence_allowlist_yaml(yaml_text: &str) -> Result<Vec<String>, GateInputError> {
    let mut licences = Vec::new();
    let mut in_allowed = false;

    for raw in yaml_text.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !raw.starts_with(' ') && !raw.starts_with('\t') {
            in_allowed = trimmed == "allowed_licences:";
            continue;
        }
        if in_allowed {
            if let Some(spdx) = extract_spdx_scalar(trimmed) {
                licences.push(spdx);
            }
        }
    }

    if licences.is_empty() {
        return Err(GateInputError::InvalidYaml {
            label: "licence-allowlist.yaml",
            detail: "no allowed_licences spdx entries found".to_string(),
        });
    }
    Ok(licences)
}

fn extract_spdx_scalar(trimmed: &str) -> Option<String> {
    let rest = trimmed
        .strip_prefix("- spdx:")
        .or_else(|| trimmed.strip_prefix("spdx:"))?;
    let val = unquote_yaml_scalar(rest);
    if val.is_empty() {
        None
    } else {
        Some(val)
    }
}

/// Parse owner-protected `evidence/hf-daily/gate-config.yaml` and combine with allowlist.
///
/// # Errors
///
/// Returns `GateInputError::InvalidYaml` if required keys are missing or non-numeric.
pub fn parse_gate_config_yaml(
    yaml_text: &str,
    allowed_licences: Vec<String>,
    required_metrics: Vec<MetricKind>,
) -> Result<GatePolicy, GateInputError> {
    let fields = extract_yaml_section_scalars(yaml_text, &["receipt", "measurement"]);

    let gate_identity = required_yaml_field(&fields, "receipt.gate_identity")?;
    let producer_identity = required_yaml_field(&fields, "receipt.producer_identity")?;
    let max_age_str = fields
        .get("receipt.max_receipt_age_hours")
        .cloned()
        .unwrap_or_else(|| MAX_RECEIPT_AGE_HOURS.to_string());
    let max_receipt_age_hours =
        max_age_str
            .parse::<f64>()
            .map_err(|_| GateInputError::InvalidYaml {
                label: "gate-config.yaml",
                detail: format!("invalid max_receipt_age_hours '{max_age_str}'"),
            })?;
    let ngram_str = fields
        .get("measurement.contamination_ngram_n")
        .cloned()
        .unwrap_or_else(|| DEFAULT_CONTAMINATION_NGRAM.to_string());
    let contamination_ngram_n =
        ngram_str
            .parse::<usize>()
            .map_err(|_| GateInputError::InvalidYaml {
                label: "gate-config.yaml",
                detail: format!("invalid contamination_ngram_n '{ngram_str}'"),
            })?;

    Ok(GatePolicy {
        gate_identity,
        producer_identity,
        max_receipt_age_hours,
        allowed_licences,
        required_metrics,
        contamination_ngram_n,
    })
}

fn required_yaml_field(
    fields: &BTreeMap<String, String>,
    key: &str,
) -> Result<String, GateInputError> {
    fields
        .get(key)
        .filter(|v| !v.is_empty())
        .cloned()
        .ok_or_else(|| GateInputError::InvalidYaml {
            label: "gate-config.yaml",
            detail: format!("missing required key '{key}'"),
        })
}

fn extract_yaml_section_scalars(yaml_text: &str, sections: &[&str]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut current: Option<String> = None;

    for raw in yaml_text.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !raw.starts_with(' ') && !raw.starts_with('\t') {
            current = trimmed
                .strip_suffix(':')
                .filter(|sec| sections.contains(sec))
                .map(str::to_string);
            continue;
        }
        if let Some(sec) = &current {
            if let Some((k, v)) = trimmed.split_once(':') {
                let key = k.trim();
                let val = unquote_yaml_scalar(v);
                out.insert(format!("{sec}.{key}"), val);
            }
        }
    }

    out
}

fn unquote_yaml_scalar(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(stripped) = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| {
            trimmed
                .strip_prefix('\'')
                .and_then(|s| s.strip_suffix('\''))
        })
    {
        stripped.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Minimal zero-dependency JSON value for parsing `--receipt <json>`.
#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> GateInputError {
        GateInputError::InvalidJson {
            detail: format!("at byte {}: {}", self.pos, msg.into()),
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, GateInputError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true").map(|()| JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false").map(|()| JsonVal::Bool(false)),
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(JsonVal::Num),
            _ => Err(self.err("unexpected token")),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), GateInputError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn parse_string(&mut self) -> Result<String, GateInputError> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = self.parse_escape()?;
                out.push(esc);
            } else {
                out.push(char::from(b));
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_escape(&mut self) -> Result<char, GateInputError> {
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(self.err("unterminated escape"));
        };
        self.pos += 1;
        match b {
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'/' => Ok('/'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            _ => Err(self.err("unsupported escape sequence")),
        }
    }

    fn parse_number(&mut self) -> Result<f64, GateInputError> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = &self.src[start..self.pos];
        s.parse::<f64>()
            .map_err(|_| self.err(format!("invalid number '{s}'")))
    }

    fn parse_array(&mut self) -> Result<JsonVal, GateInputError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, GateInputError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key in object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }
}

fn json_obj<'a>(
    val: &'a JsonVal,
    ctx: &str,
) -> Result<&'a BTreeMap<String, JsonVal>, GateInputError> {
    match val {
        JsonVal::Obj(map) => Ok(map),
        _ => Err(GateInputError::InvalidJson {
            detail: format!("expected JSON object for '{ctx}'"),
        }),
    }
}

fn req_str(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<String, GateInputError> {
    match obj.get(key) {
        Some(JsonVal::Str(s)) => Ok(s.clone()),
        _ => Err(GateInputError::InvalidJson {
            detail: format!("missing or non-string field '{key}'"),
        }),
    }
}

fn req_bool(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<bool, GateInputError> {
    match obj.get(key) {
        Some(JsonVal::Bool(b)) => Ok(*b),
        _ => Err(GateInputError::InvalidJson {
            detail: format!("missing or non-boolean field '{key}'"),
        }),
    }
}

fn req_u64(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<u64, GateInputError> {
    match obj.get(key) {
        Some(JsonVal::Num(n)) if *n >= 0.0 && n.is_finite() => Ok(*n as u64),
        _ => Err(GateInputError::InvalidJson {
            detail: format!("missing or non-u64 field '{key}'"),
        }),
    }
}

fn req_f64_array(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<Vec<f64>, GateInputError> {
    let Some(JsonVal::Arr(arr)) = obj.get(key) else {
        return Err(GateInputError::InvalidJson {
            detail: format!("missing or non-array field '{key}'"),
        });
    };
    arr.iter()
        .map(|v| match v {
            JsonVal::Num(n) => Ok(*n),
            _ => Err(GateInputError::InvalidJson {
                detail: format!("non-numeric element in '{key}'"),
            }),
        })
        .collect()
}

fn opt_str_array(
    obj: &BTreeMap<String, JsonVal>,
    key: &str,
) -> Result<Vec<String>, GateInputError> {
    let Some(val) = obj.get(key) else {
        return Ok(Vec::new());
    };
    let JsonVal::Arr(arr) = val else {
        return Err(GateInputError::InvalidJson {
            detail: format!("non-array field '{key}'"),
        });
    };
    arr.iter()
        .map(|v| match v {
            JsonVal::Str(s) => Ok(s.clone()),
            _ => Err(GateInputError::InvalidJson {
                detail: format!("non-string element in '{key}'"),
            }),
        })
        .collect()
}

fn parse_model_kind(s: &str) -> Result<ModelKind, GateInputError> {
    match s {
        "quantized_conversion" => Ok(ModelKind::QuantizedConversion),
        "embedding_quant" => Ok(ModelKind::EmbeddingQuant),
        "lora_finetune" => Ok(ModelKind::LoraFinetune),
        "distilled_or_pruned" => Ok(ModelKind::DistilledOrPruned),
        _ => Err(GateInputError::InvalidJson {
            detail: format!("unknown model kind '{s}'"),
        }),
    }
}

fn parse_metric_kind(s: &str) -> Result<MetricKind, GateInputError> {
    match s {
        "quality" => Ok(MetricKind::Quality),
        "speed" => Ok(MetricKind::Speed),
        "throughput" => Ok(MetricKind::Throughput),
        "size" => Ok(MetricKind::Size),
        _ => Err(GateInputError::InvalidJson {
            detail: format!("unknown metric kind '{s}'"),
        }),
    }
}

fn parse_verdict(s: &str) -> Result<Verdict, GateInputError> {
    match s {
        "BEATS" => Ok(Verdict::Beats),
        "PARITY" => Ok(Verdict::Parity),
        "BELOW" => Ok(Verdict::Below),
        "NOT RUN" => Ok(Verdict::NotRun),
        _ => Err(GateInputError::InvalidJson {
            detail: format!("unknown verdict '{s}'"),
        }),
    }
}

fn parse_rfc3339_utc(s: &str, field: &str) -> Result<DateTime<Utc>, GateInputError> {
    DateTime::parse_from_rfc3339(s)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| GateInputError::InvalidJson {
            detail: format!("invalid RFC3339 '{field}': {e}"),
        })
}

fn parse_metrics_array(
    obj: &BTreeMap<String, JsonVal>,
) -> Result<Vec<MetricRatio>, GateInputError> {
    let Some(JsonVal::Arr(arr)) = obj.get("metrics") else {
        return Err(GateInputError::InvalidJson {
            detail: "missing or non-array field 'metrics'".to_string(),
        });
    };
    arr.iter()
        .map(|item| {
            let m = json_obj(item, "metrics[]")?;
            let kind = parse_metric_kind(&req_str(m, "kind")?)?;
            let samples = req_f64_array(m, "samples")?;
            let mut ratio = MetricRatio::from_samples(kind, &samples);
            if let Some(JsonVal::Num(v)) = m.get("mean_r") {
                ratio.mean_r = *v;
            }
            if let Some(JsonVal::Str(v)) = m.get("verdict") {
                ratio.verdict = parse_verdict(v)?;
            }
            Ok(ratio)
        })
        .collect()
}

fn parse_datasets_array(
    obj: &BTreeMap<String, JsonVal>,
) -> Result<Vec<DatasetProvenance>, GateInputError> {
    let Some(val) = obj.get("datasets") else {
        return Ok(Vec::new());
    };
    let JsonVal::Arr(arr) = val else {
        return Err(GateInputError::InvalidJson {
            detail: "non-array field 'datasets'".to_string(),
        });
    };
    arr.iter()
        .map(|item| {
            let d = json_obj(item, "datasets[]")?;
            Ok(DatasetProvenance {
                name: req_str(d, "name")?,
                license: req_str(d, "license")?,
                non_commercial: req_bool(d, "non_commercial")?,
                no_derivatives: req_bool(d, "no_derivatives")?,
                hosted_model_output: req_bool(d, "hosted_model_output")?,
            })
        })
        .collect()
}

fn parse_recent_7d(obj: &BTreeMap<String, JsonVal>) -> Result<Vec<PublishedEntry>, GateInputError> {
    let Some(val) = obj.get("recent_7d") else {
        return Ok(Vec::new());
    };
    let JsonVal::Arr(arr) = val else {
        return Err(GateInputError::InvalidJson {
            detail: "non-array field 'recent_7d'".to_string(),
        });
    };
    arr.iter()
        .map(|item| {
            let e = json_obj(item, "recent_7d[]")?;
            Ok(PublishedEntry {
                kind: parse_model_kind(&req_str(e, "kind")?)?,
                base_family: req_str(e, "base_family")?,
            })
        })
        .collect()
}

/// Parse a candidate gate receipt JSON document into a [`LoadedReceiptBundle`].
///
/// # Errors
///
/// Returns `GateInputError::InvalidJson` on syntax or schema errors.
pub fn parse_receipt_json(json_text: &str) -> Result<LoadedReceiptBundle, GateInputError> {
    let mut parser = JsonParser::new(json_text);
    let root = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.err("trailing content after JSON value"));
    }
    let obj = json_obj(&root, "root")?;

    let kind = parse_model_kind(&req_str(obj, "kind")?)?;
    let base_model = req_str(obj, "base_model")?;
    let base_family = match obj.get("base_family") {
        Some(JsonVal::Str(s)) => s.clone(),
        _ => base_model.clone(),
    };
    let eligible_kinds_count = match obj.get("eligible_kinds_count") {
        Some(JsonVal::Num(n)) if *n >= 0.0 && n.is_finite() => *n as usize,
        _ => 2,
    };
    if obj.contains_key("now_utc") {
        return Err(GateInputError::InvalidJson {
            detail: "'now_utc' clock override is forbidden in receipt JSON; gate enforces system Utc::now()"
                .to_string(),
        });
    }

    let receipt = PublishReceipt {
        repo_id: req_str(obj, "repo_id")?,
        base_model,
        kind,
        pipeline_tag: req_str(obj, "pipeline_tag")?,
        quant_level: req_str(obj, "quant_level")?,
        license: req_str(obj, "license")?,
        repo_gated: req_bool(obj, "repo_gated")?,
        terms_accepted: req_bool(obj, "terms_accepted")?,
        attribution: req_str(obj, "attribution")?,
        course_name: req_str(obj, "course_name")?,
        datasets: parse_datasets_array(obj)?,
        clean_room_ci_green: req_bool(obj, "clean_room_ci_green")?,
        artifact_size_bytes: req_u64(obj, "artifact_size_bytes")?,
        artifact_sha256: req_str(obj, "artifact_sha256")?,
        apr_version: req_str(obj, "apr_version")?,
        oracle_commit: req_str(obj, "oracle_commit")?,
        host: req_str(obj, "host")?,
        receipt_id: req_str(obj, "receipt_id")?,
        receipt_sha256: req_str(obj, "receipt_sha256")?,
        signer_identity: req_str(obj, "signer_identity")?,
        measured_at: parse_rfc3339_utc(&req_str(obj, "measured_at")?, "measured_at")?,
        metrics: parse_metrics_array(obj)?,
        quality_task_ratios: req_f64_array(obj, "quality_task_ratios")?,
        verdict: parse_verdict(&req_str(obj, "verdict")?)?,
    };

    Ok(LoadedReceiptBundle {
        candidate_entry: PublishedEntry { kind, base_family },
        receipt,
        recent_7d: parse_recent_7d(obj)?,
        eligible_kinds_count,
        eval_items: opt_str_array(obj, "eval_items")?,
        train_docs: opt_str_array(obj, "train_docs")?,
    })
}

fn required_metrics_for_kind(kind: ModelKind) -> Vec<MetricKind> {
    match kind {
        ModelKind::LoraFinetune => vec![
            MetricKind::Quality,
            MetricKind::Speed,
            MetricKind::Throughput,
            MetricKind::Size,
        ],
        ModelKind::QuantizedConversion
        | ModelKind::EmbeddingQuant
        | ModelKind::DistilledOrPruned => {
            vec![MetricKind::Quality, MetricKind::Speed, MetricKind::Size]
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn read_input_file(label: &'static str, path: &std::path::Path) -> Result<String, GateInputError> {
    fs::read_to_string(path).map_err(|e| GateInputError::ReadFile {
        label,
        path: path.display().to_string(),
        reason: e.to_string(),
    })
}

fn format_pass_json(
    receipt: &PublishReceipt,
    decision: &DailyPromotionDecision,
    card_written: bool,
) -> String {
    let route = match decision.upload_route {
        UploadRoute::HttpLfs => "http_lfs",
        UploadRoute::XetCas => "xet_cas",
    };
    let (pin_state, pin_days) = match decision.comparator_pin.status {
        PinStatus::Fresh(d) => ("fresh", d),
        PinStatus::ExpiringSoon(d) => ("expiring_soon", d),
        PinStatus::Stale { expired_days } => ("stale", -expired_days),
    };
    format!(
        "{{\"status\":\"PASS\",\"repo_id\":\"{}\",\"verdict\":\"{}\",\"upload_route\":\"{route}\",\"comparator_pin_status\":\"{pin_state}\",\"comparator_pin_days\":{pin_days},\"card_written\":{card_written}}}",
        json_escape(&receipt.repo_id),
        receipt.verdict
    )
}

fn format_error_json(status: &str, message: &str) -> String {
    format!(
        "{{\"status\":\"{status}\",\"error\":\"{}\"}}",
        json_escape(message)
    )
}

enum GateRunOutcome {
    Pass(String),
    Refused(HfDailyError),
    InvalidInput(GateInputError),
}

struct LoadedGateInputs {
    bundle: LoadedReceiptBundle,
    policy: GatePolicy,
    llama_pin_text: String,
}

fn load_gate_inputs(args: &HfDailyGateArgs) -> Result<LoadedGateInputs, GateInputError> {
    let receipt_text = read_input_file("receipt", &args.receipt)?;
    let allowlist_text = read_input_file("allowlist", &args.allowlist)?;
    let gate_cfg_text = read_input_file("gate-config", &args.gate_config)?;
    let llama_pin_text = read_input_file("llama-pin", &args.llama_pin)?;

    let bundle = parse_receipt_json(&receipt_text)?;
    let allowed_licences = parse_licence_allowlist_yaml(&allowlist_text)?;
    let policy = parse_gate_config_yaml(
        &gate_cfg_text,
        allowed_licences,
        required_metrics_for_kind(bundle.receipt.kind),
    )?;
    Ok(LoadedGateInputs {
        bundle,
        policy,
        llama_pin_text,
    })
}

fn run_gate_inner(args: &HfDailyGateArgs) -> GateRunOutcome {
    let loaded = match load_gate_inputs(args) {
        Ok(l) => l,
        Err(e) => return GateRunOutcome::InvalidInput(e),
    };

    let eval_refs: Vec<&str> = loaded
        .bundle
        .eval_items
        .iter()
        .map(String::as_str)
        .collect();
    let train_refs: Vec<&str> = loaded
        .bundle
        .train_docs
        .iter()
        .map(String::as_str)
        .collect();
    let req = DailyPromotionRequest {
        receipt: &loaded.bundle.receipt,
        policy: &loaded.policy,
        comparator_pin_toml: &loaded.llama_pin_text,
        today_ymd: &args.today,
        xet_enabled: args.xet_enabled,
        recent_7d: &loaded.bundle.recent_7d,
        candidate_entry: &loaded.bundle.candidate_entry,
        eligible_kinds_count: loaded.bundle.eligible_kinds_count,
        reverified_staged_sha256: &args.staged_sha256,
        eval_items: &eval_refs,
        train_docs: &train_refs,
        now_utc: Utc::now(),
    };

    let decision = match evaluate_daily_promotion(&req) {
        Ok(d) => d,
        Err(e) => return GateRunOutcome::Refused(e),
    };

    let mut card_written = false;
    if let Some(out_path) = &args.out_card {
        if let Err(e) = fs::write(out_path, &decision.model_card) {
            return GateRunOutcome::InvalidInput(GateInputError::WriteCard {
                path: out_path.display().to_string(),
                reason: e.to_string(),
            });
        }
        card_written = true;
    }

    GateRunOutcome::Pass(format_pass_json(
        &loaded.bundle.receipt,
        &decision,
        card_written,
    ))
}

/// Execute `hf-daily-gate` and return `(exit_code, structured_json_line)`.
///
/// Exit codes: `0` = `PASS`, `1` = `REFUSED`, `2` = `INVALID_INPUT`.
#[must_use]
pub fn execute_hf_daily_gate(args: &HfDailyGateArgs) -> (u8, String) {
    match run_gate_inner(args) {
        GateRunOutcome::Pass(json) => (EXIT_PASS, json),
        GateRunOutcome::Refused(err) => {
            (EXIT_REFUSED, format_error_json("REFUSED", &err.to_string()))
        }
        GateRunOutcome::InvalidInput(err) => (
            EXIT_INVALID_INPUT,
            format_error_json("INVALID_INPUT", &err.to_string()),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const VALID_SHA: &str = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2";
    const RECEIPT_SHA: &str = "f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5d4c3b2a1f6e5";

    fn repo_file(rel: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel)
    }

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("hf-daily-cmd-test-{}-{name}", std::process::id()))
    }

    fn valid_receipt_json_with_measured_at(
        size_bytes: u64,
        kind: &str,
        verdict: &str,
        measured_at: &str,
    ) -> String {
        format!(
            r#"{{
  "repo_id": "paiml/Qwen2.5-Coder-7B-Instruct-APR-GGUF",
  "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
  "base_family": "qwen2.5-coder",
  "kind": "{kind}",
  "pipeline_tag": "text-generation",
  "quant_level": "Q4_K_M",
  "license": "Apache-2.0",
  "repo_gated": false,
  "terms_accepted": true,
  "attribution": "Apache-2.0 NOTICE\tretained\nfrom \"Qwen\\base\" \/ upstream.\r",
  "course_name": "Sovereign AI Quantization",
  "datasets": [
    {{
      "name": "paiml-open-calib",
      "license": "MIT",
      "non_commercial": false,
      "no_derivatives": false,
      "hosted_model_output": false
    }}
  ],
  "clean_room_ci_green": true,
  "artifact_size_bytes": {size_bytes},
  "artifact_sha256": "{VALID_SHA}",
  "apr_version": "0.76.1",
  "oracle_commit": "dee778bd0",
  "host": "gx10",
  "receipt_id": "rcpt-001",
  "receipt_sha256": "{RECEIPT_SHA}",
  "signer_identity": "hf-daily-gate",
  "measured_at": "{measured_at}",
  "eligible_kinds_count": 2,
  "recent_7d": [
    {{"kind": "embedding_quant", "base_family": "bge"}}
  ],
  "eval_items": ["implement a lock free ring buffer in rust"],
  "train_docs": ["unrelated linear algebra documentation"],
  "metrics": [
    {{"kind": "quality", "samples": [1.0005, 1.0002, 1.0008, 1.0004, 1.0006]}},
    {{"kind": "speed", "samples": [1.0410, 1.0430, 1.0400, 1.0420, 1.0440]}},
    {{"kind": "size", "samples": [1.0000, 1.0000, 1.0000, 1.0000, 1.0000]}}
  ],
  "quality_task_ratios": [0.9990, 1.0010, 0.9985],
  "verdict": "{verdict}"
}}"#
        )
    }

    fn valid_receipt_json(size_bytes: u64, kind: &str, verdict: &str) -> String {
        let fresh_ts = (Utc::now() - chrono::Duration::hours(1)).to_rfc3339();
        valid_receipt_json_with_measured_at(size_bytes, kind, verdict, &fresh_ts)
    }

    #[test]
    fn cli_end_to_end_pass_writes_card_and_uses_live_configs() {
        let rcpt_path = temp_path("pass-receipt.json");
        let card_path = temp_path("pass-README.md");
        fs::write(
            &rcpt_path,
            valid_receipt_json(4_683_075_200, "quantized_conversion", "BEATS"),
        )
        .expect("write receipt");

        let args = HfDailyGateArgs {
            receipt: rcpt_path.clone(),
            staged_sha256: VALID_SHA.to_string(),
            allowlist: repo_file("evidence/hf-daily/licence-allowlist.yaml"),
            gate_config: repo_file("evidence/hf-daily/gate-config.yaml"),
            llama_pin: repo_file("scripts/llama_pin.toml"),
            today: "2026-12-09".to_string(),
            xet_enabled: false,
            out_card: Some(card_path.clone()),
        };
        assert_eq!(args.clone(), args);
        assert!(!format!("{args:?}").is_empty());

        let (code, json) = execute_hf_daily_gate(&args);
        assert_eq!(code, EXIT_PASS, "expected PASS, got: {json}");
        assert!(json.contains("\"status\":\"PASS\""));
        assert!(json.contains("\"upload_route\":\"http_lfs\""));
        assert!(json.contains("\"comparator_pin_status\":\"fresh\""));
        assert!(json.contains("\"comparator_pin_days\":90"));
        assert!(json.contains("\"card_written\":true"));

        let card = fs::read_to_string(&card_path).expect("card written");
        assert!(card.contains("paiml/Qwen2.5-Coder-7B-Instruct-APR-GGUF"));
        assert!(card.contains("https://interactive.paiml.com/simulations/llm-gpu-theater/"));

        // Also cover XetCas + ExpiringSoon + no out_card
        fs::write(
            &rcpt_path,
            valid_receipt_json(6_000_000_000, "quantized_conversion", "BEATS"),
        )
        .expect("write large receipt");
        let args_xet = HfDailyGateArgs {
            xet_enabled: true,
            today: "2027-03-01".to_string(),
            out_card: None,
            ..args.clone()
        };
        let (code_xet, json_xet) = execute_hf_daily_gate(&args_xet);
        assert_eq!(code_xet, EXIT_PASS, "got: {json_xet}");
        assert!(json_xet.contains("\"upload_route\":\"xet_cas\""));
        assert!(json_xet.contains("\"comparator_pin_status\":\"expiring_soon\""));
        assert!(json_xet.contains("\"card_written\":false"));

        // Refusal (exit 1): mismatched staged sha256
        let args_bad_sha = HfDailyGateArgs {
            staged_sha256: "0".repeat(64),
            xet_enabled: true,
            ..args
        };
        let (code_ref, json_ref) = execute_hf_daily_gate(&args_bad_sha);
        assert_eq!(code_ref, EXIT_REFUSED, "got: {json_ref}");
        assert!(
            json_ref.contains("\"status\":\"REFUSED\""),
            "got: {json_ref}"
        );
        assert!(json_ref.contains("TOCTOU"), "got: {json_ref}");

        // P2-1 hardening: real Utc::now() refuses stale receipts (> 24 h) and receipt JSON
        // cannot smuggle a "now_utc" clock override.
        let stale_ts = (Utc::now() - chrono::Duration::hours(25)).to_rfc3339();
        fs::write(
            &rcpt_path,
            valid_receipt_json_with_measured_at(
                4_683_075_200,
                "quantized_conversion",
                "BEATS",
                &stale_ts,
            ),
        )
        .expect("write stale receipt");
        let (code_stale, json_stale) = execute_hf_daily_gate(&HfDailyGateArgs {
            receipt: rcpt_path.clone(),
            staged_sha256: VALID_SHA.to_string(),
            allowlist: repo_file("evidence/hf-daily/licence-allowlist.yaml"),
            gate_config: repo_file("evidence/hf-daily/gate-config.yaml"),
            llama_pin: repo_file("scripts/llama_pin.toml"),
            today: "2026-12-09".to_string(),
            xet_enabled: false,
            out_card: None,
        });
        assert_eq!(code_stale, EXIT_REFUSED, "got: {json_stale}");
        assert!(json_stale.contains("stale"), "got: {json_stale}");

        let forged_clock = valid_receipt_json(4_683_075_200, "quantized_conversion", "BEATS")
            .replacen(
                "\"eligible_kinds_count\"",
                "\"now_utc\": \"2026-12-09T05:00:00Z\", \"eligible_kinds_count\"",
                1,
            );
        fs::write(&rcpt_path, forged_clock).expect("write forged-clock receipt");
        let (code_clock, json_clock) = execute_hf_daily_gate(&HfDailyGateArgs {
            receipt: rcpt_path.clone(),
            staged_sha256: VALID_SHA.to_string(),
            allowlist: repo_file("evidence/hf-daily/licence-allowlist.yaml"),
            gate_config: repo_file("evidence/hf-daily/gate-config.yaml"),
            llama_pin: repo_file("scripts/llama_pin.toml"),
            today: "2026-12-09".to_string(),
            xet_enabled: false,
            out_card: None,
        });
        assert_eq!(code_clock, EXIT_INVALID_INPUT, "got: {json_clock}");
        assert!(json_clock.contains("now_utc"), "got: {json_clock}");

        let _ = fs::remove_file(&rcpt_path);
        let _ = fs::remove_file(&card_path);
    }

    #[test]
    fn cli_invalid_input_paths_return_exit_2() {
        let base_args = HfDailyGateArgs {
            receipt: temp_path("nonexistent-receipt.json"),
            staged_sha256: VALID_SHA.to_string(),
            allowlist: repo_file("evidence/hf-daily/licence-allowlist.yaml"),
            gate_config: repo_file("evidence/hf-daily/gate-config.yaml"),
            llama_pin: repo_file("scripts/llama_pin.toml"),
            today: "2026-12-09".to_string(),
            xet_enabled: false,
            out_card: None,
        };
        let (c1, j1) = execute_hf_daily_gate(&base_args);
        assert_eq!(c1, EXIT_INVALID_INPUT);
        assert!(j1.contains("INVALID_INPUT"));

        let rcpt_path = temp_path("invalid-io-receipt.json");
        fs::write(
            &rcpt_path,
            valid_receipt_json(4_683_075_200, "quantized_conversion", "BEATS"),
        )
        .expect("write");

        let (c2, _) = execute_hf_daily_gate(&HfDailyGateArgs {
            receipt: rcpt_path.clone(),
            allowlist: temp_path("missing-allowlist.yaml"),
            ..base_args.clone()
        });
        assert_eq!(c2, EXIT_INVALID_INPUT);

        let (c3, _) = execute_hf_daily_gate(&HfDailyGateArgs {
            receipt: rcpt_path.clone(),
            gate_config: temp_path("missing-gate.yaml"),
            ..base_args.clone()
        });
        assert_eq!(c3, EXIT_INVALID_INPUT);

        let (c4, _) = execute_hf_daily_gate(&HfDailyGateArgs {
            receipt: rcpt_path.clone(),
            llama_pin: temp_path("missing-pin.toml"),
            ..base_args.clone()
        });
        assert_eq!(c4, EXIT_INVALID_INPUT);

        // Unwritable out_card directory
        let (c5, j5) = execute_hf_daily_gate(&HfDailyGateArgs {
            receipt: rcpt_path.clone(),
            out_card: Some(PathBuf::from("/nonexistent-dir-hf-daily/README.md")),
            ..base_args.clone()
        });
        assert_eq!(c5, EXIT_INVALID_INPUT);
        assert!(j5.contains("failed to write model card"));

        // Malformed receipt JSON, bad allowlist YAML, bad gate config YAML
        let bad_json = temp_path("bad.json");
        fs::write(&bad_json, "{not-json").expect("write");
        assert_eq!(
            execute_hf_daily_gate(&HfDailyGateArgs {
                receipt: bad_json.clone(),
                ..base_args.clone()
            })
            .0,
            EXIT_INVALID_INPUT
        );

        let bad_allow = temp_path("bad-allow.yaml");
        fs::write(&bad_allow, "other: true\n").expect("write");
        assert_eq!(
            execute_hf_daily_gate(&HfDailyGateArgs {
                receipt: rcpt_path.clone(),
                allowlist: bad_allow.clone(),
                ..base_args.clone()
            })
            .0,
            EXIT_INVALID_INPUT
        );

        let bad_cfg = temp_path("bad-cfg.yaml");
        fs::write(&bad_cfg, "receipt:\n  gate_identity: ''\n").expect("write");
        assert_eq!(
            execute_hf_daily_gate(&HfDailyGateArgs {
                receipt: rcpt_path.clone(),
                gate_config: bad_cfg.clone(),
                ..base_args
            })
            .0,
            EXIT_INVALID_INPUT
        );

        let _ = fs::remove_file(&rcpt_path);
        let _ = fs::remove_file(&bad_json);
        let _ = fs::remove_file(&bad_allow);
        let _ = fs::remove_file(&bad_cfg);
    }

    #[test]
    fn yaml_and_json_parser_edge_cases_and_helpers_covered() {
        // YAML edge cases
        let allow = parse_licence_allowlist_yaml(
            "# comment\nallowed_licences:\n  - spdx: 'MIT'\n  spdx: \"Apache-2.0\"\nother:\n  spdx: GPL\n",
        )
        .expect("parses allowlist");
        assert_eq!(allow, vec!["MIT", "Apache-2.0"]);

        let bad_age = parse_gate_config_yaml(
            "receipt:\n  gate_identity: g\n  producer_identity: p\n  max_receipt_age_hours: nope\n",
            allow.clone(),
            vec![MetricKind::Quality],
        )
        .unwrap_err();
        assert!(bad_age.to_string().contains("max_receipt_age_hours"));

        let bad_ng = parse_gate_config_yaml(
            "receipt:\n  gate_identity: g\n  producer_identity: p\nmeasurement:\n  contamination_ngram_n: bad\n",
            allow.clone(),
            vec![MetricKind::Quality],
        )
        .unwrap_err();
        assert!(bad_ng.to_string().contains("contamination_ngram_n"));

        // Cover empty spdx scalar + default contamination_ngram_n fallback
        let with_empty_spdx =
            parse_licence_allowlist_yaml("allowed_licences:\n  - spdx: \"\"\n  - spdx: MIT\n")
                .expect("skips empty spdx");
        assert_eq!(with_empty_spdx, vec!["MIT".to_string()]);
        let default_ng = parse_gate_config_yaml(
            "receipt:\n  gate_identity: \"g\"\n  producer_identity: \"p\"\n",
            vec!["MIT".to_string()],
            vec![MetricKind::Speed],
        )
        .expect("uses default ngram");
        assert_eq!(
            default_ng.contamination_ngram_n,
            DEFAULT_CONTAMINATION_NGRAM
        );

        // Default optional fields in receipt JSON + mean_r/verdict overrides + all enum variants
        let minimal = format!(
            r#"{{
  "repo_id": "paiml/Test",
  "base_model": "org/Test",
  "kind": "lora_finetune",
  "pipeline_tag": "text-generation",
  "quant_level": "LoRA",
  "license": "MIT",
  "repo_gated": false,
  "terms_accepted": true,
  "attribution": "MIT",
  "course_name": "Course",
  "clean_room_ci_green": true,
  "artifact_size_bytes": 100,
  "artifact_sha256": "{VALID_SHA}",
  "apr_version": "0.76.1",
  "oracle_commit": "dee778bd0",
  "host": "gx10",
  "receipt_id": "r-2",
  "receipt_sha256": "{RECEIPT_SHA}",
  "signer_identity": "hf-daily-gate",
  "measured_at": "2026-12-09T04:00:00Z",
  "metrics": [
    {{"kind": "throughput", "samples": [1.0, 1.0, 1.0, 1.0, 1.0], "mean_r": 1.0, "verdict": "PARITY"}}
  ],
  "quality_task_ratios": [],
  "verdict": "NOT RUN"
}}"#
        );
        let bundle = parse_receipt_json(&minimal).expect("minimal parses");
        assert_eq!(bundle.clone(), bundle);
        assert!(!format!("{bundle:?}").is_empty());
        assert_eq!(bundle.candidate_entry.base_family, "org/Test");
        assert_eq!(bundle.eligible_kinds_count, 2);
        assert_eq!(required_metrics_for_kind(ModelKind::LoraFinetune).len(), 4);
        assert_eq!(
            required_metrics_for_kind(ModelKind::DistilledOrPruned).len(),
            3
        );
        assert_eq!(
            parse_model_kind("distilled_or_pruned"),
            Ok(ModelKind::DistilledOrPruned)
        );
        assert!(parse_model_kind("nope").is_err());
        assert!(parse_metric_kind("nope").is_err());
        assert_eq!(parse_verdict("BELOW"), Ok(Verdict::Below));
        assert!(parse_verdict("NOPE").is_err());

        // JSON syntax & schema error branches
        for bad in [
            "{} trailing",
            "[]",
            "{\"a\": tru}",
            "{\"a\": \"unterminated",
            "{\"a\": \"\\",
            "{\"a\": \"\\q\"}",
            "{\"a\": 1.2.3}",
            "[1 2]",
            "{1: 2}",
            "{\"a\" 2}",
            "{\"a\": 1 \"b\": 2}",
            "{\"a\": null}",
            "{}",
        ] {
            assert!(parse_receipt_json(bad).is_err(), "should fail: {bad}");
        }

        // Helper error branches
        let empty_obj = BTreeMap::new();
        assert!(req_bool(&empty_obj, "b").is_err());
        assert!(req_u64(&empty_obj, "u").is_err());
        assert!(req_f64_array(&empty_obj, "f").is_err());
        assert!(parse_metrics_array(&empty_obj).is_err());
        assert!(parse_rfc3339_utc("not-rfc", "measured_at").is_err());

        let mut bad_arr = BTreeMap::new();
        bad_arr.insert("f".to_string(), JsonVal::Arr(vec![JsonVal::Bool(true)]));
        assert!(req_f64_array(&bad_arr, "f").is_err());
        bad_arr.insert("s".to_string(), JsonVal::Bool(false));
        assert!(opt_str_array(&bad_arr, "s").is_err());
        bad_arr.insert("s2".to_string(), JsonVal::Arr(vec![JsonVal::Num(1.0)]));
        assert!(opt_str_array(&bad_arr, "s2").is_err());
        bad_arr.insert("datasets".to_string(), JsonVal::Bool(false));
        assert!(parse_datasets_array(&bad_arr).is_err());
        bad_arr.insert("recent_7d".to_string(), JsonVal::Bool(false));
        assert!(parse_recent_7d(&bad_arr).is_err());

        // Cover JsonVal Clone/PartialEq/Debug, json_escape, and format_pass_json Stale branch
        let jv = JsonVal::Obj(bad_arr);
        assert_eq!(jv.clone(), jv);
        assert!(!format!("{jv:?}").is_empty());
        assert_eq!(json_escape("a\"b\\c\nd\re\tf"), "a\\\"b\\\\c\\nd\\re\\tf");

        let stale_dec = DailyPromotionDecision {
            comparator_pin: crate::hf_daily::ComparatorPinReport {
                build_commit: "dee778bd0".to_string(),
                pin_expiry: "2027-03-09".to_string(),
                status: PinStatus::Stale { expired_days: 3 },
            },
            upload_route: UploadRoute::HttpLfs,
            model_card: String::new(),
        };
        let stale_json = format_pass_json(&bundle.receipt, &stale_dec, false);
        assert!(stale_json.contains("\"comparator_pin_status\":\"stale\""));
        assert!(stale_json.contains("\"comparator_pin_days\":-3"));
    }
}
