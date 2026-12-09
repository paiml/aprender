//! `lint`, `score`, `comply` and `apr-notebook.toml` (Slice 4; Part II, Section 8;
//! Part VII, Section 3).
//!
//! `lint`, `score` and `comply` are three views of one rule table:
//!
//! - [`lint`]: checks unused inputs, runs of more than three scored steps without prose,
//!   `inert` steps, `external` steps, primitives with `bytes_within_class: false`, and in a
//!   draft an unpinned `requires.apr` or a `render.figure` step using system-font text.
//!   Exits `0` with no error-level finding, `5` otherwise.
//! - [`score`]: computes the fixed 0–100 rubric (40 reproducibility, 25 pinning, 20 contract
//!   coverage, 15 prose coverage) from the notebook file and its record only, reporting both
//!   the total score and the *owned score* (with `external` steps and their outputs excluded).
//!   Total grades use exact rational floor division so integer boundaries never drift.
//!   Exits `0`.
//! - [`comply`]: the gate combining shapes, `lint`, `verify`, `external` allow-listing and
//!   recording, and the repository score floor from [`ComplyConfig`] (`apr-notebook.toml`).
//!   Reports every failing part and exits `5` if any part fails.

use crate::engine::VerifyReport;
use crate::hash::is_sha256_hex;
use crate::manifest::{parse_ref, ParamType, PrimitiveManifest, Registry};
use crate::record::RecordLine;
use crate::report::{float_value, Report};
use crate::schema::{Notebook, State, Step, StepKind};
use crate::shapes::{check, is_exact_version, CheckContext, Rule, ShapeReport};
use crate::ExitCode;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use thiserror::Error;

/// Default repository floor for the owned score (Part II, Section 8).
pub const DEFAULT_SCORE_FLOOR: u8 = 85;

/// Maximum consecutive non-prose scored steps allowed before a prose finding triggers.
pub const MAX_PROSE_GAP: usize = 3;

/// Declared determinism of an external tool manifest (Part VII, Section 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalDeterminism {
    /// Byte-identical output (`r = 0.5`).
    Bytes,
    /// Metric comparison within a declared bound (`r = 0.5`).
    Metric,
    /// Attested only, not reproduced (`r = 0`).
    None,
}

impl ExternalDeterminism {
    /// Twice the reproducibility weight `2 * r(s)` for exact integer arithmetic.
    #[must_use]
    const fn twice_weight(self) -> u64 {
        match self {
            Self::Bytes | Self::Metric => 1,
            Self::None => 0,
        }
    }
}

/// One `[[external.allow]]` entry in `apr-notebook.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalAllow {
    /// Tool manifest name (`contracts/tools/<tool>.yaml`).
    pub tool: String,
    /// Comma-separated version predicates, e.g. `">=4.2, <4.3"`.
    pub versions: String,
}

/// One `[[plugin]]` entry in `apr-notebook.toml` (Phase 5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginPin {
    /// Dotted primitive name, e.g. `example.method`.
    pub primitive: String,
    /// Relative path to the `.wasm` module.
    pub path: String,
    /// Pinned 64 lowercase hex SHA-256 of the module.
    pub sha256: String,
}

/// Repository compliance policy parsed strictly from `apr-notebook.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplyConfig {
    /// Minimum owned score required by `comply` (`0..=100`, default `85`).
    pub score_floor: u8,
    /// Allow-listed external tools and their accepted version ranges.
    pub external_allow: Vec<ExternalAllow>,
    /// Pinned WebAssembly plugins (Phase 5).
    pub plugins: Vec<PluginPin>,
}

impl Default for ComplyConfig {
    fn default() -> Self {
        Self {
            score_floor: DEFAULT_SCORE_FLOOR,
            external_allow: Vec::new(),
            plugins: Vec::new(),
        }
    }
}

/// Why `apr-notebook.toml` was refused.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConfigError {
    /// Malformed TOML line.
    #[error("apr-notebook.toml line {line}: {reason}")]
    Syntax {
        /// 1-based line number.
        line: usize,
        /// What is wrong.
        reason: String,
    },
    /// An unrecognised table or array-of-tables header.
    #[error("apr-notebook.toml line {line}: unknown section `{section}`")]
    UnknownSection {
        /// 1-based line number.
        line: usize,
        /// The section name.
        section: String,
    },
    /// A singleton section (`[score]`) appeared more than once.
    #[error("apr-notebook.toml line {line}: duplicate section `{section}`")]
    DuplicateSection {
        /// 1-based line number.
        line: usize,
        /// The section name.
        section: String,
    },
    /// An unrecognised key.
    #[error("apr-notebook.toml line {line}: unknown key `{key}` in {section}")]
    UnknownKey {
        /// 1-based line number.
        line: usize,
        /// Active section name (`<root>` outside any section).
        section: String,
        /// The key name.
        key: String,
    },
    /// A key set twice in one table.
    #[error("apr-notebook.toml line {line}: duplicate key `{key}` in {section}")]
    DuplicateKey {
        /// 1-based line number.
        line: usize,
        /// Active section name.
        section: String,
        /// The key name.
        key: String,
    },
    /// A required key was omitted from a table.
    #[error("apr-notebook.toml: {section} entry is missing required key `{key}`")]
    MissingKey {
        /// Table name.
        section: &'static str,
        /// Missing key name.
        key: &'static str,
    },
    /// A key value failed validation.
    #[error("apr-notebook.toml line {line}: invalid value for `{key}`: {reason}")]
    InvalidValue {
        /// 1-based line number.
        line: usize,
        /// Key name.
        key: String,
        /// Why it was rejected.
        reason: String,
    },
}

impl ConfigError {
    /// `4`: unusable input file.
    #[must_use]
    pub const fn exit_code(&self) -> ExitCode {
        ExitCode::InputUnusable
    }
}

#[derive(Default)]
struct PendingExternal {
    tool: Option<String>,
    versions: Option<String>,
}

#[derive(Default)]
struct PendingPlugin {
    primitive: Option<String>,
    path: Option<String>,
    sha256: Option<String>,
}

enum ActiveSection {
    Root,
    Score,
    ExternalAllow(PendingExternal),
    Plugin(PendingPlugin),
}

impl ComplyConfig {
    /// Parse `apr-notebook.toml` strictly; unknown sections, unknown keys, duplicate keys,
    /// malformed version predicates and malformed hashes are refused.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] naming the first syntax or schema violation.
    pub fn from_toml_str(text: &str) -> Result<Self, ConfigError> {
        let mut config = Self::default();
        let mut section = ActiveSection::Root;
        let mut seen_score_section = false;
        let mut seen_floor = false;

        for (idx, raw) in text.lines().enumerate() {
            let line_no = idx + 1;
            let stripped = strip_toml_comment(raw).trim();
            if stripped.is_empty() {
                continue;
            }
            if stripped.starts_with('[') {
                flush_section(&mut config, section)?;
                section = parse_section_header(stripped, line_no, &mut seen_score_section)?;
                continue;
            }
            let (key, value) = split_key_value(stripped, line_no)?;
            match &mut section {
                ActiveSection::Root => {
                    return Err(ConfigError::UnknownKey {
                        line: line_no,
                        section: "<root>".into(),
                        key: key.into(),
                    });
                }
                ActiveSection::Score => {
                    apply_score_kv(key, value, line_no, &mut seen_floor, &mut config)?;
                }
                ActiveSection::ExternalAllow(ext) => {
                    apply_external_kv(key, value, line_no, ext)?;
                }
                ActiveSection::Plugin(plug) => {
                    apply_plugin_kv(key, value, line_no, plug)?;
                }
            }
        }
        flush_section(&mut config, section)?;
        Ok(config)
    }

    /// True when `tool` at `version` matches at least one `[[external.allow]]` entry.
    #[must_use]
    pub fn is_external_allowed(&self, tool: &str, version: &str) -> bool {
        self.external_allow
            .iter()
            .any(|a| a.tool == tool && version_matches(version, &a.versions))
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_quotes {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_quotes = false;
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == '#' {
            return &line[..i];
        }
    }
    line
}

fn parse_section_header(
    line: &str,
    line_no: usize,
    seen_score: &mut bool,
) -> Result<ActiveSection, ConfigError> {
    if let Some(inner) = line.strip_prefix("[[").and_then(|s| s.strip_suffix("]]")) {
        let name = inner.trim();
        match name {
            "external.allow" => Ok(ActiveSection::ExternalAllow(PendingExternal::default())),
            "plugin" => Ok(ActiveSection::Plugin(PendingPlugin::default())),
            other => Err(ConfigError::UnknownSection {
                line: line_no,
                section: format!("[[{other}]]"),
            }),
        }
    } else if let Some(inner) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let name = inner.trim();
        if name == "score" {
            if *seen_score {
                return Err(ConfigError::DuplicateSection {
                    line: line_no,
                    section: "[score]".into(),
                });
            }
            *seen_score = true;
            Ok(ActiveSection::Score)
        } else {
            Err(ConfigError::UnknownSection {
                line: line_no,
                section: format!("[{name}]"),
            })
        }
    } else {
        Err(ConfigError::Syntax {
            line: line_no,
            reason: "unclosed section header".into(),
        })
    }
}

fn flush_section(config: &mut ComplyConfig, section: ActiveSection) -> Result<(), ConfigError> {
    match section {
        ActiveSection::Root | ActiveSection::Score => Ok(()),
        ActiveSection::ExternalAllow(ext) => {
            let tool = ext.tool.ok_or(ConfigError::MissingKey {
                section: "[[external.allow]]",
                key: "tool",
            })?;
            let versions = ext.versions.ok_or(ConfigError::MissingKey {
                section: "[[external.allow]]",
                key: "versions",
            })?;
            config.external_allow.push(ExternalAllow { tool, versions });
            Ok(())
        }
        ActiveSection::Plugin(plug) => {
            let primitive = plug.primitive.ok_or(ConfigError::MissingKey {
                section: "[[plugin]]",
                key: "primitive",
            })?;
            let path = plug.path.ok_or(ConfigError::MissingKey {
                section: "[[plugin]]",
                key: "path",
            })?;
            let sha256 = plug.sha256.ok_or(ConfigError::MissingKey {
                section: "[[plugin]]",
                key: "sha256",
            })?;
            config.plugins.push(PluginPin {
                primitive,
                path,
                sha256,
            });
            Ok(())
        }
    }
}

fn split_key_value(line: &str, line_no: usize) -> Result<(&str, &str), ConfigError> {
    let Some((k, v)) = line.split_once('=') else {
        return Err(ConfigError::Syntax {
            line: line_no,
            reason: "expected `key = value`".into(),
        });
    };
    let key = k.trim();
    let val = v.trim();
    if key.is_empty() || val.is_empty() {
        return Err(ConfigError::Syntax {
            line: line_no,
            reason: "key and value must be non-empty".into(),
        });
    }
    Ok((key, val))
}

fn parse_toml_string(raw: &str, line: usize, key: &str) -> Result<String, ConfigError> {
    let Some(rest) = raw.strip_prefix('"') else {
        return Err(ConfigError::InvalidValue {
            line,
            key: key.into(),
            reason: "expected a double-quoted string".into(),
        });
    };
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            if chars.next().is_some() {
                return Err(ConfigError::InvalidValue {
                    line,
                    key: key.into(),
                    reason: "trailing characters after closing quote".into(),
                });
            }
            return Ok(out);
        }
        if ch == '\\' {
            let esc = match chars.next() {
                Some('"') => '"',
                Some('\\') => '\\',
                Some('n') => '\n',
                Some('r') => '\r',
                Some('t') => '\t',
                _ => {
                    return Err(ConfigError::InvalidValue {
                        line,
                        key: key.into(),
                        reason: "unsupported escape sequence".into(),
                    });
                }
            };
            out.push(esc);
        } else {
            out.push(ch);
        }
    }
    Err(ConfigError::InvalidValue {
        line,
        key: key.into(),
        reason: "unclosed string".into(),
    })
}

fn apply_score_kv(
    key: &str,
    value: &str,
    line: usize,
    seen_floor: &mut bool,
    config: &mut ComplyConfig,
) -> Result<(), ConfigError> {
    if key != "floor" {
        return Err(ConfigError::UnknownKey {
            line,
            section: "[score]".into(),
            key: key.into(),
        });
    }
    if *seen_floor {
        return Err(ConfigError::DuplicateKey {
            line,
            section: "[score]".into(),
            key: key.into(),
        });
    }
    let parsed: u8 = value.parse().map_err(|_| ConfigError::InvalidValue {
        line,
        key: key.into(),
        reason: "expected an integer between 0 and 100".into(),
    })?;
    if parsed > 100 {
        return Err(ConfigError::InvalidValue {
            line,
            key: key.into(),
            reason: format!("floor {parsed} exceeds 100"),
        });
    }
    *seen_floor = true;
    config.score_floor = parsed;
    Ok(())
}

fn set_once(
    slot: &mut Option<String>,
    val: String,
    line: usize,
    section: &str,
    key: &str,
) -> Result<(), ConfigError> {
    if slot.is_some() {
        return Err(ConfigError::DuplicateKey {
            line,
            section: section.into(),
            key: key.into(),
        });
    }
    *slot = Some(val);
    Ok(())
}

fn apply_external_kv(
    key: &str,
    value: &str,
    line: usize,
    ext: &mut PendingExternal,
) -> Result<(), ConfigError> {
    match key {
        "tool" => {
            let s = parse_toml_string(value, line, key)?;
            if s.is_empty() {
                return Err(ConfigError::InvalidValue {
                    line,
                    key: key.into(),
                    reason: "tool name must be non-empty".into(),
                });
            }
            set_once(&mut ext.tool, s, line, "[[external.allow]]", key)
        }
        "versions" => {
            let s = parse_toml_string(value, line, key)?;
            parse_version_req(&s).map_err(|reason| ConfigError::InvalidValue {
                line,
                key: key.into(),
                reason: reason.into(),
            })?;
            set_once(&mut ext.versions, s, line, "[[external.allow]]", key)
        }
        _ => Err(ConfigError::UnknownKey {
            line,
            section: "[[external.allow]]".into(),
            key: key.into(),
        }),
    }
}

fn apply_plugin_kv(
    key: &str,
    value: &str,
    line: usize,
    plug: &mut PendingPlugin,
) -> Result<(), ConfigError> {
    match key {
        "primitive" => {
            let s = parse_toml_string(value, line, key)?;
            if !is_dotted_plugin_name(&s) {
                return Err(ConfigError::InvalidValue {
                    line,
                    key: key.into(),
                    reason: "primitive must be dotted lowercase segments".into(),
                });
            }
            set_once(&mut plug.primitive, s, line, "[[plugin]]", key)
        }
        "path" => {
            let s = parse_toml_string(value, line, key)?;
            if s.is_empty() {
                return Err(ConfigError::InvalidValue {
                    line,
                    key: key.into(),
                    reason: "path must be non-empty".into(),
                });
            }
            set_once(&mut plug.path, s, line, "[[plugin]]", key)
        }
        "sha256" => {
            let s = parse_toml_string(value, line, key)?;
            if !is_sha256_hex(&s) {
                return Err(ConfigError::InvalidValue {
                    line,
                    key: key.into(),
                    reason: "sha256 must be 64 lowercase hex characters".into(),
                });
            }
            set_once(&mut plug.sha256, s, line, "[[plugin]]", key)
        }
        _ => Err(ConfigError::UnknownKey {
            line,
            section: "[[plugin]]".into(),
            key: key.into(),
        }),
    }
}

fn is_dotted_plugin_name(s: &str) -> bool {
    let mut count = 0usize;
    for seg in s.split('.') {
        let ok = seg.starts_with(|c: char| c.is_ascii_lowercase())
            && seg
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
        if !ok {
            return false;
        }
        count += 1;
    }
    count >= 2
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Gt,
    Ge,
    Lt,
    Le,
}

type VersionTuple = (u64, u64, u64);

fn parse_version_tuple(s: &str) -> Option<VersionTuple> {
    let mut nums = [0u64; 3];
    for (count, seg) in s.split('.').enumerate() {
        if count == 3 {
            return None;
        }
        nums[count] = parse_num_seg(seg)?;
    }
    Some((nums[0], nums[1], nums[2]))
}

fn parse_num_seg(seg: &str) -> Option<u64> {
    if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    seg.parse().ok()
}

fn parse_version_req(req: &str) -> Result<Vec<(CmpOp, VersionTuple)>, &'static str> {
    let mut preds = Vec::new();
    for raw in req.split(',') {
        let clause = raw.trim();
        if clause.is_empty() {
            return Err("empty version predicate");
        }
        let (op, rest) = if let Some(r) = clause.strip_prefix(">=") {
            (CmpOp::Ge, r)
        } else if let Some(r) = clause.strip_prefix("<=") {
            (CmpOp::Le, r)
        } else if let Some(r) = clause.strip_prefix('>') {
            (CmpOp::Gt, r)
        } else if let Some(r) = clause.strip_prefix('<') {
            (CmpOp::Lt, r)
        } else if let Some(r) = clause.strip_prefix('=') {
            (CmpOp::Eq, r)
        } else {
            (CmpOp::Eq, clause)
        };
        let ver = parse_version_tuple(rest.trim())
            .ok_or("version predicate must be MAJOR[.MINOR[.PATCH]]")?;
        preds.push((op, ver));
    }
    Ok(preds)
}

/// True when `version` (e.g. `"4.2.1"`) satisfies every comma-separated comparator in
/// `requirement` (e.g. `">=4.2, <4.3"`).
#[must_use]
pub fn version_matches(version: &str, requirement: &str) -> bool {
    let Some(v) = parse_version_tuple(version.trim()) else {
        return false;
    };
    let Ok(preds) = parse_version_req(requirement) else {
        return false;
    };
    preds.into_iter().all(|(op, target)| match op {
        CmpOp::Eq => v == target,
        CmpOp::Gt => v > target,
        CmpOp::Ge => v >= target,
        CmpOp::Lt => v < target,
        CmpOp::Le => v <= target,
    })
}

/// Severity of a [`LintFinding`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LintLevel {
    /// Fails `lint` (exit `5`) and `comply`.
    Error,
    /// Reported without failing `lint` by itself.
    Warning,
}

impl LintLevel {
    /// Lowercase name printed in reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }
}

/// One lint rule from Part II, Section 8.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LintRule {
    /// More than three scored steps in a row without a `prose` step (Error).
    ProseRun,
    /// An `inert` step is present (Error).
    InertStep,
    /// A declared input is never referenced by any step (Warning).
    UnusedInput,
    /// An `external` step is present (Warning).
    ExternalStep,
    /// A `primitive` step whose manifest declares `bytes_within_class: false` (Warning).
    NonBitExactPrimitive,
    /// Draft notebook with missing or range `requires.apr` (Warning; finalized is a shape).
    UnpinnedVersion,
    /// Draft `render.figure` step using system-font text (Warning; finalized is a shape).
    SystemFontFigure,
}

impl LintRule {
    /// Stable rule identifier printed in reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::ProseRun => "NB-LINT-PROSE",
            Self::InertStep => "NB-LINT-INERT",
            Self::UnusedInput => "NB-LINT-UNUSED-INPUT",
            Self::ExternalStep => "NB-LINT-EXTERNAL",
            Self::NonBitExactPrimitive => "NB-LINT-BYTES-CLASS",
            Self::UnpinnedVersion => "NB-LINT-UNPINNED-VERSION",
            Self::SystemFontFigure => "NB-LINT-SYSTEM-FONT",
        }
    }

    /// Default severity fixed by Part II, Section 8.
    #[must_use]
    pub const fn level(self) -> LintLevel {
        match self {
            Self::ProseRun | Self::InertStep => LintLevel::Error,
            Self::UnusedInput
            | Self::ExternalStep
            | Self::NonBitExactPrimitive
            | Self::UnpinnedVersion
            | Self::SystemFontFigure => LintLevel::Warning,
        }
    }
}

/// One lint finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintFinding {
    /// Rule triggered.
    pub rule: LintRule,
    /// Error or warning.
    pub level: LintLevel,
    /// Step id, when attached to one step.
    pub step: Option<String>,
    /// Human-readable reason.
    pub message: String,
}

impl fmt::Display for LintFinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.step {
            Some(s) => write!(
                f,
                "{} {} step {s}: {}",
                self.level.as_str(),
                self.rule.id(),
                self.message
            ),
            None => write!(
                f,
                "{} {}: {}",
                self.level.as_str(),
                self.rule.id(),
                self.message
            ),
        }
    }
}

/// Result of [`lint`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LintReport {
    /// Findings in deterministic order.
    pub findings: Vec<LintFinding>,
}

impl LintReport {
    /// Number of error-level findings.
    #[must_use]
    pub fn error_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|f| f.level == LintLevel::Error)
            .count()
    }

    /// Number of warning-level findings.
    #[must_use]
    pub fn warning_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|f| f.level == LintLevel::Warning)
            .count()
    }

    /// True when at least one error-level finding is present.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.error_count() > 0
    }

    /// `0` with no error-level finding, `5` otherwise (Part II, Section 8).
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        if self.has_errors() {
            ExitCode::GateRejected
        } else {
            ExitCode::Pass
        }
    }

    fn push(&mut self, rule: LintRule, step: Option<&str>, message: impl Into<String>) {
        self.findings.push(LintFinding {
            rule,
            level: rule.level(),
            step: step.map(str::to_string),
            message: message.into(),
        });
    }
}

fn is_scored_kind(kind: StepKind) -> bool {
    matches!(
        kind,
        StepKind::Primitive | StepKind::External | StepKind::Inert
    )
}

fn external_tool_name(step: &Step) -> Option<&str> {
    step.external
        .as_ref()
        .and_then(|v| v.as_str().or_else(|| v.get("tool").and_then(Value::as_str)))
}

fn collect_input_refs_in_value(v: &Value, declared: &BTreeSet<&str>, used: &mut BTreeSet<String>) {
    match v {
        Value::String(s) => {
            if let Some(("inputs", id)) = parse_ref(s) {
                if declared.contains(id) {
                    used.insert(id.to_string());
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_input_refs_in_value(item, declared, used);
            }
        }
        Value::Object(map) => {
            for val in map.values() {
                collect_input_refs_in_value(val, declared, used);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn param_scans_refs(manifest: Option<&PrimitiveManifest>, param_name: &str) -> bool {
    let Some(spec) = manifest.and_then(|m| m.params.get(param_name)) else {
        return true;
    };
    spec.ty == ParamType::Ref
        || spec.ty == ParamType::Config
        || (spec.ty == ParamType::List && spec.items == Some(ParamType::Ref))
}

fn collect_step_used_inputs(
    step: &Step,
    registry: &Registry,
    declared: &BTreeSet<&str>,
    used: &mut BTreeSet<String>,
) {
    let manifest = step
        .primitive
        .as_deref()
        .and_then(|name| registry.get(name));
    for (param_name, val) in &step.params {
        if param_scans_refs(manifest, param_name) {
            collect_input_refs_in_value(val, declared, used);
        }
    }
    for out in &step.outputs {
        if let Some(metric) = &out.metric {
            collect_input_refs_in_value(metric, declared, used);
        }
    }
}

fn collect_used_inputs(nb: &Notebook, registry: &Registry) -> BTreeSet<String> {
    let declared: BTreeSet<&str> = nb.inputs.iter().map(|i| i.id.as_str()).collect();
    let mut used = BTreeSet::new();
    for step in &nb.steps {
        collect_step_used_inputs(step, registry, &declared, &mut used);
    }
    used
}

fn has_pinned_font(step: &Step) -> bool {
    step.params
        .get("font")
        .and_then(Value::as_str)
        .is_some_and(|s| parse_ref(s).is_some())
}

/// Indices of maximal consecutive scored-step runs whose length exceeds [`MAX_PROSE_GAP`].
///
/// When `include_external` is `false`, `external` steps are left out of `S` (for the owned
/// score); `prose` resets the run in both modes.
fn excessive_prose_runs(nb: &Notebook, include_external: bool) -> Vec<Vec<usize>> {
    let mut bad_runs = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    for (idx, step) in nb.steps.iter().enumerate() {
        match step.kind() {
            Some(StepKind::Prose) => {
                if current.len() > MAX_PROSE_GAP {
                    bad_runs.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
            }
            Some(StepKind::External) if !include_external => {}
            Some(kind) if is_scored_kind(kind) => current.push(idx),
            _ => {}
        }
    }
    if current.len() > MAX_PROSE_GAP {
        bad_runs.push(current);
    }
    bad_runs
}

fn lint_draft_version(nb: &Notebook, report: &mut LintReport) {
    if nb.state != State::Draft {
        return;
    }
    match nb.requires.apr.as_deref() {
        Some(v) if is_exact_version(v) => {}
        Some(v) => report.push(
            LintRule::UnpinnedVersion,
            None,
            format!("requires.apr {v:?} is a range; pin to =X.Y.Z before finalizing"),
        ),
        None => report.push(
            LintRule::UnpinnedVersion,
            None,
            "requires.apr is not set; pin to =X.Y.Z before finalizing",
        ),
    }
}

fn lint_primitive_step(step: &Step, state: State, registry: &Registry, report: &mut LintReport) {
    let id = Some(step.id.as_str());
    let name = step.primitive.as_deref().unwrap_or_default();
    if registry.get(name).is_some_and(|m| !m.bytes_within_class) {
        report.push(
            LintRule::NonBitExactPrimitive,
            id,
            format!("primitive {name} declares bytes_within_class: false"),
        );
    }
    if state == State::Draft && name == "render.figure" && !has_pinned_font(step) {
        report.push(
            LintRule::SystemFontFigure,
            id,
            "render.figure uses system-font text; pin a font input before finalizing",
        );
    }
}

fn lint_step(step: &Step, state: State, registry: &Registry, report: &mut LintReport) {
    let id = Some(step.id.as_str());
    match step.kind() {
        Some(StepKind::Inert) => {
            report.push(
                LintRule::InertStep,
                id,
                "inert step cannot run and fails finalize and comply",
            );
        }
        Some(StepKind::External) => {
            let tool = external_tool_name(step).unwrap_or("<unnamed>");
            report.push(
                LintRule::ExternalStep,
                id,
                format!("external step ({tool}) is outside the owned primitive set"),
            );
        }
        Some(StepKind::Primitive) => lint_primitive_step(step, state, registry, report),
        Some(StepKind::Prose) | None => {}
    }
}

/// Run the Part II, Section 8 lint rules over `nb`.
#[must_use]
pub fn lint(nb: &Notebook, registry: &Registry) -> LintReport {
    let mut report = LintReport::default();

    lint_draft_version(nb, &mut report);

    let used_inputs = collect_used_inputs(nb, registry);
    for input in &nb.inputs {
        if !used_inputs.contains(&input.id) {
            report.push(
                LintRule::UnusedInput,
                None,
                format!("input {} is declared but never read", input.id),
            );
        }
    }

    for run in excessive_prose_runs(nb, true) {
        let first = &nb.steps[run[0]].id;
        let last = &nb.steps[run[run.len() - 1]].id;
        report.push(
            LintRule::ProseRun,
            Some(first),
            format!(
                "run of {} non-prose steps ({first}..={last}) exceeds {MAX_PROSE_GAP} without prose",
                run.len()
            ),
        );
    }

    for step in &nb.steps {
        lint_step(step, nb.state, registry, &mut report);
    }

    report
}

/// Breakdown of one score calculation (either total score or owned score).
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreBreakdown {
    /// Final floor-rounded integer grade (`0..=100`).
    pub grade: u8,
    /// Reproducibility component (`0..=40`).
    pub reproducibility: f64,
    /// Pinning component (`0..=25`).
    pub pinning: f64,
    /// Contract coverage component (`0..=20`).
    pub contracts: f64,
    /// Prose coverage component (`0..=15`).
    pub prose: f64,
    /// Number of scored steps `|S|` included in this calculation.
    pub scored_steps: usize,
    /// Number of `primitive` steps included.
    pub primitive_steps: usize,
    /// Number of inputs `|I|`.
    pub inputs: usize,
    /// Number of outputs `|O|` included.
    pub outputs: usize,
}

/// Result of [`score`]: both the printed total score and the *owned score*.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreReport {
    /// Printed score across all scored steps (`primitive`, `external`, `inert`) and outputs.
    pub total: ScoreBreakdown,
    /// Owned score with `external` steps and their outputs excluded (compared against floor).
    pub owned: ScoreBreakdown,
}

impl ScoreReport {
    /// `score` always exits `0` on a well-formed notebook (Part II, Section 8).
    #[must_use]
    pub const fn exit_code(&self) -> ExitCode {
        ExitCode::Pass
    }
}

fn step_contracts_green(
    step: &Step,
    kind: StepKind,
    manifest: Option<&PrimitiveManifest>,
    record_by_step: &BTreeMap<&str, &RecordLine>,
) -> bool {
    if kind == StepKind::Inert {
        return false;
    }
    let mut required: BTreeSet<&str> = step.contracts.iter().map(String::as_str).collect();
    if let Some(m) = manifest {
        required.extend(m.contracts.iter().map(String::as_str));
        required.extend(m.runtime_checks.iter().map(String::as_str));
    }
    if required.is_empty() {
        return false;
    }
    let Some(line) = record_by_step.get(step.id.as_str()) else {
        return false;
    };
    if line.entry.get("step_kind").and_then(Value::as_str) != Some(kind.as_str()) {
        return false;
    }
    let Some(verdicts) = line
        .entry
        .get("contract_verdicts")
        .and_then(Value::as_object)
    else {
        return false;
    };
    if verdicts
        .values()
        .any(|v| v.as_str().is_none_or(|s| s != "pass" && s != "build"))
    {
        return false;
    }
    required.iter().all(|c| {
        matches!(
            verdicts.get(*c).and_then(Value::as_str),
            Some("pass" | "build")
        )
    })
}

fn compute_breakdown(
    nb: &Notebook,
    registry: &Registry,
    record_by_step: &BTreeMap<&str, &RecordLine>,
    external_determinism: &BTreeMap<String, ExternalDeterminism>,
    include_external: bool,
) -> ScoreBreakdown {
    let inputs = nb.inputs.len();
    let pinned_inputs = nb
        .inputs
        .iter()
        .filter(|i| i.sha256.as_deref().is_some_and(is_sha256_hex))
        .count();
    let exact_apr = usize::from(nb.requires.apr.as_deref().is_some_and(is_exact_version));

    let bad_prose_indices: BTreeSet<usize> = excessive_prose_runs(nb, include_external)
        .into_iter()
        .flatten()
        .collect();

    let mut scored_steps = 0usize;
    let mut primitive_steps = 0usize;
    let mut outputs = 0usize;
    let mut pinned_outputs = 0usize;
    let mut r_twice_sum = 0u64;
    let mut green_contract_steps = 0u64;
    let mut prose_ok_steps = 0u64;

    for (idx, step) in nb.steps.iter().enumerate() {
        let Some(kind) = step.kind() else {
            continue;
        };
        if !is_scored_kind(kind) {
            continue;
        }
        if kind == StepKind::External && !include_external {
            continue;
        }
        scored_steps += 1;
        outputs += step.outputs.len();
        pinned_outputs += step
            .outputs
            .iter()
            .filter(|o| o.sha256.as_deref().is_some_and(is_sha256_hex))
            .count();

        let manifest = match kind {
            StepKind::Primitive => {
                primitive_steps += 1;
                r_twice_sum += 2;
                step.primitive.as_deref().and_then(|n| registry.get(n))
            }
            StepKind::External => {
                let det = external_tool_name(step)
                    .and_then(|t| external_determinism.get(t).copied())
                    .unwrap_or(ExternalDeterminism::None);
                r_twice_sum += det.twice_weight();
                None
            }
            StepKind::Inert | StepKind::Prose => None,
        };

        if step_contracts_green(step, kind, manifest, record_by_step) {
            green_contract_steps += 1;
        }
        if !bad_prose_indices.contains(&idx) {
            prose_ok_steps += 1;
        }
    }

    let pin_num = (pinned_inputs + pinned_outputs + exact_apr) as u128;
    let pin_den = (inputs + outputs + 1) as u128;
    let pinning = (25.0 * pin_num as f64) / (pin_den as f64);

    if scored_steps == 0 {
        let grade = (75 + (25 * pin_num) / pin_den) as u8;
        return ScoreBreakdown {
            grade,
            reproducibility: 40.0,
            pinning,
            contracts: 20.0,
            prose: 15.0,
            scored_steps,
            primitive_steps,
            inputs,
            outputs,
        };
    }

    let s = scored_steps as u128;
    let reproducibility = (20.0 * r_twice_sum as f64) / (scored_steps as f64);
    let contracts = (20.0 * green_contract_steps as f64) / (scored_steps as f64);
    let prose = (15.0 * prose_ok_steps as f64) / (scored_steps as f64);

    // Exact rational sum:
    //   step_num / s + (25 * pin_num) / pin_den
    //   = (step_num * pin_den + 25 * pin_num * s) / (s * pin_den)
    let step_num = 20u128 * u128::from(r_twice_sum)
        + 20u128 * u128::from(green_contract_steps)
        + 15u128 * u128::from(prose_ok_steps);
    let total_num = step_num * pin_den + 25u128 * pin_num * s;
    let total_den = s * pin_den;
    let grade = (total_num / total_den) as u8;

    ScoreBreakdown {
        grade,
        reproducibility,
        pinning,
        contracts,
        prose,
        scored_steps,
        primitive_steps,
        inputs,
        outputs,
    }
}

/// Index record lines by `step_id`, keeping the closing (last) entry per step so
/// multi-trial steps (`tune.search`) resolve to their closing entry.
fn index_record_lines(record_lines: &[RecordLine]) -> BTreeMap<&str, &RecordLine> {
    let mut map = BTreeMap::new();
    for line in record_lines {
        if let Some(id) = line.entry.get("step_id").and_then(Value::as_str) {
            map.insert(id, line);
        }
    }
    map
}

/// Compute the Part II, Section 8 rubric score and *owned score* from `nb` and its record.
#[must_use]
pub fn score(
    nb: &Notebook,
    registry: &Registry,
    record_lines: &[RecordLine],
    external_determinism: &BTreeMap<String, ExternalDeterminism>,
) -> ScoreReport {
    let record_by_step = index_record_lines(record_lines);

    let total = compute_breakdown(nb, registry, &record_by_step, external_determinism, true);
    let mut owned = compute_breakdown(nb, registry, &record_by_step, external_determinism, false);

    // Spec (Part II, Section 8): "If S is not empty but holds no `primitive` step, the owned
    // score is 0 and `comply` fails: a notebook made only of outside tools is not what the
    // gate certifies."
    if total.scored_steps > 0 && total.primitive_steps == 0 {
        owned.grade = 0;
        owned.reproducibility = 0.0;
        owned.pinning = 0.0;
        owned.contracts = 0.0;
        owned.prose = 0.0;
    }

    ScoreReport { total, owned }
}

/// Verification input handed to [`comply`].
#[derive(Debug, Clone, Copy)]
pub enum VerifyOutcome<'a> {
    /// `verify` ran and produced a [`VerifyReport`].
    Report(&'a VerifyReport),
    /// `verify` failed before producing a report (broken chain, tamper, missing input, …).
    Error(&'a str),
}

/// One failing part reported by [`comply`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplyFailure {
    /// Gate part: `shapes`, `lint`, `verify`, `external`, or `score`.
    pub part: &'static str,
    /// Optional step id.
    pub step: Option<String>,
    /// Why this part failed.
    pub message: String,
}

impl fmt::Display for ComplyFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.step {
            Some(s) => write!(f, "{} step {s}: {}", self.part, self.message),
            None => write!(f, "{}: {}", self.part, self.message),
        }
    }
}

/// Receipt for one `external` step in [`ComplyReport`] (Part VII, Section 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalReceipt {
    /// Step id.
    pub step: String,
    /// Declared tool name (empty when missing/malformed).
    pub tool: String,
    /// Recorded `tool_version`, when present.
    pub version: Option<String>,
    /// Recorded `tool_sha256`, when present and valid 64 lowercase hex.
    pub sha256: Option<String>,
    /// True when the tool and recorded version matched `apr-notebook.toml`.
    pub allow_listed: bool,
    /// True when a matching `external` record entry carried `tool_name`, `tool_version` and
    /// valid `tool_sha256`.
    pub recorded: bool,
}

/// Result of [`comply`].
#[derive(Debug, Clone, PartialEq)]
pub struct ComplyReport {
    /// Shape report (excluding Phase-1/2 `Rule::External` stub, which is checked under
    /// `external_steps`).
    pub shapes: ShapeReport,
    /// Lint findings.
    pub lint: LintReport,
    /// Score and owned score.
    pub score: ScoreReport,
    /// Configured repository score floor.
    pub floor: u8,
    /// Every `external` step declared in the notebook (Part VII, Section 3).
    pub external_steps: Vec<ExternalReceipt>,
    /// Every failing gate part (empty iff `comply` passes).
    pub failures: Vec<ComplyFailure>,
}

impl ComplyReport {
    /// True when every gate part passed.
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.failures.is_empty()
    }

    /// `0` when all parts pass, `5` when any part fails (Part II, Section 8).
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        if self.is_ok() {
            ExitCode::Pass
        } else {
            ExitCode::GateRejected
        }
    }
}

fn check_external_steps(
    nb: &Notebook,
    record_lines: &[RecordLine],
    config: &ComplyConfig,
    failures: &mut Vec<ComplyFailure>,
) -> Vec<ExternalReceipt> {
    let record_by_step = index_record_lines(record_lines);

    let mut receipts = Vec::new();
    for step in &nb.steps {
        if step.kind() != Some(StepKind::External) {
            continue;
        }
        let tool = external_tool_name(step).unwrap_or_default().to_string();
        let entry = record_by_step
            .get(step.id.as_str())
            .filter(|l| l.entry.get("step_kind").and_then(Value::as_str) == Some("external"));
        let rec_name = entry.and_then(|l| l.entry.get("tool_name").and_then(Value::as_str));
        let rec_ver = entry
            .and_then(|l| l.entry.get("tool_version").and_then(Value::as_str))
            .filter(|v| !v.is_empty())
            .map(str::to_string);
        let rec_sha = entry
            .and_then(|l| l.entry.get("tool_sha256").and_then(Value::as_str))
            .filter(|h| is_sha256_hex(h))
            .map(str::to_string);

        let recorded = !tool.is_empty()
            && rec_name == Some(tool.as_str())
            && rec_ver.is_some()
            && rec_sha.is_some();
        let allow_listed = !tool.is_empty()
            && rec_ver
                .as_deref()
                .is_some_and(|v| config.is_external_allowed(&tool, v));

        if !recorded {
            failures.push(ComplyFailure {
                part: "external",
                step: Some(step.id.clone()),
                message: format!(
                    "external tool `{tool}` is missing a complete record entry (tool_name, tool_version, tool_sha256)"
                ),
            });
        }
        if !allow_listed {
            let ver_display = rec_ver.as_deref().unwrap_or("<unrecorded>");
            failures.push(ComplyFailure {
                part: "external",
                step: Some(step.id.clone()),
                message: format!(
                    "external tool `{tool}` version {ver_display} is not allow-listed in apr-notebook.toml"
                ),
            });
        }

        receipts.push(ExternalReceipt {
            step: step.id.clone(),
            tool,
            version: rec_ver,
            sha256: rec_sha,
            allow_listed,
            recorded,
        });
    }
    receipts
}

/// Evaluate the Part II, Section 8 `comply` gate, reporting every failing part.
///
/// Shape checking enforces every shape rule except the Phase-1/2 `Rule::External` stub;
/// `external` steps are checked here against `config.external_allow` and the record (and
/// live `Engine::verify` still refuses `external` steps until Phase 3).
#[must_use]
pub fn comply(
    nb: &Notebook,
    ctx: CheckContext<'_>,
    record_lines: &[RecordLine],
    verify: VerifyOutcome<'_>,
    config: &ComplyConfig,
    external_determinism: &BTreeMap<String, ExternalDeterminism>,
) -> ComplyReport {
    let mut failures = Vec::new();

    let raw_shapes = check(nb, ctx);
    let shapes = ShapeReport {
        violations: raw_shapes
            .violations
            .into_iter()
            .filter(|v| v.rule != Rule::External)
            .collect(),
    };
    for v in &shapes.violations {
        failures.push(ComplyFailure {
            part: "shapes",
            step: v.step.clone(),
            message: format!("{}: {}", v.rule.id(), v.message),
        });
    }

    let lint_report = lint(nb, ctx.registry);
    for f in &lint_report.findings {
        if f.level == LintLevel::Error {
            failures.push(ComplyFailure {
                part: "lint",
                step: f.step.clone(),
                message: format!("{}: {}", f.rule.id(), f.message),
            });
        }
    }

    match verify {
        VerifyOutcome::Report(r) => {
            if r.exit_code() != ExitCode::Pass {
                failures.push(ComplyFailure {
                    part: "verify",
                    step: None,
                    message: format!("verify did not pass (exit {})", r.exit_code().code()),
                });
            }
        }
        VerifyOutcome::Error(msg) => {
            failures.push(ComplyFailure {
                part: "verify",
                step: None,
                message: msg.to_string(),
            });
        }
    }

    let external_steps = check_external_steps(nb, record_lines, config, &mut failures);

    let score_report = score(nb, ctx.registry, record_lines, external_determinism);
    if score_report.total.scored_steps > 0 && score_report.total.primitive_steps == 0 {
        failures.push(ComplyFailure {
            part: "score",
            step: None,
            message: "notebook has scored steps but no primitive step; owned score is 0".into(),
        });
    }
    if score_report.owned.grade < config.score_floor {
        failures.push(ComplyFailure {
            part: "score",
            step: None,
            message: format!(
                "owned score {} is below repository floor {}",
                score_report.owned.grade, config.score_floor
            ),
        });
    }

    ComplyReport {
        shapes,
        lint: lint_report,
        score: score_report,
        floor: config.score_floor,
        external_steps,
        failures,
    }
}

fn finding_value(f: &LintFinding) -> Value {
    let mut m = Map::new();
    m.insert("rule".into(), Value::String(f.rule.id().into()));
    m.insert("level".into(), Value::String(f.level.as_str().into()));
    m.insert(
        "step".into(),
        f.step.clone().map_or(Value::Null, Value::String),
    );
    m.insert("message".into(), Value::String(f.message.clone()));
    Value::Object(m)
}

impl Report for LintReport {
    fn kind(&self) -> &'static str {
        "lint"
    }

    fn exit_code(&self) -> ExitCode {
        Self::exit_code(self)
    }

    fn body(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("errors".into(), Value::from(self.error_count() as u64));
        m.insert("warnings".into(), Value::from(self.warning_count() as u64));
        let findings = self.findings.iter().map(finding_value).collect();
        m.insert("findings".into(), Value::Array(findings));
        m
    }

    fn text_lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "lint: {} errors, {} warnings",
            self.error_count(),
            self.warning_count()
        )];
        lines.extend(self.findings.iter().map(|f| format!("  {f}")));
        lines
    }
}

fn breakdown_value(b: &ScoreBreakdown) -> Value {
    let mut m = Map::new();
    m.insert("grade".into(), Value::from(u64::from(b.grade)));
    m.insert("reproducibility".into(), float_value(b.reproducibility));
    m.insert("pinning".into(), float_value(b.pinning));
    m.insert("contracts".into(), float_value(b.contracts));
    m.insert("prose".into(), float_value(b.prose));
    m.insert("scored_steps".into(), Value::from(b.scored_steps as u64));
    m.insert(
        "primitive_steps".into(),
        Value::from(b.primitive_steps as u64),
    );
    m.insert("inputs".into(), Value::from(b.inputs as u64));
    m.insert("outputs".into(), Value::from(b.outputs as u64));
    Value::Object(m)
}

impl Report for ScoreReport {
    fn kind(&self) -> &'static str {
        "score"
    }

    fn exit_code(&self) -> ExitCode {
        Self::exit_code(self)
    }

    fn body(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("score".into(), Value::from(u64::from(self.total.grade)));
        m.insert(
            "owned_score".into(),
            Value::from(u64::from(self.owned.grade)),
        );
        m.insert("total".into(), breakdown_value(&self.total));
        m.insert("owned".into(), breakdown_value(&self.owned));
        m
    }

    fn text_lines(&self) -> Vec<String> {
        vec![
            format!(
                "score: {}/100 (owned: {}/100)",
                self.total.grade, self.owned.grade
            ),
            format!(
                "  total: reproducibility={:.2}/40 pinning={:.2}/25 contracts={:.2}/20 prose={:.2}/15",
                self.total.reproducibility,
                self.total.pinning,
                self.total.contracts,
                self.total.prose
            ),
            format!(
                "  owned: reproducibility={:.2}/40 pinning={:.2}/25 contracts={:.2}/20 prose={:.2}/15",
                self.owned.reproducibility,
                self.owned.pinning,
                self.owned.contracts,
                self.owned.prose
            ),
        ]
    }
}

fn external_receipt_value(r: &ExternalReceipt) -> Value {
    let mut m = Map::new();
    m.insert("step".into(), Value::String(r.step.clone()));
    m.insert("tool".into(), Value::String(r.tool.clone()));
    m.insert(
        "version".into(),
        r.version.clone().map_or(Value::Null, Value::String),
    );
    m.insert(
        "sha256".into(),
        r.sha256.clone().map_or(Value::Null, Value::String),
    );
    m.insert("allow_listed".into(), Value::Bool(r.allow_listed));
    m.insert("recorded".into(), Value::Bool(r.recorded));
    Value::Object(m)
}

fn failure_value(f: &ComplyFailure) -> Value {
    let mut m = Map::new();
    m.insert("part".into(), Value::String(f.part.into()));
    m.insert(
        "step".into(),
        f.step.clone().map_or(Value::Null, Value::String),
    );
    m.insert("message".into(), Value::String(f.message.clone()));
    Value::Object(m)
}

impl Report for ComplyReport {
    fn kind(&self) -> &'static str {
        "comply"
    }

    fn exit_code(&self) -> ExitCode {
        Self::exit_code(self)
    }

    fn body(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("ok".into(), Value::Bool(self.is_ok()));
        m.insert("floor".into(), Value::from(u64::from(self.floor)));
        m.insert(
            "score".into(),
            Value::from(u64::from(self.score.total.grade)),
        );
        m.insert(
            "owned_score".into(),
            Value::from(u64::from(self.score.owned.grade)),
        );
        let externals = self
            .external_steps
            .iter()
            .map(external_receipt_value)
            .collect();
        m.insert("external_steps".into(), Value::Array(externals));
        let failures = self.failures.iter().map(failure_value).collect();
        m.insert("failures".into(), Value::Array(failures));
        m
    }

    fn text_lines(&self) -> Vec<String> {
        let status = if self.is_ok() { "ok" } else { "FAILED" };
        let mut lines = vec![format!(
            "comply: {status} (score {}/100, owned {}/100, floor {})",
            self.score.total.grade, self.score.owned.grade, self.floor
        )];
        for ext in &self.external_steps {
            let ver = ext.version.as_deref().unwrap_or("<unrecorded>");
            lines.push(format!(
                "  external {}: {} {} (allow_listed={}, recorded={})",
                ext.step, ext.tool, ver, ext.allow_listed, ext.recorded
            ));
        }
        for f in &self.failures {
            lines.push(format!("  FAIL {f}"));
        }
        lines
    }
}

#[cfg(test)]
mod tests;
