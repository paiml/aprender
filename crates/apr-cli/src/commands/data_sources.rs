//! Composable training data sources (`data.sources`), canonical `ExampleIr`
//! normalization (`v1-nfkc-ws-word13`), heldout-bound cache fingerprinting
//! (`apr-data-compose-v1`), and fail-closed exact + 13-gram overlap gate.
//!
//! Supported source kinds:
//! - `jsonl`: local JSONL file (`messages`, `instruction`/`output`, or `text`)
//! - `parquet`: local Parquet file mapped via `column_map` or inferred columns
//! - `hf_cache`: read-only local pinned Hugging Face cache snapshot (40-hex
//!   commit revision + mandatory 64-hex `sha256` pin + traversal/symlink checks;
//!   zero network I/O)

use super::dataset_canon::{
    audit_train_against_heldout, canonicalize_jsonl_row, CanonicalExample, CANON_ALGO_VERSION,
};
use super::train_recipe::sha256_bytes;
use crate::error::{CliError, Result};
use arrow_array::{Array, LargeStringArray, RecordBatch, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Domain separator for composed dataset cache fingerprints.
pub(crate) const COMPOSE_FINGERPRINT_DOMAIN: &str = "apr-data-compose-v1";

static CACHE_STAGE_NONCE: AtomicU64 = AtomicU64::new(0);

/// Pinned SplitMix64 PRNG for deterministic weighted/bounded composition.
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit_f64(&mut self) -> f64 {
        // 53 bits of precision in [0.0, 1.0).
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Supported source kinds in `data.sources`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DataSourceKind {
    Jsonl,
    Parquet,
    HfCache,
}

impl DataSourceKind {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "jsonl" => Some(Self::Jsonl),
            "parquet" => Some(Self::Parquet),
            "hf_cache" => Some(Self::HfCache),
            _ => None,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Jsonl => "jsonl",
            Self::Parquet => "parquet",
            Self::HfCache => "hf_cache",
        }
    }
}

/// Raw YAML `column_map` for Parquet sources.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawParquetColumnMap {
    pub(crate) text: Option<String>,
    pub(crate) instruction: Option<String>,
    pub(crate) input: Option<String>,
    pub(crate) output: Option<String>,
    pub(crate) messages_json: Option<String>,
}

/// Validated Parquet column mapping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub(crate) enum ParquetColumnMap {
    Text {
        text: String,
    },
    Instruct {
        instruction: String,
        input: Option<String>,
        output: String,
    },
    MessagesJson {
        messages_json: String,
    },
}

impl ParquetColumnMap {
    fn feed_hasher(&self, hasher: &mut Sha256) {
        match self {
            Self::Text { text } => {
                hasher.update(b"text\0");
                hasher.update(text.as_bytes());
                hasher.update(b"\0");
            }
            Self::Instruct {
                instruction,
                input,
                output,
            } => {
                hasher.update(b"instruct\0");
                hasher.update(instruction.as_bytes());
                hasher.update(b"\0");
                if let Some(inp) = input {
                    hasher.update(b"1");
                    hasher.update(inp.as_bytes());
                } else {
                    hasher.update(b"0");
                }
                hasher.update(b"\0");
                hasher.update(output.as_bytes());
                hasher.update(b"\0");
            }
            Self::MessagesJson { messages_json } => {
                hasher.update(b"messages_json\0");
                hasher.update(messages_json.as_bytes());
                hasher.update(b"\0");
            }
        }
    }
}

/// Raw YAML entry in `data.sources`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawDataSource {
    pub(crate) kind: Option<String>,
    pub(crate) path: Option<String>,
    pub(crate) repo_id: Option<String>,
    pub(crate) revision: Option<String>,
    pub(crate) file: Option<String>,
    pub(crate) cache_dir: Option<String>,
    pub(crate) sha256: Option<String>,
    pub(crate) weight: Option<f64>,
    pub(crate) max_rows: Option<usize>,
    pub(crate) column_map: Option<RawParquetColumnMap>,
}

/// Validated data source specification.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DataSourceSpec {
    pub(crate) kind: DataSourceKind,
    pub(crate) path: Option<PathBuf>,
    pub(crate) repo_id: Option<String>,
    pub(crate) revision: Option<String>,
    pub(crate) file: Option<String>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) sha256: Option<String>,
    pub(crate) weight: f64,
    pub(crate) max_rows: Option<usize>,
    pub(crate) column_map: Option<ParquetColumnMap>,
}

impl DataSourceSpec {
    /// Stable canonical identifier for fingerprinting and diagnostics.
    #[must_use]
    pub(crate) fn canonical_id(&self) -> String {
        match self.kind {
            DataSourceKind::Jsonl | DataSourceKind::Parquet => self
                .path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            DataSourceKind::HfCache => format!(
                "hf_cache:{}@{}/{}",
                self.repo_id.as_deref().unwrap_or(""),
                self.revision.as_deref().unwrap_or(""),
                self.file.as_deref().unwrap_or("")
            ),
        }
    }

    /// Resolve the local filesystem path for this source (read-only, zero network).
    ///
    /// For `hf_cache`, verifies that the relative `file` path stays strictly inside
    /// the pinned snapshot directory with no `..`, leading `/`, NUL, or symlink escape.
    pub(crate) fn resolve_file_path(&self) -> Result<PathBuf> {
        match self.kind {
            DataSourceKind::Jsonl | DataSourceKind::Parquet => self.path.clone().ok_or_else(|| {
                CliError::ValidationFailed("data source is missing `path`".to_string())
            }),
            DataSourceKind::HfCache => self.resolve_hf_cache_path(),
        }
    }

    fn resolve_hf_cache_path(&self) -> Result<PathBuf> {
        let repo_id = self.repo_id.as_deref().ok_or_else(|| {
            CliError::ValidationFailed("hf_cache source missing `repo_id`".to_string())
        })?;
        let revision = self.revision.as_deref().ok_or_else(|| {
            CliError::ValidationFailed("hf_cache source missing `revision`".to_string())
        })?;
        let rel_file = self.file.as_deref().ok_or_else(|| {
            CliError::ValidationFailed("hf_cache source missing `file`".to_string())
        })?;
        validate_relative_hf_file(rel_file).map_err(CliError::ValidationFailed)?;

        let hub_root = match &self.cache_dir {
            Some(dir) => dir.clone(),
            None => default_hf_hub_cache_dir()?,
        };
        let repo_dir = format!("datasets--{}", repo_id.replace('/', "--"));
        let snapshot_dir = hub_root.join(repo_dir).join("snapshots").join(revision);
        let canon_snapshot = fs::canonicalize(&snapshot_dir).map_err(|e| {
            CliError::ValidationFailed(format!(
                "hf_cache snapshot directory {} is not accessible: {e}",
                snapshot_dir.display()
            ))
        })?;
        if !canon_snapshot.is_dir() {
            return Err(CliError::ValidationFailed(format!(
                "hf_cache snapshot {} is not a directory",
                canon_snapshot.display()
            )));
        }
        walk_hf_snapshot_segments(&canon_snapshot, rel_file)
    }
}

fn verify_segment_inside_snapshot(
    cur: &Path,
    canon_snapshot: &Path,
    rel_file: &str,
    is_last: bool,
) -> Result<()> {
    let meta = fs::symlink_metadata(cur).map_err(|e| {
        CliError::ValidationFailed(format!(
            "hf_cache file {} cannot be accessed: {e}",
            cur.display()
        ))
    })?;
    if meta.file_type().is_symlink() {
        let target = fs::canonicalize(cur).map_err(|e| {
            CliError::ValidationFailed(format!(
                "hf_cache symlink {} cannot be resolved: {e}",
                cur.display()
            ))
        })?;
        if !target.starts_with(canon_snapshot) {
            return Err(CliError::ValidationFailed(format!(
                "hf_cache symlink escape detected: `{rel_file}` resolves outside snapshot {}",
                canon_snapshot.display()
            )));
        }
        if is_last {
            return Err(CliError::ValidationFailed(format!(
                "hf_cache file `{rel_file}` must be a regular file, not a symlink"
            )));
        }
        return Ok(());
    }
    let canon_cur = fs::canonicalize(cur).map_err(|e| {
        CliError::ValidationFailed(format!(
            "hf_cache path {} cannot be resolved: {e}",
            cur.display()
        ))
    })?;
    if !canon_cur.starts_with(canon_snapshot) {
        return Err(CliError::ValidationFailed(format!(
            "hf_cache path escape detected: `{rel_file}` resolves outside snapshot {}",
            canon_snapshot.display()
        )));
    }
    Ok(())
}

fn walk_hf_snapshot_segments(canon_snapshot: &Path, rel_file: &str) -> Result<PathBuf> {
    let mut cur = canon_snapshot.to_path_buf();
    let components: Vec<_> = Path::new(rel_file).components().collect();
    for (idx, comp) in components.iter().enumerate() {
        let Component::Normal(seg) = comp else {
            return Err(CliError::ValidationFailed(format!(
                "hf_cache file `{rel_file}` contains disallowed path component"
            )));
        };
        cur.push(seg);
        let is_last = idx + 1 == components.len();
        verify_segment_inside_snapshot(&cur, canon_snapshot, rel_file, is_last)?;
    }
    Ok(cur)
}

fn default_hf_hub_cache_dir() -> Result<PathBuf> {
    if let Ok(hub) = std::env::var("HF_HUB_CACHE") {
        let trimmed = hub.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    if let Ok(home) = std::env::var("HF_HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed).join("hub"));
        }
    }
    dirs::cache_dir()
        .map(|c| c.join("huggingface").join("hub"))
        .ok_or_else(|| {
            CliError::ValidationFailed(
                "cannot determine default HF cache directory (set `cache_dir` or `HF_HUB_CACHE`)"
                    .to_string(),
            )
        })
}

fn is_lower_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn validate_repo_id(repo_id: &str) -> std::result::Result<(), String> {
    if repo_id.is_empty() || repo_id.contains('\0') || repo_id.contains('\\') {
        return Err("must be a valid `<org>/<dataset>` identifier".to_string());
    }
    let parts: Vec<&str> = repo_id.split('/').collect();
    if parts.len() != 2
        || parts
            .iter()
            .any(|p| p.is_empty() || *p == "." || *p == "..")
    {
        return Err(format!(
            "must be `<org>/<dataset>` with two non-empty segments, got `{repo_id}`"
        ));
    }
    Ok(())
}

fn validate_relative_hf_file(file: &str) -> std::result::Result<(), String> {
    if file.is_empty() {
        return Err("must not be empty".to_string());
    }
    if file.contains('\0') {
        return Err("must not contain NUL bytes".to_string());
    }
    if file.starts_with('/') || file.contains('\\') {
        return Err(format!(
            "must be a relative POSIX path without leading `/` or `\\`, got `{file}`"
        ));
    }
    let path = Path::new(file);
    let mut has_normal = false;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::ParentDir => {
                return Err(format!(
                    "must not contain `..` path traversal segments, got `{file}`"
                ));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!("must be a relative path, got `{file}`"));
            }
            Component::CurDir => {
                return Err(format!("must not contain `.` path segments, got `{file}`"));
            }
        }
    }
    if !has_normal {
        return Err("must name a file".to_string());
    }
    Ok(())
}

fn validate_instruct_column_map(
    instruction: Option<&str>,
    input: Option<&str>,
    output: Option<&str>,
    prefix: &str,
    bad: &mut Vec<String>,
) -> Option<ParquetColumnMap> {
    let instr_ok = match instruction {
        Some(s) if !s.is_empty() => Some(s.to_string()),
        Some(_) => {
            bad.push(format!("field `{prefix}.column_map.instruction` is empty"));
            None
        }
        None => {
            bad.push(format!(
                "field `{prefix}.column_map.instruction` is required for instruct mapping"
            ));
            None
        }
    };
    let out_ok = match output {
        Some(s) if !s.is_empty() => Some(s.to_string()),
        Some(_) => {
            bad.push(format!("field `{prefix}.column_map.output` is empty"));
            None
        }
        None => {
            bad.push(format!(
                "field `{prefix}.column_map.output` is required for instruct mapping"
            ));
            None
        }
    };
    let inp_ok = match input {
        Some("") => {
            bad.push(format!("field `{prefix}.column_map.input` is empty"));
            None
        }
        Some(s) => Some(s.to_string()),
        None => None,
    };
    Some(ParquetColumnMap::Instruct {
        instruction: instr_ok?,
        input: inp_ok,
        output: out_ok?,
    })
}

fn validate_column_map(
    raw: &RawParquetColumnMap,
    prefix: &str,
    bad: &mut Vec<String>,
) -> Option<ParquetColumnMap> {
    let text = raw.text.as_deref().map(str::trim);
    let instruction = raw.instruction.as_deref().map(str::trim);
    let input = raw.input.as_deref().map(str::trim);
    let output = raw.output.as_deref().map(str::trim);
    let messages_json = raw.messages_json.as_deref().map(str::trim);

    let mode_count = usize::from(text.is_some())
        + usize::from(instruction.is_some() || input.is_some() || output.is_some())
        + usize::from(messages_json.is_some());

    if mode_count != 1 {
        let msg = if mode_count == 0 {
            format!(
                "field `{prefix}.column_map` must specify `text`, `instruction`+`output`, or `messages_json`"
            )
        } else {
            format!(
                "field `{prefix}.column_map` must specify only one mapping mode (`text`, `instruction`/`output`, or `messages_json`)"
            )
        };
        bad.push(msg);
        return None;
    }

    if let Some(t) = text {
        if t.is_empty() {
            bad.push(format!("field `{prefix}.column_map.text` is empty"));
            return None;
        }
        return Some(ParquetColumnMap::Text {
            text: t.to_string(),
        });
    }
    if let Some(m) = messages_json {
        if m.is_empty() {
            bad.push(format!(
                "field `{prefix}.column_map.messages_json` is empty"
            ));
            return None;
        }
        return Some(ParquetColumnMap::MessagesJson {
            messages_json: m.to_string(),
        });
    }
    validate_instruct_column_map(instruction, input, output, prefix, bad)
}

fn parse_source_kind(
    raw: &RawDataSource,
    prefix: &str,
    bad: &mut Vec<String>,
) -> Option<DataSourceKind> {
    match raw.kind.as_deref().map(str::trim) {
        Some(s) if !s.is_empty() => DataSourceKind::parse(s).or_else(|| {
            bad.push(format!(
                "field `{prefix}.kind` must be one of jsonl, parquet, hf_cache, got `{s}`"
            ));
            None
        }),
        Some(_) => {
            bad.push(format!("field `{prefix}.kind` is empty"));
            None
        }
        None => {
            bad.push(format!(
                "field `{prefix}.kind` is required (one of jsonl, parquet, hf_cache)"
            ));
            None
        }
    }
}

fn validate_local_source(
    raw: &RawDataSource,
    kind: DataSourceKind,
    weight: f64,
    base_dir: &Path,
    prefix: &str,
    bad: &mut Vec<String>,
) -> DataSourceSpec {
    if raw.repo_id.is_some()
        || raw.revision.is_some()
        || raw.file.is_some()
        || raw.cache_dir.is_some()
    {
        bad.push(format!(
            "field `{prefix}`: `repo_id`/`revision`/`file`/`cache_dir` are only valid for `kind: hf_cache`"
        ));
    }
    let path = match raw.path.as_deref().map(str::trim) {
        Some(s) if !s.is_empty() => Some(base_dir.join(s)),
        Some(_) => {
            bad.push(format!("field `{prefix}.path` is empty"));
            None
        }
        None => {
            bad.push(format!(
                "field `{prefix}.path` is required for `kind: {}`",
                kind.as_str()
            ));
            None
        }
    };
    let column_map = match (kind, raw.column_map.as_ref()) {
        (DataSourceKind::Jsonl, Some(_)) => {
            bad.push(format!(
                "field `{prefix}.column_map` is only valid for parquet or hf_cache sources"
            ));
            None
        }
        (_, Some(cm)) => validate_column_map(cm, prefix, bad),
        (_, None) => None,
    };
    DataSourceSpec {
        kind,
        path,
        repo_id: None,
        revision: None,
        file: None,
        cache_dir: None,
        sha256: raw.sha256.clone(),
        weight,
        max_rows: raw.max_rows,
        column_map,
    }
}

fn validate_hf_cache_source(
    raw: &RawDataSource,
    weight: f64,
    base_dir: &Path,
    prefix: &str,
    bad: &mut Vec<String>,
) -> DataSourceSpec {
    if raw.path.is_some() {
        bad.push(format!(
            "field `{prefix}.path` is not valid for `kind: hf_cache` (use `repo_id`, `revision`, `file`)"
        ));
    }
    let repo_id = match raw.repo_id.as_deref().map(str::trim) {
        Some(s) => validate_repo_id(s)
            .map(|()| s.to_string())
            .map_err(|why| bad.push(format!("field `{prefix}.repo_id` {why}")))
            .ok(),
        None => {
            bad.push(format!(
                "field `{prefix}.repo_id` is required for `kind: hf_cache`"
            ));
            None
        }
    };
    let revision = match raw.revision.as_deref().map(str::trim) {
        Some(s) if is_lower_hex(s, 40) => Some(s.to_string()),
        Some(s) => {
            bad.push(format!(
                "field `{prefix}.revision` must be a pinned 40-char lower-case hex commit SHA, got `{s}`"
            ));
            None
        }
        None => {
            bad.push(format!(
                "field `{prefix}.revision` is required for `kind: hf_cache` (pinned 40-hex commit SHA)"
            ));
            None
        }
    };
    let file = match raw.file.as_deref() {
        Some(s) => validate_relative_hf_file(s)
            .map(|()| s.to_string())
            .map_err(|why| bad.push(format!("field `{prefix}.file` {why}")))
            .ok(),
        None => {
            bad.push(format!(
                "field `{prefix}.file` is required for `kind: hf_cache`"
            ));
            None
        }
    };
    if raw.sha256.is_none() {
        bad.push(format!(
            "field `{prefix}.sha256` is required for `kind: hf_cache` (64 lower-case hex characters)"
        ));
    }
    let cache_dir = match raw.cache_dir.as_deref().map(str::trim) {
        Some("") => {
            bad.push(format!("field `{prefix}.cache_dir` is empty"));
            None
        }
        Some(s) => Some(base_dir.join(s)),
        None => None,
    };
    let column_map = raw
        .column_map
        .as_ref()
        .and_then(|cm| validate_column_map(cm, prefix, bad));
    DataSourceSpec {
        kind: DataSourceKind::HfCache,
        path: None,
        repo_id,
        revision,
        file,
        cache_dir,
        sha256: raw.sha256.clone(),
        weight,
        max_rows: raw.max_rows,
        column_map,
    }
}

/// Validate a list of `RawDataSource` entries from `apr-recipe-v1`, recording
/// every schema violation in `bad`.
pub(crate) fn validate_raw_sources(
    raw_sources: &[RawDataSource],
    base_dir: &Path,
    bad: &mut Vec<String>,
) -> Vec<DataSourceSpec> {
    let mut specs = Vec::with_capacity(raw_sources.len());
    for (idx, raw) in raw_sources.iter().enumerate() {
        let prefix = format!("data.sources[{idx}]");
        let kind = parse_source_kind(raw, &prefix, bad);
        let weight = match raw.weight {
            None => 1.0,
            Some(w) if w.is_finite() && w > 0.0 => w,
            Some(w) => {
                bad.push(format!(
                    "field `{prefix}.weight` must be finite and > 0, got {w}"
                ));
                1.0
            }
        };
        if raw.max_rows == Some(0) {
            bad.push(format!("field `{prefix}.max_rows` must be greater than 0"));
        }
        if let Some(p) = raw.sha256.as_deref() {
            if !is_lower_hex(p, 64) {
                bad.push(format!(
                    "field `{prefix}.sha256` must be 64 lower-case hex characters"
                ));
            }
        }
        let Some(kind) = kind else {
            continue;
        };
        let spec = match kind {
            DataSourceKind::Jsonl | DataSourceKind::Parquet => {
                validate_local_source(raw, kind, weight, base_dir, &prefix, bad)
            }
            DataSourceKind::HfCache => {
                validate_hf_cache_source(raw, weight, base_dir, &prefix, bad)
            }
        };
        specs.push(spec);
    }
    specs
}

/// Open a regular file once with `O_NOFOLLOW | O_NONBLOCK`, verify it is a
/// regular file, compute its SHA-256 digest, and rewind the handle to byte 0.
pub(crate) fn open_and_hash_regular_nofollow(path: &Path) -> Result<(File, Vec<u8>, String)> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let mut file = opts.open(path).map_err(|e| {
        CliError::ValidationFailed(format!(
            "cannot open {} (O_NOFOLLOW|O_NONBLOCK): {e}",
            path.display()
        ))
    })?;
    let meta = file
        .metadata()
        .map_err(|e| CliError::ValidationFailed(format!("cannot stat {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(CliError::ValidationFailed(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| CliError::ValidationFailed(format!("cannot read {}: {e}", path.display())))?;
    let sha = sha256_bytes(&bytes);
    file.seek(SeekFrom::Start(0)).map_err(|e| {
        CliError::ValidationFailed(format!("cannot rewind {}: {e}", path.display()))
    })?;
    Ok((file, bytes, sha))
}

/// Canonicalized intermediate representation of a single training example.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExampleIr {
    /// Canonical single-line JSONL representation emitted to composed cache.
    pub(crate) raw_jsonl: String,
    /// Normative `v1-nfkc-ws-word13` canonical form and SHA-256 digest.
    pub(crate) canonical: CanonicalExample,
    /// Index of the originating source in `data.sources`.
    pub(crate) source_index: usize,
}

fn parse_jsonl_bytes(bytes: &[u8], origin: &Path, source_index: usize) -> Result<Vec<ExampleIr>> {
    let text = std::str::from_utf8(bytes).map_err(|e| {
        CliError::ValidationFailed(format!("{} is not valid UTF-8: {e}", origin.display()))
    })?;
    let mut out = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::ValidationFailed(format!(
                "{}: blank line at line {line_no} is forbidden in JSONL dataset",
                origin.display()
            )));
        }
        let canonical = canonicalize_jsonl_row(trimmed, line_no)?;
        out.push(ExampleIr {
            raw_jsonl: trimmed.to_string(),
            canonical,
            source_index,
        });
    }
    Ok(out)
}

fn read_string_cell(
    batch: &RecordBatch,
    col_idx: usize,
    row_idx: usize,
    origin: &Path,
    col_name: &str,
) -> Result<Option<String>> {
    let col = batch.column(col_idx);
    if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
        if arr.is_null(row_idx) {
            return Ok(None);
        }
        return Ok(Some(arr.value(row_idx).to_string()));
    }
    if let Some(arr) = col.as_any().downcast_ref::<LargeStringArray>() {
        if arr.is_null(row_idx) {
            return Ok(None);
        }
        return Ok(Some(arr.value(row_idx).to_string()));
    }
    Err(CliError::ValidationFailed(format!(
        "parquet {} column `{col_name}` is not Utf8/LargeUtf8 (got {:?})",
        origin.display(),
        col.data_type()
    )))
}

fn infer_parquet_column_map(
    field_names: &[&str],
    explicit: Option<&ParquetColumnMap>,
    origin: &Path,
) -> Result<ParquetColumnMap> {
    if let Some(map) = explicit {
        return Ok(map.clone());
    }
    if field_names.contains(&"messages") {
        return Ok(ParquetColumnMap::MessagesJson {
            messages_json: "messages".to_string(),
        });
    }
    if field_names.contains(&"instruction") && field_names.contains(&"output") {
        let input = field_names.contains(&"input").then(|| "input".to_string());
        return Ok(ParquetColumnMap::Instruct {
            instruction: "instruction".to_string(),
            input,
            output: "output".to_string(),
        });
    }
    if field_names.contains(&"text") {
        return Ok(ParquetColumnMap::Text {
            text: "text".to_string(),
        });
    }
    Err(CliError::ValidationFailed(format!(
        "parquet {} has no recognizable default columns (`text`, `instruction`+`output`, or `messages`); \
         specify `column_map` (available columns: {:?})",
        origin.display(),
        field_names
    )))
}

fn read_parquet_text_rows(
    reader: parquet::arrow::arrow_reader::ParquetRecordBatchReader,
    text_idx: usize,
    text_col: &str,
    origin: &Path,
    source_index: usize,
) -> Result<Vec<ExampleIr>> {
    let mut out = Vec::new();
    let mut row_no = 0usize;
    for batch_res in reader {
        let batch = batch_res.map_err(|e| {
            CliError::ValidationFailed(format!("parquet read error in {}: {e}", origin.display()))
        })?;
        for r in 0..batch.num_rows() {
            row_no += 1;
            let val =
                read_string_cell(&batch, text_idx, r, origin, text_col)?.ok_or_else(|| {
                    CliError::ValidationFailed(format!(
                        "parquet {} row {row_no}: null value in `{text_col}` column",
                        origin.display()
                    ))
                })?;
            let raw_jsonl = serde_json::json!({ "text": val }).to_string();
            let canonical = canonicalize_jsonl_row(&raw_jsonl, row_no)?;
            out.push(ExampleIr {
                raw_jsonl,
                canonical,
                source_index,
            });
        }
    }
    Ok(out)
}

fn read_parquet_instruct_rows(
    reader: parquet::arrow::arrow_reader::ParquetRecordBatchReader,
    instr_col: (&str, usize),
    inp_col: Option<(&str, usize)>,
    out_col: (&str, usize),
    origin: &Path,
    source_index: usize,
) -> Result<Vec<ExampleIr>> {
    let mut out = Vec::new();
    let mut row_no = 0usize;
    for batch_res in reader {
        let batch = batch_res.map_err(|e| {
            CliError::ValidationFailed(format!("parquet read error in {}: {e}", origin.display()))
        })?;
        for r in 0..batch.num_rows() {
            row_no += 1;
            let instr_val = read_string_cell(&batch, instr_col.1, r, origin, instr_col.0)?
                .ok_or_else(|| {
                    CliError::ValidationFailed(format!(
                        "parquet {} row {row_no}: null value in `{}` column",
                        origin.display(),
                        instr_col.0
                    ))
                })?;
            let out_val =
                read_string_cell(&batch, out_col.1, r, origin, out_col.0)?.ok_or_else(|| {
                    CliError::ValidationFailed(format!(
                        "parquet {} row {row_no}: null value in `{}` column",
                        origin.display(),
                        out_col.0
                    ))
                })?;
            let mut map = serde_json::Map::new();
            map.insert(
                "instruction".to_string(),
                serde_json::Value::String(instr_val),
            );
            if let Some((inp_name, idx)) = inp_col {
                if let Some(inp_val) = read_string_cell(&batch, idx, r, origin, inp_name)? {
                    if !inp_val.is_empty() {
                        map.insert("input".to_string(), serde_json::Value::String(inp_val));
                    }
                }
            }
            map.insert("output".to_string(), serde_json::Value::String(out_val));
            let raw_jsonl = serde_json::Value::Object(map).to_string();
            let canonical = canonicalize_jsonl_row(&raw_jsonl, row_no)?;
            out.push(ExampleIr {
                raw_jsonl,
                canonical,
                source_index,
            });
        }
    }
    Ok(out)
}

fn read_parquet_messages_rows(
    reader: parquet::arrow::arrow_reader::ParquetRecordBatchReader,
    msg_idx: usize,
    msg_col: &str,
    origin: &Path,
    source_index: usize,
) -> Result<Vec<ExampleIr>> {
    let mut out = Vec::new();
    let mut row_no = 0usize;
    for batch_res in reader {
        let batch = batch_res.map_err(|e| {
            CliError::ValidationFailed(format!("parquet read error in {}: {e}", origin.display()))
        })?;
        for r in 0..batch.num_rows() {
            row_no += 1;
            let raw_cell =
                read_string_cell(&batch, msg_idx, r, origin, msg_col)?.ok_or_else(|| {
                    CliError::ValidationFailed(format!(
                        "parquet {} row {row_no}: null value in `{msg_col}` column",
                        origin.display()
                    ))
                })?;
            let trimmed = raw_cell.trim();
            let raw_jsonl = if trimmed.starts_with('[') {
                format!("{{\"messages\":{trimmed}}}")
            } else {
                trimmed.to_string()
            };
            let canonical = canonicalize_jsonl_row(&raw_jsonl, row_no)?;
            out.push(ExampleIr {
                raw_jsonl,
                canonical,
                source_index,
            });
        }
    }
    Ok(out)
}

fn parse_parquet_file(
    file: File,
    origin: &Path,
    explicit_map: Option<&ParquetColumnMap>,
    source_index: usize,
) -> Result<Vec<ExampleIr>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| {
        CliError::ValidationFailed(format!(
            "cannot read parquet {} as Arrow: {e}",
            origin.display()
        ))
    })?;
    let schema = builder.schema().clone();
    let field_names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    let col_map = infer_parquet_column_map(&field_names, explicit_map, origin)?;
    let find_col = |name: &str| -> Result<usize> {
        schema.index_of(name).map_err(|_| {
            CliError::ValidationFailed(format!(
                "parquet {} has no column named `{name}` (available: {:?})",
                origin.display(),
                field_names
            ))
        })
    };
    let reader = builder.build().map_err(|e| {
        CliError::ValidationFailed(format!(
            "cannot build parquet reader for {}: {e}",
            origin.display()
        ))
    })?;
    match &col_map {
        ParquetColumnMap::Text { text } => {
            read_parquet_text_rows(reader, find_col(text)?, text, origin, source_index)
        }
        ParquetColumnMap::Instruct {
            instruction,
            input,
            output,
        } => {
            let inp = match input {
                Some(name) => Some((name.as_str(), find_col(name)?)),
                None => None,
            };
            read_parquet_instruct_rows(
                reader,
                (instruction.as_str(), find_col(instruction)?),
                inp,
                (output.as_str(), find_col(output)?),
                origin,
                source_index,
            )
        }
        ParquetColumnMap::MessagesJson { messages_json } => read_parquet_messages_rows(
            reader,
            find_col(messages_json)?,
            messages_json,
            origin,
            source_index,
        ),
    }
}

fn is_ext_ignore_ascii_case(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Load and canonicalize one `DataSourceSpec`, returning `(examples, raw_file_sha256)`.
pub(crate) fn load_source_examples(
    spec: &DataSourceSpec,
    source_index: usize,
) -> Result<(Vec<ExampleIr>, String)> {
    let resolved = spec.resolve_file_path()?;
    let (file, bytes, actual_sha) = open_and_hash_regular_nofollow(&resolved)?;
    if let Some(pin) = &spec.sha256 {
        if pin != &actual_sha {
            return Err(CliError::ValidationFailed(format!(
                "data.sources[{source_index}] sha256 pin mismatch: expected {pin}, got {actual_sha} ({})",
                resolved.display()
            )));
        }
    } else if spec.kind == DataSourceKind::HfCache {
        return Err(CliError::ValidationFailed(format!(
            "data.sources[{source_index}] (`hf_cache`) requires a 64-hex `sha256` pin"
        )));
    }

    let mut examples = match spec.kind {
        DataSourceKind::Jsonl => parse_jsonl_bytes(&bytes, &resolved, source_index)?,
        DataSourceKind::Parquet => {
            parse_parquet_file(file, &resolved, spec.column_map.as_ref(), source_index)?
        }
        DataSourceKind::HfCache => {
            if is_ext_ignore_ascii_case(&resolved, "jsonl") {
                parse_jsonl_bytes(&bytes, &resolved, source_index)?
            } else if is_ext_ignore_ascii_case(&resolved, "parquet") {
                parse_parquet_file(file, &resolved, spec.column_map.as_ref(), source_index)?
            } else {
                return Err(CliError::ValidationFailed(format!(
                    "data.sources[{source_index}] (`hf_cache`) file {} must have `.jsonl` or `.parquet` extension",
                    resolved.display()
                )));
            }
        }
    };

    if examples.is_empty() {
        return Err(CliError::ValidationFailed(format!(
            "data.sources[{source_index}] ({}) produced 0 examples",
            spec.canonical_id()
        )));
    }
    if let Some(limit) = spec.max_rows {
        examples.truncate(limit);
    }
    Ok((examples, actual_sha))
}

/// Per-source digest record committed inside [`ComposedCacheFingerprint`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SourceDigestEntry {
    pub(crate) kind: DataSourceKind,
    pub(crate) canonical_id: String,
    pub(crate) raw_file_sha256: String,
    pub(crate) weight_bits: u64,
    pub(crate) max_rows: Option<usize>,
    pub(crate) column_map: Option<ParquetColumnMap>,
}

/// Domain-tagged deterministic cache fingerprint committing to canonicalization
/// version, seed, all source inputs/weights/limits/mappings, AND `heldout_sha256`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ComposedCacheFingerprint {
    pub(crate) digest: String,
    pub(crate) algo_version: &'static str,
    pub(crate) seed: u64,
    pub(crate) heldout_sha256: String,
    pub(crate) sources: Vec<SourceDigestEntry>,
}

fn hex_digest(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

impl ComposedCacheFingerprint {
    /// Compute the deterministic `apr-data-compose-v1` fingerprint.
    #[must_use]
    pub(crate) fn compute(
        seed: u64,
        heldout_sha256: &str,
        sources: Vec<SourceDigestEntry>,
    ) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(COMPOSE_FINGERPRINT_DOMAIN.as_bytes());
        hasher.update(b"\0");
        hasher.update(CANON_ALGO_VERSION.as_bytes());
        hasher.update(b"\0");
        hasher.update(seed.to_le_bytes());
        hasher.update(heldout_sha256.as_bytes());
        hasher.update(b"\0");
        hasher.update((sources.len() as u64).to_le_bytes());
        for src in &sources {
            hasher.update(src.kind.as_str().as_bytes());
            hasher.update(b"\0");
            hasher.update(src.canonical_id.as_bytes());
            hasher.update(b"\0");
            hasher.update(src.raw_file_sha256.as_bytes());
            hasher.update(b"\0");
            hasher.update(src.weight_bits.to_le_bytes());
            match src.max_rows {
                Some(n) => {
                    hasher.update(b"1");
                    hasher.update((n as u64).to_le_bytes());
                }
                None => hasher.update(b"0"),
            }
            match &src.column_map {
                Some(cm) => {
                    hasher.update(b"1");
                    cm.feed_hasher(&mut hasher);
                }
                None => hasher.update(b"0"),
            }
        }
        let digest = hex_digest(&hasher.finalize());
        Self {
            digest,
            algo_version: CANON_ALGO_VERSION,
            seed,
            heldout_sha256: heldout_sha256.to_string(),
            sources,
        }
    }
}

/// Deterministically compose per-source `ExampleIr` pools using SplitMix64.
pub(crate) fn compose_examples_deterministic(
    per_source: Vec<(f64, Vec<ExampleIr>)>,
    seed: u64,
) -> Vec<ExampleIr> {
    if per_source.is_empty() {
        return Vec::new();
    }
    let all_unit_weight = per_source
        .iter()
        .all(|(w, _)| (*w - 1.0).abs() <= f64::EPSILON);

    let mut rng = SplitMix64::new(seed);
    if all_unit_weight {
        let mut combined: Vec<ExampleIr> =
            per_source.into_iter().flat_map(|(_, rows)| rows).collect();
        for i in (1..combined.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            combined.swap(i, j);
        }
        return combined;
    }

    let total_budget: usize = per_source.iter().map(|(_, rows)| rows.len()).sum();
    let total_weight: f64 = per_source.iter().map(|(w, _)| *w).sum();
    let mut pools: Vec<(f64, Vec<ExampleIr>, usize)> = per_source
        .into_iter()
        .map(|(w, mut rows)| {
            for i in (1..rows.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                rows.swap(i, j);
            }
            (w, rows, 0usize)
        })
        .collect();

    let mut out = Vec::with_capacity(total_budget);
    for _ in 0..total_budget {
        let target = rng.next_unit_f64() * total_weight;
        let mut acc = 0.0;
        let mut chosen = pools.len() - 1;
        for (idx, (w, _, _)) in pools.iter().enumerate() {
            acc += *w;
            if target < acc {
                chosen = idx;
                break;
            }
        }
        let (_, ref rows, ref mut cursor) = pools[chosen];
        let row = rows[*cursor % rows.len()].clone();
        *cursor += 1;
        out.push(row);
    }
    out
}

#[cfg(unix)]
fn set_mode_0600(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(|e| {
        CliError::ValidationFailed(format!("failed to chmod 0600 {}: {e}", path.display()))
    })
}

#[cfg(not(unix))]
fn set_mode_0600(_path: &Path) -> Result<()> {
    Ok(())
}

fn sync_dir(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}

fn write_atomic_0600(cache_dir: &Path, final_path: &Path, bytes: &[u8]) -> Result<()> {
    fs::create_dir_all(cache_dir).map_err(|e| {
        CliError::ValidationFailed(format!(
            "cannot create cache directory {}: {e}",
            cache_dir.display()
        ))
    })?;
    let nonce = CACHE_STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
    let staged = cache_dir.join(format!(
        ".apr-compose-stage-{}-{nonce}.tmp",
        std::process::id()
    ));
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write_res = (|| -> Result<()> {
        let mut f = opts.open(&staged).map_err(|e| {
            CliError::ValidationFailed(format!(
                "cannot create staged cache file {}: {e}",
                staged.display()
            ))
        })?;
        set_mode_0600(&staged)?;
        f.write_all(bytes).map_err(|e| {
            CliError::ValidationFailed(format!("cannot write {}: {e}", staged.display()))
        })?;
        f.sync_all().map_err(|e| {
            CliError::ValidationFailed(format!("cannot fsync {}: {e}", staged.display()))
        })?;
        fs::rename(&staged, final_path).map_err(|e| {
            CliError::ValidationFailed(format!(
                "cannot publish {} -> {}: {e}",
                staged.display(),
                final_path.display()
            ))
        })?;
        sync_dir(cache_dir);
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&staged);
    }
    write_res
}

/// Result of composing and caching `data.sources` against a heldout dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ComposedDataset {
    pub(crate) cache_path: PathBuf,
    pub(crate) fingerprint: ComposedCacheFingerprint,
    pub(crate) row_count: usize,
    pub(crate) cache_hit: bool,
}

fn parse_heldout_lines(bytes: &[u8], path: &Path) -> Result<Vec<String>> {
    let text = std::str::from_utf8(bytes).map_err(|e| {
        CliError::ValidationFailed(format!(
            "heldout {} is not valid UTF-8: {e}",
            path.display()
        ))
    })?;
    let mut lines = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::ValidationFailed(format!(
                "heldout {}: blank line at line {} is forbidden",
                path.display(),
                idx + 1
            )));
        }
        lines.push(trimmed.to_string());
    }
    Ok(lines)
}

fn build_source_digest_entries(sources: &[DataSourceSpec]) -> Result<Vec<SourceDigestEntry>> {
    let mut entries = Vec::with_capacity(sources.len());
    for (idx, spec) in sources.iter().enumerate() {
        let resolved = spec.resolve_file_path()?;
        let (_f, _bytes, raw_sha) = open_and_hash_regular_nofollow(&resolved)?;
        if let Some(pin) = &spec.sha256 {
            if pin != &raw_sha {
                return Err(CliError::ValidationFailed(format!(
                    "data.sources[{idx}] sha256 pin mismatch: expected {pin}, got {raw_sha} ({})",
                    resolved.display()
                )));
            }
        } else if spec.kind == DataSourceKind::HfCache {
            return Err(CliError::ValidationFailed(format!(
                "data.sources[{idx}] (`hf_cache`) requires a 64-hex `sha256` pin"
            )));
        }
        entries.push(SourceDigestEntry {
            kind: spec.kind,
            canonical_id: spec.canonical_id(),
            raw_file_sha256: raw_sha,
            weight_bits: spec.weight.to_bits(),
            max_rows: spec.max_rows,
            column_map: spec.column_map.clone(),
        });
    }
    Ok(entries)
}

fn try_load_cached_dataset(
    cache_path: &Path,
    fingerprint: &ComposedCacheFingerprint,
) -> Result<Option<ComposedDataset>> {
    if !cache_path.exists() {
        return Ok(None);
    }
    let (_cached_file, cached_bytes, _cached_sha) = open_and_hash_regular_nofollow(cache_path)?;
    let cached_text = std::str::from_utf8(&cached_bytes).map_err(|e| {
        CliError::ValidationFailed(format!(
            "cached dataset {} is not valid UTF-8: {e}",
            cache_path.display()
        ))
    })?;
    let row_count = cached_text.lines().filter(|l| !l.trim().is_empty()).count();
    Ok(Some(ComposedDataset {
        cache_path: cache_path.to_path_buf(),
        fingerprint: fingerprint.clone(),
        row_count,
        cache_hit: true,
    }))
}

/// Compose `sources` into a content-addressed cached JSONL artifact bound to
/// `heldout_path`'s SHA-256 and guarded by the fail-closed exact + 13-gram
/// contamination gate.
///
/// On any overlap (`exact_overlaps > 0 || ngram_overlaps > 0 || short_row_overlaps > 0`),
/// returns `CliError::ValidationFailed` and writes NO cache artifact.
pub(crate) fn compose_and_cache_sources(
    sources: &[DataSourceSpec],
    heldout_path: &Path,
    seed: u64,
    cache_dir: &Path,
) -> Result<ComposedDataset> {
    if sources.is_empty() {
        return Err(CliError::ValidationFailed(
            "data.sources must not be empty".to_string(),
        ));
    }

    let (_heldout_file, heldout_bytes, heldout_sha256) =
        open_and_hash_regular_nofollow(heldout_path)?;
    let heldout_lines = parse_heldout_lines(&heldout_bytes, heldout_path)?;
    let digest_entries = build_source_digest_entries(sources)?;
    let fingerprint = ComposedCacheFingerprint::compute(seed, &heldout_sha256, digest_entries);
    let cache_path = cache_dir.join(format!("composed-{}.jsonl", fingerprint.digest));

    if let Some(hit) = try_load_cached_dataset(&cache_path, &fingerprint)? {
        return Ok(hit);
    }

    let mut loaded_sources = Vec::with_capacity(sources.len());
    for (idx, spec) in sources.iter().enumerate() {
        let (examples, _sha) = load_source_examples(spec, idx)?;
        loaded_sources.push((spec.weight, examples));
    }
    let train_lines: Vec<String> = compose_examples_deterministic(loaded_sources, seed)
        .into_iter()
        .map(|ex| ex.raw_jsonl)
        .collect();

    // Fail-closed exact + 13-gram overlap gate BEFORE writing any cache file.
    let report = audit_train_against_heldout(&train_lines, &heldout_lines)?;
    if !report.is_clean() {
        return Err(CliError::ValidationFailed(format!(
            "contamination gate failed for composed data.sources against heldout \
             (exact_overlaps={}, ngram_overlaps={}, short_row_overlaps={}); \
             no cache artifact written",
            report.exact_overlaps, report.ngram_overlaps, report.short_row_overlaps
        )));
    }

    let mut payload = String::new();
    for line in &train_lines {
        payload.push_str(line);
        payload.push('\n');
    }
    write_atomic_0600(cache_dir, &cache_path, payload.as_bytes())?;

    Ok(ComposedDataset {
        cache_path,
        fingerprint,
        row_count: train_lines.len(),
        cache_hit: false,
    })
}

#[cfg(test)]
#[path = "data_sources_tests.rs"]
mod tests;
