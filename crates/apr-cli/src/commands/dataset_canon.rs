//! Shared normative dataset canonicalization and exact + 13-gram contamination
//! auditor (`v1-nfkc-ws-word13`).
//!
//! Used identically across:
//! - PR-A2 `apr finetune --init-recipe` (`--auto-split` duplicate grouping and
//!   explicit `--heldout` contamination audit)
//! - PR-A3a `data.sources` composition & fail-closed 13-gram firewall
//! - PR-A3b `publish_sovereign --from-receipt` independent re-verification
//!
//! Raw file SHA-256 pins remain strictly separate from normalized `ExampleIr`
//! digests computed here.

use super::train_recipe::sha256_bytes;
use crate::error::{CliError, Result};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use unicode_normalization::UnicodeNormalization;

/// Pinned canonicalization and 13-gram algorithm identifier.
pub(crate) const CANON_ALGO_VERSION: &str = "v1-nfkc-ws-word13";

/// Normative word n-gram size for contamination auditing.
pub(crate) const CONTAMINATION_NGRAM_SIZE: usize = 13;

/// Maximum JSON object nesting depth accepted during duplicate-key scanning.
const MAX_JSON_DEPTH: usize = 64;

/// Result of auditing a training split against a heldout split.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ContaminationReport {
    /// Number of training rows with an exact normalized-example match in heldout.
    pub(crate) exact_overlaps: usize,
    /// Number of training rows sharing at least one 13-word gram with heldout.
    pub(crate) ngram_overlaps: usize,
    /// Number of short training rows (`< 13` words) matching a heldout short-row sequence.
    pub(crate) short_row_overlaps: usize,
}

impl ContaminationReport {
    /// True iff zero overlaps of any kind were detected.
    #[must_use]
    pub(crate) const fn is_clean(&self) -> bool {
        self.exact_overlaps == 0 && self.ngram_overlaps == 0 && self.short_row_overlaps == 0
    }
}

/// Normalized example representation with explicit role/turn boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CanonicalExample {
    /// Canonical turns `(role, normalized_text)`.
    pub(crate) turns: Vec<(String, String)>,
    /// Canonical UTF-8 payload with explicit `\x1e<role>\x1f<text>` delimiters.
    pub(crate) canonical_text: String,
    /// Lowercase SHA-256 hex digest of `canonical_text`.
    pub(crate) sha256: String,
}

fn scan_json_str(bytes: &[u8], pos: &mut usize) -> Result<String> {
    let start = *pos;
    *pos += 1;
    let mut escaped = false;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        *pos += 1;
        if escaped {
            escaped = false;
        } else if b == b'\\' {
            escaped = true;
        } else if b == b'"' {
            let s = std::str::from_utf8(&bytes[start..*pos]).map_err(|e| {
                CliError::ValidationFailed(format!("invalid UTF-8 in JSON string: {e}"))
            })?;
            return serde_json::from_str::<String>(s).map_err(|e| {
                CliError::ValidationFailed(format!("invalid JSON string literal: {e}"))
            });
        }
    }
    Err(CliError::ValidationFailed(
        "unterminated JSON string".to_string(),
    ))
}

enum ScanFrame {
    Object {
        keys: BTreeSet<String>,
        expect_key: bool,
    },
    Array,
}

fn step_scan_punct(b: u8, stack: &mut Vec<ScanFrame>) -> Result<()> {
    match b {
        b'{' => {
            if stack.len() >= MAX_JSON_DEPTH {
                return Err(CliError::ValidationFailed(format!(
                    "JSON nesting depth exceeds {MAX_JSON_DEPTH}"
                )));
            }
            stack.push(ScanFrame::Object {
                keys: BTreeSet::new(),
                expect_key: true,
            });
        }
        b'[' => {
            if stack.len() >= MAX_JSON_DEPTH {
                return Err(CliError::ValidationFailed(format!(
                    "JSON nesting depth exceeds {MAX_JSON_DEPTH}"
                )));
            }
            stack.push(ScanFrame::Array);
        }
        b'}' | b']' => {
            stack.pop();
        }
        b',' => {
            if let Some(ScanFrame::Object { expect_key, .. }) = stack.last_mut() {
                *expect_key = true;
            }
        }
        b':' => {
            if let Some(ScanFrame::Object { expect_key, .. }) = stack.last_mut() {
                *expect_key = false;
            }
        }
        _ => {}
    }
    Ok(())
}

fn record_scan_key(stack: &mut [ScanFrame], key: String) -> Result<()> {
    if let Some(ScanFrame::Object { keys, expect_key }) = stack.last_mut() {
        if *expect_key && !keys.insert(key.clone()) {
            return Err(CliError::ValidationFailed(format!(
                "duplicate JSON object key '{key}'"
            )));
        }
    }
    Ok(())
}

/// Pure-Rust single-pass JSON duplicate-object-key verifier.
pub(crate) fn reject_duplicate_json_keys(raw: &str) -> Result<()> {
    let bytes = raw.as_bytes();
    let mut pos = 0usize;
    let mut stack: Vec<ScanFrame> = Vec::new();
    while pos < bytes.len() {
        let b = bytes[pos];
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if b == b'"' {
            let s = scan_json_str(bytes, &mut pos)?;
            record_scan_key(&mut stack, s)?;
            continue;
        }
        step_scan_punct(b, &mut stack)?;
        pos += 1;
    }
    Ok(())
}

/// NFKC-normalize, lowercase, and collapse Unicode whitespace runs to single ASCII space.
pub(crate) fn normalize_text(raw: &str) -> String {
    let nfkc: String = raw.nfkc().collect();
    let lower = nfkc.to_lowercase();
    lower.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn extract_messages_turns(arr: &[Value], line_no: usize) -> Result<Vec<(String, String)>> {
    if arr.is_empty() {
        return Err(CliError::ValidationFailed(format!(
            "line {line_no}: `messages` array must not be empty"
        )));
    }
    let mut turns = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            CliError::ValidationFailed(format!("line {line_no}: messages[{idx}] must be an object"))
        })?;
        for k in obj.keys() {
            if k != "role" && k != "content" {
                return Err(CliError::ValidationFailed(format!(
                    "line {line_no}: unknown key '{k}' in messages[{idx}]"
                )));
            }
        }
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .map(normalize_text)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CliError::ValidationFailed(format!(
                    "line {line_no}: messages[{idx}] missing non-empty string `role`"
                ))
            })?;
        let content = obj
            .get("content")
            .and_then(Value::as_str)
            .map(normalize_text)
            .ok_or_else(|| {
                CliError::ValidationFailed(format!(
                    "line {line_no}: messages[{idx}] missing string `content`"
                ))
            })?;
        turns.push((role, content));
    }
    Ok(turns)
}

fn extract_instruct_turns(
    obj: &serde_json::Map<String, Value>,
    line_no: usize,
) -> Result<Vec<(String, String)>> {
    for k in obj.keys() {
        if k != "instruction" && k != "input" && k != "output" {
            return Err(CliError::ValidationFailed(format!(
                "line {line_no}: unknown instruct key '{k}'"
            )));
        }
    }
    let instruction = obj
        .get("instruction")
        .and_then(Value::as_str)
        .map(normalize_text)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            CliError::ValidationFailed(format!(
                "line {line_no}: missing non-empty string `instruction`"
            ))
        })?;
    let output = obj
        .get("output")
        .and_then(Value::as_str)
        .map(normalize_text)
        .ok_or_else(|| {
            CliError::ValidationFailed(format!("line {line_no}: missing string `output`"))
        })?;
    let mut turns = vec![("instruction".to_string(), instruction)];
    if let Some(inp) = obj.get("input") {
        let inp_str = inp.as_str().ok_or_else(|| {
            CliError::ValidationFailed(format!("line {line_no}: `input` must be a string"))
        })?;
        let norm = normalize_text(inp_str);
        if !norm.is_empty() {
            turns.push(("input".to_string(), norm));
        }
    }
    turns.push(("output".to_string(), output));
    Ok(turns)
}

fn extract_text_turns(
    obj: &serde_json::Map<String, Value>,
    line_no: usize,
) -> Result<Vec<(String, String)>> {
    if obj.len() != 1 {
        return Err(CliError::ValidationFailed(format!(
            "line {line_no}: `text` row must not carry unknown sibling keys"
        )));
    }
    let text = obj
        .get("text")
        .and_then(Value::as_str)
        .map(normalize_text)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            CliError::ValidationFailed(format!("line {line_no}: `text` must be a non-empty string"))
        })?;
    Ok(vec![("text".to_string(), text)])
}

/// Parse and canonicalize one JSONL row (`messages`, `instruct`, or `text`).
pub(crate) fn canonicalize_jsonl_row(raw_line: &str, line_no: usize) -> Result<CanonicalExample> {
    reject_duplicate_json_keys(raw_line)
        .map_err(|e| CliError::ValidationFailed(format!("line {line_no}: {e}")))?;
    let val: Value = serde_json::from_str(raw_line).map_err(|e| {
        CliError::ValidationFailed(format!("invalid JSONL row at line {line_no}: {e}"))
    })?;
    let obj = val.as_object().ok_or_else(|| {
        CliError::ValidationFailed(format!("line {line_no}: JSONL row must be an object"))
    })?;
    let turns = if let Some(msgs) = obj.get("messages") {
        if obj.len() != 1 {
            return Err(CliError::ValidationFailed(format!(
                "line {line_no}: `messages` row must not carry unknown sibling keys"
            )));
        }
        let arr = msgs.as_array().ok_or_else(|| {
            CliError::ValidationFailed(format!("line {line_no}: `messages` must be an array"))
        })?;
        extract_messages_turns(arr, line_no)?
    } else if obj.contains_key("instruction") {
        extract_instruct_turns(obj, line_no)?
    } else if obj.contains_key("text") {
        extract_text_turns(obj, line_no)?
    } else {
        return Err(CliError::ValidationFailed(format!(
            "line {line_no}: unsupported row schema (expected `messages`, `instruction`/`output`, or `text`)"
        )));
    };

    let mut canonical_text = String::new();
    for (role, content) in &turns {
        canonical_text.push('\x1e');
        canonical_text.push_str(role);
        canonical_text.push('\x1f');
        canonical_text.push_str(content);
    }
    let sha256 = sha256_bytes(canonical_text.as_bytes());
    Ok(CanonicalExample {
        turns,
        canonical_text,
        sha256,
    })
}

/// Extract per-turn word 13-grams (never crossing role/message boundaries).
pub(crate) fn turn_word_ngrams(text: &str, n: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < n || n == 0 {
        return Vec::new();
    }
    words.windows(n).map(|w| w.join(" ")).collect()
}

/// Collision-free heldout contamination index backed by 256-bit BLAKE3 hashes
/// confirmed against exact normalized gram byte slices.
struct ContaminationIndex {
    exact_hashes: BTreeSet<String>,
    /// BLAKE3 hex -> exact normalized 13-gram strings (eliminates collision false positives).
    ngram_buckets: BTreeMap<String, Vec<String>>,
    /// Exact normalized text of short turns (`< 13` words, non-empty).
    short_turns: BTreeSet<String>,
}

impl ContaminationIndex {
    fn index_turn(&mut self, content: &str) {
        let grams = turn_word_ngrams(content, CONTAMINATION_NGRAM_SIZE);
        if grams.is_empty() {
            if !content.is_empty() {
                self.short_turns.insert(content.to_string());
            }
            return;
        }
        for gram in grams {
            let key = blake3::hash(gram.as_bytes()).to_hex().to_string();
            let bucket = self.ngram_buckets.entry(key).or_default();
            if !bucket.contains(&gram) {
                bucket.push(gram);
            }
        }
    }

    fn from_examples(examples: &[CanonicalExample]) -> Self {
        let mut idx = Self {
            exact_hashes: BTreeSet::new(),
            ngram_buckets: BTreeMap::new(),
            short_turns: BTreeSet::new(),
        };
        for ex in examples {
            idx.exact_hashes.insert(ex.sha256.clone());
            for (_, content) in &ex.turns {
                idx.index_turn(content);
            }
        }
        idx
    }

    fn has_ngram_overlap(&self, ex: &CanonicalExample) -> bool {
        for (_, content) in &ex.turns {
            for gram in turn_word_ngrams(content, CONTAMINATION_NGRAM_SIZE) {
                let key = blake3::hash(gram.as_bytes()).to_hex().to_string();
                if self
                    .ngram_buckets
                    .get(&key)
                    .is_some_and(|bucket| bucket.iter().any(|g| g == &gram))
                {
                    return true;
                }
            }
        }
        false
    }

    fn has_short_row_overlap(&self, ex: &CanonicalExample) -> bool {
        ex.turns.iter().any(|(_, content)| {
            !content.is_empty()
                && turn_word_ngrams(content, CONTAMINATION_NGRAM_SIZE).is_empty()
                && self.short_turns.contains(content)
        })
    }
}

/// Audit training JSONL lines against heldout JSONL lines under `v1-nfkc-ws-word13`.
pub(crate) fn audit_train_against_heldout(
    train_lines: &[String],
    heldout_lines: &[String],
) -> Result<ContaminationReport> {
    let heldout_examples: Vec<CanonicalExample> = heldout_lines
        .iter()
        .enumerate()
        .map(|(i, line)| canonicalize_jsonl_row(line.trim(), i + 1))
        .collect::<Result<Vec<_>>>()?;
    let index = ContaminationIndex::from_examples(&heldout_examples);

    let mut exact_overlaps = 0usize;
    let mut ngram_overlaps = 0usize;
    let mut short_row_overlaps = 0usize;

    for (i, line) in train_lines.iter().enumerate() {
        let ex = canonicalize_jsonl_row(line.trim(), i + 1)?;
        if index.exact_hashes.contains(&ex.sha256) {
            exact_overlaps += 1;
            continue;
        }
        if index.has_ngram_overlap(&ex) {
            ngram_overlaps += 1;
        } else if index.has_short_row_overlap(&ex) {
            short_row_overlaps += 1;
        }
    }

    Ok(ContaminationReport {
        exact_overlaps,
        ngram_overlaps,
        short_row_overlaps,
    })
}

#[cfg(test)]
#[path = "dataset_canon_tests.rs"]
mod tests;
