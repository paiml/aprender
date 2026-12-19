//! PV-AXM-03: Hard spec-vs-proof isolation gate for `pv lint`.
//!
//! Enforces two boundaries (Rattle-Rigor Plan v2.0 P0-1):
//! 1. YAML contracts (`contracts/*.yaml`) must NOT cite test-only paths (`tests/`, `*_tests.rs`,
//!    `*_test.rs`, `tests.rs`) in `metadata.references` or equation/binding primary implementation fields.
//! 2. Lean spec modules under `<lean-dir>/ProvableContracts/**` (excluding `Proofs/` and generated
//!    `Challenge/*.lean`, which legitimately contain `sorry`) must NOT import proof/challenge modules.

use std::path::{Path, PathBuf};
use std::time::Instant;

use super::finding::LintFinding;
use super::gates::collect_yaml_files;
use super::rules::RuleSeverity;
use super::{GateDetail, GateResult};
use crate::ontology::verdict::Verdict;

/// Gate name under `pv lint`.
pub const GATE: &str = "spec-isolation";
/// Stable rule identifier (Rattle-Rigor Plan v2.0).
pub const RULE_ID: &str = "PV-AXM-03";

/// Return `true` when `raw` names a Rust test-only file path (`tests/`, `*_tests.rs`, `*_test.rs`).
#[must_use]
#[rustfmt::skip]
pub fn is_test_only_path(raw: &str) -> bool {
    let tok = raw.split_whitespace().next().unwrap_or("")
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
        .trim_end_matches([',', ';', '.', ')']);
    let base = tok.split("::").next().unwrap_or(tok);
    let base = match base.rfind(':') {
        Some(i) if base[i + 1..].chars().next().is_some_and(|c| c.is_ascii_digit()) => &base[..i],
        _ => base,
    };
    let norm = base.replace('\\', "/");
    if norm.contains("://") || norm.is_empty() { return false; }
    norm.starts_with("tests/") || norm.contains("/tests/")
        || norm.ends_with("_tests.rs") || norm.ends_with("_test.rs") || norm.ends_with("/tests.rs") || norm == "tests.rs"
}

#[rustfmt::skip]
fn mk_finding(file: &Path, message: String, suggestion: &str) -> LintFinding {
    LintFinding::new(RULE_ID, RuleSeverity::Error, message, file.display().to_string()).with_suggestion(suggestion)
}

#[rustfmt::skip]
fn check_mapping_impl_fields(map: &serde_yaml::Mapping, ctx: &str, file: &Path, out: &mut Vec<LintFinding>) {
    for field in ["implementation", "primary_impl", "source", "module_path"] {
        if let Some(val) = map.get(serde_yaml::Value::String(field.to_string())).and_then(serde_yaml::Value::as_str) {
            if is_test_only_path(val) {
                out.push(mk_finding(file, format!("{ctx}.{field} points to test-only path '{val}'"), "point primary implementation to production code, not tests/ or *_tests.rs"));
            }
        }
    }
}

/// Check one YAML contract string for spec-vs-proof isolation violations.
#[must_use]
#[rustfmt::skip]
pub fn check_yaml_spec_isolation(contract_path: &Path, yaml_str: &str) -> Vec<LintFinding> {
    let Ok(doc) = serde_yaml::from_str::<serde_yaml::Value>(yaml_str) else { return Vec::new(); };
    let mut out = Vec::new();
    if let Some(refs) = doc.get("metadata").and_then(|m| m.get("references")).and_then(serde_yaml::Value::as_sequence) {
        for r in refs.iter().filter_map(serde_yaml::Value::as_str) {
            if is_test_only_path(r) {
                out.push(mk_finding(contract_path, format!("metadata.references cites test-only path '{r}'"), "move test references to falsification_tests or cite production spec/source"));
            }
        }
    }
    if let Some(eqs) = doc.get("equations").and_then(serde_yaml::Value::as_mapping) {
        for (k, v) in eqs {
            if let (Some(name), Some(m)) = (k.as_str(), v.as_mapping()) {
                check_mapping_impl_fields(m, &format!("equations.{name}"), contract_path, &mut out);
            }
        }
    }
    for key in ["bindings", "binding"] {
        if let Some(seq) = doc.get(key).and_then(serde_yaml::Value::as_sequence) {
            for (i, item) in seq.iter().enumerate() {
                if let Some(m) = item.as_mapping() { check_mapping_impl_fields(m, &format!("{key}[{i}]"), contract_path, &mut out); }
            }
        } else if let Some(m) = doc.get(key).and_then(serde_yaml::Value::as_mapping) {
            check_mapping_impl_fields(m, key, contract_path, &mut out);
        }
    }
    out
}

#[rustfmt::skip]
fn is_lean_proof_or_challenge_rel(rel: &str) -> bool {
    rel.starts_with("Proofs/") || rel.contains("/Proofs/") || rel.starts_with("Challenge/") || rel.contains("/Challenge/")
}

#[rustfmt::skip]
fn forbidden_lean_import(line: &str) -> Option<&str> {
    let trimmed = line.split("--").next().unwrap_or("").trim();
    let rest = trimmed.strip_prefix("import ")?.trim();
    let module = rest.split_whitespace().next()?;
    let bad = module.split('.').any(|seg| matches!(seg, "Proofs" | "Proof" | "Challenge"));
    bad.then_some(module)
}

#[rustfmt::skip]
fn collect_lean_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return; };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() { collect_lean_files(&p, out); }
        else if p.extension().and_then(|e| e.to_str()) == Some("lean") { out.push(p); }
    }
}

/// Check `<lean_root>/ProvableContracts/**` spec modules for forbidden imports of `Proofs`/`Challenge`.
/// Explicitly skips `Proofs/` and generated `Challenge/*.lean` (never bans `sorry` in `Challenge/`).
#[must_use]
#[rustfmt::skip]
pub fn check_lean_spec_isolation(lean_root: &Path) -> Vec<LintFinding> {
    let pc_dir = lean_root.join("ProvableContracts");
    if !pc_dir.is_dir() { return Vec::new(); }
    let mut files = Vec::new();
    collect_lean_files(&pc_dir, &mut files);
    files.sort();
    let mut out = Vec::new();
    for path in files {
        let rel = path.strip_prefix(&pc_dir).unwrap_or(&path).to_string_lossy().replace('\\', "/");
        if is_lean_proof_or_challenge_rel(&rel) { continue; }
        let Ok(src) = std::fs::read_to_string(&path) else { continue; };
        for line in src.lines() {
            if let Some(module) = forbidden_lean_import(line) {
                out.push(mk_finding(&path, format!("Lean spec '{rel}' imports proof/challenge module '{module}'"), "remove proof/challenge import from spec module to preserve spec-vs-proof isolation"));
            }
        }
    }
    out
}

/// Run the `spec-isolation` gate across `contract_dir` and optional `lean_dir`.
#[must_use]
#[rustfmt::skip]
pub fn run_spec_isolation_gate(contract_dir: &Path, lean_dir: Option<&Path>) -> (GateResult, Vec<LintFinding>) {
    let start = Instant::now();
    let files = collect_yaml_files(contract_dir);
    let mut findings = Vec::new();
    for file in &files {
        if let Ok(raw) = std::fs::read_to_string(file) {
            findings.extend(check_yaml_spec_isolation(file, &raw));
        }
    }
    if let Some(ld) = lean_dir { findings.extend(check_lean_spec_isolation(ld)); }
    findings.sort_by(|a, b| a.file.cmp(&b.file).then_with(|| a.message.cmp(&b.message)));
    let errors = findings.len();
    let passed = errors == 0;
    let res = GateResult {
        name: GATE.to_string(), passed, skipped: false, verdict: Verdict::from_gate(passed, false),
        duration_ms: start.elapsed().as_millis() as u64,
        detail: GateDetail::Validate { contracts: files.len(), errors, warnings: 0 },
        extra: None,
    };
    (res, findings)
}

#[cfg(test)]
#[path = "spec_isolation_gate_tests.rs"]
mod tests;
