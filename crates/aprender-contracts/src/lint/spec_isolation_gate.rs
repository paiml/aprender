//! PV-AXM-03: Hard spec-vs-proof isolation gate for `pv lint`.
use super::{
    finding::LintFinding, gates::collect_yaml_files, rules::RuleSeverity, GateDetail, GateResult,
};
use crate::ontology::verdict::Verdict;
use std::path::{Path, PathBuf};
use std::time::Instant;
/// Gate name under `pv lint`.
pub const GATE: &str = "spec-isolation";
/// Stable rule identifier (Rattle-Rigor Plan v2.0).
pub const RULE_ID: &str = "PV-AXM-03";

#[rustfmt::skip]
fn is_test_only_token(raw_tok: &str) -> bool {
    let tok = raw_tok.trim_matches(|c| matches!(c, '"' | '\'' | '`' | '(')).trim_end_matches([',', ';', '.', ')']);
    if tok.contains("://") || tok.is_empty() { return false; }
    if tok.starts_with("tests::") || tok.contains("::tests::") || tok.ends_with("::tests") { return true; }
    let mut base = tok.split("::").next().unwrap_or(tok);
    while let Some((h, t)) = base.rsplit_once(':') { if !t.is_empty() && t.chars().all(|c| c.is_ascii_digit()) { base = h; } else { break; } }
    let norm = base.replace('\\', "/");
    norm == "tests" || norm.ends_with("/tests") || norm.starts_with("tests/") || norm.contains("/tests/")
        || norm.ends_with("_tests.rs") || norm.ends_with("_test.rs") || norm.ends_with("/tests.rs") || norm == "tests.rs"
}
/// Return `true` when `raw` names a Rust test-only file/module path (`tests/`, `tests::`, `*_test(s).rs`).
#[must_use]
pub fn is_test_only_path(raw: &str) -> bool {
    raw.split_whitespace().any(is_test_only_token)
}
#[rustfmt::skip]
fn mk_finding(file: &Path, message: String, suggestion: &str) -> LintFinding {
    LintFinding::new(RULE_ID, RuleSeverity::Error, message, file.display().to_string()).with_suggestion(suggestion)
}
#[rustfmt::skip]
fn each_yaml_str(val: &serde_yaml::Value, f: &mut impl FnMut(&str)) {
    match val { serde_yaml::Value::String(s) => f(s), serde_yaml::Value::Sequence(seq) => seq.iter().for_each(|i| each_yaml_str(i, f)), serde_yaml::Value::Mapping(m) => m.values().for_each(|v| each_yaml_str(v, f)), _ => {} }
}
#[rustfmt::skip]
fn check_mapping_impl_fields(map: &serde_yaml::Mapping, ctx: &str, file: &Path, out: &mut Vec<LintFinding>) {
    for field in ["implementation", "primary_impl", "source", "module_path"] {
        if let Some(val) = map.get(serde_yaml::Value::String(field.to_string())) {
            each_yaml_str(val, &mut |s| if is_test_only_path(s) {
                out.push(mk_finding(file, format!("{ctx}.{field} points to test-only path '{s}'"), "point primary implementation to production code, not tests/ or *_tests.rs"));
            });
        }
    }
}
#[rustfmt::skip]
fn check_yaml_refs(doc: &serde_yaml::Value, file: &Path, out: &mut Vec<LintFinding>) {
    let Some(refs) = doc.get("metadata").and_then(|m| m.get("references")) else { return; };
    each_yaml_str(refs, &mut |r| if is_test_only_path(r) {
        out.push(mk_finding(file, format!("metadata.references cites test-only path '{r}'"), "move test references to falsification_tests or cite production spec/source"));
    });
}
#[rustfmt::skip]
fn check_yaml_section(doc: &serde_yaml::Value, key: &str, file: &Path, out: &mut Vec<LintFinding>) {
    match doc.get(key) {
        Some(serde_yaml::Value::Sequence(seq)) => for (i, item) in seq.iter().enumerate() {
            if let Some(m) = item.as_mapping() { check_mapping_impl_fields(m, &format!("{key}[{i}]"), file, out); }
        },
        Some(serde_yaml::Value::Mapping(map)) => {
            check_mapping_impl_fields(map, key, file, out);
            for (k, v) in map { if let (Some(n), Some(m)) = (k.as_str(), v.as_mapping()) { check_mapping_impl_fields(m, &format!("{key}.{n}"), file, out); } }
        }
        _ => {}
    }
}
/// Check one YAML contract string for spec-vs-proof isolation violations.
#[must_use]
#[rustfmt::skip]
pub fn check_yaml_spec_isolation(contract_path: &Path, yaml_str: &str) -> Vec<LintFinding> {
    let doc = match serde_yaml::from_str::<serde_yaml::Value>(yaml_str) {
        Ok(d) => d,
        Err(e) => return vec![mk_finding(contract_path, format!("unparseable contract YAML: {e}"), "fix YAML syntax so spec-vs-proof isolation can be verified")],
    };
    let mut out = Vec::new();
    check_yaml_refs(&doc, contract_path, &mut out);
    for key in ["equations", "bindings", "binding"] { check_yaml_section(&doc, key, contract_path, &mut out); }
    out
}
#[rustfmt::skip]
fn is_lean_proof_or_challenge_rel(rel: &str) -> bool {
    rel.starts_with("Proofs/") || rel.contains("/Proofs/") || rel.starts_with("Challenge/") || rel.contains("/Challenge/")
}
#[rustfmt::skip]
fn forbidden_lean_import(line: &str) -> Option<&str> {
    // Lean's module system writes `public import X`, `meta import X`, `import all X`: the modifiers are not the module.
    let words = line.split("--").next().unwrap_or("").split_whitespace();
    let mut it = words.skip_while(|w| matches!(*w, "public" | "private" | "meta"));
    if it.next()? != "import" { return None; }
    let module = it.find(|w| *w != "all")?;
    let bad = module.split('.').any(|seg| matches!(seg, "Proofs" | "Proof" | "Challenge"));
    bad.then_some(module)
}

#[rustfmt::skip]
fn collect_lean_files_with(dir: &Path, out: &mut Vec<PathBuf>, errs: &mut Vec<LintFinding>, rd_fn: &dyn Fn(&Path) -> std::io::Result<Vec<std::io::Result<PathBuf>>>) {
    let entries = match rd_fn(dir) { Ok(v) => v, Err(e) => { errs.push(mk_finding(dir, format!("unreadable Lean directory {}: {e}", dir.display()), "ensure Lean spec directory is readable")); return; } };
    for ent in entries { match ent {
        Err(e) => errs.push(mk_finding(dir, format!("unreadable Lean entry in {}: {e}", dir.display()), "ensure Lean directory entries are readable")),
        Ok(p) if p.is_dir() => collect_lean_files_with(&p, out, errs, rd_fn),
        Ok(p) if p.extension().and_then(|e| e.to_str()) == Some("lean") => out.push(p),
        Ok(_) => {}
    } }
}
#[rustfmt::skip]
fn fs_read_dir_paths(dir: &Path) -> std::io::Result<Vec<std::io::Result<PathBuf>>> { Ok(std::fs::read_dir(dir)?.map(|r| r.map(|e| e.path())).collect()) }

/// Check `<lean_root>/ProvableContracts/**` spec modules for forbidden imports of `Proofs`/`Challenge`.
/// Explicitly skips `Proofs/` and generated `Challenge/*.lean` (never bans `sorry` in `Challenge/`).
#[must_use]
#[rustfmt::skip]
pub fn check_lean_spec_isolation(lean_root: &Path) -> Vec<LintFinding> { check_lean_spec_isolation_with(lean_root, &fs_read_dir_paths) }
#[rustfmt::skip]
fn check_lean_spec_isolation_with(lean_root: &Path, rd_fn: &dyn Fn(&Path) -> std::io::Result<Vec<std::io::Result<PathBuf>>>) -> Vec<LintFinding> {
    let pc_dir = lean_root.join("ProvableContracts");
    if !pc_dir.is_dir() {
        return vec![mk_finding(&pc_dir, format!("Lean spec directory missing: {}", pc_dir.display()), "ensure <lean-dir>/ProvableContracts exists when checking Lean spec isolation")];
    }
    let (mut files, mut out) = (Vec::new(), Vec::new());
    collect_lean_files_with(&pc_dir, &mut files, &mut out, rd_fn);
    files.sort();
    for path in files {
        let rel = path.strip_prefix(&pc_dir).unwrap_or(&path).to_string_lossy().replace('\\', "/");
        if is_lean_proof_or_challenge_rel(&rel) { continue; }
        let src = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => {
                out.push(mk_finding(&path, format!("unreadable/non-UTF-8 Lean spec '{rel}': {e}"), "ensure Lean spec file is valid UTF-8 and readable"));
                continue;
            }
        };
        for line in src.lines() {
            if let Some(module) = forbidden_lean_import(line) {
                out.push(mk_finding(&path, format!("Lean spec '{rel}' imports proof/challenge module '{module}'"), "remove proof/challenge import from spec module to preserve spec-vs-proof isolation"));
            }
        }
    }
    out
}

#[rustfmt::skip]
fn scan_yaml_dir(contract_dir: &Path, files: &mut Vec<PathBuf>, findings: &mut Vec<LintFinding>) {
    if !contract_dir.is_dir() {
        findings.push(mk_finding(contract_dir, format!("contract directory does not exist: {}", contract_dir.display()), "pass an existing contracts directory to spec-isolation"));
        return;
    }
    collect_yaml_files(contract_dir, files);
    for file in files.iter() {
        match std::fs::read_to_string(file) {
            Ok(raw) => findings.extend(check_yaml_spec_isolation(file, &raw)),
            Err(e) => findings.push(mk_finding(file, format!("unreadable/non-UTF-8 contract YAML: {e}"), "ensure contract YAML is valid UTF-8 and readable")),
        }
    }
}

/// Resolve the Lean root from `contract_dir` (checking `crates/aprender-contracts-staging/lean` first, then `lean`).
#[must_use]
#[rustfmt::skip]
pub fn resolve_lean_dir(contract_dir: &Path) -> PathBuf {
    let root = contract_dir.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let staging = root.join("crates/aprender-contracts-staging/lean");
    if staging.is_dir() { staging } else { root.join("lean") }
}
/// Run the `spec-isolation` gate across `contract_dir` and optional `lean_dir`.
#[must_use]
#[rustfmt::skip]
pub fn run_spec_isolation_gate(contract_dir: &Path, lean_dir: Option<&Path>) -> (GateResult, Vec<LintFinding>) {
    let start = Instant::now(); let (mut files, mut findings) = (Vec::new(), Vec::new());
    scan_yaml_dir(contract_dir, &mut files, &mut findings);
    if let Some(ld) = lean_dir { findings.extend(check_lean_spec_isolation(ld)); }
    findings.sort_by(|a, b| a.file.cmp(&b.file).then_with(|| a.message.cmp(&b.message)));
    let errors = findings.len(); let error_messages = findings.iter().map(|f| f.message.clone()).collect();
    let res = GateResult { name: GATE.to_string(), passed: errors == 0, skipped: false, verdict: Verdict::from_gate(errors == 0, false), duration_ms: start.elapsed().as_millis() as u64, detail: GateDetail::Validate { contracts: files.len(), errors, warnings: 0, error_messages }, extra: None };
    (res, findings)
}
#[cfg(test)]
#[path = "spec_isolation_gate_tests.rs"]
mod tests;
