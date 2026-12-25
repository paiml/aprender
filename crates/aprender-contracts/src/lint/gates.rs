//! Gate implementations: validate, audit, score.
//!
//! Each gate runs a specific quality check and returns a `GateResult`
//! plus a list of `LintFinding`s for downstream rendering.
//!
//! Extended gates (verify, enforce) are in `gates_extended.rs`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::audit::audit_contract;
use crate::binding::{parse_binding, BindingRegistry};
use crate::error::{ContractError, Severity};
use crate::schema::{is_contract_yaml, parse_contract, validate_contract, Contract};
use crate::scoring::{score_contract, ContractScore};

use super::finding::LintFinding;
use super::rules::RuleSeverity;
use super::{GateDetail, GateResult, Verdict};

/// What [`load_corpus`] read.
pub(crate) struct Corpus {
    /// `(stem, contract)`, by stem.
    pub contracts: Vec<(String, Contract)>,
    /// `paths[i]` is the file `contracts[i]` was read from.
    pub paths: Vec<PathBuf>,
    /// `(stem, error)` for every file that did not parse, by path.
    pub parse_errors: Vec<(String, String)>,
}

/// Load and parse all YAML contracts from a directory.
///
/// Returns successfully parsed contracts and a list of parse errors.
#[allow(clippy::type_complexity)]
pub(crate) fn load_contracts(dir: &Path) -> (Vec<(String, Contract)>, Vec<(String, String)>) {
    let corpus = load_corpus(dir);
    (corpus.contracts, corpus.parse_errors)
}

/// [`load_contracts`], with the file each contract came from.
pub(crate) fn load_corpus(dir: &Path) -> Corpus {
    let mut parsed: Vec<(PathBuf, (String, Contract))> = Vec::new();
    let mut parse_errors = Vec::new();
    let mut yaml_paths = Vec::new();
    if dir.is_file() {
        // PVL-1 (PMAT-1099): `pv lint <file>` lints THAT file. Before this, a file
        // path was walked with `read_dir`, found nothing, and reported PASS over
        // 0 contracts.
        yaml_paths.push(dir.to_path_buf());
    } else {
        collect_yaml_files(dir, &mut yaml_paths);
    }
    // DETERMINISM: `read_dir` order is unspecified (on ext4 it is a filename-hash
    // order, so it changes when a DIRECTORY IS RENAMED even though no file content
    // changed). Sorting by full path imposes a total order, so everything derived
    // from `yaml_paths` — finding order, per-contract timings, and the order two
    // files sharing a stem are seen in — is a function of the tree's contents only.
    //
    // This alone does NOT make a duplicate stem safe to collapse: the sort key still
    // contains the directory name, so a rename still permutes which copy comes last.
    // Collapsing is handled by refusing ambiguous stems — see `duplicate_stems.rs`.
    yaml_paths.sort();

    for (path, contract) in yaml_paths.iter().zip(read_contracts(&yaml_paths)) {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        match contract {
            Ok(c) => parsed.push((path.clone(), (stem, c))),
            Err(e) => parse_errors.push((stem, e.to_string())),
        }
    }
    // Stable: files sharing a stem stay in path order.
    parsed.sort_by(|a, b| a.1 .0.cmp(&b.1 .0));
    let (paths, contracts) = parsed.into_iter().unzip();
    Corpus {
        contracts,
        paths,
        parse_errors,
    }
}

/// The time gates 1-3 spent on each contract, in contract order: what the per-contract timings report.
pub(crate) struct Spent(Vec<Duration>);

impl Spent {
    pub(crate) fn over(contracts: usize) -> Self {
        Self(vec![Duration::ZERO; contracts])
    }

    /// Run `work` for the contract at `at` and charge its time to it.
    fn charge<R>(&mut self, at: usize, work: impl FnOnce() -> R) -> R {
        let start = Instant::now();
        let out = work();
        self.0[at] += start.elapsed();
        out
    }

    /// Milliseconds per contract, in contract order.
    pub(crate) fn millis(&self) -> impl Iterator<Item = u64> + '_ {
        self.0
            .iter()
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(0))
    }
}

/// [`parse_contract`] of every file, in the order of `files`.
fn read_contracts(files: &[PathBuf]) -> Vec<Result<Contract, ContractError>> {
    crate::par::map(files, |file| parse_contract(file))
}

/// Directories [`collect_yaml_files`] never descends into, at any depth. Named
/// once so the #5291 `unwalked` count and SCHEMA-026 skip exactly what the
/// walker skips. `kaizen/` is not here: those are contracts (`metadata.kind:
/// kaizen`) and count (#5291).
pub const UNWALKED_DIRS: [&str; 4] = ["legacy", "pipelines", "publish-manifests", "quarantine"];

/// Recursively collect `.yaml` contract files, skipping non-contract directories.
///
/// Emits entries in `read_dir` order, which is UNSPECIFIED. Every caller must
/// impose its own total order before deriving a verdict from the result.
pub fn collect_yaml_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let dirname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            // `publish-manifests/` holds PublishManifest artifacts (model
            // ship metadata keyed by `model_id:`), not Contract schemas;
            // validating them here would fail on missing `metadata.` root.
            // `quarantine/` holds contracts ONT-001 ONT-1 pulled OUT of the
            // corpus precisely because they do not parse; walking them would
            // make every gate reject on the files quarantine exists to hold.
            if UNWALKED_DIRS.contains(&dirname) {
                continue;
            }
            collect_yaml_files(&path, out);
        } else if is_contract_yaml(&path) {
            out.push(path);
        }
    }
}

/// Load binding registry from an optional path.
pub(crate) fn load_binding(path: Option<&Path>) -> Option<BindingRegistry> {
    path.and_then(|p| parse_binding(p).ok())
}

pub(crate) fn run_validate_gate(
    contracts: &[(String, Contract)],
    parse_errors: &[(String, String)],
    spent: &mut Spent,
) -> (GateResult, Vec<LintFinding>) {
    let start = Instant::now();
    let mut total_errors = 0usize;
    let mut total_warnings = 0usize;
    let mut error_messages = Vec::new();
    let mut findings = Vec::new();

    for (stem, err) in parse_errors {
        total_errors += 1;
        error_messages.push(format!("Parse error: {err} ({stem}.yaml)"));
        findings.push(
            LintFinding::new(
                "PV-VAL-001",
                RuleSeverity::Error,
                format!("YAML parse error: {err}"),
                format!("contracts/{stem}.yaml"),
            )
            .with_stem(stem.clone()),
        );
    }

    for (at, (stem, contract)) in contracts.iter().enumerate() {
        let violations = spent.charge(at, || validate_contract(contract));
        for v in &violations {
            let sev = match v.severity {
                Severity::Error => {
                    total_errors += 1;
                    error_messages.push(format!("{v} ({stem})"));
                    RuleSeverity::Error
                }
                Severity::Warning => {
                    total_warnings += 1;
                    RuleSeverity::Warning
                }
                Severity::Info => RuleSeverity::Info,
            };
            let rule_id = map_validation_rule(&v.rule);
            findings.push(
                LintFinding::new(
                    rule_id,
                    sev,
                    format!("{}: {}", v.rule, v.message),
                    format!("contracts/{stem}.yaml"),
                )
                .with_stem(stem.clone()),
            );
        }
    }

    let result = GateResult {
        name: "validate".into(),
        passed: total_errors == 0,
        skipped: false,
        verdict: Verdict::from_gate(total_errors == 0, false),
        duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
        detail: GateDetail::Validate {
            contracts: contracts.len() + parse_errors.len(),
            errors: total_errors,
            warnings: total_warnings,
            error_messages,
        },
        extra: None,
    };
    (result, findings)
}

pub(crate) fn run_audit_gate(
    contracts: &[(String, Contract)],
    spent: &mut Spent,
) -> (GateResult, Vec<LintFinding>) {
    let start = Instant::now();
    let mut total_findings = 0usize;
    let mut finding_messages = Vec::new();
    let mut findings = Vec::new();

    for (at, (stem, contract)) in contracts.iter().enumerate() {
        let report = spent.charge(at, || audit_contract(contract));
        for v in &report.violations {
            let sev = match v.severity {
                Severity::Error => {
                    total_findings += 1;
                    finding_messages.push(format!("{v} ({stem})"));
                    RuleSeverity::Error
                }
                Severity::Warning => RuleSeverity::Warning,
                Severity::Info => RuleSeverity::Info,
            };
            let rule_id = map_audit_rule(&v.rule);
            findings.push(
                LintFinding::new(
                    rule_id,
                    sev,
                    format!("{}: {}", v.rule, v.message),
                    format!("contracts/{stem}.yaml"),
                )
                .with_stem(stem.clone()),
            );
        }
    }

    let result = GateResult {
        name: "audit".into(),
        passed: total_findings == 0,
        skipped: false,
        verdict: Verdict::from_gate(total_findings == 0, false),
        duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
        detail: GateDetail::Audit {
            contracts: contracts.len(),
            findings: total_findings,
            finding_messages,
        },
        extra: None,
    };
    (result, findings)
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn run_score_gate(
    contracts: &[(String, Contract)],
    binding: Option<&BindingRegistry>,
    threshold: f64,
    spent: &mut Spent,
) -> (GateResult, Vec<LintFinding>) {
    let start = Instant::now();
    let mut scores: Vec<ContractScore> = Vec::new();
    let mut below_threshold = Vec::new();
    let mut findings = Vec::new();

    for (at, (stem, contract)) in contracts.iter().enumerate() {
        let s = spent.charge(at, || score_contract(contract, binding, stem));
        if s.composite < threshold {
            below_threshold.push(format!(
                "{} — {:.2} (Grade {}, threshold {:.2})",
                stem, s.composite, s.grade, threshold
            ));
            findings.push(
                LintFinding::new(
                    "PV-SCR-001",
                    RuleSeverity::Error,
                    format!(
                        "Score {:.2} (Grade {}) below threshold {:.2}",
                        s.composite, s.grade, threshold
                    ),
                    format!("contracts/{stem}.yaml"),
                )
                .with_stem(stem.clone())
                .with_evidence(format!(
                    "spec={:.2} falsify={:.2} kani={:.2} lean={:.2} bind={:.2}",
                    s.spec_depth,
                    s.falsification_coverage,
                    s.kani_coverage,
                    s.lean_coverage,
                    s.binding_coverage
                )),
            );
        }
        scores.push(s);
    }

    let min_score = scores
        .iter()
        .map(|s| s.composite)
        .fold(f64::INFINITY, f64::min);
    let mean_score = if scores.is_empty() {
        0.0
    } else {
        scores.iter().map(|s| s.composite).sum::<f64>() / scores.len() as f64
    };

    let passed = below_threshold.is_empty();

    let result = GateResult {
        name: "score".into(),
        passed,
        skipped: false,
        verdict: Verdict::from_gate(passed, false),
        duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
        detail: GateDetail::Score {
            contracts: contracts.len(),
            min_score: if scores.is_empty() { 0.0 } else { min_score },
            mean_score,
            threshold,
            below_threshold,
        },
        extra: None,
    };
    (result, findings)
}

/// Map existing validation rule IDs to PV-VAL-NNN catalog IDs.
fn map_validation_rule(rule: &str) -> String {
    match rule {
        "PROVABILITY-001" => "PV-PRV-001".into(),
        r if r.starts_with("SCHEMA-") => match r {
            "SCHEMA-004" => "PV-VAL-004".into(),
            "SCHEMA-005" => "PV-VAL-005".into(),
            "SCHEMA-006" => "PV-VAL-006".into(),
            _ => "PV-VAL-001".into(),
        },
        _ => "PV-VAL-001".into(),
    }
}

/// Map existing audit rule IDs to PV-AUD-NNN catalog IDs.
fn map_audit_rule(rule: &str) -> String {
    if rule.contains("paper") || rule.contains("reference") {
        "PV-AUD-002".into()
    } else if rule.contains("test") || rule.contains("falsification") {
        "PV-AUD-001".into()
    } else if rule.contains("domain") {
        "PV-AUD-004".into()
    } else if rule.contains("tolerance") {
        "PV-AUD-005".into()
    } else {
        "PV-AUD-003".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contracts_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts")
    }

    fn spent_on(contracts: &[(String, Contract)]) -> Spent {
        Spent::over(contracts.len())
    }

    /// Each contract keeps the file it was read from, also when two files share a stem, and each gate charges the
    /// contract it judged.
    #[test]
    fn load_corpus_pairs_every_contract_with_its_file_and_time() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        for (sub, stem, about) in [("a", "z", "one"), ("b", "k", "two"), ("c", "z", "three")] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
            let text = format!("metadata:\n  version: \"1.0.0\"\n  description: {about}\n");
            std::fs::write(dir.join(sub).join(format!("{stem}.yaml")), text).unwrap();
        }
        std::fs::write(dir.join("bad.yaml"), "not: valid: yaml: {{{{").unwrap();
        let corpus = load_corpus(dir);
        let got: Vec<(&str, &Path, &str)> = corpus
            .contracts
            .iter()
            .zip(&corpus.paths)
            .map(|((stem, c), path)| {
                let rel = path.strip_prefix(dir).unwrap();
                (stem.as_str(), rel, c.metadata.description.as_str())
            })
            .collect();
        assert_eq!(
            got,
            [
                ("k", Path::new("b/k.yaml"), "two"),
                ("z", Path::new("a/z.yaml"), "one"),
                ("z", Path::new("c/z.yaml"), "three"),
            ]
        );
        assert_eq!(corpus.parse_errors.len(), 1);

        let mut spent = Spent::over(2);
        spent.charge(1, || std::thread::sleep(Duration::from_millis(2)));
        spent.charge(1, || std::thread::sleep(Duration::from_millis(2)));
        let ms: Vec<u64> = spent.millis().collect();
        assert!(ms[0] == 0 && ms[1] >= 4, "{ms:?}");
    }

    /// The corpus readers, one file after another: what they must return whatever the threads do.
    #[test]
    fn corpus_readers_equal_reading_the_files_in_turn() {
        let t = tempfile::tempdir().unwrap();
        let mut files = Vec::new();
        for i in 0..120 {
            let p = t.path().join(format!("c{i:03}.yaml"));
            let body: Vec<u8> = match i % 6 {
                0 => format!("metadata: {{version: '{i}', description: d}}\n").into_bytes(),
                1 => format!("metadata: {{version: '{i}'}}\nk: 1\nk: 2\n").into_bytes(),
                2 => b"metadata: {version\n".to_vec(),
                3 => vec![0xff, 0xfe],
                4 => Vec::new(),
                _ => format!("- {i}\n").into_bytes(),
            };
            if i % 30 != 29 {
                std::fs::write(&p, body).unwrap(); // the rest are files that are not there
            }
            files.push(p);
        }
        let contract = |r: &Result<Contract, ContractError>| match r {
            Ok(c) => format!("{c:?}"),
            Err(e) => format!("{e:?} {e}"),
        };
        for n in [0, 1, 5, 120] {
            let files = &files[..n];
            let got: Vec<String> = read_contracts(files).iter().map(contract).collect();
            let want: Vec<String> = files.iter().map(|f| contract(&parse_contract(f))).collect();
            assert_eq!(got, want);
        }
        let ok = read_contracts(&files).iter().flatten().count();
        assert!(
            (20..100).contains(&ok),
            "both outcomes must occur, {ok} parsed"
        );
    }

    #[test]
    fn load_contracts_real() {
        let (contracts, errors) = load_contracts(&contracts_dir());
        assert!(contracts.len() > 100, "Expected 100+ contracts");
        assert!(errors.is_empty(), "No parse errors expected: {errors:?}");
    }

    #[test]
    fn load_contracts_empty_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let (contracts, errors) = load_contracts(tmp.path());
        assert!(contracts.is_empty());
        assert!(errors.is_empty());
    }

    #[test]
    fn load_contracts_reports_parse_errors() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("bad.yaml"), "not: valid: yaml: {{{{").unwrap();
        let (contracts, errors) = load_contracts(tmp.path());
        assert!(contracts.is_empty());
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].0, "bad");
    }

    #[test]
    fn validate_gate_fails_on_parse_errors() {
        let parse_errors = vec![("bad".into(), "invalid YAML".into())];
        let (result, findings) = run_validate_gate(&[], &parse_errors, &mut Spent::over(0));
        assert!(!result.passed);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].rule_id, "PV-VAL-001");
        assert!(findings[0].message.contains("parse error"));
    }

    #[test]
    fn validate_gate_passes() {
        let (contracts, errors) = load_contracts(&contracts_dir());
        let (result, _findings) = run_validate_gate(&contracts, &errors, &mut spent_on(&contracts));
        assert!(result.passed);
    }

    #[test]
    fn audit_gate_passes() {
        let (contracts, _) = load_contracts(&contracts_dir());
        let (result, _findings) = run_audit_gate(&contracts, &mut spent_on(&contracts));
        assert!(result.passed);
    }

    #[test]
    fn score_gate_passes_zero_threshold() {
        let (contracts, _) = load_contracts(&contracts_dir());
        let (result, findings) = run_score_gate(&contracts, None, 0.0, &mut spent_on(&contracts));
        assert!(result.passed);
        assert!(findings.is_empty());
    }

    #[test]
    fn score_gate_fails_high_threshold() {
        let (contracts, _) = load_contracts(&contracts_dir());
        let (result, findings) = run_score_gate(&contracts, None, 0.99, &mut spent_on(&contracts));
        assert!(!result.passed);
        assert!(!findings.is_empty());
        assert!(findings.iter().all(|f| f.rule_id == "PV-SCR-001"));
    }

    #[test]
    fn map_validation_rules() {
        assert_eq!(map_validation_rule("PROVABILITY-001"), "PV-PRV-001");
        assert_eq!(map_validation_rule("SCHEMA-001"), "PV-VAL-001");
        assert_eq!(map_validation_rule("SCHEMA-004"), "PV-VAL-004");
        assert_eq!(map_validation_rule("SCHEMA-005"), "PV-VAL-005");
        assert_eq!(map_validation_rule("SCHEMA-006"), "PV-VAL-006");
        assert_eq!(map_validation_rule("SCHEMA-999"), "PV-VAL-001");
        assert_eq!(map_validation_rule("UNKNOWN"), "PV-VAL-001");
    }

    #[test]
    fn map_audit_rules() {
        assert_eq!(map_audit_rule("missing paper reference"), "PV-AUD-002");
        assert_eq!(map_audit_rule("no falsification test"), "PV-AUD-001");
        assert_eq!(map_audit_rule("missing domain"), "PV-AUD-004");
        assert_eq!(map_audit_rule("no tolerance"), "PV-AUD-005");
        assert_eq!(map_audit_rule("other issue"), "PV-AUD-003");
    }
}
