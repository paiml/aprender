//! Stage-0 wire-envelope parser, DFA repo-relative path guard, unified-diff
//! post-image line intersection, and deterministic W3C N-Triples emitter for
//! `QWEN4-CRITIC-001`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

pub const CRITIC_NS: &str = "https://aprender.dev/critic#";
pub const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
pub const XSD_STRING: &str = "http://www.w3.org/2001/XMLSchema#string";
pub const XSD_INTEGER: &str = "http://www.w3.org/2001/XMLSchema#integer";
pub const XSD_DECIMAL: &str = "http://www.w3.org/2001/XMLSchema#decimal";

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CriticReviewReport {
    pub pass: String,
    pub verdict: String,
    pub findings: Vec<Finding>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Finding {
    pub id: String,
    pub file: String,
    pub line_start: u32,
    pub line_end: u32,
    pub severity: String,
    pub claim: String,
    pub invariant_violated: String,
    pub falsification_artifact: FalsificationArtifact,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FalsificationArtifact {
    pub kind: String,
    pub code: String,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CheckpointReceiptInput {
    pub checkpoint_id: String,
    pub ple_sha256: String,
    pub delta_survival_ratio: String,
    pub verified_recall: String,
    pub falsification_precision: String,
    pub clean_false_positive_rate: String,
    pub p95_latency_sec: String,
    pub peak_ram_gib: String,
    pub gpu_cpu_cosine: String,
}

/// Parse the two-segment `<think>\n...\n</think>\n{json}` wire envelope.
pub fn parse_wire_envelope(
    raw: &str,
    high_effort: bool,
) -> Result<(usize, CriticReviewReport), String> {
    let after_open = raw
        .strip_prefix("<think>\n")
        .ok_or_else(|| "missing leading '<think>\\n' delimiter".to_string())?;
    let (think_body, json_tail) = after_open
        .split_once("\n</think>\n")
        .ok_or_else(|| "missing '\\n</think>\\n' delimiter".to_string())?;

    let think_tokens = think_body.split_whitespace().count();
    if high_effort && think_tokens == 0 {
        return Err("empty <think> trace under high reasoning effort".to_string());
    }

    let trimmed_json = json_tail.trim_end_matches(['\n', '\r']);
    if !trimmed_json.starts_with('{') || !trimmed_json.ends_with('}') {
        return Err("trailing prose or markdown fence outside JSON payload".to_string());
    }

    let report: CriticReviewReport = serde_json::from_str(trimmed_json)
        .map_err(|e| format!("strict JSON schema parse error: {e}"))?;
    Ok((think_tokens, report))
}

fn validate_path_segment(seg: &str, raw_path: &str) -> Result<(), String> {
    if seg.is_empty() || seg == "." || seg == ".." {
        return Err(format!("disallowed path component in: {raw_path}"));
    }
    let valid_first = seg
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
    let valid_chars = seg
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
    if !valid_first || !valid_chars {
        return Err(format!("path violates DFA character policy: {raw_path}"));
    }
    Ok(())
}

/// Validate a repo-relative path against traversal, interior `.`/`..`, empty segments,
/// trailing slashes, and DFA ASCII character policy.
pub fn validate_repo_relative_path(raw_path: &str) -> Result<(), String> {
    if raw_path.is_empty() || raw_path.len() > 256 {
        return Err("file path length out of bounds (1..=256)".to_string());
    }
    if raw_path.starts_with('/') || raw_path.ends_with('/') || raw_path.contains('\\') {
        return Err(format!(
            "non-relative, trailing-slash, or backslash path rejected: {raw_path}"
        ));
    }
    for seg in raw_path.split('/') {
        validate_path_segment(seg, raw_path)?;
    }
    Ok(())
}

/// Validate an identifier safe for embedding inside a W3C N-Triples IRI segment.
pub fn validate_iri_token(label: &str, value: &str) -> Result<(), String> {
    if value.is_empty()
        || value == "."
        || value == ".."
        || value.len() > 128
        || !value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(format!("invalid {label} for IRI: {value}"));
    }
    Ok(())
}

/// Validate `commit_sha` (`^[0-9a-f]{7,40}$`) and `model_digest` (`^sha256:[0-9a-f]{64}$`).
pub fn validate_report_provenance(commit_sha: &str, model_digest: &str) -> Result<(), String> {
    let sha_ok = (7..=40).contains(&commit_sha.len())
        && commit_sha
            .chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c));
    if !sha_ok {
        return Err(format!("invalid commit_sha: {commit_sha}"));
    }
    let digest_ok = model_digest
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && is_lower_hex(hex));
    if !digest_ok {
        return Err(format!("invalid model_digest: {model_digest}"));
    }
    Ok(())
}

fn is_lower_hex(s: &str) -> bool {
    s.chars()
        .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
}

fn validate_decimal(label: &str, value: &str) -> Result<(), String> {
    let lexical_ok = !value.is_empty()
        && !value.contains(['e', 'E'])
        && value.parse::<f64>().ok().is_some_and(f64::is_finite);
    if !lexical_ok {
        return Err(format!("invalid decimal {label}: {value}"));
    }
    Ok(())
}

/// Validate receipt metadata and decimal fields before emitting N-Triples.
pub fn validate_receipt(r: &CheckpointReceiptInput) -> Result<(), String> {
    validate_iri_token("checkpoint_id", &r.checkpoint_id)?;
    if r.ple_sha256.len() != 64 || !is_lower_hex(&r.ple_sha256) {
        return Err(format!("invalid ple_sha256: {}", r.ple_sha256));
    }
    validate_decimal("delta_survival_ratio", &r.delta_survival_ratio)?;
    validate_decimal("verified_recall", &r.verified_recall)?;
    validate_decimal("falsification_precision", &r.falsification_precision)?;
    validate_decimal("clean_false_positive_rate", &r.clean_false_positive_rate)?;
    validate_decimal("p95_latency_sec", &r.p95_latency_sec)?;
    validate_decimal("peak_ram_gib", &r.peak_ram_gib)?;
    validate_decimal("gpu_cpu_cosine", &r.gpu_cpu_cosine)?;
    Ok(())
}

fn parse_hunk_new_start(hunk: &str) -> Option<u32> {
    let plus_idx = hunk.find('+')?;
    let after_plus = &hunk[plus_idx + 1..];
    let num_end = after_plus.find([',', ' ']).unwrap_or(after_plus.len());
    after_plus[..num_end].parse::<u32>().ok()
}

struct DiffCursor {
    current_file: Option<String>,
    current_line: u32,
    in_hunk: bool,
}

impl DiffCursor {
    fn step(&mut self, line: &str, allowed: &mut BTreeMap<String, BTreeSet<u32>>) {
        if line.starts_with("diff --git ") || (!self.in_hunk && line == "+++ /dev/null") {
            self.current_file = None;
            self.in_hunk = false;
            return;
        }
        if !self.in_hunk {
            if let Some(rest) = line.strip_prefix("+++ b/") {
                self.current_file = Some(rest.trim().to_string());
                return;
            }
        }
        if let Some(hunk) = line.strip_prefix("@@ ") {
            if let Some(start) = parse_hunk_new_start(hunk) {
                self.current_line = start;
                self.in_hunk = true;
            }
            return;
        }
        if self.in_hunk && (line.starts_with('+') || line.starts_with(' ')) {
            if let Some(ref file) = self.current_file {
                allowed
                    .entry(file.clone())
                    .or_default()
                    .insert(self.current_line);
                self.current_line = self.current_line.saturating_add(1);
            }
        }
    }
}

/// Extract post-image line numbers per file from a unified diff.
pub fn parse_diff_post_image_lines(diff_text: &str) -> BTreeMap<String, BTreeSet<u32>> {
    let mut allowed: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
    let mut cursor = DiffCursor {
        current_file: None,
        current_line: 0,
        in_hunk: false,
    };
    for line in diff_text.lines() {
        cursor.step(line, &mut allowed);
    }
    allowed
}

/// Enforce verdict cardinality, pass/severity/kind closed vocabularies, unique finding IDs,
/// line ranges, path policy, and optional diff-hunk intersection.
pub fn validate_report_semantics(
    report: &CriticReviewReport,
    diff_lines: Option<&BTreeMap<String, BTreeSet<u32>>>,
) -> Result<(), String> {
    if !matches!(
        report.pass.as_str(),
        "contracts" | "concurrency" | "security"
    ) {
        return Err(format!("invalid review pass: {}", report.pass));
    }
    match report.verdict.as_str() {
        "PASS" if !report.findings.is_empty() => {
            return Err("PASS verdict cannot include findings".to_string());
        }
        "BLOCK" if report.findings.is_empty() || report.findings.len() > 3 => {
            return Err("BLOCK verdict requires 1..=3 findings".to_string());
        }
        "PASS" | "BLOCK" => {}
        other => return Err(format!("invalid verdict: {other}")),
    }

    let mut seen_ids = BTreeSet::new();
    for f in &report.findings {
        if !seen_ids.insert(f.id.as_str()) {
            return Err(format!("duplicate finding id: {}", f.id));
        }
        validate_finding(f, diff_lines)?;
    }
    Ok(())
}

fn is_valid_finding_id(id: &str) -> bool {
    id.strip_prefix("F-")
        .is_some_and(|digits| digits.len() == 3 && digits.chars().all(|c| c.is_ascii_digit()))
}

fn validate_finding_fields(f: &Finding) -> Result<(), String> {
    if !is_valid_finding_id(&f.id) {
        return Err(format!("invalid finding id '{}' (expected F-NNN)", f.id));
    }
    validate_repo_relative_path(&f.file)?;
    if !matches!(f.severity.as_str(), "low" | "medium" | "high" | "critical") {
        return Err(format!("invalid severity '{}' in {}", f.severity, f.id));
    }
    if f.invariant_violated.len() < 3 {
        return Err(format!("invariant_violated too short in {}", f.id));
    }
    if f.claim.len() < 10 {
        return Err(format!("claim too short in {}", f.id));
    }
    Ok(())
}

fn validate_finding_artifact_and_range(f: &Finding) -> Result<(), String> {
    if !matches!(
        f.falsification_artifact.kind.as_str(),
        "rust_test" | "shacl_query" | "pmat_rule" | "bashrs_lint"
    ) {
        return Err(format!(
            "invalid artifact kind '{}' in {}",
            f.falsification_artifact.kind, f.id
        ));
    }
    if f.falsification_artifact.code.trim().is_empty() {
        return Err(format!("empty falsification artifact code in {}", f.id));
    }
    if f.line_start == 0 || f.line_start > f.line_end {
        return Err(format!(
            "invalid line range {}..{} in {}",
            f.line_start, f.line_end, f.file
        ));
    }
    Ok(())
}

fn validate_finding(
    f: &Finding,
    diff_lines: Option<&BTreeMap<String, BTreeSet<u32>>>,
) -> Result<(), String> {
    validate_finding_fields(f)?;
    validate_finding_artifact_and_range(f)?;
    let Some(map) = diff_lines else {
        return Ok(());
    };
    let file_lines = map
        .get(&f.file)
        .ok_or_else(|| format!("file '{}' absent from target diff", f.file))?;
    if !(f.line_start..=f.line_end).any(|ln| file_lines.contains(&ln)) {
        return Err(format!(
            "lines {}..{} in '{}' do not intersect diff hunks",
            f.line_start, f.line_end, f.file
        ));
    }
    Ok(())
}

fn escape_nt_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04X}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn triple_uri(subj: &str, pred: &str, obj_uri: &str) -> String {
    format!("<{subj}> <{pred}> <{obj_uri}> .")
}

fn triple_lit(subj: &str, pred: &str, val: &str, dt: &str) -> String {
    format!("<{subj}> <{pred}> \"{}\"^^<{dt}> .", escape_nt_literal(val))
}

/// Emit deterministically sorted W3C N-Triples for a `CriticReviewReport`.
pub fn emit_report_nt(
    report: &CriticReviewReport,
    commit_sha: &str,
    model_digest: &str,
    think_tokens: usize,
) -> Result<String, String> {
    if !matches!(
        report.pass.as_str(),
        "contracts" | "concurrency" | "security"
    ) {
        return Err(format!("invalid review pass: {}", report.pass));
    }
    validate_report_provenance(commit_sha, model_digest)?;
    let mut triples = BTreeSet::new();
    let report_uri = format!("{CRITIC_NS}report/{commit_sha}/{}", report.pass);

    triples.insert(triple_uri(
        &report_uri,
        RDF_TYPE,
        &format!("{CRITIC_NS}ReviewReport"),
    ));
    triples.insert(triple_lit(
        &report_uri,
        &format!("{CRITIC_NS}pass"),
        &report.pass,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &report_uri,
        &format!("{CRITIC_NS}verdict"),
        &report.verdict,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &report_uri,
        &format!("{CRITIC_NS}commitSha"),
        commit_sha,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &report_uri,
        &format!("{CRITIC_NS}modelDigest"),
        model_digest,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &report_uri,
        &format!("{CRITIC_NS}thinkTokenCount"),
        &think_tokens.to_string(),
        XSD_INTEGER,
    ));

    for (idx, f) in report.findings.iter().enumerate() {
        insert_finding_triples(&mut triples, &report_uri, idx, f);
    }

    let mut out = triples.into_iter().collect::<Vec<_>>().join("\n");
    out.push('\n');
    Ok(out)
}

fn insert_finding_triples(
    triples: &mut BTreeSet<String>,
    report_uri: &str,
    idx: usize,
    f: &Finding,
) {
    let f_uri = format!("{report_uri}/finding/{idx}");
    triples.insert(triple_uri(
        report_uri,
        &format!("{CRITIC_NS}hasFinding"),
        &f_uri,
    ));
    triples.insert(triple_uri(&f_uri, RDF_TYPE, &format!("{CRITIC_NS}Finding")));
    triples.insert(triple_lit(
        &f_uri,
        &format!("{CRITIC_NS}findingId"),
        &f.id,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &f_uri,
        &format!("{CRITIC_NS}filePath"),
        &f.file,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &f_uri,
        &format!("{CRITIC_NS}lineStart"),
        &f.line_start.to_string(),
        XSD_INTEGER,
    ));
    triples.insert(triple_lit(
        &f_uri,
        &format!("{CRITIC_NS}lineEnd"),
        &f.line_end.to_string(),
        XSD_INTEGER,
    ));
    triples.insert(triple_lit(
        &f_uri,
        &format!("{CRITIC_NS}severity"),
        &f.severity,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &f_uri,
        &format!("{CRITIC_NS}invariantId"),
        &f.invariant_violated,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &f_uri,
        &format!("{CRITIC_NS}claim"),
        &f.claim,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &f_uri,
        &format!("{CRITIC_NS}artifactKind"),
        &f.falsification_artifact.kind,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &f_uri,
        &format!("{CRITIC_NS}artifactCode"),
        &f.falsification_artifact.code,
        XSD_STRING,
    ));
}

/// Emit deterministically sorted W3C N-Triples for a `CheckpointReceiptInput`.
pub fn emit_receipt_nt(r: &CheckpointReceiptInput) -> Result<String, String> {
    validate_receipt(r)?;
    let mut triples = BTreeSet::new();
    let uri = format!("{CRITIC_NS}checkpoint/{}", r.checkpoint_id);
    triples.insert(triple_uri(
        &uri,
        RDF_TYPE,
        &format!("{CRITIC_NS}CheckpointReceipt"),
    ));
    triples.insert(triple_lit(
        &uri,
        &format!("{CRITIC_NS}pleSha256"),
        &r.ple_sha256,
        XSD_STRING,
    ));
    triples.insert(triple_lit(
        &uri,
        &format!("{CRITIC_NS}deltaSurvivalRatio"),
        &r.delta_survival_ratio,
        XSD_DECIMAL,
    ));
    triples.insert(triple_lit(
        &uri,
        &format!("{CRITIC_NS}verifiedRecall"),
        &r.verified_recall,
        XSD_DECIMAL,
    ));
    triples.insert(triple_lit(
        &uri,
        &format!("{CRITIC_NS}falsificationPrecision"),
        &r.falsification_precision,
        XSD_DECIMAL,
    ));
    triples.insert(triple_lit(
        &uri,
        &format!("{CRITIC_NS}cleanFalsePositiveRate"),
        &r.clean_false_positive_rate,
        XSD_DECIMAL,
    ));
    triples.insert(triple_lit(
        &uri,
        &format!("{CRITIC_NS}p95LatencySec"),
        &r.p95_latency_sec,
        XSD_DECIMAL,
    ));
    triples.insert(triple_lit(
        &uri,
        &format!("{CRITIC_NS}peakRamGib"),
        &r.peak_ram_gib,
        XSD_DECIMAL,
    ));
    triples.insert(triple_lit(
        &uri,
        &format!("{CRITIC_NS}gpuCpuCosine"),
        &r.gpu_cpu_cosine,
        XSD_DECIMAL,
    ));

    let mut out = triples.into_iter().collect::<Vec<_>>().join("\n");
    out.push('\n');
    Ok(out)
}
