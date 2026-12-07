//! Verify documented consumer read-contract models against captured Apache Jena
//! SHACL 5.6.0 fixtures, verify recorded fixture provenance metadata (recorded
//! command, version output, date, per-case `--shapes`/`--data` pairing, and
//! SHA-256 digests), and validate the Markdown table structure in
//! `docs/audits/pvshacl-d0-consumer-audit.md` (`aprender#8039`).
//!
//! **Scope caveats:**
//! - The helper functions in this file (`says_conforms_true`,
//!   `consumer_c_two_space_conforms`, `consumer_b_severity_judge`) **model**
//!   the documented read contracts of external consumers; they do **not**
//!   execute or test the real external consumer scripts. A change to an
//!   external consumer will not fail these tests, and helper return values do
//!   not exercise real process exit codes or stdout/stderr stream separation.
//! - `validate_audit_doc` checks only Markdown table structure, caveats,
//!   absence of absolute filesystem paths, and the presence of documented
//!   literal pattern strings in the audit doc; it does not prove that any
//!   external consumer actually uses those patterns.
//! - Exit-code and stream cells in `PROVENANCE.md` are recorded capture
//!   metadata checked for format/consistency, not measured from a capture log.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use regex::Regex;
use sha2::{Digest, Sha256};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/aprender-contracts lives two levels below workspace root")
        .to_path_buf()
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pvshacl-d0")
}

fn fixture_bytes(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    let bytes =
        std::fs::read(&p).unwrap_or_else(|e| panic!("missing fixture {}: {e}", p.display()));
    assert!(!bytes.is_empty(), "empty fixture {}", p.display());
    bytes
}

fn fixture(name: &str) -> String {
    let p = fixture_dir().join(name);
    let content = std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("missing fixture {}: {e}", p.display()));
    assert!(!content.trim().is_empty(), "empty fixture {}", p.display());
    content
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Contract model for `consumer-A` primary gate and `consumer-B` standard gate
/// conforms checks. Models the documented regex only; does not invoke real
/// external consumer scripts.
fn says_conforms_true(report: &str) -> bool {
    let re = Regex::new(r"sh:conforms  *true").expect("valid regex");
    re.is_match(report)
}

/// Contract model for `consumer-C` strict two-space conforms check
/// (`sh:conforms  true`). Models the documented contract only; does not invoke
/// real external consumer scripts.
fn consumer_c_two_space_conforms(report: &str) -> Result<bool, &'static str> {
    if !report.contains("sh:conforms") {
        return Err("no sh:conforms");
    }
    Ok(report.contains("sh:conforms  true"))
}

/// Contract model for `consumer-B` line-oriented key extraction after a
/// predicate token. Models the documented parser only; does not invoke real
/// external consumer scripts.
fn after_key(line: &str, key: &str) -> Option<String> {
    let at = line
        .match_indices(key)
        .filter(|(i, _)| line[i + key.len()..].starts_with(' '))
        .last()?
        .0;
    let rest = line[at + key.len()..].trim_start_matches(' ');
    let rest = rest
        .strip_suffix(';')
        .map_or(rest, |r| r.trim_end_matches(' '));
    Some(rest.to_string())
}

/// Contract model for `consumer-B` advisory-warning gate (`--fail-on violation`).
/// Returns `(modeled_exit_code, extracted_rows)`. This models the documented
/// contract against static report strings and does not run the real consumer
/// process or verify real exit codes / streams. Carrying `focus` and `msg`
/// across lines without resetting between result blocks intentionally mirrors
/// `consumer-B`'s line-oriented parser (which requires each `sh:ValidationResult`
/// block to emit `sh:focusNode` and `sh:resultMessage` before `sh:resultSeverity`).
fn consumer_b_severity_judge(report: &str) -> (i32, Vec<(String, String, String)>) {
    if report.is_empty() || !report.contains("sh:conforms") {
        return (2, Vec::new());
    }
    if says_conforms_true(report) {
        return (0, Vec::new());
    }
    let violations = report
        .lines()
        .filter(|l| l.contains("sh:Violation"))
        .count();
    let warnings = report.lines().filter(|l| l.contains("sh:Warning")).count();
    let extract = |want: &str| {
        let (mut focus, mut msg) = (String::new(), String::new());
        let mut rows = Vec::new();
        for line in report.lines() {
            if let Some(f) = after_key(line, "sh:focusNode") {
                focus = f;
            }
            if let Some(m) = after_key(line, "sh:resultMessage") {
                msg = m;
            }
            if line.contains("sh:resultSeverity") && line.contains(want) {
                rows.push((want.to_string(), focus.clone(), msg.clone()));
            }
        }
        rows
    };
    if violations == 0 && warnings > 0 {
        return (0, extract("Warning"));
    }
    let mut rows = extract("Violation");
    if warnings > 0 {
        rows.extend(extract("Warning"));
    }
    (1, rows)
}

/// Extract the Markdown body belonging to a level-2 section (`## <prefix>...`)
/// up to the next `## ` heading or EOF.
fn extract_section<'a>(doc: &'a str, heading_prefix: &str) -> Option<&'a str> {
    let mut start = None;
    let mut offset = 0usize;
    for line in doc.split_inclusive('\n') {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if let Some(body_start) = start {
            if trimmed.starts_with("## ") {
                return Some(&doc[body_start..offset]);
            }
        } else if trimmed.starts_with(heading_prefix) {
            start = Some(offset + line.len());
        }
        offset += line.len();
    }
    start.map(|s| &doc[s..])
}

/// Split a Markdown pipe-delimited row (`| a | b |`) into trimmed cell strings,
/// respecting escaped pipes (`\|`) inside cells.
fn split_markdown_row(line: &str) -> Option<Vec<String>> {
    let trimmed = line.trim();
    if trimmed.len() < 2 || !trimmed.starts_with('|') || !trimmed.ends_with('|') {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut cells = Vec::new();
    let mut current = String::new();
    let mut chars = inner.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'|') {
            current.push('|');
            chars.next();
        } else if c == '|' {
            cells.push(current.trim().to_string());
            current.clear();
        } else {
            current.push(c);
        }
    }
    cells.push(current.trim().to_string());
    Some(cells)
}

fn is_separator_row(cells: &[String]) -> bool {
    !cells.is_empty()
        && cells.iter().all(|c| {
            let s = c.trim_matches(':');
            s.len() >= 3 && s.chars().all(|ch| ch == '-')
        })
}

fn collect_table_rows(
    lines: &[&str],
    start: usize,
    expected_cols: usize,
) -> Result<Vec<Vec<String>>, String> {
    let mut rows = Vec::new();
    for line in &lines[start..] {
        let Some(row) = split_markdown_row(line) else {
            break;
        };
        if row.len() != expected_cols {
            return Err(format!(
                "table row column count mismatch: expected {expected_cols}, got {} in line: {line}",
                row.len(),
            ));
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Err("markdown table has header but zero data rows".to_string());
    }
    Ok(rows)
}

/// Parse the first Markdown table in `section`, returning `(headers, rows)`.
fn parse_first_table(section: &str) -> Result<(Vec<String>, Vec<Vec<String>>), String> {
    let lines: Vec<&str> = section.lines().collect();
    for i in 0..lines.len().saturating_sub(1) {
        let (Some(header), Some(sep)) = (
            split_markdown_row(lines[i]),
            split_markdown_row(lines[i + 1]),
        ) else {
            continue;
        };
        if header.len() == sep.len() && is_separator_row(&sep) {
            let rows = collect_table_rows(&lines, i + 2, header.len())?;
            return Ok((header, rows));
        }
    }
    Err("no valid markdown table found in section".to_string())
}

fn strip_md_code(cell: &str) -> &str {
    cell.trim().trim_matches('*').trim_matches('`').trim()
}

fn is_path_seg_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')
}

fn is_url_terminator(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            b'"' | b'\'' | b'`' | b'<' | b'>' | b')' | b']' | b'}' | b',' | b';' | b'|' | b'*'
        )
}

fn is_scheme_boundary(text: &str, i: usize) -> (bool, bool) {
    if i == 0 {
        return (true, false);
    }
    let bytes = text.as_bytes();
    if bytes[i - 1] == b'_' {
        let mut j = i - 1;
        while j > 0 && bytes[j - 1] == b'_' {
            j -= 1;
        }
        let ok = j == 0 || !bytes[j - 1].is_ascii_alphanumeric();
        return (ok, ok);
    }
    (!bytes[i - 1].is_ascii_alphanumeric(), false)
}

fn is_path_boundary(text: &str, i: usize) -> (bool, bool) {
    if i == 0 {
        return (true, false);
    }
    let mut check_idx = i;
    if text.as_bytes()[check_idx - 1] == b'\\' {
        check_idx -= 1;
        if check_idx == 0 {
            return (true, false);
        }
    }
    let Some(prev) = text[..check_idx].chars().next_back() else {
        return (true, false);
    };
    if prev == '_' {
        let bytes = text.as_bytes();
        let mut j = check_idx - 1;
        while j > 0 && bytes[j - 1] == b'_' {
            j -= 1;
        }
        let ok = j == 0 || !bytes[j - 1].is_ascii_alphanumeric();
        return (ok, ok);
    }
    let ok = prev.is_whitespace()
        || matches!(
            prev,
            '"' | '\''
                | '`'
                | '('
                | '['
                | '{'
                | '='
                | ','
                | ';'
                | '|'
                | ':'
                | '*'
                | ']'
                | '>'
                | '<'
        );
    (ok, false)
}

fn skip_closing_xml_tag(rest: &str) -> Option<usize> {
    let after = rest.strip_prefix("</")?;
    let bytes = after.as_bytes();
    let first = *bytes.first()?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    let mut k = 1;
    while k < bytes.len()
        && (bytes[k].is_ascii_alphanumeric() || matches!(bytes[k], b'.' | b'_' | b'-' | b':'))
    {
        k += 1;
    }
    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
        k += 1;
    }
    if bytes.get(k) == Some(&b'>') {
        Some(2 + k + 1)
    } else {
        None
    }
}

fn skip_http_url(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    let prefix_len = if bytes
        .get(..8)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"https://"))
    {
        8
    } else if bytes
        .get(..7)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"http://"))
    {
        7
    } else {
        return None;
    };
    let first = *bytes.get(prefix_len)?;
    if first == b'/' || is_url_terminator(first) {
        return None;
    }
    let mut k = prefix_len + 1;
    while k < bytes.len() && !is_url_terminator(bytes[k]) {
        k += 1;
    }
    Some(k)
}

fn skip_urn_iri(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    if !bytes
        .get(..4)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"urn:"))
    {
        return None;
    }
    let mut k = 4;
    if k >= bytes.len() || !bytes[k].is_ascii_alphanumeric() {
        return None;
    }
    k += 1;
    while k < bytes.len() && (bytes[k].is_ascii_alphanumeric() || bytes[k] == b'-') {
        k += 1;
    }
    if bytes.get(k) != Some(&b':') {
        return None;
    }
    k += 1;
    let first_nss = *bytes.get(k)?;
    if first_nss == b'/' || is_url_terminator(first_nss) {
        return None;
    }
    k += 1;
    while k < bytes.len() && !is_url_terminator(bytes[k]) {
        k += 1;
    }
    Some(k)
}

fn scan_until_url_terminator(bytes: &[u8], mut k: usize) -> usize {
    while k < bytes.len() && !is_url_terminator(bytes[k]) {
        k += 1;
    }
    k
}

fn match_file_url_end(bytes: &[u8]) -> Option<usize> {
    let after = &bytes[5..];
    if after.starts_with(b"//") {
        let mut k = 7;
        while k < bytes.len() && bytes[k] != b'/' && !is_url_terminator(bytes[k]) {
            k += 1;
        }
        if bytes.get(k) != Some(&b'/') {
            return None;
        }
        return Some(scan_until_url_terminator(bytes, k + 1));
    }
    let first = *after.first()?;
    let valid_start = first == b'/'
        || first.is_ascii_alphanumeric()
        || matches!(first, b'.' | b'_' | b'-' | b'~');
    valid_start.then(|| scan_until_url_terminator(bytes, 6))
}

fn match_file_url(rest: &str, trim_underscores: bool) -> Option<&str> {
    let bytes = rest.as_bytes();
    if !bytes
        .get(..5)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"file:"))
    {
        return None;
    }
    let end = match_file_url_end(bytes)?;
    let matched = &rest[..end];
    if trim_underscores {
        let trimmed = matched.trim_end_matches('_');
        return (trimmed.len() > 5).then_some(trimmed);
    }
    Some(matched)
}

fn match_path_tail(after_prefix: &str) -> Option<usize> {
    let bytes = after_prefix.as_bytes();
    let mut k = 0;
    let mut has_seg_core = false;
    while k < bytes.len() && is_path_seg_byte(bytes[k]) {
        if bytes[k].is_ascii_alphanumeric() || bytes[k] == b'_' {
            has_seg_core = true;
        }
        k += 1;
    }
    if !has_seg_core {
        return None;
    }
    while k < bytes.len() && bytes[k] == b'/' {
        k += 1;
        while k < bytes.len() && is_path_seg_byte(bytes[k]) {
            k += 1;
        }
    }
    Some(k)
}

fn match_prefixed_path<'a>(text: &'a str, i: usize, prefix_len: usize) -> Option<&'a str> {
    let (is_boundary, trim_underscores) = is_path_boundary(text, i);
    if !is_boundary {
        return None;
    }
    let rest = &text[i..];
    let tail_len = match_path_tail(&rest[prefix_len..])?;
    let matched = &rest[..prefix_len + tail_len];
    if !trim_underscores {
        return Some(matched);
    }
    let trimmed = matched.trim_end_matches('_');
    (trimmed.len() > prefix_len).then_some(trimmed)
}

enum ScanStep<'a> {
    Skip(usize),
    Found(&'a str),
    Advance,
}

fn scan_at<'a>(text: &'a str, i: usize) -> ScanStep<'a> {
    let rest = &text[i..];
    if let Some(len) = skip_closing_xml_tag(rest) {
        return ScanStep::Skip(len);
    }
    let (scheme_boundary, scheme_underscore) = is_scheme_boundary(text, i);
    if scheme_boundary {
        if let Some(len) = skip_http_url(rest).or_else(|| skip_urn_iri(rest)) {
            return ScanStep::Skip(len);
        }
        if let Some(found) = match_file_url(rest, scheme_underscore) {
            return ScanStep::Found(found);
        }
    }
    let prefix_len = rest
        .starts_with("~/")
        .then_some(2)
        .or_else(|| rest.starts_with('/').then_some(1));
    if let Some(found) = prefix_len.and_then(|n| match_prefixed_path(text, i, n)) {
        return ScanStep::Found(found);
    }
    ScanStep::Advance
}

/// Return the first absolute filesystem path, home-relative (`~/...`) path,
/// or `file:` URL with a path in `text`, if any.
///
/// Matches `/...` and `~/...` tokens starting at beginning of text,
/// whitespace, or delimiters (including quotes, backticks, parentheses,
/// brackets, colons like `path:/...` and `cwd:/...`, Markdown emphasis `*`/`_`
/// and escaped `*\/...*`, and `]`/`>`), as well as any `file:` URL carrying a
/// path (`file:///...`, `<file:///...>`, `file://host/...`, `file:/...`,
/// `file:rel/...`). `http(s)` URLs, `urn:` IRIs, prefixed IRIs, closing XML
/// tags (`</tag>`), relative paths (`crates/a/b`), and prose slashes
/// (`stdout/stderr`, `` `SPO`/`POS` ``) are not matched.
fn find_absolute_filesystem_path(text: &str) -> Option<&str> {
    let mut i = 0usize;
    while i < text.len() {
        match scan_at(text, i) {
            ScanStep::Skip(len) => i += len,
            ScanStep::Found(found) => return Some(found),
            ScanStep::Advance => i += text[i..].chars().next().map_or(1, char::len_utf8),
        }
    }
    None
}

/// Reject any text containing an absolute filesystem path token.
fn reject_absolute_filesystem_paths(text: &str, label: &str) -> Result<(), String> {
    if let Some(found) = find_absolute_filesystem_path(text) {
        return Err(format!(
            "{label} must not contain absolute filesystem path `{found}`"
        ));
    }
    Ok(())
}

#[derive(Default)]
struct Section1Coverage {
    saw_a: bool,
    saw_b: bool,
    saw_c: bool,
    saw_stdout: bool,
    saw_merged: bool,
    saw_version_smoke: bool,
    saw_b_advisory_violation: bool,
    saw_c_two_space: bool,
}

fn check_section1_row(row: &[String], cov: &mut Section1Coverage) -> Result<(), String> {
    let consumer = &row[0];
    let stream = strip_md_code(&row[1]);
    let exit_col = &row[2];
    let parse_col = &row[3];
    let fail_on = strip_md_code(&row[4]);

    cov.saw_a |= consumer.contains("consumer-A");
    cov.saw_b |= consumer.contains("consumer-B");
    cov.saw_c |= consumer.contains("consumer-C");
    match stream {
        "stdout" => cov.saw_stdout = true,
        "stderr" => {}
        "stdout+stderr" => cov.saw_merged = true,
        _ => {
            return Err(format!(
                "Section 1 row has invalid Stream value `{stream}` (expected stdout, stderr, or stdout+stderr): {row:?}"
            ));
        }
    }
    if exit_col.is_empty() || parse_col.is_empty() {
        return Err(format!("Section 1 row has empty contract cell: {row:?}"));
    }
    if !matches!(fail_on, "any" | "violation" | "n/a") {
        return Err(format!(
            "Section 1 row has invalid Locked --fail-on value `{fail_on}`: {row:?}"
        ));
    }
    // Document-presence checks only (verifies the doc retains these
    // documented literal strings, not that external consumers run them).
    cov.saw_version_smoke |= consumer.contains("consumer-A")
        && parse_col.contains("Apache Jena SHACL version 5.6.0")
        && parse_col.contains("sh:conforms[[:space:]]+false;");
    cov.saw_b_advisory_violation |= consumer.contains("consumer-B")
        && fail_on == "violation"
        && parse_col.contains("sh:resultSeverity")
        && parse_col.contains("violations == 0 && warnings > 0")
        && parse_col.contains("exits `0`")
        && parse_col.contains("violations > 0")
        && parse_col.contains("exits `1`");
    cov.saw_c_two_space |=
        consumer.contains("consumer-C") && parse_col.contains("sh:conforms  true");
    Ok(())
}

fn validate_section1_coverage(cov: &Section1Coverage) -> Result<(), String> {
    let checks = [
        (
            cov.saw_a && cov.saw_b && cov.saw_c,
            "Section 1 table must include consumer-A, consumer-B, and consumer-C rows",
        ),
        (
            cov.saw_stdout && cov.saw_merged,
            "Section 1 table must include both stdout and stdout+stderr stream contracts",
        ),
        (
            cov.saw_version_smoke,
            "Section 1 table missing consumer-A version/smoke-check row",
        ),
        (
            cov.saw_b_advisory_violation,
            "Section 1 table missing consumer-B --fail-on violation advisory row",
        ),
        (
            cov.saw_c_two_space,
            "Section 1 table missing consumer-C exact two-space sh:conforms row",
        ),
    ];
    for (ok, msg) in checks {
        if !ok {
            return Err(msg.into());
        }
    }
    Ok(())
}

fn find_section1_row<'a>(rows: &'a [Vec<String>], needle: &str) -> Result<&'a [String], String> {
    rows.iter()
        .find(|r| r[0].contains(needle))
        .map(Vec::as_slice)
        .ok_or_else(|| format!("Section 1 table missing expected row `{needle}`"))
}

fn require_exit_tokens(row: &[String], tokens: &[&str]) -> Result<(), String> {
    let exit_col = &row[2];
    for token in tokens {
        if !exit_col.contains(token) {
            return Err(format!(
                "Section 1 row `{}` exit contract missing `{token}`: `{exit_col}`",
                row[0]
            ));
        }
    }
    Ok(())
}

fn validate_section1_exit_contracts(sec1: &str, rows: &[Vec<String>]) -> Result<(), String> {
    if !sec1.contains("validator exit lattice")
        || !["`0`", "`1`", "`2`", "`3`"]
            .iter()
            .all(|c| sec1.contains(c))
    {
        return Err("Section 1 must define the pv shacl validate exit lattice (0, 1, 2, 3)".into());
    }
    if sec1.contains("stricter `--fail-on violation`") || !sec1.contains("more permissive") {
        return Err(
            "Section 1 must describe `--fail-on violation` as more permissive than default `any`, not stricter".into(),
        );
    }

    let row_exit_specs: &[(&str, &[&str])] = &[
        ("primary gate, Jena arm", &["Validator exit code ignored"]),
        (
            "primary gate, `pv` arm",
            &[
                "Validator `0` -> gate exits `0`",
                "`1` -> gate exits `1`",
                "exit `2`",
                "exit `3`",
                "gate exits `2`",
                "exits `3`",
            ],
        ),
        ("TSV query caller", &["non-SHACL", "exits `1`", "`2`"]),
        ("shape-check caller", &["Validator exit code ignored"]),
        ("version & smoke-check caller", &["exit `0`"]),
        (
            "parity-check caller",
            &["rc <= 1", "NOT_MEASURED", "exits `3`", "exits `2`"],
        ),
        ("standard gate", &["Validator exit code ignored"]),
        ("advisory-warning gate", &["Validator exit code ignored"]),
        ("integration test caller", &["Validator exit code ignored"]),
        ("N-Triples caller", &["Non-SHACL", "not_run"]),
        (
            "strict two-space gate",
            &[
                "Jena",
                "non-zero exit -> gate exits `2`",
                "`pv`",
                "`>= 2`",
                "-> gate exits `2`",
            ],
        ),
        ("validation test harness", &["Validator exit code ignored"]),
    ];
    for (row_key, tokens) in row_exit_specs {
        let row = find_section1_row(rows, row_key)?;
        require_exit_tokens(row, tokens)?;
    }
    Ok(())
}

fn validate_section1_consumers(doc: &str) -> Result<(), String> {
    let sec1 =
        extract_section(doc, "## 1.").ok_or_else(|| "missing Section 1 (## 1.)".to_string())?;
    let (s1_headers, s1_rows) =
        parse_first_table(sec1).map_err(|e| format!("Section 1 table error: {e}"))?;
    if s1_headers.len() != 5 {
        return Err(format!(
            "Section 1 expected 5 columns, got {}",
            s1_headers.len()
        ));
    }
    if s1_headers[0] != "Consumer & Caller Pattern"
        || s1_headers[1] != "Stream"
        || !s1_headers[2].contains("Exit Code")
        || !s1_headers[4].contains("--fail-on")
    {
        return Err(format!("Section 1 unexpected headers: {s1_headers:?}"));
    }
    if s1_rows.len() < 12 {
        return Err(format!(
            "Section 1 expected at least 12 consumer rows, got {}",
            s1_rows.len()
        ));
    }

    let mut cov = Section1Coverage::default();
    for row in &s1_rows {
        check_section1_row(row, &mut cov)?;
    }
    validate_section1_coverage(&cov)?;
    validate_section1_exit_contracts(sec1, &s1_rows)
}

fn validate_section3_budget(doc: &str) -> Result<(), String> {
    let sec3 =
        extract_section(doc, "## 3.").ok_or_else(|| "missing Section 3 (## 3.)".to_string())?;
    let (s3_headers, s3_rows) =
        parse_first_table(sec3).map_err(|e| format!("Section 3 table error: {e}"))?;
    if s3_headers.len() != 4 {
        return Err(format!(
            "Section 3 expected 4 columns, got {}",
            s3_headers.len()
        ));
    }
    for row in &s3_rows {
        if !row[3].contains("NM") {
            return Err(format!(
                "Section 3 budget row must be marked NM (design target only): {row:?}"
            ));
        }
    }
    let has_single_run_target = s3_rows.iter().any(|r| {
        r[1].contains("500,000 triples")
            && r[2].contains("100,000 blank nodes")
            && r[3].contains("NM")
    });
    let has_stress_ceiling = s3_rows.iter().any(|r| {
        r[1].contains("1,000,000 triples")
            && r[2].contains("200,000 blank nodes")
            && r[3].contains("NM")
    });
    if !has_single_run_target || !has_stress_ceiling {
        return Err(
            "Section 3 table must state 500k/100k and 1M/200k budgets as NM targets".into(),
        );
    }
    Ok(())
}

fn validate_section4_features(doc: &str) -> Result<(), String> {
    let sec4 =
        extract_section(doc, "## 4.").ok_or_else(|| "missing Section 4 (## 4.)".to_string())?;
    let (s4_headers, s4_rows) =
        parse_first_table(sec4).map_err(|e| format!("Section 4 table error: {e}"))?;
    if s4_headers.len() != 4 {
        return Err(format!(
            "Section 4 expected 4 columns, got {}",
            s4_headers.len()
        ));
    }
    for required_feature in [
        "owl:imports",
        "sh:shapesGraph",
        "rdfs:subClassOf",
        "sh:prefixes",
        "sh:Warning",
    ] {
        if !s4_rows.iter().any(|r| r[0].contains(required_feature)) {
            return Err(format!(
                "Section 4 table missing feature row `{required_feature}`"
            ));
        }
    }
    for row in &s4_rows {
        if !row[1].contains("NM") {
            return Err(format!(
                "Section 4 row must mark external corpus counts as NM: {row:?}"
            ));
        }
        if (row[0].contains("owl:imports") || row[0].contains("sh:shapesGraph"))
            && !row[3].contains("exit code 3")
        {
            return Err(format!(
                "Section 4 refusal row must specify validator exit code 3 matching Section 1 exit lattice: {row:?}"
            ));
        }
    }
    Ok(())
}

/// Validate the Markdown table structure, caveats, absence of absolute
/// filesystem paths, and presence of documented literal contract strings in
/// `docs/audits/pvshacl-d0-consumer-audit.md`.
///
/// Checking `parse_col` for literal strings (such as
/// `sh:conforms[[:space:]]+false;`) verifies only that the document retains
/// the documented text; it does not prove that an external consumer actually
/// uses that pattern.
fn validate_audit_doc(doc: &str) -> Result<(), String> {
    validate_section1_consumers(doc)?;
    validate_section3_budget(doc)?;
    validate_section4_features(doc)?;

    if !doc.contains("do **not** test the real external consumer")
        && !doc.contains("do not test the real")
    {
        return Err(
            "audit doc must state plainly that consumer helpers model the contract and do not test the real external consumers".into(),
        );
    }
    if !doc.contains("not reproducible from this repository") {
        return Err(
            "audit doc must state plainly that the fixture capture run is not reproducible from this repository".into(),
        );
    }

    reject_absolute_filesystem_paths(doc, "audit doc")
}

#[test]
fn all_fixtures_exist_and_satisfy_contract_models() {
    let version = fixture("jena-5.6.0-version.txt");
    assert_eq!(
        version.trim(),
        "Apache Jena SHACL version 5.6.0",
        "version fixture must record exact Apache Jena SHACL 5.6.0 --version output"
    );

    let conforms = fixture("jena-5.6.0-report-conforms.ttl");
    let violation = fixture("jena-5.6.0-report-violation.ttl");
    let warning_only = fixture("jena-5.6.0-report-warning-only.ttl");
    let mixed = fixture("jena-5.6.0-report-mixed.ttl");
    let bnode = fixture("jena-5.6.0-report-bnode.ttl");
    let multi_bad = fixture("jena-5.6.0-report-multi-bad.ttl");

    // Ensure synthetic input shapes/data fixtures are tracked and non-empty.
    for input in [
        "shapes.ttl",
        "shapes-multi.ttl",
        "data-conforms.ttl",
        "data-violation.ttl",
        "data-warning-only.ttl",
        "data-mixed.ttl",
        "data-bnode.ttl",
        "data-multi-bad.ttl",
    ] {
        let _ = fixture(input);
    }

    // 1. `--fail-on any` contract models (`consumer-A`, `consumer-B` standard gates, `consumer-C`)
    assert!(says_conforms_true(&conforms));
    assert_eq!(consumer_c_two_space_conforms(&conforms), Ok(true));
    for failing in [&violation, &warning_only, &mixed, &bnode, &multi_bad] {
        assert!(failing.contains("sh:conforms"));
        assert!(!says_conforms_true(failing));
        assert_eq!(consumer_c_two_space_conforms(failing), Ok(false));
    }

    // 2. `consumer-A` smoke-check semicolon-tight contract model
    let smoke_false = Regex::new(r"sh:conforms[[:space:]]+false;").expect("valid regex");
    let smoke_focus = Regex::new(r"sh:focusNode[[:space:]]+ex:a;").expect("valid regex");
    assert!(smoke_false.is_match(&violation));
    assert!(smoke_focus.is_match(&violation));

    // 3. `consumer-A` shape-check message extraction model (plain and escaped quotes)
    let msg_re =
        Regex::new(r#"sh:resultMessage[[:space:]]*"(([^"\\]|\\.)*)""#).expect("valid regex");
    let cap = msg_re
        .captures(&violation)
        .expect("violation fixture has sh:resultMessage");
    assert_eq!(&cap[1], "score exceeds ceiling 10");

    let multi_cap = msg_re
        .captures(&multi_bad)
        .expect("multi-bad fixture has sh:resultMessage");
    assert!(multi_cap[1].contains("InConstraint"));
    assert!(multi_bad.contains("<urn:example:record/001>"));
    assert!(multi_bad.contains("sh:InConstraintComponent"));
    assert!(multi_bad.contains("sh:OrConstraintComponent"));

    // 4. `consumer-B` advisory-warning severity contract model (`--fail-on violation`)
    assert_eq!(consumer_b_severity_judge(&conforms), (0, vec![]));

    let (warn_rc, warn_rows) = consumer_b_severity_judge(&warning_only);
    assert_eq!(
        warn_rc, 0,
        "warning-only must return 0 under consumer-B advisory-warning contract model (--fail-on violation)"
    );
    assert_eq!(
        warn_rows,
        vec![(
            "Warning".to_string(),
            "ex:a".to_string(),
            "\"note exceeds advisory length 5\"".to_string()
        )]
    );

    let (viol_rc, viol_rows) = consumer_b_severity_judge(&violation);
    assert_eq!(viol_rc, 1);
    assert_eq!(
        viol_rows,
        vec![(
            "Violation".to_string(),
            "ex:a".to_string(),
            "\"score exceeds ceiling 10\"".to_string()
        )]
    );

    let (mixed_rc, mixed_rows) = consumer_b_severity_judge(&mixed);
    assert_eq!(mixed_rc, 1, "violation must mask warning");
    assert_eq!(mixed_rows.len(), 2);
    assert_eq!(mixed_rows[0].0, "Violation");
    assert_eq!(mixed_rows[1].0, "Warning");

    let (bnode_rc, bnode_rows) = consumer_b_severity_judge(&bnode);
    assert_eq!(bnode_rc, 1);
    assert_eq!(bnode_rows[0].1, "[]");

    let (multi_rc, multi_rows) = consumer_b_severity_judge(&multi_bad);
    assert_eq!(multi_rc, 1);
    assert_eq!(multi_rows.len(), 2);
    assert_eq!(multi_rows[0].1, "<urn:example:record/001>");
    assert_eq!(multi_rows[1].1, "<urn:example:record/001>");

    // 5. `consumer-A` parity-check whitespace-tolerant `rdf:type` patterns (fixtures use aligned spacing)
    let report_type_re =
        Regex::new(r"rdf:type[[:space:]]+sh:ValidationReport").expect("valid regex");
    let result_type_re =
        Regex::new(r"rdf:type[[:space:]]+sh:ValidationResult").expect("valid regex");
    assert!(
        report_type_re.is_match(&conforms),
        "conforms fixture must match rdf:type[[:space:]]+sh:ValidationReport"
    );
    assert!(
        !result_type_re.is_match(&conforms),
        "conforms fixture must not contain a sh:ValidationResult"
    );
    for failing in [&violation, &warning_only, &mixed, &bnode, &multi_bad] {
        assert!(
            report_type_re.is_match(failing),
            "non-conforming report fixture must match rdf:type[[:space:]]+sh:ValidationReport"
        );
        assert!(
            result_type_re.is_match(failing),
            "non-conforming report fixture must match rdf:type[[:space:]]+sh:ValidationResult"
        );
    }
}

const EXPECTED_INPUT_FIXTURES: &[&str] = &[
    "shapes.ttl",
    "shapes-multi.ttl",
    "data-conforms.ttl",
    "data-violation.ttl",
    "data-warning-only.ttl",
    "data-mixed.ttl",
    "data-bnode.ttl",
    "data-multi-bad.ttl",
];

const EXPECTED_OUTPUT_FIXTURES: &[&str] = &[
    "jena-5.6.0-version.txt",
    "jena-5.6.0-report-conforms.ttl",
    "jena-5.6.0-report-violation.ttl",
    "jena-5.6.0-report-warning-only.ttl",
    "jena-5.6.0-report-mixed.ttl",
    "jena-5.6.0-report-bnode.ttl",
    "jena-5.6.0-report-multi-bad.ttl",
];

fn validate_report_command(name: &str, cmd: &str) -> Result<(), String> {
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    if tokens.len() != 6 {
        return Err(format!(
            "report command for {name} must have 6 tokens (`shacl validate --shapes <file> --data <file>`), got `{cmd}`"
        ));
    }
    if tokens[0] != "shacl"
        || tokens[1] != "validate"
        || tokens[2] != "--shapes"
        || tokens[4] != "--data"
    {
        return Err(format!(
            "unexpected report command syntax for {name}: `{cmd}`"
        ));
    }
    let shapes_file = tokens[3];
    let data_file = tokens[5];
    if !EXPECTED_INPUT_FIXTURES.contains(&shapes_file) || !fixture_dir().join(shapes_file).is_file()
    {
        return Err(format!(
            "command for {name} references missing shapes fixture `{shapes_file}`"
        ));
    }
    if !EXPECTED_INPUT_FIXTURES.contains(&data_file) || !fixture_dir().join(data_file).is_file() {
        return Err(format!(
            "command for {name} references missing data fixture `{data_file}`"
        ));
    }
    let case_stem = name
        .strip_prefix("jena-5.6.0-report-")
        .and_then(|s| s.strip_suffix(".ttl"))
        .ok_or_else(|| {
            format!("report fixture does not match jena-5.6.0-report-<case>.ttl: {name}")
        })?;
    let expected_shapes = if case_stem == "multi-bad" {
        "shapes-multi.ttl"
    } else {
        "shapes.ttl"
    };
    if shapes_file != expected_shapes {
        return Err(format!(
            "command --shapes argument for {name} must be `{expected_shapes}`, got `{shapes_file}`"
        ));
    }
    let expected_data = format!("data-{case_stem}.ttl");
    if data_file != expected_data {
        return Err(format!(
            "command --data argument for {name} must be `{expected_data}`, got `{data_file}`"
        ));
    }
    Ok(())
}

fn validate_output_command_and_stream(name: &str, cmd: &str, stream: &str) -> Result<(), String> {
    if name == "jena-5.6.0-version.txt" {
        if cmd != "shacl --version" {
            return Err(format!(
                "version fixture command must be `shacl --version`, got `{cmd}`"
            ));
        }
        if stream != "stderr" {
            return Err(format!(
                "version fixture must be pinned to stderr, got `{stream}`"
            ));
        }
        return Ok(());
    }
    if stream != "stdout" {
        return Err(format!(
            "report fixture {name} must be pinned to stdout, got `{stream}`"
        ));
    }
    validate_report_command(name, cmd)
}

fn validate_provenance_output_row(
    row: &[String],
    date_re: &Regex,
    seen_outputs: &mut HashSet<String>,
) -> Result<(), String> {
    let name = strip_md_code(&row[0]);
    let cmd = strip_md_code(&row[1]);
    let stream = strip_md_code(&row[2]);
    let exit_code = strip_md_code(&row[3]);
    let date = strip_md_code(&row[4]);
    let recorded_sha = strip_md_code(&row[5]);

    if !EXPECTED_OUTPUT_FIXTURES.contains(&name) {
        return Err(format!(
            "unexpected output fixture in PROVENANCE.md: {name}"
        ));
    }
    if !seen_outputs.insert(name.to_string()) {
        return Err(format!(
            "duplicate output fixture row in PROVENANCE.md: {name}"
        ));
    }
    validate_output_command_and_stream(name, cmd, stream)?;
    if exit_code != "0" {
        return Err(format!(
            "unexpected recorded exit code for {name}: `{exit_code}`"
        ));
    }
    if !date_re.is_match(date) {
        return Err(format!(
            "capture date for {name} must be YYYY-MM-DD, got `{date}`"
        ));
    }
    let bytes = fixture_bytes(name);
    let content = std::str::from_utf8(&bytes)
        .map_err(|e| format!("captured output fixture {name} is not valid UTF-8: {e}"))?;
    reject_absolute_filesystem_paths(content, &format!("fixture {name}"))?;
    let actual_sha = sha256_hex(&bytes);
    if recorded_sha != actual_sha {
        return Err(format!(
            "SHA-256 mismatch for captured output fixture {name}: recorded {recorded_sha}, actual {actual_sha}"
        ));
    }
    Ok(())
}

fn validate_provenance_outputs(prov: &str, date_re: &Regex) -> Result<(), String> {
    let out_sec = extract_section(prov, "## Captured Output Fixtures")
        .ok_or_else(|| "PROVENANCE.md missing `## Captured Output Fixtures`".to_string())?;
    let (out_headers, out_rows) = parse_first_table(out_sec)
        .map_err(|e| format!("invalid Captured Output Fixtures table: {e}"))?;
    if out_headers.len() != 6 {
        return Err(format!(
            "Captured Output Fixtures expected 6 columns, got {}",
            out_headers.len()
        ));
    }
    if out_rows.len() != EXPECTED_OUTPUT_FIXTURES.len() {
        return Err(format!(
            "PROVENANCE.md Captured Output Fixtures expected {} rows, got {}",
            EXPECTED_OUTPUT_FIXTURES.len(),
            out_rows.len()
        ));
    }
    let mut seen_outputs = HashSet::new();
    for row in &out_rows {
        validate_provenance_output_row(row, date_re, &mut seen_outputs)?;
    }
    if seen_outputs.len() != EXPECTED_OUTPUT_FIXTURES.len() {
        return Err("PROVENANCE.md Captured Output Fixtures count mismatch".into());
    }
    Ok(())
}

fn validate_provenance_input_row(
    row: &[String],
    seen_inputs: &mut HashSet<String>,
) -> Result<(), String> {
    let name = strip_md_code(&row[0]);
    let recorded_sha = strip_md_code(&row[2]);
    if !EXPECTED_INPUT_FIXTURES.contains(&name) {
        return Err(format!("unexpected input fixture in PROVENANCE.md: {name}"));
    }
    if !seen_inputs.insert(name.to_string()) {
        return Err(format!(
            "duplicate input fixture row in PROVENANCE.md: {name}"
        ));
    }
    let content = fixture(name);
    reject_absolute_filesystem_paths(&content, &format!("fixture {name}"))?;
    let actual_sha = sha256_hex(content.as_bytes());
    if recorded_sha != actual_sha {
        return Err(format!(
            "SHA-256 mismatch for synthetic input fixture {name}: recorded {recorded_sha}, actual {actual_sha}"
        ));
    }
    Ok(())
}

fn validate_provenance_inputs(prov: &str) -> Result<(), String> {
    let in_sec = extract_section(prov, "## Synthetic Input Fixtures")
        .ok_or_else(|| "PROVENANCE.md missing `## Synthetic Input Fixtures`".to_string())?;
    let (in_headers, in_rows) = parse_first_table(in_sec)
        .map_err(|e| format!("invalid Synthetic Input Fixtures table: {e}"))?;
    if in_headers.len() != 3 {
        return Err(format!(
            "Synthetic Input Fixtures expected 3 columns, got {}",
            in_headers.len()
        ));
    }
    if in_rows.len() != EXPECTED_INPUT_FIXTURES.len() {
        return Err(format!(
            "PROVENANCE.md Synthetic Input Fixtures expected {} rows, got {}",
            EXPECTED_INPUT_FIXTURES.len(),
            in_rows.len()
        ));
    }
    let mut seen_inputs = HashSet::new();
    for row in &in_rows {
        validate_provenance_input_row(row, &mut seen_inputs)?;
    }
    if seen_inputs.len() != EXPECTED_INPUT_FIXTURES.len() {
        return Err("PROVENANCE.md Synthetic Input Fixtures count mismatch".into());
    }
    Ok(())
}

/// Validate `PROVENANCE.md` metadata, per-case `--shapes`/`--data` command
/// pairing, and fixture SHA-256 digests against the files in `fixture_dir()`.
///
/// Note: exit-code and stream cells are recorded metadata checked for
/// format/consistency only; no fixture file records a process exit code.
fn validate_provenance(prov: &str) -> Result<(), String> {
    if !prov.contains("Apache Jena SHACL version 5.6.0") {
        return Err("PROVENANCE.md must record exact Jena 5.6.0 --version output".into());
    }
    if !prov.contains("not reproducible from this repository") {
        return Err(
            "PROVENANCE.md must state that the capture run is not reproducible from this repository"
                .into(),
        );
    }
    if prov.contains("shacl v ") {
        return Err("PROVENANCE.md must not claim uncaptured `shacl v` equivalence".into());
    }
    reject_absolute_filesystem_paths(prov, "PROVENANCE.md")?;

    let date_re = Regex::new(r"^\d{4}-\d{2}-\d{2}$").expect("valid regex");
    validate_provenance_outputs(prov, &date_re)?;
    validate_provenance_inputs(prov)
}

#[test]
fn provenance_records_version_command_date_and_matches_fixture_hashes() {
    let prov = fixture("PROVENANCE.md");
    validate_provenance(&prov)
        .unwrap_or_else(|err| panic!("PROVENANCE.md failed validation: {err}"));
}

#[test]
fn falsifiers_detect_contract_model_regressions() {
    // Falsifier 1: single space breaks `consumer-C` strict two-space check (`sh:conforms  true`)
    let single_space = "[ rdf:type sh:ValidationReport;\n  sh:conforms true\n] .\n";
    assert_eq!(
        consumer_c_two_space_conforms(single_space),
        Ok(false),
        "single-space sh:conforms true must be caught as breaking consumer-C model"
    );

    // Falsifier 2: emitting sh:resultSeverity BEFORE sh:focusNode breaks `consumer-B` extraction
    let wrong_order = "[ rdf:type sh:ValidationReport;\n  sh:conforms  false;\n  sh:result [\n    sh:resultSeverity sh:Violation;\n    sh:focusNode ex:a;\n    sh:resultMessage \"bad\";\n  ]\n] .\n";
    let (rc, rows) = consumer_b_severity_judge(wrong_order);
    assert_eq!(rc, 1);
    assert_eq!(
        rows,
        vec![("Violation".to_string(), String::new(), String::new())],
        "out-of-order sh:resultSeverity yields empty focus/message under consumer-B model"
    );

    // Falsifier 3: empty or non-report output must yield exit 2 (did not run)
    assert_eq!(consumer_b_severity_judge("").0, 2);
    assert_eq!(consumer_b_severity_judge("Java exception stacktrace").0, 2);
    assert_eq!(
        consumer_c_two_space_conforms("Java exception stacktrace"),
        Err("no sh:conforms")
    );

    // Falsifier 4 (anti-vacuity): prose containing all keywords without Markdown tables must FAIL
    let prose_only = "\
## 1. Consumer Read Contracts
consumer-A consumer-B consumer-C stdout stdout+stderr --fail-on violation sh:conforms  true sh:conforms  false;
## 3. Target Data-Graph Size Budget
500,000 triples 100,000 blank nodes 1,000,000 triples 200,000 blank nodes NM
## 4. Target RDF/SHACL Feature Scope
owl:imports sh:shapesGraph rdfs:subClassOf sh:prefixes sh:Warning NM
do **not** test the real external consumer
not reproducible from this repository
";
    assert!(
        validate_audit_doc(prose_only).is_err(),
        "audit doc validator must reject prose without Markdown tables"
    );

    // Falsifier 5: invalid Stream value in Section 1 must FAIL validation
    let audit_path = workspace_root().join("docs/audits/pvshacl-d0-consumer-audit.md");
    let valid_doc = std::fs::read_to_string(&audit_path).expect("audit doc exists");
    let bad_stream_doc = valid_doc.replacen("| `stdout` |", "| `merged` |", 1);
    assert_ne!(bad_stream_doc, valid_doc);
    assert!(
        validate_audit_doc(&bad_stream_doc).is_err(),
        "audit doc validator must reject Section 1 rows with invalid Stream values"
    );

    // Falsifier 5b: dropping advisory-warning threshold semantics must FAIL validation
    let bad_advisory_doc =
        valid_doc.replacen("violations == 0 && warnings > 0", "warnings only", 1);
    assert_ne!(bad_advisory_doc, valid_doc);
    assert!(
        validate_audit_doc(&bad_advisory_doc).is_err(),
        "audit doc validator must reject Section 1 when --fail-on violation semantics are removed"
    );

    // Falsifier 5c: dropping Section 1 exit-lattice definition or mismatching Section 4 exit code must FAIL
    let bad_lattice_doc = valid_doc.replacen("validator exit lattice", "exit notes", 1);
    assert_ne!(bad_lattice_doc, valid_doc);
    assert!(
        validate_audit_doc(&bad_lattice_doc).is_err(),
        "audit doc validator must reject Section 1 missing validator exit lattice"
    );
    let bad_s4_exit_doc = valid_doc.replacen("exit code 3", "exit code 9", 1);
    assert_ne!(bad_s4_exit_doc, valid_doc);
    assert!(
        validate_audit_doc(&bad_s4_exit_doc).is_err(),
        "audit doc validator must reject Section 4 refusal row with mismatched exit code"
    );

    // Falsifier 5d: lone pipe line must not panic split_markdown_row / parse_first_table
    assert!(
        split_markdown_row("|").is_none(),
        "lone pipe must return None without panicking"
    );
    assert!(
        parse_first_table("|\n").is_err(),
        "table parser must reject lone pipe without panicking"
    );

    // Falsifier 5e: inverted `--fail-on violation` wording must FAIL validation
    let bad_fail_on_doc =
        valid_doc.replacen("more permissive", "stricter `--fail-on violation`", 1);
    assert_ne!(bad_fail_on_doc, valid_doc);
    assert!(
        validate_audit_doc(&bad_fail_on_doc).is_err(),
        "audit doc validator must reject inverted `--fail-on violation` wording"
    );

    // Falsifier 5f: flipping consumer-C exit mapping (2 -> 0 or >= 2 -> >= 9), N-Triples `not_run`,
    // or consumer-A `pv` arm exit contract must FAIL validation
    let bad_c_exit_doc = valid_doc.replacen(
        "non-zero exit -> gate exits `2`",
        "non-zero exit -> gate exits `0`",
        1,
    );
    assert_ne!(bad_c_exit_doc, valid_doc);
    assert!(
        validate_audit_doc(&bad_c_exit_doc).is_err(),
        "audit doc validator must reject altered consumer-C Jena exit contract"
    );
    let bad_c_pv_exit_doc = valid_doc.replacen(
        "mapping only `>= 2` (exit `2`",
        "mapping only `>= 9` (exit `2`",
        1,
    );
    assert_ne!(bad_c_pv_exit_doc, valid_doc);
    assert!(
        validate_audit_doc(&bad_c_pv_exit_doc).is_err(),
        "audit doc validator must reject altered consumer-C pv exit contract"
    );
    let bad_nt_exit_doc = valid_doc.replacen("not_run", "caller exits `1`", 1);
    assert_ne!(bad_nt_exit_doc, valid_doc);
    assert!(
        validate_audit_doc(&bad_nt_exit_doc).is_err(),
        "audit doc validator must reject altered N-Triples exit contract"
    );
    let bad_pv_arm_doc = valid_doc.replacen(
        "Validator `0` -> gate exits `0`",
        "Validator `0` -> gate exits `2`",
        1,
    );
    assert_ne!(bad_pv_arm_doc, valid_doc);
    assert!(
        validate_audit_doc(&bad_pv_arm_doc).is_err(),
        "audit doc validator must reject altered consumer-A pv arm exit contract"
    );

    // Falsifier 6: wrong --shapes fixture name in PROVENANCE.md must FAIL validation
    let valid_prov = fixture("PROVENANCE.md");
    let bad_multi_shapes = valid_prov.replacen(
        "--shapes shapes-multi.ttl --data data-multi-bad.ttl",
        "--shapes shapes.ttl --data data-multi-bad.ttl",
        1,
    );
    assert_ne!(bad_multi_shapes, valid_prov);
    let multi_err = validate_provenance(&bad_multi_shapes)
        .expect_err("provenance validator must reject wrong --shapes name on multi-bad report");
    assert!(
        multi_err.contains("--shapes"),
        "expected --shapes error on multi-bad, got: {multi_err}"
    );

    let bad_single_shapes = valid_prov.replacen(
        "--shapes shapes.ttl --data data-conforms.ttl",
        "--shapes shapes-multi.ttl --data data-conforms.ttl",
        1,
    );
    assert_ne!(bad_single_shapes, valid_prov);
    let single_err = validate_provenance(&bad_single_shapes)
        .expect_err("provenance validator must reject wrong --shapes name on non-multi-bad report");
    assert!(
        single_err.contains("--shapes"),
        "expected --shapes error on conforms, got: {single_err}"
    );

    // Falsifier 7: absolute filesystem path helper refuses made-up absolute paths,
    // colon-prefixed paths, `file:` URLs with paths, Markdown/delimiter-wrapped
    // paths, `]`/`>`-preceded paths, and `~/` paths, while accepting `http(s)`
    // URLs, `urn:` IRIs, prefixed IRIs, closing XML tags, relative paths, and
    // prose slashes.
    for (bad, expected) in [
        ("/srv/x/y", "/srv/x/y"),
        ("captured from /srv/x/y on build host", "/srv/x/y"),
        ("see `/srv/x/y` for input", "/srv/x/y"),
        ("run with --data=/srv/x/y", "/srv/x/y"),
        ("path \"/srv/x/y\" in report", "/srv/x/y"),
        ("path:/srv/x", "/srv/x"),
        ("key:/srv/x", "/srv/x"),
        ("C:/srv/x", "/srv/x"),
        ("cwd:/srv/x", "/srv/x"),
        ("file:///srv/x", "file:///srv/x"),
        ("<file:///srv/x>", "file:///srv/x"),
        ("file://localhost/srv/x", "file://localhost/srv/x"),
        ("file:/srv/x", "file:/srv/x"),
        ("file:dir/x", "file:dir/x"),
        ("*/srv/x*", "/srv/x"),
        (r"*\/srv/x*", "/srv/x"),
        ("_/srv/x_", "/srv/x"),
        ("[label]/srv/x", "/srv/x"),
        ("<tag>/srv/x</tag>", "/srv/x"),
        (">/srv/x", "/srv/x"),
        ("~/dir", "~/dir"),
        ("captured from ~/dir/sub on build host", "~/dir/sub"),
        ("(/srv/x)", "/srv/x"),
        ("[t](/srv/x)", "/srv/x"),
    ] {
        let Err(err) = reject_absolute_filesystem_paths(bad, "synthetic") else {
            panic!("helper must refuse path in `{bad}`");
        };
        assert!(
            err.contains(expected),
            "error should report offending path `{expected}` for `{bad}`, got: {err}"
        );
    }
    let bad_doc_with_path = format!("{valid_doc}\nCaptured from /srv/x/y.\n");
    assert!(
        validate_audit_doc(&bad_doc_with_path).is_err(),
        "audit doc validator must reject absolute filesystem paths"
    );
    let bad_prov_with_path = format!("{valid_prov}\nCaptured from /srv/x/y.\n");
    assert!(
        validate_provenance(&bad_prov_with_path).is_err(),
        "provenance validator must reject absolute filesystem paths"
    );
    for ok in [
        "http://example.org/x",
        "https://www.w3.org/ns/shacl#",
        "<http://example.org/x> https://www.w3.org/ns/shacl# <urn:example:record/001>",
        "urn:example:record/001",
        "ex:a rdf:type sh:ValidationReport ex:record/001 rdfs:subClassOf owl:imports",
        "<tag>body</tag> and </rdf:RDF>",
        "crates/a/b",
        "crates/aprender-contracts/tests/fixtures/pvshacl-d0/PROVENANCE.md",
        "stdout/stderr",
        "stdout/stderr and `SPO`/`POS`/`OSP` and **NM** / **NM**",
        "foo_bar/baz and foo_/bar",
        "file: relative.ttl",
        " file—",
        "ab€x",
        "aé€xyz",
        "abcdef€x",
        "http://example.org/é",
        "urn:example:é",
    ] {
        reject_absolute_filesystem_paths(ok, "synthetic")
            .unwrap_or_else(|err| panic!("helper must accept `{ok}`, got: {err}"));
    }
}

#[test]
fn audit_doc_tables_cover_consumers_targets_feature_scope_and_no_local_paths() {
    let audit_path = workspace_root().join("docs/audits/pvshacl-d0-consumer-audit.md");
    let doc = std::fs::read_to_string(&audit_path)
        .unwrap_or_else(|e| panic!("missing audit doc {}: {e}", audit_path.display()));
    validate_audit_doc(&doc).unwrap_or_else(|err| {
        panic!(
            "audit doc {} failed validation: {err}",
            audit_path.display()
        )
    });
}
