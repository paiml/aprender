//! Verify documented consumer read-contract models against captured Apache Jena
//! SHACL 5.6.0 fixtures, verify fixture provenance (recorded command, version
//! output, date, per-case `--shapes`/`--data` pairing, and SHA-256 digests),
//! and validate the Markdown table structure in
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
/// process or verify real exit codes / streams.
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
    if !trimmed.starts_with('|') || !trimmed.ends_with('|') {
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

/// Parse the first Markdown table in `section`, returning `(headers, rows)`.
fn parse_first_table(section: &str) -> Result<(Vec<String>, Vec<Vec<String>>), String> {
    let lines: Vec<&str> = section.lines().collect();
    let mut i = 0;
    while i + 1 < lines.len() {
        if let (Some(header), Some(sep)) = (
            split_markdown_row(lines[i]),
            split_markdown_row(lines[i + 1]),
        ) {
            if header.len() == sep.len() && is_separator_row(&sep) {
                let mut rows = Vec::new();
                let mut j = i + 2;
                while j < lines.len() {
                    let Some(row) = split_markdown_row(lines[j]) else {
                        break;
                    };
                    if row.len() != header.len() {
                        return Err(format!(
                            "table row column count mismatch: expected {}, got {} in line: {}",
                            header.len(),
                            row.len(),
                            lines[j]
                        ));
                    }
                    rows.push(row);
                    j += 1;
                }
                if rows.is_empty() {
                    return Err("markdown table has header but zero data rows".to_string());
                }
                return Ok((header, rows));
            }
        }
        i += 1;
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
    let prefix_len = if rest.len() >= 8 && rest[..8].eq_ignore_ascii_case("https://") {
        8
    } else if rest.len() >= 7 && rest[..7].eq_ignore_ascii_case("http://") {
        7
    } else {
        return None;
    };
    let bytes = rest.as_bytes();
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
    if rest.len() < 4 || !rest[..4].eq_ignore_ascii_case("urn:") {
        return None;
    }
    let bytes = rest.as_bytes();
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

fn match_file_url(rest: &str, trim_underscores: bool) -> Option<&str> {
    if rest.len() < 5 || !rest[..5].eq_ignore_ascii_case("file:") {
        return None;
    }
    let bytes = rest.as_bytes();
    let after = &bytes[5..];
    let matched = if after.starts_with(b"//") {
        let mut k = 7;
        while k < bytes.len() && bytes[k] != b'/' && !is_url_terminator(bytes[k]) {
            k += 1;
        }
        if bytes.get(k) != Some(&b'/') {
            return None;
        }
        k += 1;
        while k < bytes.len() && !is_url_terminator(bytes[k]) {
            k += 1;
        }
        &rest[..k]
    } else {
        let first = *after.first()?;
        if !(first == b'/'
            || first.is_ascii_alphanumeric()
            || matches!(first, b'.' | b'_' | b'-' | b'~'))
        {
            return None;
        }
        let mut k = 6;
        while k < bytes.len() && !is_url_terminator(bytes[k]) {
            k += 1;
        }
        &rest[..k]
    };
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
        let rest = &text[i..];

        if let Some(len) = skip_closing_xml_tag(rest) {
            i += len;
            continue;
        }

        let (scheme_boundary, scheme_underscore) = is_scheme_boundary(text, i);
        if scheme_boundary {
            if let Some(len) = skip_http_url(rest).or_else(|| skip_urn_iri(rest)) {
                i += len;
                continue;
            }
            if let Some(found) = match_file_url(rest, scheme_underscore) {
                return Some(found);
            }
        }

        if rest.starts_with("~/") {
            let (is_boundary, trim_underscores) = is_path_boundary(text, i);
            if is_boundary {
                if let Some(tail_len) = match_path_tail(&rest[2..]) {
                    let matched = &rest[..2 + tail_len];
                    if trim_underscores {
                        let trimmed = matched.trim_end_matches('_');
                        if trimmed.len() > 2 {
                            return Some(trimmed);
                        }
                    } else {
                        return Some(matched);
                    }
                }
            }
        } else if rest.starts_with('/') {
            let (is_boundary, trim_underscores) = is_path_boundary(text, i);
            if is_boundary {
                if let Some(tail_len) = match_path_tail(&rest[1..]) {
                    let matched = &rest[..1 + tail_len];
                    if trim_underscores {
                        let trimmed = matched.trim_end_matches('_');
                        if trimmed.len() > 1 {
                            return Some(trimmed);
                        }
                    } else {
                        return Some(matched);
                    }
                }
            }
        }

        let ch_len = rest.chars().next().map_or(1, char::len_utf8);
        i += ch_len;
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

/// Validate the Markdown table structure, caveats, absence of absolute
/// filesystem paths, and presence of documented literal contract strings in
/// `docs/audits/pvshacl-d0-consumer-audit.md`.
///
/// Checking `parse_col` for literal strings (such as
/// `sh:conforms[[:space:]]+false;`) verifies only that the document retains
/// the documented text; it does not prove that an external consumer actually
/// uses that pattern.
fn validate_audit_doc(doc: &str) -> Result<(), String> {
    // 1. Section 1: Consumer Read Contracts table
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

    let mut saw_a = false;
    let mut saw_b = false;
    let mut saw_c = false;
    let mut saw_stdout = false;
    let mut saw_merged = false;
    let mut saw_version_smoke = false;
    let mut saw_b_advisory_violation = false;
    let mut saw_c_two_space = false;

    for row in &s1_rows {
        let consumer = &row[0];
        let stream = strip_md_code(&row[1]);
        let exit_col = &row[2];
        let parse_col = &row[3];
        let fail_on = strip_md_code(&row[4]);

        if consumer.contains("consumer-A") {
            saw_a = true;
        }
        if consumer.contains("consumer-B") {
            saw_b = true;
        }
        if consumer.contains("consumer-C") {
            saw_c = true;
        }
        match stream {
            "stdout" => saw_stdout = true,
            "stderr" => {}
            "stdout+stderr" => saw_merged = true,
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
        if consumer.contains("consumer-A")
            && parse_col.contains("Apache Jena SHACL version 5.6.0")
            && parse_col.contains("sh:conforms[[:space:]]+false;")
        {
            saw_version_smoke = true;
        }
        if consumer.contains("consumer-B")
            && fail_on == "violation"
            && parse_col.contains("sh:resultSeverity")
        {
            saw_b_advisory_violation = true;
        }
        if consumer.contains("consumer-C") && parse_col.contains("sh:conforms  true") {
            saw_c_two_space = true;
        }
    }
    if !(saw_a && saw_b && saw_c) {
        return Err(
            "Section 1 table must include consumer-A, consumer-B, and consumer-C rows".into(),
        );
    }
    if !(saw_stdout && saw_merged) {
        return Err(
            "Section 1 table must include both stdout and stdout+stderr stream contracts".into(),
        );
    }
    if !saw_version_smoke {
        return Err("Section 1 table missing consumer-A version/smoke-check row".into());
    }
    if !saw_b_advisory_violation {
        return Err("Section 1 table missing consumer-B --fail-on violation advisory row".into());
    }
    if !saw_c_two_space {
        return Err("Section 1 table missing consumer-C exact two-space sh:conforms row".into());
    }

    // 2. Section 3: Target Data-Graph Size Budget table (targets only, every row marked NM)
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

    // 3. Section 4: Target RDF/SHACL Feature Scope table (external counts NM)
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
    }

    // 4. Plain caveats: helpers do not test real consumers, and fixture capture is not reproducible here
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

    // 5. No absolute filesystem paths
    reject_absolute_filesystem_paths(doc, "audit doc")?;

    Ok(())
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

    let expected_inputs = [
        "shapes.ttl",
        "shapes-multi.ttl",
        "data-conforms.ttl",
        "data-violation.ttl",
        "data-warning-only.ttl",
        "data-mixed.ttl",
        "data-bnode.ttl",
        "data-multi-bad.ttl",
    ];
    let expected_outputs = [
        "jena-5.6.0-version.txt",
        "jena-5.6.0-report-conforms.ttl",
        "jena-5.6.0-report-violation.ttl",
        "jena-5.6.0-report-warning-only.ttl",
        "jena-5.6.0-report-mixed.ttl",
        "jena-5.6.0-report-bnode.ttl",
        "jena-5.6.0-report-multi-bad.ttl",
    ];

    // Check Captured Output Fixtures table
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
    if out_rows.len() != expected_outputs.len() {
        return Err(format!(
            "PROVENANCE.md Captured Output Fixtures expected {} rows, got {}",
            expected_outputs.len(),
            out_rows.len()
        ));
    }

    let mut seen_outputs = HashSet::new();
    for row in &out_rows {
        let name = strip_md_code(&row[0]);
        let cmd = strip_md_code(&row[1]);
        let stream = strip_md_code(&row[2]);
        let exit_code = strip_md_code(&row[3]);
        let date = strip_md_code(&row[4]);
        let recorded_sha = strip_md_code(&row[5]);

        if !expected_outputs.contains(&name) {
            return Err(format!(
                "unexpected output fixture in PROVENANCE.md: {name}"
            ));
        }
        if !seen_outputs.insert(name) {
            return Err(format!(
                "duplicate output fixture row in PROVENANCE.md: {name}"
            ));
        }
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
        } else {
            if stream != "stdout" {
                return Err(format!(
                    "report fixture {name} must be pinned to stdout, got `{stream}`"
                ));
            }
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
            if !expected_inputs.contains(&shapes_file) || !fixture_dir().join(shapes_file).is_file()
            {
                return Err(format!(
                    "command for {name} references missing shapes fixture `{shapes_file}`"
                ));
            }
            if !expected_inputs.contains(&data_file) || !fixture_dir().join(data_file).is_file() {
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
        }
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
    }
    if seen_outputs.len() != expected_outputs.len() {
        return Err("PROVENANCE.md Captured Output Fixtures count mismatch".into());
    }

    // Check Synthetic Input Fixtures table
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
    if in_rows.len() != expected_inputs.len() {
        return Err(format!(
            "PROVENANCE.md Synthetic Input Fixtures expected {} rows, got {}",
            expected_inputs.len(),
            in_rows.len()
        ));
    }

    let mut seen_inputs = HashSet::new();
    for row in &in_rows {
        let name = strip_md_code(&row[0]);
        let recorded_sha = strip_md_code(&row[2]);
        if !expected_inputs.contains(&name) {
            return Err(format!("unexpected input fixture in PROVENANCE.md: {name}"));
        }
        if !seen_inputs.insert(name) {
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
    }
    if seen_inputs.len() != expected_inputs.len() {
        return Err("PROVENANCE.md Synthetic Input Fixtures count mismatch".into());
    }

    Ok(())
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
