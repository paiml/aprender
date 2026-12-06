//! PVSHACL-001 slice D0 (aprender#8039): verify consumer read-contract invariants
//! against real Apache Jena 5.6.0 report fixtures and the committed D0 audit doc.

use std::path::{Path, PathBuf};

use regex::Regex;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/aprender-contracts lives two levels below workspace root")
        .to_path_buf()
}

fn fixture(name: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/pvshacl-d0")
        .join(name);
    let content = std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("missing D0 fixture {}: {e}", p.display()));
    assert!(
        !content.trim().is_empty(),
        "empty D0 fixture {}",
        p.display()
    );
    content
}

/// Mirrors `consumer-A` primary gate and `consumer-B` standard gate conforms check.
fn says_conforms_true(report: &str) -> bool {
    let re = Regex::new(r"sh:conforms  *true").expect("valid regex");
    re.is_match(report)
}

/// Mirrors `consumer-C` strict two-space conforms check (`sh:conforms  true`).
fn consumer_c_two_space_conforms(report: &str) -> Result<bool, &'static str> {
    if !report.contains("sh:conforms") {
        return Err("no sh:conforms");
    }
    Ok(report.contains("sh:conforms  true"))
}

/// Mirrors `consumer-B` line-oriented key extraction after predicate token.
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

/// Mirrors `consumer-B` advisory-warning gate (`--fail-on violation`).
/// Returns `(exit_code, extracted_rows)`.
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

#[test]
fn d0_all_fixtures_exist_and_satisfy_consumer_read_contracts() {
    let conforms = fixture("jena-5.6.0-report-conforms.ttl");
    let violation = fixture("jena-5.6.0-report-violation.ttl");
    let warning_only = fixture("jena-5.6.0-report-warning-only.ttl");
    let mixed = fixture("jena-5.6.0-report-mixed.ttl");
    let bnode = fixture("jena-5.6.0-report-bnode.ttl");
    let multi_bad = fixture("jena-5.6.0-report-multi-bad.ttl");

    // Ensure input shapes/data fixtures are tracked and non-empty.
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

    // 1. `--fail-on any` consumers (`consumer-A`, `consumer-B` standard gates, `consumer-C`)
    assert!(says_conforms_true(&conforms));
    assert_eq!(consumer_c_two_space_conforms(&conforms), Ok(true));
    for failing in [&violation, &warning_only, &mixed, &bnode, &multi_bad] {
        assert!(failing.contains("sh:conforms"));
        assert!(!says_conforms_true(failing));
        assert_eq!(consumer_c_two_space_conforms(failing), Ok(false));
    }

    // 2. `consumer-A` smoke-check semicolon-tight contract
    let smoke_false = Regex::new(r"sh:conforms[[:space:]]+false;").expect("valid regex");
    let smoke_focus = Regex::new(r"sh:focusNode[[:space:]]+ex:a;").expect("valid regex");
    assert!(smoke_false.is_match(&violation));
    assert!(smoke_focus.is_match(&violation));

    // 3. `consumer-A` shape-check message extraction (plain and escaped quotes)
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

    // 4. `consumer-B` advisory-warning severity matrix (`--fail-on violation`)
    assert_eq!(consumer_b_severity_judge(&conforms), (0, vec![]));

    let (warn_rc, warn_rows) = consumer_b_severity_judge(&warning_only);
    assert_eq!(
        warn_rc, 0,
        "warning-only must exit 0 under consumer-B advisory-warning gate (--fail-on violation)"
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
}

#[test]
fn d0_falsifiers_detect_read_contract_regressions() {
    // Falsifier 1: single space breaks `consumer-C` strict two-space check (`sh:conforms  true`)
    let single_space = "[ rdf:type sh:ValidationReport;\n  sh:conforms true\n] .\n";
    assert_eq!(
        consumer_c_two_space_conforms(single_space),
        Ok(false),
        "single-space sh:conforms true must be caught as breaking consumer-C"
    );

    // Falsifier 2: emitting sh:resultSeverity BEFORE sh:focusNode breaks `consumer-B` extraction
    let wrong_order = "[ rdf:type sh:ValidationReport;\n  sh:conforms  false;\n  sh:result [\n    sh:resultSeverity sh:Violation;\n    sh:focusNode ex:a;\n    sh:resultMessage \"bad\";\n  ]\n] .\n";
    let (rc, rows) = consumer_b_severity_judge(wrong_order);
    assert_eq!(rc, 1);
    assert_eq!(
        rows,
        vec![("Violation".to_string(), String::new(), String::new())],
        "out-of-order sh:resultSeverity yields empty focus/message under consumer-B"
    );

    // Falsifier 3: empty or non-report output must yield exit 2 (did not run)
    assert_eq!(consumer_b_severity_judge("").0, 2);
    assert_eq!(consumer_b_severity_judge("Java exception stacktrace").0, 2);
    assert_eq!(
        consumer_c_two_space_conforms("Java exception stacktrace"),
        Err("no sh:conforms")
    );
}

#[test]
fn d0_audit_doc_covers_all_f7_consumers_and_budget() {
    let audit_path = workspace_root().join("docs/audits/pvshacl-d0-consumer-audit.md");
    let doc = std::fs::read_to_string(&audit_path)
        .unwrap_or_else(|e| panic!("missing D0 audit doc {}: {e}", audit_path.display()));
    for required in [
        "consumer-A",
        "consumer-B",
        "consumer-C",
        "sh:conforms  true",
        "sh:conforms  false;",
        "--fail-on",
        "violation",
        "500,000 triples",
        "100,000 blank nodes",
        "1,000,000 triples",
        "200,000 blank nodes",
        "owl:imports",
        "sh:shapesGraph",
        "rdfs:subClassOf",
        "NM",
    ] {
        assert!(
            doc.contains(required),
            "D0 audit doc {} missing required entry: {required}",
            audit_path.display()
        );
    }
}
