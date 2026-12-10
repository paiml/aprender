//! `tables/refusal-codes.yaml` against the refusal codes in the crate's source.
//!
//! Both directions: every code in a string literal of non-test source has an
//! `implemented` row, and every `implemented` row's code is such a literal in the
//! source file its `format_or_kernel` names. The semantic rule ids of the grammars in
//! `tables/grammars/` must have rows too.
//!
//! Limits. This compares names in literals: it does not show that a code is reachable,
//! and a code assembled at run time is not seen. A file named `*_tests.rs` and a
//! directory named `*_tests` are taken to be test-only and are not read.

use crate::refusal_registry_tests::{parse_rows, Row, REGISTRY};
use crate::rust_literal_scan_tests::string_literals;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Code to the stems of the source files that hold it.
type Emitted = BTreeMap<String, BTreeSet<String>>;

/// A grammar's format name and one of its semantic rule ids.
type GrammarId = (String, String);

const IMPLEMENTED: &str = "implemented";

/// The grammar whose rule ids are `FaiError` variants and not `BIO_ERR_` codes.
const FAI: &str = "fai";

fn is_code_byte(b: u8) -> bool {
    b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'
}

/// The refusal code a literal carries, if any: the name after a leading `BIO_ERR_`, or
/// the whole literal when it is upper-case words joined by `_`. `BIO_ERR_{rule}` is a
/// format string, not a code.
fn code_in(literal: &str) -> Option<&str> {
    if let Some(rest) = literal.strip_prefix("BIO_ERR_") {
        let len = rest.bytes().take_while(|&b| is_code_byte(b)).count();
        return (len > 0).then_some(&rest[..len]);
    }
    let whole = literal.bytes().all(is_code_byte)
        && literal.contains('_')
        && literal.starts_with(|c: char| c.is_ascii_uppercase());
    whole.then_some(literal)
}

/// True for a line that opens an inline `mod`.
fn opens_inline_mod(line: &str) -> bool {
    let t = line.trim();
    let t = t.split_once("mod ").map_or("", |(before, _)| before);
    (t.is_empty() || t.starts_with("pub"))
        && line.trim_end().ends_with('{')
        && line.contains("mod ")
}

/// `source` without each `#[cfg(test)]` line that is not followed by an inline `mod`.
/// The literal scanner refuses those. Without the marker the item is read as production
/// code, so a code in it is over-reported and never hidden.
fn unmark_test_items(source: &str) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let mut kept = Vec::with_capacity(lines.len());
    for (i, line) in lines.iter().enumerate() {
        let next_is_mod = lines.get(i + 1).is_some_and(|n| opens_inline_mod(n));
        if line.trim() != "#[cfg(test)]" || next_is_mod {
            kept.push(*line);
        }
    }
    kept.join("\n")
}

fn add_source(stem: &str, source: &str, emitted: &mut Emitted) -> Result<(), String> {
    let literals =
        string_literals(&unmark_test_items(source)).map_err(|e| format!("{stem}.rs: {e}"))?;
    for code in literals.iter().filter_map(|l| code_in(l)) {
        emitted
            .entry(code.to_string())
            .or_default()
            .insert(stem.to_string());
    }
    Ok(())
}

/// What the scan does with one entry of `src/`.
#[derive(Debug, PartialEq)]
enum Entry<'a> {
    Scan(&'a str),
    Skip,
}

/// A file that is not Rust or is `*_tests.rs` is skipped. A directory that is not
/// `*_tests` is an error: its source would not be read.
fn classify(name: &str, is_dir: bool) -> Result<Entry<'_>, String> {
    if is_dir {
        return if name.ends_with("_tests") {
            Ok(Entry::Skip)
        } else {
            Err(format!("src/{name}/ is not read by this check"))
        };
    }
    Ok(match name.strip_suffix(".rs") {
        Some(stem) if !stem.ends_with("_tests") => Entry::Scan(stem),
        _ => Entry::Skip,
    })
}

fn emitted_by_source() -> Result<Emitted, String> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut emitted = Emitted::new();
    for entry in std::fs::read_dir(&src).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if let Entry::Scan(stem) = classify(&name, path.is_dir())? {
            let text = std::fs::read_to_string(&path).map_err(|e| format!("{name}: {e}"))?;
            add_source(stem, &text, &mut emitted)?;
        }
    }
    Ok(emitted)
}

/// The `- id: X` comment lines of one grammar.
fn rule_ids(grammar: &str) -> Vec<String> {
    grammar
        .lines()
        .filter_map(|l| l.trim().strip_prefix(';')?.trim().strip_prefix("- id: "))
        .map(|id| id.trim().to_string())
        .collect()
}

/// Every grammar's rule ids, and the grammars that have none.
fn grammar_ids() -> Result<(Vec<GrammarId>, Vec<String>), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tables/grammars");
    let (mut ids, mut without) = (Vec::new(), Vec::new());
    for entry in std::fs::read_dir(&dir).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let Some(format) = name.strip_suffix(".abnf") else {
            continue;
        };
        let found = rule_ids(&std::fs::read_to_string(&path).map_err(|e| e.to_string())?);
        if found.is_empty() {
            without.push(format.to_string());
        }
        ids.extend(found.into_iter().map(|id| (format.to_string(), id)));
    }
    ids.sort();
    without.sort();
    Ok((ids, without))
}

/// The source file stem that a `format_or_kernel` value names.
fn source_stem(format: &str) -> &str {
    match format {
        "gff3" => "gff",
        other => other,
    }
}

/// Every code the source holds has an `implemented` row.
fn source_without_row(rows: &[Row], emitted: &Emitted, problems: &mut Vec<String>) {
    for (code, stems) in emitted {
        let listed = rows
            .iter()
            .any(|r| r.code == *code && r.status == IMPLEMENTED);
        if !listed {
            problems.push(format!(
                "{code}: emitted by {stems:?} but has no implemented row"
            ));
        }
    }
}

/// Every `implemented` row's code is in its own source file; a `planned` one is in none.
fn rows_without_source(rows: &[Row], emitted: &Emitted, problems: &mut Vec<String>) {
    let mut seen = BTreeSet::new();
    for row in rows {
        let code = &row.code;
        if !seen.insert(code) {
            problems.push(format!("{code}: has two rows"));
        }
        let stems = emitted.get(code);
        if row.status == IMPLEMENTED {
            let stem = source_stem(&row.format);
            if !stems.is_some_and(|s| s.contains(stem)) {
                problems.push(format!(
                    "{code}: row says implemented but src/{stem}.rs does not emit it"
                ));
            }
        } else if let Some(stems) = stems {
            problems.push(format!(
                "{code}: row says {} but {stems:?} emits it",
                row.status
            ));
        }
    }
}

/// Every grammar rule id is an `implemented` row of that grammar's format. An `fai` id
/// is not a code, and is reported if the source or the table starts to treat it as one.
fn grammar_without_row(
    rows: &[Row],
    emitted: &Emitted,
    ids: &[GrammarId],
    problems: &mut Vec<String>,
) {
    for (format, id) in ids {
        if format == FAI {
            if emitted.contains_key(id) || rows.iter().any(|r| r.code == *id) {
                problems.push(format!("{id}: now a code, so the fai exception is stale"));
            }
            continue;
        }
        let listed = rows
            .iter()
            .any(|r| r.code == *id && r.format == *format && r.status == IMPLEMENTED);
        if !listed {
            problems.push(format!(
                "{id}: named by {format}.abnf but has no implemented {format} row"
            ));
        }
    }
}

fn problems(rows: &[Row], emitted: &Emitted, ids: &[GrammarId]) -> Vec<String> {
    let mut found = Vec::new();
    source_without_row(rows, emitted, &mut found);
    rows_without_source(rows, emitted, &mut found);
    grammar_without_row(rows, emitted, ids, &mut found);
    found
}

const NONE: [String; 0] = [];

#[test]
fn table_matches_the_source_and_the_grammars() {
    let rows = parse_rows(REGISTRY).expect("registry parses");
    let emitted = emitted_by_source().expect("source is read");
    let (ids, _) = grammar_ids().expect("grammars are read");
    assert_eq!(problems(&rows, &emitted, &ids), NONE);
}

/// `fasta.abnf` is the one grammar that names no rule id. Another one turning up here
/// means its ids are no longer found.
#[test]
fn only_the_fasta_grammar_has_no_rule_ids() {
    let (ids, without) = grammar_ids().expect("grammars are read");
    assert_eq!(without, ["fasta"]);
    assert!(ids.contains(&("bed".into(), "BED_SCORE_RANGE".into())));
}

/// A table of `(code, format, status)` rows.
fn table(rows: &[(&str, &str, &str)]) -> Vec<Row> {
    let text: String = rows
        .iter()
        .map(|(code, format, status)| {
            format!("- code: {code}\n  format_or_kernel: {format}\n  status: {status}\n")
        })
        .collect();
    parse_rows(&format!("codes:\n{text}")).expect("fixture parses")
}

fn source(files: &[(&str, &str)]) -> Emitted {
    let mut emitted = Emitted::new();
    for (stem, text) in files {
        add_source(stem, text, &mut emitted).expect("fixture scans");
    }
    emitted
}

#[test]
fn a_code_in_source_needs_an_implemented_row() {
    let emitted = source(&[("sam", r#"f("SAM_X"); g("BIO_ERR_BED: {e}");"#)]);
    assert_eq!(
        problems(&table(&[("BED", "sam", "implemented")]), &emitted, &[]),
        [r#"SAM_X: emitted by {"sam"} but has no implemented row"#]
    );
    let both = [
        ("BED", "sam", "implemented"),
        ("SAM_X", "sam", "implemented"),
    ];
    assert_eq!(problems(&table(&both), &emitted, &[]), NONE);
}

#[test]
fn a_code_in_source_may_not_be_planned() {
    let emitted = source(&[("sam", r#""SAM_X""#)]);
    assert_eq!(
        problems(&table(&[("SAM_X", "sam", "planned")]), &emitted, &[]),
        [
            r#"SAM_X: emitted by {"sam"} but has no implemented row"#,
            r#"SAM_X: row says planned but {"sam"} emits it"#,
        ]
    );
    assert_eq!(
        problems(&table(&[("SAM_Y", "sam", "planned")]), &source(&[]), &[]),
        NONE
    );
}

#[test]
fn an_implemented_row_needs_its_code_in_its_own_source_file() {
    let emitted = source(&[("gff", r#""GFF_X""#), ("gzi", r#""BGZF_X""#)]);
    let good = [
        ("GFF_X", "gff3", "implemented"),
        ("BGZF_X", "gzi", "implemented"),
    ];
    assert_eq!(problems(&table(&good), &emitted, &[]), NONE);
    let bad = [
        ("GFF_X", "gff3", "implemented"),
        ("BGZF_X", "bgzf", "implemented"),
        ("SAM_GONE", "sam", "implemented"),
    ];
    assert_eq!(
        problems(&table(&bad), &emitted, &[]),
        [
            "BGZF_X: row says implemented but src/bgzf.rs does not emit it",
            "SAM_GONE: row says implemented but src/sam.rs does not emit it",
        ]
    );
}

#[test]
fn a_code_may_have_one_row_only() {
    let twice = [
        ("SAM_X", "sam", "implemented"),
        ("SAM_X", "sam", "implemented"),
    ];
    assert_eq!(
        problems(&table(&twice), &source(&[("sam", r#""SAM_X""#)]), &[]),
        ["SAM_X: has two rows"]
    );
}

#[test]
fn a_grammar_id_needs_an_implemented_row_of_its_format() {
    let ids = [("bed".to_string(), "BED_X".to_string())];
    let emitted = source(&[("bed", r#""BED_X""#), ("sam", r#""BED_X""#)]);
    let want = ["BED_X: named by bed.abnf but has no implemented bed row"];
    let check = |format| problems(&table(&[("BED_X", format, IMPLEMENTED)]), &emitted, &ids);
    assert_eq!(check("bed"), NONE);
    assert_eq!(check("sam"), want);
    assert_eq!(problems(&[], &source(&[]), &ids), want);
    let planned = table(&[("BED_X", "bed", "planned")]);
    assert_eq!(problems(&planned, &source(&[]), &ids), want);
}

#[test]
fn an_fai_grammar_id_must_stay_out_of_the_source_and_the_table() {
    let ids = [(FAI.to_string(), "FAI_X".to_string())];
    let stale = "FAI_X: now a code, so the fai exception is stale".to_string();
    assert_eq!(problems(&[], &source(&[]), &ids), NONE);
    let in_source = problems(&[], &source(&[("fasta_index", r#""FAI_X""#)]), &ids);
    assert!(in_source.contains(&stale), "{in_source:?}");
    let in_table = problems(&table(&[("FAI_X", "fai", "planned")]), &source(&[]), &ids);
    assert_eq!(in_table, [stale]);
}

#[test]
fn a_literal_is_a_code_only_in_the_two_known_forms() {
    for (literal, want) in [
        ("SAM_CR", Some("SAM_CR")),
        ("VCF_A2", Some("VCF_A2")),
        ("BIO_ERR_FASTA", Some("FASTA")),
        ("BIO_ERR_BAM_MAGIC: x {n}", Some("BAM_MAGIC")),
        ("BIO_ERR_{rule}: line", None),
        ("BIO_ERR_", None),
        ("SAM", None),
        ("SAM_CR: x", None),
        ("SAM_cr", None),
        ("_SAM", None),
        ("2_X", None),
        ("", None),
    ] {
        assert_eq!(code_in(literal), want, "{literal:?}");
    }
}

#[test]
fn test_code_is_not_source_unless_it_is_outside_an_inline_mod() {
    let text = "fn a() { f(\"IN_CODE\"); } // \"IN_COMMENT\"\n\
        #[cfg(test)]\nmod x;\n\
        #[cfg(test)]\nfn b() { f(\"IN_TEST_ITEM\"); }\n\
        #[cfg(test)]\nmod tests { const T: &str = \"IN_TEST_MOD\"; }\n\
        #[cfg(test)]\npub(crate) mod more {\n    const T: &str = \"IN_MORE\";\n}\n";
    // `mod tests { .. }` on one line is not recognised as opening a mod, so its code
    // counts; the crate's test mods all open with `{` at the end of the line.
    let found: Vec<_> = source(&[("a", text)]).into_keys().collect();
    assert_eq!(found, ["IN_CODE", "IN_TEST_ITEM", "IN_TEST_MOD"]);
}

#[test]
fn a_scan_error_names_the_file() {
    let err = add_source("bed", "\"open", &mut Emitted::new()).expect_err("unterminated");
    assert!(err.starts_with("bed.rs: "), "{err}");
}

#[test]
fn every_source_file_is_scanned_or_refused() {
    assert_eq!(classify("sam.rs", false), Ok(Entry::Scan("sam")));
    assert_eq!(classify("sam_tests.rs", false), Ok(Entry::Skip));
    assert_eq!(classify("notes.md", false), Ok(Entry::Skip));
    assert_eq!(classify("grammar_tests", true), Ok(Entry::Skip));
    assert_eq!(
        classify("sam", true),
        Err("src/sam/ is not read by this check".to_string())
    );
}
