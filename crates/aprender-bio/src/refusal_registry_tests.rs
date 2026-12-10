//! Row-shape checks for `tables/refusal-codes.yaml` and `tables/lenient-rules.yaml`.
//!
//! This module checks the shape of each row only: the six known keys, no key
//! repeated, none empty, a defined status, an allowed exit code. It does not read
//! any format source: `refusal_source_tests` checks the codes against it. Neither shows
//! that a code is reachable, or that a `reason` or `planted_defect` text is true.

use crate::cli_ops::{EXIT_INPUT_UNUSABLE, EXIT_REFUSED};
use std::collections::BTreeSet;

pub(crate) const REGISTRY: &str = include_str!("../tables/refusal-codes.yaml");
const LENIENT: &str = include_str!("../tables/lenient-rules.yaml");
const STATUSES: [&str; 2] = ["implemented", "planned"];

#[derive(Default)]
pub(crate) struct Row {
    pub(crate) code: String,
    pub(crate) format: String,
    exit_code: String,
    pub(crate) status: String,
    reason: String,
    planted_defect: String,
    /// Keys already seen in this row, whatever their value.
    seen: BTreeSet<String>,
}

/// How an error names a row: its code, or its 1-based position when the code is empty.
fn label(idx: usize, code: &str) -> String {
    if code.is_empty() {
        format!("row {idx}")
    } else {
        code.to_string()
    }
}

/// The inside of a value quoted with `"` or `'`, when only a `#` comment follows it.
fn unquote(value: &str) -> Option<&str> {
    let q = value.chars().next().filter(|&c| c == '"' || c == '\'')?;
    let rest = &value[1..];
    let end = rest.find(q)?;
    let tail = rest[end + 1..].trim();
    (tail.is_empty() || tail.starts_with('#')).then_some(&rest[..end])
}

/// Splits `- key: value` or `key: value`. These read as empty: a bare `key:`, a value
/// that is only a `#` comment, `""`, `''` or a quoted blank, and an unquoted `~`,
/// `null`, `Null` or `NULL` (the YAML core-schema nulls), each with an optional
/// trailing `#` comment. A quoted `"null"` is text. A value may be quoted either way.
fn split_field(t: &str) -> Option<(bool, &str, String)> {
    let (item, body) = match t.strip_prefix("- ") {
        Some(body) => (true, body),
        None => (false, t),
    };
    let (key, value) = match body.split_once(": ") {
        Some((key, value)) => (key, value.trim()),
        None => (body.strip_suffix(':')?, ""),
    };
    let value = match unquote(value) {
        Some(inner) => inner.trim(),
        None => {
            let bare = if value.starts_with('#') {
                ""
            } else {
                let cut = value
                    .char_indices()
                    .find(|&(i, c)| c == '#' && value[..i].ends_with(char::is_whitespace))
                    .map_or(value.len(), |(i, _)| i);
                value[..cut].trim()
            };
            match bare {
                "~" | "null" | "Null" | "NULL" => "",
                _ => bare,
            }
        }
    };
    Some((item, key, value.to_string()))
}

fn field_mut<'r>(row: &'r mut Row, key: &str) -> Option<&'r mut String> {
    match key {
        "code" => Some(&mut row.code),
        "format_or_kernel" => Some(&mut row.format),
        "exit_code" => Some(&mut row.exit_code),
        "status" => Some(&mut row.status),
        "reason" => Some(&mut row.reason),
        "planted_defect" => Some(&mut row.planted_defect),
        _ => None,
    }
}

fn apply_field(rows: &mut Vec<Row>, item: bool, key: &str, value: String) -> Result<(), String> {
    if item {
        if key != "code" {
            return Err(format!(
                "row {}: a row must open with `code`, not {key:?}",
                rows.len() + 1
            ));
        }
        rows.push(Row::default());
    }
    let idx = rows.len();
    let row = rows
        .last_mut()
        .ok_or_else(|| "key before any row".to_string())?;
    let at = label(idx, &row.code);
    if !row.seen.insert(key.to_string()) {
        return Err(format!("{at}: key {key:?} repeated in one row"));
    }
    let field = field_mut(row, key).ok_or_else(|| format!("{at}: unknown key {key:?}"))?;
    *field = value;
    Ok(())
}

pub(crate) fn parse_rows(registry: &str) -> Result<Vec<Row>, String> {
    let mut rows: Vec<Row> = Vec::new();
    let mut in_codes = false;
    for (n, line) in registry.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if t == "codes:" && !in_codes {
            in_codes = true;
            continue;
        }
        let at = format!("line {}", n + 1);
        if !in_codes {
            return Err(format!("{at}: expected `codes:` before any row"));
        }
        let (item, key, value) =
            split_field(t).ok_or_else(|| format!("{at}: not a `key: value` line: {t}"))?;
        apply_field(&mut rows, item, key, value).map_err(|e| format!("{at}: {e}"))?;
    }
    Ok(rows)
}

/// Per-row shape: required fields, a defined status, an allowed exit code.
fn check_row(idx: usize, row: &Row, problems: &mut Vec<String>) {
    let at = label(idx, &row.code);
    for (key, value) in [
        ("code", &row.code),
        ("format_or_kernel", &row.format),
        ("exit_code", &row.exit_code),
        ("status", &row.status),
        ("reason", &row.reason),
        ("planted_defect", &row.planted_defect),
    ] {
        if value.is_empty() {
            problems.push(format!("{at}: missing key {key}"));
        }
    }
    // 4 and 12 are the cli_ops constants. 15 (writer refusals, unsupported versions)
    // has no source constant: this table is its only definition.
    let allowed = [EXIT_INPUT_UNUSABLE, EXIT_REFUSED, 15];
    let exit_ok = allowed.iter().any(|e| e.to_string() == row.exit_code);
    if !row.exit_code.is_empty() && !exit_ok {
        problems.push(format!(
            "{at}: exit_code {:?} is not one of {allowed:?}",
            row.exit_code
        ));
    }
    if !row.status.is_empty() && !STATUSES.contains(&row.status.as_str()) {
        problems.push(format!("{at}: undefined status {:?}", row.status));
    }
}

/// Every problem found; empty means every row has the declared shape.
fn check_registry(registry: &str) -> Vec<String> {
    let rows = match parse_rows(registry) {
        Ok(rows) => rows,
        Err(e) => return vec![format!("registry does not parse: {e}")],
    };
    let mut problems = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        check_row(i + 1, row, &mut problems);
    }
    problems
}

/// `Ok` when the table has no entry; the error names the first entry line.
fn check_lenient(text: &str) -> Result<(), String> {
    let mut body = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    match (body.next(), body.next()) {
        (Some("rules: []"), None) => Ok(()),
        (first, _) => Err(format!(
            "lenient-rules.yaml has content beyond `rules: []` (first: {first:?}): give each entry a test that executes its opt-in, then change this check"
        )),
    }
}

const NONE: [String; 0] = [];

const GOOD: [(&str, &str); 6] = [
    ("code", "SAM_B"),
    ("format_or_kernel", "sam"),
    ("exit_code", "4"),
    ("status", "implemented"),
    ("reason", "r"),
    ("planted_defect", "p"),
];

/// `GOOD` with one key's value replaced.
fn with<'a>(key: &str, value: &'a str) -> Vec<(&'static str, &'a str)> {
    GOOD.iter()
        .map(|&(k, v)| (k, if k == key { value } else { v }))
        .collect()
}

fn render(fields: &[(&str, &str)]) -> String {
    fields
        .iter()
        .enumerate()
        .map(|(i, (k, v))| format!("{}{k}: {v}\n", if i == 0 { "  - " } else { "    " }))
        .collect()
}

/// A valid first row `SAM_A`, then `second` as row 2, so a fault names row 2.
fn fixture(second: &[(&str, &str)]) -> String {
    format!(
        "codes:\n{}{}",
        render(&with("code", "SAM_A")),
        render(second)
    )
}

#[test]
fn real_table_rows_have_the_declared_shape() {
    let rows = parse_rows(REGISTRY).expect("registry parses");
    assert!(!rows.is_empty(), "registry has no rows");
    assert_eq!(check_registry(REGISTRY), NONE);
}

#[test]
fn checker_accepts_both_defined_statuses_and_all_three_exit_codes() {
    let (four, twelve) = (EXIT_INPUT_UNUSABLE.to_string(), EXIT_REFUSED.to_string());
    for exit in [four.as_str(), twelve.as_str(), "15"] {
        assert_eq!(check_registry(&fixture(&with("exit_code", exit))), NONE);
    }
    for status in STATUSES {
        assert_eq!(check_registry(&fixture(&with("status", status))), NONE);
    }
}

#[test]
fn checker_names_the_row_for_a_bad_exit_code_or_status() {
    for exit in ["7", "0", "abc", "256", "+4", "04", "-4"] {
        assert_eq!(
            check_registry(&fixture(&with("exit_code", exit))),
            [format!(
                "SAM_B: exit_code {exit:?} is not one of [4, 12, 15]"
            )]
        );
    }
    assert_eq!(
        check_registry(&fixture(&with("status", "done"))),
        ["SAM_B: undefined status \"done\""]
    );
}

/// The spellings `split_field` documents as empty.
const EMPTIES: [&str; 15] = [
    "\"\"",
    "''",
    "~",
    "null",
    "Null",
    "NULL",
    "",
    "# todo",
    "~ # todo",
    "null # todo",
    "~\t# todo",
    "null\t# todo",
    "\" \"",
    "'  '",
    "\"\" # todo",
];

#[test]
fn quoted_text_that_looks_like_a_null_or_a_comment_is_not_empty() {
    for text in [
        "\"null\"",
        "'~'",
        "\"# x\"",
        "\"a # b\"",
        "a # b",
        // No space before the `#`, so it starts no comment and `~` is not alone.
        "~#x",
        // Text after the closing quote, so the value is not the quoted blank.
        "\"\" x",
    ] {
        assert_eq!(
            check_registry(&fixture(&with("reason", text))),
            NONE,
            "{text}"
        );
    }
}

#[test]
fn checker_names_the_row_and_key_of_every_missing_or_empty_field() {
    for &(key, _) in &GOOD[1..] {
        let absent: Vec<_> = GOOD.iter().copied().filter(|&(k, _)| k != key).collect();
        let want = [format!("SAM_B: missing key {key}")];
        assert_eq!(check_registry(&fixture(&absent)), want, "{key} absent");
        // Every spelling in `EMPTIES`, the bare `key:` included.
        for empty in EMPTIES {
            assert_eq!(
                check_registry(&fixture(&with(key, empty))),
                want,
                "{key} empty as {empty:?}"
            );
        }
    }
    // An empty code is named by position, in every spelling.
    for empty in EMPTIES {
        assert_eq!(
            check_registry(&fixture(&with("code", empty))),
            ["row 2: missing key code"],
            "code empty as {empty:?}"
        );
    }
    // An absent code: the row cannot open, and the error still names row 2 (line 8).
    assert_eq!(
        check_registry(&fixture(&GOOD[1..])),
        [format!(
            "registry does not parse: line 8: row 2: a row must open with `code`, not {:?}",
            GOOD[1].0
        )]
    );
}

#[test]
fn checker_refuses_every_repeated_key_in_every_order() {
    const EMPTY: &str = "\"\"";
    for (i, &(key, value)) in GOOD.iter().enumerate() {
        // Every order of empty and non-empty: an emptiness-based duplicate check
        // misses a repeat after an empty first value.
        for (first, second) in [(value, "x"), (value, EMPTY), (EMPTY, "x"), (EMPTY, EMPTY)] {
            let mut fields = Vec::new();
            for &(k, v) in &GOOD {
                fields.push((k, if k == key { first } else { v }));
                if k == key {
                    fields.push((k, second));
                }
            }
            let at = if key == "code" && first == EMPTY {
                "row 2"
            } else {
                "SAM_B"
            };
            // Row 2 starts on line 8; the repeat is the line after the key's own.
            let want = format!(
                "registry does not parse: line {}: {at}: key {key:?} repeated in one row",
                8 + i + 1
            );
            assert_eq!(
                check_registry(&fixture(&fields)),
                [want],
                "{key}: {first} then {second}"
            );
        }
    }
}

#[test]
fn checker_refuses_an_unknown_key_by_name() {
    let mut fields = with("code", "SAM_B");
    fields.push(("colour", "red"));
    assert_eq!(
        check_registry(&fixture(&fields)),
        ["registry does not parse: line 14: SAM_B: unknown key \"colour\""]
    );
}

#[test]
fn checker_refuses_malformed_structure_with_the_line() {
    let cases = [
        ("  - code: A\n", "line 1: expected `codes:` before any row"),
        (
            "codes:\n  - status: implemented\n",
            "line 2: row 1: a row must open with `code`, not \"status\"",
        ),
        ("codes:\n    code: x\n", "line 2: key before any row"),
        ("codes:\n  junk\n", "line 2: not a `key: value` line: junk"),
    ];
    for (registry, want) in cases {
        assert_eq!(
            check_registry(registry),
            [format!("registry does not parse: {want}")]
        );
    }
}

#[test]
fn lenient_rules_table_is_empty() {
    assert_eq!(check_lenient(LENIENT), Ok(()));
}

#[test]
fn lenient_check_names_an_entry_when_the_table_gains_one() {
    for (text, first) in [
        ("rules:\n  - name: x\n", "Some(\"rules:\")"),
        ("rules: []\nextra: 1\n", "Some(\"rules: []\")"),
        ("", "None"),
    ] {
        let err = check_lenient(text).expect_err("must refuse");
        assert!(err.contains(&format!("(first: {first})")), "{err}");
    }
    assert_eq!(check_lenient("# c\n\nrules: []\n"), Ok(()));
}
