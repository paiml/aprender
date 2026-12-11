//! BED3 and BED6 read and deterministic write (`BIO-BED-001`).
//!
//! Strictness choices (`BIO-STRICT-001` / `BIO-REFUSE-001`):
//! - Only tab-delimited BED3 and BED6 are read; columns 4, 5 and 7 to 12 are
//!   `BED_UNSUPPORTED_COLUMNS`; blank, space-delimited or mixed-width lines are
//!   `BED_COLUMN_COUNT`.
//! - `#`, `track` and `browser` headers are skipped only when tab-free; any
//!   tab-delimited line (such as `#chrom\tstart\tend`) is data.
//! - BED6 scores must be integers in `0..=1000` (`.`, floats -> `BED_SCORE_RANGE`).
//! - CRLF (`\r\n`) endings are accepted; bare `\r` and field whitespace are
//!   `BED_FIELD_WHITESPACE`; UTF-8 BOM is `BED_FIELD_BOM`.

use std::fmt;

/// Strand of a BED6 feature: `+`, `-`, or `.` (no strand, UCSC BED6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strand {
    Plus,
    Minus,
    Unstranded,
}

/// The BED6 columns, present only on a six-column record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bed6 {
    pub name: String,
    pub score: u32,
    pub strand: Strand,
}

/// One BED3 or BED6 record. `start` is 0-based, `end` is exclusive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BedRecord {
    pub chrom: String,
    pub start: u64,
    pub end: u64,
    pub bed6: Option<Bed6>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BedError {
    Malformed { line: usize, rule: &'static str },
    UnsupportedColumns { line: usize, columns: usize },
}

impl fmt::Display for BedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { line, rule } => {
                write!(f, "BIO_ERR_{rule}: line {line} is not valid BED")
            }
            Self::UnsupportedColumns { line, columns } => write!(
                f,
                "BIO_ERR_BED_UNSUPPORTED_COLUMNS: line {line} has {columns} columns"
            ),
        }
    }
}

impl std::error::Error for BedError {}

pub fn parse(text: &str) -> Result<Vec<BedRecord>, BedError> {
    let mut records = Vec::new();
    let mut width = None;
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        if raw.contains('\r') {
            return Err(malformed(line, "BED_FIELD_WHITESPACE"));
        }
        refuse_bom_and_control_in_header(line, raw)?;
        if is_header(raw) {
            continue;
        }
        let fields: Vec<&str> = raw.split('\t').collect();
        match fields.len() {
            3 | 6 if width.is_some_and(|w| w != fields.len()) => {
                return Err(malformed(line, "BED_COLUMN_COUNT"))
            }
            3 => records.push(parse_bed3(line, &fields)?),
            6 => records.push(parse_bed6(line, &fields)?),
            4 | 5 | 7..=12 => {
                return Err(BedError::UnsupportedColumns {
                    line,
                    columns: fields.len(),
                })
            }
            _ => return Err(malformed(line, "BED_COLUMN_COUNT")),
        }
        width = Some(fields.len());
    }
    Ok(records)
}

/// Writes one LF-terminated, tab-delimited line per record, in slice order,
/// with no header lines. [`parse`] reads the output back to the same records.
///
/// A refusal names its rule and the 1-based line the record would occupy. All
/// records must have the first record's width (`BED_COLUMN_COUNT`). A `chrom`
/// that starts with `#` or equals `track` or `browser` is refused
/// (`BED_RESERVED_CHROM`): [`parse`] keeps such a tab-delimited line as data,
/// but a reader that tests only the line's start would drop it as a header.
pub fn format_bed(records: &[BedRecord]) -> Result<String, BedError> {
    let mut out = String::new();
    let six = records.first().is_some_and(|r| r.bed6.is_some());
    for (index, record) in records.iter().enumerate() {
        let line = index + 1;
        if record.bed6.is_some() != six {
            return Err(malformed(line, "BED_COLUMN_COUNT"));
        }
        out.push_str(&format_bed3(line, record)?);
        if let Some(bed6) = &record.bed6 {
            out.push_str(&format_bed6(line, bed6)?);
        }
        out.push('\n');
    }
    Ok(out)
}

pub(crate) fn format_bed3(line: usize, record: &BedRecord) -> Result<String, BedError> {
    let chrom = name_field(line, &record.chrom)?;
    if chrom.starts_with('#') || chrom == "track" || chrom == "browser" {
        return Err(malformed(line, "BED_RESERVED_CHROM"));
    }
    if record.end < record.start {
        return Err(malformed(line, "BED_END_BEFORE_START"));
    }
    Ok(format!("{chrom}\t{}\t{}", record.start, record.end))
}

/// Columns 4 to 6, each with its leading tab.
pub(crate) fn format_bed6(line: usize, bed6: &Bed6) -> Result<String, BedError> {
    let name = name_field(line, &bed6.name)?;
    if bed6.score > 1000 {
        return Err(malformed(line, "BED_SCORE_RANGE"));
    }
    let strand = match bed6.strand {
        Strand::Plus => '+',
        Strand::Minus => '-',
        Strand::Unstranded => '.',
    };
    Ok(format!("\t{name}\t{}\t{strand}", bed6.score))
}

/// Header and comment lines are not fields, but they still get the BOM and
/// control-byte refusals. Tab-delimited lines are data and are checked per field.
pub(crate) fn refuse_bom_and_control_in_header(line: usize, raw: &str) -> Result<(), BedError> {
    if raw.contains('\u{feff}') {
        return Err(malformed(line, "BED_FIELD_BOM"));
    }
    if is_header(raw) && raw.chars().any(char::is_control) {
        return Err(malformed(line, "BED_FIELD_CONTROL"));
    }
    Ok(())
}

pub(crate) fn malformed(line: usize, rule: &'static str) -> BedError {
    BedError::Malformed { line, rule }
}

pub(crate) fn is_header(raw: &str) -> bool {
    if raw.contains('\t') {
        return false;
    }
    raw.starts_with('#')
        || ["track", "browser"].iter().any(|kw| {
            raw == *kw
                || raw
                    .strip_prefix(kw)
                    .is_some_and(|rest| rest.starts_with(' '))
        })
}

fn parse_bed3(line: usize, fields: &[&str]) -> Result<BedRecord, BedError> {
    let chrom = name_field(line, fields[0])?;
    let start = coordinate(line, fields[1])?;
    let end = coordinate(line, fields[2])?;
    if end < start {
        return Err(malformed(line, "BED_END_BEFORE_START"));
    }
    Ok(BedRecord {
        chrom: chrom.to_string(),
        start,
        end,
        bed6: None,
    })
}

pub(crate) fn parse_bed6(line: usize, fields: &[&str]) -> Result<BedRecord, BedError> {
    let mut record = parse_bed3(line, &fields[..3])?;
    let name = name_field(line, fields[3])?;
    let score = score(line, fields[4])?;
    let strand = match name_field(line, fields[5])? {
        "+" => Strand::Plus,
        "-" => Strand::Minus,
        "." => Strand::Unstranded,
        _ => return Err(malformed(line, "BED_STRAND")),
    };
    record.bed6 = Some(Bed6 {
        name: name.to_string(),
        score,
        strand,
    });
    Ok(record)
}

pub(crate) fn name_field(line: usize, field: &str) -> Result<&str, BedError> {
    if field.is_empty() {
        return Err(malformed(line, "BED_EMPTY_FIELD"));
    }
    if field.chars().any(char::is_whitespace) {
        return Err(malformed(line, "BED_FIELD_WHITESPACE"));
    }
    if field.chars().any(char::is_control) {
        return Err(malformed(line, "BED_FIELD_CONTROL"));
    }
    if field.contains('\u{feff}') {
        return Err(malformed(line, "BED_FIELD_BOM"));
    }
    Ok(field)
}

/// ASCII digits only: `str::parse` would also accept a leading `+`.
pub(crate) fn all_digits(field: &str) -> bool {
    !field.is_empty() && field.bytes().all(|b| b.is_ascii_digit())
}

pub(crate) fn coordinate(line: usize, field: &str) -> Result<u64, BedError> {
    name_field(line, field)?;
    if !all_digits(field) {
        return Err(malformed(line, "BED_COORD_NOT_INTEGER"));
    }
    field
        .parse()
        .map_err(|_| malformed(line, "BED_COORD_NOT_INTEGER"))
}

fn score(line: usize, field: &str) -> Result<u32, BedError> {
    name_field(line, field)?;
    match field.parse::<u32>() {
        Ok(value) if all_digits(field) && value <= 1000 => Ok(value),
        _ => Err(malformed(line, "BED_SCORE_RANGE")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(text: &str) -> BedError {
        parse(text).expect_err("expected a refusal")
    }

    #[test]
    fn parses_bed3_and_bed6() {
        let got = parse("chr1\t100\t200\nchr2\t0\t5\r\n").expect("valid BED3");
        let spans: Vec<_> = got.iter().map(|r| (&r.chrom[..], r.start, r.end)).collect();
        assert_eq!(spans, [("chr1", 100, 200), ("chr2", 0, 5)]);
        let text = "chr1\t1\t2\tp\t500\t+\nchr1\t3\t4\tp\t500\t-\nchr1\t5\t6\tp\t500\t.\n";
        let strands: Vec<_> = parse(text)
            .expect("valid BED6")
            .iter()
            .filter_map(|r| r.bed6.as_ref().map(|b| b.strand))
            .collect();
        assert_eq!(strands, [Strand::Plus, Strand::Minus, Strand::Unstranded]);
    }

    #[test]
    fn headers_skip_only_without_a_tab_and_count_in_line_numbers() {
        let text = "track name=x\n#comment\nbrowser position chr1\nchr1\t1\t2\nchr1\t5\t2\n";
        assert_eq!(refused(text), malformed(5, "BED_END_BEFORE_START"));
        assert_eq!(
            refused("browser 1\t5\t10\n"),
            malformed(1, "BED_FIELD_WHITESPACE")
        );
        assert_eq!(parse("#chr1\t1\t2\n").expect("tab is data").len(), 1);
        assert_eq!(parse("track\t1\t2\n").expect("tab is data").len(), 1);
        assert_eq!(
            refused("#chrom\tstart\tend\n"),
            malformed(1, "BED_COORD_NOT_INTEGER")
        );
        assert_eq!(
            refused("#chrom\tstart\tend\tname\tscore\tstrand\n"),
            malformed(1, "BED_COORD_NOT_INTEGER")
        );
    }

    #[test]
    fn refuses_each_rule_by_name() {
        let thirteen = "chr1\t1\t2\tx\tx\tx\tx\tx\tx\tx\tx\tx\tx\n";
        let cases = [
            ("chr1\n", malformed(1, "BED_COLUMN_COUNT")),
            ("\n", malformed(1, "BED_COLUMN_COUNT")),
            ("chr1\t1\n", malformed(1, "BED_COLUMN_COUNT")),
            (thirteen, malformed(1, "BED_COLUMN_COUNT")),
            (
                "chr1\t1\t2\nchr1\t1\t2\tp\t5\t+\n",
                malformed(2, "BED_COLUMN_COUNT"),
            ),
            (
                "chr1\t1\t2\tp\t5\t+\nchr1\t1\t2\n",
                malformed(2, "BED_COLUMN_COUNT"),
            ),
            (
                "chr1\t1\t2\tn\n",
                BedError::UnsupportedColumns {
                    line: 1,
                    columns: 4,
                },
            ),
            (
                "chr1\t1\t2\tn\t5\n",
                BedError::UnsupportedColumns {
                    line: 1,
                    columns: 5,
                },
            ),
            (
                "chr1\t1\t2\ta\t1\t+\t1\n",
                BedError::UnsupportedColumns {
                    line: 1,
                    columns: 7,
                },
            ),
            ("chr1\t+1\t2\n", malformed(1, "BED_COORD_NOT_INTEGER")),
            ("chr1\t-1\t2\n", malformed(1, "BED_COORD_NOT_INTEGER")),
            ("chr1\t1\t2.5\n", malformed(1, "BED_COORD_NOT_INTEGER")),
            (
                "chr1\t18446744073709551616\t1\n",
                malformed(1, "BED_COORD_NOT_INTEGER"),
            ),
            ("chr1\t9\t3\n", malformed(1, "BED_END_BEFORE_START")),
            ("\t1\t2\n", malformed(1, "BED_EMPTY_FIELD")),
            ("chr1\t \t2\n", malformed(1, "BED_FIELD_WHITESPACE")),
            ("chr1\t1\t2\tp\t\t+\n", malformed(1, "BED_EMPTY_FIELD")),
            ("chr1\t1\t2\tp\t5\tx\n", malformed(1, "BED_STRAND")),
            ("chr1\t1\t2\tp\t5\t\n", malformed(1, "BED_EMPTY_FIELD")),
            (
                "chr1\t1\t2\tp\t5\t+ \n",
                malformed(1, "BED_FIELD_WHITESPACE"),
            ),
            (
                "chr1\t1\t2\tp\t5\t \n",
                malformed(1, "BED_FIELD_WHITESPACE"),
            ),
            ("chr1\t1\t2\tp\t1001\t+\n", malformed(1, "BED_SCORE_RANGE")),
            ("chr1\t1\t2\tp\t-1\t+\n", malformed(1, "BED_SCORE_RANGE")),
            ("chr1\t1\t2\tp\t+5\t+\n", malformed(1, "BED_SCORE_RANGE")),
            ("chr1\t1\t2\tp\t.\t+\n", malformed(1, "BED_SCORE_RANGE")),
            ("chr1\t1\t2\tp\t5.5\t+\n", malformed(1, "BED_SCORE_RANGE")),
            ("chr1\t1\t2\tp\tabc\t+\n", malformed(1, "BED_SCORE_RANGE")),
            ("chr1 100 200\n", malformed(1, "BED_COLUMN_COUNT")),
            ("chr1\t1\t2\r", malformed(1, "BED_FIELD_WHITESPACE")),
            ("chr1\t1\t2\rx\n", malformed(1, "BED_FIELD_WHITESPACE")),
        ];
        for (text, want) in cases {
            assert_eq!(refused(text), want, "input {text:?}");
        }
    }

    #[test]
    fn refuses_control_bytes_in_chrom_by_name() {
        for text in [
            "chr\u{0}1\t1\t2\n",
            "chr\u{1}1\t1\t2\n",
            "chr\u{7f}1\t1\t2\n",
        ] {
            assert_eq!(refused(text), malformed(1, "BED_FIELD_CONTROL"), "{text:?}");
        }
    }

    #[test]
    fn refuses_utf8_bom_in_chrom_by_name() {
        assert_eq!(
            refused("\u{feff}chr1\t1\t2\n"),
            malformed(1, "BED_FIELD_BOM")
        );
    }

    #[test]
    fn refuses_bom_on_header_and_comment_lines_by_name() {
        assert_eq!(refused("\u{feff}#comment\n"), malformed(1, "BED_FIELD_BOM"));
        assert_eq!(
            refused("\u{feff}track name=x\n"),
            malformed(1, "BED_FIELD_BOM")
        );
    }

    #[test]
    fn refuses_control_bytes_on_header_lines_by_name() {
        assert_eq!(refused("#note\u{0}x\n"), malformed(1, "BED_FIELD_CONTROL"));
    }

    #[test]
    fn valid_edges_and_empty_inputs_parse() {
        assert!(parse("chr1\t1\t2\tp\t0\t+\n").is_ok());
        assert!(parse("chr1\t1\t2\tp\t1000\t+\n").is_ok());
        assert_eq!(parse("chr1\t4\t4\n").expect("zero-length").len(), 1);
        assert_eq!(parse("").expect("empty").len(), 0);
        assert_eq!(parse("track name=x\n").expect("header only").len(), 0);
    }

    #[test]
    fn display_names_the_rule_code_and_line() {
        let e = malformed(3, "BED_ROW");
        assert_eq!(e.to_string(), "BIO_ERR_BED_ROW: line 3 is not valid BED");
        let cols = BedError::UnsupportedColumns {
            line: 1,
            columns: 4,
        };
        assert_eq!(
            cols.to_string(),
            "BIO_ERR_BED_UNSUPPORTED_COLUMNS: line 1 has 4 columns"
        );
    }

    fn rec(chrom: &str, start: u64, end: u64, name: Option<&str>) -> BedRecord {
        let bed6 = name.map(|name| Bed6 {
            name: name.to_string(),
            score: 1000,
            strand: Strand::Minus,
        });
        let chrom = chrom.to_string();
        BedRecord {
            chrom,
            start,
            end,
            bed6,
        }
    }

    #[test]
    fn format_writes_exact_bytes_that_parse_back() {
        for text in [
            "",
            "chr1\t0\t0\nchr2\t5\t18446744073709551615\n",
            "chr1\t1\t2\ttrack\t0\t+\nchr1\t3\t4\t#n\t7\t-\nchr1\t5\t6\tbrowser\t1000\t.\n",
            "track1\t1\t2\nbrowser_x\t1\t2\nchr#1\t1\t2\n",
        ] {
            let records = parse(text).expect("valid BED");
            assert_eq!(format_bed(&records).expect("writable"), text);
        }
    }

    #[test]
    fn format_refuses_chrom_names_that_look_like_headers() {
        for chrom in ["#", "#chr1", "track", "browser"] {
            let records = [rec("chr1", 1, 2, None), rec(chrom, 1, 2, None)];
            let want = Err(malformed(2, "BED_RESERVED_CHROM"));
            assert_eq!(format_bed(&records), want, "chrom {chrom:?}");
        }
    }

    #[test]
    fn format_refuses_mixed_bed3_and_bed6() {
        let (three, six) = (rec("chr1", 1, 2, None), rec("chr1", 1, 2, Some("p")));
        for records in [[three.clone(), six.clone()], [six, three]] {
            let want = Err(malformed(2, "BED_COLUMN_COUNT"));
            assert_eq!(format_bed(&records), want);
        }
    }

    #[test]
    fn format_refuses_each_invalid_field_by_name() {
        let mut high = rec("chr1", 1, 2, Some("p"));
        high.bed6.as_mut().expect("BED6").score = 1001;
        let cases = [
            (rec("", 1, 2, None), "BED_EMPTY_FIELD"),
            (rec("track x", 1, 2, None), "BED_FIELD_WHITESPACE"),
            (rec("chr1\n", 1, 2, None), "BED_FIELD_WHITESPACE"),
            (rec("chr\u{0}", 1, 2, None), "BED_FIELD_CONTROL"),
            (rec("\u{feff}chr1", 1, 2, None), "BED_FIELD_BOM"),
            (rec("chr1", 9, 3, None), "BED_END_BEFORE_START"),
            (rec("chr1", 1, 2, Some("")), "BED_EMPTY_FIELD"),
            (rec("chr1", 1, 2, Some("a\tb")), "BED_FIELD_WHITESPACE"),
            (high, "BED_SCORE_RANGE"),
        ];
        for (record, rule) in cases {
            let want = Err(malformed(1, rule));
            assert_eq!(
                format_bed(std::slice::from_ref(&record)),
                want,
                "{record:?}"
            );
        }
    }

    #[test]
    fn format_refuses_tab_and_newline_in_chrom_bed3_and_bed6() {
        for chrom in ["chr\t1", "chr1\n"] {
            for record in [rec(chrom, 1, 2, None), rec(chrom, 1, 2, Some("p"))] {
                assert_eq!(
                    format_bed(std::slice::from_ref(&record)),
                    Err(malformed(1, "BED_FIELD_WHITESPACE")),
                    "chrom {chrom:?}, bed6 {}",
                    record.bed6.is_some()
                );
            }
        }
    }

    #[test]
    fn format_clean_records_round_trip_through_parse() {
        let three = vec![rec("chr1", 0, 0, None), rec("chr2", 5, 9, None)];
        let text = format_bed(&three).expect("clean BED3 writes");
        assert_eq!(parse(&text).expect("writer output parses"), three);
        let six = vec![
            rec("chrX", 3, 4, Some("feat_1")),
            rec("chrX", 7, 8, Some("feat_2")),
        ];
        let text = format_bed(&six).expect("clean BED6 writes");
        assert_eq!(parse(&text).expect("writer output parses"), six);
    }

    #[test]
    fn every_bed_row_of_the_refusal_table_has_an_executed_defect() {
        use crate::refusal_registry_tests::{parse_rows, REGISTRY};
        use std::collections::BTreeSet;

        let reserved = format_bed(&[rec("track", 1, 2, None)]).expect_err("reserved chrom");
        let cases = [
            ("BED_END_BEFORE_START", refused("chr1\t10\t5\n")),
            ("BED_SCORE_RANGE", refused("chr1\t1\t2\tn\t1001\t+\n")),
            (
                "BED_COLUMN_COUNT",
                refused("chr1\t1\t2\nchr1\t1\t2\tn\t5\t+\n"),
            ),
            ("BED_FIELD_WHITESPACE", refused("chr1\t1\t2\ta b\t5\t+\n")),
            ("BED_FIELD_BOM", refused("\u{feff}chr1\t1\t2\n")),
            ("BED_FIELD_CONTROL", refused("track \u{1}x\n")),
            ("BED_EMPTY_FIELD", refused("chr1\t\t2\n")),
            ("BED_COORD_NOT_INTEGER", refused("chr1\t+5\t6\n")),
            ("BED_STRAND", refused("chr1\t1\t2\tn\t5\tx\n")),
            ("BED_RESERVED_CHROM", reserved),
            ("BED_UNSUPPORTED_COLUMNS", refused("chr1\t1\t2\tn\n")),
        ];
        let mut executed = BTreeSet::new();
        for (code, error) in cases {
            let message = error.to_string();
            assert!(
                message.starts_with(&format!("BIO_ERR_{code}: ")),
                "{code}: got {message}"
            );
            executed.insert(code.to_string());
        }
        let listed: BTreeSet<String> = parse_rows(REGISTRY)
            .expect("registry parses")
            .into_iter()
            .filter(|r| r.format == "bed" && r.status == "implemented")
            .map(|r| r.code)
            .collect();
        assert_eq!(executed, listed, "BED defects run here and BED table rows");
    }

    #[test]
    fn a_line_that_breaks_two_rules_is_refused_under_the_first() {
        let cases = [
            // A carriage return inside a line comes before the BOM and header checks.
            ("#a\rb\n", "BED_FIELD_WHITESPACE"),
            ("a\r\u{feff}\n", "BED_FIELD_WHITESPACE"),
            // A BOM comes before the header control check and before every field check.
            ("#\u{feff}\u{1}\n", "BED_FIELD_BOM"),
            ("\u{feff}a b\t1\t2\n", "BED_FIELD_BOM"),
            // A header line has no whitespace check, so VT and FF are control there.
            ("#\u{b}\n", "BED_FIELD_CONTROL"),
            ("browser \u{c}\n", "BED_FIELD_CONTROL"),
            // In a field, VT and FF are whitespace, and whitespace comes before control.
            ("chr1\t1\t2\ta\u{b}b\t5\t+\n", "BED_FIELD_WHITESPACE"),
            ("chr1\t1\t2\ta\u{c}b\t5\t+\n", "BED_FIELD_WHITESPACE"),
            ("chr1\t1\t2\ta \u{1}\t5\t+\n", "BED_FIELD_WHITESPACE"),
            ("chr1\t1\t2\ta\u{1}b\t5\t+\n", "BED_FIELD_CONTROL"),
        ];
        let want = cases.map(|(text, rule)| (text, Some(malformed(1, rule))));
        assert_eq!(cases.map(|(text, _)| (text, parse(text).err())), want);
    }

    #[test]
    fn pins_unsupported_bed_widths_and_bed6_crlf() {
        for columns in [4usize, 5, 7, 8, 9, 10, 11] {
            let line = vec!["1"; columns].join("\t") + "\n";
            assert_eq!(
                refused(&line),
                BedError::UnsupportedColumns { line: 1, columns }
            );
        }
        let crlf_bed6 = "track name=x\r\nchr1\t1\t2\tp\t500\t+\r\n";
        assert_eq!(parse(crlf_bed6).expect("CRLF BED6").len(), 1);
    }
}
