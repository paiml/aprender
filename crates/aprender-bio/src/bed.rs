//! BED read and write for BED3 and BED6 (`BIO-BED-001`).
//!
//! A line is tab-separated: `chrom start end`, and for BED6 also
//! `name score strand`. A line beginning with `#` at column 0 is a comment,
//! and a line that is exactly `track` or `browser`, or begins with `track `
//! or `browser ` (a space), is a header; both kinds are skipped. A line that
//! contains a tab is never a keyword header: a tab-delimited line that begins
//! with those words, such as `browser 1<TAB>5<TAB>10` or a tab-delimited
//! `track` line, is data and goes through the strict checks. Columns 4 and 5
//! and columns 7 to 12 are refused by name; they are never loaded and run
//! wrong.
//!
//! A `\n` or a `\r\n` ends a line, so CRLF files parse. A final line that
//! ends in a bare `\r` with no `\n` keeps the `\r`, which is whitespace, and
//! is refused as `BED_FIELD_WHITESPACE`.

use std::fmt;

/// Strand of a BED6 feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strand {
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `.`, no strand (UCSC BED6)
    Unstranded,
}

/// The BED6 columns, present on a record only when it has six columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bed6 {
    /// Feature name (column 4), non-empty and without whitespace.
    pub name: String,
    /// Score (column 5), an integer in `0..=1000`.
    pub score: u32,
    /// Strand (column 6).
    pub strand: Strand,
}

/// One BED3 or BED6 record. `start` is 0-based, `end` is exclusive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BedRecord {
    /// Chromosome or contig name, non-empty and without whitespace.
    pub chrom: String,
    /// 0-based inclusive start.
    pub start: u64,
    /// Exclusive end; never less than `start`.
    pub end: u64,
    /// `Some` for a BED6 record, `None` for a BED3 record.
    pub bed6: Option<Bed6>,
}

/// Refusal raised by [`parse`] and [`write`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BedError {
    /// A line the BED3 or BED6 grammar rejects. `line` is 1-based.
    Malformed { line: usize, rule: &'static str },
    /// A line with a column count the crate does not support yet.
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
                "BIO_ERR_BED_UNSUPPORTED_COLUMNS: line {line} has {columns} columns; only 3 and 6 are supported"
            ),
        }
    }
}

impl std::error::Error for BedError {}

/// Parse BED3 and BED6 text into records, in file order.
pub fn parse(text: &str) -> Result<Vec<BedRecord>, BedError> {
    let mut records = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        // A bare `\r` is refused before the header skip, so it cannot hide records behind a header.
        if raw.contains('\r') {
            return Err(BedError::Malformed {
                line,
                rule: "BED_FIELD_WHITESPACE",
            });
        }
        if is_header(raw) {
            continue;
        }
        let fields: Vec<&str> = raw.split('\t').collect();
        match fields.len() {
            3 => records.push(parse_bed3(line, &fields)?),
            6 => records.push(parse_bed6(line, &fields)?),
            4 | 5 | 7..=12 => {
                return Err(BedError::UnsupportedColumns {
                    line,
                    columns: fields.len(),
                });
            }
            _ => {
                return Err(BedError::Malformed {
                    line,
                    rule: "BED_COLUMN_COUNT",
                });
            }
        }
    }
    Ok(records)
}

/// Write records as BED text, one line per record, each ending in `\n`.
///
/// Refuses a record whose `end` is less than its `start`, or whose `chrom`
/// or BED6 `name` is empty or contains whitespace. `line` in the error is
/// the 1-based record number. A `chrom` beginning with `#`, or equal to
/// `track` or `browser`, is refused because a reader would take it for a
/// header line.
pub fn write(records: &[BedRecord]) -> Result<String, BedError> {
    let mut out = String::new();
    for (index, record) in records.iter().enumerate() {
        let line = index + 1;
        check_chrom(line, &record.chrom)?;
        if record.end < record.start {
            return Err(BedError::Malformed {
                line,
                rule: "BED_END_BEFORE_START",
            });
        }
        out.push_str(&format!(
            "{}\t{}\t{}",
            record.chrom, record.start, record.end
        ));
        if let Some(bed6) = &record.bed6 {
            check_name(line, &bed6.name)?;
            if bed6.score > 1000 {
                return Err(BedError::Malformed {
                    line,
                    rule: "BED_SCORE_RANGE",
                });
            }
            let strand = match bed6.strand {
                Strand::Plus => '+',
                Strand::Minus => '-',
                Strand::Unstranded => '.',
            };
            out.push_str(&format!("\t{}\t{}\t{}", bed6.name, bed6.score, strand));
        }
        out.push('\n');
    }
    Ok(out)
}

fn is_header(raw: &str) -> bool {
    if raw.starts_with('#') {
        return true;
    }
    // A keyword line is a header only when it has no tab: a tab-delimited
    // line that starts with `track ` or `browser ` is a record.
    if raw.contains('\t') {
        return false;
    }
    ["track", "browser"].iter().any(|keyword| {
        raw == *keyword
            || raw
                .strip_prefix(keyword)
                .is_some_and(|rest| rest.starts_with(' '))
    })
}

fn parse_bed3(line: usize, fields: &[&str]) -> Result<BedRecord, BedError> {
    let chrom = fields[0];
    check_chrom(line, chrom)?;
    let start = coordinate(line, fields[1])?;
    let end = coordinate(line, fields[2])?;
    if end < start {
        return Err(BedError::Malformed {
            line,
            rule: "BED_END_BEFORE_START",
        });
    }
    Ok(BedRecord {
        chrom: chrom.to_string(),
        start,
        end,
        bed6: None,
    })
}

fn parse_bed6(line: usize, fields: &[&str]) -> Result<BedRecord, BedError> {
    let mut record = parse_bed3(line, &fields[..3])?;
    let name = fields[3];
    check_name(line, name)?;
    check_name(line, fields[4])?;
    let score: u32 = if all_digits(fields[4]) {
        fields[4].parse().map_err(|_| BedError::Malformed {
            line,
            rule: "BED_SCORE_RANGE",
        })?
    } else {
        return Err(BedError::Malformed {
            line,
            rule: "BED_SCORE_RANGE",
        });
    };
    if score > 1000 {
        return Err(BedError::Malformed {
            line,
            rule: "BED_SCORE_RANGE",
        });
    }
    check_name(line, fields[5])?;
    let strand = match fields[5] {
        "+" => Strand::Plus,
        "-" => Strand::Minus,
        "." => Strand::Unstranded,
        _ => {
            return Err(BedError::Malformed {
                line,
                rule: "BED_STRAND",
            });
        }
    };
    record.bed6 = Some(Bed6 {
        name: name.to_string(),
        score,
        strand,
    });
    Ok(record)
}

/// An unsigned decimal: ASCII digits only. `str::parse` also takes a leading `+`, which BED refuses.
fn all_digits(field: &str) -> bool {
    !field.is_empty() && field.bytes().all(|b| b.is_ascii_digit())
}

fn coordinate(line: usize, field: &str) -> Result<u64, BedError> {
    check_name(line, field)?;
    if !all_digits(field) {
        return Err(BedError::Malformed {
            line,
            rule: "BED_COORD_NOT_INTEGER",
        });
    }
    field.parse().map_err(|_| BedError::Malformed {
        line,
        rule: "BED_COORD_NOT_INTEGER",
    })
}

fn check_chrom(line: usize, chrom: &str) -> Result<(), BedError> {
    if chrom.starts_with('#') || chrom == "track" || chrom == "browser" {
        return Err(BedError::Malformed {
            line,
            rule: "BED_RESERVED_CHROM",
        });
    }
    check_name(line, chrom)
}

fn check_name(line: usize, name: &str) -> Result<(), BedError> {
    if name.is_empty() {
        return Err(BedError::Malformed {
            line,
            rule: "BED_EMPTY_FIELD",
        });
    }
    if name.chars().any(char::is_whitespace) {
        return Err(BedError::Malformed {
            line,
            rule: "BED_FIELD_WHITESPACE",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn bed3(chrom: &str, start: u64, end: u64) -> BedRecord {
        BedRecord {
            chrom: chrom.to_string(),
            start,
            end,
            bed6: None,
        }
    }

    #[test]
    fn parses_bed3_lines() {
        let got = parse("chr1\t100\t200\nchr2\t0\t5\n").expect("valid BED3");
        assert_eq!(got, vec![bed3("chr1", 100, 200), bed3("chr2", 0, 5)]);
    }

    #[test]
    fn parses_bed6_with_minus_strand() {
        let got = parse("chr1\t10\t20\tpeak1\t500\t-\n").expect("valid BED6");
        assert_eq!(
            got,
            vec![BedRecord {
                chrom: "chr1".to_string(),
                start: 10,
                end: 20,
                bed6: Some(Bed6 {
                    name: "peak1".to_string(),
                    score: 500,
                    strand: Strand::Minus,
                }),
            }]
        );
    }

    #[test]
    fn empty_text_has_no_records() {
        assert_eq!(parse("").expect("empty is valid"), Vec::new());
    }

    #[test]
    fn skips_header_lines_and_counts_them_in_line_numbers() {
        let text = "track name=x\n#comment\nbrowser position chr1\nchr1\t1\t2\nchr1\t5\t2\n";
        let err = parse(text).expect_err("line 5 has end before start");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 5,
                rule: "BED_END_BEFORE_START",
            }
        );
    }

    #[test]
    fn refuses_bed4_by_name() {
        let err = parse("chr1\t1\t2\tname\n").expect_err("BED4 is not supported yet");
        assert_eq!(
            err,
            BedError::UnsupportedColumns {
                line: 1,
                columns: 4,
            }
        );
    }

    #[test]
    fn refuses_bed12_by_name() {
        let err = parse("chr1\t1\t2\ta\t1\t+\t1\t2\t0\t1\t1\t0\n")
            .expect_err("BED12 is not supported yet");
        assert_eq!(
            err,
            BedError::UnsupportedColumns {
                line: 1,
                columns: 12,
            }
        );
    }

    #[test]
    fn refuses_end_before_start() {
        let err = parse("chr1\t5\t2\n").expect_err("end < start");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_END_BEFORE_START",
            }
        );
    }

    #[test]
    fn refuses_non_integer_coordinate() {
        let err = parse("chr1\tx\t2\n").expect_err("start is not an integer");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_COORD_NOT_INTEGER",
            }
        );
    }

    #[test]
    fn refuses_unknown_strand() {
        let err = parse("chr1\t1\t2\tn\t5\tx\n").expect_err("strand must be +, - or .");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_STRAND",
            }
        );
    }

    #[test]
    fn parses_and_writes_dot_strand_round_trip() {
        let text = "chr1\t1\t2\tn\t5\t.\n";
        let got = parse(text).expect("'.' is the UCSC no-strand value");
        assert_eq!(write(&got).expect("own output writes"), text);
    }

    #[test]
    fn refuses_empty_parse_fields_by_their_rule() {
        let cases = [
            ("\t1\t2\n", "BED_EMPTY_FIELD"),
            ("chr1\t\t2\n", "BED_EMPTY_FIELD"),
            ("chr1\t1\t\n", "BED_EMPTY_FIELD"),
            ("chr1\t1\t2\t\t5\t+\n", "BED_EMPTY_FIELD"),
            ("chr1\t1\t2\tn\t\t+\n", "BED_EMPTY_FIELD"),
            ("chr1\t1\t2\tn\t5\t\n", "BED_EMPTY_FIELD"),
            ("chr1\t1 \t2\n", "BED_FIELD_WHITESPACE"),
        ];
        for (text, rule) in cases {
            assert_eq!(
                parse(text).expect_err("empty or spaced field is refused"),
                BedError::Malformed { line: 1, rule },
                "input {text:?}"
            );
        }
    }

    #[test]
    fn refuses_score_above_1000() {
        let err = parse("chr1\t1\t2\tn\t1001\t+\n").expect_err("score is 0..=1000");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_SCORE_RANGE",
            }
        );
    }

    #[test]
    fn tab_delimited_track_line_is_data_not_header() {
        let err = parse("track\t1\t2\n").expect_err("a tab after track is a data line");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_RESERVED_CHROM",
            }
        );
    }

    #[test]
    fn tab_delimited_line_with_header_prefix_is_data_not_header() {
        // `browser ` and `track ` followed by a tab-delimited body must not
        // be skipped as a header: a line that contains a tab is data.
        for text in ["browser 1\t5\t10\n", "track 1\t5\t10\n"] {
            let err = parse(text).expect_err("a line containing a tab is data");
            assert_eq!(
                err,
                BedError::Malformed {
                    line: 1,
                    rule: "BED_FIELD_WHITESPACE",
                },
                "input {text:?}"
            );
        }
    }

    #[test]
    fn leading_whitespace_before_track_is_not_a_header() {
        let err = parse(" track\t1\t2\n").expect_err("leading space makes a bad chrom");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_FIELD_WHITESPACE",
            }
        );
    }

    #[test]
    fn leading_tab_before_browser_is_not_a_header() {
        let err = parse("\tbrowser\n").expect_err("leading tab leaves an empty chrom");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_COLUMN_COUNT",
            }
        );
    }

    #[test]
    fn accepts_crlf_line_endings() {
        // `str::lines` strips a `\r\n` ending, so a CRLF file parses like an LF file.
        let got = parse("chr1\t1\t2\r\nchr1\t3\t4\tn\t5\t+\r\n").expect("CRLF lines are valid");
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], bed3("chr1", 1, 2));
        assert_eq!(got[1].bed6.as_ref().map(|b| b.strand), Some(Strand::Plus));
    }

    #[test]
    fn refuses_bare_cr_on_a_final_line_without_newline() {
        // `str::lines` strips only `\r\n`. A final line ending in a bare `\r` keeps the `\r`,
        // which is whitespace, so the end column is refused by name.
        let err = parse("chr1\t1\t2\r").expect_err("bare CR is whitespace in the last column");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_FIELD_WHITESPACE",
            }
        );
    }

    #[test]
    fn write_refuses_end_before_start() {
        let err = write(&[bed3("chr1", 5, 2)]).expect_err("end < start");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_END_BEFORE_START",
            }
        );
    }

    #[test]
    fn write_then_parse_round_trips_a_mixed_file() {
        let records = vec![
            bed3("chr1", 0, 0),
            BedRecord {
                chrom: "chrX".to_string(),
                start: 7,
                end: 9,
                bed6: Some(Bed6 {
                    name: "f".to_string(),
                    score: 0,
                    strand: Strand::Plus,
                }),
            },
        ];
        let text = write(&records).expect("valid records");
        assert_eq!(text, "chr1\t0\t0\nchrX\t7\t9\tf\t0\t+\n");
        assert_eq!(parse(&text).expect("own output parses"), records);
    }

    #[test]
    fn parse_refuses_wrong_column_counts_and_blank_lines() {
        for text in ["chr1\n", "chr1\t1\n", "\n"] {
            assert_eq!(
                parse(text).expect_err("one or two columns is refused"),
                BedError::Malformed {
                    line: 1,
                    rule: "BED_COLUMN_COUNT",
                }
            );
        }
        let err = parse("chr1\t1\t2\ta\t1\t+\t1\t2\t0\t1\t1\t0\t9\n")
            .expect_err("13 columns is not BED12");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_COLUMN_COUNT",
            }
        );
    }

    #[test]
    fn write_refuses_reserved_chrom_names() {
        for chrom in ["#x", "track", "browser"] {
            let err = write(&[bed3(chrom, 0, 1)]).expect_err("reader would take it as a header");
            assert_eq!(
                err,
                BedError::Malformed {
                    line: 1,
                    rule: "BED_RESERVED_CHROM",
                }
            );
        }
    }

    #[test]
    fn write_refuses_empty_and_whitespace_fields() {
        let empty_chrom = write(&[bed3("", 0, 1)]).expect_err("empty chrom");
        assert_eq!(
            empty_chrom,
            BedError::Malformed {
                line: 1,
                rule: "BED_EMPTY_FIELD",
            }
        );
        let spaced_chrom = write(&[bed3("a b", 0, 1)]).expect_err("whitespace chrom");
        assert_eq!(
            spaced_chrom,
            BedError::Malformed {
                line: 1,
                rule: "BED_FIELD_WHITESPACE",
            }
        );
        let empty_name = write(&[BedRecord {
            chrom: "chr1".to_string(),
            start: 0,
            end: 1,
            bed6: Some(Bed6 {
                name: String::new(),
                score: 0,
                strand: Strand::Plus,
            }),
        }])
        .expect_err("empty name");
        assert_eq!(
            empty_name,
            BedError::Malformed {
                line: 1,
                rule: "BED_EMPTY_FIELD",
            }
        );
    }

    #[test]
    fn write_refuses_score_above_1000() {
        let record = BedRecord {
            chrom: "chr1".to_string(),
            start: 0,
            end: 1,
            bed6: Some(Bed6 {
                name: "n".to_string(),
                score: 1001,
                strand: Strand::Plus,
            }),
        };
        assert_eq!(
            write(&[record]).expect_err("score is 0..=1000"),
            BedError::Malformed {
                line: 1,
                rule: "BED_SCORE_RANGE",
            }
        );
    }

    #[test]
    fn errors_display_their_bio_err_code() {
        let unsupported = BedError::UnsupportedColumns {
            line: 2,
            columns: 4,
        };
        assert!(unsupported
            .to_string()
            .starts_with("BIO_ERR_BED_UNSUPPORTED_COLUMNS: line 2"));
        let malformed = BedError::Malformed {
            line: 3,
            rule: "BED_STRAND",
        };
        assert!(malformed
            .to_string()
            .starts_with("BIO_ERR_BED_STRAND: line 3"));
    }

    fn arb_record() -> impl Strategy<Value = BedRecord> {
        let chrom = "[A-Za-z0-9_]{1,8}".prop_filter("reserved header keyword", |c| {
            c != "track" && c != "browser"
        });
        let name = "[A-Za-z0-9_.-]{1,8}";
        (
            chrom,
            0u64..1_000_000,
            0u64..1_000,
            proptest::option::of((name, 0u32..=1000, 0u8..3)),
        )
            .prop_map(|(chrom, start, len, six)| BedRecord {
                chrom,
                start,
                end: start + len,
                bed6: six.map(|(name, score, strand)| Bed6 {
                    name,
                    score,
                    strand: match strand {
                        0 => Strand::Plus,
                        1 => Strand::Minus,
                        _ => Strand::Unstranded,
                    },
                }),
            })
    }

    proptest! {
        #[test]
        fn parse_of_write_is_identity(records in proptest::collection::vec(arb_record(), 0..32)) {
            let text = write(&records).expect("generated records are valid");
            prop_assert_eq!(parse(&text).expect("own output parses"), records);
        }
    }

    #[test]
    fn bare_cr_after_a_header_is_refused_not_swallowed() {
        // `str::lines` keeps a bare `\r`, so `is_header` used to skip the whole CR-joined run.
        let err = parse("#comment\rchr1\t10\t20\n").expect_err("bare CR must be refused");
        assert!(matches!(
            err,
            BedError::Malformed {
                rule: "BED_FIELD_WHITESPACE",
                ..
            }
        ));
    }

    #[test]
    fn leading_plus_is_refused_in_coordinates_and_score() {
        for text in ["chr1\t+10\t+20\n", "chr1\t10\t20\tp\t+500\t+\n"] {
            assert!(parse(text).is_err(), "must refuse a leading '+': {text:?}");
        }
        let err = parse("chr1\t+10\t20\n").expect_err("+ start refused");
        assert!(matches!(
            err,
            BedError::Malformed {
                rule: "BED_COORD_NOT_INTEGER",
                ..
            }
        ));
    }
}
