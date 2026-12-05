//! BED read and write for BED3 and BED6 (`BIO-BED-001`).
//!
//! A line is tab-separated: `chrom start end`, and for BED6 also
//! `name score strand`. Lines beginning with `#`, `track` or `browser` are
//! header lines and are skipped. Columns 4 and 5 and columns 7 to 12 are
//! refused by name; they are never loaded and run wrong.

use std::fmt;

/// Strand of a BED6 feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strand {
    /// `+`
    Plus,
    /// `-`
    Minus,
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
    unimplemented!(
        "BIO-BED-001: parse is not implemented yet; text was {} bytes",
        text.len()
    )
}

/// Write records as BED text, one line per record, each ending in `\n`.
///
/// Refuses a record whose `end` is less than its `start`, or whose `chrom`
/// or BED6 `name` is empty or contains whitespace.
pub fn write(records: &[BedRecord]) -> Result<String, BedError> {
    unimplemented!(
        "BIO-BED-001: write is not implemented yet; {} records",
        records.len()
    )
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
        let err = parse("chr1\t1\t2\tn\t5\t.\n").expect_err("strand must be + or -");
        assert_eq!(
            err,
            BedError::Malformed {
                line: 1,
                rule: "BED_STRAND",
            }
        );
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

    fn arb_record() -> impl Strategy<Value = BedRecord> {
        let chrom = "[A-Za-z0-9_]{1,8}";
        let name = "[A-Za-z0-9_.-]{1,8}";
        (
            chrom,
            0u64..1_000_000,
            0u64..1_000,
            proptest::option::of((name, 0u32..=1000, any::<bool>())),
        )
            .prop_map(|(chrom, start, len, six)| BedRecord {
                chrom,
                start,
                end: start + len,
                bed6: six.map(|(name, score, plus)| Bed6 {
                    name,
                    score,
                    strand: if plus { Strand::Plus } else { Strand::Minus },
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
}
