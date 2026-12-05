//! BED3 and BED6 read (`BIO-BED-001`, slice 1: parse; write follows).
//!
//! Columns 4, 5 and 7 to 12 are refused by name. Tab-delimited lines are data.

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
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        if raw.contains('\r') {
            return Err(malformed(line, "BED_FIELD_WHITESPACE"));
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
                })
            }
            _ => return Err(malformed(line, "BED_COLUMN_COUNT")),
        }
    }
    Ok(records)
}

fn malformed(line: usize, rule: &'static str) -> BedError {
    BedError::Malformed { line, rule }
}

fn is_header(raw: &str) -> bool {
    if raw.starts_with('#') {
        return true;
    }
    !raw.contains('\t')
        && ["track", "browser"].iter().any(|kw| {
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

fn parse_bed6(line: usize, fields: &[&str]) -> Result<BedRecord, BedError> {
    let mut record = parse_bed3(line, &fields[..3])?;
    let name = name_field(line, fields[3])?;
    let score = score(line, fields[4])?;
    let strand = match fields[5] {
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

fn name_field(line: usize, field: &str) -> Result<&str, BedError> {
    if field.is_empty() {
        return Err(malformed(line, "BED_EMPTY_FIELD"));
    }
    if field.chars().any(char::is_whitespace) {
        return Err(malformed(line, "BED_FIELD_WHITESPACE"));
    }
    Ok(field)
}

/// ASCII digits only: `str::parse` would also accept a leading `+`.
fn all_digits(field: &str) -> bool {
    !field.is_empty() && field.bytes().all(|b| b.is_ascii_digit())
}

fn coordinate(line: usize, field: &str) -> Result<u64, BedError> {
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

    fn bed3(chrom: &str, start: u64, end: u64) -> BedRecord {
        BedRecord {
            chrom: chrom.to_string(),
            start,
            end,
            bed6: None,
        }
    }

    fn bed6(start: u64, end: u64, strand: Strand) -> BedRecord {
        BedRecord {
            chrom: "chr1".to_string(),
            start,
            end,
            bed6: Some(Bed6 {
                name: "peak1".to_string(),
                score: 500,
                strand,
            }),
        }
    }

    #[test]
    fn parses_bed3_lines_with_lf_and_crlf() {
        let got = parse("chr1\t100\t200\nchr2\t0\t5\r\n").expect("valid BED3");
        assert_eq!(got, vec![bed3("chr1", 100, 200), bed3("chr2", 0, 5)]);
    }

    #[test]
    fn parses_bed6_with_each_strand() {
        let text =
            "chr1\t1\t2\tpeak1\t500\t+\nchr1\t3\t4\tpeak1\t500\t-\nchr1\t5\t6\tpeak1\t500\t.\n";
        assert_eq!(
            parse(text).expect("valid BED6"),
            vec![
                bed6(1, 2, Strand::Plus),
                bed6(3, 4, Strand::Minus),
                bed6(5, 6, Strand::Unstranded),
            ]
        );
    }

    #[test]
    fn skips_headers_and_counts_them_in_line_numbers() {
        let text = "track name=x\n#comment\nbrowser position chr1\nchr1\t1\t2\nchr1\t5\t2\n";
        assert_eq!(
            parse(text).expect_err("line 5 ends before it starts"),
            malformed(5, "BED_END_BEFORE_START")
        );
        assert_eq!(
            parse("browser 1\t5\t10\n").expect_err("a tab makes it data"),
            malformed(1, "BED_FIELD_WHITESPACE")
        );
    }

    #[test]
    fn refuses_unsupported_column_counts_by_name() {
        for (text, columns) in [
            ("chr1\t1\t2\tn\n", 4),
            ("chr1\t1\t2\tn\t5\n", 5),
            ("chr1\t1\t2\ta\t1\t+\t1\n", 7),
            ("chr1\t1\t2\ta\t1\t+\t1\t2\t0\t1\t1\t0\n", 12),
        ] {
            assert_eq!(
                parse(text).expect_err("unsupported column count"),
                BedError::UnsupportedColumns { line: 1, columns }
            );
        }
    }

    #[test]
    fn refuses_wrong_column_count_and_blank_lines() {
        assert_eq!(
            parse("chr1\n").expect_err("one column"),
            malformed(1, "BED_COLUMN_COUNT")
        );
        assert_eq!(
            parse("\n").expect_err("blank line"),
            malformed(1, "BED_COLUMN_COUNT")
        );
    }

    #[test]
    fn refuses_bad_coordinates() {
        assert_eq!(
            parse("chr1\t+1\t2\n").expect_err("signed start"),
            malformed(1, "BED_COORD_NOT_INTEGER")
        );
        assert_eq!(
            parse("chr1\t1\t2.5\n").expect_err("fractional end"),
            malformed(1, "BED_COORD_NOT_INTEGER")
        );
        assert_eq!(
            parse("chr1\t9\t3\n").expect_err("end before start"),
            malformed(1, "BED_END_BEFORE_START")
        );
    }

    #[test]
    fn refuses_bad_strand_and_score_out_of_range() {
        assert_eq!(
            parse("chr1\t1\t2\tp\t5\tx\n").expect_err("strand x"),
            malformed(1, "BED_STRAND")
        );
        assert_eq!(
            parse("chr1\t1\t2\tp\t1001\t+\n").expect_err("score 1001"),
            malformed(1, "BED_SCORE_RANGE")
        );
    }

    #[test]
    fn refuses_empty_and_whitespace_fields() {
        assert_eq!(
            parse("\t1\t2\n").expect_err("empty chrom"),
            malformed(1, "BED_EMPTY_FIELD")
        );
        assert_eq!(
            parse("chr1\t \t2\n").expect_err("blank start"),
            malformed(1, "BED_FIELD_WHITESPACE")
        );
        assert_eq!(
            parse("chr1\t1\t2\tp\t\t+\n").expect_err("empty score"),
            malformed(1, "BED_EMPTY_FIELD")
        );
    }
}
