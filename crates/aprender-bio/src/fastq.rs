//! Strict FASTQ read (`BIO-FASTQ-001`, slice 1: parse; write and FASTA follow).
//!
//! A record is four lines: `@name`, sequence, `+` (or `+name`), quality. Every
//! violation is refused with a rule name and the 1-based line. Nothing is guessed.

use std::fmt;

/// One FASTQ record. `name` is the header after `@`, including any description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FastqRecord {
    pub name: String,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FastqError {
    Refused { line: usize, rule: &'static str },
}

impl fmt::Display for FastqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused { line, rule } => {
                write!(f, "BIO_ERR_{rule}: line {line} is not valid FASTQ")
            }
        }
    }
}

impl std::error::Error for FastqError {}

/// Parses FASTQ text. Empty input is zero records.
pub fn parse(_text: &str) -> Result<Vec<FastqRecord>, FastqError> {
    todo!("BIO-FASTQ-001: parse is not implemented yet")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(text: &str) -> (usize, &'static str) {
        match parse(text) {
            Err(FastqError::Refused { line, rule }) => (line, rule),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn parses_records_and_separator_forms() {
        let recs = parse("@r1 lane=2\nACGT\n+\nIIII\n@r2\nacgtN\n+r2\n!!!!!\n").unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].name, "r1 lane=2");
        assert_eq!(recs[0].seq, b"ACGT");
        assert_eq!(recs[0].qual, b"IIII");
        assert_eq!(recs[1].name, "r2");
        assert_eq!(recs[1].seq, b"acgtN");
        assert_eq!(recs[1].qual, b"!!!!!");
    }

    #[test]
    fn empty_input_and_missing_final_newline_parse() {
        assert_eq!(parse("").unwrap(), Vec::new());
        assert_eq!(parse("@r\nA\n+\nI").unwrap().len(), 1);
    }

    #[test]
    fn refuses_bom_at_start() {
        assert_eq!(refused("\u{FEFF}@r\nA\n+\nI\n"), (1, "FASTQ_BOM"));
    }

    #[test]
    fn refuses_crlf_tab_space_as_whitespace() {
        assert_eq!(refused("@r\r\nA\r\n+\r\nI\r\n"), (1, "FASTQ_WHITESPACE"));
        assert_eq!(refused("@r\nAC\tGT\n+\nIIII\n"), (2, "FASTQ_WHITESPACE"));
        assert_eq!(refused("@r\nAC GT\n+\nIIII\n"), (2, "FASTQ_WHITESPACE"));
        assert_eq!(refused("@r\nACGT\n+\nII II\n"), (4, "FASTQ_WHITESPACE"));
        assert_eq!(refused("@r \nACGT\n+\nIIII\n"), (1, "FASTQ_WHITESPACE"));
    }

    #[test]
    fn refuses_control_bytes_and_non_ascii() {
        assert_eq!(
            refused("@r\nAC\x01GT\n+\nIIII\n"),
            (2, "FASTQ_CONTROL_BYTE")
        );
        assert_eq!(refused("@r\nACGT\n+\nII\x7FI\n"), (4, "FASTQ_CONTROL_BYTE"));
        assert_eq!(
            refused("@r\x00\nACGT\n+\nIIII\n"),
            (1, "FASTQ_CONTROL_BYTE")
        );
        assert_eq!(
            refused("@caf\u{e9}\nACGT\n+\nIIII\n"),
            (1, "FASTQ_NON_ASCII")
        );
        assert_eq!(refused("@r\nAC\u{e9}T\n+\nIIII\n"), (2, "FASTQ_NON_ASCII"));
    }

    #[test]
    fn refuses_empty_fields() {
        assert_eq!(refused("@\nACGT\n+\nIIII\n"), (1, "FASTQ_EMPTY_FIELD"));
        assert_eq!(refused("@r\n\n+\n\n"), (2, "FASTQ_EMPTY_FIELD"));
        assert_eq!(refused("@r\nACGT\n+\n\n"), (4, "FASTQ_EMPTY_FIELD"));
    }

    #[test]
    fn refuses_bad_header_separator_and_sequence_byte() {
        assert_eq!(refused("r\nACGT\n+\nIIII\n"), (1, "FASTQ_HEADER"));
        assert_eq!(refused("@r\nACGT\n-\nIIII\n"), (3, "FASTQ_SEPARATOR"));
        assert_eq!(refused("@r\nACGT\n+other\nIIII\n"), (3, "FASTQ_SEPARATOR"));
        assert_eq!(refused("@r\nAC-GT\n+\nIIIII\n"), (2, "FASTQ_SEQUENCE_BYTE"));
    }

    #[test]
    fn refuses_mixed_shapes_and_partial_records() {
        assert_eq!(refused("@r\nACGT\n+\nIII\n"), (4, "FASTQ_LENGTH_MISMATCH"));
        assert_eq!(
            refused("@a\nA\n+\nI\n@b\nAC\n+\nI\n"),
            (8, "FASTQ_LENGTH_MISMATCH")
        );
        assert_eq!(refused("@r\nACGT\n+\n"), (1, "FASTQ_RECORD_LINES"));
        assert_eq!(refused("@r\nA\n+\nI\n\n"), (5, "FASTQ_RECORD_LINES"));
    }
}
