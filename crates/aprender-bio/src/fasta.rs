//! Strict FASTA read and deterministic write (`BIO-FASTA-001`, `BIO-RT-001`).
//!
//! A FASTA record begins with a header line `>name` or `>name description`
//! followed by one or more non-empty sequence lines. Every grammar or semantic
//! violation is refused with exact 0-based byte offset, 1-based line number,
//! 1-based record index, and rule name (`BIO-STRICT-001`). Writing is
//! unconditionally strict (`BIO-Q4`) and deterministic (`BIO-DET-001`).

use std::fmt;

/// Default FASTA sequence wrap width (80 characters per line).
pub const DEFAULT_LINE_WIDTH: usize = 80;

/// One FASTA record.
///
/// `name` is the identifier immediately after `>` up to the first ASCII space.
/// `description` is the optional text after that single separating space.
/// `seq` holds the concatenated sequence bytes across all sequence lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FastaRecord {
    pub name: String,
    pub description: Option<String>,
    pub seq: Vec<u8>,
}

/// Refusal raised by strict FASTA parsing or formatting (`BIO-STRICT-001`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FastaError {
    Refused {
        /// 0-based byte offset in the input (0 for writer validation errors).
        offset: usize,
        /// 1-based line number in the input (0 for writer validation errors).
        line: usize,
        /// 1-based record index (0 before the first record).
        record: usize,
        /// Grammar or semantic rule name (without the `BIO_ERR_` prefix).
        rule: &'static str,
    },
}

impl fmt::Display for FastaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused {
                offset,
                line,
                record,
                rule,
            } => write!(
                f,
                "BIO_ERR_{rule}: record {record}, line {line}, offset {offset} is not valid FASTA"
            ),
        }
    }
}

impl std::error::Error for FastaError {}

fn refuse(offset: usize, line: usize, record: usize, rule: &'static str) -> FastaError {
    FastaError::Refused {
        offset,
        line,
        record,
        rule,
    }
}

/// In-flight record accumulator during strict parsing.
struct PendingRecord {
    header_offset: usize,
    header_line: usize,
    record_idx: usize,
    name: String,
    description: Option<String>,
    seq: Vec<u8>,
}

impl PendingRecord {
    fn finish(self) -> Result<FastaRecord, FastaError> {
        if self.seq.is_empty() {
            return Err(refuse(
                self.header_offset,
                self.header_line,
                self.record_idx,
                "FASTA_EMPTY_SEQUENCE",
            ));
        }
        Ok(FastaRecord {
            name: self.name,
            description: self.description,
            seq: self.seq,
        })
    }
}

/// Parses strict FASTA text. Empty input yields zero records.
///
/// Lines are split on `\n` manually so `\r` is never stripped silently.
pub fn parse(text: &str) -> Result<Vec<FastaRecord>, FastaError> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    if text.starts_with('\u{FEFF}') {
        return Err(refuse(0, 1, 0, "FASTA_BOM"));
    }

    let mut lines: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        lines.pop();
    }

    let mut records = Vec::new();
    let mut current: Option<PendingRecord> = None;
    let mut line_offset = 0usize;

    for (idx, raw) in lines.into_iter().enumerate() {
        process_line(line_offset, idx + 1, raw, &mut current, &mut records)?;
        line_offset += raw.len() + 1;
    }

    if let Some(pending) = current {
        records.push(pending.finish()?);
    }

    Ok(records)
}

fn process_line(
    line_offset: usize,
    line: usize,
    raw: &str,
    current: &mut Option<PendingRecord>,
    records: &mut Vec<FastaRecord>,
) -> Result<(), FastaError> {
    if raw.starts_with('>') {
        if let Some(pending) = current.take() {
            records.push(pending.finish()?);
        }
        let record_idx = records.len() + 1;
        let (name, description) = parse_header(line_offset, line, record_idx, raw)?;
        *current = Some(PendingRecord {
            header_offset: line_offset,
            header_line: line,
            record_idx,
            name,
            description,
            seq: Vec::new(),
        });
        return Ok(());
    }
    if let Some(pending) = current.as_mut() {
        return append_seq_line(line_offset, line, pending.record_idx, raw, &mut pending.seq);
    }
    check_line_bytes(line_offset, line, 0, raw, true)?;
    Err(refuse(line_offset, line, 0, "FASTA_HEADER_EXPECTED"))
}

/// Formats FASTA records deterministically with optional line wrapping.
///
/// `line_width = Some(w)` wraps sequences at `w` bytes per line (`w >= 1`).
/// `line_width = None` emits each sequence on a single unwrapped line.
/// Every record is strictly validated before emission (`BIO-Q4`).
pub fn format_records(
    records: &[FastaRecord],
    line_width: Option<usize>,
) -> Result<String, FastaError> {
    if line_width == Some(0) {
        return Err(refuse(0, 0, 0, "FASTA_LINE_WIDTH"));
    }
    for (idx, rec) in records.iter().enumerate() {
        validate_record(idx + 1, rec)?;
    }
    let mut out = String::new();
    for rec in records {
        format_record_into(&mut out, rec, line_width);
    }
    Ok(out)
}

fn invalid_line_byte_rule(b: u8, allow_space: bool) -> Option<&'static str> {
    match b {
        b'\t' | b'\r' | b'\n' => Some("FASTA_WHITESPACE"),
        b' ' if !allow_space => Some("FASTA_WHITESPACE"),
        0..=0x1F | 0x7F => Some("FASTA_CONTROL_BYTE"),
        0x80..=0xFF => Some("FASTA_NON_ASCII"),
        _ => None,
    }
}

/// Checks ASCII, control, and whitespace rules on a single line.
///
/// Only headers may carry spaces, and never a trailing space. Tab, CR, and LF
/// are refused everywhere.
fn check_line_bytes(
    line_offset: usize,
    line: usize,
    record: usize,
    raw: &str,
    allow_space: bool,
) -> Result<(), FastaError> {
    for (col, b) in raw.bytes().enumerate() {
        if let Some(rule) = invalid_line_byte_rule(b, allow_space) {
            return Err(refuse(line_offset + col, line, record, rule));
        }
    }
    if allow_space && raw.ends_with(' ') {
        let offset = line_offset + raw.len() - 1;
        return Err(refuse(offset, line, record, "FASTA_WHITESPACE"));
    }
    Ok(())
}

fn parse_header(
    line_offset: usize,
    line: usize,
    record: usize,
    raw: &str,
) -> Result<(String, Option<String>), FastaError> {
    check_line_bytes(line_offset, line, record, raw, true)?;
    let Some(body) = raw.strip_prefix('>') else {
        return Err(refuse(line_offset, line, record, "FASTA_HEADER_EXPECTED"));
    };
    if body.is_empty() {
        return Err(refuse(line_offset + 1, line, record, "FASTA_EMPTY_HEADER"));
    }
    if body.starts_with(' ') {
        return Err(refuse(line_offset + 1, line, record, "FASTA_WHITESPACE"));
    }
    match body.split_once(' ') {
        Some((name, desc)) => Ok((name.to_owned(), Some(desc.to_owned()))),
        None => Ok((body.to_owned(), None)),
    }
}

/// Valid FASTA sequence characters: ASCII letters (IUPAC DNA/RNA/protein),
/// `*` (stop codon), and `-` (alignment gap).
fn is_seq_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || matches!(b, b'*' | b'-')
}

fn append_seq_line(
    line_offset: usize,
    line: usize,
    record: usize,
    raw: &str,
    seq: &mut Vec<u8>,
) -> Result<(), FastaError> {
    if raw.is_empty() {
        return Err(refuse(line_offset, line, record, "FASTA_EMPTY_LINE"));
    }
    check_line_bytes(line_offset, line, record, raw, false)?;
    for (col, b) in raw.bytes().enumerate() {
        if !is_seq_byte(b) {
            return Err(refuse(
                line_offset + col,
                line,
                record,
                "FASTA_SEQUENCE_BYTE",
            ));
        }
    }
    seq.extend_from_slice(raw.as_bytes());
    Ok(())
}

fn invalid_seq_byte_rule(b: u8) -> Option<&'static str> {
    if let Some(rule) = invalid_line_byte_rule(b, false) {
        return Some(rule);
    }
    if !is_seq_byte(b) {
        return Some("FASTA_SEQUENCE_BYTE");
    }
    None
}

fn validate_record(record_idx: usize, rec: &FastaRecord) -> Result<(), FastaError> {
    if rec.name.is_empty() {
        return Err(refuse(0, 0, record_idx, "FASTA_EMPTY_HEADER"));
    }
    check_line_bytes(0, 0, record_idx, &rec.name, false)?;
    if let Some(desc) = &rec.description {
        if desc.is_empty() {
            return Err(refuse(0, 0, record_idx, "FASTA_EMPTY_DESCRIPTION"));
        }
        check_line_bytes(0, 0, record_idx, desc, true)?;
    }
    if rec.seq.is_empty() {
        return Err(refuse(0, 0, record_idx, "FASTA_EMPTY_SEQUENCE"));
    }
    for (col, &b) in rec.seq.iter().enumerate() {
        if let Some(rule) = invalid_seq_byte_rule(b) {
            return Err(refuse(col, 0, record_idx, rule));
        }
    }
    Ok(())
}

fn format_record_into(out: &mut String, rec: &FastaRecord, line_width: Option<usize>) {
    out.push('>');
    out.push_str(&rec.name);
    if let Some(desc) = &rec.description {
        out.push(' ');
        out.push_str(desc);
    }
    out.push('\n');
    let seq_str = std::str::from_utf8(&rec.seq).expect("validated ASCII sequence");
    match line_width {
        Some(width) => {
            for chunk in rec.seq.chunks(width) {
                let piece = std::str::from_utf8(chunk).expect("validated ASCII sequence");
                out.push_str(piece);
                out.push('\n');
            }
        }
        None => {
            out.push_str(seq_str);
            out.push('\n');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn refused(text: &str) -> (usize, usize, usize, &'static str) {
        match parse(text) {
            Err(FastaError::Refused {
                offset,
                line,
                record,
                rule,
            }) => (offset, line, record, rule),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn parses_single_and_multiline_records() {
        let text = ">chr1 Homo sapiens chromosome 1\nACGT\nacgtN\n>prot1\nMKT*-A\n";
        let recs = parse(text).expect("valid FASTA");
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].name, "chr1");
        assert_eq!(
            recs[0].description.as_deref(),
            Some("Homo sapiens chromosome 1")
        );
        assert_eq!(recs[0].seq, b"ACGTacgtN");
        assert_eq!(recs[1].name, "prot1");
        assert_eq!(recs[1].description, None);
        assert_eq!(recs[1].seq, b"MKT*-A");
    }

    #[test]
    fn empty_input_and_missing_final_newline_parse() {
        assert_eq!(parse("").expect("empty input"), Vec::new());
        let recs = parse(">r1\nACGT").expect("no trailing newline");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].seq, b"ACGT");
    }

    #[test]
    fn refuses_bom_at_start() {
        assert_eq!(refused("\u{FEFF}>r1\nACGT\n"), (0, 1, 0, "FASTA_BOM"));
    }

    #[test]
    fn refuses_missing_header_and_empty_header() {
        assert_eq!(refused("ACGT\n"), (0, 1, 0, "FASTA_HEADER_EXPECTED"));
        assert_eq!(refused("\n"), (0, 1, 0, "FASTA_HEADER_EXPECTED"));
        assert_eq!(
            refused(";comment\n>r1\nACGT\n"),
            (0, 1, 0, "FASTA_HEADER_EXPECTED")
        );
        assert_eq!(refused(">\nACGT\n"), (1, 1, 1, "FASTA_EMPTY_HEADER"));
    }

    #[test]
    fn refuses_empty_sequence_and_empty_lines() {
        assert_eq!(refused(">r1\n"), (0, 1, 1, "FASTA_EMPTY_SEQUENCE"));
        assert_eq!(
            refused(">r1\n>r2\nACGT\n"),
            (0, 1, 1, "FASTA_EMPTY_SEQUENCE")
        );
        assert_eq!(
            refused(">r1\nACGT\n>r2\n"),
            (9, 3, 2, "FASTA_EMPTY_SEQUENCE")
        );
        assert_eq!(
            refused(">r1\nACGT\n\nTGCA\n"),
            (9, 3, 1, "FASTA_EMPTY_LINE")
        );
        assert_eq!(refused(">r1\nACGT\n\n"), (9, 3, 1, "FASTA_EMPTY_LINE"));
    }

    #[test]
    fn refuses_whitespace_with_exact_byte_offset() {
        assert_eq!(refused(">r1\r\nACGT\r\n"), (3, 1, 1, "FASTA_WHITESPACE"));
        assert_eq!(refused(">r1\nAC\tGT\n"), (6, 2, 1, "FASTA_WHITESPACE"));
        assert_eq!(refused(">r1\nAC GT\n"), (6, 2, 1, "FASTA_WHITESPACE"));
        assert_eq!(refused(">r1 \nACGT\n"), (3, 1, 1, "FASTA_WHITESPACE"));
        assert_eq!(refused("> desc\nACGT\n"), (1, 1, 1, "FASTA_WHITESPACE"));
        assert_eq!(refused(">r1\tdesc\nACGT\n"), (3, 1, 1, "FASTA_WHITESPACE"));
        assert_eq!(refused(">r1\nACGT\r"), (8, 2, 1, "FASTA_WHITESPACE"));
    }

    #[test]
    fn refuses_control_bytes_non_ascii_and_bad_seq_bytes() {
        assert_eq!(refused(">r\x001\nACGT\n"), (2, 1, 1, "FASTA_CONTROL_BYTE"));
        assert_eq!(refused(">r1\nAC\x7FGT\n"), (6, 2, 1, "FASTA_CONTROL_BYTE"));
        assert_eq!(refused(">caf\u{e9}\nACGT\n"), (4, 1, 1, "FASTA_NON_ASCII"));
        assert_eq!(refused(">r1\nAC\u{e9}T\n"), (6, 2, 1, "FASTA_NON_ASCII"));
        assert_eq!(refused(">r1\nAC1GT\n"), (6, 2, 1, "FASTA_SEQUENCE_BYTE"));
        assert_eq!(refused(">r1\nAC>GT\n"), (6, 2, 1, "FASTA_SEQUENCE_BYTE"));
    }

    #[test]
    fn format_wraps_deterministically_and_validates_strictly() {
        let recs = vec![
            FastaRecord {
                name: "s1".to_owned(),
                description: Some("gene A".to_owned()),
                seq: b"ACGTACGTAA".to_vec(),
            },
            FastaRecord {
                name: "s2".to_owned(),
                description: None,
                seq: b"TTGG".to_vec(),
            },
        ];
        let wrapped = format_records(&recs, Some(4)).expect("valid records");
        assert_eq!(wrapped, ">s1 gene A\nACGT\nACGT\nAA\n>s2\nTTGG\n");
        assert_eq!(parse(&wrapped).expect("round-trip"), recs);

        let unwrapped = format_records(&recs, None).expect("unwrapped");
        assert_eq!(unwrapped, ">s1 gene A\nACGTACGTAA\n>s2\nTTGG\n");
        assert_eq!(parse(&unwrapped).expect("round-trip"), recs);
    }

    #[test]
    fn format_refuses_invalid_inputs() {
        let valid = FastaRecord {
            name: "s1".to_owned(),
            description: None,
            seq: b"ACGT".to_vec(),
        };
        assert_eq!(
            format_records(&[valid], Some(0)),
            Err(refuse(0, 0, 0, "FASTA_LINE_WIDTH"))
        );

        let bad_cases = [
            (
                FastaRecord {
                    name: String::new(),
                    description: None,
                    seq: b"A".to_vec(),
                },
                "FASTA_EMPTY_HEADER",
            ),
            (
                FastaRecord {
                    name: "s 1".to_owned(),
                    description: None,
                    seq: b"A".to_vec(),
                },
                "FASTA_WHITESPACE",
            ),
            (
                FastaRecord {
                    name: "s1".to_owned(),
                    description: Some(String::new()),
                    seq: b"A".to_vec(),
                },
                "FASTA_EMPTY_DESCRIPTION",
            ),
            (
                FastaRecord {
                    name: "s1".to_owned(),
                    description: Some("trailing ".to_owned()),
                    seq: b"A".to_vec(),
                },
                "FASTA_WHITESPACE",
            ),
            (
                FastaRecord {
                    name: "s1".to_owned(),
                    description: None,
                    seq: Vec::new(),
                },
                "FASTA_EMPTY_SEQUENCE",
            ),
            (
                FastaRecord {
                    name: "s1".to_owned(),
                    description: None,
                    seq: b"AC1T".to_vec(),
                },
                "FASTA_SEQUENCE_BYTE",
            ),
            (
                FastaRecord {
                    name: "s1".to_owned(),
                    description: None,
                    seq: b"AC\nT".to_vec(),
                },
                "FASTA_WHITESPACE",
            ),
        ];
        for (rec, rule) in bad_cases {
            match format_records(&[rec], Some(DEFAULT_LINE_WIDTH)) {
                Err(FastaError::Refused {
                    record: 1,
                    rule: got,
                    ..
                }) => assert_eq!(got, rule),
                other => panic!("expected rule {rule}, got {other:?}"),
            }
        }
    }

    #[test]
    fn display_formats_rule_record_line_and_offset() {
        let err = refuse(12, 3, 2, "FASTA_SEQUENCE_BYTE");
        assert_eq!(
            err.to_string(),
            "BIO_ERR_FASTA_SEQUENCE_BYTE: record 2, line 3, offset 12 is not valid FASTA"
        );
    }

    fn arb_record() -> impl Strategy<Value = FastaRecord> {
        let name = "[A-Za-z0-9._:|/-]{1,24}";
        let desc =
            prop::option::of("[A-Za-z0-9._:=/-]([A-Za-z0-9 ._:=/-]{0,20}[A-Za-z0-9._:=/-])?");
        let seq = proptest::collection::vec(
            proptest::sample::select(b"ACGTNacgtnRYSWKMBDHV*-".to_vec()),
            1..128,
        );
        (name, desc, seq).prop_map(|(name, description, seq)| FastaRecord {
            name,
            description,
            seq,
        })
    }

    proptest! {
        #[test]
        fn format_then_parse_is_identity(
            records in proptest::collection::vec(arb_record(), 0..8),
            width in prop::option::of(1usize..120),
        ) {
            let encoded = format_records(&records, width).expect("generated records are valid");
            let decoded = parse(&encoded).expect("formatted FASTA parses cleanly");
            prop_assert_eq!(decoded, records);
        }
    }
}
