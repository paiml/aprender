//! Strict FASTQ read and deterministic write (`BIO-FASTQ-001`).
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
///
/// Lines are split on `\n` by hand: `str::lines` would silently strip a CR.
pub fn parse(text: &str) -> Result<Vec<FastqRecord>, FastqError> {
    if text.starts_with('\u{FEFF}') {
        return Err(refuse(1, "FASTQ_BOM"));
    }
    let mut lines: Vec<&str> = text.split('\n').collect();
    if text.is_empty() || text.ends_with('\n') {
        lines.pop();
    }
    let mut records = Vec::with_capacity(lines.len() / 4);
    for (index, chunk) in lines.chunks(4).enumerate() {
        let start = index * 4 + 1;
        match chunk {
            [h, s, p, q] => records.push(record(
                start,
                h.as_bytes(),
                s.as_bytes(),
                p.as_bytes(),
                q.as_bytes(),
            )?),
            _ => return Err(refuse(start, "FASTQ_RECORD_LINES")),
        }
    }
    Ok(records)
}

/// Writes records as FASTQ, in order: four lines each, a bare `+` separator and
/// a `\n` after every line. [`parse`] reads the output back as the same records.
///
/// A record the grammar rejects is refused with the same rule name as in
/// [`parse`] and the 1-based output line it would occupy; no text is returned.
pub fn format_records(records: &[FastqRecord]) -> Result<String, FastqError> {
    let mut out = String::new();
    for (index, rec) in records.iter().enumerate() {
        let header = format!("@{}", rec.name);
        record(index * 4 + 1, header.as_bytes(), &rec.seq, b"+", &rec.qual)?;
        let seq =
            std::str::from_utf8(&rec.seq).map_err(|_| refuse(index * 4 + 2, "FASTQ_NON_ASCII"))?;
        let qual =
            std::str::from_utf8(&rec.qual).map_err(|_| refuse(index * 4 + 4, "FASTQ_NON_ASCII"))?;
        for line in [header.as_str(), seq, "+", qual] {
            out.push_str(line);
            out.push('\n');
        }
    }
    Ok(out)
}

fn refuse(line: usize, rule: &'static str) -> FastqError {
    FastqError::Refused { line, rule }
}

/// Only the header may carry a space, and only an interior one: a trailing
/// space in a header is refused. Tab, CR and LF are refused everywhere.
fn check_bytes(line: usize, raw: &[u8], allow_space: bool) -> Result<(), FastqError> {
    for &b in raw {
        match b {
            b'\t' | b'\r' | b'\n' => return Err(refuse(line, "FASTQ_WHITESPACE")),
            b' ' if !allow_space => return Err(refuse(line, "FASTQ_WHITESPACE")),
            0..=0x1F | 0x7F => return Err(refuse(line, "FASTQ_CONTROL_BYTE")),
            0x80..=0xFF => return Err(refuse(line, "FASTQ_NON_ASCII")),
            _ => {}
        }
    }
    if allow_space && raw.ends_with(b" ") {
        return Err(refuse(line, "FASTQ_WHITESPACE"));
    }
    Ok(())
}

fn record(start: usize, h: &[u8], s: &[u8], p: &[u8], q: &[u8]) -> Result<FastqRecord, FastqError> {
    let (seq_line, plus_line, qual_line) = (start + 1, start + 2, start + 3);
    check_bytes(start, h, true)?;
    let Some(name_bytes) = h.strip_prefix(b"@") else {
        return Err(refuse(start, "FASTQ_HEADER"));
    };
    if name_bytes.is_empty() {
        return Err(refuse(start, "FASTQ_EMPTY_FIELD"));
    }
    if name_bytes.starts_with(b" ") {
        return Err(refuse(start, "FASTQ_WHITESPACE"));
    }
    check_bytes(seq_line, s, false)?;
    if s.is_empty() {
        return Err(refuse(seq_line, "FASTQ_EMPTY_FIELD"));
    }
    if !s.iter().all(u8::is_ascii_alphabetic) {
        return Err(refuse(seq_line, "FASTQ_SEQUENCE_BYTE"));
    }
    check_bytes(plus_line, p, true)?;
    if !(p == b"+" || p.strip_prefix(b"+") == Some(name_bytes)) {
        return Err(refuse(plus_line, "FASTQ_SEPARATOR"));
    }
    check_bytes(qual_line, q, false)?;
    if q.is_empty() {
        return Err(refuse(qual_line, "FASTQ_EMPTY_FIELD"));
    }
    if q.len() != s.len() {
        return Err(refuse(qual_line, "FASTQ_LENGTH_MISMATCH"));
    }
    let name =
        String::from_utf8(name_bytes.to_vec()).map_err(|_| refuse(start, "FASTQ_NON_ASCII"))?;
    Ok(FastqRecord {
        name,
        seq: s.to_vec(),
        qual: q.to_vec(),
    })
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
        let recs = parse("@r1 lane=2\nACGT\n+\nIIII\n@r2\nacgtN\n+r2\n!!!!!\n")
            .expect("well-formed two-record FASTQ parses");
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
        assert_eq!(parse("").expect("empty input parses"), Vec::new());
        assert_eq!(
            parse("@r\nA\n+\nI")
                .expect("record without final newline parses")
                .len(),
            1
        );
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
    fn refuses_leading_space_in_header() {
        assert_eq!(refused("@ desc\nACGT\n+\nIIII\n"), (1, "FASTQ_WHITESPACE"));
        assert_eq!(refused("@ \nACGT\n+\nIIII\n"), (1, "FASTQ_WHITESPACE"));
    }

    #[test]
    fn checks_separator_line_bytes_before_matching() {
        assert_eq!(refused("@r\nACGT\n+\r\nIIII\n"), (3, "FASTQ_WHITESPACE"));
        assert_eq!(refused("@r\nACGT\n+\t\nIIII\n"), (3, "FASTQ_WHITESPACE"));
        assert_eq!(
            refused("@r\nACGT\n+\x01\nIIII\n"),
            (3, "FASTQ_CONTROL_BYTE")
        );
        assert_eq!(refused("@r\nACGT\n+\u{e9}\nIIII\n"), (3, "FASTQ_NON_ASCII"));
    }

    #[test]
    fn accepts_interior_space_in_separator_name_matching_header() {
        let recs = parse("@r1 lane=2\nACGT\n+r1 lane=2\nIIII\n")
            .expect("interior-space separator matching the header parses");
        assert_eq!(recs[0].name, "r1 lane=2");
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
        assert_eq!(refused("@a\nA\n+\nI\n@b\n"), (5, "FASTQ_RECORD_LINES"));
        assert_eq!(refused("\n"), (1, "FASTQ_RECORD_LINES"));
    }

    #[test]
    fn refuses_cr_on_last_line_without_final_newline() {
        assert_eq!(refused("@r\nA\n+\nI\r"), (4, "FASTQ_WHITESPACE"));
    }

    fn rec(name: &str, seq: &[u8], qual: &[u8]) -> FastqRecord {
        FastqRecord {
            name: name.to_owned(),
            seq: seq.to_vec(),
            qual: qual.to_vec(),
        }
    }

    #[test]
    fn format_writes_four_lines_per_record_with_bare_separator() {
        let text = "@r1 lane=2\nACGT\n+r1 lane=2\n@+I!\n@r2\nacgtN\n+\n!!!!~";
        let out =
            format_records(&parse(text).expect("fixture parses")).expect("parsed fixture formats");
        assert_eq!(out, "@r1 lane=2\nACGT\n+\n@+I!\n@r2\nacgtN\n+\n!!!!~\n");
        assert_eq!(format_records(&[]).expect("no records formats"), "");
    }

    #[test]
    fn format_refuses_records_parse_would_not_read_back() {
        let good = rec("r", b"A", b"I");
        for (bad, line, rule) in [
            (rec("", b"A", b"I"), 5, "FASTQ_EMPTY_FIELD"),
            (rec(" r", b"A", b"I"), 5, "FASTQ_WHITESPACE"),
            (rec("r ", b"A", b"I"), 5, "FASTQ_WHITESPACE"),
            (rec("r\nA", b"A", b"I"), 5, "FASTQ_WHITESPACE"),
            (rec("caf\u{e9}", b"A", b"I"), 5, "FASTQ_NON_ASCII"),
            (rec("r", b"", b""), 6, "FASTQ_EMPTY_FIELD"),
            (rec("r", b"A-", b"II"), 6, "FASTQ_SEQUENCE_BYTE"),
            (rec("r", b"A\xFF", b"II"), 6, "FASTQ_NON_ASCII"),
            (rec("r", b"A\xFF", b"I"), 6, "FASTQ_NON_ASCII"),
            (rec("r", b"AC", b"I\n"), 8, "FASTQ_WHITESPACE"),
            (rec("r", b"A", b"\x00"), 8, "FASTQ_CONTROL_BYTE"),
            (rec("r", b"A", b"\xFF"), 8, "FASTQ_NON_ASCII"),
            (rec("r", b"A", b"I\xFF"), 8, "FASTQ_NON_ASCII"),
            (rec("r", b"AC", b"I"), 8, "FASTQ_LENGTH_MISMATCH"),
        ] {
            let got = format_records(&[good.clone(), bad.clone()]);
            assert_eq!(got, Err(refuse(line, rule)), "{bad:?}");
        }
    }

    proptest::proptest! {
        #[test]
        fn format_then_parse_returns_the_same_records(
            parts in proptest::collection::vec(
                ("[!-~]([ -~]{0,8}[!-~])?", "([A-Za-z][!-~]){1,12}"),
                0..5,
            )
        ) {
            // Each pair in the second string is one (base, quality) column.
            let recs: Vec<FastqRecord> = parts
                .iter()
                .map(|(name, cols)| {
                    let seq: Vec<u8> = cols.bytes().step_by(2).collect();
                    let qual: Vec<u8> = cols.bytes().skip(1).step_by(2).collect();
                    rec(name, &seq, &qual)
                })
                .collect();
            let out = format_records(&recs).expect("generated records format");
            proptest::prop_assert_eq!(
                parse(&out).expect("formatted output parses"),
                recs
            );
        }
    }
}
