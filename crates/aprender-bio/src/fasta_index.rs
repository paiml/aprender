//! Strict samtools-compatible FASTA `.fai` index: read, write, build, and
//! O(1) random-access region extraction (`BIO-FAI-001`, `APR-BIO-NB-001` §5/§11).
//!
//! Each `.fai` line is `NAME\tLENGTH\tOFFSET\tLINEBASES\tLINEWIDTH\n`. A
//! sequence of `LENGTH` bases starting at byte `OFFSET` is wrapped at
//! `LINEBASES` bases per line, where every line occupies `LINEWIDTH` bytes
//! including its terminator (`\n` => +1, `\r\n` => +2). Base `i` of a sequence
//! therefore lives at `OFFSET + (i / LINEBASES) * LINEWIDTH + (i % LINEBASES)`.
//!
//! No external dependencies, no `unsafe`, no panics outside tests.

use std::collections::HashSet;
use std::fmt;
use std::io::{Read, Seek, SeekFrom};

/// One `.fai` record: the geometry of one FASTA sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaiRecord {
    pub name: String,
    pub length: u64,
    pub offset: u64,
    pub line_bases: u64,
    pub line_width: u64,
}

/// A parsed or built `.fai` index, in file order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaiIndex {
    pub records: Vec<FaiRecord>,
}

impl FaiIndex {
    /// Looks up a record by sequence name (exact, case-sensitive).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&FaiRecord> {
        self.records.iter().find(|r| r.name == name)
    }

    /// Number of sequences in the index.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// True when the index holds no sequences.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

/// Refusal raised by `.fai` parsing, writing, building, or region fetch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaiError {
    /// A line or header is not a well-formed `.fai` / FASTA entry.
    MalformedRecord { line: usize, reason: String },
    /// The same sequence name appears twice.
    DuplicateSequenceName { name: String },
    /// Length/offset/line geometry violates the `.fai` invariants.
    InvalidGeometry { name: String, reason: String },
    /// A non-final sequence line differs from the first line's geometry.
    InconsistentLineLength {
        name: String,
        line: usize,
        expected: u64,
        found: u64,
    },
    /// No record with this name.
    SequenceNotFound { name: String },
    /// `end` exceeds the sequence length.
    RegionOutOfBounds {
        name: String,
        start: u64,
        end: u64,
        length: u64,
    },
    /// `start` is greater than `end`.
    InvertedRegion { name: String, start: u64, end: u64 },
    /// Underlying reader or seek failed.
    Io(String),
}

impl fmt::Display for FaiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedRecord { line, reason } => {
                write!(f, "malformed .fai/FASTA line {line}: {reason}")
            }
            Self::DuplicateSequenceName { name } => write!(f, "duplicate sequence name '{name}'"),
            Self::InvalidGeometry { name, reason } => {
                write!(f, "invalid geometry for '{name}': {reason}")
            }
            Self::InconsistentLineLength {
                name,
                line,
                expected,
                found,
            } => write!(
                f,
                "sequence '{name}' line {line}: expected {expected} bases per line, found {found}"
            ),
            Self::SequenceNotFound { name } => write!(f, "sequence '{name}' not found"),
            Self::RegionOutOfBounds {
                name,
                start,
                end,
                length,
            } => write!(
                f,
                "region [{start}, {end}) exceeds sequence '{name}' of length {length}"
            ),
            Self::InvertedRegion { name, start, end } => {
                write!(f, "inverted region [{start}, {end}) on sequence '{name}'")
            }
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for FaiError {}

fn malformed(line: usize, reason: impl Into<String>) -> FaiError {
    FaiError::MalformedRecord {
        line,
        reason: reason.into(),
    }
}

fn io_err(e: &std::io::Error) -> FaiError {
    FaiError::Io(e.to_string())
}

/// Returns why `name` cannot be a sequence name, or `None` if it is valid.
fn name_problem(name: &str) -> Option<&'static str> {
    if name.is_empty() {
        Some("sequence name is empty")
    } else if name.chars().any(|c| c.is_whitespace() || c.is_control()) {
        Some("sequence name contains whitespace or a control character")
    } else {
        None
    }
}

/// Enforces the `.fai` geometry invariants for one record.
fn validate_geometry(rec: &FaiRecord) -> Result<(), FaiError> {
    let fail = |reason: &str| FaiError::InvalidGeometry {
        name: rec.name.clone(),
        reason: reason.to_string(),
    };
    if rec.length == 0 {
        if rec.line_bases == 0 && rec.line_width == 0 {
            return Ok(());
        }
        return Err(fail("empty sequence must have LINEBASES=0 and LINEWIDTH=0"));
    }
    if rec.line_bases == 0 {
        return Err(fail("LINEBASES must be > 0 when LENGTH > 0"));
    }
    match rec.line_width.checked_sub(rec.line_bases) {
        Some(1 | 2) => Ok(()),
        _ => Err(fail(
            "LINEWIDTH must equal LINEBASES plus a 1-byte (\\n) or 2-byte (\\r\\n) terminator",
        )),
    }
}

fn parse_u64(field: &str, line: usize, what: &str) -> Result<u64, FaiError> {
    if field.is_empty() || !field.bytes().all(|b| b.is_ascii_digit()) {
        return Err(malformed(
            line,
            format!("{what} is not an unsigned decimal integer"),
        ));
    }
    field
        .parse::<u64>()
        .map_err(|_| malformed(line, format!("{what} overflows u64")))
}

fn parse_line(raw: &[u8], line: usize) -> Result<FaiRecord, FaiError> {
    let text = std::str::from_utf8(raw).map_err(|_| malformed(line, "line is not UTF-8"))?;
    let fields: Vec<&str> = text.split('\t').collect();
    if fields.len() != 5 {
        return Err(malformed(
            line,
            format!("expected 5 tab-separated fields, found {}", fields.len()),
        ));
    }
    if let Some(reason) = name_problem(fields[0]) {
        return Err(malformed(line, reason));
    }
    let rec = FaiRecord {
        name: fields[0].to_string(),
        length: parse_u64(fields[1], line, "LENGTH")?,
        offset: parse_u64(fields[2], line, "OFFSET")?,
        line_bases: parse_u64(fields[3], line, "LINEBASES")?,
        line_width: parse_u64(fields[4], line, "LINEWIDTH")?,
    };
    validate_geometry(&rec)?;
    Ok(rec)
}

/// Strictly parses a `.fai` file (LF or CRLF line endings, 5 columns, unique
/// names, valid geometry). An empty input is a valid empty index.
///
/// # Errors
/// Returns [`FaiError`] on any malformed line, duplicate name, or invalid geometry.
pub fn read_fai(input: &[u8]) -> Result<FaiIndex, FaiError> {
    let mut lines: Vec<&[u8]> = input.split(|b| *b == b'\n').collect();
    if matches!(input.last(), None | Some(b'\n')) {
        lines.pop();
    }
    let mut records = Vec::with_capacity(lines.len());
    let mut seen = HashSet::new();
    for (idx, raw) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let content: &[u8] = raw.strip_suffix(b"\r").unwrap_or(raw);
        let rec = parse_line(content, line_no)?;
        if !seen.insert(rec.name.clone()) {
            return Err(FaiError::DuplicateSequenceName { name: rec.name });
        }
        records.push(rec);
    }
    Ok(FaiIndex { records })
}

/// Serialises an index as canonical `\n`-terminated 5-column TSV, after
/// validating names, geometry, and uniqueness.
///
/// # Errors
/// Returns [`FaiError`] if any record is invalid or a name is duplicated.
pub fn write_fai(index: &FaiIndex) -> Result<Vec<u8>, FaiError> {
    let mut out = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for rec in &index.records {
        if let Some(reason) = name_problem(&rec.name) {
            return Err(malformed(0, reason));
        }
        validate_geometry(rec)?;
        if !seen.insert(rec.name.as_str()) {
            return Err(FaiError::DuplicateSequenceName {
                name: rec.name.clone(),
            });
        }
        let line = format!(
            "{}\t{}\t{}\t{}\t{}\n",
            rec.name, rec.length, rec.offset, rec.line_bases, rec.line_width
        );
        out.extend_from_slice(line.as_bytes());
    }
    Ok(out)
}

/// Returns `(content_end, next_line_start)` for the line starting at `pos`.
/// `content_end` excludes the `\n` and any `\r` immediately before it.
fn line_bounds(buf: &[u8], pos: usize) -> (usize, usize) {
    let rest = buf.get(pos..).unwrap_or_default();
    match rest.iter().position(|&b| b == b'\n') {
        Some(i) => {
            let nl = pos + i;
            let content_end = if nl > pos && buf.get(nl - 1) == Some(&b'\r') {
                nl - 1
            } else {
                nl
            };
            (content_end, nl + 1)
        }
        None => (buf.len(), buf.len()),
    }
}

fn to_u64(n: usize) -> Result<u64, FaiError> {
    u64::try_from(n).map_err(|_| malformed(0, "input offset overflows u64"))
}

/// A sequence record still accepting lines during FASTA scanning.
struct OpenRecord {
    name: String,
    offset: u64,
    length: u64,
    /// `(line_bases, line_width)` of the first sequence line.
    first: Option<(u64, u64)>,
    /// `(line_bases, line_width, line_no)` of the most recent line.
    prev: Option<(u64, u64, usize)>,
}

impl OpenRecord {
    fn push_line(&mut self, bases: u64, width: u64, line_no: usize) -> Result<(), FaiError> {
        match self.first {
            None => self.first = Some((bases, width)),
            Some((fb, fw)) => {
                if let Some((pb, pw, pline)) = self.prev {
                    if (pb, pw) != (fb, fw) {
                        return Err(FaiError::InconsistentLineLength {
                            name: self.name.clone(),
                            line: pline,
                            expected: fb,
                            found: pb,
                        });
                    }
                }
                if bases > fb {
                    return Err(FaiError::InconsistentLineLength {
                        name: self.name.clone(),
                        line: line_no,
                        expected: fb,
                        found: bases,
                    });
                }
            }
        }
        self.length = self
            .length
            .checked_add(bases)
            .ok_or_else(|| malformed(line_no, "sequence length overflows u64"))?;
        self.prev = Some((bases, width, line_no));
        Ok(())
    }

    fn finish(self) -> Result<FaiRecord, FaiError> {
        let (line_bases, line_width) = self.first.unwrap_or((0, 0));
        let rec = FaiRecord {
            name: self.name,
            length: self.length,
            offset: self.offset,
            line_bases,
            line_width,
        };
        validate_geometry(&rec)?;
        Ok(rec)
    }
}

#[derive(Default)]
struct FaiBuilder {
    records: Vec<FaiRecord>,
    seen: HashSet<String>,
    current: Option<OpenRecord>,
}

impl FaiBuilder {
    fn close_current(&mut self) -> Result<(), FaiError> {
        if let Some(open) = self.current.take() {
            self.records.push(open.finish()?);
        }
        Ok(())
    }

    fn start_record(
        &mut self,
        header: &[u8],
        line_no: usize,
        offset: usize,
    ) -> Result<(), FaiError> {
        self.close_current()?;
        let token = header
            .get(1..)
            .unwrap_or_default()
            .split(|b| b.is_ascii_whitespace())
            .next()
            .unwrap_or_default();
        let name = std::str::from_utf8(token)
            .map_err(|_| malformed(line_no, "header name is not UTF-8"))?;
        if let Some(reason) = name_problem(name) {
            return Err(malformed(line_no, reason));
        }
        if !self.seen.insert(name.to_string()) {
            return Err(FaiError::DuplicateSequenceName {
                name: name.to_string(),
            });
        }
        self.current = Some(OpenRecord {
            name: name.to_string(),
            offset: to_u64(offset)?,
            length: 0,
            first: None,
            prev: None,
        });
        Ok(())
    }

    fn sequence_line(
        &mut self,
        content: &[u8],
        line_no: usize,
        term: usize,
    ) -> Result<(), FaiError> {
        let open = self
            .current
            .as_mut()
            .ok_or_else(|| malformed(line_no, "sequence line before any '>' header"))?;
        if content.is_empty() {
            return Err(malformed(line_no, "blank line inside a sequence"));
        }
        if !content.iter().all(u8::is_ascii_graphic) {
            return Err(malformed(line_no, "non-base byte in sequence line"));
        }
        let bases = to_u64(content.len())?;
        // An unterminated final line is assigned the LF width (samtools convention).
        let eff_term = to_u64(term.max(1))?;
        let width = bases
            .checked_add(eff_term)
            .ok_or_else(|| malformed(line_no, "line width overflows u64"))?;
        open.push_line(bases, width, line_no)
    }

    fn finish(mut self) -> Result<FaiIndex, FaiError> {
        self.close_current()?;
        Ok(FaiIndex {
            records: self.records,
        })
    }
}

/// Builds a `.fai` index directly from raw FASTA bytes (LF or CRLF).
///
/// Every non-final line of a sequence must share the first line's
/// `line_bases` and `line_width`; a ragged internal line is refused with
/// [`FaiError::InconsistentLineLength`] because it breaks random access.
///
/// # Errors
/// Returns [`FaiError`] on malformed FASTA, duplicate names, or ragged lines.
pub fn build_fai(fasta_bytes: &[u8]) -> Result<FaiIndex, FaiError> {
    let mut builder = FaiBuilder::default();
    let mut pos = 0usize;
    let mut line_no = 0usize;
    while pos < fasta_bytes.len() {
        line_no += 1;
        let (content_end, next) = line_bounds(fasta_bytes, pos);
        let content = fasta_bytes.get(pos..content_end).unwrap_or_default();
        if content.first() == Some(&b'>') {
            builder.start_record(content, line_no, next)?;
        } else {
            builder.sequence_line(content, line_no, next - content_end)?;
        }
        pos = next;
    }
    builder.finish()
}

/// Byte offset of base `pos` (0-based) within the record's sequence.
fn base_byte(rec: &FaiRecord, pos: u64) -> Option<u64> {
    let line = pos / rec.line_bases;
    let col = pos % rec.line_bases;
    line.checked_mul(rec.line_width)?
        .checked_add(col)?
        .checked_add(rec.offset)
}

/// Extracts the 0-based half-open base range `[start, end)` of `name` by
/// seeking directly to each line it touches. Line terminators are skipped;
/// no preceding sequence is read.
///
/// # Errors
/// Returns [`FaiError`] for an unknown name, an inverted or out-of-bounds
/// region, invalid geometry, arithmetic overflow, or a failing reader.
pub fn fetch_region<R: Read + Seek>(
    reader: &mut R,
    index: &FaiIndex,
    name: &str,
    start: u64,
    end: u64,
) -> Result<Vec<u8>, FaiError> {
    let rec = index.get(name).ok_or_else(|| FaiError::SequenceNotFound {
        name: name.to_string(),
    })?;
    validate_geometry(rec)?;
    if start > end {
        return Err(FaiError::InvertedRegion {
            name: name.to_string(),
            start,
            end,
        });
    }
    if end > rec.length {
        return Err(FaiError::RegionOutOfBounds {
            name: name.to_string(),
            start,
            end,
            length: rec.length,
        });
    }
    let overflow = || FaiError::InvalidGeometry {
        name: name.to_string(),
        reason: "byte offset overflows u64".to_string(),
    };
    // Validate the `.fai` against the FASTA byte length before any buffer is
    // sized from its fields: a record whose last base lies past EOF is refused (#8452).
    let fasta_len = reader.seek(SeekFrom::End(0)).map_err(|e| io_err(&e))?;
    if rec.length > 0 {
        let last = base_byte(rec, rec.length - 1).ok_or_else(overflow)?;
        if last >= fasta_len {
            return Err(FaiError::InvalidGeometry {
                name: name.to_string(),
                reason: format!("sequence extends past the FASTA length of {fasta_len} bytes"),
            });
        }
    }
    let mut out = Vec::new();
    let mut pos = start;
    while pos < end {
        let col = pos % rec.line_bases;
        let run = (rec.line_bases - col).min(end - pos);
        let at = base_byte(rec, pos).ok_or_else(overflow)?;
        reader.seek(SeekFrom::Start(at)).map_err(|e| io_err(&e))?;
        let n = usize::try_from(run).map_err(|_| overflow())?;
        let mut buf = vec![0u8; n];
        reader.read_exact(&mut buf).map_err(|e| io_err(&e))?;
        out.extend_from_slice(&buf);
        pos = pos.checked_add(run).ok_or_else(overflow)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Wraps `seq` at `width` bases per line with the given terminator.
    fn wrap(seq: &[u8], width: usize, eol: &str) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in seq.chunks(width) {
            out.extend_from_slice(chunk);
            out.extend_from_slice(eol.as_bytes());
        }
        out
    }

    fn contig(name: &str, seq: &[u8], width: usize, eol: &str) -> Vec<u8> {
        let mut out = format!(">{name} test description{eol}").into_bytes();
        out.extend(wrap(seq, width, eol));
        out
    }

    fn multi_fasta(eol: &str) -> (Vec<u8>, Vec<(&'static str, Vec<u8>)>) {
        let truth: Vec<(&'static str, Vec<u8>)> = vec![
            (
                "chr1",
                [b"ACGTACGTAC".repeat(3), b"GTACGTAC".to_vec()].concat(),
            ),
            ("chr2", b"GGGCCCAATT".to_vec()),
            ("empty", Vec::new()),
            ("chr3", b"TTTTTTTTTTTTTTTTTTTTTTTTT".to_vec()),
        ];
        let mut fasta = Vec::new();
        for (name, seq) in &truth {
            fasta.extend(contig(name, seq, 10, eol));
        }
        (fasta, truth)
    }

    fn cursor(bytes: &[u8]) -> Cursor<&[u8]> {
        Cursor::new(bytes)
    }

    fn rec(name: &str, length: u64, offset: u64, lb: u64, lw: u64) -> FaiRecord {
        FaiRecord {
            name: name.to_string(),
            length,
            offset,
            line_bases: lb,
            line_width: lw,
        }
    }

    #[test]
    fn build_fields_exact_lf() {
        let fasta = b">chr1 desc\nACGTACGTAC\nGTAC\n>chr2\nGGGGG\n";
        let idx = build_fai(fasta).expect("valid LF FASTA");
        assert_eq!(idx.records[0], rec("chr1", 14, 11, 10, 11));
        assert_eq!(idx.records[1], rec("chr2", 5, 33, 5, 6));
        assert_eq!(idx.len(), 2);
        assert!(!idx.is_empty());
    }

    #[test]
    fn build_fields_exact_crlf() {
        let fasta = b">chr1\r\nACGT\r\nAC\r\n";
        let idx = build_fai(fasta).expect("valid CRLF FASTA");
        assert_eq!(idx.records, vec![rec("chr1", 6, 7, 4, 6)]);
    }

    #[test]
    fn header_description_is_stripped_to_name() {
        let err = build_fai(b">  \t x\nA\n").err();
        assert!(matches!(err, Some(FaiError::MalformedRecord { .. })));
        let idx = build_fai(b">chr9\tdesc here\nA\n").expect("tab-separated desc");
        assert_eq!(idx.records[0].name, "chr9");
    }

    #[test]
    fn empty_sequence_has_zero_geometry() {
        let idx = build_fai(b">a\n>b\nAC\n").expect("empty record allowed");
        assert_eq!(idx.records[0], rec("a", 0, 3, 0, 0));
        assert_eq!(idx.records[1].length, 2);
    }

    #[test]
    fn unterminated_final_single_line_uses_lf_width() {
        let idx = build_fai(b">x\nACGT").expect("no trailing newline");
        assert_eq!(idx.records[0], rec("x", 4, 3, 4, 5));
    }

    #[test]
    fn empty_fasta_is_empty_index() {
        let idx = build_fai(b"").expect("empty input");
        assert!(idx.is_empty());
        assert_eq!(write_fai(&idx).expect("write empty"), Vec::<u8>::new());
    }

    #[test]
    fn round_trip_multi_contig_lf_and_crlf() {
        for eol in ["\n", "\r\n"] {
            let (fasta, _) = multi_fasta(eol);
            let built = build_fai(&fasta).expect("build");
            let bytes = write_fai(&built).expect("write");
            let parsed = read_fai(&bytes).expect("read back");
            assert_eq!(parsed, built, "eol={eol:?}");
            assert_eq!(write_fai(&parsed).expect("rewrite"), bytes);
        }
    }

    #[test]
    fn fetch_region_matches_ground_truth() {
        for eol in ["\n", "\r\n"] {
            let (fasta, truth) = multi_fasta(eol);
            let idx = build_fai(&fasta).expect("build");
            let mut r = cursor(&fasta);
            for (name, seq) in &truth {
                let len = seq.len() as u64;
                let full = fetch_region(&mut r, &idx, name, 0, len).expect("full");
                assert_eq!(&full, seq, "{name} eol={eol:?}");
            }
            let c1 = &truth[0].1;
            // Spans the 10-base line boundary.
            let got = fetch_region(&mut r, &idx, "chr1", 8, 13).expect("span");
            assert_eq!(got, c1[8..13]);
            // Single base on the last, short line.
            let got = fetch_region(&mut r, &idx, "chr1", 37, 38).expect("single");
            assert_eq!(got, c1[37..38]);
            // Empty region.
            assert!(fetch_region(&mut r, &idx, "chr1", 20, 20)
                .expect("empty")
                .is_empty());
            // Last base of chr2 (single 10-base line).
            let got = fetch_region(&mut r, &idx, "chr2", 9, 10).expect("tail");
            assert_eq!(got, b"T");
            // Zero-length record.
            assert!(fetch_region(&mut r, &idx, "empty", 0, 0)
                .expect("zero")
                .is_empty());
        }
    }

    #[test]
    fn fetch_region_refusals() {
        let (fasta, _) = multi_fasta("\n");
        let idx = build_fai(&fasta).expect("build");
        let mut r = cursor(&fasta);
        assert!(matches!(
            fetch_region(&mut r, &idx, "chr1", 5, 4),
            Err(FaiError::InvertedRegion {
                start: 5,
                end: 4,
                ..
            })
        ));
        assert!(matches!(
            fetch_region(&mut r, &idx, "chr1", 0, 39),
            Err(FaiError::RegionOutOfBounds { length: 38, .. })
        ));
        assert!(matches!(
            fetch_region(&mut r, &idx, "nope", 0, 1),
            Err(FaiError::SequenceNotFound { .. })
        ));
    }

    #[test]
    fn fetch_region_refuses_index_longer_than_truncated_fasta() {
        // The index describes the full FASTA but the reader holds only 20 bytes.
        let (fasta, _) = multi_fasta("\n");
        let idx = build_fai(&fasta).expect("build");
        let mut r = cursor(&fasta[..20]);
        assert!(matches!(
            fetch_region(&mut r, &idx, "chr1", 0, 38),
            Err(FaiError::InvalidGeometry { .. })
        ));
    }

    /// Reader that reports a long enough length but fails every seek or read.
    struct FailingReader {
        seek_fails: bool,
    }

    impl Read for FailingReader {
        fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("read failed"))
        }
    }

    impl Seek for FailingReader {
        fn seek(&mut self, _pos: SeekFrom) -> std::io::Result<u64> {
            if self.seek_fails {
                Err(std::io::Error::other("seek failed"))
            } else {
                Ok(1 << 20)
            }
        }
    }

    #[test]
    fn fetch_region_maps_reader_failures_to_io() {
        let idx = build_fai(b">c\nACGT\n").expect("build");
        for seek_fails in [true, false] {
            let mut r = FailingReader { seek_fails };
            assert!(
                matches!(fetch_region(&mut r, &idx, "c", 0, 4), Err(FaiError::Io(_))),
                "seek_fails={seek_fails}"
            );
        }
    }

    #[test]
    fn fetch_region_rejects_invalid_directly_constructed_geometry() {
        let idx = FaiIndex {
            records: vec![rec("bad", 10, 0, 0, 0)],
        };
        let mut r = cursor(b"");
        assert!(matches!(
            fetch_region(&mut r, &idx, "bad", 0, 1),
            Err(FaiError::InvalidGeometry { .. })
        ));
    }

    #[test]
    fn fetch_region_refuses_fai_claiming_bases_past_fasta_end() {
        // A hostile `.fai` claiming a 1 GiB sequence over a ~100-byte FASTA must
        // be refused before any read buffer is sized from its fields (#8452).
        let (fasta, _) = multi_fasta("\n");
        let giant = 1u64 << 30;
        let idx = FaiIndex {
            records: vec![rec("chr1", giant, 3, giant, giant + 1)],
        };
        let mut r = cursor(&fasta);
        assert!(matches!(
            fetch_region(&mut r, &idx, "chr1", 0, giant),
            Err(FaiError::InvalidGeometry { .. })
        ));
    }

    #[test]
    fn fetch_region_accepts_fai_ending_exactly_at_fasta_end() {
        // Boundary: the last base is the final byte of the FASTA; must succeed.
        let fasta = b">c\nACGT";
        let idx = build_fai(fasta).expect("build");
        let mut r = cursor(fasta);
        assert_eq!(
            fetch_region(&mut r, &idx, "c", 0, 4).expect("tail"),
            b"ACGT"
        );
    }

    #[test]
    fn fetch_region_refuses_rather_than_clamps_past_length() {
        // Decision (#8452): an end past LENGTH is refused, not clamped.
        let (fasta, _) = multi_fasta("\n");
        let idx = build_fai(&fasta).expect("build");
        let mut r = cursor(&fasta);
        assert!(matches!(
            fetch_region(&mut r, &idx, "chr2", 0, 11),
            Err(FaiError::RegionOutOfBounds { length: 10, .. })
        ));
    }

    #[test]
    fn read_fai_refuses_trailing_blank_line() {
        // Decision (#8452): a trailing blank line is refused, not skipped.
        assert!(matches!(
            read_fai(b"a\t4\t3\t4\t5\n\n"),
            Err(FaiError::MalformedRecord { line: 2, .. })
        ));
    }

    #[test]
    fn ragged_internal_line_is_refused() {
        let err = build_fai(b">c\nACGTA\nAC\nACGTA\n").expect_err("ragged");
        assert!(matches!(
            err,
            FaiError::InconsistentLineLength {
                line: 3,
                expected: 5,
                found: 2,
                ..
            }
        ));
    }

    #[test]
    fn longer_later_line_is_refused() {
        let err = build_fai(b">c\nACG\nACGTA\n").expect_err("too long");
        assert!(matches!(
            err,
            FaiError::InconsistentLineLength {
                line: 3,
                expected: 3,
                found: 5,
                ..
            }
        ));
    }

    #[test]
    fn crlf_mixed_with_lf_is_refused_as_ragged() {
        let err = build_fai(b">c\nACGT\r\nACGT\nA\n").expect_err("mixed eol");
        assert!(matches!(err, FaiError::InconsistentLineLength { .. }));
    }

    #[test]
    fn duplicate_names_refused_everywhere() {
        assert!(matches!(
            build_fai(b">a\nAC\n>a\nGT\n"),
            Err(FaiError::DuplicateSequenceName { .. })
        ));
        let dup = FaiIndex {
            records: vec![rec("a", 1, 3, 1, 2), rec("a", 1, 9, 1, 2)],
        };
        assert!(matches!(
            write_fai(&dup),
            Err(FaiError::DuplicateSequenceName { .. })
        ));
        assert!(matches!(
            read_fai(b"a\t1\t3\t1\t2\na\t1\t9\t1\t2\n"),
            Err(FaiError::DuplicateSequenceName { .. })
        ));
    }

    #[test]
    fn malformed_fasta_is_refused() {
        assert!(matches!(
            build_fai(b"AC\n"),
            Err(FaiError::MalformedRecord { line: 1, .. })
        ));
        assert!(matches!(
            build_fai(b">a\nAC\n\nGT\n"),
            Err(FaiError::MalformedRecord { line: 3, .. })
        ));
        assert!(matches!(
            build_fai(b">a\nA C\n"),
            Err(FaiError::MalformedRecord { .. })
        ));
        assert!(matches!(
            build_fai(b">\nAC\n"),
            Err(FaiError::MalformedRecord { .. })
        ));
        assert!(matches!(
            build_fai(b">a\xff\nAC\n"),
            Err(FaiError::MalformedRecord { .. })
        ));
    }

    #[test]
    fn read_fai_refuses_wrong_field_count() {
        assert!(matches!(
            read_fai(b"a\t1\t3\t1\n"),
            Err(FaiError::MalformedRecord { line: 1, .. })
        ));
        assert!(matches!(
            read_fai(b"a\t1\t3\t1\t2\t9\n"),
            Err(FaiError::MalformedRecord { line: 1, .. })
        ));
    }

    #[test]
    fn read_fai_refuses_bad_integers() {
        for bad in ["-1", "+1", "", "1.5", "0x10", "18446744073709551616"] {
            let line = format!("a\t{bad}\t3\t1\t2\n");
            assert!(
                matches!(
                    read_fai(line.as_bytes()),
                    Err(FaiError::MalformedRecord { .. })
                ),
                "accepted {bad:?}"
            );
        }
    }

    #[test]
    fn read_fai_refuses_bad_geometry() {
        // line_bases > line_width
        assert!(matches!(
            read_fai(b"a\t10\t3\t5\t4\n"),
            Err(FaiError::InvalidGeometry { .. })
        ));
        // line_bases == 0 with length > 0
        assert!(matches!(
            read_fai(b"a\t10\t3\t0\t0\n"),
            Err(FaiError::InvalidGeometry { .. })
        ));
        // terminator of 3 bytes
        assert!(matches!(
            read_fai(b"a\t10\t3\t5\t8\n"),
            Err(FaiError::InvalidGeometry { .. })
        ));
        // empty sequence with nonzero geometry
        assert!(matches!(
            read_fai(b"a\t0\t3\t5\t6\n"),
            Err(FaiError::InvalidGeometry { .. })
        ));
    }

    #[test]
    fn read_fai_refuses_bad_names_and_encoding() {
        assert!(matches!(
            read_fai(b"\t1\t3\t1\t2\n"),
            Err(FaiError::MalformedRecord { .. })
        ));
        assert!(matches!(
            read_fai(b"a b\t1\t3\t1\t2\n"),
            Err(FaiError::MalformedRecord { .. })
        ));
        assert!(matches!(
            read_fai(b"\xff\t1\t3\t1\t2\n"),
            Err(FaiError::MalformedRecord { .. })
        ));
    }

    #[test]
    fn read_fai_accepts_crlf_and_empty_input() {
        let idx = read_fai(b"a\t4\t3\t4\t5\r\n").expect("crlf index");
        assert_eq!(idx.records, vec![rec("a", 4, 3, 4, 5)]);
        assert!(read_fai(b"").expect("empty").is_empty());
    }

    #[test]
    fn read_fai_refuses_blank_line() {
        assert!(matches!(
            read_fai(b"a\t4\t3\t4\t5\n\na\t4\t3\t4\t5\n"),
            Err(FaiError::MalformedRecord { line: 2, .. })
        ));
    }

    #[test]
    fn write_fai_refuses_invalid_records() {
        let bad_name = FaiIndex {
            records: vec![rec("", 1, 3, 1, 2)],
        };
        assert!(matches!(
            write_fai(&bad_name),
            Err(FaiError::MalformedRecord { .. })
        ));
        let bad_geom = FaiIndex {
            records: vec![rec("a", 10, 3, 5, 4)],
        };
        assert!(matches!(
            write_fai(&bad_geom),
            Err(FaiError::InvalidGeometry { .. })
        ));
    }

    #[test]
    fn get_len_and_is_empty() {
        let idx = FaiIndex {
            records: vec![rec("a", 1, 3, 1, 2), rec("b", 0, 9, 0, 0)],
        };
        assert_eq!(idx.get("b").map(|r| r.offset), Some(9));
        assert!(idx.get("c").is_none());
        assert_eq!(idx.len(), 2);
        assert!(!idx.is_empty());
    }

    #[test]
    fn every_error_displays_and_is_an_error() {
        let errs: Vec<FaiError> = vec![
            malformed(1, "x"),
            FaiError::DuplicateSequenceName { name: "a".into() },
            FaiError::InvalidGeometry {
                name: "a".into(),
                reason: "r".into(),
            },
            FaiError::InconsistentLineLength {
                name: "a".into(),
                line: 1,
                expected: 1,
                found: 2,
            },
            FaiError::SequenceNotFound { name: "a".into() },
            FaiError::RegionOutOfBounds {
                name: "a".into(),
                start: 0,
                end: 2,
                length: 1,
            },
            FaiError::InvertedRegion {
                name: "a".into(),
                start: 2,
                end: 1,
            },
            FaiError::Io("boom".into()),
        ];
        for e in &errs {
            assert!(!e.to_string().is_empty());
            let _: &dyn std::error::Error = e;
        }
    }

    mod prop {
        use super::*;
        use proptest::prelude::*;

        fn contig_strategy() -> impl Strategy<Value = (Vec<u8>, usize, bool)> {
            (
                proptest::collection::vec(proptest::sample::select(&b"ACGTNacgtn"[..]), 0..300),
                1usize..=80,
                any::<bool>(),
            )
        }

        proptest! {
            #[test]
            fn write_then_read_round_trips(
                specs in proptest::collection::vec(
                    (0u64..1_000_000, any::<u64>(), 1u64..=200, 1u64..=2, any::<bool>()),
                    0..12,
                )
            ) {
                let records: Vec<FaiRecord> = specs
                    .iter()
                    .enumerate()
                    .map(|(i, &(len, off, lb, term, empty))| {
                        let (lb, lw) = if empty || len == 0 { (0, 0) } else { (lb, lb + term) };
                        let length = if empty { 0 } else { len };
                        rec(&format!("s{i}_x.y-z"), length, off, lb, lw)
                    })
                    .collect();
                let idx = FaiIndex { records };
                let bytes = write_fai(&idx).expect("valid records write");
                let back = read_fai(&bytes).expect("written index reads");
                prop_assert_eq!(back, idx);
            }

            #[test]
            fn built_index_fetches_exact_slices(
                contigs in proptest::collection::vec(contig_strategy(), 1..5),
                queries in proptest::collection::vec((0usize..8, any::<u64>(), any::<u64>()), 1..12),
            ) {
                let mut fasta = Vec::new();
                let mut truth = Vec::new();
                for (i, (seq, width, crlf)) in contigs.iter().enumerate() {
                    let eol = if *crlf { "\r\n" } else { "\n" };
                    let name = format!("chr{i}");
                    fasta.extend(contig(&name, seq, *width, eol));
                    truth.push((name, seq.clone()));
                }
                let idx = build_fai(&fasta).expect("generated FASTA builds");
                let bytes = write_fai(&idx).expect("writes");
                let idx = read_fai(&bytes).expect("reads");
                let mut r = Cursor::new(fasta.as_slice());
                for (which, a, b) in queries {
                    let (name, seq) = &truth[which % truth.len()];
                    let len = seq.len() as u64;
                    let x = a % (len + 1);
                    let y = b % (len + 1);
                    let (s, e) = if x <= y { (x, y) } else { (y, x) };
                    let got = fetch_region(&mut r, &idx, name, s, e).expect("in-bounds fetch");
                    prop_assert_eq!(&got[..], &seq[s as usize..e as usize]);
                }
            }
        }
    }
}
