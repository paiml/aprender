//! Strict GFF3 read and deterministic write (`BIO-GFF-001`).
//!
//! A GFF3 file is `##gff-version 3` (or `3.N` / `3.N.N`) on line 1, then any mix
//! of `##directive` lines, `###` forward-reference barriers, `#comment` lines and
//! nine-column tab-delimited feature lines. Every grammar or semantic violation
//! is refused with its 1-based line, 1-based column (0 when the whole line is at
//! fault), and rule name (`BIO-STRICT-001`). Nothing is guessed: CR, BOM, empty
//! lines, blank fields, whitespace inside columns 1 to 8, `start > end`, a CDS
//! without a phase, and malformed or duplicate attributes (including trailing
//! semicolons and empty values like `Note=`) are all refused.
//! `##FASTA` sections are refused by name rather than half-supported.
//!
//! Attribute tags and values are kept exactly as written, percent escapes
//! included (`%3B` stays `%3B`); a `%` not followed by two hex digits is refused.
//!
//! Writing is strict and deterministic (`BIO-DET-001`): [`format_gff`] renders the
//! file and then re-parses its own output, so anything it returns parses back to
//! exactly the value it was given.

use std::collections::HashSet;
use std::fmt;

type Rule = &'static str;

/// Column 7: `+`, `-`, `.` (not stranded) or `?` (stranded, strand unknown).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strand {
    Plus,
    Minus,
    Unstranded,
    Unknown,
}

impl Strand {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plus => "+",
            Self::Minus => "-",
            Self::Unstranded => ".",
            Self::Unknown => "?",
        }
    }
}

/// Column 8: bases to remove from the start of a CDS to reach the next codon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Zero,
    One,
    Two,
}

impl Phase {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "0",
            Self::One => "1",
            Self::Two => "2",
        }
    }
}

/// One `tag=value[,value…]` entry of column 9, escapes preserved verbatim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attribute {
    pub tag: String,
    pub values: Vec<String>,
}

/// One feature line. `start` and `end` are 1-based and inclusive.
#[derive(Debug, Clone, PartialEq)]
pub struct GffRecord {
    pub seqid: String,
    pub source: String,
    pub feature_type: String,
    pub start: u64,
    pub end: u64,
    /// `None` for `.`.
    pub score: Option<f64>,
    pub strand: Strand,
    /// `None` for `.`; required when `feature_type` is `CDS`.
    pub phase: Option<Phase>,
    /// Empty for `.`.
    pub attributes: Vec<Attribute>,
}

/// One line after the `##gff-version` line, in file order.
#[derive(Debug, Clone, PartialEq)]
pub enum GffLine {
    Feature(GffRecord),
    /// A `##` directive, stored without the leading `##`.
    Directive(String),
    /// `###`: all forward references so far are resolved.
    Resolve,
    /// A `#` comment, stored without the leading `#`.
    Comment(String),
}

/// A parsed GFF3 file.
#[derive(Debug, Clone, PartialEq)]
pub struct Gff {
    /// The text after `##gff-version `: `3`, `3.N` or `3.N.N`.
    pub version: String,
    pub lines: Vec<GffLine>,
}

impl Gff {
    /// The feature lines, in file order.
    pub fn features(&self) -> impl Iterator<Item = &GffRecord> {
        self.lines.iter().filter_map(|line| match line {
            GffLine::Feature(record) => Some(record),
            _ => None,
        })
    }
}

/// Refusal raised by strict GFF3 parsing or formatting (`BIO-STRICT-001`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GffError {
    Refused {
        /// 1-based line number (in the output, for [`format_gff`]).
        line: usize,
        /// 1-based tab-delimited column, or 0 when the whole line is at fault.
        column: usize,
        /// Grammar or semantic rule name (without the `BIO_ERR_` prefix).
        rule: Rule,
    },
}

impl fmt::Display for GffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused { line, column, rule } => write!(
                f,
                "BIO_ERR_{rule}: line {line}, column {column} is not valid GFF3"
            ),
        }
    }
}

impl std::error::Error for GffError {}

fn refuse(line: usize, column: usize, rule: Rule) -> GffError {
    GffError::Refused { line, column, rule }
}

fn at(line: usize, column: usize) -> impl Fn(Rule) -> GffError {
    move |rule| refuse(line, column, rule)
}

/// Parses strict GFF3 text.
///
/// Lines are split on `\n` by hand so a `\r` is never stripped silently.
pub fn parse(text: &str) -> Result<Gff, GffError> {
    if text.is_empty() {
        return Err(refuse(1, 0, "GFF_VERSION_MISSING"));
    }
    let lines = split_lines(text);
    check_line(1, lines[0])?;
    let version = parse_version(lines[0])?;
    let mut parsed = Vec::with_capacity(lines.len() - 1);
    for (idx, raw) in lines.iter().enumerate().skip(1) {
        let line = idx + 1;
        check_line(line, raw)?;
        parsed.push(parse_line(line, raw)?);
    }
    Ok(Gff {
        version,
        lines: parsed,
    })
}

fn split_lines(text: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        lines.pop();
    }
    lines
}

/// Whole-line refusals shared by every line kind.
fn check_line(line: usize, raw: &str) -> Result<(), GffError> {
    if raw.contains('\r') {
        return Err(refuse(line, 0, "GFF_CR"));
    }
    if raw.contains('\u{feff}') {
        return Err(refuse(line, 0, "GFF_BOM"));
    }
    if raw.is_empty() {
        return Err(refuse(line, 0, "GFF_EMPTY_LINE"));
    }
    Ok(())
}

/// ASCII digits only: `str::parse` would also accept a leading `+`.
fn all_digits(field: &str) -> bool {
    !field.is_empty() && field.bytes().all(|b| b.is_ascii_digit())
}

/// `3`, `3.N` or `3.N.N`.
fn is_version_3(version: &str) -> bool {
    let parts: Vec<&str> = version.split('.').collect();
    parts[0] == "3" && parts.len() <= 3 && parts[1..].iter().all(|p| all_digits(p))
}

fn parse_version(raw: &str) -> Result<String, GffError> {
    match raw.strip_prefix("##gff-version ") {
        Some(version) if is_version_3(version) => Ok(version.to_owned()),
        Some(_) => Err(refuse(1, 0, "GFF_UNSUPPORTED_VERSION")),
        None => Err(refuse(1, 0, "GFF_VERSION_MISSING")),
    }
}

fn parse_line(line: usize, raw: &str) -> Result<GffLine, GffError> {
    if raw == "###" {
        return Ok(GffLine::Resolve);
    }
    if let Some(body) = raw.strip_prefix("##") {
        return parse_directive(line, body).map(GffLine::Directive);
    }
    if let Some(body) = raw.strip_prefix('#') {
        if body.chars().any(char::is_control) {
            return Err(refuse(line, 0, "GFF_FIELD_CONTROL"));
        }
        return Ok(GffLine::Comment(body.to_owned()));
    }
    parse_record(line, raw).map(GffLine::Feature)
}

/// A directive is `##name[ args]`; the name is ASCII alphanumeric plus `-_.`.
fn parse_directive(line: usize, body: &str) -> Result<String, GffError> {
    if body.chars().any(char::is_control) {
        return Err(refuse(line, 0, "GFF_FIELD_CONTROL"));
    }
    let name = body.split(' ').next().unwrap_or_default();
    let name_ok = name
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_alphanumeric())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    if !name_ok {
        return Err(refuse(line, 0, "GFF_INVALID_DIRECTIVE"));
    }
    match name {
        "gff-version" => Err(refuse(line, 0, "GFF_DUPLICATE_VERSION")),
        "FASTA" => Err(refuse(line, 0, "GFF_FASTA_UNSUPPORTED")),
        "sequence-region" if !is_sequence_region(body) => {
            Err(refuse(line, 0, "GFF_INVALID_SEQUENCE_REGION"))
        }
        _ => Ok(body.to_owned()),
    }
}

/// `sequence-region seqid start end`, single-space separated, `1 <= start <= end`.
fn is_sequence_region(body: &str) -> bool {
    let parts: Vec<&str> = body.split(' ').collect();
    if parts.len() != 4 || parts[1].is_empty() || !parts[1].is_ascii() {
        return false;
    }
    match (parse_coord(parts[2]), parse_coord(parts[3])) {
        (Ok(start), Ok(end)) => start <= end,
        _ => false,
    }
}

fn parse_record(line: usize, raw: &str) -> Result<GffRecord, GffError> {
    let fields: Vec<&str> = raw.split('\t').collect();
    if fields.len() != 9 {
        return Err(refuse(line, 0, "GFF_COLUMN_COUNT"));
    }
    for (idx, field) in fields.iter().enumerate().take(8) {
        check_field(field).map_err(at(line, idx + 1))?;
    }
    if fields[0].starts_with('>') {
        return Err(refuse(line, 1, "GFF_INVALID_SEQID"));
    }
    if fields[2] == "." {
        return Err(refuse(line, 3, "GFF_INVALID_TYPE"));
    }
    let start = parse_coord(fields[3]).map_err(at(line, 4))?;
    let end = parse_coord(fields[4]).map_err(at(line, 5))?;
    if end < start {
        return Err(refuse(line, 5, "GFF_END_BEFORE_START"));
    }
    let phase = parse_phase(fields[7]).map_err(at(line, 8))?;
    if fields[2] == "CDS" && phase.is_none() {
        return Err(refuse(line, 8, "GFF_CDS_PHASE_MISSING"));
    }
    Ok(GffRecord {
        seqid: fields[0].to_owned(),
        source: fields[1].to_owned(),
        feature_type: fields[2].to_owned(),
        start,
        end,
        score: parse_score(fields[5]).map_err(at(line, 6))?,
        strand: parse_strand(fields[6]).map_err(at(line, 7))?,
        phase,
        attributes: parse_attributes(fields[8]).map_err(at(line, 9))?,
    })
}

/// Columns 1 to 8: non-empty, printable ASCII, no whitespace.
fn check_field(field: &str) -> Result<(), Rule> {
    if field.is_empty() {
        return Err("GFF_EMPTY_FIELD");
    }
    for c in field.chars() {
        if c.is_whitespace() {
            return Err("GFF_FIELD_WHITESPACE");
        }
        if c.is_control() {
            return Err("GFF_FIELD_CONTROL");
        }
        if !c.is_ascii() {
            return Err("GFF_NON_ASCII");
        }
    }
    Ok(())
}

/// A 1-based coordinate: ASCII digits, at least 1, fits in `u64`.
fn parse_coord(field: &str) -> Result<u64, Rule> {
    if !all_digits(field) {
        return Err("GFF_INVALID_COORD");
    }
    match field.parse::<u64>() {
        Ok(value) if value >= 1 => Ok(value),
        _ => Err("GFF_INVALID_COORD"),
    }
}

/// `[+|-](digits[.digits]|.digits)[(e|E)[+|-]digits]`. No `inf`/`nan`, no hex.
fn is_decimal(field: &str) -> bool {
    let unsigned = field.strip_prefix(['+', '-']).unwrap_or(field);
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((m, e)) => (m, Some(e)),
        None => (unsigned, None),
    };
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits_ok = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    let mantissa_ok = digits_ok(int) && digits_ok(frac) && !(int.is_empty() && frac.is_empty());
    let exponent_ok = exponent.is_none_or(|e| all_digits(e.strip_prefix(['+', '-']).unwrap_or(e)));
    mantissa_ok && exponent_ok
}

fn parse_score(field: &str) -> Result<Option<f64>, Rule> {
    if field == "." {
        return Ok(None);
    }
    if !is_decimal(field) {
        return Err("GFF_INVALID_SCORE");
    }
    match field.parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(Some(value)),
        _ => Err("GFF_INVALID_SCORE"),
    }
}

fn parse_strand(field: &str) -> Result<Strand, Rule> {
    match field {
        "+" => Ok(Strand::Plus),
        "-" => Ok(Strand::Minus),
        "." => Ok(Strand::Unstranded),
        "?" => Ok(Strand::Unknown),
        _ => Err("GFF_INVALID_STRAND"),
    }
}

fn parse_phase(field: &str) -> Result<Option<Phase>, Rule> {
    match field {
        "." => Ok(None),
        "0" => Ok(Some(Phase::Zero)),
        "1" => Ok(Some(Phase::One)),
        "2" => Ok(Some(Phase::Two)),
        _ => Err("GFF_INVALID_PHASE"),
    }
}

/// Every `%` starts a two-hex-digit escape.
fn escapes_ok(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.iter().enumerate().all(|(idx, &b)| {
        b != b'%'
            || (bytes.get(idx + 1).is_some_and(u8::is_ascii_hexdigit)
                && bytes.get(idx + 2).is_some_and(u8::is_ascii_hexdigit))
    })
}

/// A tag: non-empty, no whitespace, no reserved `=;,&`, valid escapes.
fn is_tag(tag: &str) -> bool {
    !tag.is_empty()
        && !tag.contains(['=', ';', ',', '&'])
        && !tag.chars().any(char::is_whitespace)
        && escapes_ok(tag)
}

/// A value: non-empty, no reserved `=;,&`, no whitespace but the space, valid escapes.
fn is_value(value: &str) -> bool {
    !value.is_empty()
        && !value.contains(['=', ';', ',', '&'])
        && value.chars().all(|c| c == ' ' || !c.is_whitespace())
        && escapes_ok(value)
}

fn parse_attributes(field: &str) -> Result<Vec<Attribute>, Rule> {
    if field.is_empty() {
        return Err("GFF_EMPTY_FIELD");
    }
    if field.chars().any(char::is_control) {
        return Err("GFF_FIELD_CONTROL");
    }
    if field == "." {
        return Ok(Vec::new());
    }
    let mut seen = HashSet::new();
    let mut attributes = Vec::new();
    for item in field.split(';') {
        let Some((tag, value)) = item.split_once('=') else {
            return Err("GFF_INVALID_ATTRIBUTE");
        };
        let values: Vec<&str> = value.split(',').collect();
        if !is_tag(tag) || !values.iter().all(|v| is_value(v)) {
            return Err("GFF_INVALID_ATTRIBUTE");
        }
        if !seen.insert(tag) {
            return Err("GFF_DUPLICATE_ATTRIBUTE");
        }
        attributes.push(Attribute {
            tag: tag.to_owned(),
            values: values.into_iter().map(str::to_owned).collect(),
        });
    }
    Ok(attributes)
}

/// Formats a GFF3 file deterministically.
///
/// The rendered text is re-parsed before it is returned; a value that does not
/// survive the round trip (a NaN score, a CDS without a phase, an attribute with
/// no values, a comment starting with `#`, …) is refused. Parse refusals carry
/// the line and column of the rendered output; a value that renders to valid but
/// different GFF3 is refused as `GFF_NOT_ROUNDTRIP` on the line where it diverges.
pub fn format_gff(gff: &Gff) -> Result<String, GffError> {
    let text = render(gff);
    let reparsed = parse(&text)?;
    if reparsed.version != gff.version {
        return Err(refuse(1, 0, "GFF_NOT_ROUNDTRIP"));
    }
    let shared = gff
        .lines
        .iter()
        .zip(&reparsed.lines)
        .position(|(a, b)| a != b);
    let differs = shared.or_else(|| {
        (gff.lines.len() != reparsed.lines.len()).then(|| gff.lines.len().min(reparsed.lines.len()))
    });
    match differs {
        Some(idx) => Err(refuse(idx + 2, 0, "GFF_NOT_ROUNDTRIP")),
        None => Ok(text),
    }
}

fn render(gff: &Gff) -> String {
    let mut out = format!("##gff-version {}\n", gff.version);
    for line in &gff.lines {
        match line {
            GffLine::Feature(record) => render_record(&mut out, record),
            GffLine::Directive(body) => {
                out.push_str("##");
                out.push_str(body);
            }
            GffLine::Resolve => out.push_str("###"),
            GffLine::Comment(body) => {
                out.push('#');
                out.push_str(body);
            }
        }
        out.push('\n');
    }
    out
}

fn render_attribute(attribute: &Attribute) -> String {
    format!("{}={}", attribute.tag, attribute.values.join(","))
}

fn render_record(out: &mut String, record: &GffRecord) {
    let attributes = if record.attributes.is_empty() {
        ".".to_owned()
    } else {
        record
            .attributes
            .iter()
            .map(render_attribute)
            .collect::<Vec<_>>()
            .join(";")
    };
    let columns = [
        record.seqid.clone(),
        record.source.clone(),
        record.feature_type.clone(),
        record.start.to_string(),
        record.end.to_string(),
        record
            .score
            .map_or_else(|| ".".to_owned(), |s| s.to_string()),
        record.strand.as_str().to_owned(),
        record.phase.map_or(".", Phase::as_str).to_owned(),
        attributes,
    ];
    out.push_str(&columns.join("\t"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const HEAD: &str = "##gff-version 3\n";

    fn refused(text: &str) -> (usize, usize, Rule) {
        match parse(text) {
            Err(GffError::Refused { line, column, rule }) => (line, column, rule),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn row_refused(row: &str) -> (usize, usize, Rule) {
        refused(&format!("{HEAD}{row}\n"))
    }

    fn gene(seqid: &str) -> GffRecord {
        GffRecord {
            seqid: seqid.to_owned(),
            source: ".".to_owned(),
            feature_type: "gene".to_owned(),
            start: 1,
            end: 10,
            score: None,
            strand: Strand::Plus,
            phase: None,
            attributes: Vec::new(),
        }
    }

    fn file(lines: Vec<GffLine>) -> Gff {
        Gff {
            version: "3".to_owned(),
            lines,
        }
    }

    fn format_refused(gff: &Gff) -> (usize, usize, Rule) {
        match format_gff(gff) {
            Err(GffError::Refused { line, column, rule }) => (line, column, rule),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn parses_a_full_file() {
        let text = "##gff-version 3.1.26\n\
             ##sequence-region ctg123 1 1497228\n\
             #a comment é\n\
             ctg123\t.\tgene\t1000\t9000\t.\t+\t.\tID=gene00001;Name=EDEN gene\n\
             ctg123\t.\tmRNA\t1050\t9000\t0.5\t+\t.\tID=mRNA1;Parent=gene00001;Note=a%3Bb\n\
             ctg123\tGenbank\tCDS\t1201\t1500\t-1.5e2\t-\t0\tID=cds1;Parent=mRNA1,mRNA2\n\
             ###\n\
             ctg124\t.\tregion\t5\t5\t.\t?\t2\t.\n";
        let gff = parse(text).expect("valid GFF3");
        assert_eq!(gff.version, "3.1.26");
        assert_eq!(gff.lines.len(), 7);
        assert_eq!(
            gff.lines[0],
            GffLine::Directive("sequence-region ctg123 1 1497228".to_owned())
        );
        assert_eq!(gff.lines[1], GffLine::Comment("a comment é".to_owned()));
        assert_eq!(gff.lines[5], GffLine::Resolve);
        let features: Vec<&GffRecord> = gff.features().collect();
        assert_eq!(features.len(), 4);
        let g = features[0];
        assert_eq!((&g.seqid[..], g.start, g.end), ("ctg123", 1000, 9000));
        assert_eq!(g.strand, Strand::Plus);
        assert_eq!(g.attributes[1].values, ["EDEN gene"]);
        assert_eq!(features[1].score, Some(0.5));
        assert_eq!(features[1].attributes[2].values, ["a%3Bb"]);
        let cds = features[2];
        assert_eq!(cds.score, Some(-150.0));
        assert_eq!((cds.strand, cds.phase), (Strand::Minus, Some(Phase::Zero)));
        assert_eq!(
            cds.attributes[1],
            Attribute {
                tag: "Parent".to_owned(),
                values: vec!["mRNA1".to_owned(), "mRNA2".to_owned()]
            }
        );
        let r = features[3];
        assert_eq!((r.strand, r.phase), (Strand::Unknown, Some(Phase::Two)));
        assert!(r.attributes.is_empty());
        assert_eq!(format_gff(&gff).map(|t| parse(&t)), Ok(Ok(gff)));
    }

    #[test]
    fn header_only_versions_and_missing_final_newline_parse() {
        for version in ["3", "3.1", "3.1.26"] {
            let gff = parse(&format!("##gff-version {version}\n")).expect("header only");
            assert_eq!(gff.version, version);
            assert!(gff.lines.is_empty());
        }
        let text = format!("{HEAD}c\t.\tgene\t1\t2\t.\t+\t.\t.");
        assert_eq!(parse(&text).expect("no final newline").lines.len(), 1);
        assert_eq!(parse(&format!("{HEAD}#\n")).expect("bare #").lines.len(), 1);
    }

    #[test]
    fn refuses_structural_problems_by_name() {
        let cases = [
            ("", (1, 0, "GFF_VERSION_MISSING")),
            ("\n", (1, 0, "GFF_EMPTY_LINE")),
            ("\u{feff}##gff-version 3\n", (1, 0, "GFF_BOM")),
            ("##gff-version 3\r\n", (1, 0, "GFF_CR")),
            ("##gff-version 2\n", (1, 0, "GFF_UNSUPPORTED_VERSION")),
            ("##gff-version 3.\n", (1, 0, "GFF_UNSUPPORTED_VERSION")),
            ("##gff-version 3.1.2.3\n", (1, 0, "GFF_UNSUPPORTED_VERSION")),
            ("##gff-version 3 \n", (1, 0, "GFF_UNSUPPORTED_VERSION")),
            ("##gff-version  3\n", (1, 0, "GFF_UNSUPPORTED_VERSION")),
            ("##gff-version\t3\n", (1, 0, "GFF_VERSION_MISSING")),
            ("##gff-version\n", (1, 0, "GFF_VERSION_MISSING")),
            ("#comment\n", (1, 0, "GFF_VERSION_MISSING")),
            (
                "c\t.\tgene\t1\t2\t.\t+\t.\t.\n",
                (1, 0, "GFF_VERSION_MISSING"),
            ),
            ("##gff-version 3\n\n", (2, 0, "GFF_EMPTY_LINE")),
            ("##gff-version 3\n#x\r\n", (2, 0, "GFF_CR")),
            ("##gff-version 3\n#\u{feff}\n", (2, 0, "GFF_BOM")),
            ("##gff-version 3\n#a\u{1}b\n", (2, 0, "GFF_FIELD_CONTROL")),
            (
                "##gff-version 3\n##gff-version 3\n",
                (2, 0, "GFF_DUPLICATE_VERSION"),
            ),
            (
                "##gff-version 3\n##FASTA\n",
                (2, 0, "GFF_FASTA_UNSUPPORTED"),
            ),
            ("##gff-version 3\n##\n", (2, 0, "GFF_INVALID_DIRECTIVE")),
            ("##gff-version 3\n## x\n", (2, 0, "GFF_INVALID_DIRECTIVE")),
            ("##gff-version 3\n####\n", (2, 0, "GFF_INVALID_DIRECTIVE")),
            ("##gff-version 3\n##a/b\n", (2, 0, "GFF_INVALID_DIRECTIVE")),
            ("##gff-version 3\n##a\u{7f}\n", (2, 0, "GFF_FIELD_CONTROL")),
        ];
        for (text, want) in cases {
            assert_eq!(refused(text), want, "input {text:?}");
        }
    }

    #[test]
    fn refuses_bad_sequence_regions_by_name() {
        for body in [
            "sequence-region",
            "sequence-region c 1",
            "sequence-region c 1 2 3",
            "sequence-region  1 2",
            "sequence-region c 0 2",
            "sequence-region c 5 2",
            "sequence-region c +1 2",
            "sequence-region c 1 x",
            "sequence-region é 1 2",
        ] {
            assert_eq!(
                refused(&format!("{HEAD}##{body}\n")),
                (2, 0, "GFF_INVALID_SEQUENCE_REGION"),
                "{body:?}"
            );
        }
        assert!(parse(&format!("{HEAD}##sequence-region c 7 7\n")).is_ok());
    }

    #[test]
    fn refuses_bad_columns_by_name() {
        let cases = [
            ("c\t.\tgene\t1\t2\t.\t+\t.", (2, 0, "GFF_COLUMN_COUNT")),
            (
                "c\t.\tgene\t1\t2\t.\t+\t.\t.\t.",
                (2, 0, "GFF_COLUMN_COUNT"),
            ),
            ("c", (2, 0, "GFF_COLUMN_COUNT")),
            ("\t.\tgene\t1\t2\t.\t+\t.\t.", (2, 1, "GFF_EMPTY_FIELD")),
            ("c\t\tgene\t1\t2\t.\t+\t.\t.", (2, 2, "GFF_EMPTY_FIELD")),
            (
                "c 1\t.\tgene\t1\t2\t.\t+\t.\t.",
                (2, 1, "GFF_FIELD_WHITESPACE"),
            ),
            (
                "c\u{1}\t.\tgene\t1\t2\t.\t+\t.\t.",
                (2, 1, "GFF_FIELD_CONTROL"),
            ),
            ("cé\t.\tgene\t1\t2\t.\t+\t.\t.", (2, 1, "GFF_NON_ASCII")),
            (">c\t.\tgene\t1\t2\t.\t+\t.\t.", (2, 1, "GFF_INVALID_SEQID")),
            ("c\t.\t.\t1\t2\t.\t+\t.\t.", (2, 3, "GFF_INVALID_TYPE")),
            ("c\t.\tgene\t0\t2\t.\t+\t.\t.", (2, 4, "GFF_INVALID_COORD")),
            ("c\t.\tgene\t+1\t2\t.\t+\t.\t.", (2, 4, "GFF_INVALID_COORD")),
            ("c\t.\tgene\t-1\t2\t.\t+\t.\t.", (2, 4, "GFF_INVALID_COORD")),
            (
                "c\t.\tgene\t1.5\t2\t.\t+\t.\t.",
                (2, 4, "GFF_INVALID_COORD"),
            ),
            (
                "c\t.\tgene\t1\t18446744073709551616\t.\t+\t.\t.",
                (2, 5, "GFF_INVALID_COORD"),
            ),
            (
                "c\t.\tgene\t9\t3\t.\t+\t.\t.",
                (2, 5, "GFF_END_BEFORE_START"),
            ),
            ("c\t.\tgene\t1\t2\tx\t+\t.\t.", (2, 6, "GFF_INVALID_SCORE")),
            (
                "c\t.\tgene\t1\t2\tnan\t+\t.\t.",
                (2, 6, "GFF_INVALID_SCORE"),
            ),
            (
                "c\t.\tgene\t1\t2\tinf\t+\t.\t.",
                (2, 6, "GFF_INVALID_SCORE"),
            ),
            (
                "c\t.\tgene\t1\t2\t1e999\t+\t.\t.",
                (2, 6, "GFF_INVALID_SCORE"),
            ),
            ("c\t.\tgene\t1\t2\t1e\t+\t.\t.", (2, 6, "GFF_INVALID_SCORE")),
            ("c\t.\tgene\t1\t2\t-\t+\t.\t.", (2, 6, "GFF_INVALID_SCORE")),
            (
                "c\t.\tgene\t1\t2\t0x1\t+\t.\t.",
                (2, 6, "GFF_INVALID_SCORE"),
            ),
            ("c\t.\tgene\t1\t2\t.\tx\t.\t.", (2, 7, "GFF_INVALID_STRAND")),
            (
                "c\t.\tgene\t1\t2\t.\t++\t.\t.",
                (2, 7, "GFF_INVALID_STRAND"),
            ),
            ("c\t.\tgene\t1\t2\t.\t+\t3\t.", (2, 8, "GFF_INVALID_PHASE")),
            ("c\t.\tgene\t1\t2\t.\t+\t00\t.", (2, 8, "GFF_INVALID_PHASE")),
            (
                "c\t.\tCDS\t1\t2\t.\t+\t.\t.",
                (2, 8, "GFF_CDS_PHASE_MISSING"),
            ),
        ];
        for (row, want) in cases {
            assert_eq!(row_refused(row), want, "row {row:?}");
        }
    }

    #[test]
    fn refuses_malformed_attributes_by_name() {
        let cases = [
            ("", "GFF_EMPTY_FIELD"),
            ("ID=a\u{1}", "GFF_FIELD_CONTROL"),
            ("ID", "GFF_INVALID_ATTRIBUTE"),
            ("ID=", "GFF_INVALID_ATTRIBUTE"),
            ("Note=", "GFF_INVALID_ATTRIBUTE"),
            ("=a", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a;", "GFF_INVALID_ATTRIBUTE"),
            ("ID=g1;Name=n;", "GFF_INVALID_ATTRIBUTE"),
            (";ID=a", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a;;Name=b", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a,", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a,,b", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a=b", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a&b", "GFF_INVALID_ATTRIBUTE"),
            ("I D=a", "GFF_INVALID_ATTRIBUTE"),
            ("I&D=a", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a%", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a%3", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a%zz", "GFF_INVALID_ATTRIBUTE"),
            ("I%D=a", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a\u{a0}b", "GFF_INVALID_ATTRIBUTE"),
            ("ID=a;ID=b", "GFF_DUPLICATE_ATTRIBUTE"),
            ("Parent=a;Parent=b", "GFF_DUPLICATE_ATTRIBUTE"),
        ];
        for (attrs, rule) in cases {
            let row = format!("c\t.\tgene\t1\t2\t.\t+\t.\t{attrs}");
            assert_eq!(row_refused(&row), (2, 9, rule), "attributes {attrs:?}");
        }
        let ok = parse(&format!(
            "{HEAD}c\t.\tgene\t1\t2\t.\t+\t.\tID=a;id=b;Note=x y é %2C\n"
        ));
        assert!(ok.is_ok(), "{ok:?}");
    }

    #[test]
    fn valid_edges_parse() {
        let row = |r: &str| parse(&format!("{HEAD}{r}\n"));
        assert!(row("c\t.\tgene\t5\t5\t.\t.\t.\t.").is_ok());
        assert!(row("c\t.\tCDS\t1\t3\t.\t+\t1\tID=x").is_ok());
        assert!(row("c\t.\tgene\t1\t18446744073709551615\t.\t+\t.\t.").is_ok());
        for score in ["0", "+1", "-0", ".5", "5.", "1E+3", "1e-10"] {
            assert!(
                row(&format!("c\t.\tgene\t1\t2\t{score}\t+\t.\t.")).is_ok(),
                "{score}"
            );
        }
        assert_eq!(
            row_refused("#c\t.\tgene\t1\t2\t.\t+\t.\t."),
            (2, 0, "GFF_FIELD_CONTROL"),
            "a commented-out feature line holds tabs"
        );
    }

    #[test]
    fn display_names_the_rule_line_and_column() {
        let e = refuse(3, 7, "GFF_INVALID_STRAND");
        assert_eq!(
            e.to_string(),
            "BIO_ERR_GFF_INVALID_STRAND: line 3, column 7 is not valid GFF3"
        );
        let boxed: Box<dyn std::error::Error> = Box::new(e);
        assert!(boxed.source().is_none());
    }

    #[test]
    fn format_is_deterministic_and_canonical() {
        let mut cds = gene("chr1");
        cds.feature_type = "CDS".to_owned();
        cds.phase = Some(Phase::One);
        cds.score = Some(-0.25);
        cds.strand = Strand::Minus;
        cds.attributes = vec![Attribute {
            tag: "Parent".to_owned(),
            values: vec!["t1".to_owned(), "t2".to_owned()],
        }];
        let gff = file(vec![
            GffLine::Directive("species x".to_owned()),
            GffLine::Comment(" note".to_owned()),
            GffLine::Feature(gene("chr1")),
            GffLine::Resolve,
            GffLine::Feature(cds),
        ]);
        let text = format_gff(&gff).expect("valid");
        assert_eq!(
            text,
            "##gff-version 3\n##species x\n# note\n\
             chr1\t.\tgene\t1\t10\t.\t+\t.\t.\n###\n\
             chr1\t.\tCDS\t1\t10\t-0.25\t-\t1\tParent=t1,t2\n"
        );
        assert_eq!(format_gff(&gff), Ok(text));
        let leading = parse(&format!("{HEAD}c\t.\tgene\t007\t8\t+2.50\t+\t.\t.\n"))
            .expect("non-canonical numbers");
        assert_eq!(
            format_gff(&leading).expect("canonical"),
            format!("{HEAD}c\t.\tgene\t7\t8\t2.5\t+\t.\t.\n")
        );
    }

    #[test]
    fn format_refuses_values_that_do_not_roundtrip() {
        let mut nan = gene("c");
        nan.score = Some(f64::NAN);
        assert_eq!(
            format_refused(&file(vec![GffLine::Feature(nan)])),
            (2, 6, "GFF_INVALID_SCORE")
        );
        let mut empty = gene("c");
        empty.attributes = vec![Attribute {
            tag: "ID".to_owned(),
            values: Vec::new(),
        }];
        assert_eq!(
            format_refused(&file(vec![
                GffLine::Comment("x".to_owned()),
                GffLine::Feature(empty)
            ])),
            (3, 9, "GFF_INVALID_ATTRIBUTE")
        );
        let mut cds = gene("c");
        cds.feature_type = "CDS".to_owned();
        assert_eq!(
            format_refused(&file(vec![GffLine::Feature(cds)])),
            (2, 8, "GFF_CDS_PHASE_MISSING")
        );
        let mut swapped = gene("c");
        swapped.start = 9;
        swapped.end = 3;
        assert_eq!(
            format_refused(&file(vec![GffLine::Feature(swapped)])),
            (2, 5, "GFF_END_BEFORE_START")
        );
        assert_eq!(
            format_refused(&file(vec![GffLine::Comment("#x".to_owned())])),
            (2, 0, "GFF_NOT_ROUNDTRIP")
        );
        assert_eq!(
            format_refused(&file(vec![
                GffLine::Resolve,
                GffLine::Directive("#".to_owned())
            ])),
            (3, 0, "GFF_NOT_ROUNDTRIP")
        );
        assert_eq!(
            format_refused(&file(vec![GffLine::Comment("a\nb".to_owned())])),
            (3, 0, "GFF_COLUMN_COUNT")
        );
        assert_eq!(
            format_refused(&file(vec![GffLine::Comment("a\n#b".to_owned())])),
            (2, 0, "GFF_NOT_ROUNDTRIP")
        );
        assert_eq!(
            format_refused(&file(vec![
                GffLine::Comment("a".to_owned()),
                GffLine::Comment("b\n#c".to_owned())
            ])),
            (3, 0, "GFF_NOT_ROUNDTRIP")
        );
        let mut bad_version = file(Vec::new());
        bad_version.version = "3\n".to_owned();
        assert_eq!(format_refused(&bad_version), (2, 0, "GFF_EMPTY_LINE"));
        bad_version.version = "3\n#x".to_owned();
        assert_eq!(format_refused(&bad_version), (1, 0, "GFF_NOT_ROUNDTRIP"));
        bad_version.version = "4".to_owned();
        assert_eq!(
            format_refused(&bad_version),
            (1, 0, "GFF_UNSUPPORTED_VERSION")
        );
    }

    fn dedup_tags(attributes: Vec<Attribute>) -> Vec<Attribute> {
        let mut seen = HashSet::new();
        attributes
            .into_iter()
            .filter(|a| seen.insert(a.tag.clone()))
            .collect()
    }

    fn arb_attribute() -> impl Strategy<Value = Attribute> {
        (
            "[A-Za-z][A-Za-z0-9_]{0,5}",
            proptest::collection::vec(
                "([A-Za-z0-9._:|-]|%[0-9A-Fa-f]{2})( ?[A-Za-z0-9._:|-]){0,5}",
                1..3,
            ),
        )
            .prop_map(|(tag, values)| Attribute { tag, values })
    }

    fn arb_record() -> impl Strategy<Value = GffRecord> {
        (
            "[A-Za-z0-9_.]{1,10}",
            "[A-Za-z0-9_.]{1,8}",
            prop_oneof!["[a-z_]{1,8}", Just("CDS".to_owned())],
            1u64..u64::MAX / 2,
            0u64..1000,
            prop::option::of((-1_000_000i32..1_000_000).prop_map(|s| f64::from(s) / 100.0)),
            prop_oneof![
                Just(Strand::Plus),
                Just(Strand::Minus),
                Just(Strand::Unstranded),
                Just(Strand::Unknown)
            ],
            prop::option::of(prop_oneof![
                Just(Phase::Zero),
                Just(Phase::One),
                Just(Phase::Two)
            ]),
            proptest::collection::vec(arb_attribute(), 0..4).prop_map(dedup_tags),
        )
            .prop_map(
                |(seqid, source, feature_type, start, len, score, strand, phase, attributes)| {
                    let phase = if feature_type == "CDS" {
                        phase.or(Some(Phase::Zero))
                    } else {
                        phase
                    };
                    GffRecord {
                        seqid,
                        source,
                        feature_type,
                        start,
                        end: start + len,
                        score,
                        strand,
                        phase,
                        attributes,
                    }
                },
            )
    }

    fn arb_line() -> impl Strategy<Value = GffLine> {
        prop_oneof![
            4 => arb_record().prop_map(GffLine::Feature),
            1 => "[a-z][a-z-]{0,8}( [ -~]{1,10})?".prop_map(GffLine::Directive),
            1 => "([ -\"$-~][ -~]{0,15})?".prop_map(GffLine::Comment),
            1 => Just(GffLine::Resolve),
        ]
    }

    fn arb_gff() -> impl Strategy<Value = Gff> {
        (
            prop_oneof![Just("3".to_owned()), "3\\.[0-9]{1,2}(\\.[0-9]{1,2})?"],
            proptest::collection::vec(arb_line(), 0..8),
        )
            .prop_map(|(version, lines)| Gff { version, lines })
    }

    proptest! {
        #[test]
        fn format_then_parse_is_identity(gff in arb_gff()) {
            let text = format_gff(&gff).expect("generated GFF3 is valid");
            prop_assert_eq!(parse(&text).expect("formatted GFF3 parses"), gff);
            prop_assert_eq!(format_gff(&parse(&text).expect("reparses")), Ok(text));
        }

        #[test]
        fn parse_never_panics(text in "(##gff-version 3\n)?[ -~\t\n\r]{0,200}") {
            if let Ok(gff) = parse(&text) {
                let out = format_gff(&gff).expect("parsed GFF3 formats");
                prop_assert_eq!(parse(&out).expect("formatted GFF3 parses"), gff);
            }
        }

        #[test]
        fn single_feature_rows_roundtrip(record in arb_record()) {
            let gff = file(vec![GffLine::Feature(record)]);
            let text = format_gff(&gff).expect("valid record");
            prop_assert_eq!(text.lines().count(), 2);
            prop_assert_eq!(parse(&text).expect("parses"), gff);
        }
    }

    #[test]
    fn every_gff3_row_of_the_refusal_table_has_an_executed_defect() {
        use crate::refusal_registry_tests::{parse_rows, REGISTRY};
        use std::collections::BTreeSet;

        let r = |s: &str| parse(&format!("{HEAD}{s}\n")).expect_err("row refused");
        let p = |s: &str| parse(s).expect_err("file refused");
        let rt = format_gff(&file(vec![GffLine::Comment("#x".to_owned())])).expect_err("rt");
        let executed: BTreeSet<String> = [
            ("GFF_END_BEFORE_START", r("c\t.\tg\t9\t3\t.\t+\t.\t.")),
            ("GFF_CDS_PHASE_MISSING", r("c\t.\tCDS\t1\t2\t.\t+\t.\t.")),
            ("GFF_INVALID_COORD", r("c\t.\tg\t0\t2\t.\t+\t.\t.")),
            ("GFF_INVALID_SEQUENCE_REGION", r("##sequence-region c 9 3")),
            ("GFF_DUPLICATE_VERSION", r("##gff-version 3")),
            ("GFF_VERSION_MISSING", p("c\t.\tg\t1\t2\t.\t+\t.\t.\n")),
            ("GFF_UNSUPPORTED_VERSION", p("##gff-version 2\n")),
            ("GFF_CR", p("##gff-version 3\r\n")),
            ("GFF_BOM", p("\u{feff}##gff-version 3\n")),
            ("GFF_EMPTY_LINE", r("")),
            ("GFF_FIELD_CONTROL", r("#\u{1}")),
            ("GFF_FIELD_WHITESPACE", r("c 1\t.\tg\t1\t2\t.\t+\t.\t.")),
            ("GFF_NON_ASCII", r("cé\t.\tg\t1\t2\t.\t+\t.\t.")),
            ("GFF_EMPTY_FIELD", r("\t.\tg\t1\t2\t.\t+\t.\t.")),
            ("GFF_COLUMN_COUNT", r("c\t.\tg\t1\t2\t.\t+\t.")),
            ("GFF_INVALID_DIRECTIVE", r("##")),
            ("GFF_FASTA_UNSUPPORTED", r("##FASTA")),
            ("GFF_INVALID_SEQID", r(">c\t.\tg\t1\t2\t.\t+\t.\t.")),
            ("GFF_INVALID_TYPE", r("c\t.\t.\t1\t2\t.\t+\t.\t.")),
            ("GFF_INVALID_SCORE", r("c\t.\tg\t1\t2\tx\t+\t.\t.")),
            ("GFF_INVALID_STRAND", r("c\t.\tg\t1\t2\t.\tx\t.\t.")),
            ("GFF_INVALID_PHASE", r("c\t.\tg\t1\t2\t.\t+\t3\t.")),
            ("GFF_INVALID_ATTRIBUTE", r("c\t.\tg\t1\t2\t.\t+\t.\tID=a;")),
            (
                "GFF_DUPLICATE_ATTRIBUTE",
                r("c\t.\tg\t1\t2\t.\t+\t.\tID=a;ID=b"),
            ),
            ("GFF_NOT_ROUNDTRIP", rt),
        ]
        .into_iter()
        .map(|(code, err)| {
            let msg = err.to_string();
            assert!(msg.starts_with(&format!("BIO_ERR_{code}: ")), "{msg}");
            code.to_owned()
        })
        .collect();
        let listed: BTreeSet<String> = parse_rows(REGISTRY)
            .expect("registry parses")
            .into_iter()
            .filter(|row| row.format == "gff3" && row.status == "implemented")
            .map(|row| row.code)
            .collect();
        assert_eq!(executed, listed, "GFF3 defects and GFF3 table rows");
    }
}
