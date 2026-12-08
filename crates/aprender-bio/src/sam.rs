//! Strict SAM v1.6 read and deterministic write (`BIO-SAM-001`).
//!
//! A SAM file is an optional header (`@HD`, `@SQ`, `@RG`, `@PG` and `@CO` lines)
//! followed by tab-delimited alignment lines of eleven mandatory columns plus any
//! number of `TAG:TYPE:VALUE` optional fields. Every grammar or semantic violation
//! is refused with its 1-based line, 1-based column (0 when the whole line is at
//! fault), and rule name (`BIO-STRICT-001`). Nothing is guessed: CR, BOM, empty
//! lines, blank fields, unknown header record types, a header line after the
//! first alignment, a missing `VN`/`SN`/`LN`/`ID`, duplicate tags, references not
//! declared by `@SQ`, misplaced clips, zero-length CIGAR operations, and SEQ that
//! disagrees with CIGAR or QUAL are all refused.
//!
//! Header values are printable ASCII, except `DS`, `@PG CL` and `@CO`, which may
//! hold UTF-8. Where the specification gives a list, pattern or range (`VN`, `SO`,
//! `GO`, `SS`, `SN`, `LN`, `AN`, `AH`, `TP`, `FO`, `PL`) it is enforced; `PL` may
//! be all lower-case, as the specification asks of readers. `DT`, `PI` and other
//! values are not interpreted. `@SQ` names and alternative names are distinct,
//! `@PG PP` chains name declared programs without looping, and a record's `RG` or
//! `PG` names a declared `ID` whenever the header has any.
//!
//! Integers are accepted with leading zeros (and TLEN or `i` values with a `+`)
//! and written canonically; everything else is kept exactly as written.
//!
//! Writing is strict and deterministic (`BIO-DET-001`): [`format_sam`] renders the
//! file and then re-parses its own output, so anything it returns parses back to
//! exactly the value it was given.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::str::FromStr;

type Rule = &'static str;

/// Longest CIGAR operation: BAM stores the length in 28 bits.
const MAX_CIGAR_OP_LEN: u32 = (1 << 28) - 1;

/// Longest QNAME, in bytes.
const MAX_QNAME_LEN: usize = 254;

/// The `@RG PL` values.
const PLATFORMS: [&str; 12] = [
    "CAPILLARY",
    "DNBSEQ",
    "ELEMENT",
    "HELICOS",
    "ILLUMINA",
    "IONTORRENT",
    "LS454",
    "ONT",
    "PACBIO",
    "SINGULAR",
    "SOLID",
    "ULTIMA",
];

/// One `TAG:VALUE` field of a header line, the value kept verbatim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderField {
    pub tag: String,
    pub value: String,
}

/// One header line, in file order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeaderLine {
    /// `@HD`: file-level metadata. Must be the first line when present.
    Hd(Vec<HeaderField>),
    /// `@SQ`: a reference sequence.
    Sq(Vec<HeaderField>),
    /// `@RG`: a read group.
    Rg(Vec<HeaderField>),
    /// `@PG`: a program.
    Pg(Vec<HeaderField>),
    /// `@CO`: a comment, stored without the leading `@CO\t`.
    Co(String),
}

impl HeaderLine {
    /// The record type code, `@HD` … `@CO`.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Hd(_) => "@HD",
            Self::Sq(_) => "@SQ",
            Self::Rg(_) => "@RG",
            Self::Pg(_) => "@PG",
            Self::Co(_) => "@CO",
        }
    }

    /// The `TAG:VALUE` fields; empty for `@CO`.
    #[must_use]
    pub fn fields(&self) -> &[HeaderField] {
        match self {
            Self::Hd(fields) | Self::Sq(fields) | Self::Rg(fields) | Self::Pg(fields) => fields,
            Self::Co(_) => &[],
        }
    }

    /// The value of `tag`, if the line carries it.
    #[must_use]
    pub fn get(&self, tag: &str) -> Option<&str> {
        self.fields()
            .iter()
            .find(|field| field.tag == tag)
            .map(|field| field.value.as_str())
    }
}

/// One CIGAR operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CigarKind {
    /// `M`: alignment match (sequence match or mismatch).
    Match,
    /// `I`: insertion to the reference.
    Insertion,
    /// `D`: deletion from the reference.
    Deletion,
    /// `N`: skipped region of the reference.
    Skip,
    /// `S`: soft clip (bases present in SEQ).
    SoftClip,
    /// `H`: hard clip (bases absent from SEQ).
    HardClip,
    /// `P`: padding.
    Padding,
    /// `=`: sequence match.
    SeqMatch,
    /// `X`: sequence mismatch.
    SeqMismatch,
}

impl CigarKind {
    #[must_use]
    pub fn as_char(self) -> char {
        match self {
            Self::Match => 'M',
            Self::Insertion => 'I',
            Self::Deletion => 'D',
            Self::Skip => 'N',
            Self::SoftClip => 'S',
            Self::HardClip => 'H',
            Self::Padding => 'P',
            Self::SeqMatch => '=',
            Self::SeqMismatch => 'X',
        }
    }

    fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            b'M' => Some(Self::Match),
            b'I' => Some(Self::Insertion),
            b'D' => Some(Self::Deletion),
            b'N' => Some(Self::Skip),
            b'S' => Some(Self::SoftClip),
            b'H' => Some(Self::HardClip),
            b'P' => Some(Self::Padding),
            b'=' => Some(Self::SeqMatch),
            b'X' => Some(Self::SeqMismatch),
            _ => None,
        }
    }

    /// Whether the operation consumes bases of SEQ (`M`, `I`, `S`, `=`, `X`).
    #[must_use]
    pub fn consumes_query(self) -> bool {
        matches!(
            self,
            Self::Match | Self::Insertion | Self::SoftClip | Self::SeqMatch | Self::SeqMismatch
        )
    }
}

/// One CIGAR operation: a length in `1..2^28` and a kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CigarOp {
    pub len: u32,
    pub kind: CigarKind,
}

/// Column 7, RNEXT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Next {
    /// `*`: unavailable.
    Unavailable,
    /// `=`: the same reference as RNAME.
    Same,
    /// A reference name.
    Name(String),
}

/// A `B` array, typed by its subtype letter.
#[derive(Debug, Clone, PartialEq)]
pub enum TagArray {
    /// `c`
    Int8(Vec<i8>),
    /// `C`
    UInt8(Vec<u8>),
    /// `s`
    Int16(Vec<i16>),
    /// `S`
    UInt16(Vec<u16>),
    /// `i`
    Int32(Vec<i32>),
    /// `I`
    UInt32(Vec<u32>),
    /// `f`
    Float(Vec<f32>),
}

/// The value of an optional field, typed by its TYPE letter.
#[derive(Debug, Clone, PartialEq)]
pub enum TagValue {
    /// `A`: one printable character.
    Char(char),
    /// `i`: an integer in `[-2^31, 2^32)`.
    Int(i64),
    /// `f`: a finite single-precision float.
    Float(f32),
    /// `Z`: printable text, spaces included.
    String(String),
    /// `H`: an even number of upper-case hex digits.
    Hex(String),
    /// `B`: a typed numeric array.
    Array(TagArray),
}

impl TagValue {
    /// The TYPE letter.
    #[must_use]
    pub fn type_char(&self) -> char {
        match self {
            Self::Char(_) => 'A',
            Self::Int(_) => 'i',
            Self::Float(_) => 'f',
            Self::String(_) => 'Z',
            Self::Hex(_) => 'H',
            Self::Array(_) => 'B',
        }
    }
}

/// One `TAG:TYPE:VALUE` optional field.
#[derive(Debug, Clone, PartialEq)]
pub struct OptionalField {
    pub tag: String,
    pub value: TagValue,
}

/// One alignment line. `pos` and `pnext` are 1-based; 0 means unavailable.
#[derive(Debug, Clone, PartialEq)]
pub struct SamRecord {
    /// `None` for `*`.
    pub qname: Option<String>,
    pub flag: u16,
    /// `None` for `*`.
    pub rname: Option<String>,
    pub pos: u32,
    pub mapq: u8,
    /// Empty for `*`.
    pub cigar: Vec<CigarOp>,
    pub rnext: Next,
    pub pnext: u32,
    pub tlen: i32,
    /// `None` for `*`.
    pub seq: Option<String>,
    /// Phred+33 qualities; `None` for `*`.
    pub qual: Option<String>,
    pub tags: Vec<OptionalField>,
}

/// A parsed SAM file.
#[derive(Debug, Clone, PartialEq)]
pub struct Sam {
    pub header: Vec<HeaderLine>,
    pub records: Vec<SamRecord>,
}

impl Sam {
    /// The `SN` of every `@SQ` line, in file order.
    pub fn reference_names(&self) -> impl Iterator<Item = &str> {
        self.header
            .iter()
            .filter(|line| matches!(line, HeaderLine::Sq(_)))
            .filter_map(|line| line.get("SN"))
    }
}

/// Refusal raised by strict SAM parsing or formatting (`BIO-STRICT-001`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SamError {
    Refused {
        /// 1-based line number (in the output, for [`format_sam`]).
        line: usize,
        /// 1-based tab-delimited column, or 0 when the whole line is at fault.
        column: usize,
        /// Grammar or semantic rule name (without the `BIO_ERR_` prefix).
        rule: Rule,
    },
}

impl fmt::Display for SamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused { line, column, rule } => write!(
                f,
                "BIO_ERR_{rule}: line {line}, column {column} is not valid SAM"
            ),
        }
    }
}

impl std::error::Error for SamError {}

fn refuse(line: usize, column: usize, rule: Rule) -> SamError {
    SamError::Refused { line, column, rule }
}

fn at(line: usize, column: usize) -> impl Fn(Rule) -> SamError {
    move |rule| refuse(line, column, rule)
}

/// Header facts that later lines are checked against.
#[derive(Default)]
struct HeaderState {
    lines: usize,
    references: HashSet<String>,
    /// `@SQ AN` names: distinct from every `SN`, never usable in a record.
    alternates: HashSet<String>,
    read_groups: HashSet<String>,
    programs: HashSet<String>,
    /// `@PG PP` links in file order; they may point forwards.
    links: Vec<ProgramLink>,
}

/// One `@PG` line that names a previous program.
struct ProgramLink {
    line: usize,
    column: usize,
    id: String,
    previous: String,
}

impl HeaderState {
    fn admit(&mut self, line: usize, header: &HeaderLine) -> Result<(), SamError> {
        let (set, tag, rule) = match header {
            HeaderLine::Hd(_) if self.lines > 0 => return Err(refuse(line, 0, "SAM_HD_NOT_FIRST")),
            HeaderLine::Sq(_) => (&mut self.references, "SN", "SAM_DUPLICATE_REFERENCE"),
            HeaderLine::Rg(_) => (&mut self.read_groups, "ID", "SAM_DUPLICATE_READ_GROUP"),
            HeaderLine::Pg(_) => (&mut self.programs, "ID", "SAM_DUPLICATE_PROGRAM"),
            HeaderLine::Hd(_) | HeaderLine::Co(_) => {
                self.lines += 1;
                return Ok(());
            }
        };
        let duplicate =
            find_field(header.fields(), tag).filter(|(_, value)| !set.insert((*value).to_owned()));
        if let Some((column, _)) = duplicate {
            return Err(refuse(line, column, rule));
        }
        match header {
            HeaderLine::Sq(_) => self.admit_alternates(line, header)?,
            HeaderLine::Pg(_) => self.admit_link(line, header),
            _ => {}
        }
        self.lines += 1;
        Ok(())
    }

    fn admit_alternates(&mut self, line: usize, header: &HeaderLine) -> Result<(), SamError> {
        let duplicate = |column| refuse(line, column, "SAM_DUPLICATE_REFERENCE");
        let taken =
            find_field(header.fields(), "SN").filter(|(_, name)| self.alternates.contains(*name));
        if let Some((column, _)) = taken {
            return Err(duplicate(column));
        }
        if let Some((column, names)) = find_field(header.fields(), "AN") {
            for name in names.split(',') {
                if self.references.contains(name) || !self.alternates.insert(name.to_owned()) {
                    return Err(duplicate(column));
                }
            }
        }
        Ok(())
    }

    fn admit_link(&mut self, line: usize, header: &HeaderLine) {
        if let (Some(id), Some((column, previous))) =
            (header.get("ID"), find_field(header.fields(), "PP"))
        {
            self.links.push(ProgramLink {
                line,
                column,
                id: id.to_owned(),
                previous: previous.to_owned(),
            });
        }
    }

    /// Run once the header is complete: every `PP` is declared and no chain loops.
    fn check_program_chains(&self) -> Result<(), SamError> {
        let mut next = HashMap::new();
        for link in &self.links {
            if !self.programs.contains(&link.previous) {
                return Err(refuse(
                    link.line,
                    link.column,
                    "SAM_UNKNOWN_PREVIOUS_PROGRAM",
                ));
            }
            next.insert(link.id.as_str(), link.previous.as_str());
        }
        let mut ended = HashSet::new();
        for link in &self.links {
            let mut path = HashSet::new();
            let mut id = link.id.as_str();
            while let Some(&previous) = next.get(id).filter(|_| !ended.contains(id)) {
                if !path.insert(id) {
                    return Err(refuse(link.line, link.column, "SAM_PROGRAM_CHAIN_LOOP"));
                }
                id = previous;
            }
            ended.extend(path);
        }
        Ok(())
    }
}

/// Parses strict SAM text. An empty text is an empty file.
///
/// Lines are split on `\n` by hand so a `\r` is never stripped silently.
pub fn parse(text: &str) -> Result<Sam, SamError> {
    let mut sam = Sam {
        header: Vec::new(),
        records: Vec::new(),
    };
    if text.is_empty() {
        return Ok(sam);
    }
    let mut state = HeaderState::default();
    for (idx, raw) in split_lines(text).into_iter().enumerate() {
        let line = idx + 1;
        check_line(line, raw)?;
        if raw.starts_with('@') {
            if !sam.records.is_empty() {
                return Err(refuse(line, 0, "SAM_HEADER_AFTER_ALIGNMENT"));
            }
            let header = parse_header_line(line, raw)?;
            state.admit(line, &header)?;
            sam.header.push(header);
        } else {
            if sam.records.is_empty() {
                state.check_program_chains()?;
            }
            sam.records.push(parse_record(line, raw, &state)?);
        }
    }
    if sam.records.is_empty() {
        state.check_program_chains()?;
    }
    Ok(sam)
}

fn split_lines(text: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        lines.pop();
    }
    lines
}

/// Whole-line refusals shared by every line kind.
fn check_line(line: usize, raw: &str) -> Result<(), SamError> {
    if raw.contains('\r') {
        return Err(refuse(line, 0, "SAM_CR"));
    }
    if raw.contains('\u{feff}') {
        return Err(refuse(line, 0, "SAM_BOM"));
    }
    if raw.is_empty() {
        return Err(refuse(line, 0, "SAM_EMPTY_LINE"));
    }
    Ok(())
}

/// ASCII digits only: `str::parse` would also accept a leading `+`.
fn all_digits(field: &str) -> bool {
    !field.is_empty() && field.bytes().all(|b| b.is_ascii_digit())
}

fn printable(byte: u8) -> bool {
    (b'!'..=b'~').contains(&byte)
}

/// `[0-9A-Za-z!#$%&*+./:;=?@^_|~-]`: a character allowed in a reference name.
fn is_reference_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"!#$%&*+./:;=?@^_|~-".contains(&byte)
}

/// A reference name; it may not start with `*` or `=`.
fn is_reference_name(name: &str) -> bool {
    name.bytes().next().is_some_and(|b| b != b'*' && b != b'=')
        && name.bytes().all(is_reference_char)
}

fn find_field<'a>(fields: &'a [HeaderField], tag: &str) -> Option<(usize, &'a str)> {
    fields
        .iter()
        .position(|field| field.tag == tag)
        .map(|idx| (idx + 2, fields[idx].value.as_str()))
}

fn parse_header_line(line: usize, raw: &str) -> Result<HeaderLine, SamError> {
    if let Some(text) = raw.strip_prefix("@CO\t") {
        if text.chars().any(|c| c != '\t' && c.is_control()) {
            return Err(refuse(line, 0, "SAM_FIELD_CONTROL"));
        }
        return Ok(HeaderLine::Co(text.to_owned()));
    }
    let columns: Vec<&str> = raw.split('\t').collect();
    let make: fn(Vec<HeaderField>) -> HeaderLine = match columns[0] {
        "@HD" => HeaderLine::Hd,
        "@SQ" => HeaderLine::Sq,
        "@RG" => HeaderLine::Rg,
        "@PG" => HeaderLine::Pg,
        "@CO" => return Err(refuse(line, 0, "SAM_INVALID_HEADER_LINE")),
        _ => return Err(refuse(line, 1, "SAM_INVALID_HEADER_TYPE")),
    };
    let mut seen = HashSet::new();
    let mut fields = Vec::with_capacity(columns.len() - 1);
    for (idx, column) in columns.iter().enumerate().skip(1) {
        let field = parse_header_field(columns[0], column).map_err(at(line, idx + 1))?;
        if !seen.insert(field.tag.clone()) {
            return Err(refuse(line, idx + 1, "SAM_DUPLICATE_HEADER_TAG"));
        }
        fields.push(field);
    }
    let header = make(fields);
    check_header(line, &header)?;
    Ok(header)
}

/// `[A-Za-z][A-Za-z0-9]:[ -~]+`; `DS` and `@PG CL` may hold any UTF-8 that is not
/// a control character.
fn parse_header_field(code: &str, field: &str) -> Result<HeaderField, Rule> {
    if field.is_empty() {
        return Err("SAM_EMPTY_FIELD");
    }
    let bytes = field.as_bytes();
    let ok = bytes.len() >= 4
        && bytes[0].is_ascii_alphabetic()
        && bytes[1].is_ascii_alphanumeric()
        && bytes[2] == b':';
    if !ok {
        return Err("SAM_INVALID_HEADER_FIELD");
    }
    let (tag, value) = (&field[..2], &field[3..]);
    let utf8 = matches!((code, tag), ("@SQ" | "@RG" | "@PG", "DS") | ("@PG", "CL"));
    let value_ok = if utf8 {
        !value.chars().any(char::is_control)
    } else {
        value.bytes().all(|b| b == b' ' || printable(b))
    };
    if !value_ok {
        return Err("SAM_INVALID_HEADER_FIELD");
    }
    Ok(HeaderField {
        tag: tag.to_owned(),
        value: value.to_owned(),
    })
}

fn require<'a>(
    line: usize,
    header: &'a HeaderLine,
    tag: &str,
) -> Result<(usize, &'a str), SamError> {
    find_field(header.fields(), tag).ok_or_else(|| refuse(line, 0, "SAM_MISSING_HEADER_TAG"))
}

/// Refuses `tag`, when the line carries it, unless `valid` accepts its value.
fn check_value(
    line: usize,
    header: &HeaderLine,
    tag: &str,
    rule: Rule,
    valid: impl Fn(&str) -> bool,
) -> Result<(), SamError> {
    match find_field(header.fields(), tag) {
        Some((column, value)) if !valid(value) => Err(refuse(line, column, rule)),
        _ => Ok(()),
    }
}

/// Required tags and the values the specification constrains.
fn check_header(line: usize, header: &HeaderLine) -> Result<(), SamError> {
    match header {
        HeaderLine::Hd(_) => check_hd(line, header),
        HeaderLine::Sq(_) => {
            let (column, name) = require(line, header, "SN")?;
            if !is_reference_name(name) {
                return Err(refuse(line, column, "SAM_INVALID_REFERENCE_NAME"));
            }
            let (column, length) = require(line, header, "LN")?;
            match parse_number::<i32>(length, "SAM_INVALID_REFERENCE_LENGTH") {
                Ok(value) if value >= 1 => check_sq_optional(line, header),
                _ => Err(refuse(line, column, "SAM_INVALID_REFERENCE_LENGTH")),
            }
        }
        HeaderLine::Rg(_) => {
            require(line, header, "ID")?;
            check_value(line, header, "PL", "SAM_INVALID_PLATFORM", is_platform)?;
            check_value(line, header, "FO", "SAM_INVALID_FLOW_ORDER", is_flow_order)
        }
        HeaderLine::Pg(_) => require(line, header, "ID").map(|_| ()),
        HeaderLine::Co(_) => Ok(()),
    }
}

/// `TP`, `AN` and `AH` of an `@SQ` line.
fn check_sq_optional(line: usize, header: &HeaderLine) -> Result<(), SamError> {
    check_value(line, header, "TP", "SAM_INVALID_TOPOLOGY", |v| {
        v == "linear" || v == "circular"
    })?;
    check_value(line, header, "AN", "SAM_INVALID_ALTERNATE_NAME", |v| {
        v.split(',').all(is_reference_name)
    })?;
    // `chr:start-end` is itself spelled with reference-name characters.
    check_value(line, header, "AH", "SAM_INVALID_ALTERNATE_LOCUS", |v| {
        v == "*" || is_reference_name(v)
    })
}

/// A listed platform, upper-case or all lower-case.
fn is_platform(value: &str) -> bool {
    PLATFORMS
        .iter()
        .any(|&name| value == name || value == name.to_ascii_lowercase())
}

/// `\*|[ACMGRSVTWYHKDBN]+`.
fn is_flow_order(value: &str) -> bool {
    value == "*" || value.bytes().all(|b| b"ACMGRSVTWYHKDBN".contains(&b))
}

/// `@HD SS`, SAMv1.tex at samtools/hts-specs commit
/// `510c107ba89aa13113818c9e4fa3071283cb7f7b`:
///
/// > Regular expression: `(coordinate|queryname|unsorted)(:[A-Za-z0-9_-]+)+`
///
/// `unknown` is a valid `SO` value but is not an `SS` sort order, although the
/// same row says the sort order repeats `SO`. The row also says: "If the
/// primary sort is not one of the predefined primary sort orders, then
/// unsorted should be used".
fn is_sub_sort(value: &str) -> bool {
    value.split_once(':').is_some_and(|(order, terms)| {
        matches!(order, "coordinate" | "queryname" | "unsorted")
            && terms.split(':').all(|term| {
                !term.is_empty()
                    && term
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            })
    })
}

/// `VN` is `digits.digits`; `SO`, `GO` and `SS`, when present, are constrained.
fn check_hd(line: usize, header: &HeaderLine) -> Result<(), SamError> {
    let (column, version) = require(line, header, "VN")?;
    let version_ok = version
        .split_once('.')
        .is_some_and(|(major, minor)| all_digits(major) && all_digits(minor));
    if !version_ok {
        return Err(refuse(line, column, "SAM_INVALID_HD_VERSION"));
    }
    check_value(line, header, "SO", "SAM_INVALID_SORT_ORDER", |v| {
        matches!(v, "unknown" | "unsorted" | "queryname" | "coordinate")
    })?;
    check_value(line, header, "GO", "SAM_INVALID_GROUP_ORDER", |v| {
        matches!(v, "none" | "query" | "reference")
    })?;
    check_value(line, header, "SS", "SAM_INVALID_SUB_SORT", is_sub_sort)
}

/// `RG` and `PG` name a declared `ID` whenever the header declares any.
fn check_record_ids(
    line: usize,
    tags: &[OptionalField],
    state: &HeaderState,
) -> Result<(), SamError> {
    for (idx, field) in tags.iter().enumerate() {
        let (declared, rule) = match field.tag.as_str() {
            "RG" => (&state.read_groups, "SAM_UNKNOWN_READ_GROUP"),
            "PG" => (&state.programs, "SAM_UNKNOWN_PROGRAM"),
            _ => continue,
        };
        let known = matches!(&field.value, TagValue::String(id) if declared.contains(id));
        if !declared.is_empty() && !known {
            return Err(refuse(line, idx + 12, rule));
        }
    }
    Ok(())
}

fn parse_record(line: usize, raw: &str, state: &HeaderState) -> Result<SamRecord, SamError> {
    let references = &state.references;
    let fields: Vec<&str> = raw.split('\t').collect();
    if fields.len() < 11 {
        return Err(refuse(line, 0, "SAM_COLUMN_COUNT"));
    }
    if let Some(idx) = fields.iter().position(|field| field.is_empty()) {
        return Err(refuse(line, idx + 1, "SAM_EMPTY_FIELD"));
    }
    let qname = parse_qname(fields[0]).map_err(at(line, 1))?;
    let flag = parse_number(fields[1], "SAM_INVALID_FLAG").map_err(at(line, 2))?;
    let rname = parse_rname(fields[2], references).map_err(at(line, 3))?;
    let pos = parse_position(fields[3], "SAM_INVALID_POS").map_err(at(line, 4))?;
    let mapq = parse_number(fields[4], "SAM_INVALID_MAPQ").map_err(at(line, 5))?;
    let cigar = parse_cigar(fields[5]).map_err(at(line, 6))?;
    let rnext = parse_rnext(fields[6], references).map_err(at(line, 7))?;
    let pnext = parse_position(fields[7], "SAM_INVALID_PNEXT").map_err(at(line, 8))?;
    let tlen = parse_tlen(fields[8]).map_err(at(line, 9))?;
    let seq = parse_seq(fields[9], &cigar).map_err(at(line, 10))?;
    let qual = parse_qual(fields[10], seq.as_deref()).map_err(at(line, 11))?;
    let tags = parse_tags(line, &fields[11..])?;
    check_record_ids(line, &tags, state)?;
    Ok(SamRecord {
        qname,
        flag,
        rname,
        pos,
        mapq,
        cigar,
        rnext,
        pnext,
        tlen,
        seq,
        qual,
        tags,
    })
}

/// Unsigned decimal digits that fit `T`.
fn parse_number<T: FromStr>(field: &str, rule: Rule) -> Result<T, Rule> {
    if !all_digits(field) {
        return Err(rule);
    }
    field.parse().map_err(|_| rule)
}

/// `[-+]?[0-9]+` that fits an `i64`.
fn parse_signed(field: &str) -> Option<i64> {
    let unsigned = field.strip_prefix(['+', '-']).unwrap_or(field);
    if !all_digits(unsigned) {
        return None;
    }
    field.parse().ok()
}

/// A coordinate in `[0, 2^31)`.
fn parse_position(field: &str, rule: Rule) -> Result<u32, Rule> {
    let value: i32 = parse_number(field, rule)?;
    u32::try_from(value).map_err(|_| rule)
}

/// TLEN in `[-2^31 + 1, 2^31)`.
fn parse_tlen(field: &str) -> Result<i32, Rule> {
    parse_signed(field)
        .and_then(|value| i32::try_from(value).ok())
        .filter(|&value| value != i32::MIN)
        .ok_or("SAM_INVALID_TLEN")
}

/// `*` or `[!-?A-~]{1,254}`.
fn parse_qname(field: &str) -> Result<Option<String>, Rule> {
    if field == "*" {
        return Ok(None);
    }
    let ok = field.len() <= MAX_QNAME_LEN && field.bytes().all(|b| printable(b) && b != b'@');
    if !ok {
        return Err("SAM_INVALID_QNAME");
    }
    Ok(Some(field.to_owned()))
}

fn check_reference(name: &str, references: &HashSet<String>) -> Result<(), Rule> {
    if references.is_empty() || references.contains(name) {
        Ok(())
    } else {
        Err("SAM_UNKNOWN_REFERENCE")
    }
}

fn parse_rname(field: &str, references: &HashSet<String>) -> Result<Option<String>, Rule> {
    if field == "*" {
        return Ok(None);
    }
    if !is_reference_name(field) {
        return Err("SAM_INVALID_RNAME");
    }
    check_reference(field, references)?;
    Ok(Some(field.to_owned()))
}

fn parse_rnext(field: &str, references: &HashSet<String>) -> Result<Next, Rule> {
    match field {
        "*" => Ok(Next::Unavailable),
        "=" => Ok(Next::Same),
        _ if !is_reference_name(field) => Err("SAM_INVALID_RNEXT"),
        _ => {
            check_reference(field, references)?;
            Ok(Next::Name(field.to_owned()))
        }
    }
}

/// `*` or `([0-9]+[MIDNSHP=X])+`, each length in `1..2^28`, clips at the ends.
fn parse_cigar(field: &str) -> Result<Vec<CigarOp>, Rule> {
    if field == "*" {
        return Ok(Vec::new());
    }
    let mut ops = Vec::new();
    let mut start = 0;
    for (idx, byte) in field.bytes().enumerate() {
        if byte.is_ascii_digit() {
            continue;
        }
        let kind = CigarKind::from_byte(byte).ok_or("SAM_INVALID_CIGAR")?;
        let len: u32 = parse_number(&field[start..idx], "SAM_INVALID_CIGAR")?;
        if !(1..=MAX_CIGAR_OP_LEN).contains(&len) {
            return Err("SAM_INVALID_CIGAR");
        }
        ops.push(CigarOp { len, kind });
        start = idx + 1;
    }
    if start != field.len() {
        return Err("SAM_INVALID_CIGAR");
    }
    check_clips(&ops)?;
    Ok(ops)
}

/// `H` only first or last; `S` only with nothing but `H` between it and an end.
fn check_clips(ops: &[CigarOp]) -> Result<(), Rule> {
    let hard = |op: &CigarOp| op.kind == CigarKind::HardClip;
    let last = ops.len() - 1;
    for (idx, op) in ops.iter().enumerate() {
        let ok = match op.kind {
            CigarKind::HardClip => idx == 0 || idx == last,
            CigarKind::SoftClip => ops[..idx].iter().all(hard) || ops[idx + 1..].iter().all(hard),
            _ => true,
        };
        if !ok {
            return Err("SAM_INVALID_CLIP");
        }
    }
    Ok(())
}

/// Bases of SEQ the CIGAR accounts for.
fn query_length(cigar: &[CigarOp]) -> u64 {
    cigar
        .iter()
        .filter(|op| op.kind.consumes_query())
        .map(|op| u64::from(op.len))
        .sum()
}

/// `*` or `[A-Za-z=.]+`, as long as the CIGAR's query when there is one.
fn parse_seq(field: &str, cigar: &[CigarOp]) -> Result<Option<String>, Rule> {
    if field == "*" {
        return Ok(None);
    }
    if !field
        .bytes()
        .all(|b| b.is_ascii_alphabetic() || b == b'=' || b == b'.')
    {
        return Err("SAM_INVALID_SEQ");
    }
    if !cigar.is_empty() && u64::try_from(field.len()).ok() != Some(query_length(cigar)) {
        return Err("SAM_CIGAR_SEQ_LENGTH");
    }
    Ok(Some(field.to_owned()))
}

/// `*` or `[!-~]+`, as long as SEQ (which must then be present).
fn parse_qual(field: &str, seq: Option<&str>) -> Result<Option<String>, Rule> {
    if field == "*" {
        return Ok(None);
    }
    if !field.bytes().all(printable) {
        return Err("SAM_INVALID_QUAL");
    }
    match seq {
        None => Err("SAM_QUAL_WITHOUT_SEQ"),
        Some(seq) if seq.len() != field.len() => Err("SAM_SEQ_QUAL_LENGTH"),
        Some(_) => Ok(Some(field.to_owned())),
    }
}

fn parse_tags(line: usize, fields: &[&str]) -> Result<Vec<OptionalField>, SamError> {
    let mut seen = HashSet::new();
    let mut tags = Vec::with_capacity(fields.len());
    for (idx, field) in fields.iter().enumerate() {
        let column = idx + 12;
        let tag = parse_tag(field).map_err(at(line, column))?;
        if !seen.insert(tag.tag.clone()) {
            return Err(refuse(line, column, "SAM_DUPLICATE_TAG"));
        }
        tags.push(tag);
    }
    Ok(tags)
}

/// `[A-Za-z][A-Za-z0-9]:[AifZHB]:VALUE`.
fn parse_tag(field: &str) -> Result<OptionalField, Rule> {
    let bytes = field.as_bytes();
    let shape_ok = bytes.len() >= 5
        && bytes[0].is_ascii_alphabetic()
        && bytes[1].is_ascii_alphanumeric()
        && bytes[2] == b':'
        && bytes[4] == b':';
    if !shape_ok {
        return Err("SAM_INVALID_TAG");
    }
    let value = &field[5..];
    let parsed = match bytes[3] {
        b'A' => parse_char(value),
        b'i' => parse_signed(value)
            .filter(|v| (-(1_i64 << 31)..1_i64 << 32).contains(v))
            .map(TagValue::Int),
        b'f' => parse_float(value).map(TagValue::Float),
        b'Z' => value
            .bytes()
            .all(|b| b == b' ' || printable(b))
            .then(|| TagValue::String(value.to_owned())),
        b'H' => is_hex(value).then(|| TagValue::Hex(value.to_owned())),
        b'B' => parse_array(value).map(TagValue::Array),
        _ => return Err("SAM_INVALID_TAG_TYPE"),
    };
    let value = parsed.ok_or("SAM_INVALID_TAG_VALUE")?;
    Ok(OptionalField {
        tag: field[..2].to_owned(),
        value,
    })
}

/// `[!-~]`.
fn parse_char(value: &str) -> Option<TagValue> {
    match value.as_bytes() {
        [byte] if printable(*byte) => Some(TagValue::Char(char::from(*byte))),
        _ => None,
    }
}

/// `([0-9A-F][0-9A-F])*`.
fn is_hex(value: &str) -> bool {
    value.len().is_multiple_of(2)
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(&b))
}

/// `[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?`, finite as an `f32`.
fn parse_float(field: &str) -> Option<f32> {
    let unsigned = field.strip_prefix(['+', '-']).unwrap_or(field);
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((m, e)) => (m, Some(e)),
        None => (unsigned, None),
    };
    let mantissa_ok = match mantissa.split_once('.') {
        Some((int, frac)) => int.bytes().all(|b| b.is_ascii_digit()) && all_digits(frac),
        None => all_digits(mantissa),
    };
    let exponent_ok = exponent.is_none_or(|e| all_digits(e.strip_prefix(['+', '-']).unwrap_or(e)));
    if !(mantissa_ok && exponent_ok) {
        return None;
    }
    field.parse::<f32>().ok().filter(|v| v.is_finite())
}

fn parse_ints<T: TryFrom<i64>>(items: &[&str]) -> Option<Vec<T>> {
    items
        .iter()
        .map(|item| parse_signed(item).and_then(|v| T::try_from(v).ok()))
        .collect()
}

/// `[cCsSiIf](,NUMBER)*`.
fn parse_array(value: &str) -> Option<TagArray> {
    let mut parts = value.split(',');
    let subtype = parts.next()?;
    let items: Vec<&str> = parts.collect();
    match subtype {
        "c" => parse_ints(&items).map(TagArray::Int8),
        "C" => parse_ints(&items).map(TagArray::UInt8),
        "s" => parse_ints(&items).map(TagArray::Int16),
        "S" => parse_ints(&items).map(TagArray::UInt16),
        "i" => parse_ints(&items).map(TagArray::Int32),
        "I" => parse_ints(&items).map(TagArray::UInt32),
        "f" => items
            .iter()
            .map(|item| parse_float(item))
            .collect::<Option<Vec<f32>>>()
            .map(TagArray::Float),
        _ => None,
    }
}

/// Formats a SAM file deterministically.
///
/// The rendered text is re-parsed before it is returned; a value that does not
/// survive the round trip (a QUAL without SEQ, a NaN float, an `@HD` that is not
/// first, a `Z` string holding a tab, …) is refused. Parse refusals carry the line
/// and column of the rendered output; a value that renders to valid but different
/// SAM is refused as `SAM_NOT_ROUNDTRIP` on the line where it diverges.
pub fn format_sam(sam: &Sam) -> Result<String, SamError> {
    let text = render(sam);
    let reparsed = parse(&text)?;
    if let Some(idx) = first_difference(&sam.header, &reparsed.header) {
        return Err(refuse(idx + 1, 0, "SAM_NOT_ROUNDTRIP"));
    }
    match first_difference(&sam.records, &reparsed.records) {
        Some(idx) => Err(refuse(sam.header.len() + idx + 1, 0, "SAM_NOT_ROUNDTRIP")),
        None => Ok(text),
    }
}

fn first_difference<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .or_else(|| (a.len() != b.len()).then_some(a.len().min(b.len())))
}

fn render(sam: &Sam) -> String {
    let mut out = String::new();
    for line in &sam.header {
        out.push_str(line.code());
        if let HeaderLine::Co(text) = line {
            out.push('\t');
            out.push_str(text);
        }
        for field in line.fields() {
            out.push('\t');
            out.push_str(&field.tag);
            out.push(':');
            out.push_str(&field.value);
        }
        out.push('\n');
    }
    for record in &sam.records {
        render_record(&mut out, record);
        out.push('\n');
    }
    out
}

fn star_or(value: Option<&str>) -> &str {
    value.unwrap_or("*")
}

fn render_cigar(cigar: &[CigarOp]) -> String {
    if cigar.is_empty() {
        return "*".to_owned();
    }
    cigar
        .iter()
        .map(|op| format!("{}{}", op.len, op.kind.as_char()))
        .collect()
}

fn join_numbers<T: ToString>(subtype: char, items: &[T]) -> String {
    let mut out = subtype.to_string();
    for item in items {
        out.push(',');
        out.push_str(&item.to_string());
    }
    out
}

fn render_value(value: &TagValue) -> String {
    match value {
        TagValue::Char(c) => c.to_string(),
        TagValue::Int(v) => v.to_string(),
        TagValue::Float(v) => v.to_string(),
        TagValue::String(s) | TagValue::Hex(s) => s.clone(),
        TagValue::Array(TagArray::Int8(v)) => join_numbers('c', v),
        TagValue::Array(TagArray::UInt8(v)) => join_numbers('C', v),
        TagValue::Array(TagArray::Int16(v)) => join_numbers('s', v),
        TagValue::Array(TagArray::UInt16(v)) => join_numbers('S', v),
        TagValue::Array(TagArray::Int32(v)) => join_numbers('i', v),
        TagValue::Array(TagArray::UInt32(v)) => join_numbers('I', v),
        TagValue::Array(TagArray::Float(v)) => join_numbers('f', v),
    }
}

fn render_record(out: &mut String, record: &SamRecord) {
    let rnext = match &record.rnext {
        Next::Unavailable => "*",
        Next::Same => "=",
        Next::Name(name) => name,
    };
    let mut columns = vec![
        star_or(record.qname.as_deref()).to_owned(),
        record.flag.to_string(),
        star_or(record.rname.as_deref()).to_owned(),
        record.pos.to_string(),
        record.mapq.to_string(),
        render_cigar(&record.cigar),
        rnext.to_owned(),
        record.pnext.to_string(),
        record.tlen.to_string(),
        star_or(record.seq.as_deref()).to_owned(),
        star_or(record.qual.as_deref()).to_owned(),
    ];
    for tag in &record.tags {
        columns.push(format!(
            "{}:{}:{}",
            tag.tag,
            tag.value.type_char(),
            render_value(&tag.value)
        ));
    }
    out.push_str(&columns.join("\t"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const ROW: &str = "r1\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\tIIII";

    fn refused(text: &str) -> (usize, usize, Rule) {
        match parse(text) {
            Err(SamError::Refused { line, column, rule }) => (line, column, rule),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn row_refused(row: &str) -> (usize, usize, Rule) {
        refused(&format!("{row}\n"))
    }

    fn format_refused(sam: &Sam) -> (usize, usize, Rule) {
        match format_sam(sam) {
            Err(SamError::Refused { line, column, rule }) => (line, column, rule),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn field(tag: &str, value: &str) -> HeaderField {
        HeaderField {
            tag: tag.to_owned(),
            value: value.to_owned(),
        }
    }

    fn record() -> SamRecord {
        SamRecord {
            qname: Some("r1".to_owned()),
            flag: 0,
            rname: Some("chr1".to_owned()),
            pos: 1,
            mapq: 60,
            cigar: vec![CigarOp {
                len: 4,
                kind: CigarKind::Match,
            }],
            rnext: Next::Unavailable,
            pnext: 0,
            tlen: 0,
            seq: Some("ACGT".to_owned()),
            qual: Some("IIII".to_owned()),
            tags: Vec::new(),
        }
    }

    fn records(records: Vec<SamRecord>) -> Sam {
        Sam {
            header: Vec::new(),
            records,
        }
    }

    #[test]
    fn parses_a_full_file() {
        let text = "@HD\tVN:1.6\tSO:coordinate\n\
             @SQ\tSN:chr1\tLN:248956422\n\
             @SQ\tSN:chrM\tLN:16569\tM5:c68f52674c9fb33aef52dcf399755519\n\
             @RG\tID:rg1\tSM:sample one\n\
             @PG\tID:bwa\tPN:bwa\tCL:bwa mem ref.fa r.fq\n\
             @CO\tfree text\twith a tab é\n\
             r001\t99\tchr1\t7\t30\t2H1S8M2I4M1D3M\t=\t37\t39\tTTTAGATAAAGGATACTG\t*\tNM:i:1\tMD:Z:8^A3\n\
             r002\t0\tchrM\t9\t30\t5S6M\t*\t0\t0\tAAAAGATAAGG\t!!!!!!!!!!!\tXA:A:x\tXF:f:-1.5e2\tXH:H:1AE3\tXB:B:c,-1,+2\tXI:i:4294967295\n\
             r003\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*\n";
        let sam = parse(text).expect("valid SAM");
        assert_eq!(sam.header.len(), 6);
        assert_eq!(sam.header[0].get("SO"), Some("coordinate"));
        assert_eq!(sam.header[0].code(), "@HD");
        assert_eq!(sam.header[3].get("SM"), Some("sample one"));
        assert_eq!(sam.header[3].get("XX"), None);
        assert_eq!(
            sam.header[5],
            HeaderLine::Co("free text\twith a tab é".to_owned())
        );
        assert!(sam.header[5].fields().is_empty());
        assert_eq!(sam.reference_names().collect::<Vec<_>>(), ["chr1", "chrM"]);
        assert_eq!(sam.records.len(), 3);
        let r1 = &sam.records[0];
        assert_eq!(
            (r1.flag, r1.pos, r1.mapq, r1.pnext, r1.tlen),
            (99, 7, 30, 37, 39)
        );
        assert_eq!(r1.rnext, Next::Same);
        assert_eq!(r1.cigar.len(), 7);
        assert_eq!(r1.cigar[0].kind, CigarKind::HardClip);
        assert_eq!(r1.qual, None);
        assert_eq!(r1.tags[0].value, TagValue::Int(1));
        assert_eq!(r1.tags[1].value, TagValue::String("8^A3".to_owned()));
        let r2 = &sam.records[1];
        assert_eq!(r2.tags[0].value, TagValue::Char('x'));
        assert_eq!(r2.tags[1].value, TagValue::Float(-150.0));
        assert_eq!(r2.tags[2].value, TagValue::Hex("1AE3".to_owned()));
        assert_eq!(
            r2.tags[3].value,
            TagValue::Array(TagArray::Int8(vec![-1, 2]))
        );
        assert_eq!(r2.tags[4].value, TagValue::Int(4_294_967_295));
        let r3 = &sam.records[2];
        assert_eq!((&r3.qname, &r3.rname), (&Some("r003".to_owned()), &None));
        assert!(r3.cigar.is_empty());
        assert_eq!((&r3.seq, &r3.qual), (&None, &None));
        let out = format_sam(&sam).expect("formats");
        assert_eq!(parse(&out), Ok(sam));
    }

    #[test]
    fn empty_and_headerless_files_parse() {
        assert_eq!(parse(""), Ok(records(Vec::new())));
        assert_eq!(format_sam(&records(Vec::new())), Ok(String::new()));
        let sam = parse(ROW).expect("no final newline");
        assert_eq!(sam.records, [record()]);
        assert_eq!(
            parse("@CO\t\n").expect("empty comment").header,
            [HeaderLine::Co(String::new())]
        );
        let unknown = parse(&format!("{ROW}\n*\t4\tzz\t0\t0\t*\t*\t0\t0\t*\t*\n"));
        assert!(unknown.is_ok(), "no @SQ: any reference name is allowed");
    }

    #[test]
    fn refuses_header_problems_by_name() {
        let cases = [
            ("\n", (1, 0, "SAM_EMPTY_LINE")),
            ("\u{feff}@HD\tVN:1.6\n", (1, 0, "SAM_BOM")),
            ("@HD\tVN:1.6\r\n", (1, 0, "SAM_CR")),
            ("@HD\tVN:1.6\n\n", (2, 0, "SAM_EMPTY_LINE")),
            ("@XX\tVN:1.6\n", (1, 1, "SAM_INVALID_HEADER_TYPE")),
            ("@hd\tVN:1.6\n", (1, 1, "SAM_INVALID_HEADER_TYPE")),
            ("@\n", (1, 1, "SAM_INVALID_HEADER_TYPE")),
            ("@CO\n", (1, 0, "SAM_INVALID_HEADER_LINE")),
            ("@CO\ta\u{1}\n", (1, 0, "SAM_FIELD_CONTROL")),
            ("@HD\n", (1, 0, "SAM_MISSING_HEADER_TAG")),
            ("@HD\tSO:unsorted\n", (1, 0, "SAM_MISSING_HEADER_TAG")),
            ("@HD\tVN:1\n", (1, 2, "SAM_INVALID_HD_VERSION")),
            ("@HD\tVN:1.x\n", (1, 2, "SAM_INVALID_HD_VERSION")),
            ("@HD\tVN:.6\n", (1, 2, "SAM_INVALID_HD_VERSION")),
            ("@HD\tVN:1.6\tSO:sorted\n", (1, 3, "SAM_INVALID_SORT_ORDER")),
            ("@HD\tVN:1.6\tGO:all\n", (1, 3, "SAM_INVALID_GROUP_ORDER")),
            ("@HD\tVN:1.6\t\n", (1, 3, "SAM_EMPTY_FIELD")),
            ("@HD\t\tVN:1.6\n", (1, 2, "SAM_EMPTY_FIELD")),
            ("@HD\tVN:\n", (1, 2, "SAM_INVALID_HEADER_FIELD")),
            ("@HD\tVN1.6\n", (1, 2, "SAM_INVALID_HEADER_FIELD")),
            ("@HD\t1N:1.6\n", (1, 2, "SAM_INVALID_HEADER_FIELD")),
            ("@HD\tV_:1.6\n", (1, 2, "SAM_INVALID_HEADER_FIELD")),
            ("@HD\tVN:1.6é\n", (1, 2, "SAM_INVALID_HEADER_FIELD")),
            ("@HD\tVN:1.6\tVN:1.5\n", (1, 3, "SAM_DUPLICATE_HEADER_TAG")),
            ("@CO\tx\n@HD\tVN:1.6\n", (2, 0, "SAM_HD_NOT_FIRST")),
            ("@HD\tVN:1.6\n@HD\tVN:1.6\n", (2, 0, "SAM_HD_NOT_FIRST")),
            ("@SQ\tLN:5\n", (1, 0, "SAM_MISSING_HEADER_TAG")),
            ("@SQ\tSN:c\n", (1, 0, "SAM_MISSING_HEADER_TAG")),
            ("@SQ\tSN:*c\tLN:5\n", (1, 2, "SAM_INVALID_REFERENCE_NAME")),
            ("@SQ\tSN:=c\tLN:5\n", (1, 2, "SAM_INVALID_REFERENCE_NAME")),
            ("@SQ\tSN:a,b\tLN:5\n", (1, 2, "SAM_INVALID_REFERENCE_NAME")),
            ("@SQ\tSN:c\tLN:0\n", (1, 3, "SAM_INVALID_REFERENCE_LENGTH")),
            ("@SQ\tSN:c\tLN:+5\n", (1, 3, "SAM_INVALID_REFERENCE_LENGTH")),
            (
                "@SQ\tSN:c\tLN:2147483648\n",
                (1, 3, "SAM_INVALID_REFERENCE_LENGTH"),
            ),
            (
                "@SQ\tSN:c\tLN:5\n@SQ\tSN:c\tLN:6\n",
                (2, 2, "SAM_DUPLICATE_REFERENCE"),
            ),
            ("@RG\tSM:x\n", (1, 0, "SAM_MISSING_HEADER_TAG")),
            (
                "@RG\tID:a\n@RG\tSM:x\tID:a\n",
                (2, 3, "SAM_DUPLICATE_READ_GROUP"),
            ),
            ("@PG\tPN:x\n", (1, 0, "SAM_MISSING_HEADER_TAG")),
            ("@PG\tID:a\n@PG\tID:a\n", (2, 2, "SAM_DUPLICATE_PROGRAM")),
            (
                "r\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*\n@CO\tlate\n",
                (2, 0, "SAM_HEADER_AFTER_ALIGNMENT"),
            ),
        ];
        for (text, want) in cases {
            assert_eq!(refused(text), want, "input {text:?}");
        }
        assert!(parse("@SQ\tSN:c\tLN:2147483647\n@RG\tID:a\n@RG\tID:b\n@PG\tID:a\n").is_ok());
    }

    #[test]
    fn refuses_bad_identity_columns_by_name() {
        let cases = [
            (
                "r\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT",
                (1, 0, "SAM_COLUMN_COUNT"),
            ),
            ("r", (1, 0, "SAM_COLUMN_COUNT")),
            (
                "\t0\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 1, "SAM_EMPTY_FIELD"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII\t",
                (1, 12, "SAM_EMPTY_FIELD"),
            ),
            (
                "r@1\t0\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 1, "SAM_INVALID_QNAME"),
            ),
            (
                "r 1\t0\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 1, "SAM_INVALID_QNAME"),
            ),
            (
                "ré\t0\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 1, "SAM_INVALID_QNAME"),
            ),
            (
                "r\t-1\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 2, "SAM_INVALID_FLAG"),
            ),
            (
                "r\t65536\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 2, "SAM_INVALID_FLAG"),
            ),
            (
                "r\t0x4\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 2, "SAM_INVALID_FLAG"),
            ),
            (
                "r\t0\t=c\t1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 3, "SAM_INVALID_RNAME"),
            ),
            (
                "r\t0\tc(1)\t1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 3, "SAM_INVALID_RNAME"),
            ),
            (
                "r\t0\tc\t-1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 4, "SAM_INVALID_POS"),
            ),
            (
                "r\t0\tc\t2147483648\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 4, "SAM_INVALID_POS"),
            ),
            (
                "r\t0\tc\t1\t256\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 5, "SAM_INVALID_MAPQ"),
            ),
            (
                "r\t0\tc\t1\t+6\t4M\t*\t0\t0\tACGT\tIIII",
                (1, 5, "SAM_INVALID_MAPQ"),
            ),
        ];
        for (row, want) in cases {
            assert_eq!(row_refused(row), want, "row {row:?}");
        }
    }

    #[test]
    fn refuses_bad_alignment_columns_by_name() {
        let cases = [
            (
                "r\t0\tc\t1\t60\t4\t*\t0\t0\tACGT\tIIII",
                (1, 6, "SAM_INVALID_CIGAR"),
            ),
            (
                "r\t0\tc\t1\t60\tM\t*\t0\t0\tACGT\tIIII",
                (1, 6, "SAM_INVALID_CIGAR"),
            ),
            (
                "r\t0\tc\t1\t60\t4Q\t*\t0\t0\tACGT\tIIII",
                (1, 6, "SAM_INVALID_CIGAR"),
            ),
            (
                "r\t0\tc\t1\t60\t0M4M\t*\t0\t0\tACGT\tIIII",
                (1, 6, "SAM_INVALID_CIGAR"),
            ),
            (
                "r\t0\tc\t1\t60\t268435456M\t*\t0\t0\tACGT\tIIII",
                (1, 6, "SAM_INVALID_CIGAR"),
            ),
            (
                "r\t0\tc\t1\t60\t4Mé\t*\t0\t0\tACGT\tIIII",
                (1, 6, "SAM_INVALID_CIGAR"),
            ),
            (
                "r\t0\tc\t1\t60\t2M1H2M\t*\t0\t0\tACGT\tIIII",
                (1, 6, "SAM_INVALID_CLIP"),
            ),
            (
                "r\t0\tc\t1\t60\t1M2S1M\t*\t0\t0\tACGT\tIIII",
                (1, 6, "SAM_INVALID_CLIP"),
            ),
            (
                "r\t0\tc\t1\t60\t1S1H3M\t*\t0\t0\tACG\tIII",
                (1, 6, "SAM_INVALID_CLIP"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t=c\t0\t0\tACGT\tIIII",
                (1, 7, "SAM_INVALID_RNEXT"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t*\t-1\t0\tACGT\tIIII",
                (1, 8, "SAM_INVALID_PNEXT"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t*\t0\t-2147483648\tACGT\tIIII",
                (1, 9, "SAM_INVALID_TLEN"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t*\t0\t2147483648\tACGT\tIIII",
                (1, 9, "SAM_INVALID_TLEN"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t*\t0\t1.5\tACGT\tIIII",
                (1, 9, "SAM_INVALID_TLEN"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t*\t0\t+\tACGT\tIIII",
                (1, 9, "SAM_INVALID_TLEN"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t*\t0\t0\tAC-T\tIIII",
                (1, 10, "SAM_INVALID_SEQ"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t*\t0\t0\tACGTA\tIIIII",
                (1, 10, "SAM_CIGAR_SEQ_LENGTH"),
            ),
            (
                "r\t0\tc\t1\t60\t2S1M1I1D\t*\t0\t0\tACG\tIII",
                (1, 10, "SAM_CIGAR_SEQ_LENGTH"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t*\t0\t0\tACGT\tII I",
                (1, 11, "SAM_INVALID_QUAL"),
            ),
            (
                "r\t0\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIII",
                (1, 11, "SAM_SEQ_QUAL_LENGTH"),
            ),
            (
                "r\t0\tc\t1\t60\t*\t*\t0\t0\t*\tIII",
                (1, 11, "SAM_QUAL_WITHOUT_SEQ"),
            ),
        ];
        for (row, want) in cases {
            assert_eq!(row_refused(row), want, "row {row:?}");
        }
    }

    #[test]
    fn refuses_references_missing_from_sq() {
        let head = "@SQ\tSN:chr1\tLN:100\n";
        let cases = [
            (
                "r\t0\tchr2\t1\t60\t4M\t*\t0\t0\tACGT\tIIII",
                (2, 3, "SAM_UNKNOWN_REFERENCE"),
            ),
            (
                "r\t0\tchr1\t1\t60\t4M\tchr2\t5\t0\tACGT\tIIII",
                (2, 7, "SAM_UNKNOWN_REFERENCE"),
            ),
        ];
        for (row, want) in cases {
            assert_eq!(refused(&format!("{head}{row}\n")), want, "row {row:?}");
        }
        let ok = parse(&format!(
            "{head}r\t0\tchr1\t1\t60\t4M\tchr1\t5\t0\tACGT\tIIII\nr\t0\tchr1\t1\t60\t4M\t=\t5\t0\tACGT\tIIII\n"
        ));
        assert!(ok.is_ok(), "{ok:?}");
    }

    #[test]
    fn refuses_malformed_optional_fields_by_name() {
        let cases = [
            ("NM", "SAM_INVALID_TAG"),
            ("NM:i", "SAM_INVALID_TAG"),
            ("NM:i1", "SAM_INVALID_TAG"),
            ("N:i:1", "SAM_INVALID_TAG"),
            ("1M:i:1", "SAM_INVALID_TAG"),
            ("N_:i:1", "SAM_INVALID_TAG"),
            ("NM;i:1", "SAM_INVALID_TAG"),
            ("NMé:1", "SAM_INVALID_TAG"),
            ("NM:I:1", "SAM_INVALID_TAG_TYPE"),
            ("NM:q:1", "SAM_INVALID_TAG_TYPE"),
            ("XA:A:", "SAM_INVALID_TAG_VALUE"),
            ("XA:A:ab", "SAM_INVALID_TAG_VALUE"),
            ("XA:A: ", "SAM_INVALID_TAG_VALUE"),
            ("NM:i:", "SAM_INVALID_TAG_VALUE"),
            ("NM:i:1.0", "SAM_INVALID_TAG_VALUE"),
            ("NM:i:4294967296", "SAM_INVALID_TAG_VALUE"),
            ("NM:i:-2147483649", "SAM_INVALID_TAG_VALUE"),
            ("NM:i:99999999999999999999", "SAM_INVALID_TAG_VALUE"),
            ("XF:f:", "SAM_INVALID_TAG_VALUE"),
            ("XF:f:nan", "SAM_INVALID_TAG_VALUE"),
            ("XF:f:inf", "SAM_INVALID_TAG_VALUE"),
            ("XF:f:5.", "SAM_INVALID_TAG_VALUE"),
            ("XF:f:.", "SAM_INVALID_TAG_VALUE"),
            ("XF:f:1e", "SAM_INVALID_TAG_VALUE"),
            ("XF:f:1e39", "SAM_INVALID_TAG_VALUE"),
            ("XF:f:0x1", "SAM_INVALID_TAG_VALUE"),
            ("XZ:Z:a\u{1}", "SAM_INVALID_TAG_VALUE"),
            ("XZ:Z:é", "SAM_INVALID_TAG_VALUE"),
            ("XH:H:1", "SAM_INVALID_TAG_VALUE"),
            ("XH:H:1a", "SAM_INVALID_TAG_VALUE"),
            ("XH:H:GG", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:q,1", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:c,", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:c,128", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:C,-1", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:s,32768", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:S,65536", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:i,2147483648", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:I,4294967296", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:i,1.5", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:f,1,x", "SAM_INVALID_TAG_VALUE"),
            ("XB:B:cc,1", "SAM_INVALID_TAG_VALUE"),
        ];
        for (tag, rule) in cases {
            assert_eq!(
                row_refused(&format!("{ROW}\t{tag}")),
                (1, 12, rule),
                "tag {tag:?}"
            );
        }
        assert_eq!(
            row_refused(&format!("{ROW}\tNM:i:1\tXA:A:a\tNM:i:2")),
            (1, 14, "SAM_DUPLICATE_TAG")
        );
        let ok = parse(&format!(
            "{ROW}\tXZ:Z:\tXz:Z: a:b \tXH:H:\tXB:B:f\tXC:B:f,.5,-1E-3,+2\tXI:i:-2147483648\tXS:B:S,0,65535\tXU:B:I,4294967295\tXJ:B:i,-2147483648\tXK:B:s,-32768\tXL:B:C,255"
        ));
        assert!(ok.is_ok(), "{ok:?}");
    }

    #[test]
    fn valid_edges_parse() {
        let row = |r: &str| parse(&format!("{r}\n"));
        let long_name = "a".repeat(MAX_QNAME_LEN);
        assert!(row(&format!(
            "{long_name}\t0\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII"
        ))
        .is_ok());
        let too_long = "a".repeat(MAX_QNAME_LEN + 1);
        assert_eq!(
            row_refused(&format!("{too_long}\t0\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII")),
            (1, 1, "SAM_INVALID_QNAME")
        );
        for edge in [
            "r\t65535\tc\t2147483647\t255\t4M\t*\t2147483647\t-2147483647\tACGT\tIIII",
            "r\t0\tc*=\t1\t0\t268435455N4M\t*\t0\t+7\tA=.n\t!!~~",
            "r\t0\tc\t1\t0\t1H1S2M1S1H\tc\t0\t0\tACGT\t*",
            "r\t0\tc\t1\t0\t5H\t*\t0\t0\t*\t*",
            "r\t0\tc\t1\t0\t4X\t*\t0\t0\tACGT\t****",
            "r\t0\tc\t1\t0\t*\t*\t0\t0\tACGTACGT\t*",
            "*\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*",
        ] {
            assert!(row(edge).is_ok(), "{edge:?}");
        }
    }

    #[test]
    fn display_names_the_rule_line_and_column() {
        let e = refuse(3, 7, "SAM_INVALID_RNEXT");
        assert_eq!(
            e.to_string(),
            "BIO_ERR_SAM_INVALID_RNEXT: line 3, column 7 is not valid SAM"
        );
        let boxed: Box<dyn std::error::Error> = Box::new(e);
        assert!(boxed.source().is_none());
    }

    #[test]
    fn format_is_deterministic_and_canonical() {
        let mut second = record();
        second.qname = None;
        second.rnext = Next::Name("chr1".to_owned());
        second.tlen = -12;
        second.cigar = vec![
            CigarOp {
                len: 1,
                kind: CigarKind::SoftClip,
            },
            CigarOp {
                len: 3,
                kind: CigarKind::SeqMatch,
            },
        ];
        second.qual = None;
        second.tags = vec![
            OptionalField {
                tag: "XA".to_owned(),
                value: TagValue::Char('q'),
            },
            OptionalField {
                tag: "XF".to_owned(),
                value: TagValue::Float(0.25),
            },
            OptionalField {
                tag: "XB".to_owned(),
                value: TagValue::Array(TagArray::Float(vec![1.5, -2.0])),
            },
            OptionalField {
                tag: "XU".to_owned(),
                value: TagValue::Array(TagArray::UInt16(Vec::new())),
            },
        ];
        let sam = Sam {
            header: vec![
                HeaderLine::Hd(vec![field("VN", "1.6"), field("SO", "unsorted")]),
                HeaderLine::Sq(vec![field("SN", "chr1"), field("LN", "100")]),
                HeaderLine::Co(" note".to_owned()),
            ],
            records: vec![record(), second],
        };
        let text = format_sam(&sam).expect("valid");
        assert_eq!(
            text,
            "@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:chr1\tLN:100\n@CO\t note\n\
             r1\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\tIIII\n\
             *\t0\tchr1\t1\t60\t1S3=\tchr1\t0\t-12\tACGT\t*\tXA:A:q\tXF:f:0.25\tXB:B:f,1.5,-2\tXU:B:S\n"
        );
        assert_eq!(format_sam(&sam), Ok(text));
        let loose = parse(
            "r\t007\tc\t010\t06\t04M\t*\t00\t+5\tACGT\tIIII\tXI:i:+08\tXF:f:1.50\tXB:B:c,+1,-01\n",
        )
        .expect("non-canonical numbers");
        assert_eq!(
            format_sam(&loose).expect("canonical"),
            "r\t7\tc\t10\t6\t4M\t*\t0\t5\tACGT\tIIII\tXI:i:8\tXF:f:1.5\tXB:B:c,1,-1\n"
        );
    }

    #[test]
    fn format_refuses_values_that_do_not_roundtrip() {
        let mut nan = record();
        nan.tags = vec![OptionalField {
            tag: "XF".to_owned(),
            value: TagValue::Float(f32::NAN),
        }];
        assert_eq!(
            format_refused(&records(vec![nan])),
            (1, 12, "SAM_INVALID_TAG_VALUE")
        );
        let mut star = record();
        star.qname = Some("*".to_owned());
        assert_eq!(
            format_refused(&records(vec![record(), star])),
            (2, 0, "SAM_NOT_ROUNDTRIP")
        );
        let mut no_seq = record();
        no_seq.seq = None;
        assert_eq!(
            format_refused(&records(vec![no_seq])),
            (1, 11, "SAM_QUAL_WITHOUT_SEQ")
        );
        let mut tab = record();
        tab.tags = vec![OptionalField {
            tag: "XZ".to_owned(),
            value: TagValue::String("a\tb".to_owned()),
        }];
        assert_eq!(
            format_refused(&records(vec![tab])),
            (1, 13, "SAM_INVALID_TAG")
        );
        let mut big = record();
        big.pos = 1 << 31;
        assert_eq!(
            format_refused(&records(vec![big])),
            (1, 4, "SAM_INVALID_POS")
        );
        let late_hd = Sam {
            header: vec![
                HeaderLine::Co("x".to_owned()),
                HeaderLine::Hd(vec![field("VN", "1.6")]),
            ],
            records: Vec::new(),
        };
        assert_eq!(format_refused(&late_hd), (2, 0, "SAM_HD_NOT_FIRST"));
        let split = Sam {
            header: vec![HeaderLine::Co("a\n@CO\tb".to_owned())],
            records: Vec::new(),
        };
        assert_eq!(format_refused(&split), (1, 0, "SAM_NOT_ROUNDTRIP"));
        let swallowed = Sam {
            header: vec![
                HeaderLine::Co("a".to_owned()),
                HeaderLine::Co(format!("b\n{ROW}")),
            ],
            records: Vec::new(),
        };
        assert_eq!(format_refused(&swallowed), (2, 0, "SAM_NOT_ROUNDTRIP"));
        let unknown = Sam {
            header: vec![HeaderLine::Sq(vec![field("SN", "chr2"), field("LN", "9")])],
            records: vec![record()],
        };
        assert_eq!(format_refused(&unknown), (2, 3, "SAM_UNKNOWN_REFERENCE"));
    }

    fn roundtrips(text: &str) {
        let sam = parse(text).unwrap_or_else(|e| panic!("{text:?}: {e}"));
        assert_eq!(format_sam(&sam).as_deref(), Ok(text));
    }

    #[test]
    fn utf8_is_kept_in_free_text_header_fields_only() {
        roundtrips("@SQ\tSN:c\tLN:5\tDS:génome\n");
        roundtrips("@RG\tID:a\tDS:é\n");
        roundtrips("@PG\tID:a\tCL:tool -i données.fq\tDS:прог\n");
        roundtrips("@CO\té\n");
        let cases = [
            ("@RG\tID:é\n", (1, 2, "SAM_INVALID_HEADER_FIELD")),
            ("@RG\tID:a\tSM:é\n", (1, 3, "SAM_INVALID_HEADER_FIELD")),
            ("@RG\tID:a\tCL:é\n", (1, 3, "SAM_INVALID_HEADER_FIELD")),
            ("@HD\tVN:1.6\tDS:é\n", (1, 3, "SAM_INVALID_HEADER_FIELD")),
            ("@RG\tID:a\tDS:a\u{1}\n", (1, 3, "SAM_INVALID_HEADER_FIELD")),
            (
                "@PG\tID:a\tCL:a\u{85}\n",
                (1, 3, "SAM_INVALID_HEADER_FIELD"),
            ),
        ];
        for (text, want) in cases {
            assert_eq!(refused(text), want, "input {text:?}");
        }
    }

    #[test]
    fn constrained_header_values_are_enforced() {
        for name in PLATFORMS {
            roundtrips(&format!("@RG\tID:a\tPL:{name}\n"));
            roundtrips(&format!("@RG\tID:a\tPL:{}\n", name.to_ascii_lowercase()));
        }
        roundtrips("@HD\tVN:1.6\tSS:coordinate:queryname\n");
        roundtrips("@HD\tVN:1.6\tSS:unsorted:MI:a_b-1\n");
        roundtrips("@SQ\tSN:c\tLN:5\tTP:linear\tAN:chrc,C\tAH:*\n");
        roundtrips("@SQ\tSN:c\tLN:5\tTP:circular\tAH:chr1:1-5\n");
        roundtrips("@RG\tID:a\tFO:*\n@RG\tID:b\tFO:ACMGRSVTWYHKDBN\n");
        let cases = [
            ("@HD\tVN:1.6\tSS:coordinate\n", "SAM_INVALID_SUB_SORT"),
            ("@HD\tVN:1.6\tSS:queryname:\n", "SAM_INVALID_SUB_SORT"),
            ("@HD\tVN:1.6\tSS:queryname:a b\n", "SAM_INVALID_SUB_SORT"),
            ("@SQ\tSN:c\tLN:5\tTP:banana\n", "SAM_INVALID_TOPOLOGY"),
            ("@SQ\tSN:c\tLN:5\tAN:a,,b\n", "SAM_INVALID_ALTERNATE_NAME"),
            ("@SQ\tSN:c\tLN:5\tAN:*a\n", "SAM_INVALID_ALTERNATE_NAME"),
            ("@SQ\tSN:c\tLN:5\tAH:a,b\n", "SAM_INVALID_ALTERNATE_LOCUS"),
        ];
        for (text, rule) in cases {
            let column = text.trim_end().split('\t').count();
            assert_eq!(refused(text), (1, column, rule), "input {text:?}");
        }
        for (value, rule) in [
            ("PL:banana", "SAM_INVALID_PLATFORM"),
            ("PL:Illumina", "SAM_INVALID_PLATFORM"),
            ("FO:ACGU", "SAM_INVALID_FLOW_ORDER"),
            ("FO:acgt", "SAM_INVALID_FLOW_ORDER"),
            ("FO:A*", "SAM_INVALID_FLOW_ORDER"),
        ] {
            assert_eq!(refused(&format!("@RG\tID:a\t{value}\n")), (1, 3, rule));
        }
    }

    /// The `SS` rule quoted at `is_sub_sort`:
    /// `(coordinate|queryname|unsorted)(:[A-Za-z0-9_-]+)+`.
    #[test]
    fn sub_sort_prefixes_follow_the_spec_expression() {
        for order in ["coordinate", "queryname", "unsorted"] {
            roundtrips(&format!("@HD\tVN:1.6\tSS:{order}:a\n"));
        }
        // `unknown` is an `SO` value only; matching is exact and case-sensitive.
        for order in ["unknown", "", "Coordinate", "coordinates", "query"] {
            let text = format!("@HD\tVN:1.6\tSS:{order}:a\n");
            let want = (1, 3, "SAM_INVALID_SUB_SORT");
            assert_eq!(refused(&text), want, "input {text:?}");
        }
        // Repeating `SO:unknown` in `SS` does not make it valid.
        assert_eq!(
            refused("@HD\tVN:1.6\tSO:unknown\tSS:unknown:a\n"),
            (1, 4, "SAM_INVALID_SUB_SORT")
        );
    }

    #[test]
    fn reference_names_and_alternatives_are_distinct() {
        let cases = [
            ("@SQ\tSN:c\tLN:5\tAN:c\n", (1, 4)),
            ("@SQ\tSN:c\tLN:5\tAN:d,d\n", (1, 4)),
            ("@SQ\tSN:c\tLN:5\n@SQ\tSN:d\tLN:5\tAN:c\n", (2, 4)),
            ("@SQ\tSN:c\tLN:5\tAN:d\n@SQ\tSN:d\tLN:5\n", (2, 2)),
            ("@SQ\tSN:c\tLN:5\tAN:x\n@SQ\tSN:d\tLN:5\tAN:x\n", (2, 4)),
        ];
        for (text, (line, column)) in cases {
            let want = (line, column, "SAM_DUPLICATE_REFERENCE");
            assert_eq!(refused(text), want, "input {text:?}");
        }
        assert_eq!(
            refused(&format!("@SQ\tSN:c\tLN:5\tAN:chr1\n{ROW}\n")),
            (2, 3, "SAM_UNKNOWN_REFERENCE")
        );
    }

    #[test]
    fn program_chains_resolve_without_loops() {
        // Forward references and shared tails are valid.
        roundtrips("@PG\tID:c\tPP:b\n@PG\tID:b\tPP:a\n@PG\tID:a\n@PG\tID:d\tPP:b\n");
        let cases = [
            ("@PG\tID:a\tPP:z\n", (1, 3, "SAM_UNKNOWN_PREVIOUS_PROGRAM")),
            ("@PG\tID:a\tPP:a\n", (1, 3, "SAM_PROGRAM_CHAIN_LOOP")),
            (
                "@PG\tID:a\tPP:b\n@PG\tID:b\tPP:a\n",
                (1, 3, "SAM_PROGRAM_CHAIN_LOOP"),
            ),
        ];
        for (text, want) in cases {
            assert_eq!(refused(text), want, "input {text:?}");
            let followed = format!("{text}{ROW}\n");
            assert_eq!(refused(&followed), want, "input {followed:?}");
        }
    }

    #[test]
    fn record_read_group_and_program_must_be_declared() {
        let head = "@RG\tID:rg\n@PG\tID:pg\n";
        roundtrips(&format!("{head}{ROW}\tRG:Z:rg\tPG:Z:pg\n"));
        // Without the matching header lines there is nothing to resolve against.
        roundtrips(&format!("{ROW}\tRG:Z:any\tPG:Z:any\n"));
        for (tag, rule) in [
            ("RG:Z:pg", "SAM_UNKNOWN_READ_GROUP"),
            ("RG:i:1", "SAM_UNKNOWN_READ_GROUP"),
            ("PG:Z:rg", "SAM_UNKNOWN_PROGRAM"),
        ] {
            let text = format!("{head}{ROW}\tNM:i:0\t{tag}\n");
            assert_eq!(refused(&text), (3, 13, rule), "tag {tag:?}");
        }
        let mut stray = record();
        stray.tags = vec![OptionalField {
            tag: "RG".to_owned(),
            value: TagValue::String("zz".to_owned()),
        }];
        let sam = Sam {
            header: vec![HeaderLine::Rg(vec![field("ID", "rg")])],
            records: vec![stray],
        };
        assert_eq!(format_refused(&sam), (2, 12, "SAM_UNKNOWN_READ_GROUP"));
    }

    #[test]
    fn accessors_report_codes_and_kinds() {
        let codes: Vec<&str> = [
            HeaderLine::Hd(Vec::new()),
            HeaderLine::Sq(Vec::new()),
            HeaderLine::Rg(Vec::new()),
            HeaderLine::Pg(Vec::new()),
            HeaderLine::Co(String::new()),
        ]
        .iter()
        .map(HeaderLine::code)
        .collect();
        assert_eq!(codes, ["@HD", "@SQ", "@RG", "@PG", "@CO"]);
        let kinds: String = b"MIDNSHP=X"
            .iter()
            .map(|&b| CigarKind::from_byte(b).expect("op").as_char())
            .collect();
        assert_eq!(kinds, "MIDNSHP=X");
        let consuming: String = b"MIDNSHP=X"
            .iter()
            .filter_map(|&b| CigarKind::from_byte(b))
            .filter(|k| k.consumes_query())
            .map(CigarKind::as_char)
            .collect();
        assert_eq!(consuming, "MIS=X");
    }

    // ---- property tests: every generator draws only valid values ----

    const SEQ_BYTES: &[u8] = b"ACGTNacgtn=.";

    fn bytes_string(bytes: Vec<u8>) -> String {
        bytes.into_iter().map(char::from).collect()
    }

    /// `[!-~]` without `*`, so a one-byte QUAL is never mistaken for "absent".
    fn qual_bytes() -> Vec<u8> {
        (b'!'..=b'~').filter(|&b| b != b'*').collect()
    }

    fn arb_cigar() -> impl Strategy<Value = Vec<CigarOp>> {
        let op = |kinds: Vec<CigarKind>| {
            (1u32..20, proptest::sample::select(kinds))
                .prop_map(|(len, kind)| CigarOp { len, kind })
        };
        let core = vec![
            CigarKind::Match,
            CigarKind::Insertion,
            CigarKind::Deletion,
            CigarKind::Skip,
            CigarKind::Padding,
            CigarKind::SeqMatch,
            CigarKind::SeqMismatch,
        ];
        prop_oneof![
            1 => Just(Vec::new()),
            4 => (
                proptest::option::of(op(vec![CigarKind::HardClip])),
                proptest::option::of(op(vec![CigarKind::SoftClip])),
                proptest::collection::vec(op(core), 1..5),
                proptest::option::of(op(vec![CigarKind::SoftClip])),
                proptest::option::of(op(vec![CigarKind::HardClip])),
            )
                .prop_map(|(lead_hard, lead_soft, middle, trail_soft, trail_hard)| {
                    lead_hard.into_iter()
                        .chain(lead_soft)
                        .chain(middle)
                        .chain(trail_soft)
                        .chain(trail_hard)
                        .collect()
                }),
        ]
    }

    /// CIGAR, SEQ and QUAL drawn together so their lengths always agree.
    fn arb_alignment() -> impl Strategy<Value = (Vec<CigarOp>, Option<String>, Option<String>)> {
        (arb_cigar(), 1usize..30, any::<bool>(), any::<bool>()).prop_flat_map(
            |(cigar, free_len, has_seq, has_qual)| {
                let len = if cigar.is_empty() {
                    free_len
                } else {
                    usize::try_from(query_length(&cigar)).expect("small")
                };
                let seq_len = if has_seq && len > 0 { len } else { 0 };
                let qual_len = if has_qual { seq_len } else { 0 };
                (
                    Just(cigar),
                    proptest::collection::vec(
                        proptest::sample::select(SEQ_BYTES.to_vec()),
                        seq_len,
                    ),
                    proptest::collection::vec(proptest::sample::select(qual_bytes()), qual_len),
                )
                    .prop_map(|(cigar, seq, qual)| {
                        let seq = (!seq.is_empty()).then(|| bytes_string(seq));
                        let qual = (!qual.is_empty()).then(|| bytes_string(qual));
                        (cigar, seq, qual)
                    })
            },
        )
    }

    fn arb_float() -> impl Strategy<Value = f32> {
        any::<f32>().prop_filter("finite", |v| v.is_finite())
    }

    fn arb_tag_value() -> impl Strategy<Value = TagValue> {
        prop_oneof![
            proptest::sample::select((b'!'..=b'~').collect::<Vec<u8>>())
                .prop_map(|b| TagValue::Char(char::from(b))),
            (-(1_i64 << 31)..1_i64 << 32).prop_map(TagValue::Int),
            arb_float().prop_map(TagValue::Float),
            "[ -~]{0,12}".prop_map(TagValue::String),
            "([0-9A-F]{2}){0,6}".prop_map(TagValue::Hex),
            proptest::collection::vec(any::<i8>(), 0..4)
                .prop_map(|v| TagValue::Array(TagArray::Int8(v))),
            proptest::collection::vec(any::<u8>(), 0..4)
                .prop_map(|v| TagValue::Array(TagArray::UInt8(v))),
            proptest::collection::vec(any::<i16>(), 0..4)
                .prop_map(|v| TagValue::Array(TagArray::Int16(v))),
            proptest::collection::vec(any::<u16>(), 0..4)
                .prop_map(|v| TagValue::Array(TagArray::UInt16(v))),
            proptest::collection::vec(any::<i32>(), 0..4)
                .prop_map(|v| TagValue::Array(TagArray::Int32(v))),
            proptest::collection::vec(any::<u32>(), 0..4)
                .prop_map(|v| TagValue::Array(TagArray::UInt32(v))),
            proptest::collection::vec(arb_float(), 0..4)
                .prop_map(|v| TagValue::Array(TagArray::Float(v))),
        ]
    }

    fn arb_tags() -> impl Strategy<Value = Vec<OptionalField>> {
        proptest::collection::vec(("[A-Za-z][A-Za-z0-9]", arb_tag_value()), 0..4).prop_map(|tags| {
            let mut seen = HashSet::new();
            tags.into_iter()
                // `RG`/`PG` are cross-checked; a random value would be refused.
                .filter(|(tag, _)| tag != "RG" && tag != "PG" && seen.insert(tag.clone()))
                .map(|(tag, value)| OptionalField { tag, value })
                .collect()
        })
    }

    const NAME: &str = "[0-9A-Za-z_.|~-][0-9A-Za-z_.|~*=-]{0,6}";

    /// A reference name: one declared by `@SQ` when there are any, else any name.
    fn arb_reference(names: Vec<String>) -> BoxedStrategy<String> {
        if names.is_empty() {
            NAME.boxed()
        } else {
            proptest::sample::select(names).boxed()
        }
    }

    fn arb_record(names: Vec<String>) -> impl Strategy<Value = SamRecord> {
        (
            proptest::option::of("[!-)+-?A-~][!-?A-~]{0,15}"),
            any::<u16>(),
            proptest::option::of(arb_reference(names.clone())),
            0u32..=0x7fff_ffff,
            any::<u8>(),
            arb_alignment(),
            prop_oneof![
                Just(Next::Unavailable),
                Just(Next::Same),
                arb_reference(names).prop_map(Next::Name),
            ],
            0u32..=0x7fff_ffff,
            (i32::MIN + 1)..=i32::MAX,
            arb_tags(),
        )
            .prop_map(
                |(qname, flag, rname, pos, mapq, (cigar, seq, qual), rnext, pnext, tlen, tags)| {
                    SamRecord {
                        qname,
                        flag,
                        rname,
                        pos,
                        mapq,
                        cigar,
                        rnext,
                        pnext,
                        tlen,
                        seq,
                        qual,
                        tags,
                    }
                },
            )
    }

    fn arb_extra() -> impl Strategy<Value = Vec<HeaderField>> {
        // Lower-case first letter: never collides with VN, SO, SN, LN or ID.
        proptest::option::of(("[a-z][A-Za-z0-9]", "[ -~]{1,10}")).prop_map(|extra| {
            extra
                .map(|(tag, value)| HeaderField { tag, value })
                .into_iter()
                .collect()
        })
    }

    fn arb_header(names: Vec<String>) -> impl Strategy<Value = Vec<HeaderLine>> {
        let sq_count = names.len();
        (
            proptest::option::of((
                "[0-9]{1,2}\\.[0-9]{1,2}",
                proptest::option::of(proptest::sample::select(vec![
                    "unknown",
                    "unsorted",
                    "queryname",
                    "coordinate",
                ])),
            )),
            proptest::collection::vec((1i32..=i32::MAX, arb_extra()), sq_count),
            proptest::collection::btree_set("[A-Za-z0-9]{1,4}", 0..3),
            proptest::collection::btree_set("[A-Za-z0-9]{1,4}", 0..3),
            proptest::collection::vec("[ -~\t]{0,12}", 0..3),
        )
            .prop_map(move |(hd, sq, groups, programs, comments)| {
                let mut header = Vec::new();
                if let Some((version, sort)) = hd {
                    let mut fields = vec![field("VN", &version)];
                    fields.extend(sort.map(|so| field("SO", so)));
                    header.push(HeaderLine::Hd(fields));
                }
                for (name, (length, extra)) in names.iter().zip(sq) {
                    let mut fields = vec![field("SN", name), field("LN", &length.to_string())];
                    fields.extend(extra);
                    header.push(HeaderLine::Sq(fields));
                }
                header.extend(
                    groups
                        .iter()
                        .map(|id| HeaderLine::Rg(vec![field("ID", id)])),
                );
                header.extend(
                    programs
                        .iter()
                        .map(|id| HeaderLine::Pg(vec![field("ID", id)])),
                );
                header.extend(comments.into_iter().map(HeaderLine::Co));
                header
            })
    }

    fn arb_sam() -> impl Strategy<Value = Sam> {
        proptest::collection::btree_set(NAME, 0..3).prop_flat_map(|names| {
            let names: Vec<String> = names.into_iter().collect();
            (
                arb_header(names.clone()),
                proptest::collection::vec(arb_record(names), 0..6),
            )
                .prop_map(|(header, records)| Sam { header, records })
        })
    }

    proptest! {
        #[test]
        fn format_then_parse_is_identity(sam in arb_sam()) {
            let text = format_sam(&sam).expect("generated SAM is valid");
            prop_assert_eq!(parse(&text).expect("formatted SAM parses"), sam);
            prop_assert_eq!(format_sam(&parse(&text).expect("reparses")), Ok(text));
        }

        #[test]
        fn parse_never_panics(text in "(@HD\tVN:1.6\n)?[ -~\t\n\r]{0,200}") {
            if let Ok(sam) = parse(&text) {
                let out = format_sam(&sam).expect("parsed SAM formats");
                prop_assert_eq!(parse(&out).expect("formatted SAM parses"), sam);
            }
        }

        #[test]
        fn single_records_roundtrip(record in arb_record(Vec::new())) {
            let sam = records(vec![record]);
            let text = format_sam(&sam).expect("valid record");
            prop_assert_eq!(text.lines().count(), 1);
            prop_assert_eq!(parse(&text).expect("parses"), sam);
        }
    }
}
