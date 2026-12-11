//! Strict VCF v4.2/v4.3 read and deterministic write (`BIO-VCF-001`).
//!
//! A VCF file is `##fileformat=VCFv4.2` (or `VCFv4.3`) on line 1, then `##key=value`
//! meta lines, then the `#CHROM` header line, then tab-delimited records. Every
//! grammar or semantic violation is refused with its 1-based line, 1-based column
//! (0 when the whole line is at fault), and rule name (`BIO-STRICT-001`). Nothing
//! is guessed: CR, BOM, empty lines, blank fields and whitespace inside a field
//! are all refused.
//!
//! Writing is strict and deterministic (`BIO-DET-001`): [`format_vcf`] renders the
//! file and then re-parses its own output, so anything it returns parses back to
//! exactly the value it was given.

use std::collections::HashSet;
use std::fmt;

/// The eight mandatory columns of the `#CHROM` header line, in order.
pub const FIXED_COLUMNS: [&str; 8] = [
    "#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO",
];

type Rule = &'static str;

/// The `##fileformat` version. Only v4.2 and v4.3 are accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VcfVersion {
    V4_2,
    V4_3,
}

impl VcfVersion {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::V4_2 => "VCFv4.2",
            Self::V4_3 => "VCFv4.3",
        }
    }
}

/// Everything before the first record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VcfHeader {
    pub version: VcfVersion,
    /// Meta lines other than `##fileformat`, without the leading `##`, in order.
    pub meta: Vec<String>,
    /// Sample names after `FORMAT`. Empty when the file has no genotype columns.
    pub samples: Vec<String>,
}

/// One ALT allele.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Allele {
    /// A base string over `ACGTN` (either case).
    Bases(String),
    /// `*`: the allele is missing due to an overlapping deletion.
    Overlap,
    /// `<ID>`, stored without the angle brackets.
    Symbolic(String),
    /// A VCF 4.x breakend, stored verbatim: `t[p[`, `t]p]`, `[p[t`, `]p]t`, or a
    /// single breakend `.t` / `t.`.
    Breakend(String),
}

/// The FILTER column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Filter {
    /// `.`: filters have not been applied.
    Missing,
    /// `PASS`: all filters passed.
    Pass,
    /// The codes of the filters that failed, in file order.
    Failed(Vec<String>),
}

/// One `key` or `key=value` INFO entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InfoField {
    pub key: String,
    pub value: Option<String>,
}

/// One VCF data line. `pos` is 1-based (0 and N+1 denote telomeres).
#[derive(Debug, Clone, PartialEq)]
pub struct VcfRecord {
    pub chrom: String,
    pub pos: u64,
    /// IDs; empty for `.`.
    pub ids: Vec<String>,
    pub reference: String,
    /// ALT alleles; empty for `.`.
    pub alts: Vec<Allele>,
    /// Phred-scaled quality; `None` for `.`.
    pub qual: Option<f64>,
    pub filter: Filter,
    /// INFO entries; empty for `.`.
    pub info: Vec<InfoField>,
    /// FORMAT keys; empty when the file has no samples.
    pub format: Vec<String>,
    /// Per-sample values, one inner vector per header sample.
    pub samples: Vec<Vec<String>>,
}

/// A parsed VCF file.
#[derive(Debug, Clone, PartialEq)]
pub struct Vcf {
    pub header: VcfHeader,
    pub records: Vec<VcfRecord>,
}

/// Refusal raised by strict VCF parsing or formatting (`BIO-STRICT-001`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VcfError {
    Refused {
        /// 1-based line number (in the output, for [`format_vcf`]).
        line: usize,
        /// 1-based tab-delimited column, or 0 when the whole line is at fault.
        column: usize,
        /// Grammar or semantic rule name (without the `BIO_ERR_` prefix).
        rule: Rule,
    },
}

impl fmt::Display for VcfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused { line, column, rule } => write!(
                f,
                "BIO_ERR_{rule}: line {line}, column {column} is not valid VCF"
            ),
        }
    }
}

impl std::error::Error for VcfError {}

fn refuse(line: usize, column: usize, rule: Rule) -> VcfError {
    VcfError::Refused { line, column, rule }
}

fn at(line: usize, column: usize) -> impl Fn(Rule) -> VcfError {
    move |rule| refuse(line, column, rule)
}

/// Parses strict VCF v4.2/v4.3 text.
///
/// Lines are split on `\n` by hand so a `\r` is never stripped silently.
pub fn parse(text: &str) -> Result<Vcf, VcfError> {
    if text.is_empty() {
        return Err(refuse(1, 0, "VCF_FILEFORMAT_MISSING"));
    }
    let lines = split_lines(text);
    check_line(1, lines[0])?;
    let version = parse_fileformat(lines[0])?;
    let mut rest = lines.iter().enumerate().skip(1);
    let mut meta = Vec::new();
    let samples = loop {
        let Some((idx, raw)) = rest.next() else {
            return Err(refuse(lines.len() + 1, 0, "VCF_HEADER_MISSING"));
        };
        let line = idx + 1;
        check_line(line, raw)?;
        if let Some(body) = raw.strip_prefix("##") {
            meta.push(parse_meta(line, body)?);
        } else if raw.starts_with('#') {
            break parse_header_line(line, raw)?;
        } else {
            return Err(refuse(line, 0, "VCF_HEADER_MISSING"));
        }
    };
    let mut records = Vec::new();
    for (idx, raw) in rest {
        let line = idx + 1;
        check_line(line, raw)?;
        if raw.starts_with('#') {
            return Err(refuse(line, 0, "VCF_MISPLACED_HEADER"));
        }
        records.push(parse_record(line, raw, samples.len())?);
    }
    Ok(Vcf {
        header: VcfHeader {
            version,
            meta,
            samples,
        },
        records,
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
fn check_line(line: usize, raw: &str) -> Result<(), VcfError> {
    if raw.contains('\r') {
        return Err(refuse(line, 0, "VCF_CR"));
    }
    if raw.contains('\u{feff}') {
        return Err(refuse(line, 0, "VCF_BOM"));
    }
    if raw.is_empty() {
        return Err(refuse(line, 0, "VCF_EMPTY_LINE"));
    }
    Ok(())
}

fn parse_fileformat(raw: &str) -> Result<VcfVersion, VcfError> {
    match raw.strip_prefix("##fileformat=") {
        Some("VCFv4.2") => Ok(VcfVersion::V4_2),
        Some("VCFv4.3") => Ok(VcfVersion::V4_3),
        Some(_) => Err(refuse(1, 0, "VCF_UNSUPPORTED_VERSION")),
        None => Err(refuse(1, 0, "VCF_FILEFORMAT_MISSING")),
    }
}

/// A meta line is `##key=value` with a non-empty key and value. Values may hold
/// spaces and UTF-8 (descriptions), never a control byte.
fn parse_meta(line: usize, body: &str) -> Result<String, VcfError> {
    if body.starts_with("fileformat=") {
        return Err(refuse(line, 0, "VCF_DUPLICATE_FILEFORMAT"));
    }
    if body.chars().any(char::is_control) {
        return Err(refuse(line, 0, "VCF_FIELD_CONTROL"));
    }
    let valid = body.split_once('=').is_some_and(|(key, value)| {
        !key.is_empty()
            && !value.is_empty()
            && key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    });
    if !valid {
        return Err(refuse(line, 0, "VCF_INVALID_META"));
    }
    Ok(body.to_owned())
}

/// The `#CHROM` line: the eight fixed columns, then optionally `FORMAT` and at
/// least one unique sample name. Returns the sample names.
fn parse_header_line(line: usize, raw: &str) -> Result<Vec<String>, VcfError> {
    let fields: Vec<&str> = raw.split('\t').collect();
    for (idx, want) in FIXED_COLUMNS.iter().enumerate() {
        if fields.get(idx) != Some(want) {
            return Err(refuse(line, idx + 1, "VCF_HEADER_COLUMNS"));
        }
    }
    match fields.get(8) {
        None => return Ok(Vec::new()),
        Some(&"FORMAT") => {}
        Some(_) => return Err(refuse(line, 9, "VCF_HEADER_COLUMNS")),
    }
    if fields.len() == 9 {
        return Err(refuse(line, 9, "VCF_FORMAT_WITHOUT_SAMPLES"));
    }
    let mut seen = HashSet::new();
    let mut samples = Vec::with_capacity(fields.len() - 9);
    for (idx, name) in fields.iter().enumerate().skip(9) {
        check_field(name).map_err(at(line, idx + 1))?;
        if !seen.insert(*name) {
            return Err(refuse(line, idx + 1, "VCF_DUPLICATE_SAMPLE"));
        }
        samples.push((*name).to_owned());
    }
    Ok(samples)
}

fn parse_record(line: usize, raw: &str, samples: usize) -> Result<VcfRecord, VcfError> {
    let fields: Vec<&str> = raw.split('\t').collect();
    let want = if samples == 0 { 8 } else { 9 + samples };
    if fields.len() != want {
        return Err(refuse(line, 0, "VCF_COLUMN_COUNT"));
    }
    for (idx, field) in fields.iter().enumerate() {
        check_field(field).map_err(at(line, idx + 1))?;
    }
    let mut record = VcfRecord {
        chrom: fields[0].to_owned(),
        pos: parse_pos(fields[1]).map_err(at(line, 2))?,
        ids: parse_ids(fields[2]).map_err(at(line, 3))?,
        reference: parse_ref(fields[3]).map_err(at(line, 4))?,
        alts: parse_alts(fields[4]).map_err(at(line, 5))?,
        qual: parse_qual(fields[5]).map_err(at(line, 6))?,
        filter: parse_filter(fields[6]).map_err(at(line, 7))?,
        info: parse_info(fields[7]).map_err(at(line, 8))?,
        format: Vec::new(),
        samples: Vec::with_capacity(samples),
    };
    if samples > 0 {
        record.format = parse_format(fields[8]).map_err(at(line, 9))?;
        for (idx, field) in fields.iter().enumerate().skip(9) {
            let values = parse_sample(field, record.format.len()).map_err(at(line, idx + 1))?;
            record.samples.push(values);
        }
    }
    Ok(record)
}

/// Every data field: non-empty, printable ASCII, no whitespace.
fn check_field(field: &str) -> Result<(), Rule> {
    if field.is_empty() {
        return Err("VCF_EMPTY_FIELD");
    }
    for c in field.chars() {
        if c.is_whitespace() {
            return Err("VCF_FIELD_WHITESPACE");
        }
        if c.is_control() {
            return Err("VCF_FIELD_CONTROL");
        }
        if !c.is_ascii() {
            return Err("VCF_NON_ASCII");
        }
    }
    Ok(())
}

/// ASCII digits only: `str::parse` would also accept a leading `+`.
fn all_digits(field: &str) -> bool {
    !field.is_empty() && field.bytes().all(|b| b.is_ascii_digit())
}

fn parse_pos(field: &str) -> Result<u64, Rule> {
    if !all_digits(field) {
        return Err("VCF_INVALID_POS");
    }
    field.parse().map_err(|_| "VCF_INVALID_POS")
}

/// Splits a non-missing list, refusing empty items and duplicates.
fn split_unique(field: &str, sep: char, invalid: Rule, dup: Rule) -> Result<Vec<&str>, Rule> {
    let mut seen = HashSet::new();
    let mut items = Vec::new();
    for item in field.split(sep) {
        if item.is_empty() || item == "." {
            return Err(invalid);
        }
        if !seen.insert(item) {
            return Err(dup);
        }
        items.push(item);
    }
    Ok(items)
}

fn parse_ids(field: &str) -> Result<Vec<String>, Rule> {
    if field == "." {
        return Ok(Vec::new());
    }
    let ids = split_unique(field, ';', "VCF_INVALID_ID", "VCF_DUPLICATE_ID")?;
    Ok(ids.into_iter().map(str::to_owned).collect())
}

fn is_base(b: u8) -> bool {
    matches!(b.to_ascii_uppercase(), b'A' | b'C' | b'G' | b'T' | b'N')
}

fn parse_ref(field: &str) -> Result<String, Rule> {
    if !field.bytes().all(is_base) {
        return Err("VCF_INVALID_REF");
    }
    Ok(field.to_owned())
}

fn parse_alts(field: &str) -> Result<Vec<Allele>, Rule> {
    if field == "." {
        return Ok(Vec::new());
    }
    split_unique(field, ',', "VCF_INVALID_ALT", "VCF_DUPLICATE_ALT")?
        .into_iter()
        .map(parse_allele)
        .collect()
}

fn parse_allele(item: &str) -> Result<Allele, Rule> {
    if item == "*" {
        return Ok(Allele::Overlap);
    }
    if let Some(inner) = item.strip_prefix('<').and_then(|s| s.strip_suffix('>')) {
        if inner.is_empty() || inner.contains(['<', '>']) {
            return Err("VCF_INVALID_ALT");
        }
        return Ok(Allele::Symbolic(inner.to_owned()));
    }
    if item.contains(['[', ']']) || item.starts_with('.') || item.ends_with('.') {
        return parse_breakend(item).map(Allele::Breakend);
    }
    if item.bytes().all(is_base) {
        return Ok(Allele::Bases(item.to_owned()));
    }
    Err("VCF_INVALID_ALT")
}

fn is_bases(field: &str) -> bool {
    !field.is_empty() && field.bytes().all(is_base)
}

/// `chrom:pos`: a non-empty chromosome with no brackets, then an all-digit
/// position that fits in `u64`. The position follows the last colon.
fn valid_location(loc: &str) -> bool {
    loc.rsplit_once(':').is_some_and(|(chrom, pos)| {
        !chrom.is_empty()
            && !chrom.contains(['[', ']'])
            && all_digits(pos)
            && pos.parse::<u64>().is_ok()
    })
}

/// Breakend ALT (VCF 4.x section 5.4). Every other bracket shape is refused.
fn parse_breakend(item: &str) -> Result<String, Rule> {
    if let Some(rest) = item.strip_prefix('.').or_else(|| item.strip_suffix('.')) {
        return if is_bases(rest) {
            Ok(item.to_owned())
        } else {
            Err("VCF_INVALID_ALT")
        };
    }
    let (bases, loc) = match item.chars().next() {
        // Left form `[p[t` / `]p]t`: the location is closed by the same bracket.
        Some(open @ ('[' | ']')) => item[1..]
            .split_once(open)
            .map(|(loc, bases)| (bases, loc))
            .ok_or("VCF_INVALID_ALT")?,
        // Right form `t[p[` / `t]p]`: bases, then the bracketed location.
        _ => {
            let at = item.find(['[', ']']).ok_or("VCF_INVALID_ALT")?;
            let loc = item[at + 1..]
                .strip_suffix(&item[at..=at])
                .ok_or("VCF_INVALID_ALT")?;
            (&item[..at], loc)
        }
    };
    if is_bases(bases) && valid_location(loc) {
        Ok(item.to_owned())
    } else {
        Err("VCF_INVALID_ALT")
    }
}

/// `digits[.digits][(e|E)[+|-]digits]` or `.digits`, with at least one mantissa
/// digit. No sign, no `inf`/`nan`, no hex.
fn is_unsigned_decimal(field: &str) -> bool {
    let (mantissa, exponent) = match field.split_once(['e', 'E']) {
        Some((m, e)) => (m, Some(e)),
        None => (field, None),
    };
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits_ok = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    let mantissa_ok = digits_ok(int) && digits_ok(frac) && !(int.is_empty() && frac.is_empty());
    let exponent_ok = exponent.is_none_or(|e| all_digits(e.strip_prefix(['+', '-']).unwrap_or(e)));
    mantissa_ok && exponent_ok
}

fn parse_qual(field: &str) -> Result<Option<f64>, Rule> {
    if field == "." {
        return Ok(None);
    }
    if !is_unsigned_decimal(field) {
        return Err("VCF_INVALID_QUAL");
    }
    match field.parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(Some(value)),
        _ => Err("VCF_INVALID_QUAL"),
    }
}

fn parse_filter(field: &str) -> Result<Filter, Rule> {
    match field {
        "." => return Ok(Filter::Missing),
        "PASS" => return Ok(Filter::Pass),
        _ => {}
    }
    let codes = split_unique(field, ';', "VCF_INVALID_FILTER", "VCF_DUPLICATE_FILTER")?;
    if codes.iter().any(|code| matches!(*code, "PASS" | "0")) {
        return Err("VCF_INVALID_FILTER");
    }
    Ok(Filter::Failed(
        codes.into_iter().map(str::to_owned).collect(),
    ))
}

/// `[A-Za-z_][0-9A-Za-z_.]*`, the VCF v4.3 key grammar.
fn is_key(key: &str) -> bool {
    let mut bytes = key.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'))
}

fn parse_info(field: &str) -> Result<Vec<InfoField>, Rule> {
    if field == "." {
        return Ok(Vec::new());
    }
    let mut seen = HashSet::new();
    let mut entries = Vec::new();
    for item in field.split(';') {
        let (key, value) = match item.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (item, None),
        };
        let value_ok = value.is_none_or(|v| !v.is_empty() && !v.contains('='));
        if !(is_key(key) || key == "1000G") || !value_ok {
            return Err("VCF_INVALID_INFO");
        }
        if !seen.insert(key) {
            return Err("VCF_DUPLICATE_INFO");
        }
        entries.push(InfoField {
            key: key.to_owned(),
            value: value.map(str::to_owned),
        });
    }
    Ok(entries)
}

/// FORMAT keys: unique, key grammar, and `GT` (if present) first.
fn parse_format(field: &str) -> Result<Vec<String>, Rule> {
    let keys = split_unique(field, ':', "VCF_INVALID_FORMAT", "VCF_DUPLICATE_FORMAT")?;
    if !keys.iter().all(|k| is_key(k)) || keys.iter().skip(1).any(|k| *k == "GT") {
        return Err("VCF_INVALID_FORMAT");
    }
    Ok(keys.into_iter().map(str::to_owned).collect())
}

/// Sample values: one per FORMAT key, trailing ones may be dropped, none empty.
fn parse_sample(field: &str, keys: usize) -> Result<Vec<String>, Rule> {
    let values: Vec<&str> = field.split(':').collect();
    if values.len() > keys {
        return Err("VCF_SAMPLE_FIELD_COUNT");
    }
    if values.iter().any(|v| v.is_empty()) {
        return Err("VCF_INVALID_SAMPLE");
    }
    Ok(values.into_iter().map(str::to_owned).collect())
}

/// Formats a VCF file deterministically.
///
/// The rendered text is re-parsed before it is returned; a value that does not
/// survive the round trip (an ID holding `;`, a NaN QUAL, a sample count that
/// disagrees with the header, …) is refused. Parse refusals carry the line and
/// column of the rendered output; a value that renders to valid but different
/// VCF is refused as `VCF_NOT_ROUNDTRIP` on the line where it diverges.
pub fn format_vcf(vcf: &Vcf) -> Result<String, VcfError> {
    let text = render(vcf);
    let reparsed = parse(&text)?;
    match first_mismatch(vcf, &reparsed) {
        Some(line) => Err(refuse(line, 0, "VCF_NOT_ROUNDTRIP")),
        None => Ok(text),
    }
}

fn first_diff<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
    let shared = a.iter().zip(b).position(|(x, y)| x != y);
    shared.or_else(|| (a.len() != b.len()).then(|| a.len().min(b.len())))
}

fn first_mismatch(want: &Vcf, got: &Vcf) -> Option<usize> {
    let meta = want.header.meta.len();
    if let Some(idx) = first_diff(&want.header.meta, &got.header.meta) {
        return Some(idx + 2);
    }
    if want.header.samples != got.header.samples {
        return Some(meta + 2);
    }
    first_diff(&want.records, &got.records).map(|idx| idx + meta + 3)
}

fn render(vcf: &Vcf) -> String {
    let header = &vcf.header;
    let mut out = format!("##fileformat={}\n", header.version.as_str());
    for meta in &header.meta {
        out.push_str("##");
        out.push_str(meta);
        out.push('\n');
    }
    out.push_str(&FIXED_COLUMNS.join("\t"));
    if !header.samples.is_empty() {
        out.push_str("\tFORMAT");
        for sample in &header.samples {
            out.push('\t');
            out.push_str(sample);
        }
    }
    out.push('\n');
    let with_samples = !header.samples.is_empty();
    for record in &vcf.records {
        render_record(&mut out, record, with_samples);
    }
    out
}

fn or_missing(items: Vec<String>, sep: &str) -> String {
    if items.is_empty() {
        ".".to_owned()
    } else {
        items.join(sep)
    }
}

fn render_allele(allele: &Allele) -> String {
    match allele {
        Allele::Bases(bases) => bases.clone(),
        Allele::Overlap => "*".to_owned(),
        Allele::Symbolic(id) => format!("<{id}>"),
        Allele::Breakend(text) => text.clone(),
    }
}

fn render_info(entry: &InfoField) -> String {
    match &entry.value {
        Some(value) => format!("{}={value}", entry.key),
        None => entry.key.clone(),
    }
}

fn render_record(out: &mut String, record: &VcfRecord, with_samples: bool) {
    let mut columns = vec![
        record.chrom.clone(),
        record.pos.to_string(),
        or_missing(record.ids.clone(), ";"),
        record.reference.clone(),
        or_missing(record.alts.iter().map(render_allele).collect(), ","),
        record
            .qual
            .map_or_else(|| ".".to_owned(), |q| q.to_string()),
        match &record.filter {
            Filter::Missing => ".".to_owned(),
            Filter::Pass => "PASS".to_owned(),
            Filter::Failed(codes) => codes.join(";"),
        },
        or_missing(record.info.iter().map(render_info).collect(), ";"),
    ];
    if with_samples {
        columns.push(record.format.join(":"));
        columns.extend(record.samples.iter().map(|values| values.join(":")));
    }
    out.push_str(&columns.join("\t"));
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const HEAD: &str = "##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n";
    const HEAD_SAMPLES: &str =
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n";

    fn refused(text: &str) -> (usize, usize, Rule) {
        match parse(text) {
            Err(VcfError::Refused { line, column, rule }) => (line, column, rule),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn record_refused(row: &str) -> (usize, usize, Rule) {
        refused(&format!("{HEAD}{row}\n"))
    }

    fn sample_refused(row: &str) -> (usize, usize, Rule) {
        refused(&format!("{HEAD_SAMPLES}{row}\n"))
    }

    fn minimal(chrom: &str) -> VcfRecord {
        VcfRecord {
            chrom: chrom.to_owned(),
            pos: 1,
            ids: Vec::new(),
            reference: "A".to_owned(),
            alts: Vec::new(),
            qual: None,
            filter: Filter::Missing,
            info: Vec::new(),
            format: Vec::new(),
            samples: Vec::new(),
        }
    }

    fn file(records: Vec<VcfRecord>) -> Vcf {
        Vcf {
            header: VcfHeader {
                version: VcfVersion::V4_3,
                meta: Vec::new(),
                samples: Vec::new(),
            },
            records,
        }
    }

    #[test]
    fn parses_a_full_file_with_samples() {
        let text = "##fileformat=VCFv4.2\n##source=test suite é\n##INFO=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">\n\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n\
             chr1\t100\trs1;rs2\tA\tG,<DEL>,*\t50.5\tPASS\tDP=10;DB;AF=0.5,0.25\tGT:DP\t0/1:12\t./.\n\
             chr2\t0\t.\tN\t.\t.\tq10;s50\t.\tGT\t1|1\t0|0\n";
        let vcf = parse(text).expect("valid VCF");
        assert_eq!(vcf.header.version, VcfVersion::V4_2);
        assert_eq!(vcf.header.meta.len(), 2);
        assert_eq!(vcf.header.meta[0], "source=test suite é");
        assert_eq!(vcf.header.samples, ["S1", "S2"]);
        let r = &vcf.records[0];
        assert_eq!((&r.chrom[..], r.pos), ("chr1", 100));
        assert_eq!(r.ids, ["rs1", "rs2"]);
        assert_eq!(
            r.alts,
            [
                Allele::Bases("G".to_owned()),
                Allele::Symbolic("DEL".to_owned()),
                Allele::Overlap
            ]
        );
        assert_eq!(r.qual, Some(50.5));
        assert_eq!(r.filter, Filter::Pass);
        assert_eq!(r.info.len(), 3);
        assert_eq!(
            r.info[1],
            InfoField {
                key: "DB".to_owned(),
                value: None
            }
        );
        assert_eq!(r.format, ["GT", "DP"]);
        assert_eq!(r.samples, [vec!["0/1", "12"], vec!["./."]]);
        let r = &vcf.records[1];
        assert_eq!(r.pos, 0);
        assert!(r.ids.is_empty() && r.alts.is_empty() && r.info.is_empty());
        assert_eq!(r.qual, None);
        assert_eq!(
            r.filter,
            Filter::Failed(vec!["q10".to_owned(), "s50".to_owned()])
        );
        assert_eq!(format_vcf(&vcf).map(|t| parse(&t)), Ok(Ok(vcf)));
    }

    #[test]
    fn header_only_and_missing_final_newline_parse() {
        let vcf = parse(HEAD).expect("header only");
        assert!(vcf.records.is_empty() && vcf.header.samples.is_empty());
        let text = format!("{HEAD}chr1\t1\t.\tA\t.\t.\t.\t.");
        assert_eq!(parse(&text).expect("no final newline").records.len(), 1);
    }

    #[test]
    fn refuses_structural_problems_by_name() {
        let cases = [
            ("", (1, 0, "VCF_FILEFORMAT_MISSING")),
            ("\u{feff}##fileformat=VCFv4.3\n", (1, 0, "VCF_BOM")),
            ("##fileformat=VCFv4.3\r\n", (1, 0, "VCF_CR")),
            ("\n", (1, 0, "VCF_EMPTY_LINE")),
            ("##source=x\n", (1, 0, "VCF_FILEFORMAT_MISSING")),
            ("##fileformat=VCFv4.1\n", (1, 0, "VCF_UNSUPPORTED_VERSION")),
            ("##fileformat=VCFv4.3\n", (2, 0, "VCF_HEADER_MISSING")),
            (
                "##fileformat=VCFv4.3\n##a=b\n",
                (3, 0, "VCF_HEADER_MISSING"),
            ),
            (
                "##fileformat=VCFv4.3\nchr1\t1\n",
                (2, 0, "VCF_HEADER_MISSING"),
            ),
            ("##fileformat=VCFv4.3\n\n", (2, 0, "VCF_EMPTY_LINE")),
            (
                "##fileformat=VCFv4.3\n##fileformat=VCFv4.2\n",
                (2, 0, "VCF_DUPLICATE_FILEFORMAT"),
            ),
            (
                "##fileformat=VCFv4.3\n##novalue\n",
                (2, 0, "VCF_INVALID_META"),
            ),
            ("##fileformat=VCFv4.3\n##=v\n", (2, 0, "VCF_INVALID_META")),
            ("##fileformat=VCFv4.3\n##k=\n", (2, 0, "VCF_INVALID_META")),
            (
                "##fileformat=VCFv4.3\n##k y=v\n",
                (2, 0, "VCF_INVALID_META"),
            ),
            (
                "##fileformat=VCFv4.3\n##k=a\tb\n",
                (2, 0, "VCF_FIELD_CONTROL"),
            ),
            ("##fileformat=VCFv4.3\n##k=\u{feff}\n", (2, 0, "VCF_BOM")),
            (
                "##fileformat=VCFv4.3\n#CHROM\tPOS\n",
                (2, 3, "VCF_HEADER_COLUMNS"),
            ),
            (
                "##fileformat=VCFv4.3\n#chrom\n",
                (2, 1, "VCF_HEADER_COLUMNS"),
            ),
            (&format!("{HEAD}#again\n"), (3, 0, "VCF_MISPLACED_HEADER")),
            (
                &format!("{HEAD}chr1\t1\t.\tA\t.\t.\t.\t.\r\n"),
                (3, 0, "VCF_CR"),
            ),
            (&format!("{HEAD}\n"), (3, 0, "VCF_EMPTY_LINE")),
        ];
        for (text, want) in cases {
            assert_eq!(refused(text), want, "input {text:?}");
        }
    }

    #[test]
    fn refuses_bad_sample_headers_by_name() {
        let fixed = FIXED_COLUMNS.join("\t");
        let cases = [
            (
                format!("{fixed}\tFORMAT"),
                (2, 9, "VCF_FORMAT_WITHOUT_SAMPLES"),
            ),
            (format!("{fixed}\tS1"), (2, 9, "VCF_HEADER_COLUMNS")),
            (
                format!("{fixed}\tFORMAT\tS1\tS1"),
                (2, 11, "VCF_DUPLICATE_SAMPLE"),
            ),
            (
                format!("{fixed}\tFORMAT\tS 1"),
                (2, 10, "VCF_FIELD_WHITESPACE"),
            ),
            (format!("{fixed}\tFORMAT\t"), (2, 10, "VCF_EMPTY_FIELD")),
        ];
        for (header, want) in cases {
            assert_eq!(
                refused(&format!("##fileformat=VCFv4.3\n{header}\n")),
                want,
                "{header:?}"
            );
        }
    }

    #[test]
    fn refuses_each_record_rule_by_name() {
        let cases = [
            ("chr1\t1\t.\tA\t.\t.\t.", (3, 0, "VCF_COLUMN_COUNT")),
            ("chr1\t1\t.\tA\t.\t.\t.\t.\tGT", (3, 0, "VCF_COLUMN_COUNT")),
            ("\t1\t.\tA\t.\t.\t.\t.", (3, 1, "VCF_EMPTY_FIELD")),
            ("chr 1\t1\t.\tA\t.\t.\t.\t.", (3, 1, "VCF_FIELD_WHITESPACE")),
            ("chr\u{1}\t1\t.\tA\t.\t.\t.\t.", (3, 1, "VCF_FIELD_CONTROL")),
            ("chré\t1\t.\tA\t.\t.\t.\t.", (3, 1, "VCF_NON_ASCII")),
            ("chr1\t+1\t.\tA\t.\t.\t.\t.", (3, 2, "VCF_INVALID_POS")),
            ("chr1\t-1\t.\tA\t.\t.\t.\t.", (3, 2, "VCF_INVALID_POS")),
            ("chr1\t1.5\t.\tA\t.\t.\t.\t.", (3, 2, "VCF_INVALID_POS")),
            ("chr1\t.\t.\tA\t.\t.\t.\t.", (3, 2, "VCF_INVALID_POS")),
            (
                "chr1\t18446744073709551616\t.\tA\t.\t.\t.\t.",
                (3, 2, "VCF_INVALID_POS"),
            ),
            ("chr1\t1\trs1;;rs2\tA\t.\t.\t.\t.", (3, 3, "VCF_INVALID_ID")),
            ("chr1\t1\trs1;.\tA\t.\t.\t.\t.", (3, 3, "VCF_INVALID_ID")),
            (
                "chr1\t1\trs1;rs1\tA\t.\t.\t.\t.",
                (3, 3, "VCF_DUPLICATE_ID"),
            ),
            ("chr1\t1\t.\t.\t.\t.\t.\t.", (3, 4, "VCF_INVALID_REF")),
            ("chr1\t1\t.\tAX\t.\t.\t.\t.", (3, 4, "VCF_INVALID_REF")),
            ("chr1\t1\t.\tA\tG,\t.\t.\t.", (3, 5, "VCF_INVALID_ALT")),
            ("chr1\t1\t.\tA\tG,.\t.\t.\t.", (3, 5, "VCF_INVALID_ALT")),
            ("chr1\t1\t.\tA\tGZ\t.\t.\t.", (3, 5, "VCF_INVALID_ALT")),
            ("chr1\t1\t.\tA\t<>\t.\t.\t.", (3, 5, "VCF_INVALID_ALT")),
            ("chr1\t1\t.\tA\t<D<EL>\t.\t.\t.", (3, 5, "VCF_INVALID_ALT")),
            (
                "chr1\t1\t.\tA\tG]chr2:5\t.\t.\t.",
                (3, 5, "VCF_INVALID_ALT"),
            ),
            (
                "chr1\t1\t.\tA\tC[chr2:1\t.\t.\t.",
                (3, 5, "VCF_INVALID_ALT"),
            ),
            (
                "chr1\t1\t.\tA\tC[chr2:1]\t.\t.\t.",
                (3, 5, "VCF_INVALID_ALT"),
            ),
            (
                "chr1\t1\t.\tA\t[chr2:1]T\t.\t.\t.",
                (3, 5, "VCF_INVALID_ALT"),
            ),
            ("chr1\t1\t.\tA\tC[chr2[\t.\t.\t.", (3, 5, "VCF_INVALID_ALT")),
            (
                "chr1\t1\t.\tA\tC[chr2:[\t.\t.\t.",
                (3, 5, "VCF_INVALID_ALT"),
            ),
            (
                "chr1\t1\t.\tA\tC[chr2:x[\t.\t.\t.",
                (3, 5, "VCF_INVALID_ALT"),
            ),
            (
                "chr1\t1\t.\tA\tC[chr2:+1[\t.\t.\t.",
                (3, 5, "VCF_INVALID_ALT"),
            ),
            ("chr1\t1\t.\tA\tC[:1[\t.\t.\t.", (3, 5, "VCF_INVALID_ALT")),
            (
                "chr1\t1\t.\tA\tC[chr2:1[x[\t.\t.\t.",
                (3, 5, "VCF_INVALID_ALT"),
            ),
            (
                "chr1\t1\t.\tA\t[chr2:1[\t.\t.\t.",
                (3, 5, "VCF_INVALID_ALT"),
            ),
            (
                "chr1\t1\t.\tA\tC[chr2:-1[\t.\t.\t.",
                (3, 5, "VCF_INVALID_ALT"),
            ),
            ("chr1\t1\t.\tA\t..\t.\t.\t.", (3, 5, "VCF_INVALID_ALT")),
            ("chr1\t1\t.\tA\tA..\t.\t.\t.", (3, 5, "VCF_INVALID_ALT")),
            ("chr1\t1\t.\tA\tG,G\t.\t.\t.", (3, 5, "VCF_DUPLICATE_ALT")),
            ("chr1\t1\t.\tA\t.\t-1\t.\t.", (3, 6, "VCF_INVALID_QUAL")),
            ("chr1\t1\t.\tA\t.\t+1\t.\t.", (3, 6, "VCF_INVALID_QUAL")),
            ("chr1\t1\t.\tA\t.\tNaN\t.\t.", (3, 6, "VCF_INVALID_QUAL")),
            ("chr1\t1\t.\tA\t.\tinf\t.\t.", (3, 6, "VCF_INVALID_QUAL")),
            ("chr1\t1\t.\tA\t.\t1e999\t.\t.", (3, 6, "VCF_INVALID_QUAL")),
            ("chr1\t1\t.\tA\t.\t1e\t.\t.", (3, 6, "VCF_INVALID_QUAL")),
            ("chr1\t1\t.\tA\t.\t.e5\t.\t.", (3, 6, "VCF_INVALID_QUAL")),
            ("chr1\t1\t.\tA\t.\t1.2.3\t.\t.", (3, 6, "VCF_INVALID_QUAL")),
            ("chr1\t1\t.\tA\t.\t0x10\t.\t.", (3, 6, "VCF_INVALID_QUAL")),
            (
                "chr1\t1\t.\tA\t.\t.\tPASS;q10\t.",
                (3, 7, "VCF_INVALID_FILTER"),
            ),
            ("chr1\t1\t.\tA\t.\t.\t0\t.", (3, 7, "VCF_INVALID_FILTER")),
            ("chr1\t1\t.\tA\t.\t.\tq10;\t.", (3, 7, "VCF_INVALID_FILTER")),
            (
                "chr1\t1\t.\tA\t.\t.\tq10;q10\t.",
                (3, 7, "VCF_DUPLICATE_FILTER"),
            ),
            ("chr1\t1\t.\tA\t.\t.\t.\tDP=", (3, 8, "VCF_INVALID_INFO")),
            ("chr1\t1\t.\tA\t.\t.\t.\t=1", (3, 8, "VCF_INVALID_INFO")),
            ("chr1\t1\t.\tA\t.\t.\t.\t1DP=1", (3, 8, "VCF_INVALID_INFO")),
            ("chr1\t1\t.\tA\t.\t.\t.\tDP=1=2", (3, 8, "VCF_INVALID_INFO")),
            ("chr1\t1\t.\tA\t.\t.\t.\tDP=1;", (3, 8, "VCF_INVALID_INFO")),
            (
                "chr1\t1\t.\tA\t.\t.\t.\tDP=1;DP=2",
                (3, 8, "VCF_DUPLICATE_INFO"),
            ),
        ];
        for (row, want) in cases {
            assert_eq!(record_refused(row), want, "row {row:?}");
        }
    }

    #[test]
    fn refuses_each_sample_rule_by_name() {
        let base = "chr1\t1\t.\tA\t.\t.\t.\t.";
        let cases = [
            (format!("{base}\tGT\t0/1"), (3, 0, "VCF_COLUMN_COUNT")),
            (
                format!("{base}\tGT::DP\t0\t0"),
                (3, 9, "VCF_INVALID_FORMAT"),
            ),
            (format!("{base}\tDP:GT\t0\t0"), (3, 9, "VCF_INVALID_FORMAT")),
            (format!("{base}\t1X\t0\t0"), (3, 9, "VCF_INVALID_FORMAT")),
            (
                format!("{base}\tGT:GT\t0\t0"),
                (3, 9, "VCF_DUPLICATE_FORMAT"),
            ),
            (
                format!("{base}\tGT\t0/1:5\t0"),
                (3, 10, "VCF_SAMPLE_FIELD_COUNT"),
            ),
            (
                format!("{base}\tGT:DP\t0\t0/1:"),
                (3, 11, "VCF_INVALID_SAMPLE"),
            ),
            (format!("{base}\t.\t0\t0"), (3, 9, "VCF_INVALID_FORMAT")),
        ];
        for (row, want) in cases {
            assert_eq!(sample_refused(&row), want, "row {row:?}");
        }
    }

    #[test]
    fn accepts_spec_edge_values() {
        let rows = [
            "chr1\t1\t.\tacgtn\t<NON_REF>,<*>\t0\t.\t.",
            "chr1\t1\t.\tA\t.\t.5\t.\t1000G;_x.y=a,b",
            "chr1\t1\t.\tA\t.\t1E+3\t.\t.",
            "chr1\t1\t.\tA\t.\t3.\t.\t.",
            "chr1\t1\t.\tA\t.\t2e-2\t.\t.",
        ];
        for row in rows {
            assert!(parse(&format!("{HEAD}{row}\n")).is_ok(), "row {row:?}");
        }
        let vcf = parse(&format!(
            "{HEAD_SAMPLES}chr1\t1\t.\tA\t.\t.\t.\t.\tGT:DP:GQ\t0/1\t.\n"
        ))
        .expect("dropped trailing sample fields");
        assert_eq!(vcf.records[0].samples, [vec!["0/1"], vec!["."]]);
    }

    #[test]
    fn accepts_breakend_alts_and_round_trips() {
        let alts = [
            "C[chr2:321682[",
            "]13:123456]T",
            "G]chr2:5]",
            "[chr2:5[ACGT",
            "C[HLA-A*01:01:5[",
            "C[chr2:1[",
            "C[chr2:18446744073709551615[",
            ".A",
            "a.",
        ];
        for alt in alts {
            let text = format!("{HEAD}chr1\t1\t.\tA\t{alt}\t.\t.\t.\n");
            let vcf = parse(&text).unwrap_or_else(|e| panic!("{alt}: {e}"));
            assert_eq!(format_vcf(&vcf), Ok(text), "{alt}");
        }
    }

    #[test]
    fn refuses_breakend_position_overflow_and_bad_single_breakends() {
        let cases = [
            "C[chr2:18446744073709551616[",
            "C[chr2:0x1[",
            "..A",
            "A.C",
            ".[chr2:1[",
        ];
        for alt in cases {
            assert_eq!(
                record_refused(&format!("chr1\t1\t.\tA\t{alt}\t.\t.\t.")),
                (3, 5, "VCF_INVALID_ALT"),
                "{alt}"
            );
        }
    }

    #[test]
    fn format_is_canonical_and_deterministic() {
        let text = format!("{HEAD}chr1\t7\t.\tA\tC\t50.0\tPASS\t.\n");
        let vcf = parse(&text).expect("valid");
        let out = format_vcf(&vcf).expect("formats");
        assert_eq!(out, format!("{HEAD}chr1\t7\t.\tA\tC\t50\tPASS\t.\n"));
        assert_eq!(format_vcf(&parse(&out).expect("reparses")), Ok(out));
    }

    #[test]
    fn format_refuses_values_that_do_not_round_trip() {
        let mut bad_id = minimal("chr1");
        bad_id.ids = vec!["a;b".to_owned()];
        let mut nan = minimal("chr1");
        nan.qual = Some(f64::NAN);
        let mut negative_zero = minimal("chr1");
        negative_zero.qual = Some(-0.0);
        let mut empty_filter = minimal("chr1");
        empty_filter.filter = Filter::Failed(Vec::new());
        let mut stray_format = minimal("chr1");
        stray_format.format = vec!["GT".to_owned()];
        let cases = [
            (minimal("chr 1"), (3, 1, "VCF_FIELD_WHITESPACE")),
            (bad_id, (3, 0, "VCF_NOT_ROUNDTRIP")),
            (nan, (3, 6, "VCF_INVALID_QUAL")),
            (negative_zero, (3, 6, "VCF_INVALID_QUAL")),
            (empty_filter, (3, 7, "VCF_EMPTY_FIELD")),
            (stray_format, (3, 0, "VCF_NOT_ROUNDTRIP")),
        ];
        for (record, (line, column, rule)) in cases {
            let got = format_vcf(&file(vec![minimal("chr1"), record]));
            assert_eq!(got, Err(refuse(line + 1, column, rule)));
        }
        let mut meta = file(Vec::new());
        meta.header.meta = vec!["a=1\n##b=2".to_owned()];
        assert_eq!(format_vcf(&meta), Err(refuse(2, 0, "VCF_NOT_ROUNDTRIP")));
        meta.header.meta = vec!["fileformat=VCFv4.2".to_owned()];
        assert_eq!(
            format_vcf(&meta),
            Err(refuse(2, 0, "VCF_DUPLICATE_FILEFORMAT"))
        );
        let mut samples = file(vec![minimal("chr1")]);
        samples.header.samples = vec!["S1".to_owned()];
        assert_eq!(format_vcf(&samples), Err(refuse(3, 0, "VCF_COLUMN_COUNT")));
        samples.records[0].samples = vec![vec!["0".to_owned()]];
        assert_eq!(format_vcf(&samples), Err(refuse(3, 9, "VCF_EMPTY_FIELD")));
        let mut tabbed = file(Vec::new());
        tabbed.header.samples = vec!["S\t1".to_owned()];
        assert_eq!(format_vcf(&tabbed), Err(refuse(2, 0, "VCF_NOT_ROUNDTRIP")));
    }

    #[test]
    fn first_diff_reports_length_mismatch() {
        assert_eq!(first_diff(&[1, 2], &[1, 2]), None);
        assert_eq!(first_diff(&[1, 2], &[1, 3]), Some(1));
        assert_eq!(first_diff(&[1, 2], &[1]), Some(1));
        assert_eq!(first_diff::<u8>(&[], &[4]), Some(0));
    }

    #[test]
    fn display_names_rule_line_and_column() {
        assert_eq!(
            refuse(4, 6, "VCF_INVALID_QUAL").to_string(),
            "BIO_ERR_VCF_INVALID_QUAL: line 4, column 6 is not valid VCF"
        );
        assert_eq!(VcfVersion::V4_2.as_str(), "VCFv4.2");
    }

    fn arb_alt() -> impl Strategy<Value = Allele> {
        prop_oneof![
            "[ACGTNacgtn]{1,6}".prop_map(Allele::Bases),
            Just(Allele::Overlap),
            "[A-Z][A-Z0-9_:]{0,8}".prop_map(Allele::Symbolic),
        ]
    }

    fn dedup<T: PartialEq>(items: Vec<T>) -> Vec<T> {
        let mut out = Vec::new();
        for item in items {
            if !out.contains(&item) {
                out.push(item);
            }
        }
        out
    }

    fn arb_info() -> impl Strategy<Value = Vec<InfoField>> {
        let entry = (
            "[A-Za-z_][A-Za-z0-9_.]{0,6}",
            prop::option::of("[A-Za-z0-9.,|/_-]{1,8}"),
        )
            .prop_map(|(key, value)| InfoField { key, value });
        proptest::collection::vec(entry, 0..4).prop_map(|entries| {
            let mut keys = Vec::new();
            entries
                .into_iter()
                .filter(|e| {
                    let fresh = !keys.contains(&e.key);
                    keys.push(e.key.clone());
                    fresh
                })
                .collect()
        })
    }

    fn arb_filter() -> impl Strategy<Value = Filter> {
        prop_oneof![
            Just(Filter::Missing),
            Just(Filter::Pass),
            proptest::collection::vec("[a-z][a-z0-9_]{0,6}", 1..3)
                .prop_map(|codes| Filter::Failed(dedup(codes))),
        ]
    }

    fn arb_record(samples: usize) -> impl Strategy<Value = VcfRecord> {
        let fixed = (
            "[A-Za-z0-9_.]{1,10}",
            any::<u64>(),
            proptest::collection::vec("[A-Za-z0-9_]{1,8}", 0..3).prop_map(dedup),
            "[ACGTNacgtn]{1,8}",
            proptest::collection::vec(arb_alt(), 0..3).prop_map(dedup),
            prop::option::of((0u32..1_000_000).prop_map(|q| f64::from(q) / 100.0)),
            arb_filter(),
            arb_info(),
        );
        let genotype = (
            proptest::collection::vec("[A-Z][A-Z0-9]{0,3}", 1..4).prop_map(|v| {
                let mut keys = dedup(v);
                if let Some(pos) = keys.iter().position(|k| k == "GT").filter(|&p| p > 0) {
                    let gt = keys.remove(pos);
                    keys.insert(0, gt);
                }
                keys
            }),
            proptest::collection::vec(
                proptest::collection::vec("[0-9./|]{1,4}", 1..4),
                samples..=samples,
            ),
        );
        (fixed, genotype).prop_map(move |(f, (format, mut values))| {
            let (chrom, pos, ids, reference, alts, qual, filter, info) = f;
            let (format, samples) = if samples == 0 {
                (Vec::new(), Vec::new())
            } else {
                for v in &mut values {
                    v.truncate(format.len());
                }
                (format, values)
            };
            VcfRecord {
                chrom,
                pos,
                ids,
                reference,
                alts,
                qual,
                filter,
                info,
                format,
                samples,
            }
        })
    }

    fn arb_vcf() -> impl Strategy<Value = Vcf> {
        (0usize..3).prop_flat_map(|n| {
            (
                prop_oneof![Just(VcfVersion::V4_2), Just(VcfVersion::V4_3)],
                proptest::collection::vec("[a-z]{1,6}=[ -~]{1,12}", 0..3),
                proptest::collection::vec("[A-Za-z0-9_]{1,6}", n..=n),
                proptest::collection::vec(arb_record(n), 0..6),
            )
                .prop_filter("unique samples", |(_, _, s, _)| {
                    dedup(s.clone()).len() == s.len()
                })
                .prop_map(|(version, meta, samples, records)| Vcf {
                    header: VcfHeader {
                        version,
                        meta,
                        samples,
                    },
                    records,
                })
        })
    }

    proptest! {
        #[test]
        fn format_then_parse_is_identity(vcf in arb_vcf()) {
            let text = format_vcf(&vcf).expect("generated VCF is valid");
            prop_assert_eq!(parse(&text).expect("formatted VCF parses"), vcf);
            prop_assert_eq!(format_vcf(&parse(&text).expect("reparses")), Ok(text));
        }

        #[test]
        fn parse_never_panics(text in "(##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n)?[ -~\t\n\r]{0,200}") {
            if let Ok(vcf) = parse(&text) {
                let out = format_vcf(&vcf).expect("parsed VCF formats");
                prop_assert_eq!(parse(&out).expect("formatted VCF parses"), vcf);
            }
        }
    }
}
