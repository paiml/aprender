//! `aprender-ci-tools dogfood-baseline`: re-derive the G2.3 coverage baselines from the surface
//! ledger (was `scripts/dogfood_baseline.py`, retired by PMAT-7774).
//!
//! Three modes over `docs/audits/surface_audit.csv` and `contracts/apr-dogfood-coverage-v1.yaml`:
//!
//! * print (default): the report, byte-identical to the Python printer's on main; it is held to
//!   the T2 pairing rule before it is printed (the Python imported `enforce_pairing` from
//!   `scripts/lib/dogfood_coverage_gate.py`; that rule is ported here, [`enforce_pairing`]).
//! * `--check`: every derived row of the contract's `baselines:` block must equal the ledger.
//! * `--write`: splice the derived rows into the contract. Only derived rows change. Prose,
//!   `command:`/`note:` lines and the trailing `#` comment on each row are left as they are.
//!   The splice is a fixed point: a second `--write` changes nothing.
//!
//! The lookarounds of the Python `_RATIO` pattern are checked by hand, because the workspace
//! `regex` has none (the same choice as `spec_conformance_sec6`).

use regex::Regex;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::LazyLock;

/// The ledger, relative to the repository root (the working directory, as the Python).
pub const CSV_PATH: &str = "docs/audits/surface_audit.csv";
/// The contract whose `baselines:` block is re-derived.
pub const CONTRACT_PATH: &str = "contracts/apr-dogfood-coverage-v1.yaml";

/// Quality bands, `(name, low, high)`, in the order the report prints them.
const BANDS: [(&str, i64, i64); 5] = [
    ("q1_2", 1, 2),
    ("q3_4", 3, 4),
    ("q5_6", 5, 6),
    ("q7_8", 7, 8),
    ("q9_10", 9, 10),
];

/// What the invocation does with the report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Print the report.
    Print,
    /// Compare the contract's derived rows with the ledger.
    Check,
    /// Splice the derived rows into the contract.
    Write,
}

/// The result of one run: what goes to stdout, the exit code, and the reason for a refusal.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub stdout: String,
    pub code: u8,
    pub stderr: String,
}

/// One ledger row, with the fields the report reads already normalised the way the Python
/// normalised them (`.strip()`, `.lower()`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    binary: String,
    quality: i64,
    unknown_hardware: bool,
    low_confidence: bool,
    covered: bool,
    cluster: String,
}

/// A total and a covered count under one name (a binary, a band or a cluster label).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    pub name: String,
    pub total: usize,
    pub covered: usize,
}

/// Everything the report states, derived from the ledger rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Metrics {
    pub rows: usize,
    pub covered: usize,
    pub binaries: usize,
    pub binaries_at_zero: usize,
    pub clusters: usize,
    pub clusters_at_zero: usize,
    pub unknown_hardware: usize,
    pub low_and_uncovered: usize,
    pub broken_and_ungated: usize,
    pub per_binary: Vec<Group>,
    pub per_band: Vec<Group>,
    pub per_cluster: Vec<Group>,
}

/// Parse a ledger into rows. A missing column, a short or long row, an unparsable quality or
/// an unterminated quote is a refusal, never a silently-skipped row.
pub fn load(text: &str) -> Result<Vec<Row>, String> {
    let records = parse_csv(text)?;
    let (header, body) = records
        .split_first()
        .ok_or_else(|| "ledger is empty: no header row".to_owned())?;
    let col = |name: &str| {
        header
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| format!("ledger has no `{name}` column"))
    };
    let (i_bin, i_qual, i_hw, i_skill, i_label, i_conf) = (
        col("binary")?,
        col("quality_1_10")?,
        col("verified_hardware")?,
        col("in_dogfood_skill")?,
        col("cluster_label")?,
        col("confidence")?,
    );
    body.iter()
        .enumerate()
        .map(|(n, rec)| {
            if rec.len() != header.len() {
                return Err(format!(
                    "ledger record {}: {} field(s), the header has {}",
                    n + 2,
                    rec.len(),
                    header.len()
                ));
            }
            let quality = rec[i_qual].trim().parse::<i64>().map_err(|_| {
                format!(
                    "ledger record {}: quality_1_10 `{}` is not an integer",
                    n + 2,
                    rec[i_qual]
                )
            })?;
            Ok(Row {
                binary: rec[i_bin].clone(),
                quality,
                unknown_hardware: rec[i_hw].trim() == "UNKNOWN",
                low_confidence: rec[i_conf].trim().to_lowercase() == "low",
                covered: rec[i_skill].trim().to_lowercase() == "yes",
                cluster: rec[i_label].trim().to_owned(),
            })
        })
        .collect()
}

/// RFC 4180 records. A blank line is skipped, as `csv.DictReader` skips it.
fn parse_csv(text: &str) -> Result<Vec<Vec<String>>, String> {
    let mut st = CsvState::default();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        let peek = chars.peek().copied();
        if st.quoted {
            if st.quoted_char(c, peek) {
                chars.next();
            }
        } else {
            st.plain_char(c, peek);
        }
    }
    st.finish()
}

/// The RFC 4180 scanner's state. The character handling is split into the two modes so each
/// function carries one decision set.
#[derive(Default)]
struct CsvState {
    records: Vec<Vec<String>>,
    record: Vec<String>,
    field: String,
    quoted: bool,
}

impl CsvState {
    /// Inside quotes. Returns whether the peeked character was consumed (an escaped `""`).
    fn quoted_char(&mut self, c: char, peek: Option<char>) -> bool {
        match (c, peek) {
            ('"', Some('"')) => {
                self.field.push('"');
                true
            }
            ('"', _) => {
                self.quoted = false;
                false
            }
            _ => {
                self.field.push(c);
                false
            }
        }
    }

    /// Outside quotes.
    fn plain_char(&mut self, c: char, peek: Option<char>) {
        match c {
            '"' if self.field.is_empty() => self.quoted = true,
            ',' => self.end_field(),
            '\r' if peek == Some('\n') => {}
            '\n' => {
                self.end_field();
                self.end_record();
            }
            _ => self.field.push(c),
        }
    }

    fn end_field(&mut self) {
        let f = std::mem::take(&mut self.field);
        self.record.push(f);
    }

    fn end_record(&mut self) {
        let r = std::mem::take(&mut self.record);
        self.records.push(r);
    }

    /// The last record without a newline, then the blank-line drop.
    fn finish(mut self) -> Result<Vec<Vec<String>>, String> {
        if self.quoted {
            return Err("ledger ends inside a quoted field".to_owned());
        }
        if !self.field.is_empty() || !self.record.is_empty() {
            self.end_field();
            self.end_record();
        }
        let mut records = self.records;
        records.retain(|r| !(r.len() == 1 && r[0].is_empty()));
        Ok(records)
    }
}

/// Group rows by `key`, ordered by descending size then name, as the Python `per_binary` and
/// `per_cluster` sort.
fn grouped(rows: &[Row], key: impl Fn(&Row) -> String) -> Vec<Group> {
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut groups: Vec<Group> = Vec::new();
    for r in rows {
        let k = key(r);
        let i = match index.get(&k) {
            Some(&i) => i,
            None => {
                groups.push(Group {
                    name: k.clone(),
                    total: 0,
                    covered: 0,
                });
                index.insert(k, groups.len() - 1);
                groups.len() - 1
            }
        };
        groups[i].total += 1;
        if r.covered {
            groups[i].covered += 1;
        }
    }
    groups.sort_by(|a, b| b.total.cmp(&a.total).then_with(|| a.name.cmp(&b.name)));
    groups
}

/// Every derived number, from the rows.
pub fn compute(rows: &[Row]) -> Metrics {
    let per_binary = grouped(rows, |r| r.binary.clone());
    let per_cluster = grouped(rows, |r| r.cluster.clone());
    let per_band = BANDS
        .iter()
        .map(|&(name, lo, hi)| {
            let sel = rows.iter().filter(|r| (lo..=hi).contains(&r.quality));
            Group {
                name: name.to_owned(),
                total: sel.clone().count(),
                covered: sel.filter(|r| r.covered).count(),
            }
        })
        .collect();
    Metrics {
        rows: rows.len(),
        covered: rows.iter().filter(|r| r.covered).count(),
        binaries: per_binary.len(),
        binaries_at_zero: per_binary.iter().filter(|g| g.covered == 0).count(),
        clusters: per_cluster.len(),
        clusters_at_zero: per_cluster.iter().filter(|g| g.covered == 0).count(),
        unknown_hardware: rows.iter().filter(|r| r.unknown_hardware).count(),
        low_and_uncovered: rows
            .iter()
            .filter(|r| r.low_confidence && !r.covered)
            .count(),
        broken_and_ungated: rows.iter().filter(|r| r.quality <= 4 && !r.covered).count(),
        per_binary,
        per_band,
        per_cluster,
    }
}

/// `100 * num / den` as the Python computed it, `0.0` on an empty denominator.
fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        100.0 * num as f64 / den as f64
    }
}

fn ratio(m: &Metrics) -> f64 {
    if m.rows == 0 {
        0.0
    } else {
        m.covered as f64 / m.rows as f64
    }
}

/// The printed report, one entry per line.
pub fn report_lines(m: &Metrics) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let r = ratio(m);
    out.push("# totals".to_owned());
    out.push(format!("rows: {}", m.rows));
    out.push(format!("covered: {}", m.covered));
    out.push(format!(
        "ratio: {r:.4}            # {}/{} -- {:.1}%",
        m.covered,
        m.rows,
        100.0 * r
    ));
    out.push(format!("binaries: {}", m.binaries));
    out.push(format!("binaries_at_zero_coverage: {}", m.binaries_at_zero));
    out.push(format!("clusters: {}", m.clusters));
    out.push(format!("clusters_at_zero_coverage: {}", m.clusters_at_zero));
    // The paired line: the cluster fraction beside the feature fraction it is a proxy for.
    out.push(format!(
        "# clusters gated {}/{}, features gated {}/{}",
        m.clusters - m.clusters_at_zero,
        m.clusters,
        m.covered,
        m.rows
    ));
    out.push(format!("unknown_hardware: {}", m.unknown_hardware));
    out.push(format!("low_and_uncovered: {}", m.low_and_uncovered));
    out.push(format!("broken_and_ungated: {}", m.broken_and_ungated));
    out.push(String::new());
    out.push("# per_binary".to_owned());
    for g in &m.per_binary {
        out.push(format!(
            "{}: {{total: {}, covered: {}}}",
            g.name, g.total, g.covered
        ));
    }
    out.push(String::new());
    out.push("# per_band".to_owned());
    for g in &m.per_band {
        out.push(format!(
            "{}: {{total: {}, covered: {}}}     # {:.1}%",
            g.name,
            g.total,
            g.covered,
            pct(g.covered, g.total)
        ));
    }
    out.push(String::new());
    out.push("# per_cluster  -- ALLOCATION OF GATE EFFORT, the reason clustering earns".to_owned());
    out.push("#                 its place. Nobody chose this allocation; it accreted.".to_owned());
    let tot_gates = m.covered.max(1);
    for g in &m.per_cluster {
        out.push(format!(
            "{}: {{total: {}, covered: {}}}     # {:.1}% of the cluster, {:.1}% of all gate effort",
            g.name,
            g.total,
            g.covered,
            pct(g.covered, g.total),
            pct(g.covered, tot_gates)
        ));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// T2 pairing (G2.6), ported from scripts/lib/dogfood_coverage_gate.py.
// ---------------------------------------------------------------------------------------------

/// `N/M` or `N of M` as a ratio. The Python lookarounds `(?<![\d./])` and `(?![\d./])` are
/// applied by hand to each match.
static RATIO: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(\d+)\s*(?:/|\bof\b)\s*(\d+)").expect("RATIO compiles"));
static CLUSTER_FRAC: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)cluster[s\-]?[^,;|]*?\b(\d+)\s*(?:/|\bof\b)\s*(\d+)").expect("CLUSTER_FRAC")
});
static FEATURE_FRAC: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)feature[s\-]?[^,;|]*?\b(\d+)\s*(?:/|\bof\b)\s*(\d+)").expect("FEATURE_FRAC")
});
static CLUSTER_PCT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(\bclusters\b[^|]{0,30}?\d+(?:\.\d+)?\s*%|\d+(?:\.\d+)?\s*%[^|]{0,30}?\bclusters\b)",
    )
    .expect("CLUSTER_PCT compiles")
});
static PAIR_PRAGMA: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)t2-pairing[: ]*allow[ \t]*\(").expect("PAIR_PRAGMA compiles")
});
/// `name: 14` states one number and has no ratio to pair.
static SCALAR_DECL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^[\s\-]*[\w.\[\]"'`]+\s*[:=]\s*\d+\s*,?\s*$"#).expect("SCALAR_DECL compiles")
});

fn denominators(text: &str) -> Vec<usize> {
    RATIO
        .captures_iter(text)
        .filter_map(|c| {
            let whole = c.get(0)?;
            let before = text[..whole.start()].chars().next_back();
            let after = text[whole.end()..].chars().next();
            let blocked =
                |ch: Option<char>| ch.is_some_and(|x| x.is_ascii_digit() || x == '.' || x == '/');
            if blocked(before) || blocked(after) {
                return None;
            }
            c.get(2)?.as_str().parse::<usize>().ok()
        })
        .collect()
}

/// Whether the line states a cluster-level ratio: the denominator is the cluster count, the
/// count sits beside the word, or a fraction or percentage is attached to the plural word.
pub fn states_cluster_ratio(line: &str, n_clusters: usize) -> bool {
    if n_clusters > 0 && denominators(line).contains(&n_clusters) {
        return true;
    }
    if n_clusters > 0 {
        let beside = format!(
            r"(?i)(\b{n}\b[^|]{{0,20}}?\bclusters\b|\bclusters\b[^|]{{0,20}}?\b{n}\b)",
            n = n_clusters
        );
        if Regex::new(&beside).is_ok_and(|re| re.is_match(line)) {
            return true;
        }
    }
    CLUSTER_FRAC.is_match(line) || CLUSTER_PCT.is_match(line)
}

/// Whether the line states the feature-level ratio beside it.
pub fn states_feature_ratio(line: &str, n_features: usize) -> bool {
    (n_features > 0 && denominators(line).contains(&n_features)) || FEATURE_FRAC.is_match(line)
}

/// T2: every line stating a cluster-level ratio also states the feature-level one. Returns the
/// findings (empty means admissible). The `where_` label `"the per-cluster report"` also turns
/// on the vacuity guard, as in the Python.
pub fn enforce_pairing(
    lines: &[String],
    n_clusters: usize,
    n_features: usize,
    where_: &str,
) -> Vec<String> {
    let mut offenders: Vec<&str> = Vec::new();
    let mut seen = false;
    for ln in lines {
        if SCALAR_DECL.is_match(ln) || !states_cluster_ratio(ln, n_clusters) {
            continue;
        }
        seen = true;
        if states_feature_ratio(ln, n_features) || PAIR_PRAGMA.is_match(ln) {
            continue;
        }
        offenders.push(ln);
    }
    if !offenders.is_empty() {
        let shown: Vec<String> = offenders
            .iter()
            .take(10)
            .map(|ln| format!("        | {}", ln.trim_end()))
            .collect();
        return vec![format!(
            "G2.6 T2 FAIL ({where_}): {} line(s) state a CLUSTER-level ratio with no FEATURE-level \
             ratio beside it. One gate in a 95-member cluster is 1%, not \"covered\"; reporting the \
             proxy alone is how a coverage gate becomes theatre while looking stricter than \
             before:\n{}",
            offenders.len(),
            shown.join("\n")
        )];
    }
    if !seen && where_ == "the per-cluster report" {
        return vec![
            "G2.6 T2 FAIL: the per-cluster report emitted no cluster-level ratio at all, so the \
             pairing rule checked nothing. An empty report is not a satisfied one."
                .to_owned(),
        ];
    }
    Vec::new()
}

// ---------------------------------------------------------------------------------------------
// The contract splice.
// ---------------------------------------------------------------------------------------------

fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

/// A scalar derived row: where it is, the text before its value, its value, and its tail
/// (the spacing and any trailing comment, which are prose and are kept).
struct Scalar {
    idx: usize,
    head: String,
    value: String,
    tail: String,
}

/// A `key: {total: T, covered: C}` row.
#[derive(Clone)]
struct MapRow {
    idx: usize,
    head: String,
    key: String,
    total: usize,
    covered: usize,
    tail: String,
}

/// `{total: T, covered: C}`, the body between the braces.
fn parse_map_body(body: &str) -> Option<(usize, usize)> {
    let (t, c) = body.split_once(',')?;
    let total = t.trim().strip_prefix("total:")?.trim().parse().ok()?;
    let covered = c.trim().strip_prefix("covered:")?.trim().parse().ok()?;
    Some((total, covered))
}

/// Re-derive the contract's `baselines:` block from `m`.
///
/// Returns the spliced text and the drift: one entry per derived row whose value differs, or
/// per layout difference. An empty drift with unchanged text is a contract that matches.
pub fn splice(text: &str, m: &Metrics) -> Result<(String, Vec<String>), String> {
    let lines: Vec<String> = text.split('\n').map(str::to_owned).collect();
    let (base, end) = baselines_block(&lines)?;
    let parsed = parse_block(&lines, base, end)?;
    let mut drift: Vec<String> = Vec::new();
    let repl = scalar_replacements(m, &parsed.scalars, &mut drift)?;
    let runs = map_runs(m, &parsed.maps, &mut drift)?;
    // `drift` is value drift only, as the Python `--check` judged it. A layout difference (rows
    // in a hand order) is not drift; `--write` reorders the rows into printer order.
    Ok((assemble(&lines, &runs, &repl), drift))
}

/// The line numbers of the `  baselines:` header and of the first line after its block.
fn baselines_block(lines: &[String]) -> Result<(usize, usize), String> {
    let base = lines
        .iter()
        .position(|l| l.trim_end() == "  baselines:")
        .ok_or_else(|| "contract has no `  baselines:` block".to_owned())?;
    let end = lines[base + 1..]
        .iter()
        .position(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with('#') && indent_of(l) <= 2
        })
        .map_or(lines.len(), |p| base + 1 + p);
    Ok((base, end))
}

/// The derived rows found in the block, by section and key.
#[derive(Default)]
struct Parsed {
    scalars: HashMap<(String, String), Scalar>,
    maps: BTreeMap<String, Vec<MapRow>>,
}

fn skip_line(line: &str) -> bool {
    line.trim().is_empty() || line.trim_start().starts_with('#')
}

fn parse_block(lines: &[String], base: usize, end: usize) -> Result<Parsed, String> {
    let mut parsed = Parsed::default();
    let mut section = String::new();
    for (i, line) in lines.iter().enumerate().take(end).skip(base + 1) {
        if skip_line(line) {
            continue;
        }
        let ind = indent_of(line);
        let Some((key, rest)) = line[ind..].split_once(':') else {
            continue;
        };
        if ind == 4 {
            section = key.trim().to_owned();
        } else if ind == 6 {
            parse_row(&mut parsed, &section, i, line, key, rest)?;
        }
    }
    Ok(parsed)
}

/// One row at the derived indent: a `{total, covered}` map or a scalar.
fn parse_row(
    parsed: &mut Parsed,
    section: &str,
    i: usize,
    line: &str,
    key: &str,
    rest: &str,
) -> Result<(), String> {
    let key = key.trim();
    let after = rest.trim_start();
    let head = line[..line.len() - after.len()].to_owned();
    if after.starts_with('{') {
        let row = map_row(i, head, section, key, after)?;
        parsed.maps.entry(section.to_owned()).or_default().push(row);
    } else {
        parsed
            .scalars
            .insert((section.to_owned(), key.to_owned()), scalar(i, head, after));
    }
    Ok(())
}

fn map_row(
    idx: usize,
    head: String,
    section: &str,
    key: &str,
    after: &str,
) -> Result<MapRow, String> {
    let close = after
        .find('}')
        .ok_or_else(|| format!("baselines.{section}.{key}: unterminated `{{` row"))?;
    let (total, covered) = parse_map_body(&after[1..close]).ok_or_else(|| {
        format!("baselines.{section}.{key}: row is not `{{total: T, covered: C}}`")
    })?;
    Ok(MapRow {
        idx,
        head,
        key: key.to_owned(),
        total,
        covered,
        tail: after[close + 1..].to_owned(),
    })
}

fn scalar(idx: usize, head: String, after: &str) -> Scalar {
    let hash = after.find('#').unwrap_or(after.len());
    let value = after[..hash].trim_end();
    let tail = after[value.len()..].to_owned();
    Scalar {
        idx,
        head,
        value: value.to_owned(),
        tail,
    }
}

/// The twelve scalar rows the report derives, as `(section, key, wanted value)`.
fn wanted_scalars(m: &Metrics) -> [(&'static str, &'static str, String); 12] {
    [
        ("overall", "rows", m.rows.to_string()),
        ("overall", "covered", m.covered.to_string()),
        ("overall", "ratio", format!("{:.4}", ratio(m))),
        ("overall", "binaries", m.binaries.to_string()),
        (
            "overall",
            "binaries_at_zero_coverage",
            m.binaries_at_zero.to_string(),
        ),
        ("overall", "clusters", m.clusters.to_string()),
        (
            "overall",
            "clusters_at_zero_coverage",
            m.clusters_at_zero.to_string(),
        ),
        ("per_cluster", "clusters", m.clusters.to_string()),
        (
            "per_cluster",
            "clusters_at_zero_coverage",
            m.clusters_at_zero.to_string(),
        ),
        (
            "hardware_provenance",
            "unknown",
            m.unknown_hardware.to_string(),
        ),
        (
            "confidence",
            "low_and_uncovered",
            m.low_and_uncovered.to_string(),
        ),
        (
            "broken_and_ungated",
            "count",
            m.broken_and_ungated.to_string(),
        ),
    ]
}

/// The replacement text per line index, for the scalar rows.
fn scalar_replacements(
    m: &Metrics,
    scalars: &HashMap<(String, String), Scalar>,
    drift: &mut Vec<String>,
) -> Result<HashMap<usize, String>, String> {
    let mut repl = HashMap::new();
    for (sec, key, want) in wanted_scalars(m) {
        let s = scalars
            .get(&(sec.to_owned(), key.to_owned()))
            .ok_or_else(|| format!("baselines.{sec}.{key}: no derived row in the contract"))?;
        if s.value != want {
            drift.push(format!("{sec}.{key}: {} -> {want}", s.value));
        }
        repl.insert(s.idx, format!("{}{want}{}", s.head, s.tail));
    }
    Ok(repl)
}

/// The contiguous span `(first, last)` of line indices a section's map rows occupy.
fn contiguous_span(sec: &str, have: &[MapRow]) -> Result<(usize, usize), String> {
    let (Some(first), Some(last)) = (have.first(), have.last()) else {
        return Err(format!("baselines.{sec}: no derived rows in the contract"));
    };
    if have.windows(2).any(|w| w[1].idx != w[0].idx + 1) {
        return Err(format!("baselines.{sec}: derived rows are not contiguous"));
    }
    Ok((first.idx, last.idx))
}

/// The rewritten rows of one section, in printer order; drift for each value or layout change.
fn map_lines(sec: &str, wants: &[Group], have: &[MapRow], drift: &mut Vec<String>) -> Vec<String> {
    let mut new_lines = Vec::with_capacity(wants.len());
    for w in wants {
        let body = format!("{{total: {}, covered: {}}}", w.total, w.covered);
        match have.iter().find(|h| h.key == w.name) {
            Some(h) => {
                if (h.total, h.covered) != (w.total, w.covered) {
                    drift.push(format!("{sec} {} -> {body}", w.name));
                }
                new_lines.push(format!("{}{body}{}", h.head, h.tail));
            }
            None => {
                drift.push(format!("{sec} {} -> {body}", w.name));
                new_lines.push(format!("      {}: {body}", w.name));
            }
        }
    }
    for h in have {
        if !wants.iter().any(|w| w.name == h.key) {
            drift.push(format!("{sec} {} -> (no ledger row)", h.key));
        }
    }
    new_lines
}

/// The replacement runs of the three map sections, keyed by their first line index.
fn map_runs(
    m: &Metrics,
    maps: &BTreeMap<String, Vec<MapRow>>,
    drift: &mut Vec<String>,
) -> Result<BTreeMap<usize, (usize, Vec<String>)>, String> {
    let sections: [(&str, &[Group]); 3] = [
        ("per_binary", &m.per_binary),
        ("per_band", &m.per_band),
        ("per_cluster", &m.per_cluster),
    ];
    let mut runs = BTreeMap::new();
    for (sec, wants) in sections {
        let have = maps.get(sec).cloned().unwrap_or_default();
        let (first, last) = contiguous_span(sec, &have)?;
        let new_lines = map_lines(sec, wants, &have, drift);
        runs.insert(first, (last, new_lines));
    }
    Ok(runs)
}

/// The output lines: every original line, with each scalar line and each map run replaced.
fn assemble(
    lines: &[String],
    runs: &BTreeMap<usize, (usize, Vec<String>)>,
    repl: &HashMap<usize, String>,
) -> String {
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        if let Some((last, new_lines)) = runs.get(&i) {
            out.extend(new_lines.iter().cloned());
            i = last + 1;
            continue;
        }
        out.push(repl.get(&i).cloned().unwrap_or_else(|| lines[i].clone()));
        i += 1;
    }
    out.join("\n")
}

// ---------------------------------------------------------------------------------------------
// The three modes.
// ---------------------------------------------------------------------------------------------

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Run one mode over the ledger at `csv_path` and the contract at `contract_path`.
pub fn run(mode: Mode, csv_path: &Path, contract_path: &Path) -> Outcome {
    let rows = match read(csv_path).and_then(|t| load(&t)) {
        Ok(rows) => rows,
        Err(reason) => return refused(2, reason),
    };
    let m = compute(&rows);
    let lines = report_lines(&m);
    let findings = enforce_pairing(&lines, m.clusters, m.rows, "dogfood-baseline output");
    let stdout = render(&lines, &findings);
    let paired = findings.is_empty();
    let code = u8::from(!paired);
    match mode {
        Mode::Print => Outcome {
            stdout,
            code,
            stderr: String::new(),
        },
        Mode::Check => check_mode(stdout, code, &m, contract_path),
        Mode::Write => write_mode(stdout, paired, &m, contract_path),
    }
}

fn refused(code: u8, stderr: String) -> Outcome {
    Outcome {
        stdout: String::new(),
        code,
        stderr,
    }
}

/// The report lines and the pairing findings, one per line.
fn render(lines: &[String], findings: &[String]) -> String {
    let mut stdout = String::new();
    for l in lines.iter().chain(findings) {
        let _ = writeln!(stdout, "{l}");
    }
    stdout
}

/// `--check`: the drift between the contract's derived rows and the ledger.
fn check_mode(mut stdout: String, code: u8, m: &Metrics, contract_path: &Path) -> Outcome {
    stdout.push('\n');
    let drift = match read(contract_path).and_then(|t| splice(&t, m)) {
        Ok((_, drift)) => drift,
        Err(reason) => {
            return Outcome {
                stdout,
                code: 2,
                stderr: reason,
            }
        }
    };
    if drift.is_empty() {
        stdout.push_str("CHECK PASSED: every baseline in the contract matches the ledger.\n");
        return Outcome {
            stdout,
            code,
            stderr: String::new(),
        };
    }
    stdout.push_str("CONTRACT DRIFT -- the ledger no longer matches the committed baseline:\n");
    for d in &drift {
        let _ = writeln!(stdout, "    {d}");
    }
    Outcome {
        stdout,
        code: 1,
        stderr: String::new(),
    }
}

/// `--write`: refuses on a pairing failure, else rewrites the contract's derived rows.
fn write_mode(stdout: String, paired: bool, m: &Metrics, contract_path: &Path) -> Outcome {
    if !paired {
        return Outcome {
            stdout,
            code: 1,
            stderr: "refusing to write: the report fails the T2 pairing rule".to_owned(),
        };
    }
    match rewrite_contract(m, contract_path) {
        Ok(None) => Outcome {
            stdout: String::new(),
            code: 0,
            stderr: format!(
                "dogfood-baseline: {} already matches the ledger; nothing to write",
                contract_path.display()
            ),
        },
        Ok(Some(changes)) => Outcome {
            stdout: String::new(),
            code: 0,
            stderr: format!(
                "dogfood-baseline: rewrote the derived rows in {} ({changes} value change(s))",
                contract_path.display()
            ),
        },
        Err(reason) => refused(2, reason),
    }
}

/// `Ok(None)` when the contract already matches; `Ok(Some(n))` when it was written with `n`
/// value changes.
fn rewrite_contract(m: &Metrics, contract_path: &Path) -> Result<Option<usize>, String> {
    let text = read(contract_path)?;
    let (new_text, drift) = splice(&text, m)?;
    if new_text == text {
        return Ok(None);
    }
    std::fs::write(contract_path, &new_text)
        .map_err(|e| format!("{}: {e}", contract_path.display()))?;
    Ok(Some(drift.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEDGER: &str = "\
binary,feature,quality_1_10,verified_hardware,top_competitor,in_dogfood_skill,cluster_id,cluster_label,evidence_path,confidence
apr,a,3,CPU,x,yes,1,alpha,p,high
apr,b,6,UNKNOWN,x,no,1,alpha,p,low
aprender-x,c,9,CPU,x,yes,2,beta,p,low
aprender-x,d,4,CPU,x,no,2,beta,p,high
";

    fn full() -> Metrics {
        compute(&load(LEDGER).expect("sample ledger loads"))
    }

    /// A contract whose `baselines:` block carries every derived row for `m`, plus prose and a
    /// `command:` line that the splice must leave alone.
    fn contract_for(m: &Metrics) -> String {
        let group = |gs: &[Group]| -> String {
            gs.iter()
                .map(|g| {
                    format!(
                        "      {}: {{total: {}, covered: {}}}     # kept comment\n",
                        g.name, g.total, g.covered
                    )
                })
                .collect()
        };
        format!(
            "metadata:\n  x: 1\n  baselines:\n    overall:\n      command: \"python3 x  # section: totals\"\n      rows: {rows}\n      covered: {covered}\n      ratio: {ratio:.4}            # {covered}/{rows} -- prose stays\n      binaries: {binaries}\n      binaries_at_zero_coverage: {bz}\n      clusters: {clusters}\n      clusters_at_zero_coverage: {cz}\n    per_binary:\n      command: \"x\"\n      note: >\n        rows: 999 is prose and stays\n{pb}    per_band:\n{pband}    per_cluster:\n      clusters: {clusters}\n      clusters_at_zero_coverage: {cz}\n{pc}    hardware_provenance:\n      unknown: {unk}\n    confidence:\n      low_and_uncovered: {low}\n    broken_and_ungated:\n      count: {brk}\nequations:\n  y: 2\n",
            rows = m.rows,
            covered = m.covered,
            ratio = ratio(m),
            binaries = m.binaries,
            bz = m.binaries_at_zero,
            clusters = m.clusters,
            cz = m.clusters_at_zero,
            pb = group(&m.per_binary),
            pband = group(&m.per_band),
            pc = group(&m.per_cluster),
            unk = m.unknown_hardware,
            low = m.low_and_uncovered,
            brk = m.broken_and_ungated,
        )
    }

    #[test]
    fn print_report_states_each_derived_number() {
        let lines = report_lines(&full());
        for want in [
            "rows: 4",
            "covered: 2",
            "ratio: 0.5000            # 2/4 -- 50.0%",
            "binaries: 2",
            "binaries_at_zero_coverage: 0",
            "clusters: 2",
            "# clusters gated 2/2, features gated 2/4",
            "unknown_hardware: 1",
            "low_and_uncovered: 1",
            "broken_and_ungated: 1",
            "apr: {total: 2, covered: 1}",
            "q3_4: {total: 2, covered: 1}     # 50.0%",
            "alpha: {total: 2, covered: 1}     # 50.0% of the cluster, 50.0% of all gate effort",
        ] {
            assert!(
                lines.iter().any(|l| l == want),
                "missing `{want}` in {lines:#?}"
            );
        }
    }

    /// Frozen golden: the full stdout of the deleted `scripts/dogfood_baseline.py` (as it stood
    /// on main, run with `python3 -I scripts/dogfood_baseline.py` over `LEDGER` as
    /// docs/audits/surface_audit.csv), byte for byte. Every spacing, column, band and sort
    /// choice is pinned; `any()` membership checks above cannot see those.
    const PY_GOLDEN: &str = "\
# totals
rows: 4
covered: 2
ratio: 0.5000            # 2/4 -- 50.0%
binaries: 2
binaries_at_zero_coverage: 0
clusters: 2
clusters_at_zero_coverage: 0
# clusters gated 2/2, features gated 2/4
unknown_hardware: 1
low_and_uncovered: 1
broken_and_ungated: 1

# per_binary
apr: {total: 2, covered: 1}
aprender-x: {total: 2, covered: 1}

# per_band
q1_2: {total: 0, covered: 0}     # 0.0%
q3_4: {total: 2, covered: 1}     # 50.0%
q5_6: {total: 1, covered: 0}     # 0.0%
q7_8: {total: 0, covered: 0}     # 0.0%
q9_10: {total: 1, covered: 1}     # 100.0%

# per_cluster  -- ALLOCATION OF GATE EFFORT, the reason clustering earns
#                 its place. Nobody chose this allocation; it accreted.
alpha: {total: 2, covered: 1}     # 50.0% of the cluster, 50.0% of all gate effort
beta: {total: 2, covered: 1}     # 50.0% of the cluster, 50.0% of all gate effort
";

    /// Mutation that turns it red: change any space in a format string in `report_lines`
    /// (e.g. the 5 spaces before a band's `# 0.0%`), or swap the per_binary sort order.
    #[test]
    fn print_report_is_byte_identical_to_the_python_golden() {
        let lines = report_lines(&full());
        assert_eq!(render(&lines, &[]), PY_GOLDEN);
    }

    #[test]
    fn check_passes_on_a_contract_that_matches() {
        let m = full();
        let (new_text, drift) = splice(&contract_for(&m), &m).expect("splices");
        assert!(drift.is_empty(), "unexpected drift: {drift:?}");
        assert_eq!(new_text, contract_for(&m));
    }

    #[test]
    fn check_fails_on_a_drifted_row() {
        let m = full();
        let stale = contract_for(&m).replace("rows: 4", "rows: 5");
        let (_, drift) = splice(&stale, &m).expect("splices");
        assert_eq!(drift, vec!["overall.rows: 5 -> 4".to_owned()]);
    }

    #[test]
    fn write_splices_derived_rows_and_keeps_prose() {
        let m = full();
        let stale_m = compute(&load(LEDGER).expect("loads")[..2]);
        let stale = contract_for(&stale_m);
        let (new_text, drift) = splice(&stale, &m).expect("splices");
        assert!(!drift.is_empty());
        assert!(
            new_text.contains("aprender-x: {total: 2, covered: 1}"),
            "{new_text}"
        );
        assert!(new_text.contains("rows: 4\n"));
        assert!(new_text.contains("rows: 999 is prose and stays"));
        assert!(new_text.contains("command: \"python3 x  # section: totals\""));
        // The fixture was built from the 2-row ledger, so its prose says 1/2; prose is kept.
        assert!(new_text.contains("# 1/2 -- prose stays"));
    }

    #[test]
    fn write_is_idempotent() {
        let m = full();
        let stale = contract_for(&compute(&load(LEDGER).expect("loads")[..2]));
        let (once, _) = splice(&stale, &m).expect("splices");
        let (twice, drift) = splice(&once, &m).expect("splices");
        assert_eq!(once, twice);
        assert!(drift.is_empty());
    }

    #[test]
    fn malformed_inputs_are_refused() {
        let m = full();
        assert!(
            splice("equations:\n  y: 2\n", &m).is_err(),
            "no baselines block"
        );
        let bad_row = contract_for(&m).replace("apr: {total:", "apr: {tota:");
        assert!(splice(&bad_row, &m).is_err(), "malformed map row");
        let no_band: String = contract_for(&m)
            .lines()
            .filter(|l| !(l.starts_with("      q") && l.contains(": {total:")))
            .map(|l| format!("{l}\n"))
            .collect();
        assert!(
            splice(&no_band, &m).is_err(),
            "per_band with no rows to anchor"
        );
        let missing_scalar = contract_for(&m).replace("      unknown: 1\n", "");
        assert!(splice(&missing_scalar, &m).is_err(), "missing scalar row");
    }

    #[test]
    fn ledger_loading_refuses_bad_input() {
        assert!(load("").is_err(), "empty");
        assert!(load("binary,feature\n").is_err(), "missing columns");
        let short = LEDGER.replace("apr,a,3,CPU,x,yes,1,alpha,p,high", "apr,a,3");
        assert!(load(&short).is_err(), "short record");
        let nonint = LEDGER.replace(",3,CPU", ",three,CPU");
        assert!(load(&nonint).is_err(), "quality not an integer");
        let open = format!("{LEDGER}apr,\"open,1,CPU,x,yes,1,alpha,p,high\n");
        assert!(load(&open).is_err(), "unterminated quote");
    }

    #[test]
    fn csv_quoting_keeps_commas_inside_fields() {
        let rows = parse_csv("a,\"b,c\",\"d\"\"e\"\n").expect("parses");
        assert_eq!(rows, vec![vec!["a", "b,c", "d\"e"]]);
    }

    #[test]
    fn pairing_refuses_a_cluster_ratio_with_no_feature_ratio() {
        let bad = vec!["# 5 of 14 clusters gated: 35.7%".to_owned()];
        assert_eq!(enforce_pairing(&bad, 14, 931, "t").len(), 1);
        let paired = vec!["# 5/14 clusters, 144/931 features".to_owned()];
        assert!(enforce_pairing(&paired, 14, 931, "t").is_empty());
        let pragma =
            vec!["# 5 of 14 clusters t2-pairing: allow (the count is the point)".to_owned()];
        assert!(enforce_pairing(&pragma, 14, 931, "t").is_empty());
    }

    #[test]
    fn pairing_vacuity_guard_applies_to_the_gate_report_only() {
        let none = vec!["rows: 4".to_owned()];
        assert_eq!(
            enforce_pairing(&none, 14, 931, "the per-cluster report").len(),
            1
        );
        assert!(enforce_pairing(&none, 14, 931, "dogfood-baseline output").is_empty());
    }

    #[test]
    fn denominators_respect_the_lookarounds() {
        assert_eq!(denominators("1/2/3"), Vec::<usize>::new());
        assert_eq!(denominators("144 of 931"), vec![931]);
        assert_eq!(denominators("x 1.5/2"), Vec::<usize>::new());
    }

    #[test]
    fn splice_keeps_a_new_row_in_printer_order_with_no_comment() {
        // The ledger gains a binary the contract does not carry yet: the run is rebuilt in
        // printer order and the new row carries no tail.
        let m = full();
        let stale = contract_for(&compute(&load(LEDGER).expect("loads")[..2]));
        let (new_text, _) = splice(&stale, &m).expect("splices");
        let at = |s: &str| new_text.find(s).expect("row present");
        assert!(at("      apr: {total: 2") < at("      aprender-x: {total: 2, covered: 1}\n"));
        assert!(new_text.contains("      aprender-x: {total: 2, covered: 1}\n"));
    }

    #[test]
    fn the_committed_contract_matches_the_committed_ledger() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let o = run(Mode::Check, &root.join(CSV_PATH), &root.join(CONTRACT_PATH));
        assert_eq!(o.code, 0, "stdout:\n{}\nstderr:\n{}", o.stdout, o.stderr);
        assert!(o.stdout.contains("CHECK PASSED"));
    }

    #[test]
    fn unterminated_map_row_is_refused() {
        let m = full();
        let open = contract_for(&m).replacen("}     # kept comment", "     # kept comment", 1);
        assert!(splice(&open, &m).is_err(), "map row with no closing brace");
    }

    #[test]
    fn a_stray_line_between_map_rows_is_refused() {
        let m = full();
        let mut split = String::new();
        for l in contract_for(&m).lines() {
            split.push_str(l);
            split.push('\n');
            if l.starts_with("      q3_4: {") {
                split.push_str("      note: 1\n");
            }
        }
        assert!(splice(&split, &m).is_err(), "derived rows not contiguous");
    }

    #[test]
    fn csv_drops_blank_lines_and_crlf_endings() {
        let rows = parse_csv("a,b\r\n\r\nc,d").expect("parses");
        assert_eq!(rows, vec![vec!["a", "b"], vec!["c", "d"]]);
    }

    #[test]
    fn run_modes_refuse_missing_inputs_and_print_the_report() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let csv = root.join(CSV_PATH);
        let print = run(Mode::Print, &csv, Path::new(CONTRACT_PATH));
        assert_eq!(print.code, 0, "stderr:\n{}", print.stderr);
        assert!(print.stdout.contains("# totals"));
        let no_ledger = run(Mode::Print, Path::new("/nonexistent/ledger.csv"), &csv);
        assert_eq!(no_ledger.code, 2, "a missing ledger is a refusal");
        let no_contract = run(Mode::Write, &csv, Path::new("/nonexistent/contract.yaml"));
        assert_eq!(no_contract.code, 2, "a missing contract is a refusal");
        let no_check = run(Mode::Check, &csv, Path::new("/nonexistent/contract.yaml"));
        assert_eq!(no_check.code, 2, "check against a missing contract");
    }
}
