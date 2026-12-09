#![forbid(unsafe_code)]
//! aprender-bio: first-party bioinformatics formats and sequence kernels.

pub mod bai;
pub mod bam;
pub mod bcf;
pub mod bed;
pub mod bgzf;
pub mod cli_ops;
pub mod csi;
pub mod fasta;
pub mod fasta_index;
pub mod fastq;
pub mod featurizer;
pub mod gff;
pub mod gzi;
pub mod interval_overlap;
pub mod kmer;
pub mod minimizer;
pub mod pileup;
pub mod sam;
pub mod seq;
pub mod sequence_distance;
pub mod tbi;
pub mod variant_dosage;
pub mod vcf;

#[cfg(test)]
mod golden_manifest_tests;

/// Registry checks for `tables/refusal-codes.yaml` and `tables/lenient-rules.yaml`.
///
/// What `check_registry` proves, per format source (its string literals outside
/// comments and outside `#[cfg(test)] mod` blocks):
/// - a row marked `implemented` names a code that appears as a whole token inside
///   a string literal of that source, and a row marked `planned` does not;
/// - every code-shaped token with the format's prefix in those literals either
///   has a row or is named in that format's pinned `*_UNLISTED` set, and each
///   `*_UNLISTED` entry is emitted and has no row;
/// - rows are unique, carry all six keys, use the format's prefix, and use an
///   exit code from {4, 12, 15}.
///
/// It does not prove that a code is reachable at run time (a literal can sit in
/// dead code), that a `reason` or `planted_defect` text is true, that an exit code
/// means what the table says, or that the CLI returns it. Only the BED planted
/// defects and BED precedence claims are executed (see
/// `bed_planted_defects_are_refused_under_their_code` and
/// `bed_precedence_follows_the_order_the_header_states`).
#[cfg(test)]
mod refusal_registry_tests {
    use crate::bed::{self, BedRecord};
    use crate::cli_ops::{EXIT_INPUT_UNUSABLE, EXIT_REFUSED};
    use std::collections::BTreeSet;

    const REGISTRY: &str = include_str!("../tables/refusal-codes.yaml");
    const LENIENT: &str = include_str!("../tables/lenient-rules.yaml");
    /// Declared exit for writer refusals and unsupported versions. No source
    /// constant carries it, so the table is its only definition.
    const EXIT_WRITER_REFUSAL: u8 = 15;

    struct Source<'a> {
        format: &'a str,
        prefix: &'a str,
        text: &'a str,
        /// Codes the source emits that the table has no row for yet, pinned
        /// exactly: a new emitted code, a row added for one of these, or a source
        /// that stops emitting one, each fail the check.
        unlisted: &'a [&'a str],
    }

    // Codes each source emits that the table has no row for yet (see Source::unlisted).
    const SAM_UNLISTED: [&str; 38] = [
        "SAM_BOM",
        "SAM_COLUMN_COUNT",
        "SAM_CR",
        "SAM_DUPLICATE_HEADER_TAG",
        "SAM_DUPLICATE_PROGRAM",
        "SAM_DUPLICATE_READ_GROUP",
        "SAM_DUPLICATE_REFERENCE",
        "SAM_EMPTY_FIELD",
        "SAM_EMPTY_LINE",
        "SAM_FIELD_CONTROL",
        "SAM_HEADER_AFTER_ALIGNMENT",
        "SAM_INVALID_ALTERNATE_LOCUS",
        "SAM_INVALID_ALTERNATE_NAME",
        "SAM_INVALID_CIGAR",
        "SAM_INVALID_FLAG",
        "SAM_INVALID_FLOW_ORDER",
        "SAM_INVALID_GROUP_ORDER",
        "SAM_INVALID_HD_VERSION",
        "SAM_INVALID_HEADER_FIELD",
        "SAM_INVALID_HEADER_LINE",
        "SAM_INVALID_HEADER_TYPE",
        "SAM_INVALID_MAPQ",
        "SAM_INVALID_PLATFORM",
        "SAM_INVALID_PNEXT",
        "SAM_INVALID_POS",
        "SAM_INVALID_QNAME",
        "SAM_INVALID_QUAL",
        "SAM_INVALID_REFERENCE_LENGTH",
        "SAM_INVALID_REFERENCE_NAME",
        "SAM_INVALID_RNAME",
        "SAM_INVALID_RNEXT",
        "SAM_INVALID_SEQ",
        "SAM_INVALID_SORT_ORDER",
        "SAM_INVALID_SUB_SORT",
        "SAM_INVALID_TOPOLOGY",
        "SAM_MISSING_HEADER_TAG",
        "SAM_PROGRAM_CHAIN_LOOP",
        "SAM_UNKNOWN_PREVIOUS_PROGRAM",
    ];

    const FASTA_UNLISTED: [&str; 9] = [
        "FASTA_BOM",
        "FASTA_CONTROL_BYTE",
        "FASTA_EMPTY_HEADER",
        "FASTA_EMPTY_LINE",
        "FASTA_EMPTY_SEQUENCE",
        "FASTA_HEADER_EXPECTED",
        "FASTA_NON_ASCII",
        "FASTA_SEQUENCE_BYTE",
        "FASTA_WHITESPACE",
    ];

    const FASTQ_UNLISTED: [&str; 8] = [
        "FASTQ_BOM",
        "FASTQ_CONTROL_BYTE",
        "FASTQ_EMPTY_FIELD",
        "FASTQ_HEADER",
        "FASTQ_NON_ASCII",
        "FASTQ_RECORD_LINES",
        "FASTQ_SEQUENCE_BYTE",
        "FASTQ_WHITESPACE",
    ];

    const GFF_UNLISTED: [&str; 20] = [
        "GFF_BOM",
        "GFF_COLUMN_COUNT",
        "GFF_CR",
        "GFF_DUPLICATE_ATTRIBUTE",
        "GFF_EMPTY_FIELD",
        "GFF_EMPTY_LINE",
        "GFF_FASTA_UNSUPPORTED",
        "GFF_FIELD_CONTROL",
        "GFF_FIELD_WHITESPACE",
        "GFF_INVALID_ATTRIBUTE",
        "GFF_INVALID_DIRECTIVE",
        "GFF_INVALID_PHASE",
        "GFF_INVALID_SCORE",
        "GFF_INVALID_SEQID",
        "GFF_INVALID_STRAND",
        "GFF_INVALID_TYPE",
        "GFF_NON_ASCII",
        "GFF_NOT_ROUNDTRIP",
        "GFF_UNSUPPORTED_VERSION",
        "GFF_VERSION_MISSING",
    ];

    const VCF_UNLISTED: [&str; 26] = [
        "VCF_BOM",
        "VCF_CR",
        "VCF_DUPLICATE_ALT",
        "VCF_DUPLICATE_FILEFORMAT",
        "VCF_DUPLICATE_FILTER",
        "VCF_DUPLICATE_FORMAT",
        "VCF_DUPLICATE_ID",
        "VCF_DUPLICATE_INFO",
        "VCF_EMPTY_FIELD",
        "VCF_EMPTY_LINE",
        "VCF_FIELD_CONTROL",
        "VCF_FIELD_WHITESPACE",
        "VCF_FILEFORMAT_MISSING",
        "VCF_HEADER_COLUMNS",
        "VCF_HEADER_MISSING",
        "VCF_INVALID_ALT",
        "VCF_INVALID_ID",
        "VCF_INVALID_INFO",
        "VCF_INVALID_META",
        "VCF_INVALID_POS",
        "VCF_INVALID_QUAL",
        "VCF_INVALID_REF",
        "VCF_INVALID_SAMPLE",
        "VCF_MISPLACED_HEADER",
        "VCF_NON_ASCII",
        "VCF_NOT_ROUNDTRIP",
    ];

    const BGZF_UNLISTED: [&str; 14] = [
        "BGZF_BLOCK_OVERSIZE",
        "BGZF_BLOCK_SIZE",
        "BGZF_CRC",
        "BGZF_DEFLATE_BLOCK_TYPE",
        "BGZF_DEFLATE_CODE",
        "BGZF_DEFLATE_DISTANCE",
        "BGZF_DEFLATE_STORED_LEN",
        "BGZF_DEFLATE_TABLE",
        "BGZF_DEFLATE_TRAILING",
        "BGZF_DEFLATE_TRUNCATED",
        "BGZF_EXTRA_SUBFIELD",
        "BGZF_ISIZE",
        "BGZF_MAGIC",
        "BGZF_TRUNCATED",
    ];

    fn real_sources() -> Vec<Source<'static>> {
        vec![
            Source {
                format: "sam",
                prefix: "SAM_",
                text: include_str!("sam.rs"),
                unlisted: &SAM_UNLISTED,
            },
            Source {
                format: "fasta",
                prefix: "FASTA_",
                text: include_str!("fasta.rs"),
                unlisted: &FASTA_UNLISTED,
            },
            Source {
                format: "fastq",
                prefix: "FASTQ_",
                text: include_str!("fastq.rs"),
                unlisted: &FASTQ_UNLISTED,
            },
            Source {
                format: "gff3",
                prefix: "GFF_",
                text: include_str!("gff.rs"),
                unlisted: &GFF_UNLISTED,
            },
            Source {
                format: "vcf",
                prefix: "VCF_",
                text: include_str!("vcf.rs"),
                unlisted: &VCF_UNLISTED,
            },
            Source {
                format: "bed",
                prefix: "BED_",
                text: include_str!("bed.rs"),
                unlisted: &[],
            },
            Source {
                format: "bgzf",
                prefix: "BGZF_",
                text: include_str!("bgzf.rs"),
                unlisted: &BGZF_UNLISTED,
            },
        ]
    }

    fn is_ident(c: char) -> bool {
        c.is_ascii_alphanumeric() || c == '_'
    }

    /// Number of `#` of a raw-string opener at `i` (`#*"`), if there is one.
    fn raw_open(b: &[char], i: usize) -> Option<usize> {
        let hashes = b[i..].iter().take_while(|&&c| c == '#').count();
        (b.get(i + hashes) == Some(&'"')).then_some(hashes)
    }

    /// True when the `r` at `i` starts a raw string and is not the tail of an identifier.
    fn is_raw_start(b: &[char], i: usize) -> bool {
        i == 0 || !is_ident(b[i - 1]) || (b[i - 1] == 'b' && (i < 2 || !is_ident(b[i - 2])))
    }

    /// End of a `//` comment: the index of its newline.
    fn line_comment(b: &[char], mut i: usize) -> usize {
        while i < b.len() && b[i] != '\n' {
            i += 1;
        }
        i
    }

    /// End of a (nested) `/* */` comment that opens at `i`.
    fn block_comment(b: &[char], mut i: usize) -> usize {
        let mut depth = 0usize;
        while i < b.len() {
            match (b[i], b.get(i + 1).copied()) {
                ('/', Some('*')) => {
                    depth += 1;
                    i += 2;
                }
                ('*', Some('/')) => {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                }
                _ => i += 1,
            }
        }
        i
    }

    /// A raw string whose `r` is at `start` and which has `hashes` `#`.
    fn raw_string(b: &[char], start: usize, hashes: usize) -> (usize, String) {
        let mut i = start + 2 + hashes;
        let mut s = String::new();
        while i < b.len() {
            if b[i] == '"' && (0..hashes).all(|k| b.get(i + 1 + k) == Some(&'#')) {
                return (i + 1 + hashes, s);
            }
            s.push(b[i]);
            i += 1;
        }
        (i, s)
    }

    /// A `"` string whose opening quote is at `start`. An escape becomes a space.
    fn plain_string(b: &[char], start: usize) -> (usize, String) {
        let mut i = start + 1;
        let mut s = String::new();
        while i < b.len() && b[i] != '"' {
            if b[i] == '\\' {
                s.push(' ');
                i += 1;
            } else {
                s.push(b[i]);
            }
            i += 1;
        }
        (i + 1, s)
    }

    /// End of the char literal (or lifetime tick) at `i`.
    fn char_literal(b: &[char], i: usize) -> usize {
        let at = |k: usize| b.get(k).copied();
        if at(i + 1) == Some('\\') {
            let mut j = i + 3;
            while j < b.len() && b[j] != '\'' {
                j += 1;
            }
            j + 1
        } else if at(i + 2) == Some('\'') {
            i + 3
        } else {
            i + 1
        }
    }

    /// Consumes one comment, string literal, raw string literal or char literal
    /// at `i`, and any other character as a single step. Returns the next index
    /// and, for a string literal, its contents. An escape becomes a space, so
    /// `"\nSAM_X"` still yields the token `SAM_X`.
    fn step(b: &[char], i: usize) -> (usize, Option<String>) {
        let next = b.get(i + 1).copied();
        match b[i] {
            '/' if next == Some('/') => (line_comment(b, i), None),
            '/' if next == Some('*') => (block_comment(b, i), None),
            'r' if is_raw_start(b, i) => match raw_open(b, i + 1) {
                Some(hashes) => {
                    let (n, s) = raw_string(b, i, hashes);
                    (n, Some(s))
                }
                None => (i + 1, None),
            },
            '"' => {
                let (n, s) = plain_string(b, i);
                (n, Some(s))
            }
            '\'' => (char_literal(b, i), None),
            _ => (i + 1, None),
        }
    }

    fn skip_ws(b: &[char], mut i: usize) -> usize {
        while i < b.len() && b[i].is_whitespace() {
            i += 1;
        }
        i
    }

    fn word_at(b: &[char], i: usize, w: &str) -> bool {
        b[i..].starts_with(&w.chars().collect::<Vec<_>>())
    }

    /// Skips whitespace and an optional `pub` / `pub(...)`.
    fn skip_visibility(b: &[char], i: usize) -> usize {
        let mut i = skip_ws(b, i);
        if word_at(b, i, "pub") {
            i = skip_ws(b, i + 3);
            if b.get(i) == Some(&'(') {
                while i < b.len() && b[i] != ')' {
                    i += 1;
                }
                i = skip_ws(b, i + 1);
            }
        }
        i
    }

    /// Index of the `{` that opens the inline `mod` behind a `#[cfg(test)]`
    /// attribute that ended at `i`. Anything else behind the attribute is an
    /// error: it could hide production code.
    fn mod_body_start(b: &[char], i: usize) -> Result<usize, String> {
        let mut i = skip_visibility(b, i);
        if !(word_at(b, i, "mod") && b.get(i + 3).is_some_and(|c| c.is_whitespace())) {
            return Err("a #[cfg(test)] attribute does not open an inline mod".to_string());
        }
        while i < b.len() && b[i] != '{' {
            if b[i] == ';' {
                return Err("a #[cfg(test)] mod has no inline body".to_string());
            }
            i += 1;
        }
        Ok(i)
    }

    /// Index just past the `}` that closes the block opened at `i`.
    fn skip_braced(b: &[char], mut i: usize) -> Result<usize, String> {
        let mut depth = 0usize;
        while i < b.len() {
            match b[i] {
                '{' => {
                    depth += 1;
                    i += 1;
                }
                '}' => {
                    depth -= 1;
                    i += 1;
                    if depth == 0 {
                        return Ok(i);
                    }
                }
                _ => i = step(b, i).0,
            }
        }
        Err("a #[cfg(test)] mod is never closed".to_string())
    }

    /// Skips a `#[cfg(test)] mod name { ... }` whose attribute ended at `i`.
    fn skip_test_mod(b: &[char], i: usize) -> Result<usize, String> {
        skip_braced(b, mod_body_start(b, i)?)
    }

    /// Contents of every string literal outside comments and outside
    /// `#[cfg(test)] mod` blocks.
    fn string_literals(src: &str) -> Result<Vec<String>, String> {
        let b: Vec<char> = src.chars().collect();
        let mark: Vec<char> = "#[cfg(test)]".chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < b.len() {
            if b[i..].starts_with(&mark) {
                i = skip_test_mod(&b, i + mark.len())?;
                continue;
            }
            let (next, literal) = step(&b, i);
            out.extend(literal);
            i = next;
        }
        Ok(out)
    }

    /// Codes with `prefix` in the string literals of `full`'s production code. A
    /// leading `BIO_ERR_` is not part of the code.
    fn emitted_codes(full: &str, prefix: &str) -> Result<BTreeSet<String>, String> {
        let mut codes = BTreeSet::new();
        for literal in string_literals(full)? {
            for run in literal.split(|c: char| !is_ident(c)) {
                let run = run.strip_prefix("BIO_ERR_").unwrap_or(run);
                let shaped = run.len() > prefix.len()
                    && run.starts_with(prefix)
                    && run
                        .chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
                if shaped {
                    codes.insert(run.to_string());
                }
            }
        }
        Ok(codes)
    }

    #[derive(Default)]
    struct Row {
        code: String,
        format: String,
        exit_code: String,
        status: String,
        reason: String,
        planted_defect: String,
        /// Keys already seen in this row, whatever their value.
        seen: BTreeSet<String>,
    }

    /// Splits `- key: value` or `key: value`; a value may be double-quoted.
    fn split_field(t: &str) -> Option<(bool, &str, String)> {
        let (item, body) = match t.strip_prefix("- ") {
            Some(body) => (true, body),
            None => (false, t),
        };
        let (key, value) = body.split_once(": ")?;
        let value = value
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .unwrap_or(value);
        Some((item, key, value.to_string()))
    }

    fn field_mut<'r>(row: &'r mut Row, key: &str) -> Option<&'r mut String> {
        match key {
            "code" => Some(&mut row.code),
            "format_or_kernel" => Some(&mut row.format),
            "exit_code" => Some(&mut row.exit_code),
            "status" => Some(&mut row.status),
            "reason" => Some(&mut row.reason),
            "planted_defect" => Some(&mut row.planted_defect),
            _ => None,
        }
    }

    fn apply_field(
        rows: &mut Vec<Row>,
        item: bool,
        key: &str,
        value: String,
    ) -> Result<(), String> {
        if item {
            if key != "code" {
                return Err(format!("a row must open with `code`, not {key:?}"));
            }
            rows.push(Row::default());
        }
        let row = rows
            .last_mut()
            .ok_or_else(|| "key before any row".to_string())?;
        if !row.seen.insert(key.to_string()) {
            return Err(format!("key {key:?} repeated in one row"));
        }
        let field = field_mut(row, key).ok_or_else(|| format!("unknown key {key:?}"))?;
        *field = value;
        Ok(())
    }

    fn parse_rows(registry: &str) -> Result<Vec<Row>, String> {
        let mut rows: Vec<Row> = Vec::new();
        let mut in_codes = false;
        for (n, line) in registry.lines().enumerate() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            if t == "codes:" && !in_codes {
                in_codes = true;
                continue;
            }
            let at = format!("line {}", n + 1);
            if !in_codes {
                return Err(format!("{at}: expected `codes:` before any row"));
            }
            let (item, key, value) =
                split_field(t).ok_or_else(|| format!("{at}: not a `key: value` line: {t}"))?;
            apply_field(&mut rows, item, key, value).map_err(|e| format!("{at}: {e}"))?;
        }
        Ok(rows)
    }

    type Emitted<'a> = Vec<(&'a str, BTreeSet<String>)>;

    fn emitted_for<'e>(emitted: &'e Emitted<'_>, format: &str) -> Option<&'e BTreeSet<String>> {
        emitted.iter().find(|(f, _)| *f == format).map(|(_, c)| c)
    }

    fn collect_emitted<'a>(sources: &'a [Source<'_>], problems: &mut Vec<String>) -> Emitted<'a> {
        let mut emitted = Vec::new();
        for s in sources {
            match emitted_codes(s.text, s.prefix) {
                Ok(codes) => emitted.push((s.format, codes)),
                Err(e) => problems.push(format!("{} source: {e}", s.format)),
            }
        }
        emitted
    }

    /// The row's status must agree with whether the source emits its code.
    fn check_status(row: &Row, codes: &BTreeSet<String>, problems: &mut Vec<String>) {
        let c = &row.code;
        match (row.status.as_str(), codes.contains(c)) {
            ("implemented", true) | ("planned", false) => {}
            ("implemented", false) => problems.push(format!(
                "{c}: marked implemented, no string literal in the {} source",
                row.format
            )),
            ("planned", true) => problems.push(format!(
                "{c}: marked planned, but the {} source emits it",
                row.format
            )),
            (other, _) => problems.push(format!("{c}: undefined status {other:?}")),
        }
    }

    /// Checks one row: keys, exit code, format, prefix and status.
    fn check_row(
        row: &Row,
        sources: &[Source<'_>],
        emitted: &Emitted<'_>,
        problems: &mut Vec<String>,
    ) {
        let c = &row.code;
        for (key, value) in [
            ("code", &row.code),
            ("format_or_kernel", &row.format),
            ("exit_code", &row.exit_code),
            ("status", &row.status),
            ("reason", &row.reason),
            ("planted_defect", &row.planted_defect),
        ] {
            if value.is_empty() {
                problems.push(format!("{c}: missing key {key}"));
            }
        }
        let allowed_exits = [EXIT_INPUT_UNUSABLE, EXIT_REFUSED, EXIT_WRITER_REFUSAL];
        match row.exit_code.parse::<u8>() {
            Ok(e) if allowed_exits.contains(&e) => {}
            _ => problems.push(format!(
                "{c}: exit_code {:?} is not one of 4, 12, 15",
                row.exit_code
            )),
        }
        let Some(source) = sources.iter().find(|s| s.format == row.format) else {
            problems.push(format!(
                "{c}: format_or_kernel {:?} has no source",
                row.format
            ));
            return;
        };
        if !c.starts_with(source.prefix) {
            problems.push(format!("{c}: does not start with {}", source.prefix));
        }
        if let Some(codes) = emitted_for(emitted, source.format) {
            check_status(row, codes, problems);
        }
    }

    /// Every code a source emits has a row or is pinned unlisted; every pinned
    /// entry is emitted and has no row.
    fn check_coverage(
        s: &Source<'_>,
        rows: &[Row],
        codes: &BTreeSet<String>,
        problems: &mut Vec<String>,
    ) {
        let listed = |code: &str| rows.iter().any(|r| r.format == s.format && r.code == code);
        for code in codes {
            if !listed(code) && !s.unlisted.contains(&code.as_str()) {
                problems.push(format!(
                    "{code}: emitted by the {} source, no row and not in its unlisted set",
                    s.format
                ));
            }
        }
        for code in s.unlisted {
            if listed(code) {
                problems.push(format!(
                    "{code}: in the {} unlisted set but has a row",
                    s.format
                ));
            } else if !codes.contains(*code) {
                problems.push(format!(
                    "{code}: in the {} unlisted set but the source does not emit it",
                    s.format
                ));
            }
        }
    }

    /// Every problem found; empty means the registry matches the sources.
    fn check_registry(registry: &str, sources: &[Source<'_>]) -> Vec<String> {
        let rows = match parse_rows(registry) {
            Ok(rows) => rows,
            Err(e) => return vec![format!("registry does not parse: {e}")],
        };
        let mut problems = Vec::new();
        let emitted = collect_emitted(sources, &mut problems);
        let mut seen = BTreeSet::new();
        for row in &rows {
            if !seen.insert(row.code.clone()) {
                problems.push(format!("{}: listed twice", row.code));
            }
            check_row(row, sources, &emitted, &mut problems);
        }
        for s in sources {
            if !rows.iter().any(|r| r.format == s.format) {
                problems.push(format!("format {} has no rows", s.format));
            }
            if let Some(codes) = emitted_for(&emitted, s.format) {
                check_coverage(s, &rows, codes, &mut problems);
            }
        }
        problems
    }

    fn has_problem(problems: &[String], needle: &str) -> bool {
        problems.iter().any(|p| p.contains(needle))
    }

    #[test]
    fn registry_matches_format_sources() {
        let problems = check_registry(REGISTRY, &real_sources());
        assert!(
            problems.is_empty(),
            "registry and sources disagree: {problems:#?}"
        );
        let rows = parse_rows(REGISTRY).expect("registry parses");
        assert!(
            rows.iter().any(|r| r.status == "planned"),
            "the planned branch must stay exercised"
        );
    }

    const SAM_SRC: &str = "fn f() { err(\"SAM_REAL\"); err(\"BIO_ERR_SAM_ALSO: x\"); }\n";

    fn fixture(rows: &str) -> String {
        format!("codes:\n{rows}")
    }

    fn row(code: &str, status: &str) -> String {
        format!(
            "  - code: {code}\n    format_or_kernel: sam\n    exit_code: 4\n    status: {status}\n    reason: r\n    planted_defect: p\n"
        )
    }

    fn sam(text: &str) -> Vec<Source<'_>> {
        sam_unlisted(text, &[])
    }

    fn sam_unlisted<'a>(text: &'a str, unlisted: &'a [&'a str]) -> Vec<Source<'a>> {
        vec![Source {
            format: "sam",
            prefix: "SAM_",
            text,
            unlisted,
        }]
    }

    #[test]
    fn checker_accepts_a_consistent_fixture() {
        let reg = fixture(&format!(
            "{}{}{}",
            row("SAM_REAL", "implemented"),
            row("SAM_ALSO", "implemented"),
            row("SAM_LATER", "planned")
        ));
        assert_eq!(check_registry(&reg, &sam(SAM_SRC)), Vec::<String>::new());
    }

    #[test]
    fn checker_fails_on_a_fabricated_implemented_row() {
        let reg = fixture(&format!(
            "{}{}{}",
            row("SAM_REAL", "implemented"),
            row("SAM_ALSO", "implemented"),
            row("SAM_FABRICATED", "implemented")
        ));
        let problems = check_registry(&reg, &sam(SAM_SRC));
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].starts_with("SAM_FABRICATED: marked implemented"),
            "{problems:?}"
        );
    }

    #[test]
    fn checker_ignores_codes_named_only_in_comments_or_tests() {
        let src = "// SAM_COMMENT\n/// SAM_DOC\n/* SAM_BLOCK /* SAM_NESTED */ SAM_BLOCK2 */\nfn f() { err(\"SAM_REAL\"); }\n#[cfg(test)]\nmod tests { fn t() { \"SAM_TESTONLY\"; } }\n";
        for dead in [
            "SAM_COMMENT",
            "SAM_DOC",
            "SAM_BLOCK",
            "SAM_NESTED",
            "SAM_BLOCK2",
            "SAM_TESTONLY",
        ] {
            let reg = fixture(&format!(
                "{}{}",
                row("SAM_REAL", "implemented"),
                row(dead, "implemented")
            ));
            let problems = check_registry(&reg, &sam(src));
            assert_eq!(problems.len(), 1, "{dead}: {problems:?}");
            assert!(
                problems[0].starts_with(&format!("{dead}: marked implemented")),
                "{problems:?}"
            );
        }
    }

    #[test]
    fn checker_fails_on_an_emitted_code_without_a_row() {
        let problems = check_registry(&fixture(&row("SAM_REAL", "implemented")), &sam(SAM_SRC));
        assert_eq!(
            problems,
            ["SAM_ALSO: emitted by the sam source, no row and not in its unlisted set"]
        );
    }

    #[test]
    fn unlisted_set_is_pinned_exactly() {
        let one_row = fixture(&row("SAM_REAL", "implemented"));
        let pinned = sam_unlisted(SAM_SRC, &["SAM_ALSO"]);
        assert_eq!(check_registry(&one_row, &pinned), Vec::<String>::new());
        let stale = sam_unlisted(SAM_SRC, &["SAM_ALSO", "SAM_GONE"]);
        assert_eq!(
            check_registry(&one_row, &stale),
            ["SAM_GONE: in the sam unlisted set but the source does not emit it"]
        );
        let both = fixture(&format!(
            "{}{}",
            row("SAM_REAL", "implemented"),
            row("SAM_ALSO", "implemented")
        ));
        assert_eq!(
            check_registry(&both, &pinned),
            ["SAM_ALSO: in the sam unlisted set but has a row"]
        );
    }

    #[test]
    fn checker_fails_when_an_emitted_row_is_downgraded_to_planned() {
        let reg = fixture(&format!(
            "{}{}",
            row("SAM_REAL", "implemented"),
            row("SAM_ALSO", "planned")
        ));
        assert_eq!(
            check_registry(&reg, &sam(SAM_SRC)),
            ["SAM_ALSO: marked planned, but the sam source emits it"]
        );
    }

    #[test]
    fn checker_fails_when_a_format_loses_all_rows() {
        let problems = check_registry("codes:\n", &sam(SAM_SRC));
        assert!(
            has_problem(&problems, "format sam has no rows"),
            "{problems:?}"
        );
    }

    #[test]
    fn checker_fails_on_malformed_rows() {
        let src = sam(SAM_SRC);
        let good = row("SAM_REAL", "implemented");
        let cases = [
            (format!("{good}{good}"), "SAM_REAL: listed twice"),
            (
                good.replace("exit_code: 4", "exit_code: 7"),
                "exit_code \"7\" is not one of 4, 12, 15",
            ),
            (
                good.replace("status: implemented", "status: done"),
                "undefined status \"done\"",
            ),
            (
                good.replace("format_or_kernel: sam", "format_or_kernel: cram"),
                "format_or_kernel \"cram\" has no source",
            ),
            (
                good.replace("SAM_REAL", "BED_REAL"),
                "does not start with SAM_",
            ),
            (format!("{good}    colour: red\n"), "unknown key \"colour\""),
            (
                format!("{good}    reason: again\n"),
                "key \"reason\" repeated",
            ),
            (
                good.replace("    reason: r\n", ""),
                "SAM_REAL: missing key reason",
            ),
            (
                good.replace("    reason: r\n", "    reason: \"\"\n"),
                "SAM_REAL: missing key reason",
            ),
            (
                good.replace("    reason: r\n", "    reason: \"\"\n    reason: x\n"),
                "key \"reason\" repeated",
            ),
            (
                format!("{good}    reason: \"\"\n"),
                "key \"reason\" repeated",
            ),
            (
                good.replace("- code: SAM_REAL", "- code: \"\""),
                "missing key code",
            ),
            (
                good.replace("    planted_defect: p\n", ""),
                "SAM_REAL: missing key planted_defect",
            ),
        ];
        for (rows, needle) in cases {
            let problems = check_registry(&fixture(&rows), &src);
            assert!(has_problem(&problems, needle), "{needle}: {problems:?}");
        }
        assert!(has_problem(
            &check_registry(&good, &src),
            "expected `codes:`"
        ));
    }

    #[test]
    fn checker_refuses_every_repeated_key_by_name() {
        let src = sam(SAM_SRC);
        let good = row("SAM_REAL", "implemented");
        for key in [
            "code",
            "format_or_kernel",
            "exit_code",
            "status",
            "reason",
            "planted_defect",
        ] {
            let want = format!("key \"{key}\" repeated");
            for dup in [format!("    {key}: x\n"), format!("    {key}: \"\"\n")] {
                let problems = check_registry(&fixture(&format!("{good}{dup}")), &src);
                assert!(has_problem(&problems, &want), "{key}: {problems:?}");
            }
        }
    }

    #[test]
    fn checker_refuses_an_unknown_key_by_name() {
        let src = sam(SAM_SRC);
        let reg = fixture(&format!("{}    owner: x\n", row("SAM_REAL", "implemented")));
        let problems = check_registry(&reg, &src);
        assert!(
            has_problem(&problems, "unknown key \"owner\""),
            "{problems:?}"
        );
    }

    #[test]
    fn checker_fails_when_the_test_marker_does_not_open_a_mod() {
        let src = "#[cfg(test)]\nfn helper() {}\nfn f() { err(\"SAM_REAL\"); }\n";
        let problems = check_registry(&fixture(&row("SAM_REAL", "implemented")), &sam(src));
        assert!(
            has_problem(&problems, "does not open an inline mod"),
            "{problems:?}"
        );
    }

    #[test]
    fn production_code_after_an_inner_test_mod_still_counts() {
        let src = "#[cfg(test)]\npub(super) mod tests { fn t() { \"SAM_IN_TEST\"; let _ = '{'; \"}\"; } }\nfn f() { err(\"SAM_REAL\"); }\n";
        let codes = emitted_codes(src, "SAM_").expect("scans");
        assert_eq!(codes.into_iter().collect::<Vec<_>>(), ["SAM_REAL"]);
    }

    #[test]
    fn scanner_handles_escapes_raw_strings_chars_and_lifetimes() {
        let src = "fn f<'a>(x: &'a str) { let _ = ('\"', '\\'', '\\n'); a(\"x\\nSAM_ESC\"); b(r#\"SAM_RAW \"q\" \"#); c(br\"SAM_BYTES\"); }\n";
        let codes = emitted_codes(src, "SAM_").expect("scans");
        let want: BTreeSet<String> = ["SAM_ESC", "SAM_RAW", "SAM_BYTES"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert_eq!(codes, want);
        let none = emitted_codes(
            "fn f() { a(\"SAM_lower\"); b(\"SAM_\"); c(\"XSAM_UP\"); }",
            "SAM_",
        )
        .expect("scans");
        assert!(none.is_empty(), "{none:?}");
    }

    #[test]
    fn exit_code_constants_match_the_declared_values() {
        assert_eq!(
            (EXIT_INPUT_UNUSABLE, EXIT_REFUSED, EXIT_WRITER_REFUSAL),
            (4, 12, 15)
        );
    }

    #[test]
    fn lenient_rules_table_is_empty() {
        let body: Vec<&str> = LENIENT
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();
        assert_eq!(
            body,
            ["rules: []"],
            "lenient-rules.yaml gained an entry: give the entry a test that executes its opt-in, then change this test"
        );
    }

    fn refusal(input: &str) -> String {
        bed::parse(input)
            .expect_err("planted defect must be refused")
            .to_string()
    }

    fn bed3(chrom: &str) -> BedRecord {
        BedRecord {
            chrom: chrom.to_string(),
            start: 1,
            end: 2,
            bed6: None,
        }
    }

    #[test]
    fn bed_planted_defects_are_refused_under_their_code() {
        let reserved = bed::format_bed(&[bed3("track")])
            .expect_err("reserved chrom")
            .to_string();
        let cases = [
            ("BED_END_BEFORE_START", refusal("chr1\t10\t5\n")),
            ("BED_SCORE_RANGE", refusal("chr1\t1\t2\tn\t1001\t+\n")),
            (
                "BED_COLUMN_COUNT",
                refusal("chr1\t1\t2\nchr1\t1\t2\tn\t5\t+\n"),
            ),
            ("BED_FIELD_WHITESPACE", refusal("chr1\t1\t2\ta b\t5\t+\n")),
            ("BED_FIELD_BOM", refusal("\u{feff}chr1\t1\t2\n")),
            ("BED_FIELD_CONTROL", refusal("track \u{1}x\n")),
            ("BED_EMPTY_FIELD", refusal("chr1\t\t2\n")),
            ("BED_COORD_NOT_INTEGER", refusal("chr1\t+5\t6\n")),
            ("BED_STRAND", refusal("chr1\t1\t2\tn\t5\tx\n")),
            ("BED_RESERVED_CHROM", reserved),
            ("BED_UNSUPPORTED_COLUMNS", refusal("chr1\t1\t2\tn\n")),
        ];
        let mut tested = BTreeSet::new();
        for (code, message) in &cases {
            assert!(
                message.starts_with(&format!("BIO_ERR_{code}: ")),
                "{code}: got {message}"
            );
            tested.insert((*code).to_string());
        }
        let registered: BTreeSet<String> = parse_rows(REGISTRY)
            .expect("registry parses")
            .into_iter()
            .filter(|r| r.format == "bed")
            .map(|r| r.code)
            .collect();
        assert_eq!(
            tested, registered,
            "every BED row needs a planted defect here, and no other"
        );
    }

    #[test]
    fn bed_precedence_follows_the_order_the_header_states() {
        let cases = [
            // A carriage return inside a line is a whitespace refusal, in a field or a header.
            ("chr1\t1\t2\ta\rb\t5\t+\n", "BED_FIELD_WHITESPACE"),
            ("#a\rb\n", "BED_FIELD_WHITESPACE"),
            ("a\r\u{feff}\n", "BED_FIELD_WHITESPACE"),
            // Other whitespace controls in a data field: whitespace wins over control.
            ("chr1\t1\t2\ta\u{b}b\t5\t+\n", "BED_FIELD_WHITESPACE"),
            ("chr1\t1\t2\ta\u{c}b\t5\t+\n", "BED_FIELD_WHITESPACE"),
            ("chr1\t1\t2\ta\u{1}b\t5\t+\n", "BED_FIELD_CONTROL"),
            // On a header line the control check has no whitespace check before it.
            ("#\u{b}\n", "BED_FIELD_CONTROL"),
            ("browser \u{c}\n", "BED_FIELD_CONTROL"),
            // A BOM on any line is refused before every field check and before the header control check.
            ("\u{feff}a b\t1\t2\n", "BED_FIELD_BOM"),
            ("#\u{feff}\u{1}\n", "BED_FIELD_BOM"),
            // Field order: empty, then whitespace, then control.
            ("chr1\t\t2\n", "BED_EMPTY_FIELD"),
            ("chr1\t1\t2\ta \u{1}\t5\t+\n", "BED_FIELD_WHITESPACE"),
        ];
        for (input, code) in cases {
            let message = refusal(input);
            assert!(
                message.starts_with(&format!("BIO_ERR_{code}: ")),
                "{input:?}: expected {code}, got {message}"
            );
        }
    }
}
