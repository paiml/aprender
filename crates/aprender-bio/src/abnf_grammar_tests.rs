#![forbid(unsafe_code)]
//! Included under `#[cfg(test)]` from `src/lib.rs`.
//! BIO-GRAMMAR-001: the ABNF files in `tables/grammars` are executed, not only read.
//!
//! * Every grammar parses, names no undefined rule and has no unreachable rule.
//! * The committed fixtures match each grammar's start rule and the reader accepts them.
//! * Every `semantic_rules` id in a grammar header has a witness: input that the grammar
//!   accepts and the reader refuses with `BIO_ERR_<id>`; the two id sets are equal.
//! * Row tables give two verdicts per input, this grammar's and the real reader's. A row
//!   where the two differ carries a note that says why; a row where they agree has none.
//! * Every header sentence about reader behaviour that is not a source citation has a row
//!   or a test below. A source citation is a pointer, not an executed check. The exception
//!   is the `message:` and `fixture:` text inside a `semantic_rules` block: it paraphrases
//!   the refusal and is backed only by the one witness input of that rule, not by a row for
//!   every input the paraphrase could cover.
//! * One test per line-structured format (BED, GFF3, SAM, VCF) takes complete lines of
//!   every line kind, derives candidate lines from them and requires each candidate to
//!   match at most one line-kind rule. Every kind is reached because each seed is required
//!   to match its own rule. The candidates are not every short string: see `candidates`.

mod matcher;
mod witnesses;

use crate::{bed, fasta, fasta_index, fastq, gff, sam, vcf};
use matcher::{semantic_ids, Grammar};
use std::collections::BTreeSet;
use witnesses::{gff_feature, gff_file, sam_with, vcf_file, vcf_rec, witnesses, SAM_REC};

const BED: &str = include_str!("../tables/grammars/bed.abnf");
const FAI: &str = include_str!("../tables/grammars/fai.abnf");
const FASTA: &str = include_str!("../tables/grammars/fasta.abnf");
const FASTQ: &str = include_str!("../tables/grammars/fastq.abnf");
const GFF3: &str = include_str!("../tables/grammars/gff3.abnf");
const SAM: &str = include_str!("../tables/grammars/sam.abnf");
const VCF: &str = include_str!("../tables/grammars/vcf.abnf");

fn load(source: &str) -> Grammar {
    Grammar::parse(source).expect("grammar parses")
}

fn strs(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

fn fixture(name: &str) -> String {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// One grammar with its start rule, fixture and reader (`Some(refusal text)` on refusal).
struct Format {
    name: &'static str,
    source: &'static str,
    start: &'static str,
    fixture: Option<&'static str>,
    read: fn(&str) -> Option<String>,
}

fn readers() -> Vec<Format> {
    let f = |name, source, start, fixture, read| Format {
        name,
        source,
        start,
        fixture,
        read,
    };
    vec![
        f("bed", BED, "bed-file", Some("tiny.bed"), |t| {
            bed::parse(t).err().map(|e| e.to_string())
        }),
        f("fai", FAI, "fai-file", None, |t| {
            fasta_index::read_fai(t.as_bytes())
                .err()
                .map(|e| format!("{e:?}"))
        }),
        f("fasta", FASTA, "fasta-file", Some("tiny.fa"), |t| {
            fasta::parse(t).err().map(|e| e.to_string())
        }),
        f("fastq", FASTQ, "fastq-file", Some("tiny.fq"), |t| {
            fastq::parse(t).err().map(|e| e.to_string())
        }),
        f("gff3", GFF3, "gff-file", Some("tiny.gff3"), |t| {
            gff::parse(t).err().map(|e| e.to_string())
        }),
        f("sam", SAM, "sam-file", Some("tiny.sam"), |t| {
            sam::parse(t).err().map(|e| e.to_string())
        }),
        f("vcf", VCF, "vcf-file", Some("tiny.vcf"), |t| {
            vcf::parse(t).err().map(|e| e.to_string())
        }),
    ]
}

fn format_named(name: &str) -> Format {
    match readers().into_iter().find(|f| f.name == name) {
        Some(f) => f,
        None => panic!("no format named {name}"),
    }
}

#[test]
fn matcher_follows_rfc_5234_and_7405() {
    let g = load("a = %s\"Ab\"\nb = \"Ab\"\nr = 2*3\"x\"\ne = 2\"y\"\np = \"a\" \"b\" / \"c\"\nq = *\"a\" \"a\"\nh = %x41-43 [ HEXDIG ]\nc = \"a\"\n    \"b\" ; tail\n");
    assert!(g.accepts("a", "Ab") && !g.accepts("a", "ab") && !g.accepts("a", "AB"));
    assert!(g.accepts("b", "Ab") && g.accepts("b", "aB"));
    let counts: Vec<bool> = ["", "x", "xx", "xxx", "xxxx"]
        .iter()
        .map(|s| g.accepts("r", s))
        .collect();
    assert_eq!(counts, [false, false, true, true, false]);
    assert!(g.accepts("e", "yy") && !g.accepts("e", "y") && !g.accepts("e", "yyy"));
    assert!(g.accepts("p", "ab") && g.accepts("p", "c") && !g.accepts("p", "ac"));
    assert!(g.accepts("q", "aaa") && !g.accepts("q", ""));
    assert!(g.accepts("h", "B") && g.accepts("h", "Cf") && !g.accepts("h", "D"));
    assert!(g.accepts("c", "ab") && !g.accepts("c", "a"));
    assert_eq!(
        g.plain_letter_literals(),
        strs(&["Ab", "x", "y", "a", "b", "c"])
    );
}

#[test]
fn matcher_reports_undefined_unreachable_and_duplicate_rules() {
    let g = load("s = a missing\na = \"x\"\nz = DIGIT\n");
    assert_eq!(g.undefined_rules(), strs(&["missing"]));
    assert_eq!(g.unreachable_rules("s"), strs(&["z"]));
    assert!(Grammar::parse("a = \"x\"\na = \"y\"\n").is_err());
    assert!(Grammar::parse("a = \"x\" /\n").is_err());
}

#[test]
fn every_grammar_is_closed_and_fully_reachable() {
    for f in readers() {
        let g = load(f.source);
        assert_eq!(
            g.undefined_rules(),
            BTreeSet::new(),
            "{}: undefined",
            f.name
        );
        assert_eq!(
            g.unreachable_rules(f.start),
            BTreeSet::new(),
            "{}: unreachable",
            f.name
        );
    }
}

#[test]
fn plain_literals_holding_letters_are_the_ones_the_headers_name() {
    let expected: [(&str, &[&str]); 7] = [
        ("bed", &[]),
        ("fai", &[]),
        ("fasta", &[]),
        ("fastq", &[]),
        ("gff3", &["e", "E"]),
        ("sam", &[]),
        ("vcf", &["A", "C", "G", "T", "N", "e", "E"]),
    ];
    for (f, (want_name, want)) in readers().into_iter().zip(expected) {
        assert_eq!(f.name, want_name);
        assert_eq!(
            load(f.source).plain_letter_literals(),
            strs(want),
            "{}",
            f.name
        );
    }
}

#[test]
fn fixtures_match_the_start_rule_and_the_reader_accepts_them() {
    for f in readers() {
        let Some(file) = f.fixture else { continue };
        let text = fixture(file);
        assert!(
            load(f.source).accepts(f.start, &text),
            "{}: grammar rejects {file}",
            f.name
        );
        assert_eq!((f.read)(&text), None, "{}: reader refuses {file}", f.name);
    }
    let fai = "chr1\t23\t30\t10\t11\nchr2\t6\t61\t6\t7\n";
    assert!(load(FAI).accepts("fai-file", fai));
    assert!(fasta_index::read_fai(fai.as_bytes()).is_ok());
}

#[test]
fn every_semantic_rule_has_a_witness_the_grammar_accepts_and_the_reader_refuses() {
    for f in readers() {
        let (name, g) = (f.name, load(f.source));
        let mut tested = BTreeSet::new();
        for (id, input) in witnesses(name) {
            assert!(
                g.accepts(f.start, &input),
                "{name} {id}: grammar rejects {input:?}"
            );
            let refusal =
                (f.read)(&input).unwrap_or_else(|| panic!("{name} {id}: reader accepts {input:?}"));
            assert!(
                refusal.starts_with(&format!("BIO_ERR_{id}:")),
                "{name} {id}: refused as {refusal}"
            );
            tested.insert(id.to_owned());
        }
        if name != "fai" {
            assert_eq!(
                tested,
                semantic_ids(f.source),
                "{name}: header ids and witnesses differ"
            );
        }
    }
}

#[test]
fn fai_semantic_rules_are_refused_with_their_error_variant() {
    let g = load(FAI);
    assert_eq!(
        semantic_ids(FAI),
        strs(&["FAI_DUPLICATE_SEQUENCE_NAME", "FAI_INVALID_GEOMETRY"])
    );
    let duplicate = "chr1\t10\t6\t5\t6\nchr1\t10\t6\t5\t6\n";
    let geometry = "chr1\t10\t6\t5\t5\n";
    for text in [duplicate, geometry] {
        assert!(g.accepts("fai-file", text), "{text:?}");
    }
    assert_eq!(
        fasta_index::read_fai(duplicate.as_bytes()),
        Err(fasta_index::FaiError::DuplicateSequenceName {
            name: "chr1".to_owned()
        })
    );
    let refused = fasta_index::read_fai(geometry.as_bytes());
    assert!(
        matches!(&refused, Err(fasta_index::FaiError::InvalidGeometry { name, .. }) if name == "chr1"),
        "{refused:?}"
    );
}

#[test]
fn witness_templates_are_accepted_by_the_reader() {
    // A witness fails only for its own rule when the template it edits is clean.
    assert_eq!(sam::parse(&format!("{SAM_REC}\n")).err(), None);
    assert!(vcf::parse(&vcf_rec(".", "G", ".", ".", ".", "GT", "0/1")).is_ok());
    assert!(gff::parse(&gff_feature("gene", "1", "5", ".", ".", ".")).is_ok());
    assert!(gff::parse(&gff_feature("CDS", "1", "5", ".", "0", "ID=a")).is_ok());
}

/// Grammar-only rows for a sub-rule. No reader claim is made by these.
fn check(name: &str, source: &str, rule: &str, accept: &[&str], reject: &[&str]) {
    let g = load(source);
    for text in accept {
        assert!(g.accepts(rule, text), "{name} {rule} must accept {text:?}");
    }
    for text in reject {
        assert!(!g.accepts(rule, text), "{name} {rule} must reject {text:?}");
    }
}

/// One input with both verdicts. `reader` is empty when the reader accepts the input,
/// else the rule id it refuses with (`BIO_ERR_<id>:`; for fai, the `FaiError` variant).
struct Row {
    text: String,
    grammar: bool,
    reader: &'static str,
    note: &'static str,
}

/// Both accept.
fn acc(text: impl Into<String>) -> Row {
    Row {
        text: text.into(),
        grammar: true,
        reader: "",
        note: "",
    }
}

/// Both refuse; the reader with `reader`.
fn rej(text: impl Into<String>, reader: &'static str) -> Row {
    Row {
        text: text.into(),
        grammar: false,
        reader,
        note: "",
    }
}

/// The grammar accepts what the reader refuses with `reader`.
fn grammar_only(text: impl Into<String>, reader: &'static str, note: &'static str) -> Row {
    Row {
        text: text.into(),
        grammar: true,
        reader,
        note,
    }
}

/// The grammar rejects what the reader accepts.
fn reader_only(text: impl Into<String>, note: &'static str) -> Row {
    Row {
        text: text.into(),
        grammar: false,
        reader: "",
        note,
    }
}

const NOTE_LF: &str = "the grammar ends every line with LF; the reader takes a missing final LF";
const NOTE_TEXT: &str = "the grammar is printable ASCII here; the reader takes other text";

fn same(t: &str) -> String {
    t.to_owned()
}

/// Asserts both verdicts of every row, and that a note is present exactly when the two
/// verdicts differ. All mismatches are reported together.
fn both(format: &str, wrap: fn(&str) -> String, rows: &[Row]) {
    let f = format_named(format);
    let g = load(f.source);
    let mut bad = Vec::new();
    for row in rows {
        let text = wrap(&row.text);
        let grammar = g.accepts(f.start, &text);
        let refusal = (f.read)(&text);
        let want = if format == "fai" {
            row.reader.to_owned()
        } else {
            format!("BIO_ERR_{}:", row.reader)
        };
        let reader_ok = match &refusal {
            None => row.reader.is_empty(),
            Some(r) => !row.reader.is_empty() && r.starts_with(&want),
        };
        let agree = row.grammar == row.reader.is_empty();
        if grammar != row.grammar || !reader_ok || row.note.is_empty() != agree {
            bad.push(format!(
                "{format} {:?}: grammar {grammar} (want {}), reader {refusal:?} (want {:?}), note {:?}",
                text, row.grammar, row.reader, row.note
            ));
        }
    }
    assert!(bad.is_empty(), "\n{}", bad.join("\n"));
}

const FEATURE_TAIL: &str = "\ts\tgene\t1\t2\t.\t+\t.\t.";

#[test]
fn gff3_grammar_and_reader_verdicts() {
    let line = |seqid: &str| format!("{seqid}{FEATURE_TAIL}");
    let feature = |attrs: &str| format!("chr1\ts\tgene\t1\t2\t.\t+\t.\t{attrs}");
    both(
        "gff3",
        same,
        &[
            acc("##gff-version 3\n"),
            acc("##gff-version 3.1\n"),
            acc("##gff-version 3.1.25\n"),
            rej("##GFF-VERSION 3\n", "GFF_VERSION_MISSING"),
            rej("##Gff-Version 3\n", "GFF_VERSION_MISSING"),
            rej("##gff-version 4\n", "GFF_UNSUPPORTED_VERSION"),
            rej("##gff-version 3.\n", "GFF_UNSUPPORTED_VERSION"),
            rej("##gff-version  3\n", "GFF_UNSUPPORTED_VERSION"),
            rej("##gff-version 3\n\n", "GFF_EMPTY_LINE"),
            rej("##gff-version 3\r\n", "GFF_CR"),
            rej("\u{feff}##gff-version 3\n", "GFF_BOM"),
            reader_only("##gff-version 3\n###", NOTE_LF),
        ],
    );
    both(
        "gff3",
        gff_file,
        &[
            acc("###"),
            acc("##sequence-region chr1 1 9"),
            acc("##x"),
            acc("#"),
            acc("# note"),
            acc("#note"),
            acc("# a#b"),
            acc("##x "),
            acc("##x a b"),
            acc(feature("ID=a")),
            acc(feature("ID= a")),
            acc(feature("ID=a ")),
            acc(feature("ID= ")),
            rej(feature("ID=a%"), "GFF_INVALID_ATTRIBUTE"),
            rej(feature("ID=a&b"), "GFF_INVALID_ATTRIBUTE"),
            rej(feature("ID=a=b"), "GFF_INVALID_ATTRIBUTE"),
            grammar_only(
                "##sequence-region chr1 1 9 x",
                "GFF_INVALID_SEQUENCE_REGION",
                "the grammar takes any directive text; the reader checks the sequence-region arguments",
            ),
            grammar_only(
                "##sequence-region chr1 1 9 ",
                "GFF_INVALID_SEQUENCE_REGION",
                "the grammar takes any directive text; the reader checks the sequence-region arguments",
            ),
            acc(line("a#b")),
            acc(line("a>b")),
            rej("##", "GFF_INVALID_DIRECTIVE"),
            rej("## x", "GFF_INVALID_DIRECTIVE"),
            rej("###x", "GFF_INVALID_DIRECTIVE"),
            rej("####", "GFF_INVALID_DIRECTIVE"),
            rej("#\tx", "GFF_FIELD_CONTROL"),
            rej("#x\ty", "GFF_FIELD_CONTROL"),
            rej(">chr1\ts\tgene\t1\t2\t.\t+\t.\t.", "GFF_INVALID_SEQID"),
            rej(feature(""), "GFF_EMPTY_FIELD"),
            rej(line("#chr1"), "GFF_FIELD_CONTROL"),
            rej(line(">chr1"), "GFF_INVALID_SEQID"),
            rej(line(""), "GFF_EMPTY_FIELD"),
            rej(line("chr\u{e9}"), "GFF_NON_ASCII"),
            reader_only("# \u{e9}", NOTE_TEXT),
            reader_only("##x \u{e9}", NOTE_TEXT),
            reader_only(feature("ID=\u{e9}"), NOTE_TEXT),
        ],
    );
}

#[test]
fn gff3_reader_classifies_each_line_kind_and_keeps_escapes() {
    let text = gff_file("###\n##x\n# c\nchr1\ts\tgene\t1\t2\t.\t+\t.\tID=a%3Bb");
    let parsed = gff::parse(&text).expect("valid");
    assert_eq!(parsed.version, "3");
    assert_eq!(parsed.lines.len(), 4);
    assert_eq!(parsed.lines[0], gff::GffLine::Resolve);
    assert_eq!(parsed.lines[1], gff::GffLine::Directive("x".to_owned()));
    assert_eq!(parsed.lines[2], gff::GffLine::Comment(" c".to_owned()));
    let gff::GffLine::Feature(record) = &parsed.lines[3] else {
        panic!("line 4 is {:?}", parsed.lines[3]);
    };
    assert_eq!(
        record.attributes,
        [gff::Attribute {
            tag: "ID".to_owned(),
            values: vec!["a%3Bb".to_owned()]
        }]
    );
    assert_eq!(gff::format_gff(&parsed).expect("formats"), text);
}

#[test]
fn gff3_score_table_is_grammar_only() {
    check(
        "gff3",
        GFF3,
        "score",
        &[".", "1", "-1.5", "+.5", "1e5", "1E-5", "2."],
        &["", "e5", "1e", "1.5.2", "inf", "NaN"],
    );
}

const VCF_COLS: &str = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO";

fn vcf_ff(t: &str) -> String {
    format!("{t}\n{VCF_COLS}\n")
}

fn vcf_meta(t: &str) -> String {
    format!("##fileformat=VCFv4.3\n{t}\n{VCF_COLS}\n")
}

fn vcf_cols(t: &str) -> String {
    format!("##fileformat=VCFv4.3\n{t}\n")
}

fn vcf8(t: &str) -> String {
    vcf_file("", &format!("{t}\n"))
}

fn vcf_s1(t: &str) -> String {
    vcf_file("\tFORMAT\tS1", &format!("{t}\n"))
}

#[test]
fn vcf_grammar_and_reader_verdicts() {
    let rec = |alt: &str, info: &str| format!("chr1\t1\t.\tA\t{alt}\t.\t.\t{info}");
    both(
        "vcf",
        vcf_ff,
        &[
            acc("##fileformat=VCFv4.3"),
            acc("##fileformat=VCFv4.2"),
            rej("##fileformat=vcfv4.3", "VCF_UNSUPPORTED_VERSION"),
            rej("##FILEFORMAT=VCFv4.3", "VCF_FILEFORMAT_MISSING"),
            rej("##fileformat=VCFv4.4", "VCF_UNSUPPORTED_VERSION"),
            rej("#fileformat=VCFv4.3", "VCF_FILEFORMAT_MISSING"),
        ],
    );
    both(
        "vcf",
        vcf_meta,
        &[
            acc("##source=x y"),
            acc("##k=v"),
            rej("##k=v\tw", "VCF_FIELD_CONTROL"),
            rej("##k", "VCF_INVALID_META"),
            rej("#k=v", "VCF_HEADER_COLUMNS"),
            reader_only("##k=\u{e9}", NOTE_TEXT),
            rej("##k=\u{1}", "VCF_FIELD_CONTROL"),
        ],
    );
    let cols = VCF_COLS;
    both(
        "vcf",
        vcf_cols,
        &[
            acc(cols),
            acc(format!("{cols}\tFORMAT\tS1")),
            acc(format!("{cols}\tFORMAT\tS1\tS2")),
            rej(
                "#chrom\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
                "VCF_HEADER_COLUMNS",
            ),
            rej(format!("{cols}\tS1"), "VCF_HEADER_COLUMNS"),
            rej(format!("{cols}\tformat"), "VCF_HEADER_COLUMNS"),
            rej(format!("{cols}\tFORMAT\t"), "VCF_EMPTY_FIELD"),
            grammar_only(
                format!("{cols}\tFORMAT"),
                "VCF_FORMAT_WITHOUT_SAMPLES",
                "the grammar takes FORMAT with no sample name; the reader refuses it",
            ),
        ],
    );
    both(
        "vcf",
        vcf8,
        &[
            acc("1\t5\t.\tA\tG\t.\t.\t."),
            acc("chr#\t5\t.\tA\tG\t.\t.\t."),
            acc("a>b\t5\t.\tA\tG\t.\t.\t."),
            rej("#1\t5\t.\tA\tG\t.\t.\t.", "VCF_MISPLACED_HEADER"),
            acc("chr1\t1\t.\ta\tg\t.\t.\t."),
            acc(rec("<DEL>", "DP=1")),
            acc(rec("<DEL:ME>", "DP=1")),
            acc(rec("*", ".")),
            acc(rec("A[chr1:5[", ".")),
            acc(rec("]chr1:5]A", ".")),
            acc(rec(".A", ".")),
            acc(rec("A.", ".")),
            grammar_only(
                rec("A[chr1:18446744073709551616[", "."),
                "VCF_INVALID_ALT",
                "the grammar bounds no breakend position; the reader refuses one above 2^64-1",
            ),
            rej(rec("A[chr1:5", "."), "VCF_INVALID_ALT"),
            rej(rec("A[chr1:5]", "."), "VCF_INVALID_ALT"),
            rej(rec("A[chr1[", "."), "VCF_INVALID_ALT"),
            rej(rec("A[chr1:x[", "."), "VCF_INVALID_ALT"),
            rej(rec("A[:5[", "."), "VCF_INVALID_ALT"),
            rej(rec("A[c,d:1[", "."), "VCF_INVALID_ALT"),
            rej(rec("<A,B>", "."), "VCF_INVALID_ALT"),
            rej(rec("<A<B>", "."), "VCF_INVALID_ALT"),
            rej(rec("<A>B>", "."), "VCF_INVALID_ALT"),
            rej(rec("<>", "."), "VCF_INVALID_ALT"),
            acc(rec("G", "_x")),
            acc(rec("G", "1000G")),
            acc(rec("G", "A.b=1")),
            rej(rec("G", "1000g"), "VCF_INVALID_INFO"),
            rej(rec("G", "1DP"), "VCF_INVALID_INFO"),
            acc(rec("G", "DP=not-a-number")),
            acc(rec("G", "H2;DP=1")),
        ],
    );
    both(
        "vcf",
        vcf_s1,
        &[
            acc("chr1\t1\t.\tA\tG\t.\t.\t.\tGT\t0/1"),
            acc("chr1\t1\t.\tA\tG\t.\t.\t.\t_x.1:DP\t0/1:5"),
            rej("chr1\t1\t.\tA\tG\t.\t.\t.\t1GT\t0/1", "VCF_INVALID_FORMAT"),
            rej("chr1\t1\t.\tA\tG\t.\t.\t.\tGT:\t0/1", "VCF_INVALID_FORMAT"),
        ],
    );
    both(
        "vcf",
        same,
        &[
            reader_only(
                "##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
                NOTE_LF,
            ),
            reader_only(vcf_file("", "chr1\t1\t.\tA\tG\t.\t.\t."), NOTE_LF),
        ],
    );
}

#[test]
fn vcf_writer_keeps_a_missing_qual_and_prints_the_f64_value() {
    let text = vcf_file(
        "",
        "chr1\t1\t.\tA\tG\t5.50\t.\t.\nchr1\t2\t.\tA\tG\t1e2\t.\t.\nchr1\t3\t.\tA\tG\t.\t.\t.\n",
    );
    let parsed = vcf::parse(&text).expect("valid");
    let quals: Vec<Option<f64>> = parsed.records.iter().map(|r| r.qual).collect();
    assert_eq!(quals, [Some(5.5), Some(100.0), None]);
    let written = vcf::format_vcf(&parsed).expect("formats");
    let records: Vec<&str> = written.lines().skip(2).collect();
    assert_eq!(
        records,
        [
            "chr1\t1\t.\tA\tG\t5.5\t.\t.",
            "chr1\t2\t.\tA\tG\t100\t.\t.",
            "chr1\t3\t.\tA\tG\t.\t.\t."
        ]
    );
}

#[test]
fn vcf_sub_rule_tables_are_grammar_only() {
    check(
        "vcf",
        VCF,
        "chrom",
        &["1", "chr#", "a>b", "\"x"],
        &["#1", "", "#", "a b"],
    );
    check(
        "vcf",
        VCF,
        "meta-line",
        &["##k=v", "##a.b-c_1=x y", "##k=="],
        &["##k=v\tw", "##k", "##=v", "#k=v", "##k=", "##k =v"],
    );
    check(
        "vcf",
        VCF,
        "alt-allele",
        &[
            "A",
            "a",
            "NNN",
            "*",
            "<DEL>",
            "<DEL:ME>",
            "A[chr1:5[",
            "]chr1:5]A",
            ".A",
            "A.",
        ],
        &[
            "<A,B>",
            "<A>B>",
            "<>",
            "A[chr1:5",
            "A[chr1:5]",
            "A[chr1[",
            "A[:5[",
            "A[c,d:1[",
            "<A<B>",
        ],
    );
    check(
        "vcf",
        VCF,
        "info-key",
        &["DP", "_x", "1000G", "A.b"],
        &["1000g", "1DP", "", "D P"],
    );
}

#[test]
fn bed_grammar_and_reader_verdicts() {
    let unsupported = "BED_UNSUPPORTED_COLUMNS";
    let cols = |n: usize| vec!["x"; n].join("\t") + "\n";
    both(
        "bed",
        same,
        &[
            acc("track name=x\n"),
            acc("browser hide all\n"),
            acc("#c\n"),
            acc("track\n"),
            acc("browser\n"),
            acc("chr1\t1\t2\n"),
            acc("chr1\t1\t2\tn\t5\t+\n"),
            acc("chr1\t1\t2\tn\t5\t-\n"),
            acc("chr1\t1\t2\tn\t5\t.\n"),
            acc("track\t1\t2\n"),
            acc("browser\t1\t2\n"),
            acc("#x\t1\t2\n"),
            rej("Track name=x\n", "BED_COLUMN_COUNT"),
            rej("BROWSER\n", "BED_COLUMN_COUNT"),
            rej("trackx\n", "BED_COLUMN_COUNT"),
            rej("chr1\t1\t2\tn\n", unsupported),
            rej(cols(5), unsupported),
            rej(cols(7), unsupported),
            rej(cols(12), unsupported),
            rej("chr1\t1\t2\tn\t5\t?\n", "BED_STRAND"),
            reader_only("chr1\t1\t2", NOTE_LF),
            reader_only("chr1\t1\t2\r\n", "the grammar has no CR; the reader reads lines with str::lines, which drops the CR of CRLF"),
            reader_only("#\u{e9}\n", NOTE_TEXT),
            rej("#\u{1}\n", "BED_FIELD_CONTROL"),
            rej("#\u{feff}\n", "BED_FIELD_BOM"),
            reader_only("\u{e9}\t1\t2\n", NOTE_TEXT),
            rej("a b\t1\t2\n", "BED_FIELD_WHITESPACE"),
            grammar_only(
                "chr1\t18446744073709551616\t2\n",
                "BED_COORD_NOT_INTEGER",
                "the grammar takes any run of digits; the reader refuses a value above 64 bits",
            ),
        ],
    );
}

#[test]
fn bed_reader_keeps_a_tab_line_as_data_and_the_writer_refuses_a_reserved_chrom() {
    for chrom in ["track", "browser", "#x"] {
        let record = bed::BedRecord {
            chrom: chrom.to_owned(),
            start: 1,
            end: 2,
            bed6: None,
        };
        assert!(load(BED).accepts("bed-file", &format!("{chrom}\t1\t2\n")));
        assert_eq!(
            bed::parse(&format!("{chrom}\t1\t2\n")),
            Ok(vec![record.clone()])
        );
        assert_eq!(
            bed::format_bed(&[record]),
            Err(bed::BedError::Malformed {
                line: 1,
                rule: "BED_RESERVED_CHROM"
            })
        );
    }
}

#[test]
fn sam_grammar_and_reader_verdicts() {
    both(
        "sam",
        same,
        &[
            acc("@HD\tVN:1.6\n"),
            acc("@CO\ttext with space\n"),
            acc("@SQ\tSN:a\tLN:1\n"),
            acc(sam_with(0, "a#b")),
            acc(sam_with(1, "007")),
            acc(sam_with(5, "5M2I")),
            acc(sam_with(8, "+5")),
            acc(sam_with(3, "2147483647")),
            acc(sam_with(7, "2147483647")),
            acc(sam_with(8, "2147483647")),
            acc(sam_with(8, "-2147483647")),
            acc(sam_with(10, "*")),
            acc(format!("{SAM_REC}\tNM:i:+5\n")),
            rej("@hd\tVN:1.6\n", "SAM_INVALID_HEADER_TYPE"),
            rej("@HD\n", "SAM_MISSING_HEADER_TAG"),
            rej("@XX\tVN:1\n", "SAM_INVALID_HEADER_TYPE"),
            rej(sam_with(0, "@r"), "SAM_INVALID_HEADER_TYPE"),
            rej(sam_with(0, "a@b"), "SAM_INVALID_QNAME"),
            rej(sam_with(5, "5m"), "SAM_INVALID_CIGAR"),
            rej(sam_with(8, "1.5"), "SAM_INVALID_TLEN"),
            rej(sam_with(1, "-1"), "SAM_INVALID_FLAG"),
            reader_only("@HD\tVN:1.6", NOTE_LF),
            reader_only(SAM_REC, NOTE_LF),
            reader_only("@CO\ttext \u{e9}\n", NOTE_TEXT),
            reader_only("@SQ\tSN:a\tLN:1\tDS:\u{e9}\n", NOTE_TEXT),
            reader_only("@RG\tID:a\tDS:\u{e9}\n", NOTE_TEXT),
            reader_only("@PG\tID:a\tDS:\u{e9}\n", NOTE_TEXT),
            reader_only("@PG\tID:a\tCL:\u{e9}\n", NOTE_TEXT),
            rej("@SQ\tSN:\u{e9}\tLN:1\n", "SAM_INVALID_HEADER_FIELD"),
            grammar_only(
                "@HD\tVN:x\n",
                "SAM_INVALID_HD_VERSION",
                "the grammar does not check the VN pattern",
            ),
            grammar_only(
                "@HD\tVN:1.6\tSO:bogus\n",
                "SAM_INVALID_SORT_ORDER",
                "the grammar does not check the SO pattern",
            ),
            grammar_only(
                "@SQ\tSN:a\tLN:x\n",
                "SAM_INVALID_REFERENCE_LENGTH",
                "the grammar does not check the LN pattern",
            ),
            grammar_only(
                "@SQ\tSN:a\tLN:1\n@SQ\tSN:a\tLN:1\n",
                "SAM_DUPLICATE_REFERENCE",
                "the grammar does not check a repeated SN",
            ),
            grammar_only(
                "@RG\tID:a\n@RG\tID:a\n",
                "SAM_DUPLICATE_READ_GROUP",
                "the grammar does not check a repeated ID",
            ),
            grammar_only(
                "@PG\tID:a\tPP:zz\n",
                "SAM_UNKNOWN_PREVIOUS_PROGRAM",
                "the grammar does not check a PP chain",
            ),
        ],
    );
    check(
        "sam",
        SAM,
        "opt-field",
        &["NM:i:1", "AB:Z:", "x1:B:c,1"],
        &["NM:I:1", "NM:q:1", "N:i:1", "NM:i"],
    );
}

#[test]
fn fastq_grammar_and_reader_verdicts() {
    both(
        "fastq",
        same,
        &[
            acc("@r1 desc\nA\n+\nI\n"),
            acc("@r1\nA\n+r1\nI\n"),
            rej("@r1\nA1\n+\nII\n", "FASTQ_SEQUENCE_BYTE"),
            rej("@r1\nA*\n+\nII\n", "FASTQ_SEQUENCE_BYTE"),
            rej("@r1\nA-\n+\nII\n", "FASTQ_SEQUENCE_BYTE"),
            rej("@r1\nA.\n+\nII\n", "FASTQ_SEQUENCE_BYTE"),
            rej("@r1 \nA\n+\nI\n", "FASTQ_WHITESPACE"),
            rej("@ r1\nA\n+\nI\n", "FASTQ_WHITESPACE"),
            rej("@r1\nA\n+\nI I\n", "FASTQ_WHITESPACE"),
            rej("@r1\nA\n+\n", "FASTQ_RECORD_LINES"),
            grammar_only(
                "@r1\nA\n+x\nI\n",
                "FASTQ_SEPARATOR",
                "the separator name is a semantic rule, not a grammar rule",
            ),
            reader_only("@r1\nA\n+\nI", NOTE_LF),
        ],
    );
}

#[test]
fn fasta_grammar_and_reader_verdicts() {
    both(
        "fasta",
        same,
        &[
            acc(">a b\nAC\n"),
            acc(">a b  c\nAC\n"),
            acc(">a\nAC\nGT\n"),
            acc(">a\nA*-\n"),
            rej(">a\nA1\n", "FASTA_SEQUENCE_BYTE"),
            rej(">a\nA.\n", "FASTA_SEQUENCE_BYTE"),
            acc(""),
            rej(">a\n", "FASTA_EMPTY_SEQUENCE"),
            rej("> a\nAC\n", "FASTA_WHITESPACE"),
            rej(">a \nAC\n", "FASTA_WHITESPACE"),
            reader_only(
                ">a  b\nAC\n",
                "the grammar starts a description with a non-space byte; the reader splits at the first space",
            ),
            reader_only(">a\nAC", NOTE_LF),
        ],
    );
}

#[test]
fn fasta_writer_refuses_a_zero_width_and_an_empty_description() {
    let record = |description: Option<&str>| fasta::FastaRecord {
        name: "a".to_owned(),
        description: description.map(str::to_owned),
        seq: b"AC".to_vec(),
    };
    assert_eq!(
        fasta::format_records(&[record(None)], Some(0)),
        Err(fasta::FastaError::Refused {
            offset: 0,
            line: 0,
            record: 0,
            rule: "FASTA_LINE_WIDTH"
        })
    );
    assert_eq!(
        fasta::format_records(&[record(Some(""))], Some(80)),
        Err(fasta::FastaError::Refused {
            offset: 0,
            line: 0,
            record: 1,
            rule: "FASTA_EMPTY_DESCRIPTION"
        })
    );
    assert_eq!(
        fasta::format_records(&[record(Some("d"))], Some(80)),
        Ok(">a d\nAC\n".to_owned())
    );
}

#[test]
fn fai_grammar_and_reader_verdicts() {
    let ok = "chr1\t10\t6\t5\t6\n";
    both(
        "fai",
        same,
        &[
            acc(ok),
            acc("chr1\t23\t30\t10\t11\nchr2\t6\t61\t6\t7\n"),
            rej("chr1\t10\t6\t5\n", "MalformedRecord"),
            reader_only(
                "",
                "the grammar needs one line; the reader reads empty input as an empty index",
            ),
            reader_only(
                "chr1\t10\t6\t5\t6\r\n",
                "the grammar has no CR; the reader also accepts CRLF",
            ),
            rej("\t10\t6\t5\t6\n", "MalformedRecord"),
            rej("a b\t10\t6\t5\t6\n", "MalformedRecord"),
            rej("a\u{1}b\t10\t6\t5\t6\n", "MalformedRecord"),
            reader_only("\u{e9}\t10\t6\t5\t6\n", NOTE_TEXT),
            grammar_only(
                "chr1\t18446744073709551616\t6\t5\t6\n",
                "MalformedRecord",
                "the grammar takes any run of digits; the reader refuses a value above 64 bits",
            ),
            grammar_only(
                "chr1\t10\t6\t5\t6\nchr1\t10\t6\t5\t6\n",
                "DuplicateSequenceName",
                "uniqueness of a name is a semantic rule",
            ),
            grammar_only(
                "chr1\t10\t6\t5\t5\n",
                "InvalidGeometry",
                "the line geometry is a semantic rule",
            ),
        ],
    );
}

/// Every string over a small alphabet, up to `max` characters.
fn strings_over(alphabet: &[char], max: usize) -> Vec<String> {
    let mut all = vec![String::new()];
    let mut layer = vec![String::new()];
    for _ in 0..max {
        layer = layer
            .iter()
            .flat_map(|prefix| alphabet.iter().map(move |c| format!("{prefix}{c}")))
            .collect();
        all.extend(layer.iter().cloned());
    }
    all
}

/// Candidate lines derived from complete lines of every kind: the lines themselves, every
/// one-character insertion, substitution and deletion, every prefix of up to 12 characters
/// of one line joined to every suffix of another (or of itself), and every string of up to
/// 3 characters over the alphabet joined to a suffix starting at character 0 to 3. The
/// suffix is empty only for a seed of at most 3 characters, so a bare short string over the
/// alphabet is a candidate only for the gff3 seeds "###" and "#" and the bed seed "#c"; other
/// bare strings are prefixes of seeds. This is not a search of every string of 3 characters.
fn candidates(lines: &[&str]) -> BTreeSet<String> {
    let alphabet = ['#', '>', '@', 'x', '\t', ' ', '=', '1'];
    let heads = strings_over(&alphabet, 3);
    let mut out = BTreeSet::new();
    for line in lines {
        let chars: Vec<char> = line.chars().collect();
        out.insert((*line).to_owned());
        one_character_edits(&chars, &alphabet, &mut out);
        for other in lines {
            splices(&chars, &other.chars().collect::<Vec<char>>(), &mut out);
        }
        for head in &heads {
            for from in 0..=chars.len().min(3) {
                out.insert(format!(
                    "{head}{}",
                    chars[from..].iter().collect::<String>()
                ));
            }
        }
    }
    out
}

/// Every one-character insertion, substitution and deletion of `chars`.
fn one_character_edits(chars: &[char], alphabet: &[char], out: &mut BTreeSet<String>) {
    for i in 0..=chars.len() {
        for &c in alphabet {
            let mut inserted = chars.to_vec();
            inserted.insert(i, c);
            out.insert(inserted.into_iter().collect());
            let mut substituted = chars.to_vec();
            if let Some(slot) = substituted.get_mut(i) {
                *slot = c;
                out.insert(substituted.into_iter().collect());
            }
        }
        let mut deleted = chars.to_vec();
        if i < deleted.len() {
            deleted.remove(i);
            out.insert(deleted.into_iter().collect());
        }
    }
}

/// Every prefix of up to 12 characters of `head` joined to every suffix of `tail`.
fn splices(head: &[char], tail: &[char], out: &mut BTreeSet<String>) {
    for cut in 0..=head.len().min(12) {
        for from in 0..=tail.len() {
            out.insert(head[..cut].iter().chain(&tail[from..]).collect());
        }
    }
}

fn kinds(g: &Grammar, rules: &[&str], line: &str) -> Vec<String> {
    rules
        .iter()
        .filter(|r| g.accepts(r, line))
        .map(|r| (*r).to_owned())
        .collect()
}

/// `seeds` are `(line-kind rule, complete line of that kind)`. Each seed must match its own
/// rule and no other (this is what shows every line kind is reached), and every candidate
/// derived from the seeds must match at most one rule.
fn line_kinds_never_overlap(name: &str, source: &str, seeds: &[(&str, &str)]) {
    let g = load(source);
    let mut rules: Vec<&str> = Vec::new();
    for (rule, _) in seeds {
        if !rules.contains(rule) {
            rules.push(rule);
        }
    }
    for (rule, line) in seeds {
        assert_eq!(
            kinds(&g, &rules, line),
            [(*rule).to_owned()],
            "{name}: seed {line:?}"
        );
    }
    let lines: Vec<&str> = seeds.iter().map(|(_, line)| *line).collect();
    for line in candidates(&lines) {
        let hit = kinds(&g, &rules, &line);
        assert!(hit.len() <= 1, "{name}: {line:?} matches {hit:?}");
    }
}

#[test]
fn no_data_line_matches_a_comment_or_header_line() {
    line_kinds_never_overlap(
        "gff3",
        GFF3,
        &[
            ("resolve-line", "###"),
            ("directive-line", "##sequence-region chr1 1 9"),
            ("directive-line", "##x"),
            ("comment-line", "# note"),
            ("comment-line", "#"),
            ("feature-line", "chr1\ts\tgene\t1\t2\t.\t+\t.\tID=a"),
            ("feature-line", "a#b\ts\tgene\t1\t2\t.\t+\t.\t."),
        ],
    );
    line_kinds_never_overlap(
        "vcf",
        VCF,
        &[
            ("meta-line", "##source=x y"),
            ("meta-line", "##contig=1"),
            ("column-line", VCF_COLS),
            (
                "column-line",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1",
            ),
            ("record-line", "1\t5\t.\tA\tG\t.\t.\t."),
            (
                "record-line",
                "chr#\t5\trs1\tA\t<DEL>\t5.5\tPASS\tDP=1\tGT\t0/1",
            ),
        ],
    );
    line_kinds_never_overlap(
        "bed",
        BED,
        &[
            ("header-line", "#c"),
            ("header-line", "track name=x"),
            ("header-line", "track"),
            ("header-line", "browser hide all"),
            ("record", "chr1\t1\t2"),
            ("record", "chr1\t1\t2\tn\t5\t+"),
            ("record", "track\t1\t2"),
            ("record", "#x\t1\t2"),
        ],
    );
    line_kinds_never_overlap(
        "sam",
        SAM,
        &[
            ("header-line", "@HD\tVN:1.6"),
            ("header-line", "@SQ\tSN:a\tLN:1"),
            ("header-line", "@CO\ttext with space"),
            ("alignment-line", SAM_REC),
            ("alignment-line", "*\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*"),
            (
                "alignment-line",
                "r#1\t0\tchr1\t5\t60\t3M\t=\t0\t0\tACG\tIII\tNM:i:1",
            ),
        ],
    );
}
