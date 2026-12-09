#![forbid(unsafe_code)]
//! Included under `#[cfg(test)]` from `src/lib.rs`.
//! BIO-GRAMMAR-001: the ABNF files in `tables/grammars` are executed, not only read.
//!
//! * Every grammar parses, names no undefined rule and has no unreachable rule.
//! * The committed fixtures match each grammar's start rule and the reader accepts them.
//! * Every `semantic_rules` id in a grammar header has a witness: input that the grammar
//!   accepts and the reader refuses with `BIO_ERR_<id>`; the two id sets are equal.
//! * Tables of accepted and rejected strings pin the case-sensitivity and the
//!   no-overlap properties that the grammar headers claim.

mod matcher;
mod witnesses;

use crate::{bed, fasta, fasta_index, fastq, gff, sam, vcf};
use matcher::{semantic_ids, Grammar};
use std::collections::BTreeSet;
use witnesses::{gff_feature, sam_with, vcf_rec, witnesses, SAM_REC};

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

fn check(name: &str, source: &str, rule: &str, accept: &[&str], reject: &[&str]) {
    let g = load(source);
    for text in accept {
        assert!(g.accepts(rule, text), "{name} {rule} must accept {text:?}");
    }
    for text in reject {
        assert!(!g.accepts(rule, text), "{name} {rule} must reject {text:?}");
    }
}

const FEATURE_TAIL: &str = "\ts\tgene\t1\t2\t.\t+\t.\t.";

#[test]
fn gff3_case_comments_and_seqid_tables() {
    let line = |seqid: &str| format!("{seqid}{FEATURE_TAIL}");
    check(
        "gff3",
        GFF3,
        "gff-version-line",
        &["##gff-version 3", "##gff-version 3.1.25"],
        &[
            "##GFF-VERSION 3",
            "##Gff-Version 3",
            "##gff-version 4",
            "##gff-version 3.",
            "##gff-version  3",
        ],
    );
    check(
        "gff3",
        GFF3,
        "gff-line",
        &[
            "###",
            "##sequence-region chr1 1 9",
            "##x",
            "#",
            "# note",
            "#note",
            "chr1\ts\tgene\t1\t2\t.\t+\t.\tID=a",
        ],
        &[
            "##",
            "## x",
            "###x",
            "####",
            "#\tx",
            "#x\ty",
            ">chr1\ts\tgene\t1\t2\t.\t+\t.\t.",
            "chr1\ts\tgene\t1\t2\t.\t+\t.\t",
        ],
    );
    check(
        "gff3",
        GFF3,
        "feature-line",
        &[&line("chr1"), &line("a#b"), &line("a>b")],
        &[&line("#chr1"), &line(">chr1"), &line("")],
    );
    check(
        "gff3",
        GFF3,
        "score",
        &[".", "1", "-1.5", "+.5", "1e5", "1E-5", "2."],
        &["", "e5", "1e", "1.5.2", "inf", "NaN"],
    );
}

#[test]
fn vcf_case_and_chrom_tables() {
    let cols = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO";
    check(
        "vcf",
        VCF,
        "column-line",
        &[
            cols,
            &format!("{cols}\tFORMAT"),
            &format!("{cols}\tFORMAT\tS1\tS2"),
        ],
        &[
            "#chrom\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            &format!("{cols}\tS1"),
            &format!("{cols}\tformat"),
            &format!("{cols}\tFORMAT\t"),
        ],
    );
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
        "alt-allele",
        &["A", "a", "NNN", "*", "<DEL>", "<DEL:ME>"],
        &["<A,B>", "<A>B>", "<>", "A[chr1:5[", "<A<B>"],
    );
    check(
        "vcf",
        VCF,
        "info-key",
        &["DP", "_x", "1000G", "A.b"],
        &["1000g", "1DP", "", "D P"],
    );
    check(
        "vcf",
        VCF,
        "fileformat-line",
        &["##fileformat=VCFv4.3", "##fileformat=VCFv4.2"],
        &[
            "##fileformat=vcfv4.3",
            "##FILEFORMAT=VCFv4.3",
            "##fileformat=VCFv4.4",
            "#fileformat=VCFv4.3",
        ],
    );
}

#[test]
fn bed_sam_fastq_fasta_fai_tables() {
    check(
        "bed",
        BED,
        "bed-file",
        &[
            "track name=x\n",
            "browser hide all\n",
            "#c\n",
            "track\n",
            "chr1\t1\t2\n",
            "chr1\t1\t2\tn\t5\t+\n",
            "track\t1\t2\n",
        ],
        &[
            "Track name=x\n",
            "BROWSER\n",
            "trackx\n",
            "chr1\t1\t2\tn\n",
            "chr1\t1\t2\tn\t5\t?\n",
            "chr1\t1\t2",
        ],
    );
    check(
        "sam",
        SAM,
        "sam-file",
        &[
            "@HD\tVN:1.6\n",
            "@CO\ttext with space\n",
            &sam_with(0, "a#b"),
            &sam_with(5, "5M2I"),
            &sam_with(8, "+5"),
            &sam_with(10, "*"),
            "@SQ\tSN:a\tLN:1\n",
        ],
        &[
            "@hd\tVN:1.6\n",
            "@HD\n",
            &sam_with(0, "@r"),
            &sam_with(0, "a@b"),
            &sam_with(5, "5m"),
            &sam_with(8, "1.5"),
            &sam_with(1, "-1"),
            "@XX\tVN:1\n",
        ],
    );
    check(
        "sam",
        SAM,
        "opt-field",
        &["NM:i:1", "AB:Z:", "x1:B:c,1"],
        &["NM:I:1", "NM:q:1", "N:i:1", "NM:i"],
    );
    check(
        "fastq",
        FASTQ,
        "fastq-file",
        &["@r1 desc\nA\n+\nI\n", "@r1\nA\n+r1\nI\n"],
        &[
            "@r1 \nA\n+\nI\n",
            "@ r1\nA\n+\nI\n",
            "@r1\nA\n+\nI I\n",
            "@r1\nA\n+\n",
        ],
    );
    check(
        "fasta",
        FASTA,
        "fasta-file",
        &[">a b\nAC\n", ">a\nAC\nGT\n", ""],
        &[">a\n", ">a  b\nAC\n", "> a\nAC\n", ">a \nAC\n", ">a\nAC"],
    );
    check(
        "fai",
        FAI,
        "fai-file",
        &["chr1\t1\t2\t3\t4\n"],
        &["chr1\t1\t2\t3\n", "", "chr1\t1\t2\t3\t4"],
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

fn kinds(g: &Grammar, rules: &[&str], line: &str) -> Vec<String> {
    rules
        .iter()
        .filter(|r| g.accepts(r, line))
        .map(|r| (*r).to_owned())
        .collect()
}

#[test]
fn no_data_line_matches_a_comment_or_header_line() {
    let alphabet = ['#', '>', '@', 'x', '\t', ' ', '=', '1'];
    let gff = load(GFF3);
    let rules = [
        "resolve-line",
        "directive-line",
        "comment-line",
        "feature-line",
    ];
    let vcf = load(VCF);
    let vcf_rules = ["meta-line", "column-line", "record-line"];
    let mut seen = BTreeSet::new();
    for head in strings_over(&alphabet, 3) {
        for tail in ["", FEATURE_TAIL] {
            let line = format!("{head}{tail}");
            let hit = kinds(&gff, &rules, &line);
            assert!(hit.len() <= 1, "gff {line:?} matches {hit:?}");
            seen.extend(hit);
        }
        let record = format!("{head}\t1\t.\tA\tG\t.\t.\t.");
        let hit = kinds(&vcf, &vcf_rules, &record);
        assert!(hit.len() <= 1, "vcf {record:?} matches {hit:?}");
    }
    assert_eq!(seen, strs(&rules), "the search must reach every line kind");
    let bed = load(BED);
    let sam = load(SAM);
    for head in strings_over(&alphabet, 3) {
        let hit = kinds(&bed, &["header-line", "record"], &format!("{head}\t1\t2"));
        assert!(hit.len() <= 1, "bed {head:?} matches {hit:?}");
        let alignment = format!("{head}{}", &SAM_REC[2..]);
        let hit = kinds(&sam, &["header-line", "alignment-line"], &alignment);
        assert!(hit.len() <= 1, "sam {alignment:?} matches {hit:?}");
        let hit = kinds(&bed, &["header-line", "record"], &head);
        assert!(hit.len() <= 1, "bed {head:?} matches {hit:?}");
    }
}
