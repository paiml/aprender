//! Tests of the TBI builder. Expected values are worked out by hand from SAMv1 §6 and
//! the text formats' own rules; no other tool's index is compared.

use super::*;
use crate::bai_build::tests::{blocks, fetch_bytes, LIMIT};
use crate::tbi::{read_tbi, write_tbi, TbiError};

const FORMATS: [TextFormat; 3] = [TextFormat::Vcf, TextFormat::Bed, TextFormat::Gff];

/// Name and 0-based, half-open range of the records of the query test.
const RANGES: [(&str, u32, u32); 14] = [
    ("chr2", 0, 10),
    ("chr2", 5, 6),
    ("chr2", 16_374, 16_384),
    ("chr2", 16_380, 16_390),
    ("chr2", 16_384, 16_385),
    ("chr2", 100_000, 300_000),
    ("chr2", 131_071, 131_072),
    ("chr2", 131_072, 131_073),
    ("chr2", 10_000_000, 10_000_010),
    ("chr2", 67_108_860, 67_108_870),
    ("chr2", LIMIT - 1, LIMIT),
    ("chr10", 0, 1),
    ("chr1", 9, 20),
    ("chr1", 9, 10),
];

/// The line that gives record `i` this range in `format`.
fn line(format: TextFormat, i: usize, (name, beg, end): (&str, u32, u32)) -> String {
    let start = beg + 1;
    match format {
        TextFormat::Bed => format!("{name}\t{beg}\t{end}\tr{i}\n"),
        TextFormat::Gff => format!("{name}\t.\tgene\t{start}\t{end}\t.\t+\t.\tID=r{i}\n"),
        TextFormat::Vcf if end - beg > 20 => {
            format!("{name}\t{start}\tr{i}\tA\t<DEL>\t.\t.\tAC=1;END={end}\n")
        }
        TextFormat::Vcf => {
            let allele = "A".repeat((end - beg) as usize);
            format!("{name}\t{start}\tr{i}\t{allele}\tT\t.\t.\t.\n")
        }
    }
}

fn build(format: TextFormat, text: &str) -> Result<Tbi, TbiBuildError> {
    build_tbi(&bgzf::compress(text.as_bytes()), format)
}

/// The edges of the records in [`RANGES`] and the positions beside them, in order.
fn query_points() -> Vec<u32> {
    let mut points = vec![0, 1 << 20, LIMIT];
    for (_, beg, end) in RANGES {
        points.extend([beg.saturating_sub(1), beg, beg + 1, end - 1, end, end + 1]);
    }
    points.retain(|&p| p <= LIMIT);
    points.sort_unstable();
    points.dedup();
    points
}

/// The records in [`RANGES`], bgzipped, and their index.
struct Sample {
    lines: Vec<String>,
    file: Vec<u8>,
    index: Tbi,
    /// Names the sample in a failure message.
    label: String,
}

impl Sample {
    /// Writes the records with `size` bytes of text in each block.
    fn new(format: TextFormat, size: usize) -> Self {
        let lines: Vec<String> = RANGES
            .iter()
            .enumerate()
            .map(|(i, &range)| line(format, i, range))
            .collect();
        let (before, after) = (lines[..5].concat(), lines[5..].concat());
        let text = format!("##contig=<ID=chr3>\n{before}# a comment between records\n{after}");
        let file = blocks(text.as_bytes().chunks(size));
        let built = build_tbi(&file, format).expect("sorted");
        let index = read_tbi(&write_tbi(&built).expect("writes")).expect("reads back");
        assert_eq!(index, built);
        Self {
            lines,
            file,
            index,
            label: format!("{format:?}, {size}-byte blocks"),
        }
    }

    /// The lines the index points at.
    fn query(&self, name: &str, beg: u32, end: u32) -> Vec<String> {
        let chunks = self.index.query_chunks(name, beg, end).expect("known name");
        let found = String::from_utf8(fetch_bytes(&self.file, &chunks)).expect("whole lines");
        found.split_inclusive('\n').map(str::to_owned).collect()
    }

    /// Compares a query with a scan of every line, and returns how many lines overlap.
    fn check_query(&self, name: &str, beg: u32, end: u32) -> usize {
        let overlaps = |record: &&String| {
            let at = self.lines.iter().position(|l| l == *record);
            let range = RANGES[at.expect("a line of the sample")];
            range.0 == name && range.1 < end && range.2 > beg
        };
        let found = self.query(name, beg, end);
        let prefix = format!("{name}\t");
        assert!(found.iter().all(|l| l.starts_with(&prefix)), "{found:?}");
        let got: Vec<&String> = found.iter().filter(overlaps).collect();
        let scan: Vec<&String> = self.lines.iter().filter(overlaps).collect();
        assert_eq!(got, scan, "{name}:{beg}-{end}, {}", self.label);
        scan.len()
    }

    /// Checks a query between every two of `points`, and returns how many lines overlap.
    fn check_queries(&self, name: &str, points: &[u32]) -> usize {
        let pairs = points
            .iter()
            .enumerate()
            .flat_map(|(i, &beg)| points[i + 1..].iter().map(move |&end| (beg, end)));
        pairs
            .map(|(beg, end)| self.check_query(name, beg, end))
            .sum()
    }
}

#[test]
fn region_queries_through_the_index_match_a_full_scan() {
    let points = query_points();
    let names = ["chr2", "chr10", "chr1"];
    for format in FORMATS {
        for size in [7, 100, 60_000] {
            let sample = Sample::new(format, size);
            assert_eq!(sample.index.names, names);
            let hits: usize = names.map(|n| sample.check_queries(n, &points)).iter().sum();
            assert!(hits > 1000, "the scan found only {hits} lines");
            // The index must narrow the search, not point at everything.
            let found = sample.query("chr2", 10_000_005, 10_000_006);
            assert_eq!(found, sample.lines[8..10]);
            // A name no record has is unknown, even when the header declares it.
            let absent = sample.index.query_chunks("chr3", 0, 1);
            assert!(matches!(absent, Err(TbiError::UnknownChrom { .. })));
        }
    }
}

/// Builds the index of a comment and three records, the first block ending after the
/// first record, and compares it with the bytes worked out by hand. The records start
/// at virtual offsets `[3, second, third]` and the last ends at `end`.
fn check_bytes(format: TextFormat, records: [&str; 3], header: [i32; 6], at: [u64; 3]) {
    let first = format!("#h\n{}", records[0]);
    let rest = records[1..].concat();
    let file = blocks([first.as_bytes(), rest.as_bytes()].into_iter());
    let [second, third, end] = at;
    let mut want = b"TBI\x01".to_vec();
    let ints = |out: &mut Vec<u8>, v: &[i32]| v.iter().for_each(|n| out.extend(n.to_le_bytes()));
    let longs = |out: &mut Vec<u8>, v: &[u64]| v.iter().for_each(|n| out.extend(n.to_le_bytes()));
    ints(&mut want, &[2]);
    ints(&mut want, &header);
    ints(&mut want, &[6]);
    want.extend(b"c1\0c2\0");
    // c1: 0..5 is in the first 16 kb leaf; 16380..16390 crosses into the second, so it
    // is one level up.
    ints(&mut want, &[3, 585, 1]);
    longs(&mut want, &[second, third]);
    ints(&mut want, &[4681, 1]);
    longs(&mut want, &[3, second]);
    ints(&mut want, &[37_450, 2]);
    longs(&mut want, &[3, third, 2, 0]);
    ints(&mut want, &[2]);
    longs(&mut want, &[3, second]);
    // c2: one record, at 7..8.
    ints(&mut want, &[2, 4681, 1]);
    longs(&mut want, &[third, end]);
    ints(&mut want, &[37_450, 2]);
    longs(&mut want, &[third, end, 1, 0]);
    ints(&mut want, &[1]);
    longs(&mut want, &[third]);
    // No line without a coordinate.
    longs(&mut want, &[0]);
    let built = write_tbi(&build_tbi(&file, format).expect("sorted")).expect("writes");
    assert_eq!(bgzf::decompress(&built).expect("is BGZF"), want);
}

// In the three tests below the comment is 3 bytes, and a stored block adds 31 to its
// text, so block 2 starts at 3 + (line 1) + 31 and the EOF block at that plus
// (lines 2 and 3) + 31.

#[test]
fn a_hand_derived_bed_gives_the_hand_derived_index_bytes() {
    // Lines of 7, 15 and 7 bytes.
    check_bytes(
        TextFormat::Bed,
        ["c1\t0\t5\n", "c1\t16380\t16390\n", "c2\t7\t8\n"],
        [0x10000, 1, 2, 3, 35, 0],
        [41 << 16, (41 << 16) | 15, 94 << 16],
    );
}

#[test]
fn a_hand_derived_gff_gives_the_hand_derived_index_bytes() {
    // Lines of 11, 19 and 11 bytes.
    check_bytes(
        TextFormat::Gff,
        [
            "c1\t.\tg\t1\t5\n",
            "c1\t.\tg\t16381\t16390\n",
            "c2\t.\tg\t8\t8\n",
        ],
        [0, 1, 4, 5, 35, 0],
        [45 << 16, (45 << 16) | 19, 106 << 16],
    );
}

#[test]
fn a_hand_derived_vcf_gives_the_hand_derived_index_bytes() {
    // Lines of 21, 29 and 17 bytes.
    check_bytes(
        TextFormat::Vcf,
        [
            "c1\t1\t.\tACGTA\t.\t.\t.\t.\n",
            "c1\t16381\t.\tA\t.\t.\t.\tEND=16390\n",
            "c2\t8\t.\tG\t.\t.\t.\t.\n",
        ],
        [2, 1, 2, 0, 35, 0],
        [55 << 16, (55 << 16) | 29, 132 << 16],
    );
}

#[test]
fn a_line_is_placed_by_the_rules_of_its_format() {
    use TextFormat::{Bed, Gff, Vcf};
    for (format, text, want) in [
        (Bed, "c\t0\t1", (0, 1)),
        // No bases: one base is indexed.
        (Bed, "c\t5\t5", (5, 6)),
        (Bed, "c\t5\t9\tname\t0\t+", (5, 9)),
        (Gff, "c\t.\tg\t1\t1\t.\t+\t.\t.", (0, 1)),
        (Gff, "c\t.\tg\t5\t9", (4, 9)),
        (Vcf, "c\t1\t.\tA\tT\t.\t.\t.", (0, 1)),
        // The telomere position.
        (Vcf, "c\t0\t.\tN\tT\t.\t.\t.", (0, 1)),
        (Vcf, "c\t5\t.\tACG\tA\t.\t.\t.", (4, 7)),
        (Vcf, "c\t5\t.\tA\t<DEL>\t.\t.\tDP=3;END=20;X", (4, 20)),
        (Vcf, "c\t5\t.\tA\t<DEL>\t.\t.\tSVEND=20", (4, 5)),
        (Vcf, "c\t5\t.\tA\tT\t.\t.\tEND=.", (4, 5)),
        // END before the record's own last base does not shorten it.
        (Vcf, "c\t5\t.\tACG\tT\t.\t.\tEND=2\tGT\t0/1\tEND=99", (4, 7)),
    ] {
        assert_eq!(
            format.place(text),
            Ok(("c", want.0, want.1)),
            "{format:?} {text:?}"
        );
    }
}

#[test]
fn a_malformed_line_is_refused_by_number() {
    use TextFormat::{Bed, Gff, Vcf};
    let missing = "a column is missing or empty";
    let number = "a coordinate is not a number";
    let reversed = "it ends before it starts";
    for (format, text, problem) in [
        (Bed, "", missing),
        (Bed, "track name=x", missing),
        (Bed, "c 1 2", missing),
        (Bed, "c\t1", missing),
        (Bed, "\t1\t2", missing),
        (Bed, "c\t1\t2\r\r", number),
        (Bed, "c\t1\t2x\r", number),
        (Bed, "c\t-1\t2", number),
        (Bed, "c\t+1\t2", number),
        (Bed, "c\t3\t2", reversed),
        (Gff, "c\t.\tg\t1", missing),
        (Gff, "c\t.\tg\t.\t5", number),
        (Gff, "c\t.\tg\t6\t5", reversed),
        (
            Gff,
            "c\t.\tg\t0\t5",
            "its start is 0, but positions start at 1",
        ),
        (Vcf, "c\t1\t.\tA\tT\t.\t.", missing),
        (Vcf, "c\t1\t.\t\tT\t.\t.\t.", missing),
        (Vcf, "c\tx\t.\tA\tT\t.\t.\t.", number),
        (Vcf, "c\t1\t.\tA\tT\t.\t.\tEND=x", number),
    ] {
        let e = build(format, &format!("#h\n{text}\n")).expect_err(text);
        assert_eq!(
            e.to_string(),
            format!("BIO_ERR_TBI_MALFORMED: line 2: {problem}"),
            "{format:?} {text:?}"
        );
    }
    // An all-digit coordinate past u32 is past the limit, not malformed.
    for text in [
        "c\t1\t4294967296",
        "c\t4294967296\t4294967297",
        "c\t1\t99999999999999999999999",
        "c\t99999999999999999999\t99999999999999999999",
    ] {
        assert_eq!(
            build(Bed, &format!("#h\n{text}\n")).expect_err(text),
            TbiBuildError::BeyondLimit { line: 2 },
            "{text:?}"
        );
    }
    let vcf_end = build(Vcf, "c\t5\t.\tA\t<DEL>\t.\t.\tEND=4294967296\n");
    assert_eq!(
        vcf_end.expect_err("END past u32"),
        TbiBuildError::BeyondLimit { line: 1 }
    );
    let vcf_start = build(Vcf, "c\t99999999999999999999\t.\tAC\tG\t.\t.\t.\n");
    assert_eq!(
        vcf_start.expect_err("POS past u64"),
        TbiBuildError::BeyondLimit { line: 1 }
    );
    let file = bgzf::compress(b"c\xff\t1\t2\n");
    assert_eq!(
        build_tbi(&file, Bed),
        Err(TbiBuildError::Malformed {
            line: 1,
            problem: "it is not UTF-8"
        })
    );
    // The last line needs no newline, and a file may hold no records.
    let bare = build(Bed, "c\t1\t2").expect("a record");
    assert_eq!(bare.names, ["c"]);
    assert!(!bare.query_chunks("c", 1, 2).expect("known").is_empty());
    assert!(build(Bed, "#h\n").expect("no records").names.is_empty());
}

#[test]
fn unsorted_text_is_refused_by_line() {
    for format in FORMATS {
        for ranges in [[("a", 5, 6), ("a", 4, 5)], [("b", 1, 2), ("a", 1, 2)]] {
            let mut text = "#h\n".to_owned();
            for (i, &range) in ranges.iter().enumerate() {
                text += &line(format, i, range);
            }
            // The first pair is out of order; the second only once `b` comes back.
            let e = if ranges[0].0 == "a" {
                build(format, &text).expect_err("starts descend")
            } else {
                assert!(build(format, &text).is_ok(), "names come in any order");
                text = text.replace("#h\n", "");
                text += &line(format, 9, ("b", 8, 9));
                build(format, &text).expect_err("b returns")
            };
            assert_eq!(
                e.to_string(),
                "BIO_ERR_TBI_UNSORTED: line 3 is out of order; sort by sequence name, then start"
            );
        }
        // Equal starts are in order whatever the ends, and a new name starts afresh.
        let text = [("a", 5, 9), ("a", 5, 6), ("b", 0, 1)].map(|r| line(format, 0, r));
        assert!(build(format, &text.concat()).is_ok());
    }
}

#[test]
fn a_line_past_512_mb_is_refused() {
    for format in FORMATS {
        assert!(build(format, &line(format, 0, ("a", LIMIT - 1, LIMIT))).is_ok());
        for (beg, end) in [(LIMIT - 1, LIMIT + 1), (LIMIT, LIMIT + 1), (0, u32::MAX)] {
            let e = build(format, &line(format, 0, ("a", beg, end))).expect_err("past the limit");
            assert_eq!(
                e.to_string(),
                "BIO_ERR_TBI_BEYOND_LIMIT: line 1 reaches past 512 Mb (2^29 bases), the TBI limit"
            );
        }
    }
}

#[test]
fn a_file_that_is_not_bgzipped_is_refused() {
    let mut tagged = bgzf::EOF_BLOCK.to_vec();
    tagged[12] = b'X';
    let plain = [&[0x1f, 0x8b, 8, 0][..], &[0; 16]].concat();
    for bytes in [plain, tagged] {
        let e = build_tbi(&bytes, TextFormat::Bed).expect_err("plain gzip");
        assert_eq!(
            e.to_string(),
            "BIO_ERR_TBI_PLAIN_GZIP: the file is plain gzip; recompress it with bgzip"
        );
    }
    let mut mixed = bgzf::compress(b"c\t1\t2\n");
    mixed.extend([0x1f, 0x8b, 8, 0]);
    mixed.extend([0; 16]);
    for (bytes, inner) in [
        (b"chr1\t100\t200\tname\n".to_vec(), "BIO_ERR_BGZF_MAGIC"),
        (mixed, "BIO_ERR_BGZF_MAGIC"),
        (Vec::new(), "BIO_ERR_BGZF_EOF_MISSING"),
    ] {
        let e = build_tbi(&bytes, TextFormat::Bed).expect_err("not BGZF");
        let want = format!("BIO_ERR_TBI_TEXT_BGZF: {inner}: ");
        assert!(e.to_string().starts_with(&want), "{e}");
    }
}

#[test]
fn crlf_line_endings_are_indexed_and_bare_cr_is_refused() {
    let bed =
        build(TextFormat::Bed, "#h\r\nchr1\t10\t20\r\nchr1\t30\t40\r\n").expect("BED3 with CRLF");
    assert!(!bed.query_chunks("chr1", 10, 20).expect("chr1").is_empty());

    let vcf_text = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\r\n\
                    chr1\t100\t.\tA\t<DEL>\t.\t.\tAC=1;END=500\r\n";
    let vcf = build(TextFormat::Vcf, vcf_text).expect("VCF with END=500 CRLF");
    assert!(!vcf.query_chunks("chr1", 400, 450).expect("chr1").is_empty());

    assert!(matches!(
        build(TextFormat::Bed, "chr1\t10\t20\r"),
        Err(TbiBuildError::Malformed { line: 1, .. })
    ));
}
