//! Tests of the BAI builder. Expected values are worked out by hand from SAMv1 §4.1,
//! §4.2 and §5; no other tool's index is compared.

use super::*;
use crate::bai::{read_bai, reg2bins, write_bai};
use crate::bam::{self, write_bam, Bam, BamHeader, BamRef, CigarOp};
use crate::sam::CigarKind::{self, Insertion, SoftClip};

pub(crate) const LIMIT: u32 = 1 << 29;

pub(crate) fn read(
    name: &str,
    ref_id: i32,
    pos: i32,
    flag: u16,
    cigar: &[(CigarKind, u32)],
) -> BamRecord {
    let on_query = [Match, Insertion, SoftClip, SeqMatch, SeqMismatch];
    let query = cigar.iter().filter(|(kind, _)| on_query.contains(kind));
    let bases: u32 = query.map(|&(_, len)| len).sum();
    BamRecord {
        read_name: name.to_owned(),
        flag,
        ref_id,
        pos,
        mapq: 60,
        bin: 0,
        cigar: cigar
            .iter()
            .map(|&(kind, len)| CigarOp { kind, len })
            .collect(),
        next_ref_id: -1,
        next_pos: -1,
        tlen: 0,
        seq: vec![b'A'; bases as usize],
        qual: None,
        aux: Vec::new(),
    }
}

pub(crate) fn bam_with(n_ref: usize, records: Vec<BamRecord>) -> Bam {
    let references = (1..=n_ref).map(|i| BamRef {
        name: format!("c{i}"),
        length: LIMIT,
    });
    Bam {
        header: BamHeader {
            text: Vec::new(),
            references: references.collect(),
        },
        records,
    }
}

pub(crate) fn payload(bam: &Bam) -> Vec<u8> {
    bgzf::decompress(&write_bam(bam).expect("encodes")).expect("is BGZF")
}

/// BGZF with one block per piece, then the EOF block.
pub(crate) fn blocks<'a>(pieces: impl Iterator<Item = &'a [u8]>) -> Vec<u8> {
    let mut out = Vec::new();
    for piece in pieces {
        let file = bgzf::compress(piece);
        out.extend_from_slice(&file[..file.len() - bgzf::EOF_BLOCK.len()]);
    }
    out.extend_from_slice(&bgzf::EOF_BLOCK);
    out
}

fn build(records: Vec<BamRecord>) -> Result<Bai, BaiBuildError> {
    build_bai(&write_bam(&bam_with(2, records)).expect("encodes"))
}

pub(crate) const M10: &[(CigarKind, u32)] = &[(Match, 10)];

/// The reads of the query tests, each with the reference end worked out by hand
/// (`None` for a read with no coordinate). References 1 and 3 have no reads.
pub(crate) fn sample() -> Vec<(BamRecord, Option<u32>)> {
    let gapped = &[(Match, 3), (Skip, 50_000), (Match, 3)];
    let mixed = &[
        (SeqMatch, 5),
        (Insertion, 2),
        (Deletion, 3),
        (Skip, 19_990),
        (SeqMismatch, 5),
        (SoftClip, 5),
    ];
    vec![
        (read("first", 0, 0, 0, M10), Some(10)),
        (read("to_16k", 0, 16_374, 0, M10), Some(16_384)),
        (read("over_16k", 0, 16_380, 0, M10), Some(16_390)),
        (read("from_16k", 0, 16_384, 0, M10), Some(16_394)),
        (read("gapped", 0, 100_000, 0, gapped), Some(150_006)),
        (read("to_128k", 0, 131_062, 0, M10), Some(131_072)),
        (read("over_128k", 0, 131_068, 0, M10), Some(131_078)),
        (read("from_128k", 0, 131_072, 0, M10), Some(131_082)),
        (read("unmapped", 0, 500_000, 4, &[]), Some(500_001)),
        (read("mixed", 0, 500_005, 0, mixed), Some(520_008)),
        (read("far", 0, 10_000_000, 0, M10), Some(10_000_010)),
        (read("over_64m", 0, 67_108_860, 0, M10), Some(67_108_870)),
        (read("last", 0, 536_870_902, 0, M10), Some(LIMIT)),
        (read("short", 2, 5, 16, M10), Some(15)),
        (read("no_cigar", 2, 7, 0, &[]), Some(8)),
        (read("inserted", 2, 8, 0, &[(Insertion, 4)]), Some(9)),
        (read("lost_1", -1, -1, 4, M10), None),
        (read("lost_2", -1, -1, 4, &[]), None),
    ]
}

/// The reads the chunks hold.
pub(crate) fn fetch(file: &[u8], header: &[u8], chunks: &[Chunk]) -> Vec<BamRecord> {
    let found = [header, &fetch_bytes(file, chunks)].concat();
    bam::read_bam(&bgzf::compress(&found))
        .expect("chunks hold whole records")
        .records
}

/// The bytes the chunks hold, found by seeking to each chunk's virtual offsets.
pub(crate) fn fetch_bytes(file: &[u8], chunks: &[Chunk]) -> Vec<u8> {
    let mut found = Vec::new();
    for chunk in chunks {
        let base = chunk.begin.coffset();
        let start = usize::try_from(base).expect("fits");
        let (tail, spans) = bgzf::decompress_with_blocks(&file[start..]).expect("block start");
        let before_end = |span: &&BlockSpan| base + (span.coffset as u64) < chunk.end.coffset();
        let whole: usize = spans
            .iter()
            .take_while(before_end)
            .map(|s| s.uncompressed_len)
            .sum();
        let end = whole + usize::from(chunk.end.uoffset());
        found.extend_from_slice(&tail[usize::from(chunk.begin.uoffset())..end]);
    }
    found
}

#[test]
fn region_queries_through_the_index_match_a_full_scan() {
    let sample = sample();
    let bam = bam_with(4, sample.iter().map(|(read, _)| read.clone()).collect());
    let header = payload(&bam_with(4, Vec::new()));
    let whole = payload(&bam);
    let mut points = vec![0, 1, 100_000, 300_000, 9_000_000, LIMIT - 1, LIMIT];
    for (read, end) in &sample {
        if let (Ok(beg), Some(end)) = (u32::try_from(read.pos), *end) {
            points.extend([beg.saturating_sub(1), beg, beg + 1, end - 1, end, end + 1]);
        }
    }
    points.retain(|&p| p <= LIMIT);
    points.sort_unstable();
    points.dedup();
    for size in [40, 700, 60_000] {
        let file = blocks(whole.chunks(size));
        let built = build_bai(&file).expect("sorted");
        let index = read_bai(&write_bai(&built).expect("writes")).expect("reads back");
        assert_eq!(index, built);
        assert_eq!(index.n_no_coor, Some(2));
        let mut hits = 0;
        for ref_id in 0..4_usize {
            for (i, &beg) in points.iter().enumerate() {
                for &end in &points[i + 1..] {
                    let here = |r: &BamRecord| usize::try_from(r.ref_id) == Ok(ref_id);
                    let scan: Vec<&str> = sample
                        .iter()
                        .filter(|(r, stop)| {
                            here(r)
                                && stop.is_some_and(|s| s > beg)
                                && i64::from(r.pos) < i64::from(end)
                        })
                        .map(|(r, _)| r.read_name.as_str())
                        .collect();
                    let chunks = index.query_chunks(ref_id, beg, end).expect("in range");
                    let got = fetch(&file, &header, &chunks);
                    assert!(got.iter().all(here), "another reference's read");
                    let names: Vec<&str> = got
                        .iter()
                        .map(|r| r.read_name.as_str())
                        .filter(|name| {
                            let known = sample.iter().find(|(r, _)| r.read_name == *name);
                            known.is_some_and(|(r, stop)| {
                                stop.is_some_and(|s| s > beg) && i64::from(r.pos) < i64::from(end)
                            })
                        })
                        .collect();
                    assert_eq!(names, scan, "ref {ref_id} {beg}..{end}, {size}-byte blocks");
                    hits += scan.len();
                }
            }
        }
        assert!(hits > 1000, "the scan found only {hits} reads");
        // The index must narrow the search, not point at everything.
        let chunks = index
            .query_chunks(0, 10_000_000, 10_000_001)
            .expect("in range");
        let names: Vec<String> = fetch(&file, &header, &chunks)
            .into_iter()
            .map(|r| r.read_name)
            .collect();
        assert_eq!(names, ["far", "over_64m"]);
    }
}

#[test]
fn a_hand_derived_bam_gives_the_hand_derived_index_bytes() {
    let bam = bam_with(
        2,
        vec![
            read("a", 1, 16_380, 0, M10),
            read("b", 1, 80_000, 0, M10),
            // Unmapped, so one base: the CIGAR would cross into the next window.
            read("c", 1, 81_915, 4, M10),
            read("d", -1, -1, 4, M10),
        ],
    );
    let whole = payload(&bam);
    // Header 34 bytes: magic 4, l_text 4, n_ref 4, two references of 4 + 3 + 4.
    // Each record 57: block_size 4, fixed 32, name 2, CIGAR 4, SEQ 5, QUAL 10.
    assert_eq!(whole.len(), 34 + 4 * 57);
    // Stored blocks add 31 bytes, so they start at 0, 65 and 210; EOF at 355.
    let file = blocks([&whole[..34], &whole[34..148], &whole[148..]].into_iter());
    let (a, b, c, c_end) = (0x41_0000_u64, 0x41_0039_u64, 0xD2_0000_u64, 0xD2_0039_u64);
    let mut want = b"BAI\x01".to_vec();
    let ints = |out: &mut Vec<u8>, v: &[u32]| v.iter().for_each(|n| out.extend(n.to_le_bytes()));
    let longs = |out: &mut Vec<u8>, v: &[u64]| v.iter().for_each(|n| out.extend(n.to_le_bytes()));
    // Two references; the first has no bin and no window; the second has three bins.
    ints(&mut want, &[2, 0, 0, 3]);
    // `a` crosses 16 kb, so it goes one level up; `b` and `c` share leaf bin 4681 + 4.
    ints(&mut want, &[585, 1]);
    longs(&mut want, &[a, b]);
    ints(&mut want, &[4685, 1]);
    longs(&mut want, &[b, c_end]);
    ints(&mut want, &[37_450, 2]);
    longs(&mut want, &[a, c_end, 2, 1]);
    // Windows 2 and 3 are empty and take window 4's value; one read has no coordinate.
    ints(&mut want, &[5]);
    longs(&mut want, &[a, a, b, b, b, 1]);
    let built = build_bai(&file).expect("sorted");
    assert_eq!(write_bai(&built).expect("writes"), want);
    // `b` ends where its block does, which is the start of the next block.
    let blocks = bgzf::decompress_with_blocks(&file).expect("is BGZF").1;
    assert_eq!(Offsets::new(&blocks).at(148), VirtualOffset(c));
    assert_eq!(Offsets::new(&blocks).at(262), VirtualOffset(355 << 16));
}

#[test]
fn offsets_step_over_empty_blocks_and_fill_a_64_kib_block() {
    let span = |coffset, uncompressed_len| BlockSpan {
        coffset,
        compressed_len: 100,
        uncompressed_len,
    };
    let offsets = Offsets::new(&[span(0, 65_536), span(100, 0), span(200, 8), span(300, 0)]);
    for (pos, want) in [
        (0, 0),
        (65_535, 65_535),
        (65_536, 200 << 16),
        (65_543, (200 << 16) | 7),
        (65_544, 300 << 16),
    ] {
        assert_eq!(offsets.at(pos), VirtualOffset(want), "byte {pos}");
    }
}

#[test]
fn reg2bin_is_the_smallest_bin_holding_the_range() {
    for (beg, end, want) in [
        (0, 1, Some(4681)),
        (0, 16_384, Some(4681)),
        (16_383, 16_385, Some(585)),
        (16_384, 16_385, Some(4682)),
        (0, 131_072, Some(585)),
        (131_071, 131_073, Some(73)),
        (131_072, 131_073, Some(4689)),
        ((1 << 20) - 1, (1 << 20) + 1, Some(9)),
        ((1 << 23) - 1, (1 << 23) + 1, Some(1)),
        ((1 << 26) - 1, (1 << 26) + 1, Some(0)),
        (LIMIT - 1, LIMIT, Some(37_448)),
        (LIMIT - 1, LIMIT + 1, None),
        (5, 5, None),
    ] {
        assert_eq!(reg2bin(beg, end), want, "{beg}..{end}");
        if let Some(bin) = want {
            assert!(reg2bins(beg, end).contains(&bin), "{beg}..{end}");
        }
    }
}

#[test]
fn an_unsorted_bam_is_refused_and_the_read_named() {
    let at = |name, ref_id, pos| read(name, ref_id, pos, 0, M10);
    for records in [
        vec![at("a", 0, 50), at("late", 0, 49)],
        vec![at("a", 1, 5), at("late", 0, 90)],
        vec![at("a", 0, 5), at("b", -1, -1), at("late", 0, 90)],
    ] {
        let e = build(records).expect_err("unsorted");
        assert_eq!(
            e.to_string(),
            "BIO_ERR_BAI_UNSORTED: read late is out of order; sort the BAM by coordinate first"
        );
    }
    // Equal positions are in order, and so are unplaced reads whatever their POS.
    assert!(build(vec![at("a", 0, 5), at("b", 0, 5)]).is_ok());
    let lost = build(vec![at("a", -1, 9), at("b", -1, 2)]).expect("unplaced");
    assert_eq!(lost.n_no_coor, Some(2));
}

#[test]
fn a_read_past_512_mb_is_refused_and_pointed_at_csi() {
    let end = i32::try_from(LIMIT).expect("fits");
    assert!(build(vec![read("ok", 0, end - 10, 0, M10)]).is_ok());
    let long: &[(CigarKind, u32)] = &[(Skip, (1 << 28) - 1); 20];
    for (pos, cigar) in [(end - 9, M10), (end, M10), (i32::MAX, &[]), (0, long)] {
        let e = build(vec![read("far", 1, pos, 0, cigar)]).expect_err("past the limit");
        assert_eq!(
            e.to_string(),
            "BIO_ERR_BAI_BEYOND_LIMIT: read far reaches past 512 Mb (2^29 bases), the BAI limit; this BAM needs a CSI index"
        );
    }
}

#[test]
fn a_read_without_a_position_and_a_bad_bam_are_refused() {
    let e = build(vec![read("x", 0, -1, 0, M10)]).expect_err("no position");
    assert_eq!(
        e.to_string(),
        "BIO_ERR_BAI_NO_POSITION: read x has a reference but no position"
    );
    for (bytes, inner) in [
        (bgzf::compress(b"nope"), "BIO_ERR_BAM_MAGIC"),
        (b"nope".to_vec(), "BIO_ERR_BAM_BGZF"),
    ] {
        let e = build_bai(&bytes).expect_err("not a BAM");
        assert!(
            e.to_string()
                .starts_with(&format!("BIO_ERR_BAI_BAM: {inner}")),
            "{e}"
        );
    }
}

#[test]
fn a_bam_without_reads_gives_an_empty_index() {
    let empty = RefIndex {
        bins: Vec::new(),
        intervals: Vec::new(),
        metadata: None,
    };
    let bai = build(Vec::new()).expect("no reads");
    assert_eq!(bai.refs, [empty.clone(), empty]);
    assert_eq!(bai.n_no_coor, Some(0));
}
