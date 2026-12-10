//! Tests of the CSI builder. Expected values are worked out by hand from CSIv1; no
//! other tool's index is compared.

use super::*;
use crate::bai_build;
use crate::bai_build::tests::{bam_with, blocks, fetch, payload, read, sample, LIMIT, M10};
use crate::bam::{write_bam, Bam, BamRecord};
use crate::csi::{read_csi, reg2bins, write_csi};
use crate::sam::CigarKind::{Match, Skip};

/// `records` on references of `2^31 - 1` bases, which need more than BAI's six levels.
fn long_bam(n_ref: usize, records: Vec<BamRecord>) -> Bam {
    let mut bam = bam_with(n_ref, records);
    for reference in &mut bam.header.references {
        reference.length = (1 << 31) - 1;
    }
    bam
}

/// The BAI builder's reads, and reads past 2^29 on reference 2, with their ends.
fn long_sample() -> Vec<(BamRecord, Option<u64>)> {
    let mut reads: Vec<_> = sample()
        .into_iter()
        .map(|(read, end)| (read, end.map(u64::from)))
        .collect();
    let unplaced = reads.iter().position(|(_, end)| end.is_none());
    let far = [
        (read("over_512m", 2, 536_870_907, 0, M10), Some(536_870_917)),
        (
            read("over_1g", 2, 1_073_741_820, 0, M10),
            Some(1_073_741_830),
        ),
        (
            read("last_2g", 2, 2_147_483_637, 0, M10),
            Some(2_147_483_647),
        ),
    ];
    let at = unplaced.expect("has unplaced reads");
    reads.splice(at..at, far);
    reads
}

#[test]
fn region_queries_through_the_index_match_a_full_scan() {
    let sample = long_sample();
    let bam = long_bam(4, sample.iter().map(|(read, _)| read.clone()).collect());
    let header = payload(&long_bam(4, Vec::new()));
    let whole = payload(&bam);
    assert!(bai_build::build_bai(&write_bam(&bam).expect("encodes")).is_err());
    let mut points = vec![0, 100_000, 300_000, 9_000_000, 1 << 31];
    for (read, end) in &sample {
        if let (Ok(beg), Some(end)) = (u64::try_from(read.pos), *end) {
            points.extend([beg.saturating_sub(1), beg, beg + 1, end - 1, end, end + 1]);
        }
    }
    points.sort_unstable();
    points.dedup();
    for (size, min_shift, depth) in [(40, 14, 6), (700, 12, 7), (60_000, 17, 5)] {
        let file = blocks(whole.chunks(size));
        let built = build_csi(&file, min_shift).expect("sorted");
        let index = read_csi(&write_csi(&built).expect("writes")).expect("reads back");
        assert_eq!(index, built);
        assert_eq!((index.depth, index.n_no_coor), (depth, Some(2)));
        let mut hits = 0;
        for ref_id in 0..4_usize {
            let here = |r: &BamRecord| usize::try_from(r.ref_id) == Ok(ref_id);
            for (i, &beg) in points.iter().enumerate() {
                for &end in &points[i + 1..] {
                    let overlaps = |r: &BamRecord, stop: Option<u64>| {
                        let start = u64::try_from(r.pos).unwrap_or(u64::MAX);
                        here(r) && start < end && stop.is_some_and(|s| s > beg)
                    };
                    let scan: Vec<&str> = sample
                        .iter()
                        .filter(|(r, stop)| overlaps(r, *stop))
                        .map(|(r, _)| r.read_name.as_str())
                        .collect();
                    let chunks = index.query_chunks(ref_id, beg, end).expect("in range");
                    let got = fetch(&file, &header, &chunks);
                    assert!(got.iter().all(here), "another reference's read");
                    let stop_of = |read: &BamRecord| {
                        let known = sample.iter().find(|(r, _)| r == read);
                        known.expect("a read of the sample").1
                    };
                    let names: Vec<&str> = got
                        .iter()
                        .filter(|r| overlaps(r, stop_of(r)))
                        .map(|r| r.read_name.as_str())
                        .collect();
                    assert_eq!(names, scan, "ref {ref_id} {beg}..{end}, shift {min_shift}");
                    hits += scan.len();
                }
            }
        }
        assert!(hits > 1000, "the scan found only {hits} reads");
        // The index must narrow the search, not point at everything.
        let narrow = |ref_id, beg| -> Vec<String> {
            let chunks = index.query_chunks(ref_id, beg, beg + 1).expect("in range");
            let found = fetch(&file, &header, &chunks);
            found.into_iter().map(|r| r.read_name).collect()
        };
        assert_eq!(narrow(0, 10_000_000), ["far", "over_64m"]);
        assert_eq!(narrow(2, 2_147_483_640), ["last_2g"]);
    }
}

#[test]
fn a_hand_derived_bam_gives_the_hand_derived_index_bytes() {
    let bam = long_bam(
        2,
        vec![
            // Covers 16_380..76_390, so it reaches into `b`'s leaf bin.
            read("a", 1, 16_380, 0, &[(Match, 10), (Skip, 60_000)]),
            read("b", 1, 80_000, 0, M10),
            read("c", 1, 81_915, 4, M10),
            read("e", 1, 600_000_000, 0, M10),
            read("d", -1, -1, 4, M10),
        ],
    );
    let whole = payload(&bam);
    // Header 34 bytes, record `a` 61 (two CIGAR operations), the others 57.
    assert_eq!(whole.len(), 34 + 61 + 4 * 57);
    // Stored blocks add 31 bytes, so they start at 0, 65 and 214.
    let file = blocks([&whole[..34], &whole[34..152], &whole[152..]].into_iter());
    let (a, b, e, e_end) = (0x41_0000_u64, 0x41_003D_u64, 0xD6_0039_u64, 0xD6_0072_u64);
    let mut want = b"CSI\x01".to_vec();
    let ints = |out: &mut Vec<u8>, v: &[u32]| v.iter().for_each(|n| out.extend(n.to_le_bytes()));
    let longs = |out: &mut Vec<u8>, v: &[u64]| v.iter().for_each(|n| out.extend(n.to_le_bytes()));
    // min_shift, depth (14 + 3 * 5 = 29 is too few bits), no aux; two references, the
    // first without bins, the second with four.
    ints(&mut want, &[14, 6, 0, 2, 0, 4]);
    // Depth 6 has leaves from (8^6 - 1) / 7 = 37449 and their parents from 4681.
    ints(&mut want, &[4681]);
    longs(&mut want, &[a]);
    ints(&mut want, &[1]);
    longs(&mut want, &[a, b]);
    // `b` and `c` are in leaf 4, which `a` is the first to overlap.
    ints(&mut want, &[37_453]);
    longs(&mut want, &[a]);
    ints(&mut want, &[1]);
    longs(&mut want, &[b, e]);
    // 600_000_000 >> 14 = 36621.
    ints(&mut want, &[74_070]);
    longs(&mut want, &[e]);
    ints(&mut want, &[1]);
    longs(&mut want, &[e, e_end]);
    // Pseudo-bin (8^7 - 1) / 7 + 1: the reads' range, three mapped, one not.
    ints(&mut want, &[299_594]);
    longs(&mut want, &[0]);
    ints(&mut want, &[2]);
    longs(&mut want, &[a, e_end, 3, 1]);
    // One read has no coordinate.
    longs(&mut want, &[1]);
    let built = write_csi(&build_csi(&file, 14).expect("sorted")).expect("writes");
    assert_eq!(crate::bgzf::decompress(&built).expect("is BGZF"), want);
}

#[test]
fn reg2bin_is_the_smallest_bin_holding_the_range() {
    let edges = [0, 1, 16_383, 16_384, 131_072, 1 << 26, LIMIT - 1, LIMIT];
    for beg in edges {
        for end in edges {
            let csi = reg2bin(u64::from(beg), u64::from(end), 14, 5);
            assert_eq!(csi, bai_build::reg2bin(beg, end), "{beg}..{end}");
        }
    }
    for (beg, end, shift, depth, want) in [
        // Eight leaves of four bases under one root.
        (0, 4, 2, 1, Some(1)),
        (3, 5, 2, 1, Some(0)),
        (4, 8, 2, 1, Some(2)),
        (31, 32, 2, 1, Some(8)),
        (31, 33, 2, 1, None),
        (4, 4, 2, 1, None),
        (1 << 31, (1 << 31) + 1, 14, 6, Some(37_449 + (1 << 17))),
        (0, 1, 0, 5, None),
        (0, 1, 14, 0, None),
        (0, 1, 59, 2, None),
    ] {
        let got = reg2bin(beg, end, shift, depth);
        assert_eq!(got, want, "{beg}..{end}, shift {shift}, depth {depth}");
        if let Some(bin) = want {
            let bins = reg2bins(beg, end, shift, depth);
            assert!(bins.contains(&bin), "{beg}..{end}");
        }
    }
}

#[test]
fn the_depth_is_the_smallest_that_covers_the_longest_reference() {
    let limit = u64::from(LIMIT);
    for (longest, shift, want) in [
        (0, 14, Ok(1)),
        (limit, 14, Ok(5)),
        (limit + 1, 14, Ok(6)),
        (u64::from(u32::MAX), 14, Ok(6)),
        (1 << 62, 59, Ok(1)),
        (1 << 31, 1, Ok(10)),
        ((1 << 31) + 1, 1, Err(CsiError::Depth { value: 11 })),
        (1, 0, Err(CsiError::MinShift { value: 0 })),
        (1, 60, Err(CsiError::MinShift { value: 60 })),
        (
            (1 << 62) + 1,
            59,
            Err(CsiError::Span {
                min_shift: 59,
                depth: 2,
            }),
        ),
    ] {
        assert_eq!(depth_for(longest, shift), want, "{longest}, shift {shift}");
    }
}

#[test]
fn bad_input_is_refused() {
    let build = |records, min_shift| {
        let mut bam = bam_with(1, records);
        bam.header.references[0].length = 100;
        build_csi(&write_bam(&bam).expect("encodes"), min_shift).map_err(|e| e.to_string())
    };
    let at = |name, pos| read(name, 0, pos, 0, M10);
    // Shift 1 needs depth 2 for 100 bases, and then covers 128.
    assert!(build(vec![at("ok", 118)], 1).is_ok());
    assert_eq!(
        build(vec![at("far", 119)], 1).expect_err("past the bins"),
        "BIO_ERR_CSI_BEYOND_SPAN: read far reaches past the bins, which cover the header's longest reference"
    );
    assert_eq!(
        build(vec![at("a", 50), at("late", 49)], 14).expect_err("unsorted"),
        "BIO_ERR_CSI_READS: BIO_ERR_BAI_UNSORTED: read late is out of order; sort the BAM by coordinate first"
    );
    let bad_shift = CsiError::MinShift { value: 0 }.to_string();
    assert_eq!(build(Vec::new(), 0).expect_err("no bins"), bad_shift);
}
