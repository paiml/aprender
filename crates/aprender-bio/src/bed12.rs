//! BED12 read and deterministic write (`BIO-BED-001`). Columns 1 to 6 and header,
//! blank-line, space, score, BOM and CRLF/bare-CR rules follow [`crate::bed`].

use crate::bed::{
    all_digits, coordinate, format_bed3, format_bed6, is_header, malformed, name_field, parse_bed6,
    refuse_bom_and_control_in_header, BedError, BedRecord,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bed12Record {
    /// Columns 1 to 6. `bed6` must be present; the writer refuses `None`.
    pub bed: BedRecord,
    pub thick_start: u64,
    pub thick_end: u64,
    /// `None` is the single field `0`; `Some` is `r,g,b`.
    pub item_rgb: Option<[u8; 3]>,
    /// `(start, size)` per block; a start is relative to the record's start.
    pub blocks: Vec<(u64, u64)>,
}

/// Reads BED12. As in UCSC files, `blockSizes` and `blockStarts` may each end
/// with one comma. Some producers write `thickStart` = `thickEnd` = `0`; this
/// reader accepts that pair for any `chromStart`.
/// A line that is not 12 columns wide is `BED_COLUMN_COUNT`.
pub fn parse(text: &str) -> Result<Vec<Bed12Record>, BedError> {
    let mut records = Vec::new();
    for (line, raw) in (1..).zip(text.lines()) {
        if raw.contains('\r') {
            return Err(malformed(line, "BED_FIELD_WHITESPACE"));
        }
        refuse_bom_and_control_in_header(line, raw)?;
        if is_header(raw) {
            continue;
        }
        let fields: Vec<&str> = raw.split('\t').collect();
        if fields.len() != 12 {
            return Err(malformed(line, "BED_COLUMN_COUNT"));
        }
        records.push(parse_line(line, &fields)?);
    }
    Ok(records)
}

/// Writes one LF-terminated line per record, with no header lines and no
/// trailing comma in the lists. [`parse`] reads it back to the same records.
pub fn format_bed12(records: &[Bed12Record]) -> Result<String, BedError> {
    let mut out = String::new();
    for (line, record) in (1..).zip(records) {
        out.push_str(&format_bed3(line, &record.bed)?);
        let Some(bed6) = &record.bed.bed6 else {
            return Err(malformed(line, "BED_COLUMN_COUNT"));
        };
        out.push_str(&format_bed6(line, bed6)?);
        check(line, record)?;
        let rgb = record
            .item_rgb
            .map_or_else(|| "0".to_owned(), |rgb| join(rgb.iter()));
        out.push_str(&format!(
            "\t{}\t{}\t{rgb}\t{}\t{}\t{}\n",
            record.thick_start,
            record.thick_end,
            record.blocks.len(),
            join(record.blocks.iter().map(|b| b.1)),
            join(record.blocks.iter().map(|b| b.0)),
        ));
    }
    Ok(out)
}

fn join<T: ToString>(items: impl Iterator<Item = T>) -> String {
    let items: Vec<String> = items.map(|item| item.to_string()).collect();
    items.join(",")
}

fn parse_line(line: usize, fields: &[&str]) -> Result<Bed12Record, BedError> {
    let bed = parse_bed6(line, &fields[..6])?;
    let thick_start = coordinate(line, fields[6])?;
    let thick_end = coordinate(line, fields[7])?;
    let item_rgb = item_rgb(line, fields[8])?;
    let count = name_field(line, fields[9])?;
    let sizes = list(line, fields[10])?;
    let starts = list(line, fields[11])?;
    let count = count.parse().ok().filter(|_| all_digits(count));
    if count != Some(sizes.len()) || count != Some(starts.len()) {
        return Err(malformed(line, "BED_BLOCK_COUNT"));
    }
    let record = Bed12Record {
        bed,
        thick_start,
        thick_end,
        item_rgb,
        blocks: starts.into_iter().zip(sizes).collect(),
    };
    check(line, &record)?;
    Ok(record)
}

/// `0`, or three integers 0 to 255 separated by commas.
fn item_rgb(line: usize, field: &str) -> Result<Option<[u8; 3]>, BedError> {
    if name_field(line, field)? == "0" {
        return Ok(None);
    }
    let parts: Option<Vec<u8>> = field
        .split(',')
        .map(|part| part.parse().ok().filter(|_| all_digits(part)))
        .collect();
    parts
        .and_then(|parts| parts.try_into().ok())
        .map(Some)
        .ok_or_else(|| malformed(line, "BED_ITEM_RGB"))
}

/// Unsigned integers separated by commas, with at most one trailing comma.
fn list(line: usize, field: &str) -> Result<Vec<u64>, BedError> {
    let items = field.strip_suffix(',').unwrap_or(field).split(',');
    items.map(|item| coordinate(line, item)).collect()
}

/// The rules on columns 7 to 12 that a [`Bed12Record`] can break.
fn check(line: usize, record: &Bed12Record) -> Result<(), BedError> {
    let refuse = |rule| Err(malformed(line, rule));
    let (start, end) = (record.bed.start, record.bed.end);
    let (thick_start, thick_end) = (record.thick_start, record.thick_end);
    // Some producers write `0` and `0` for no thick region; it is valid for any start.
    let no_thick = thick_start == 0 && thick_end == 0;
    if !no_thick && (thick_start < start || thick_end < thick_start || end < thick_end) {
        return refuse("BED_THICK_RANGE");
    }
    let Some(&(first, size)) = record.blocks.first() else {
        return refuse("BED_BLOCK_COUNT");
    };
    if first != 0 {
        return refuse("BED_BLOCK_FIRST_START");
    }
    let mut last_end = Some(size);
    for pair in record.blocks.windows(2) {
        // A block end past `u64::MAX` is past every record's end.
        let Some(previous_end) = last_end else {
            return refuse("BED_BLOCK_END");
        };
        let (next, size) = pair[1];
        // The first test bites after a zero-size block.
        if next <= pair[0].0 || next < previous_end {
            return refuse("BED_BLOCK_ORDER");
        }
        last_end = next.checked_add(size);
    }
    if last_end.is_none() || last_end != end.checked_sub(start) {
        return refuse("BED_BLOCK_END");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bed::{Bed6, Strand};

    /// The two lines of the UCSC BED format page: 3512+488 = 4000 = 5000-1000
    /// and 3601+399 = 4000 = 6000-2000.
    const UCSC: &str = "chr22\t1000\t5000\tcloneA\t960\t+\t1000\t5000\t0\t2\t567,488,\t0,3512\n\
        chr22\t2000\t6000\tcloneB\t900\t-\t2000\t6000\t0\t2\t433,399,\t0,3601\n";

    fn clone_a() -> Bed12Record {
        Bed12Record {
            bed: BedRecord {
                chrom: "chr22".to_owned(),
                start: 1000,
                end: 5000,
                bed6: Some(Bed6 {
                    name: "cloneA".to_owned(),
                    score: 960,
                    strand: Strand::Plus,
                }),
            },
            thick_start: 1000,
            thick_end: 5000,
            item_rgb: None,
            blocks: vec![(0, 567), (3512, 488)],
        }
    }

    /// `cloneA` with columns 7 to 12 replaced.
    fn with_tail(tail: &str) -> String {
        format!("chr22\t1000\t5000\tcloneA\t960\t+\t{tail}\n")
    }

    #[test]
    fn reads_the_ucsc_example_and_writes_it_without_trailing_commas() {
        let got = parse(UCSC).expect("valid BED12");
        assert_eq!(got[0], clone_a());
        assert_eq!(got[1].blocks, [(0, 433), (3601, 399)]);
        let text = format_bed12(&got).expect("writes");
        assert_eq!(
            text,
            "chr22\t1000\t5000\tcloneA\t960\t+\t1000\t5000\t0\t2\t567,488\t0,3512\n\
             chr22\t2000\t6000\tcloneB\t900\t-\t2000\t6000\t0\t2\t433,399\t0,3601\n"
        );
        assert_eq!(parse(&text).expect("reads back"), got);
    }

    /// Some producers write `0` and `0` for a record with no thick region, with
    /// `chromStart` above 0. This reader accepts that and round-trips it. A `0`/`5000`
    /// range is still refused when `chromStart > 0` (with `chromStart` 0 the `0`/`0` pair
    /// already passed the thick-range rule).
    #[test]
    fn accepts_zero_thick_range_as_no_thick_region() {
        let text = with_tail("0\t0\t0\t1\t4000\t0");
        let got = parse(&text).expect("0/0 is the no-thick-region encoding");
        assert_eq!((got[0].thick_start, got[0].thick_end), (0, 0));
        assert_eq!(
            parse(&format_bed12(&got).expect("writes")).expect("reads back"),
            got
        );
        let half = parse(&with_tail("0\t5000\t0\t1\t4000\t0"));
        assert!(
            half.is_err(),
            "thick 0/5000 with chromStart > 0 must stay refused"
        );
    }

    #[test]
    fn accepts_the_edges_and_round_trips_them() {
        let max = u64::MAX;
        let lines = [
            // Adjacent blocks, thick part empty, colour at both ends of its range.
            with_tail("1000\t1000\t0,128,255\t2\t10,3990\t0,10"),
            with_tail("5000\t5000\t0,0,0\t1\t4000\t0"),
            // A trailing comma on either list.
            with_tail("2000\t3000\t0\t1\t4000,\t0,"),
            // A zero-size block inside the record, and a zero-length record.
            with_tail("2000\t3000\t0\t3\t10,0,1\t0,20,3999"),
            "c\t7\t7\tn\t0\t.\t7\t7\t0\t1\t0\t0\n".to_owned(),
            format!("c\t0\t{max}\tn\t0\t.\t0\t{max}\t0\t2\t1,1\t0,{}\n", max - 1),
        ];
        let want = [
            vec![(0, 10), (10, 3990)],
            vec![(0, 4000)],
            vec![(0, 4000)],
            vec![(0, 10), (20, 0), (3999, 1)],
            vec![(0, 0)],
            vec![(0, 1), (max - 1, 1)],
        ];
        let got = parse(&lines.concat()).expect("all valid");
        let got_blocks: Vec<_> = got.iter().map(|r| r.blocks.clone()).collect();
        assert_eq!(got_blocks, want);
        // `0` and `0,0,0` stay distinct.
        let rgb: Vec<_> = got.iter().take(3).map(|r| r.item_rgb).collect();
        assert_eq!(rgb, [Some([0, 128, 255]), Some([0, 0, 0]), None]);
        let text = format_bed12(&got).expect("writes");
        assert_eq!(parse(&text).expect("reads back"), got);
    }

    /// Every case runs, so one failure does not hide the next.
    #[test]
    fn reader_refuses_each_rule_by_name() {
        let max = u64::MAX;
        let last = with_tail(&format!("1000\t5000\t0\t2\t1,{max}\t0,4001"));
        let inner = with_tail(&format!("1000\t5000\t0\t3\t1,{max},1\t0,1,3999"));
        let tails = [
            ("999\t5000\t0\t1\t4000\t0", "BED_THICK_RANGE"),
            ("1000\t5001\t0\t1\t4000\t0", "BED_THICK_RANGE"),
            ("3000\t2999\t0\t1\t4000\t0", "BED_THICK_RANGE"),
            ("x\t5000\t0\t1\t4000\t0", "BED_COORD_NOT_INTEGER"),
            ("1000\t-1\t0\t1\t4000\t0", "BED_COORD_NOT_INTEGER"),
            ("1000\t5000\t0,0,256\t1\t4000\t0", "BED_ITEM_RGB"),
            ("1000\t5000\t0,0\t1\t4000\t0", "BED_ITEM_RGB"),
            ("1000\t5000\t0,0,0,0\t1\t4000\t0", "BED_ITEM_RGB"),
            ("1000\t5000\t0,0,+1\t1\t4000\t0", "BED_ITEM_RGB"),
            ("1000\t5000\t0,0,0,\t1\t4000\t0", "BED_ITEM_RGB"),
            ("1000\t5000\t.\t1\t4000\t0", "BED_ITEM_RGB"),
            ("1000\t5000\t0\t0\t4000\t0", "BED_BLOCK_COUNT"),
            ("1000\t5000\t0\t+1\t4000\t0", "BED_BLOCK_COUNT"),
            ("1000\t5000\t0\tx\t4000\t0", "BED_BLOCK_COUNT"),
            ("1000\t5000\t0\t1\t10,3990\t0,10", "BED_BLOCK_COUNT"),
            ("1000\t5000\t0\t2\t4000\t0,10", "BED_BLOCK_COUNT"),
            ("1000\t5000\t0\t2\t10,3990\t0", "BED_BLOCK_COUNT"),
            ("1000\t5000\t0\t1\t4000,,\t0", "BED_EMPTY_FIELD"),
            ("1000\t5000\t0\t1\t,4000\t0", "BED_EMPTY_FIELD"),
            ("1000\t5000\t0\t1\t4000\t,", "BED_EMPTY_FIELD"),
            ("1000\t5000\t0\t1\t+4000\t0", "BED_COORD_NOT_INTEGER"),
            (
                "1000\t5000\t0\t1\t18446744073709551616\t0",
                "BED_COORD_NOT_INTEGER",
            ),
            ("1000\t5000\t0\t1\t\t0", "BED_EMPTY_FIELD"),
            ("1000\t5000\t0\t1\t4000\t0 ", "BED_FIELD_WHITESPACE"),
            ("1000\t5000\t0\t1\t3999\t1", "BED_BLOCK_FIRST_START"),
            ("1000\t5000\t0\t2\t11,3990\t0,10", "BED_BLOCK_ORDER"),
            ("1000\t5000\t0\t3\t1,10,1\t0,3999,50", "BED_BLOCK_ORDER"),
            ("1000\t5000\t0\t2\t0,4000\t0,0", "BED_BLOCK_ORDER"),
            ("1000\t5000\t0\t1\t3999\t0", "BED_BLOCK_END"),
            ("1000\t5000\t0\t1\t4001\t0", "BED_BLOCK_END"),
            ("1000\t5000\t0\t1\t4000", "BED_COLUMN_COUNT"),
            ("1000\t5000\t0\t1\t4000\t0\tx", "BED_COLUMN_COUNT"),
        ];
        let mut cases: Vec<(String, &str)> = tails
            .iter()
            .map(|&(tail, rule)| (with_tail(tail), rule))
            .collect();
        cases.extend([
            // An end past u64::MAX, in the last block and in an inner one. Wrapping
            // arithmetic would give ends of 4000 and 0 and accept both.
            (last, "BED_BLOCK_END"),
            (inner, "BED_BLOCK_END"),
            (UCSC.replace("\t+\t", "\tx\t"), "BED_STRAND"),
            (UCSC.replace("960", "1001"), "BED_SCORE_RANGE"),
            (
                UCSC.replace("1000\t5000\tc", "5001\t5000\tc"),
                "BED_END_BEFORE_START",
            ),
            (format!("#a\rb\n{UCSC}"), "BED_FIELD_WHITESPACE"),
            (format!("#a\u{feff}\n{UCSC}"), "BED_FIELD_BOM"),
            ("chr1\t1\t2\n".to_owned(), "BED_COLUMN_COUNT"),
        ]);
        let wrong: Vec<_> = cases
            .iter()
            .map(|(text, rule)| (text, parse(text), Err(malformed(1, rule))))
            .filter(|(_, got, want)| got != want)
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn headers_are_skipped_and_counted_in_line_numbers() {
        let text = format!("track name=x\n#c\n{UCSC}");
        assert_eq!(parse(&text).expect("valid").len(), 2);
        let bad = text.replace("433,399,", "433,398,");
        assert_eq!(parse(&bad), Err(malformed(4, "BED_BLOCK_END")));
    }

    #[test]
    fn writer_refuses_each_rule_by_name() {
        type Break = fn(&mut Bed12Record);
        let cases: [(Break, &str); 12] = [
            (|r| r.bed.bed6 = None, "BED_COLUMN_COUNT"),
            (|r| r.bed.chrom = "track".to_owned(), "BED_RESERVED_CHROM"),
            (|r| r.bed.start = 5001, "BED_END_BEFORE_START"),
            (
                |r| r.bed.bed6.as_mut().expect("bed6").score = 1001,
                "BED_SCORE_RANGE",
            ),
            (|r| r.thick_start = 999, "BED_THICK_RANGE"),
            (|r| r.thick_end = 5001, "BED_THICK_RANGE"),
            (|r| r.thick_end = 999, "BED_THICK_RANGE"),
            (|r| r.blocks.clear(), "BED_BLOCK_COUNT"),
            (|r| r.blocks[0].0 = 1, "BED_BLOCK_FIRST_START"),
            (|r| r.blocks.swap(0, 1), "BED_BLOCK_FIRST_START"),
            (|r| r.blocks[0].1 = 3513, "BED_BLOCK_ORDER"),
            (|r| r.blocks[1].1 = u64::MAX, "BED_BLOCK_END"),
        ];
        let mut wrong = Vec::new();
        for (index, (break_it, rule)) in cases.into_iter().enumerate() {
            let mut bad = clone_a();
            break_it(&mut bad);
            let got = format_bed12(&[clone_a(), bad]);
            if got != Err(malformed(2, rule)) {
                wrong.push((index, rule, got));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn pins_bed12_interop_strictness_and_refusal_table() {
        use crate::refusal_registry_tests::{parse_rows, REGISTRY};
        use std::collections::BTreeSet;

        assert_eq!(
            parse(&UCSC.replace('\n', "\r\n")).expect("CRLF BED12"),
            parse(UCSC).expect("LF BED12")
        );
        for (input, rule) in [
            ("\n", "BED_COLUMN_COUNT"),
            ("chr1 1000 5000\n", "BED_COLUMN_COUNT"),
            ("#chrom\tstart\tend\n", "BED_COLUMN_COUNT"),
            (&UCSC.replace("\t960\t", "\t.\t"), "BED_SCORE_RANGE"),
            (&UCSC.replace("\t960\t", "\t1.5\t"), "BED_SCORE_RANGE"),
            ("chr22\t1000\t5000\r", "BED_FIELD_WHITESPACE"),
        ] {
            assert_eq!(parse(input), Err(malformed(1, rule)), "{input:?}");
        }
        let executed: BTreeSet<String> = [
            ("BED_THICK_RANGE", with_tail("999\t5000\t0\t1\t4000\t0")),
            ("BED_ITEM_RGB", with_tail("1000\t5000\t0,0,256\t1\t4000\t0")),
            ("BED_BLOCK_COUNT", with_tail("1000\t5000\t0\t0\t4000\t0")),
            (
                "BED_BLOCK_FIRST_START",
                with_tail("1000\t5000\t0\t1\t3999\t1"),
            ),
            (
                "BED_BLOCK_ORDER",
                with_tail("1000\t5000\t0\t2\t11,3990\t0,10"),
            ),
            ("BED_BLOCK_END", with_tail("1000\t5000\t0\t1\t3999\t0")),
        ]
        .into_iter()
        .map(|(code, text)| {
            let err = parse(&text).expect_err("expected refusal").to_string();
            assert!(err.starts_with(&format!("BIO_ERR_{code}: ")), "{err}");
            code.to_owned()
        })
        .collect();
        let listed: BTreeSet<String> = parse_rows(REGISTRY)
            .expect("registry parses")
            .into_iter()
            .filter(|r| r.format == "bed12" && r.status == "implemented")
            .map(|r| r.code)
            .collect();
        assert_eq!(executed, listed, "BED12 defects and BED12 table rows");
    }
}
