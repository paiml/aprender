#![forbid(unsafe_code)]
//! Deterministic per-position alignment pileup over SAM records (`BIO-PILEUP-001`).
//!
//! [`pileup_sam_records`] walks each placed read's CIGAR and tallies, for every
//! reference position, the base calls, deletions and insertions that read
//! contributes. The output is a pure function of the multiset of reads: input
//! order never changes a count, and columns come out sorted by `(contig, pos)`.
//!
//! Conventions:
//! - `M`, `=`, `X` place one base call per reference position and advance both
//!   cursors. A base call dropped by `min_baseq` contributes nothing, depth included.
//! - `D` adds one depth and one `deletions` at each deleted position. It carries no
//!   base and no quality.
//! - `N` is an intron skip: it moves the reference cursor and adds no depth.
//! - `I` is attributed to the last reference position the read covered with `M`,
//!   `=`, `X` or `D`, counted once per run of insertions (`insertions_after`). A
//!   leading insertion has no such position and is not counted.
//! - `S`, `H` and `P` never touch a reference position. `S` consumes SEQ bases;
//!   `H` and `P` consume nothing.
//! - SEQ `*` means the bases are unknown: they are counted as `N` and carry no
//!   quality. CIGAR `*` means the read carries no alignment, so its SEQ is not
//!   compared with a CIGAR.
//! - Columns with `depth == 0` are not emitted.

use std::collections::BTreeMap;
use std::fmt;

use crate::sam::{CigarKind, CigarOp, SamRecord};

/// Longest CIGAR operation length, as BAM stores it (28 bits).
const MAX_CIGAR_OP_LEN: u32 = (1 << 28) - 1;

/// Most reference bases one record may span through `M`, `=`, `X` and `D`. Each adds
/// a column per base even when SEQ is `*`, so this bounds the columns a record creates.
const MAX_REFERENCE_SPAN: u64 = 1 << 20;

/// Phred+33 offset of SAM QUAL.
const PHRED_OFFSET: u8 = 33;

/// Columns of one pileup, keyed by contig name and then 0-based position.
type Columns = BTreeMap<String, BTreeMap<u64, PileupColumn>>;

/// Filters that decide which reads and base calls enter the pileup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PileupConfig {
    /// Reads with `MAPQ` below this are dropped.
    pub min_mapq: u8,
    /// Base calls with a Phred quality below this are dropped. Applies only where
    /// QUAL is present.
    pub min_baseq: u8,
    /// Reads with any of these FLAG bits set are dropped. The default `0x0704` is
    /// unmapped `0x4`, secondary `0x100`, QC-fail `0x200` and duplicate `0x400`,
    /// the `samtools mpileup` default.
    pub exclude_flag_mask: u16,
}

impl Default for PileupConfig {
    fn default() -> Self {
        Self {
            min_mapq: 0,
            min_baseq: 0,
            exclude_flag_mask: 0x0704,
        }
    }
}

/// The pileup at one reference position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PileupColumn {
    /// Reference name (`RNAME`).
    pub contig: String,
    /// 0-based reference coordinate.
    pub pos: u64,
    /// Counted base calls plus deletions at `pos`.
    pub depth: u32,
    /// Case-insensitive `A` calls.
    pub count_a: u32,
    /// Case-insensitive `C` calls.
    pub count_c: u32,
    /// Case-insensitive `G` calls.
    pub count_g: u32,
    /// Case-insensitive `T` calls.
    pub count_t: u32,
    /// Every other base call, including `N` and unknown SEQ.
    pub count_n: u32,
    /// Reads with a CIGAR `D` at `pos`.
    pub deletions: u32,
    /// Reads with a CIGAR `I` immediately after `pos`.
    pub insertions_after: u32,
    /// Sum of Phred scores of the counted base calls that carry a quality. Integer
    /// arithmetic only, so the caller forms the mean as `qual_sum / n`.
    pub qual_sum: u64,
}

impl PileupColumn {
    fn new(contig: &str, pos: u64) -> Self {
        Self {
            contig: contig.to_owned(),
            pos,
            depth: 0,
            count_a: 0,
            count_c: 0,
            count_g: 0,
            count_t: 0,
            count_n: 0,
            deletions: 0,
            insertions_after: 0,
            qual_sum: 0,
        }
    }

    /// The highest-count base among `A`, `C`, `G` and `T`. A tie goes to the
    /// earlier letter in `A < C < G < T`. `None` when all four counts are zero.
    #[must_use]
    pub fn consensus_base(&self) -> Option<u8> {
        let counts = [
            (b'A', self.count_a),
            (b'C', self.count_c),
            (b'G', self.count_g),
            (b'T', self.count_t),
        ];
        let mut best: Option<(u8, u32)> = None;
        for (base, count) in counts {
            if count == 0 {
                continue;
            }
            match best {
                Some((_, best_count)) if count <= best_count => {}
                _ => best = Some((base, count)),
            }
        }
        best.map(|(base, _)| base)
    }
}

/// Refusal raised by [`pileup_sam_records`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PileupError {
    /// The CIGAR's query-consuming length differs from the SEQ length.
    CigarSeqMismatch {
        read_name: String,
        cigar_query_len: usize,
        seq_len: usize,
    },
    /// The QUAL length differs from the SEQ length.
    QualLengthMismatch {
        read_name: String,
        seq_len: usize,
        qual_len: usize,
    },
    /// The CIGAR is malformed: a zero or oversized operation, misplaced clipping,
    /// or a placed alignment with no RNAME or POS.
    InvalidCigar(String),
    /// A position or a counter overflowed.
    CoordinateOverflow { contig: String, pos: u64 },
}

impl fmt::Display for PileupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CigarSeqMismatch {
                read_name,
                cigar_query_len,
                seq_len,
            } => write!(
                f,
                "{read_name}: CIGAR consumes {cigar_query_len} query bases but SEQ has {seq_len}"
            ),
            Self::QualLengthMismatch {
                read_name,
                seq_len,
                qual_len,
            } => write!(
                f,
                "{read_name}: SEQ has {seq_len} bases but QUAL has {qual_len}"
            ),
            Self::InvalidCigar(reason) => write!(f, "invalid CIGAR: {reason}"),
            Self::CoordinateOverflow { contig, pos } => {
                write!(
                    f,
                    "pileup coordinate or count overflow on {contig} at {pos}"
                )
            }
        }
    }
}

impl std::error::Error for PileupError {}

/// Piles up `records` into one [`PileupColumn`] per covered `(contig, pos)`.
///
/// Every record is validated, including the ones the filters drop, so malformed
/// input is always refused. Records excluded by `exclude_flag_mask` or `min_mapq`
/// contribute nothing.
///
/// # Errors
///
/// Returns [`PileupError`] for a CIGAR/SEQ or QUAL/SEQ length mismatch, a malformed
/// CIGAR, or a coordinate or counter overflow. It never panics on malformed input.
pub fn pileup_sam_records(
    records: &[SamRecord],
    config: &PileupConfig,
) -> Result<Vec<PileupColumn>, PileupError> {
    let mut columns: Columns = BTreeMap::new();
    for record in records {
        validate_record(record)?;
        if !passes_filters(record, config) {
            continue;
        }
        if let Some((contig, start)) = placement(record)? {
            walk_read(record, contig, start, config, &mut columns)?;
        }
    }
    Ok(columns
        .into_values()
        .flat_map(BTreeMap::into_values)
        .filter(|column| column.depth > 0)
        .collect())
}

fn read_name(record: &SamRecord) -> &str {
    record.qname.as_deref().unwrap_or("*")
}

fn overflow(contig: &str, pos: u64) -> PileupError {
    PileupError::CoordinateOverflow {
        contig: contig.to_owned(),
        pos,
    }
}

/// Increments a counter, refusing to wrap.
fn bump(counter: &mut u32, contig: &str, pos: u64) -> Result<(), PileupError> {
    *counter = counter
        .checked_add(1)
        .ok_or_else(|| overflow(contig, pos))?;
    Ok(())
}

fn consumes_reference(kind: CigarKind) -> bool {
    matches!(
        kind,
        CigarKind::Match
            | CigarKind::SeqMatch
            | CigarKind::SeqMismatch
            | CigarKind::Deletion
            | CigarKind::Skip
    )
}

/// Total query-consuming length, or `None` if it overflows `usize`.
fn query_length(cigar: &[CigarOp]) -> Option<usize> {
    cigar
        .iter()
        .filter(|op| op.kind.consumes_query())
        .try_fold(0usize, |total, op| {
            total.checked_add(usize::try_from(op.len).ok()?)
        })
}

fn validate_record(record: &SamRecord) -> Result<(), PileupError> {
    let name = read_name(record);
    if !record.cigar.is_empty() {
        validate_cigar(&record.cigar, name)?;
        if let Some(seq) = &record.seq {
            let cigar_query_len = query_length(&record.cigar).ok_or_else(|| {
                PileupError::InvalidCigar(format!("{name}: CIGAR query length overflows"))
            })?;
            if cigar_query_len != seq.len() {
                return Err(PileupError::CigarSeqMismatch {
                    read_name: name.to_owned(),
                    cigar_query_len,
                    seq_len: seq.len(),
                });
            }
        }
    }
    let seq_len = record.seq.as_ref().map_or(0, String::len);
    if let Some(qual) = &record.qual {
        if qual.len() != seq_len {
            return Err(PileupError::QualLengthMismatch {
                read_name: name.to_owned(),
                seq_len,
                qual_len: qual.len(),
            });
        }
    }
    Ok(())
}

fn validate_cigar(cigar: &[CigarOp], name: &str) -> Result<(), PileupError> {
    if let Some(op) = cigar
        .iter()
        .find(|op| !(1..=MAX_CIGAR_OP_LEN).contains(&op.len))
    {
        return Err(PileupError::InvalidCigar(format!(
            "{name}: operation {}{} is outside 1..=2^28-1",
            op.len,
            op.kind.as_char()
        )));
    }
    let span: u64 = cigar
        .iter()
        .filter(|op| {
            matches!(
                op.kind,
                CigarKind::Match
                    | CigarKind::SeqMatch
                    | CigarKind::SeqMismatch
                    | CigarKind::Deletion
            )
        })
        .map(|op| u64::from(op.len))
        .sum();
    if span > MAX_REFERENCE_SPAN {
        return Err(PileupError::InvalidCigar(format!(
            "{name}: {span} reference bases exceed the per-record limit of {MAX_REFERENCE_SPAN}"
        )));
    }
    let kinds: Vec<CigarKind> = cigar.iter().map(|op| op.kind).collect();
    if clips_well_placed(&kinds) {
        Ok(())
    } else {
        Err(PileupError::InvalidCigar(format!(
            "{name}: clipping must be leading H then S, or trailing S then H, with no clip inside"
        )))
    }
}

/// Clips may appear only as a leading `H* S*` run or a trailing `S* H*` run.
fn clips_well_placed(kinds: &[CigarKind]) -> bool {
    let is_clip = |kind: &CigarKind| matches!(kind, CigarKind::HardClip | CigarKind::SoftClip);
    let lead = kinds.iter().take_while(|kind| is_clip(kind)).count();
    let trail = kinds[lead..]
        .iter()
        .rev()
        .take_while(|kind| is_clip(kind))
        .count();
    let middle_clip_free = !kinds[lead..kinds.len() - trail].iter().any(is_clip);
    let head_ok = !kinds[..lead]
        .windows(2)
        .any(|pair| matches!(pair, [CigarKind::SoftClip, CigarKind::HardClip]));
    let tail_ok = !kinds[kinds.len() - trail..]
        .windows(2)
        .any(|pair| matches!(pair, [CigarKind::HardClip, CigarKind::SoftClip]));
    middle_clip_free && head_ok && tail_ok
}

fn passes_filters(record: &SamRecord, config: &PileupConfig) -> bool {
    (record.flag & config.exclude_flag_mask) == 0 && record.mapq >= config.min_mapq
}

/// The `(RNAME, 0-based start)` of a read that consumes reference, or `None` for a
/// read with no reference-consuming operation.
fn placement(record: &SamRecord) -> Result<Option<(&str, u64)>, PileupError> {
    if !record.cigar.iter().any(|op| consumes_reference(op.kind)) {
        return Ok(None);
    }
    match (record.rname.as_deref(), record.pos) {
        (Some(contig), pos) if pos > 0 => Ok(Some((contig, u64::from(pos - 1)))),
        _ => Err(PileupError::InvalidCigar(format!(
            "{}: CIGAR consumes the reference but RNAME/POS are unavailable",
            read_name(record)
        ))),
    }
}

fn walk_read(
    record: &SamRecord,
    contig: &str,
    start: u64,
    config: &PileupConfig,
    columns: &mut Columns,
) -> Result<(), PileupError> {
    let per_pos = columns.entry(contig.to_owned()).or_default();
    let mut walk = ReadWalk {
        contig,
        per_pos,
        bases: ReadBases {
            seq: record.seq.as_deref().map(str::as_bytes),
            qual: record.qual.as_deref().map(str::as_bytes),
        },
        min_baseq: config.min_baseq,
        rpos: start,
        qpos: 0,
        last_ref: None,
        insertion_open: false,
    };
    for op in &record.cigar {
        walk.apply(*op)?;
    }
    Ok(())
}

/// The bases of one read. Absent SEQ or QUAL reads as `N` with no quality.
struct ReadBases<'a> {
    seq: Option<&'a [u8]>,
    qual: Option<&'a [u8]>,
}

impl ReadBases<'_> {
    /// The base and Phred quality at query index `qpos`.
    fn call(&self, qpos: u64) -> (u8, Option<u8>) {
        let index = usize::try_from(qpos).ok();
        let base = self
            .seq
            .and_then(|seq| index.and_then(|i| seq.get(i)))
            .copied()
            .unwrap_or(b'N');
        let phred = self
            .qual
            .and_then(|qual| index.and_then(|i| qual.get(i)))
            .map(|q| q.saturating_sub(PHRED_OFFSET));
        (base, phred)
    }
}

/// Cursor state while one read's CIGAR is walked.
struct ReadWalk<'a> {
    contig: &'a str,
    per_pos: &'a mut BTreeMap<u64, PileupColumn>,
    bases: ReadBases<'a>,
    min_baseq: u8,
    /// Current 0-based reference position.
    rpos: u64,
    /// Current query (SEQ) index.
    qpos: u64,
    /// Last reference position covered by `M`, `=`, `X` or `D`; `None` after `N`.
    last_ref: Option<u64>,
    /// Set by an `I`, cleared by any reference-consuming operation, so a run of
    /// insertions counts once.
    insertion_open: bool,
}

impl ReadWalk<'_> {
    fn apply(&mut self, op: CigarOp) -> Result<(), PileupError> {
        match op.kind {
            CigarKind::Match | CigarKind::SeqMatch | CigarKind::SeqMismatch => self.align(op.len),
            CigarKind::Deletion => self.delete(op.len),
            CigarKind::Skip => self.skip(op.len),
            CigarKind::Insertion => self.insert(op.len),
            CigarKind::SoftClip => {
                self.qpos += u64::from(op.len);
                Ok(())
            }
            CigarKind::HardClip | CigarKind::Padding => Ok(()),
        }
    }

    fn column(&mut self, pos: u64) -> &mut PileupColumn {
        let contig = self.contig;
        self.per_pos
            .entry(pos)
            .or_insert_with(|| PileupColumn::new(contig, pos))
    }

    fn advance(&mut self, by: u64) -> Result<(), PileupError> {
        self.rpos = self
            .rpos
            .checked_add(by)
            .ok_or_else(|| overflow(self.contig, self.rpos))?;
        Ok(())
    }

    fn mark_aligned(&mut self, pos: u64) {
        self.last_ref = Some(pos);
        self.insertion_open = false;
    }

    fn align(&mut self, len: u32) -> Result<(), PileupError> {
        for _ in 0..len {
            let pos = self.rpos;
            let (base, phred) = self.bases.call(self.qpos);
            self.add_base(pos, base, phred)?;
            self.mark_aligned(pos);
            self.advance(1)?;
            self.qpos += 1;
        }
        Ok(())
    }

    fn add_base(&mut self, pos: u64, base: u8, phred: Option<u8>) -> Result<(), PileupError> {
        if phred.is_some_and(|q| q < self.min_baseq) {
            return Ok(());
        }
        let contig = self.contig;
        let column = self.column(pos);
        bump(&mut column.depth, contig, pos)?;
        bump(base_count(column, base), contig, pos)?;
        if let Some(q) = phred {
            column.qual_sum = column
                .qual_sum
                .checked_add(u64::from(q))
                .ok_or_else(|| overflow(contig, pos))?;
        }
        Ok(())
    }

    fn delete(&mut self, len: u32) -> Result<(), PileupError> {
        for _ in 0..len {
            let pos = self.rpos;
            self.add_deletion(pos)?;
            self.mark_aligned(pos);
            self.advance(1)?;
        }
        Ok(())
    }

    fn add_deletion(&mut self, pos: u64) -> Result<(), PileupError> {
        let contig = self.contig;
        let column = self.column(pos);
        bump(&mut column.depth, contig, pos)?;
        bump(&mut column.deletions, contig, pos)
    }

    fn skip(&mut self, len: u32) -> Result<(), PileupError> {
        self.advance(u64::from(len))?;
        self.last_ref = None;
        self.insertion_open = false;
        Ok(())
    }

    fn insert(&mut self, len: u32) -> Result<(), PileupError> {
        if let (Some(anchor), false) = (self.last_ref, self.insertion_open) {
            let contig = self.contig;
            let column = self.column(anchor);
            bump(&mut column.insertions_after, contig, anchor)?;
        }
        self.insertion_open = true;
        self.qpos += u64::from(len);
        Ok(())
    }
}

fn base_count(column: &mut PileupColumn, base: u8) -> &mut u32 {
    match base.to_ascii_uppercase() {
        b'A' => &mut column.count_a,
        b'C' => &mut column.count_c,
        b'G' => &mut column.count_g,
        b'T' => &mut column.count_t,
        _ => &mut column.count_n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sam::Next;

    /// Parses a test CIGAR such as `"2=1X"`.
    fn cigar(text: &str) -> Vec<CigarOp> {
        let mut ops = Vec::new();
        let mut len = 0u32;
        for ch in text.chars() {
            if let Some(digit) = ch.to_digit(10) {
                len = len * 10 + digit;
                continue;
            }
            let kind = match ch {
                'M' => CigarKind::Match,
                'I' => CigarKind::Insertion,
                'D' => CigarKind::Deletion,
                'N' => CigarKind::Skip,
                'S' => CigarKind::SoftClip,
                'H' => CigarKind::HardClip,
                'P' => CigarKind::Padding,
                '=' => CigarKind::SeqMatch,
                'X' => CigarKind::SeqMismatch,
                other => panic!("test CIGAR has unknown op {other:?}"),
            };
            ops.push(CigarOp { len, kind });
            len = 0;
        }
        ops
    }

    /// A read on `chr1` named `r`.
    fn read(
        pos: u32,
        flag: u16,
        mapq: u8,
        cigar_text: &str,
        seq: Option<&str>,
        qual: Option<&str>,
    ) -> SamRecord {
        SamRecord {
            qname: Some("r".to_owned()),
            flag,
            rname: Some("chr1".to_owned()),
            pos,
            mapq,
            cigar: cigar(cigar_text),
            rnext: Next::Unavailable,
            pnext: 0,
            tlen: 0,
            seq: seq.map(str::to_owned),
            qual: qual.map(str::to_owned),
            tags: Vec::new(),
        }
    }

    fn col(
        contig: &str,
        pos: u64,
        counts: [u32; 5],
        depth: u32,
        deletions: u32,
        insertions_after: u32,
        qual_sum: u64,
    ) -> PileupColumn {
        PileupColumn {
            contig: contig.to_owned(),
            pos,
            depth,
            count_a: counts[0],
            count_c: counts[1],
            count_g: counts[2],
            count_t: counts[3],
            count_n: counts[4],
            deletions,
            insertions_after,
            qual_sum,
        }
    }

    fn pileup(reads: &[SamRecord]) -> Result<Vec<PileupColumn>, PileupError> {
        pileup_sam_records(reads, &PileupConfig::default())
    }

    #[test]
    fn default_config_matches_samtools_flag_filter() {
        let config = PileupConfig::default();
        assert_eq!(config.min_mapq, 0);
        assert_eq!(config.min_baseq, 0);
        assert_eq!(config.exclude_flag_mask, 0x0704);
    }

    #[test]
    fn hand_computed_multi_read_pileup() {
        let reads = vec![
            // R1: plain match, 0-based rpos 0..=3 = A C G T.
            read(1, 0, 60, "4M", Some("ACGT"), Some("IIII")),
            // R2: `=` then `X`; the lowercase `a` at rpos 3 counts as A.
            read(2, 0, 60, "2=1X", Some("GTa"), Some("III")),
            // R3: deletion at rpos 4.
            read(3, 0, 60, "2M1D1M", Some("TAG"), Some("III")),
            // R4: duplicate, dropped by the default flag mask.
            read(1, 0x400, 60, "4M", Some("TTTT"), Some("IIII")),
            // R6: intron over rpos 1..=2 adds no depth there.
            read(1, 0, 60, "1M2N1M", Some("AC"), Some("II")),
            // R7: hard clip, soft clip (bases ignored) and padding.
            read(1, 0, 60, "1H2S1M1P1M", Some("CCAT"), Some("%%II")),
            // R8: insertion after rpos 1.
            read(1, 0, 60, "2M1I1M", Some("ACGT"), Some("IIII")),
        ];
        let expected = vec![
            col("chr1", 0, [4, 0, 0, 0, 0], 4, 0, 0, 160),
            col("chr1", 1, [0, 2, 1, 1, 0], 4, 0, 1, 160),
            col("chr1", 2, [0, 0, 1, 3, 0], 4, 0, 0, 160),
            col("chr1", 3, [2, 1, 0, 1, 0], 4, 0, 0, 160),
            col("chr1", 4, [0, 0, 0, 0, 0], 1, 1, 0, 0),
            col("chr1", 5, [0, 0, 1, 0, 0], 1, 0, 0, 40),
        ];
        let columns = pileup(&reads).expect("hand-built reads are valid");
        assert_eq!(columns, expected);

        let consensus: Vec<Option<u8>> = columns.iter().map(PileupColumn::consensus_base).collect();
        assert_eq!(
            consensus,
            vec![
                Some(b'A'),
                Some(b'C'),
                Some(b'T'),
                Some(b'A'),
                None,
                Some(b'G')
            ]
        );
    }

    #[test]
    fn n_skip_adds_no_depth_and_splits_the_read() {
        let reads = [read(1, 0, 60, "1M5N1M", Some("AC"), None)];
        let columns = pileup(&reads).expect("valid");
        let positions: Vec<u64> = columns.iter().map(|c| c.pos).collect();
        assert_eq!(positions, vec![0, 6]);
        assert!(columns.iter().all(|c| c.depth == 1 && c.deletions == 0));
    }

    #[test]
    fn ambiguous_and_lowercase_bases_fold_into_acgt_or_n() {
        let reads = [read(1, 0, 60, "3M", Some("nXa"), None)];
        let columns = pileup(&reads).expect("valid");
        assert_eq!(
            columns,
            vec![
                col("chr1", 0, [0, 0, 0, 0, 1], 1, 0, 0, 0),
                col("chr1", 1, [0, 0, 0, 0, 1], 1, 0, 0, 0),
                col("chr1", 2, [1, 0, 0, 0, 0], 1, 0, 0, 0),
            ]
        );
    }

    #[test]
    fn unknown_seq_counts_as_n_without_quality() {
        let reads = [read(1, 0, 60, "2M", None, None)];
        let columns = pileup(&reads).expect("valid");
        assert_eq!(
            columns,
            vec![
                col("chr1", 0, [0, 0, 0, 0, 1], 1, 0, 0, 0),
                col("chr1", 1, [0, 0, 0, 0, 1], 1, 0, 0, 0),
            ]
        );
    }

    #[test]
    fn min_mapq_drops_low_mapq_reads() {
        let reads = [
            read(1, 0, 10, "1M", Some("A"), None),
            read(1, 0, 30, "1M", Some("G"), None),
        ];
        let config = PileupConfig {
            min_mapq: 20,
            ..PileupConfig::default()
        };
        let columns = pileup_sam_records(&reads, &config).expect("valid");
        assert_eq!(columns, vec![col("chr1", 0, [0, 0, 1, 0, 0], 1, 0, 0, 0)]);
    }

    #[test]
    fn min_baseq_drops_low_quality_calls_and_their_depth() {
        let reads = [read(1, 0, 60, "4M", Some("ACGT"), Some("!I#I"))];
        let strict = PileupConfig {
            min_baseq: 10,
            ..PileupConfig::default()
        };
        let kept = pileup_sam_records(&reads, &strict).expect("valid");
        assert_eq!(
            kept,
            vec![
                col("chr1", 1, [0, 1, 0, 0, 0], 1, 0, 0, 40),
                col("chr1", 3, [0, 0, 0, 1, 0], 1, 0, 0, 40),
            ]
        );

        let lenient = pileup(&reads).expect("valid");
        assert_eq!(lenient.len(), 4);
        assert_eq!(lenient[0].qual_sum, 0);
        assert_eq!(lenient[2], col("chr1", 2, [0, 0, 1, 0, 0], 1, 0, 0, 2));
    }

    #[test]
    fn exclude_flag_mask_drops_unmapped_secondary_qcfail_and_duplicate() {
        let reads = [
            read(1, 0x4, 60, "1M", Some("A"), None),
            read(1, 0x100, 60, "1M", Some("A"), None),
            read(1, 0x200, 60, "1M", Some("A"), None),
            read(1, 0x400, 60, "1M", Some("A"), None),
            read(1, 0x10, 60, "1M", Some("A"), None),
        ];
        let default = pileup(&reads).expect("valid");
        assert_eq!(default, vec![col("chr1", 0, [1, 0, 0, 0, 0], 1, 0, 0, 0)]);

        let none = PileupConfig {
            exclude_flag_mask: 0,
            ..PileupConfig::default()
        };
        let all = pileup_sam_records(&reads, &none).expect("valid");
        assert_eq!(all, vec![col("chr1", 0, [5, 0, 0, 0, 0], 5, 0, 0, 0)]);
    }

    #[test]
    fn insertion_counts_once_per_run_and_per_anchor() {
        let reads = [
            read(1, 0, 60, "1M1I1I1M", Some("ACGT"), None),
            read(1, 0, 60, "1M1I1M1I", Some("ACGT"), None),
        ];
        let columns = pileup(&reads).expect("valid");
        assert_eq!(
            columns,
            vec![
                col("chr1", 0, [2, 0, 0, 0, 0], 2, 0, 2, 0),
                col("chr1", 1, [0, 0, 1, 1, 0], 2, 0, 1, 0),
            ]
        );
    }

    #[test]
    fn leading_insertion_is_not_counted() {
        let reads = [read(1, 0, 60, "2I2M", Some("AAGG"), None)];
        let columns = pileup(&reads).expect("valid");
        assert_eq!(
            columns,
            vec![
                col("chr1", 0, [0, 0, 1, 0, 0], 1, 0, 0, 0),
                col("chr1", 1, [0, 0, 1, 0, 0], 1, 0, 0, 0),
            ]
        );
    }

    #[test]
    fn unplaced_read_with_no_alignment_is_accepted() {
        let mut unmapped = read(0, 0x4, 0, "", Some("ACGT"), None);
        unmapped.rname = None;
        assert_eq!(
            pileup(std::slice::from_ref(&unmapped)).expect("valid"),
            vec![]
        );
        let config = PileupConfig {
            exclude_flag_mask: 0,
            ..PileupConfig::default()
        };
        assert_eq!(
            pileup_sam_records(std::slice::from_ref(&unmapped), &config).expect("valid"),
            vec![]
        );
    }

    #[test]
    fn output_is_sorted_by_contig_then_position() {
        let mut first = read(2, 0, 60, "1M", Some("A"), None);
        first.rname = Some("chr1".to_owned());
        let mut second = read(1, 0, 60, "1M", Some("C"), None);
        second.rname = Some("chr0".to_owned());
        let columns = pileup(&[first, second]).expect("valid");
        let keys: Vec<(&str, u64)> = columns.iter().map(|c| (c.contig.as_str(), c.pos)).collect();
        assert_eq!(keys, vec![("chr0", 0), ("chr1", 1)]);
    }

    #[test]
    fn consensus_tie_breaks_in_acgt_order() {
        let mut column = PileupColumn::new("chr1", 0);
        column.count_c = 2;
        column.count_g = 2;
        assert_eq!(column.consensus_base(), Some(b'C'));

        let mut column = PileupColumn::new("chr1", 0);
        column.count_a = 1;
        column.count_t = 1;
        assert_eq!(column.consensus_base(), Some(b'A'));

        let mut column = PileupColumn::new("chr1", 0);
        column.count_t = 1;
        assert_eq!(column.consensus_base(), Some(b'T'));
    }

    #[test]
    fn consensus_is_none_without_acgt_calls() {
        let mut column = PileupColumn::new("chr1", 0);
        column.count_n = 3;
        column.deletions = 2;
        column.depth = 5;
        assert_eq!(column.consensus_base(), None);
        assert_eq!(PileupColumn::new("chr1", 0).consensus_base(), None);
    }

    #[test]
    fn refuses_cigar_seq_mismatch() {
        let err = pileup(&[read(1, 0, 60, "3M", Some("AC"), None)]).expect_err("must refuse");
        assert_eq!(
            err,
            PileupError::CigarSeqMismatch {
                read_name: "r".to_owned(),
                cigar_query_len: 3,
                seq_len: 2,
            }
        );
    }

    #[test]
    fn refuses_qual_length_mismatch() {
        let err =
            pileup(&[read(1, 0, 60, "4M", Some("ACGT"), Some("II"))]).expect_err("must refuse");
        assert_eq!(
            err,
            PileupError::QualLengthMismatch {
                read_name: "r".to_owned(),
                seq_len: 4,
                qual_len: 2,
            }
        );
    }

    #[test]
    fn refuses_invalid_cigar_zero_length_op() {
        let mut bad = read(1, 0, 60, "1M", Some("A"), None);
        bad.cigar[0].len = 0;
        assert!(matches!(pileup(&[bad]), Err(PileupError::InvalidCigar(_))));
    }

    #[test]
    fn refuses_invalid_cigar_oversized_op() {
        let mut bad = read(1, 0, 60, "1M", Some("A"), None);
        bad.cigar[0].len = 1 << 28;
        assert!(matches!(pileup(&[bad]), Err(PileupError::InvalidCigar(_))));
    }

    #[test]
    fn deletion_span_at_the_limit_is_accepted() {
        let at_limit = format!("{}D1M", MAX_REFERENCE_SPAN - 1);
        let reads = [read(1, 0, 60, &at_limit, Some("A"), None)];
        let columns = pileup(&reads).expect("a reference span of exactly the limit is accepted");
        assert_eq!(columns.len() as u64, MAX_REFERENCE_SPAN);
    }

    #[test]
    fn refuses_deletion_span_past_the_limit_before_allocating() {
        let past_limit = format!("{}D1M", MAX_REFERENCE_SPAN + 1);
        let reads = [read(1, 0, 60, &past_limit, Some("A"), None)];
        let err = pileup(&reads)
            .err()
            .expect("one base past the limit must be refused");
        assert!(
            matches!(err, PileupError::InvalidCigar(ref msg) if msg.contains("reference bases"))
        );
    }

    #[test]
    fn refuses_match_span_past_the_limit_without_seq() {
        // SEQ `*` skips the query-length check, so only the reference span bounds the walk.
        let over = format!("{}M", MAX_REFERENCE_SPAN + 1);
        assert!(validate_cigar(&cigar(&over), "r").is_err());
    }

    #[test]
    fn refuses_max_length_match_without_seq_before_any_walk() {
        let max_op = cigar("268435455M");
        assert!(matches!(
            validate_cigar(&max_op, "r"),
            Err(PileupError::InvalidCigar(_))
        ));
        let reads = [read(1, 0, 60, "268435455M", None, None)];
        assert!(matches!(pileup(&reads), Err(PileupError::InvalidCigar(_))));
    }

    #[test]
    fn refuses_reference_span_summed_across_match_and_deletion() {
        let half = MAX_REFERENCE_SPAN / 2 + 1;
        let mixed = format!("{half}M{half}D");
        assert!(validate_cigar(&cigar(&mixed), "r").is_err());
    }

    #[test]
    fn refuses_max_length_deletion_without_per_base_columns() {
        // BAM's largest operation (2^28-1 bases), SEQ `*`: refused before any walk.
        let reads = [read(1, 0, 60, "268435455D", None, None)];
        assert!(matches!(pileup(&reads), Err(PileupError::InvalidCigar(_))));
    }

    #[test]
    fn refuses_deletions_that_sum_past_the_limit() {
        let half = MAX_REFERENCE_SPAN / 2 + 1;
        let each_under = format!("{half}D{half}D");
        let reads = [read(1, 0, 60, &each_under, None, None)];
        assert!(matches!(pileup(&reads), Err(PileupError::InvalidCigar(_))));
    }

    #[test]
    fn refuses_invalid_cigar_interior_clip() {
        let bad = read(1, 0, 60, "2M1S2M", Some("AAAAA"), None);
        assert!(matches!(pileup(&[bad]), Err(PileupError::InvalidCigar(_))));
        let also_bad = read(1, 0, 60, "2M1H2M", Some("AAAA"), None);
        assert!(matches!(
            pileup(&[also_bad]),
            Err(PileupError::InvalidCigar(_))
        ));
        let swapped = read(1, 0, 60, "1S1H2M", Some("AAA"), None);
        assert!(matches!(
            pileup(&[swapped]),
            Err(PileupError::InvalidCigar(_))
        ));
    }

    #[test]
    fn accepts_well_placed_clips() {
        let ok = read(1, 0, 60, "1H2S2M2S1H", Some("CCAAGG"), None);
        assert_eq!(
            pileup(&[ok]).expect("valid").len(),
            2,
            "clipped bases are not piled up"
        );
    }

    #[test]
    fn refuses_placed_cigar_without_reference_name() {
        let mut bad = read(1, 0, 60, "2M", Some("AA"), None);
        bad.rname = None;
        assert!(matches!(pileup(&[bad]), Err(PileupError::InvalidCigar(_))));
    }

    #[test]
    fn coordinate_overflow_is_refused_by_counter() {
        let mut counter = u32::MAX;
        assert_eq!(
            bump(&mut counter, "chr1", 7),
            Err(PileupError::CoordinateOverflow {
                contig: "chr1".to_owned(),
                pos: 7,
            })
        );
    }

    #[test]
    fn coordinate_overflow_is_refused_by_cursor() {
        let mut per_pos = BTreeMap::new();
        let mut walk = ReadWalk {
            contig: "chr9",
            per_pos: &mut per_pos,
            bases: ReadBases {
                seq: None,
                qual: None,
            },
            min_baseq: 0,
            rpos: u64::MAX,
            qpos: 0,
            last_ref: None,
            insertion_open: false,
        };
        assert_eq!(
            walk.advance(1),
            Err(PileupError::CoordinateOverflow {
                contig: "chr9".to_owned(),
                pos: u64::MAX,
            })
        );
    }

    #[test]
    fn errors_implement_display_and_error() {
        let err = PileupError::CoordinateOverflow {
            contig: "chr1".to_owned(),
            pos: 7,
        };
        assert!(err.to_string().contains("chr1"));
        let _: &dyn std::error::Error = &err;
        let mismatch = PileupError::CigarSeqMismatch {
            read_name: "r".to_owned(),
            cigar_query_len: 3,
            seq_len: 2,
        };
        assert!(mismatch.to_string().contains("3"));
    }
}

#[cfg(test)]
mod prop {
    use super::*;
    use crate::sam::Next;
    use proptest::prelude::*;

    const CONTIGS: [&str; 2] = ["chr1", "chr2"];
    const SEQ_ALPHABET: &[u8; 10] = b"ACGTNacgtn";
    const FLAGS: [u16; 6] = [0, 0x10, 0x4, 0x100, 0x200, 0x400];

    fn arb_op() -> impl Strategy<Value = CigarOp> {
        (0u8..6, 1u32..=5).prop_map(|(choice, len)| {
            let kind = match choice {
                0 => CigarKind::Match,
                1 => CigarKind::Insertion,
                2 => CigarKind::Deletion,
                3 => CigarKind::Skip,
                4 => CigarKind::SeqMatch,
                _ => CigarKind::SeqMismatch,
            };
            CigarOp { len, kind }
        })
    }

    /// `[H] [S] middle [S] [H]`: the only clip shapes the grammar allows.
    fn arb_cigar() -> impl Strategy<Value = Vec<CigarOp>> {
        (
            any::<bool>(),
            0u32..=3,
            proptest::collection::vec(arb_op(), 1..=6),
            0u32..=3,
            any::<bool>(),
        )
            .prop_map(|(lead_h, lead_s, middle, trail_s, trail_h)| {
                let mut ops = Vec::new();
                if lead_h {
                    ops.push(CigarOp {
                        len: 1,
                        kind: CigarKind::HardClip,
                    });
                }
                if lead_s > 0 {
                    ops.push(CigarOp {
                        len: lead_s,
                        kind: CigarKind::SoftClip,
                    });
                }
                ops.extend(middle);
                if trail_s > 0 {
                    ops.push(CigarOp {
                        len: trail_s,
                        kind: CigarKind::SoftClip,
                    });
                }
                if trail_h {
                    ops.push(CigarOp {
                        len: 1,
                        kind: CigarKind::HardClip,
                    });
                }
                ops
            })
    }

    fn arb_read() -> impl Strategy<Value = SamRecord> {
        (
            0usize..2,
            1u32..=30,
            proptest::sample::select(FLAGS.to_vec()),
            0u8..=60,
            arb_cigar(),
            any::<bool>(),
            any::<bool>(),
            proptest::collection::vec(0u8..10, 1..=40),
            proptest::collection::vec(33u8..=73, 1..=40),
        )
            .prop_map(
                |(contig, pos, flag, mapq, cigar, has_seq, has_qual, seq_seed, qual_seed)| {
                    let qlen = query_length(&cigar).unwrap_or(0);
                    let seq = has_seq.then(|| {
                        (0..qlen)
                            .map(|i| {
                                char::from(SEQ_ALPHABET[usize::from(seq_seed[i % seq_seed.len()])])
                            })
                            .collect::<String>()
                    });
                    let qual = (has_seq && has_qual).then(|| {
                        (0..qlen)
                            .map(|i| char::from(qual_seed[i % qual_seed.len()]))
                            .collect::<String>()
                    });
                    SamRecord {
                        qname: Some("q".to_owned()),
                        flag,
                        rname: Some(CONTIGS[contig].to_owned()),
                        pos,
                        mapq,
                        cigar,
                        rnext: Next::Unavailable,
                        pnext: 0,
                        tlen: 0,
                        seq,
                        qual,
                        tags: Vec::new(),
                    }
                },
            )
    }

    /// One reference-or-query event per CIGAR unit, with no operation-level cursor.
    #[derive(Clone, Copy)]
    enum Tok {
        Aligned(u64),
        Deleted,
        Skip,
        Insert,
    }

    fn expand(cigar: &[CigarOp]) -> Vec<Tok> {
        let mut toks = Vec::new();
        let mut qi = 0u64;
        for op in cigar {
            for _ in 0..op.len {
                match op.kind {
                    CigarKind::Match | CigarKind::SeqMatch | CigarKind::SeqMismatch => {
                        toks.push(Tok::Aligned(qi));
                        qi += 1;
                    }
                    CigarKind::Insertion => {
                        toks.push(Tok::Insert);
                        qi += 1;
                    }
                    CigarKind::SoftClip => qi += 1,
                    CigarKind::Deletion => toks.push(Tok::Deleted),
                    CigarKind::Skip => toks.push(Tok::Skip),
                    CigarKind::HardClip | CigarKind::Padding => {}
                }
            }
        }
        toks
    }

    fn naive_call(read: &SamRecord, qi: u64) -> (u8, Option<u8>) {
        let i = usize::try_from(qi).unwrap_or(usize::MAX);
        let base = read
            .seq
            .as_ref()
            .and_then(|seq| seq.as_bytes().get(i).copied())
            .unwrap_or(b'N');
        let phred = read
            .qual
            .as_ref()
            .and_then(|qual| qual.as_bytes().get(i).map(|q| q.saturating_sub(33)));
        (base, phred)
    }

    fn cell<'m>(
        cols: &'m mut BTreeMap<(String, u64), PileupColumn>,
        contig: &str,
        pos: u64,
    ) -> &'m mut PileupColumn {
        cols.entry((contig.to_owned(), pos))
            .or_insert_with(|| PileupColumn::new(contig, pos))
    }

    fn naive_add_base(col: &mut PileupColumn, base: u8, phred: Option<u8>) {
        col.depth += 1;
        match base.to_ascii_uppercase() {
            b'A' => col.count_a += 1,
            b'C' => col.count_c += 1,
            b'G' => col.count_g += 1,
            b'T' => col.count_t += 1,
            _ => col.count_n += 1,
        }
        if let Some(q) = phred {
            col.qual_sum += u64::from(q);
        }
    }

    fn naive_walk_read(
        cols: &mut BTreeMap<(String, u64), PileupColumn>,
        read: &SamRecord,
        contig: &str,
        config: &PileupConfig,
    ) {
        let mut rpos = u64::from(read.pos.saturating_sub(1));
        let mut anchor: Option<u64> = None;
        let mut in_insert_run = false;
        for tok in expand(&read.cigar) {
            match tok {
                Tok::Aligned(qi) => {
                    let (base, phred) = naive_call(read, qi);
                    if !phred.is_some_and(|q| q < config.min_baseq) {
                        naive_add_base(cell(cols, contig, rpos), base, phred);
                    }
                    anchor = Some(rpos);
                    in_insert_run = false;
                    rpos += 1;
                }
                Tok::Deleted => {
                    let col = cell(cols, contig, rpos);
                    col.depth += 1;
                    col.deletions += 1;
                    anchor = Some(rpos);
                    in_insert_run = false;
                    rpos += 1;
                }
                Tok::Skip => {
                    rpos += 1;
                    anchor = None;
                    in_insert_run = false;
                }
                Tok::Insert => {
                    if let (Some(a), false) = (anchor, in_insert_run) {
                        cell(cols, contig, a).insertions_after += 1;
                    }
                    in_insert_run = true;
                }
            }
        }
    }

    /// Independent per-position reference: expands each read to events first, then
    /// scans them with its own cursor and insertion-run state.
    fn naive(reads: &[SamRecord], config: &PileupConfig) -> Vec<PileupColumn> {
        let mut cols: BTreeMap<(String, u64), PileupColumn> = BTreeMap::new();
        for read in reads {
            if (read.flag & config.exclude_flag_mask) != 0 || read.mapq < config.min_mapq {
                continue;
            }
            if let Some(contig) = read.rname.as_deref() {
                naive_walk_read(&mut cols, read, contig, config);
            }
        }
        cols.into_values().filter(|c| c.depth > 0).collect()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn kernel_matches_naive_reference(
            reads in proptest::collection::vec(arb_read(), 0..=12),
            min_mapq in 0u8..=40,
            min_baseq in 0u8..=45,
            default_mask in any::<bool>(),
        ) {
            let config = PileupConfig {
                min_mapq,
                min_baseq,
                exclude_flag_mask: if default_mask { 0x0704 } else { 0 },
            };
            let kernel = pileup_sam_records(&reads, &config).expect("generated reads are valid");
            prop_assert!(kernel
                .windows(2)
                .all(|w| (w[0].contig.as_str(), w[0].pos) < (w[1].contig.as_str(), w[1].pos)));
            for column in &kernel {
                let bases = column.count_a + column.count_c + column.count_g
                    + column.count_t + column.count_n;
                prop_assert_eq!(column.depth, bases + column.deletions);
            }
            prop_assert_eq!(kernel, naive(&reads, &config));
        }

        #[test]
        fn read_order_is_irrelevant(
            reads in proptest::collection::vec(arb_read(), 0..=12),
            keys in proptest::collection::vec(any::<u32>(), 12),
        ) {
            let config = PileupConfig::default();
            let mut order: Vec<usize> = (0..reads.len()).collect();
            order.sort_by_key(|&i| keys[i]);
            let shuffled: Vec<SamRecord> = order.iter().map(|&i| reads[i].clone()).collect();
            let original = pileup_sam_records(&reads, &config).expect("valid");
            let permuted = pileup_sam_records(&shuffled, &config).expect("valid");
            prop_assert_eq!(original, permuted);
        }
    }
}
