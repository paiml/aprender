//! Builds a TBI index from a sorted, bgzipped VCF, BED or GFF file (SAMv1 §6)
//! (`BIO-TBI-002`).
//!
//! Lines starting with `#` are skipped; every other line must be a record, so a blank
//! line or a BED `track` line is refused. In GFF, a `##FASTA` directive ends feature
//! records before embedded sequences. CRLF (`\r\n`) line endings are accepted.
//! Only the columns the index needs are checked.
//! A VCF record covers its REF allele, and on to INFO `END` when that is further; no
//! other INFO field is read. A BED record of no bases is indexed as one base. Names are
//! numbered in order of first appearance. The output is a valid index, not a
//! byte-for-byte copy of another tool's.

use std::collections::BTreeSet;
use std::fmt;

use crate::bai::{Chunk, RefIndex};
use crate::bai_build::{add_read, reg2bin, Offsets};
use crate::bgzf::{self, BgzfError};
use crate::tbi::{Tbi, TbiHeader, TbiRefIndex};

/// The text formats that can be indexed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextFormat {
    /// VCF: 1-based position in column 2.
    Vcf,
    /// BED: 0-based, half-open range in columns 2 and 3.
    Bed,
    /// GFF or GTF: 1-based, closed range in columns 4 and 5.
    Gff,
}

/// The name and the 0-based, half-open range of a line, or what is wrong with it.
type Placed<'a> = Result<(&'a str, u64, u64), &'static str>;

impl TextFormat {
    /// The column layout an index of this format declares.
    #[must_use]
    pub fn header(self) -> TbiHeader {
        let (format, col_beg, col_end) = match self {
            Self::Vcf => (2, 2, 0),
            Self::Bed => (0x10000, 2, 3),
            Self::Gff => (0, 4, 5),
        };
        TbiHeader {
            format,
            col_seq: 1,
            col_beg,
            col_end,
            meta: i32::from(b'#'),
            skip: 0,
        }
    }

    fn place(self, line: &str) -> Placed<'_> {
        let columns: Vec<&str> = line.splitn(9, '\t').collect();
        let column = |number: usize| match columns.get(number - 1) {
            Some(&text) if !text.is_empty() => Ok(text),
            _ => Err("a column is missing or empty"),
        };
        let name = column(1)?;
        match self {
            Self::Bed => match (number(column(2)?)?, number(column(3)?)?) {
                (beg, end) if end < beg => Err("it ends before it starts"),
                (beg, end) => Ok((name, beg, end.max(beg.saturating_add(1)))),
            },
            Self::Gff => match (number(column(4)?)?, number(column(5)?)?) {
                (0, _) => Err("its start is 0, but positions start at 1"),
                (start, end) if end < start => Err("it ends before it starts"),
                (start, end) => Ok((name, start - 1, end)),
            },
            Self::Vcf => {
                // Position 0 is the telomere, before the first base.
                let beg = number(column(2)?)?.saturating_sub(1);
                let reach = beg.saturating_add(column(4)?.len() as u64);
                let mut info = column(8)?.split(';');
                let end = match info.find_map(|field| field.strip_prefix("END=")) {
                    None | Some(".") => reach,
                    Some(end) => reach.max(number(end)?),
                };
                Ok((name, beg, end))
            }
        }
    }
}

fn number(text: &str) -> Result<u64, &'static str> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err("a coordinate is not a number");
    }
    // An all-digit value too large for u64 is past the limit, not malformed.
    Ok(text.parse::<u64>().unwrap_or(u64::MAX))
}

/// A refusal while building a TBI index. `line` counts from 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TbiBuildError {
    /// The file is gzip, but not the blocked gzip an index needs.
    PlainGzip,
    /// The file is not valid BGZF; the inner error names the rule and byte offset.
    Bgzf(BgzfError),
    /// The line is not a record of the format.
    Malformed { line: usize, problem: &'static str },
    /// The line starts before its predecessor, or returns to an earlier name.
    Unsorted { line: usize },
    /// The line reaches past base `2^29`, the last one a TBI bin covers.
    BeyondLimit { line: usize },
}

impl fmt::Display for TbiBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PlainGzip => f.write_str(
                "BIO_ERR_TBI_PLAIN_GZIP: the file is plain gzip; recompress it with bgzip",
            ),
            Self::Bgzf(e) => write!(f, "BIO_ERR_TBI_TEXT_BGZF: {e}"),
            Self::Malformed { line, problem } => {
                write!(f, "BIO_ERR_TBI_MALFORMED: line {line}: {problem}")
            }
            Self::Unsorted { line } => write!(
                f,
                "BIO_ERR_TBI_UNSORTED: line {line} is out of order; sort by sequence name, then start"
            ),
            Self::BeyondLimit { line } => write!(
                f,
                "BIO_ERR_TBI_BEYOND_LIMIT: line {line} reaches past 512 Mb (2^29 bases), the TBI limit"
            ),
        }
    }
}

impl std::error::Error for TbiBuildError {}

fn strip_line_ending(raw: &[u8]) -> &[u8] {
    raw.strip_suffix(b"\r\n")
        .or_else(|| raw.strip_suffix(b"\n"))
        .unwrap_or(raw)
}

#[derive(Default)]
struct IndexAcc {
    names: Vec<String>,
    refs: Vec<RefIndex>,
    seen: BTreeSet<String>,
    previous: u64,
}

impl IndexAcc {
    fn push(
        &mut self,
        line: usize,
        name: &str,
        beg: u64,
        end: u64,
        chunk: Chunk,
    ) -> Result<(), TbiBuildError> {
        if self.names.last().map(String::as_str) != Some(name) {
            if !self.seen.insert(name.to_owned()) {
                return Err(TbiBuildError::Unsorted { line });
            }
            self.names.push(name.to_owned());
            self.refs.push(RefIndex::default());
            self.previous = 0;
        }
        if beg < self.previous {
            return Err(TbiBuildError::Unsorted { line });
        }
        self.previous = beg;
        let end = u32::try_from(end).unwrap_or(u32::MAX);
        let bin = u32::try_from(beg)
            .ok()
            .and_then(|beg| reg2bin(beg, end))
            .ok_or(TbiBuildError::BeyondLimit { line })?;
        if let Some(index) = self.refs.last_mut() {
            add_read(index, bin, chunk, end, true);
        }
        Ok(())
    }
}

/// Builds the TBI index of a bgzipped text file, grouped by name and sorted by start.
///
/// # Errors
///
/// Returns a [`TbiBuildError`] for bytes that are not BGZF and for a bad line.
pub fn build_tbi(bytes: &[u8], format: TextFormat) -> Result<Tbi, TbiBuildError> {
    let is_gzip = bytes.starts_with(&[0x1f, 0x8b]);
    let (text, blocks) = bgzf::decompress_with_blocks(bytes).map_err(|e| match e.rule {
        "BGZF_MAGIC" | "BGZF_EXTRA_SUBFIELD" if is_gzip && e.offset == 0 => {
            TbiBuildError::PlainGzip
        }
        _ => TbiBuildError::Bgzf(e),
    })?;
    let offsets = Offsets::new(&blocks);
    let mut acc = IndexAcc::default();
    let mut at = 0;
    for (line, raw) in (1..).zip(text.split_inclusive(|&b| b == b'\n')) {
        let start = at;
        at += raw.len();
        let trimmed = strip_line_ending(raw);
        if format == TextFormat::Gff && trimmed == b"##FASTA" {
            break;
        }
        if raw.starts_with(b"#") {
            continue;
        }
        let placed = std::str::from_utf8(trimmed).map_err(|_| "it is not UTF-8");
        let (name, beg, end) = placed
            .and_then(|record| format.place(record))
            .map_err(|problem| TbiBuildError::Malformed { line, problem })?;
        let chunk = Chunk {
            begin: offsets.at(start),
            end: offsets.at(at),
        };
        acc.push(line, name, beg, end, chunk)?;
    }
    let refs = acc.refs.into_iter().map(|index| TbiRefIndex {
        bins: index.bins,
        intervals: index.intervals,
        metadata: index.metadata,
    });
    Ok(Tbi {
        header: format.header(),
        names: acc.names,
        refs: refs.collect(),
        n_no_coor: Some(0),
    })
}

#[cfg(test)]
#[path = "tbi_build_tests.rs"]
mod tests;
