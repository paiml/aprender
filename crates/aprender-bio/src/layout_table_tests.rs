#![forbid(unsafe_code)]
//! Included under `#[cfg(test)]` from `src/lib.rs`.
//! The binary layout tables in `tables/layouts` are executed against encoded bytes
//! (APR-BIO-NB-001 Part I section 8.2). Offsets and sizes come only from walking the bytes
//! with the table; no offset is written here. For each sample, `check` requires that:
//!
//! * the table consumes every byte and each row's constraint holds;
//! * the fields named by `Format::read`, in file order, hold the values the crate's reader
//!   decodes from the same bytes;
//! * every byte of a `checked` field is one the reader refuses when it is inverted, and
//!   every byte of an `ignored` field is one it reads the same when it is inverted;
//! * every other field is named by `Format::read`.
//!
//! Not seen: the order of adjacent `ignored` fields, because the reader reads none of them.
//!
//! A table maps group names to rows; `file` is the whole input. A row has `name`, `type`,
//! and optional `count` and `constraint`. From the spec: `u8`..`u64`, `i8`..`i64`,
//! `bytes[n]`, `cstring`, `subfields`, a literal or earlier-field count, `sum_equal` (the
//! row's byte length equals a field). Added here, because these formats need them: a group
//! name as a type, `n` as a difference (`a - b - 1`) of terms `a * b` or `a / b` (rounded
//! up), `u24`, the BCF values `typed` and `typed[n]`, the counts `rest` (until the end) and
//! `if_present` (once when bytes remain), and `const_equal` (the bytes, in hex).

use crate::bai::{self, Bai, Bin, Chunk, RefIndex, RefMetadata, VirtualOffset};
use crate::bam::{self, Bam, BamHeader, BamRecord, BamRef, CigarOp};
use crate::bcf::{self, Bcf, BcfValue, FormatField, Record};
use crate::bgzf::{self, EOF_BLOCK};
use crate::csi::{self, Csi, CsiBin, CsiRefIndex};
use crate::gzi::{self, Gzi, GziEntry};
use crate::sam::CigarKind;
use crate::tbi::{self, Tbi, TbiHeader, TbiRefIndex};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::ops::Range;

const INTS: [&str; 9] = ["u8", "u16", "u24", "u32", "u64", "i8", "i16", "i32", "i64"];

/// SAMv1 section 4.1.2, the EOF marker block: the 28 bytes as printed there.
const SPEC_EOF: &str =
    "1f 8b 08 04 00 00 00 00 00 ff 06 00 42 43 02 00 1b 00 03 00 00 00 00 00 00 00 00 00";

/// VCFv4.3 section 6.4, "Putting it all together" (samtools/hts-specs 510c107): the worked
/// example's record, line by line as printed there. One change: the spec prints QUAL as
/// `41 F0 CC CD`, high byte first, although BCF is little-endian; it is reversed here.
const SPEC_BCF_RECORD: &str = "33000000 2A000000 01000000 64000000 01000000 CDCCF041 \
    0400 0200 030000 05 \
    57 72 73 31 32 33 17 41 17 43 11 00 11 50 00 11 51 11 03 11 52 11 06 11 53 17 43 \
    1101 21 020202040404 1102 11 0A0A0A 1103 11 203040 1104 21 300030200040 \
    1105 31 000A640A0064640A00";

fn unhex(text: &str) -> Vec<u8> {
    let digits: Vec<u32> = text.chars().filter_map(|c| c.to_digit(16)).collect();
    assert_eq!(digits.len() % 2, 0);
    let byte = |p: &[u32]| u8::try_from(p[0] << 4 | p[1]).expect("two hex digits");
    digits.chunks(2).map(byte).collect()
}

#[derive(Default)]
struct Row {
    name: String,
    ty: String,
    count: String,
    constraint: String,
}

type Layout = BTreeMap<String, Vec<Row>>;

fn parse_row(body: &str) -> Result<Row, String> {
    let mut row = Row::default();
    for pair in body.split(", ") {
        let (key, value) = pair.split_once(": ").ok_or(format!("no value: {pair:?}"))?;
        let slot = match key {
            "name" => &mut row.name,
            "type" => &mut row.ty,
            "count" => &mut row.count,
            "constraint" => &mut row.constraint,
            _ => return Err(format!("unknown key {key:?}")),
        };
        if !slot.is_empty() {
            return Err(format!("key {key:?} repeated"));
        }
        value.trim_matches('"').clone_into(slot);
    }
    if row.name.is_empty() || row.ty.is_empty() {
        return Err(format!("name or type missing: {body:?}"));
    }
    Ok(row)
}

fn parse(source: &str) -> Result<Layout, String> {
    let mut layout = Layout::new();
    let mut group = String::new();
    for line in source.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(name) = line.strip_suffix(':') {
            name.clone_into(&mut group);
            if layout.insert(group.clone(), Vec::new()).is_some() {
                return Err(format!("group {name:?} repeated"));
            }
            continue;
        }
        let body = line
            .strip_prefix("- { ")
            .and_then(|b| b.strip_suffix(" }"))
            .ok_or(format!("not a row: {line:?}"))?;
        let row = parse_row(body)?;
        let rows = layout.get_mut(&group).ok_or("a row before any group")?;
        if rows.iter().any(|r| r.name == row.name) {
            return Err(format!("field {:?} repeated in {group:?}", row.name));
        }
        rows.push(row);
    }
    closed(&layout)?;
    Ok(layout)
}

/// Every type is defined, and every group is `file`, a type or (when the table has a
/// `subfields` row) a two-letter subfield tag.
fn closed(layout: &Layout) -> Result<(), String> {
    let types: BTreeSet<&str> = layout.values().flatten().map(|r| r.ty.as_str()).collect();
    for ty in &types {
        let built_in = INTS.contains(ty)
            || ["cstring", "subfields", "typed"].contains(ty)
            || ((ty.starts_with("bytes[") || ty.starts_with("typed[")) && ty.ends_with(']'));
        if !built_in && !layout.contains_key(*ty) {
            return Err(format!("unknown type {ty:?}"));
        }
    }
    for (name, rows) in layout {
        let tag = types.contains("subfields") && name.len() == 2;
        if name != "file" && !types.contains(name.as_str()) && !tag {
            return Err(format!("group {name:?} is not used"));
        }
        if rows.is_empty() {
            return Err(format!("group {name:?} has no rows"));
        }
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

struct Leaf {
    name: String,
    at: Range<usize>,
    value: String,
}

struct Walk<'a> {
    layout: &'a Layout,
    bytes: &'a [u8],
    pos: usize,
    vals: BTreeMap<&'a str, u64>,
    leaves: Vec<Leaf>,
}

fn walk(layout: &Layout, bytes: &[u8]) -> Result<Vec<Leaf>, String> {
    let mut w = Walk {
        layout,
        bytes,
        pos: 0,
        vals: BTreeMap::new(),
        leaves: Vec::new(),
    };
    w.group("file")?;
    if w.pos == bytes.len() {
        Ok(w.leaves)
    } else {
        Err(format!("table ends at {} of {}", w.pos, bytes.len()))
    }
}

impl<'a> Walk<'a> {
    fn group(&mut self, name: &str) -> Result<(), String> {
        let layout = self.layout;
        for row in layout.get(name).ok_or(format!("no group {name:?}"))? {
            let start = self.pos;
            match row.count.as_str() {
                _ if row.ty == "subfields" => {
                    let end = start + self.eval(&row.count)?;
                    self.subfields(end)?;
                }
                "" => self.item(row)?,
                "rest" => {
                    while self.pos < self.bytes.len() {
                        self.item(row)?;
                    }
                }
                "if_present" if start == self.bytes.len() => {}
                "if_present" => self.item(row)?,
                n => {
                    for _ in 0..self.eval(n)? {
                        self.item(row)?;
                    }
                }
            }
            self.constraint(row, start)?;
        }
        Ok(())
    }

    fn constraint(&self, row: &Row, start: usize) -> Result<(), String> {
        let holds = match row.constraint.split_once(' ') {
            None if row.constraint.is_empty() => true,
            Some(("const_equal", want)) => hex(&self.bytes[start..self.pos]) == want,
            Some(("sum_equal", field)) => self.pos - start == self.eval(field)?,
            _ => return Err(format!("unknown constraint {:?}", row.constraint)),
        };
        if holds {
            Ok(())
        } else {
            Err(format!("{} at {start}: {}", row.name, row.constraint))
        }
    }

    /// A literal or an earlier field.
    fn atom(&self, name: &str) -> Result<u64, String> {
        match name.parse() {
            Ok(v) => Ok(v),
            Err(_) => Ok(*self
                .vals
                .get(name)
                .ok_or(format!("{name:?} is not an earlier count"))?),
        }
    }

    /// An atom, `a * b`, `a / b` rounded up, or a difference of those.
    fn eval(&self, expr: &str) -> Result<usize, String> {
        let mut total: Option<u64> = None;
        for term in expr.split(" - ") {
            let v = if let Some((a, b)) = term.split_once(" * ") {
                self.atom(a)?.checked_mul(self.atom(b)?)
            } else if let Some((a, b)) = term.split_once(" / ") {
                let b = self.atom(b)?;
                (b > 0).then_some(self.atom(a)?.div_ceil(b.max(1)))
            } else {
                Some(self.atom(term)?)
            };
            let v = v.ok_or(format!("bad count {term:?}"))?;
            total = Some(match total {
                None => v,
                Some(t) => t.checked_sub(v).ok_or(format!("{expr:?} is negative"))?,
            });
        }
        total
            .and_then(|t| usize::try_from(t).ok())
            .ok_or(format!("bad count {expr:?}"))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("offset overflow")?;
        let got = self
            .bytes
            .get(self.pos..end)
            .ok_or(format!("{n} bytes at {} run past the end", self.pos))?;
        self.pos = end;
        Ok(got)
    }

    fn item(&mut self, row: &'a Row) -> Result<(), String> {
        let start = self.pos;
        let value = if INTS.contains(&row.ty.as_str()) {
            self.int(row)?
        } else if row.ty == "cstring" {
            let rest = &self.bytes[start..];
            let n = rest.iter().position(|&b| b == 0).ok_or("no NUL")?;
            let text = String::from_utf8_lossy(self.take(n)?).into_owned();
            self.take(1)?;
            text
        } else if let Some(n) = row.ty.strip_prefix("bytes[") {
            let n = self.eval(n.trim_end_matches(']'))?;
            hex(self.take(n)?)
        } else if row.ty == "typed" {
            self.typed(1)?
        } else if let Some(n) = row.ty.strip_prefix("typed[") {
            let n = self.eval(n.trim_end_matches(']'))?;
            self.typed(n)?
        } else {
            return self.group(&row.ty);
        };
        self.leaves.push(Leaf {
            name: row.name.clone(),
            at: start..self.pos,
            value,
        });
        Ok(())
    }

    fn int(&mut self, row: &'a Row) -> Result<String, String> {
        let bits: u32 = row.ty[1..].parse().map_err(|_| "bad int type")?;
        let raw = self.take(bits as usize / 8)?;
        let v = raw.iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b));
        let signed = (v << (64 - bits)) as i64 >> (64 - bits);
        self.vals.insert(&row.name, v);
        Ok(if row.ty.starts_with('i') {
            signed.to_string()
        } else {
            v.to_string()
        })
    }

    /// VCFv4.3 section 6.3.3: a type code (low nibble) and a count (high nibble, 15 for a
    /// count that follows as one typed integer), then the elements of `copies` vectors.
    fn typed(&mut self, copies: usize) -> Result<String, String> {
        let first = self.take(1)?[0];
        let (code, mut n) = (first & 15, usize::from(first >> 4));
        if n == 15 {
            let width = match self.take(1)?[0] {
                0x11 => 1,
                0x12 => 2,
                0x13 => 4,
                other => return Err(format!("bad overflow count {other:02x}")),
            };
            let raw = self.take(width)?;
            n = raw.iter().rev().fold(0, |n, &b| n << 8 | usize::from(b));
        }
        let size = match code {
            0 => 0,
            1 | 7 => 1,
            2 => 2,
            3 | 5 => 4,
            _ => return Err(format!("bad type code {code}")),
        };
        Ok(format!("{code}x{n}:{}", hex(self.take(size * n * copies)?)))
    }

    /// Two id bytes, a `u16` body length, the body; a tag with no group is skipped.
    fn subfields(&mut self, end: usize) -> Result<(), String> {
        while self.pos < end {
            let head = self.take(4)?;
            let tag = String::from_utf8_lossy(&head[..2]).into_owned();
            let body_end = self.pos + usize::from(u16::from_le_bytes([head[2], head[3]]));
            if self.layout.contains_key(&tag) {
                self.group(&tag)?;
                if self.pos != body_end {
                    return Err(format!("subfield {tag} ends at {}", self.pos));
                }
            }
            self.take(body_end - self.pos)?;
        }
        if self.pos == end {
            Ok(())
        } else {
            Err("subfields run past their length".to_owned())
        }
    }
}

/// Field names and values as the crate's reader decoded them, in file order.
type Seen = Vec<(&'static str, String)>;

struct Format {
    name: &'static str,
    source: &'static str,
    /// The crate's reader on these bytes.
    read: fn(&[u8]) -> Result<Seen, String>,
    /// Fields the reader refuses to see changed and does not report.
    checked: &'static [&'static str],
    /// Fields the reader does not read.
    ignored: &'static [&'static str],
    samples: Vec<Vec<u8>>,
    /// `(from, to)` edits of the table, each of which `check` must refuse.
    planted: &'static [(&'static str, &'static str)],
}

fn check(f: &Format, source: &str) -> Result<(), String> {
    let layout = parse(source)?;
    for bytes in &f.samples {
        let leaves = walk(&layout, bytes)?;
        let seen = (f.read)(bytes)?;
        let mut walked = Vec::new();
        for leaf in &leaves {
            let name = leaf.name.as_str();
            let (checked, ignored) = (f.checked.contains(&name), f.ignored.contains(&name));
            if !checked && !ignored {
                walked.push((name, leaf.value.clone()));
                continue;
            }
            for at in leaf.at.clone() {
                let mut inverted = bytes.clone();
                inverted[at] ^= 0xff;
                let got = (f.read)(&inverted);
                if checked && got.is_ok() || ignored && got.as_ref() != Ok(&seen) {
                    return Err(format!("{name}: reader on inverted byte {at}: {got:?}"));
                }
            }
        }
        if let Some(i) = (0..walked.len().max(seen.len())).find(|&i| walked.get(i) != seen.get(i)) {
            return Err(format!(
                "field {i}: table {:?}, reader {:?}",
                walked.get(i),
                seen.get(i)
            ));
        }
    }
    Ok(())
}

fn index_fields(
    out: &mut Seen,
    bins: &[Bin],
    meta: Option<RefMetadata>,
    intervals: &[VirtualOffset],
) {
    let n_bin = bins.len() + usize::from(meta.is_some());
    out.push(("n_bin", n_bin.to_string()));
    let mut bins = bins.to_vec();
    bins.extend(meta.map(|m| Bin {
        id: 37_450,
        chunks: vec![
            chunk(m.ref_beg.0, m.ref_end.0),
            chunk(m.n_mapped, m.n_unmapped),
        ],
    }));
    for bin in &bins {
        out.push(("bin", bin.id.to_string()));
        out.push(("n_chunk", bin.chunks.len().to_string()));
        for c in &bin.chunks {
            out.push(("chunk_beg", c.begin.0.to_string()));
            out.push(("chunk_end", c.end.0.to_string()));
        }
    }
    out.push(("n_intv", intervals.len().to_string()));
    out.extend(intervals.iter().map(|v| ("ioffset", v.0.to_string())));
}

fn chunk(begin: u64, end: u64) -> Chunk {
    Chunk {
        begin: VirtualOffset(begin),
        end: VirtualOffset(end),
    }
}

fn read_bgzf(bytes: &[u8]) -> Result<Seen, String> {
    // The last block must be the exact EOF block, so one is added that is not in the sample.
    let whole = [bytes, &EOF_BLOCK].concat();
    let (payload, spans) = bgzf::decompress_with_blocks(&whole).map_err(|e| e.to_string())?;
    let mut rest = payload.as_slice();
    let mut seen = Seen::new();
    for s in &spans[..spans.len() - 1] {
        let (block, tail) = rest.split_at(s.uncompressed_len);
        rest = tail;
        seen.push(("bsize", (s.compressed_len - 1).to_string()));
        seen.push(("crc32", bgzf::crc32(block).to_string()));
        seen.push(("isize", block.len().to_string()));
    }
    Ok(seen)
}

fn read_gzi(bytes: &[u8]) -> Result<Seen, String> {
    let gzi = gzi::read_gzi(bytes).map_err(|e| e.to_string())?;
    let mut seen = vec![("number_entries", gzi.len().to_string())];
    for e in gzi.entries() {
        seen.push(("compressed_offset", e.compressed_offset.to_string()));
        seen.push(("uncompressed_offset", e.uncompressed_offset.to_string()));
    }
    Ok(seen)
}

fn read_bai(bytes: &[u8]) -> Result<Seen, String> {
    let bai = bai::read_bai(bytes).map_err(|e| e.to_string())?;
    let mut seen = vec![("n_ref", bai.refs.len().to_string())];
    for r in &bai.refs {
        index_fields(&mut seen, &r.bins, r.metadata, &r.intervals);
    }
    seen.extend(bai.n_no_coor.map(|n| ("n_no_coor", n.to_string())));
    Ok(seen)
}

fn read_tbi(payload: &[u8]) -> Result<Seen, String> {
    let tbi = tbi::read_tbi(&bgzf::compress(payload)).map_err(|e| e.to_string())?;
    let h = tbi.header;
    let l_nm: usize = tbi.names.iter().map(|n| n.len() + 1).sum();
    let mut seen = vec![
        ("n_ref", tbi.refs.len().to_string()),
        ("format", h.format.to_string()),
        ("col_seq", h.col_seq.to_string()),
        ("col_beg", h.col_beg.to_string()),
        ("col_end", h.col_end.to_string()),
        ("meta", h.meta.to_string()),
        ("skip", h.skip.to_string()),
        ("l_nm", l_nm.to_string()),
    ];
    seen.extend(tbi.names.into_iter().map(|n| ("names", n)));
    for r in &tbi.refs {
        index_fields(&mut seen, &r.bins, r.metadata, &r.intervals);
    }
    seen.extend(tbi.n_no_coor.map(|n| ("n_no_coor", n.to_string())));
    Ok(seen)
}

fn read_csi(payload: &[u8]) -> Result<Seen, String> {
    let csi = csi::read_csi(&bgzf::compress(payload)).map_err(|e| e.to_string())?;
    let mut seen = vec![
        ("min_shift", csi.min_shift.to_string()),
        ("depth", csi.depth.to_string()),
        ("l_aux", csi.aux.len().to_string()),
        ("aux", hex(&csi.aux)),
        ("n_ref", csi.refs.len().to_string()),
    ];
    for r in csi.refs {
        let mut bins = r.bins;
        // The reader drops the pseudo-bin's loffset and the writer writes 0.
        bins.extend(r.metadata.map(|m| CsiBin {
            id: csi::pseudo_bin(csi.depth),
            loffset: VirtualOffset(0),
            chunks: vec![
                chunk(m.ref_beg.0, m.ref_end.0),
                chunk(m.n_mapped, m.n_unmapped),
            ],
        }));
        seen.push(("n_bin", bins.len().to_string()));
        for bin in &bins {
            seen.push(("bin", bin.id.to_string()));
            seen.push(("loffset", bin.loffset.0.to_string()));
            seen.push(("n_chunk", bin.chunks.len().to_string()));
            for c in &bin.chunks {
                seen.push(("chunk_beg", c.begin.0.to_string()));
                seen.push(("chunk_end", c.end.0.to_string()));
            }
        }
    }
    seen.extend(csi.n_no_coor.map(|n| ("n_no_coor", n.to_string())));
    Ok(seen)
}

/// SAMv1 section 4.2.1 and 4.2.3: CIGAR operations and bases in code order.
const CIGAR_OPS: [CigarKind; 9] = [
    CigarKind::Match,
    CigarKind::Insertion,
    CigarKind::Deletion,
    CigarKind::Skip,
    CigarKind::SoftClip,
    CigarKind::HardClip,
    CigarKind::Padding,
    CigarKind::SeqMatch,
    CigarKind::SeqMismatch,
];
const BASES: &[u8; 16] = b"=ACMGRSVTWYHKDBN";

fn read_bam(payload: &[u8]) -> Result<Seen, String> {
    let bam = bam::read_bam(&bgzf::compress(payload)).map_err(|e| e.to_string())?;
    let mut seen = vec![
        ("l_text", bam.header.text.len().to_string()),
        ("text", hex(&bam.header.text)),
        ("n_ref", bam.header.references.len().to_string()),
    ];
    for r in bam.header.references {
        seen.push(("l_name", (r.name.len() + 1).to_string()));
        seen.push(("name", r.name));
        seen.push(("l_ref", r.length.to_string()));
    }
    for r in bam.records {
        seen.push(("refID", r.ref_id.to_string()));
        seen.push(("pos", r.pos.to_string()));
        seen.push(("l_read_name", (r.read_name.len() + 1).to_string()));
        seen.push(("mapq", r.mapq.to_string()));
        seen.push(("bin", r.bin.to_string()));
        seen.push(("n_cigar_op", r.cigar.len().to_string()));
        seen.push(("flag", r.flag.to_string()));
        seen.push(("l_seq", r.seq.len().to_string()));
        seen.push(("next_refID", r.next_ref_id.to_string()));
        seen.push(("next_pos", r.next_pos.to_string()));
        seen.push(("tlen", r.tlen.to_string()));
        seen.push(("read_name", r.read_name));
        for c in &r.cigar {
            let op = CIGAR_OPS.iter().position(|k| *k == c.kind).ok_or("op")?;
            seen.push(("cigar", (u64::from(c.len) << 4 | op as u64).to_string()));
        }
        let mut codes = String::new();
        for base in &r.seq {
            let code = BASES.iter().position(|b| b == base).ok_or("base")?;
            let _ = write!(codes, "{code:x}");
        }
        if r.seq.len() % 2 == 1 {
            codes.push('0');
        }
        seen.push(("seq", codes));
        let qual = r.qual.unwrap_or(vec![0xff; r.seq.len()]);
        seen.push(("qual", hex(&qual)));
        seen.push(("aux", hex(&r.aux)));
    }
    Ok(seen)
}

/// As `Walk::typed` renders it: type code, element count, and the elements of every value.
fn typed(values: &[BcfValue]) -> String {
    let mut head = (0, 0);
    let mut data = Vec::new();
    for value in values {
        head = match value {
            BcfValue::Missing => (0, 0),
            BcfValue::Int8(v) => (1, v.len()),
            BcfValue::Int16(v) => (2, v.len()),
            BcfValue::Int32(v) => (3, v.len()),
            BcfValue::Float(v) => (5, v.len()),
            BcfValue::String(s) => (7, s.len()),
        };
        match value {
            BcfValue::Missing => {}
            BcfValue::Int8(v) => data.extend(v.iter().flat_map(|x| x.to_le_bytes())),
            BcfValue::Int16(v) => data.extend(v.iter().flat_map(|x| x.to_le_bytes())),
            BcfValue::Int32(v) => data.extend(v.iter().flat_map(|x| x.to_le_bytes())),
            BcfValue::Float(v) => data.extend(v.iter().flat_map(|x| x.to_le_bytes())),
            BcfValue::String(s) => data.extend_from_slice(s.as_bytes()),
        }
    }
    format!("{}x{}:{}", head.0, head.1, hex(&data))
}

/// The reader drops a key's stored width; every sample key is an 8-bit one.
fn key(k: i32) -> String {
    typed(&[BcfValue::Int8(vec![i8::try_from(k).expect("small key")])])
}

fn read_bcf(payload: &[u8]) -> Result<Seen, String> {
    let bcf = bcf::read_bcf(&bgzf::compress(payload)).map_err(|e| e.to_string())?;
    let text = [bcf.header.as_bytes(), &[0]].concat();
    let mut seen = vec![("l_text", text.len().to_string()), ("text", hex(&text))];
    for r in bcf.records {
        seen.push(("chrom", r.chrom.to_string()));
        seen.push(("pos", r.pos.to_string()));
        seen.push(("rlen", r.rlen.to_string()));
        seen.push(("qual", r.qual.to_bits().to_string()));
        seen.push(("n_info", r.info.len().to_string()));
        seen.push(("n_allele", r.alleles.len().to_string()));
        seen.push(("n_sample", r.n_sample.to_string()));
        seen.push(("n_fmt", r.format.len().to_string()));
        seen.push(("id", typed(&[r.id])));
        seen.extend(r.alleles.into_iter().map(|a| ("alleles", typed(&[a]))));
        seen.push(("filter", typed(&[r.filter])));
        for (k, value) in r.info {
            seen.push(("info_key", key(k)));
            seen.push(("info_value", typed(&[value])));
        }
        for f in r.format {
            seen.push(("fmt_key", key(f.key)));
            seen.push(("fmt_values", typed(&f.samples)));
        }
    }
    Ok(seen)
}

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// Two references: one with two bins, statistics and intervals, one empty. No value
/// equals a neighbour's, so a swapped or shifted row reads a wrong value.
fn sample_index() -> (Vec<Bin>, RefMetadata, Vec<VirtualOffset>) {
    let wide = 0x0102_0304_0506_0708;
    let bins = vec![
        Bin {
            id: 4681,
            chunks: vec![chunk(11, wide), chunk(wide + 1, wide + 2)],
        },
        Bin {
            id: 585,
            chunks: vec![chunk(21, 22)],
        },
    ];
    let meta = RefMetadata {
        ref_beg: VirtualOffset(31),
        ref_end: VirtualOffset(32),
        n_mapped: 33,
        n_unmapped: 34,
    };
    (bins, meta, vec![VirtualOffset(41), VirtualOffset(42)])
}

fn bai_sample(n_no_coor: Option<u64>) -> Vec<u8> {
    let (bins, meta, intervals) = sample_index();
    let full = RefIndex {
        bins,
        intervals,
        metadata: Some(meta),
    };
    let empty = RefIndex {
        bins: vec![],
        intervals: vec![],
        metadata: None,
    };
    bai::write_bai(&Bai {
        refs: vec![full, empty],
        n_no_coor,
    })
    .expect("bai writes")
}

fn tbi_sample() -> Vec<u8> {
    let (bins, meta, intervals) = sample_index();
    let full = TbiRefIndex {
        bins,
        intervals,
        metadata: Some(meta),
    };
    let empty = TbiRefIndex {
        bins: vec![],
        intervals: vec![],
        metadata: None,
    };
    let tbi = Tbi {
        header: TbiHeader {
            format: 0x1_0000,
            col_seq: 4,
            col_beg: 5,
            col_end: 6,
            meta: 35,
            skip: 8,
        },
        names: vec!["chr1".to_owned(), "chrUn_2".to_owned()],
        refs: vec![full, empty],
        n_no_coor: Some(51),
    };
    tbi::write_tbi(&tbi).expect("tbi writes")
}

fn csi_sample(n_no_coor: Option<u64>) -> Vec<u8> {
    let (bins, meta, _) = sample_index();
    let bins = bins.into_iter().zip([61, 62]).map(|(b, loffset)| CsiBin {
        id: b.id,
        loffset: VirtualOffset(loffset),
        chunks: b.chunks,
    });
    let full = CsiRefIndex {
        bins: bins.collect(),
        metadata: Some(meta),
    };
    let empty = CsiRefIndex {
        bins: vec![],
        metadata: None,
    };
    let csi = Csi {
        min_shift: 13,
        depth: 6,
        aux: b"aux".to_vec(),
        refs: vec![full, empty],
        n_no_coor,
    };
    csi::write_csi(&csi).expect("csi writes")
}

fn bam_sample() -> Vec<u8> {
    let name = |name: &str, length| BamRef {
        name: name.to_owned(),
        length,
    };
    let ops = [(2, 0), (1, 1), (3, 2), (2, 4)];
    let full = BamRecord {
        read_name: "read_1".to_owned(),
        flag: 99,
        ref_id: 1,
        pos: 15,
        mapq: 60,
        bin: 4681,
        cigar: ops
            .map(|(len, op)| CigarOp {
                kind: CIGAR_OPS[op],
                len,
            })
            .to_vec(),
        next_ref_id: 0,
        next_pos: 25,
        tlen: -12,
        seq: b"ACGTN".to_vec(),
        qual: Some(vec![1, 2, 3, 4, 5]),
        aux: b"NMC\x02".to_vec(),
    };
    let unmapped = BamRecord {
        read_name: "r".to_owned(),
        flag: 4,
        ref_id: -1,
        pos: -1,
        mapq: 0,
        bin: 4680,
        cigar: vec![],
        next_ref_id: -1,
        next_pos: -1,
        tlen: 0,
        seq: b"GC".to_vec(),
        qual: None,
        aux: vec![],
    };
    let header = BamHeader {
        text: b"@CO\tx\n".to_vec(),
        references: vec![name("chr1", 1000), name("chrUn_2", 77)],
    };
    let records = vec![full, unmapped];
    bam::write_bam(&Bam { header, records }).expect("bam writes")
}

const BCF_HEADER: &str = "##fileformat=VCFv4.3\n";

fn text(s: &str) -> BcfValue {
    BcfValue::String(s.to_owned())
}

/// What the spec's worked example says its record holds: `chr1 101 rs123 A C 30.1 PASS
/// HM3;AC=3;AN=6;AA=C GT:GQ:DP:AD:PL`, in three samples. AD is as the spec's bytes have it;
/// its text has 32 and 16 where the bytes have 0x30, 0x30 and 0x20.
fn spec_record() -> Record {
    let field = |key, samples: [&[i8]; 3]| FormatField {
        key,
        samples: samples.map(|s| BcfValue::Int8(s.to_vec())).to_vec(),
    };
    let int = |v| BcfValue::Int8(vec![v]);
    Record {
        chrom: 1,
        pos: 100,
        rlen: 1,
        qual: 30.1,
        id: text("rs123"),
        alleles: vec![text("A"), text("C")],
        filter: int(0),
        info: vec![
            (80, BcfValue::Missing),
            (81, int(3)),
            (82, int(6)),
            (83, text("C")),
        ],
        n_sample: 3,
        format: vec![
            field(1, [&[2, 2], &[2, 4], &[4, 4]]),
            field(2, [&[10], &[10], &[10]]),
            field(3, [&[32], &[48], &[64]]),
            field(4, [&[48, 0], &[48, 32], &[0, 64]]),
            field(5, [&[0, 10, 100], &[10, 0, 100], &[100, 10, 0]]),
        ],
    }
}

/// The spec's record after a header of our own, because the example has no header.
fn spec_bcf() -> Vec<u8> {
    let l_text = u32::try_from(BCF_HEADER.len() + 1).expect("short header");
    let head = [b"BCF\x02\x02", &l_text.to_le_bytes()[..]].concat();
    [&head, BCF_HEADER.as_bytes(), &[0], &unhex(SPEC_BCF_RECORD)].concat()
}

fn bcf_sample() -> Vec<u8> {
    let wide = Record {
        chrom: 7,
        pos: -1,
        rlen: 9,
        qual: f32::from_bits(bcf::FLOAT_MISSING_BITS),
        id: text("an id over fifteen bytes"),
        alleles: vec![text("AC"), text("G"), text("T")],
        filter: BcfValue::Missing,
        info: vec![
            (11, BcfValue::Int16(vec![300, -301])),
            (12, BcfValue::Int32(vec![70_000])),
            (13, BcfValue::Float(vec![1.5, -2.5])),
        ],
        n_sample: 2,
        format: vec![FormatField {
            key: 14,
            samples: vec![text("xyz"), text("uvw")],
        }],
    };
    let records = vec![wide, spec_record()];
    let header = BCF_HEADER.to_owned();
    bcf::write_bcf(&Bcf { header, records }).expect("bcf writes")
}

fn bgzf_sample() -> Vec<u8> {
    // An FEXTRA with an unknown subfield before BC, which a reader must skip.
    let one = bgzf::compress(b"ACGTACGT");
    let block = &one[..one.len() - EOF_BLOCK.len()];
    let bsize = u16::try_from(block.len() - 1 + 7).expect("small block");
    let mut other = block[..10].to_vec();
    other.extend_from_slice(&[13, 0, b'X', b'Y', 3, 0, 9, 9, 9, b'B', b'C', 2, 0]);
    other.extend_from_slice(&bsize.to_le_bytes());
    other.extend_from_slice(&block[18..]);
    [&other, &*bgzf::compress(b"second block")].concat()
}

fn formats() -> Vec<Format> {
    let entry = |compressed_offset, uncompressed_offset| GziEntry {
        compressed_offset,
        uncompressed_offset,
    };
    let gzi = Gzi::from_entries(vec![entry(100, 65_280), entry(1 << 40, 1 << 41)]);
    let plain = |b: &[u8]| bgzf::decompress(b).expect("bgzf reads");
    vec![
        Format {
            name: "bgzf",
            source: include_str!("../tables/layouts/bgzf.yaml"),
            read: read_bgzf,
            checked: &["id", "cm", "flg", "xlen", "cdata"],
            ignored: &["mtime", "xfl", "os"],
            samples: vec![bgzf_sample(), fixture("tiny.bgzf"), unhex(SPEC_EOF)],
            planted: &[
                ("name: mtime, type: u32", "name: mtime, type: u16"),
                ("name: xlen, type: u16", "name: xlen, type: u8"),
                ("name: bsize, type: u16", "name: bsize, type: u8"),
                ("xlen - 19", "xlen - 18"),
                ("name: crc32, type: u32", "name: crc32, type: u64"),
                ("name: crc32", "name: isize_"),
                ("const_equal 04", "const_equal 05"),
            ],
        },
        Format {
            name: "gzi",
            source: include_str!("../tables/layouts/gzi.yaml"),
            read: read_gzi,
            checked: &[],
            ignored: &[],
            samples: vec![
                gzi::write_gzi(&gzi.expect("gzi builds")),
                gzi::write_gzi(&Gzi::new()),
                fixture("tiny.gzi"),
            ],
            planted: &[
                (
                    "name: number_entries, type: u64",
                    "name: number_entries, type: u32",
                ),
                ("offset, type: u64", "offset, type: u32"),
                ("name: compressed_offset", "name: uncompressed"),
                ("count: number_entries", "count: 1"),
            ],
        },
        Format {
            name: "bai",
            source: include_str!("../tables/layouts/bai.yaml"),
            read: read_bai,
            checked: &["magic"],
            ignored: &[],
            samples: vec![bai_sample(Some(51)), bai_sample(None), fixture("tiny.bai")],
            planted: &[
                ("bytes[4]", "bytes[3]"),
                ("name: n_bin, type: i32", "name: n_bin, type: i64"),
                ("name: bin, type: u32", "name: bin, type: u16"),
                ("name: chunk_beg, type: u64", "name: chunk_beg, type: u32"),
                ("count: n_intv", "count: n_bin"),
                (
                    "  - { name: n_no_coor, type: u64, count: if_present }\n",
                    "",
                ),
            ],
        },
        Format {
            name: "tbi",
            source: include_str!("../tables/layouts/tbi.yaml"),
            read: read_tbi,
            checked: &["magic"],
            ignored: &[],
            samples: vec![plain(&tbi_sample()), plain(&fixture("tiny.tbi"))],
            planted: &[
                ("name: col_seq, type: i32", "name: col_seq, type: i16"),
                ("  - { name: skip, type: i32 }\n", ""),
                ("name: meta", "name: skip_"),
                ("sum_equal l_nm", "sum_equal skip"),
                (", count: n_ref, constraint: sum_equal l_nm", ""),
                ("name: n_chunk, type: i32", "name: n_chunk, type: i64"),
            ],
        },
        Format {
            name: "csi",
            source: include_str!("../tables/layouts/csi.yaml"),
            read: read_csi,
            checked: &["magic"],
            ignored: &[],
            samples: vec![plain(&csi_sample(Some(51))), plain(&csi_sample(None))],
            planted: &[
                ("const_equal 43534901", "const_equal 43534902"),
                ("name: depth, type: i32", "name: depth, type: i16"),
                ("bytes[l_aux]", "bytes[depth]"),
                ("  - { name: loffset, type: u64 }\n", ""),
                ("name: loffset", "name: ioffset"),
                (
                    "  - { name: n_no_coor, type: u64, count: if_present }\n",
                    "",
                ),
            ],
        },
        Format {
            name: "bam",
            source: include_str!("../tables/layouts/bam.yaml"),
            read: read_bam,
            checked: &["magic", "block_size"],
            ignored: &[],
            samples: vec![plain(&bam_sample()), plain(&fixture("tiny.bam"))],
            planted: &[
                ("name: l_ref, type: i32", "name: l_ref, type: i16"),
                ("sum_equal l_read_name", "sum_equal mapq"),
                ("name: flag, type: u16", "name: flag, type: u8"),
                ("name: tlen, type: i32", "name: tlen, type: u32"),
                ("count: n_cigar_op", "count: n_ref"),
                ("bytes[l_seq / 2]", "bytes[l_seq / 3]"),
                (" - n_cigar_op * 4", ""),
                ("block_size - 32", "block_size - 33"),
            ],
        },
        Format {
            name: "bcf",
            source: include_str!("../tables/layouts/bcf.yaml"),
            read: read_bcf,
            checked: &["magic", "major", "minor", "l_shared", "l_indiv"],
            ignored: &[],
            samples: vec![
                spec_bcf(),
                plain(&bcf_sample()),
                plain(&fixture("tiny.bcf")),
            ],
            planted: &[
                ("const_equal 02", "const_equal 03"),
                ("sum_equal l_shared", "sum_equal l_indiv"),
                ("sum_equal l_indiv", "sum_equal l_shared"),
                ("name: rlen, type: i32", "name: rlen, type: i16"),
                ("type: u24", "type: u32"),
                ("count: n_allele", "count: n_info"),
                ("typed[n_sample]", "typed[n_fmt]"),
                ("name: filter", "name: id_"),
            ],
        },
    ]
}

#[test]
fn every_layout_table_agrees_with_its_reader_and_writer() {
    let wrong: Vec<String> = formats()
        .iter()
        .filter_map(|f| check(f, f.source).err().map(|e| format!("{}: {e}", f.name)))
        .collect();
    assert_eq!(wrong, Vec::<String>::new());
}

#[test]
fn every_planted_table_defect_is_refused() {
    for f in formats() {
        for (from, to) in f.planted {
            let bad = f.source.replacen(from, to, 1);
            assert_ne!(bad, f.source, "{}: {from:?} is not in the table", f.name);
            assert!(check(&f, &bad).is_err(), "{}: {from:?} -> {to:?}", f.name);
        }
    }
}

/// Two fields of one width exchanged: every offset and size stays right, so only the
/// values the reader decodes can refuse it.
#[test]
fn exchanged_fields_of_one_width_are_refused() {
    let pairs = [
        ("bgzf", "crc32", "isize"),
        ("gzi", "compressed_offset", "uncompressed_offset"),
        ("bai", "chunk_beg", "chunk_end"),
        ("tbi", "col_seq", "col_beg"),
        ("csi", "chunk_beg", "chunk_end"),
        ("bam", "next_refID", "next_pos"),
        ("bcf", "pos", "rlen"),
    ];
    for (name, a, b) in pairs {
        let all = formats();
        let f = all.iter().find(|f| f.name == name).expect("format exists");
        let (a, b) = (format!("name: {a},"), format!("name: {b},"));
        let bad = f
            .source
            .replace(&a, "name: ?,")
            .replace(&b, &a)
            .replace("name: ?,", &b);
        assert_ne!(bad, f.source, "{name}");
        let err = check(f, &bad).expect_err(name);
        assert!(err.starts_with("field "), "{name}: {err}");
    }
}

/// The bytes are the specs', not our writers': an error that a reader and a writer share
/// shows here. `formats` also walks both byte strings with the tables.
#[test]
fn the_specs_own_example_bytes_agree_with_reader_writer_and_table() {
    assert_eq!(unhex(SPEC_EOF), EOF_BLOCK);
    let example = Bcf {
        header: BCF_HEADER.to_owned(),
        records: vec![spec_record()],
    };
    let bytes = spec_bcf();
    assert_eq!(
        bcf::read_bcf(&bgzf::compress(&bytes)).as_ref(),
        Ok(&example)
    );
    let written = bcf::write_bcf(&example).expect("bcf writes");
    assert_eq!(bgzf::decompress(&written), Ok(bytes.clone()));

    let layout = parse(include_str!("../tables/layouts/bcf.yaml")).expect("table parses");
    let leaves = walk(&layout, &bytes).expect("table walks");
    let lengths = leaves.iter().filter(|l| l.name.starts_with("l_"));
    let lengths: Vec<&str> = lengths.map(|l| l.value.as_str()).collect();
    assert_eq!(lengths, ["22", "51", "42"]);
}

#[test]
fn a_malformed_table_is_refused() {
    let row = "- { name: a, type: u8 }";
    let bad = [
        (row.to_owned(), "before any group"),
        (format!("file:\n{row}\n{row}"), "repeated in"),
        (format!("file:\n{row}\nfile:\n{row}"), "group \"file\" rep"),
        (format!("file:\n{row}\nx:\n{row}"), "is not used"),
        ("file:".to_owned(), "has no rows"),
        ("file:\n- name: a".to_owned(), "not a row"),
        ("file:\n- { name: a }".to_owned(), "name or type missing"),
        ("file:\n- { name: a, type: f32 }".to_owned(), "unknown type"),
        ("file:\n- { name: a, size: 1 }".to_owned(), "unknown key"),
        (
            "file:\n- { name: a, name: b }".to_owned(),
            "\"name\" repeated",
        ),
    ];
    for (source, want) in &bad {
        let got = parse(source).err().unwrap_or_default();
        assert!(got.contains(want), "{source:?}: {got:?}");
    }
}

#[test]
fn the_walker_follows_the_row_format() {
    let walked = |source: &str, bytes: &[u8]| {
        let leaves = walk(&parse(source)?, bytes)?;
        Ok::<_, String>(
            leaves
                .iter()
                .map(|l| format!("{}@{:?}={}", l.name, l.at, l.value))
                .collect::<Vec<_>>()
                .join(" "),
        )
    };
    let ok = |source: &str, bytes: &[u8], want: &str| {
        assert_eq!(walked(source, bytes).as_deref(), Ok(want), "{source}");
    };
    let no = |source: &str, bytes: &[u8], want: &str| {
        let got = walked(source, bytes).err().unwrap_or_default();
        assert!(got.contains(want), "{source}: {got:?}");
    };
    ok(
        "file:\n- { name: a, type: i16 }",
        &[0xfe, 0xff],
        "a@0..2=-2",
    );
    ok(
        "file:\n- { name: a, type: u16 }",
        &[0xfe, 0xff],
        "a@0..2=65534",
    );
    ok(
        "file:\n- { name: n, type: u8 }\n- { name: s, type: cstring, count: n }",
        b"\x02x\0yz\0",
        "n@0..1=2 s@1..3=x s@3..6=yz",
    );
    ok(
        "file:\n- { name: n, type: u8 }\n- { name: b, type: \"bytes[n - 1]\" }",
        &[3, 7, 8],
        "n@0..1=3 b@1..3=0708",
    );
    let opt = "file:\n- { name: a, type: u8 }\n- { name: b, type: u8, count: if_present }";
    ok(opt, &[1], "a@0..1=1");
    ok(opt, &[1, 2], "a@0..1=1 b@1..2=2");
    no(opt, &[1, 2, 3], "table ends at 2 of 3");
    no("file:\n- { name: a, type: u16 }", &[1], "past the end");
    no(
        "file:\n- { name: a, type: u8, count: z }",
        &[1],
        "not an earlier",
    );
    no(
        "file:\n- { name: n, type: u8 }\n- { name: b, type: \"bytes[n - 9]\" }",
        &[3],
        "is negative",
    );
    no(
        "file:\n- { name: a, type: u8, constraint: const_equal 02 }",
        &[1],
        "const_equal 02",
    );
    no(
        "file:\n- { name: a, type: u8, constraint: sum_equal 2 }",
        &[1],
        "sum_equal 2",
    );
    no(
        "file:\n- { name: a, type: u8, constraint: near 2 }",
        &[1],
        "unknown constraint",
    );
    let sub = "file:\n- { name: x, type: subfields, count: 5 }\nBC:\n- { name: a, type: u8 }";
    ok(sub, b"BC\x01\0\x07", "a@4..5=7");
    ok(sub, b"XX\x01\0\x07", "");
    no(sub, b"BC\x02\0\x07\x07", "subfield BC ends");
    no(sub, b"XX\x02\0\x07\x07", "past their length");
    no("file:\n- { name: x, type: cstring }", b"ab", "no NUL");
    let sized = |size: &str| {
        format!("file:\n- {{ name: n, type: u8 }}\n- {{ name: b, type: \"bytes[{size}]\" }}")
    };
    ok(&sized("n * 2 - 3"), &[2, 7], "n@0..1=2 b@1..2=07");
    ok(&sized("n / 2"), &[3, 7, 8], "n@0..1=3 b@1..3=0708");
    no(&sized("n / 0"), &[3], "bad count");
    ok(
        "file:\n- { name: a, type: u24 }",
        &[1, 2, 3],
        "a@0..3=197121",
    );
    let one = "file:\n- { name: a, type: typed }";
    ok(one, &[0x00], "a@0..1=0x0:");
    ok(
        one,
        &[0x23, 1, 2, 3, 4, 5, 6, 7, 8],
        "a@0..9=3x2:0102030405060708",
    );
    ok(one, &[0xf2, 0x12, 1, 0, 8, 9], "a@0..6=2x1:0809");
    ok(one, &[0xf7, 0x13, 2, 0, 0, 0, 8, 9], "a@0..8=7x2:0809");
    no(one, &[0x14], "bad type code 4");
    no(one, &[0xf1, 0x21, 1], "bad overflow count 21");
    let two = "file:\n- { name: a, type: \"typed[2]\" }";
    ok(
        two,
        &[0x15, 1, 2, 3, 4, 5, 6, 7, 8],
        "a@0..9=5x1:0102030405060708",
    );
    no(two, &[0x11, 1], "past the end");
}
