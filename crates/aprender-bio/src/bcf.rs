//! BCF v2.2 binary reader and writer (`BIO-BCF-001`, VCFv4.3 §6).
//!
//! A BCF file is a BGZF stream ([`crate::bgzf`]) whose decompressed payload is a
//! five-byte magic (`BCF`, major `2`, minor `1` or `2`), a length-prefixed VCF
//! header text ending in NUL, then records. Each record has two length-prefixed
//! sections: the shared section (a 24-byte fixed core, then ID, REF and ALT
//! alleles, FILTER and INFO pairs) and the individual section (one FORMAT field
//! per entry, each holding one typed vector per sample).
//!
//! Every typed value starts with a descriptor byte. The low nibble is the element
//! type and the high nibble the element count. A count nibble of 15 means the
//! count follows as a typed integer ("overflow").
//!
//! Missing and end-of-vector sentinels stay as their raw bit patterns inside
//! vectors. Canonical BCF v2.2 files written by [`write_bcf`] round-trip
//! byte-identically; arbitrary BCF v2.1/v2.2 inputs preserve all typed values
//! and sentinel bit patterns while normalizing header minor version (`2.1` to
//! `2.2`), trailing multi-NUL header padding, dictionary-key/overflow integer
//! widths, zero-sample (`n_sample == 0`) FORMAT descriptors (to `0x00`), a
//! `Missing` ID (written as the typed empty string `0x07`, which bcftools
//! accepts; `0x00` is refused), and BGZF block framing on write. Error offsets are positions in the decompressed
//! payload.
//!
//! Memory-model & zero-width amplification bound: [`read_bcf`] is an eager
//! in-memory parser ([`bgzf::decompress`] materializes the full payload, and
//! non-zero-width elements across alleles, INFO, and FORMAT expand 1..4 payload
//! bytes into a 32-byte [`BcfValue`] slot plus a per-sample/per-field heap
//! `Vec`/`String` allocation; callers reading untrusted input should bound
//! compressed/decompressed size externally). For zero-width FORMAT fields
//! (which consume 0 payload bytes per sample and would otherwise allow
//! unbounded `2^24`-slot allocation per ~37-byte record), each record gets
//! [`ZERO_WIDTH_FREE_PER_RECORD`] (`64`) uncharged zero-width slots (at most
//! ~2 KiB of 32-byte [`BcfValue`] slots per >=32-byte record) and any
//! per-record zero-width slots above `64` draw from a shared **file-wide** pool
//! of [`MAX_ZERO_WIDTH_SAMPLES`] (`262_144`, ~8 MiB) enforced symmetrically on
//! read and write. Ordinary many-record files (e.g., 100,000 records x <=64
//! samples) charge zero to the excess pool and always succeed, while both
//! single-record and multi-record zero-width bombs are bounded to
//! `O(payload_len) + ~8 MiB` and refused with `BIO_ERR_BCF_LIMIT`.

use crate::bgzf::{self, BgzfError};
use std::fmt;

const MAGIC: [u8; 3] = *b"BCF";
const MAJOR: u8 = 2;
const MINOR_MIN: u8 = 1;
const MINOR_MAX: u8 = 2;
/// Minor version written by [`write_bcf`].
const MINOR_WRITTEN: u8 = 2;
/// Fixed shared core: CHROM, POS, rlen, QUAL, n_info, n_allele, n_sample, n_fmt.
const CORE_LEN: usize = 24;
/// Largest sample count the 24-bit `n_sample` field can hold.
const MAX_SAMPLES: u32 = 0x00FF_FFFF;
/// Count nibble value that means "the count follows as a typed integer".
const OVERFLOW_NIBBLE: u8 = 15;

const TYPE_MISSING: u8 = 0;
const TYPE_INT8: u8 = 1;
const TYPE_INT16: u8 = 2;
const TYPE_INT32: u8 = 3;
const TYPE_FLOAT: u8 = 5;
const TYPE_CHAR: u8 = 7;

/// Int8 missing value (`0x80`).
pub const INT8_MISSING: i8 = i8::MIN;
/// Int8 end-of-vector value (`0x81`).
pub const INT8_END_OF_VECTOR: i8 = i8::MIN + 1;
/// Int16 missing value (`0x8000`).
pub const INT16_MISSING: i16 = i16::MIN;
/// Int16 end-of-vector value (`0x8001`).
pub const INT16_END_OF_VECTOR: i16 = i16::MIN + 1;
/// Int32 missing value (`0x80000000`).
pub const INT32_MISSING: i32 = i32::MIN;
/// Int32 end-of-vector value (`0x80000001`).
pub const INT32_END_OF_VECTOR: i32 = i32::MIN + 1;
/// Float missing value, as its bit pattern (`0x7F800001`).
pub const FLOAT_MISSING_BITS: u32 = 0x7F80_0001;
/// Float end-of-vector value, as its bit pattern (`0x7F800002`).
pub const FLOAT_END_OF_VECTOR_BITS: u32 = 0x7F80_0002;

const E_MAGIC: &str = "BIO_ERR_BCF_MAGIC";
const E_VERSION: &str = "BIO_ERR_BCF_VERSION";
const E_HEADER_NUL: &str = "BIO_ERR_BCF_HEADER_NUL";
const E_HEADER_UTF8: &str = "BIO_ERR_BCF_HEADER_UTF8";
const E_TRUNCATED: &str = "BIO_ERR_BCF_TRUNCATED";
const E_RECORD: &str = "BIO_ERR_BCF_RECORD";
const E_TYPE: &str = "BIO_ERR_BCF_TYPE";
const E_OVERFLOW: &str = "BIO_ERR_BCF_OVERFLOW";
const E_LENGTH: &str = "BIO_ERR_BCF_LENGTH";
const E_STRING: &str = "BIO_ERR_BCF_STRING";
const E_KEY: &str = "BIO_ERR_BCF_KEY";
const E_LIMIT: &str = "BIO_ERR_BCF_LIMIT";
const E_SAMPLES: &str = "BIO_ERR_BCF_SAMPLES";
const E_SHAPE: &str = "BIO_ERR_BCF_SHAPE";

/// A typed BCF value. `Missing` is the type-0 null value with no elements; the
/// vector variants hold raw elements, sentinels included.
///
/// Note: derived [`PartialEq`] uses IEEE-754 `f32` equality, so `Float` vectors
/// containing NaN sentinel bit patterns ([`FLOAT_MISSING_BITS`],
/// [`FLOAT_END_OF_VECTOR_BITS`]) compare unequal under `==`; compare `.to_bits()`
/// when checking NaN sentinel preservation.
#[derive(Debug, Clone, PartialEq)]
pub enum BcfValue {
    /// Type 0: a missing value with no elements.
    Missing,
    /// Type 1 elements.
    Int8(Vec<i8>),
    /// Type 2 elements.
    Int16(Vec<i16>),
    /// Type 3 elements.
    Int32(Vec<i32>),
    /// Type 5 elements, bit-exact (NaN payloads survive a round trip).
    Float(Vec<f32>),
    /// Type 7 characters; the byte length is the element count.
    String(String),
}

/// One FORMAT field: its dictionary key and one value per sample.
#[derive(Debug, Clone, PartialEq)]
pub struct FormatField {
    /// Dictionary index of the field name.
    pub key: i32,
    /// One value per sample, all of the same type and element count.
    pub samples: Vec<BcfValue>,
}

/// One BCF record. Alleles hold REF first, then ALT.
///
/// Note: derived [`PartialEq`] uses IEEE-754 `f32` equality on `qual` and any
/// `BcfValue::Float`, so records with missing `qual` ([`FLOAT_MISSING_BITS`],
/// `0x7F800001`, a signaling NaN with bit 22 clear) compare unequal under `==`;
/// compare `.to_bits()` for NaN sentinel fields (values are stored and copied
/// without floating-point arithmetic so raw sentinel bits stay intact).
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// CHROM dictionary index.
    pub chrom: i32,
    /// 0-based POS (`-1` represents VCF 1-based telomeric `POS=0`).
    pub pos: i32,
    /// Reference length (`rlen`).
    pub rlen: i32,
    /// QUAL, bit-exact.
    pub qual: f32,
    /// ID value (`Missing` or `String`).
    pub id: BcfValue,
    /// REF followed by ALT alleles (each a `String`).
    pub alleles: Vec<BcfValue>,
    /// FILTER dictionary indices (`Missing` or an integer vector).
    pub filter: BcfValue,
    /// INFO pairs: dictionary key and value.
    pub info: Vec<(i32, BcfValue)>,
    /// Sample count (24-bit on disk). Checked against every present FORMAT field;
    /// records with empty `format` may carry any 24-bit `n_sample` per VCFv4.3 §6.3.3.
    pub n_sample: u32,
    /// FORMAT fields, each with `n_sample` values.
    pub format: Vec<FormatField>,
}

/// A BCF file: the VCF header text and its records.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Bcf {
    /// VCF header text, without the trailing NUL.
    pub header: String,
    /// Records in file order.
    pub records: Vec<Record>,
}

/// A BCF refusal. Reads report the rule and the decompressed byte offset;
/// writes report the rule that the value broke.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BcfError {
    /// BGZF framing was refused; see [`BgzfError`].
    Bgzf(BgzfError),
    /// The decompressed payload is malformed at `offset` for rule `code`.
    Malformed {
        /// Byte offset in the decompressed payload.
        offset: usize,
        /// `BIO_ERR_BCF_*` rule name.
        code: &'static str,
    },
    /// The value cannot be encoded; `code` names the violated rule.
    Unwritable {
        /// `BIO_ERR_BCF_*` rule name.
        code: &'static str,
    },
    /// A record's `l_shared + l_indiv` exceeds the record ceiling; refused before
    /// either section is read.
    RecordTooLarge {
        /// Shared section length (`l_shared`) as read from disk.
        l_shared: u32,
        /// Individual section length (`l_indiv`) as read from disk.
        l_indiv: u32,
        /// The ceiling in force, in bytes.
        limit: u32,
    },
}

impl fmt::Display for BcfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bgzf(e) => fmt::Display::fmt(e, f),
            Self::Malformed { offset, code } => {
                write!(f, "{code}: byte offset {offset} is not valid BCF")
            }
            Self::Unwritable { code } => write!(f, "{code}: value cannot be written as BCF"),
            Self::RecordTooLarge {
                l_shared,
                l_indiv,
                limit,
            } => write!(
                f,
                "BIO_ERR_RECORD_TOO_LARGE: record sections {l_shared} + {l_indiv} bytes exceed limit {limit}"
            ),
        }
    }
}

impl std::error::Error for BcfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bgzf(e) => Some(e),
            _ => None,
        }
    }
}

impl From<BgzfError> for BcfError {
    fn from(e: BgzfError) -> Self {
        Self::Bgzf(e)
    }
}

fn malformed(offset: usize, code: &'static str) -> BcfError {
    BcfError::Malformed { offset, code }
}

fn unwritable(code: &'static str) -> BcfError {
    BcfError::Unwritable { code }
}

/// Default per-record ceiling on `l_shared + l_indiv`, in bytes (64 MiB).
pub const DEFAULT_MAX_RECORD_BYTES: u32 = 67_108_864;

/// Reads a BGZF-framed BCF file under [`DEFAULT_MAX_RECORD_BYTES`].
///
/// # Errors
///
/// Returns [`BcfError::Bgzf`] when the BGZF framing is refused, and
/// [`BcfError::Malformed`] for any BCF rule violation (magic, version, header
/// NUL, truncated or inconsistent records, invalid type tags, bad overflow
/// lengths, non-integer keys, non-UTF-8 strings, or file-wide excess zero-width
/// FORMAT sample slots above [`ZERO_WIDTH_FREE_PER_RECORD`] per record
/// exceeding [`MAX_ZERO_WIDTH_SAMPLES`]), and [`BcfError::RecordTooLarge`] when
/// a record's `l_shared + l_indiv` exceeds [`DEFAULT_MAX_RECORD_BYTES`].
pub fn read_bcf(bytes: &[u8]) -> Result<Bcf, BcfError> {
    read_bcf_with_limit(bytes, DEFAULT_MAX_RECORD_BYTES)
}

/// Reads a BGZF-framed BCF file, refusing any record whose `l_shared + l_indiv`
/// exceeds `max_record_bytes`.
///
/// # Errors
///
/// The same errors as [`read_bcf`], with [`BcfError::RecordTooLarge`] judged
/// against `max_record_bytes` instead of [`DEFAULT_MAX_RECORD_BYTES`].
pub fn read_bcf_with_limit(bytes: &[u8], max_record_bytes: u32) -> Result<Bcf, BcfError> {
    let payload = bgzf::decompress(bytes)?;
    let mut cur = Cursor::new(&payload, 0);
    let header = read_header(&mut cur)?;
    let mut records = Vec::new();
    let mut zero_width_excess = 0usize;
    while !cur.at_end() {
        records.push(read_record(
            &mut cur,
            &mut zero_width_excess,
            max_record_bytes,
        )?);
    }
    Ok(Bcf { header, records })
}

/// Writes `bcf` as BGZF-framed BCF v2.2.
///
/// # Errors
///
/// Returns [`BcfError::Unwritable`] when the header contains a NUL, a record
/// has invalid core coordinates (`chrom < 0`, `pos < -1`, or `rlen < 0`), an
/// invalid field type (`id` not `Missing`/`String`, allele not `String`, or
/// `filter` not `Missing`/integer vector), a negative INFO/FORMAT dictionary
/// key, more samples than the 24-bit field holds, a present FORMAT field whose
/// `samples.len() != n_sample` or whose per-sample values differ in type or
/// length, file-wide excess zero-width FORMAT sample slots exceeding
/// [`MAX_ZERO_WIDTH_SAMPLES`], or a count exceeding its on-disk width.
pub fn write_bcf(bcf: &Bcf) -> Result<Vec<u8>, BcfError> {
    let mut payload = Vec::new();
    write_header(&mut payload, &bcf.header)?;
    let mut zero_width_excess = 0usize;
    for rec in &bcf.records {
        write_record(&mut payload, rec, &mut zero_width_excess)?;
    }
    Ok(bgzf::compress(&payload))
}

/// Bounds-checked reader over a byte slice. `base` is the payload offset of
/// `bytes[0]`, so errors always report absolute offsets.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    base: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8], base: usize) -> Self {
        Self {
            bytes,
            pos: 0,
            base,
        }
    }

    fn offset(&self) -> usize {
        self.base + self.pos
    }

    fn at_end(&self) -> bool {
        self.pos == self.bytes.len()
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], BcfError> {
        let at = self.offset();
        let slice = self
            .pos
            .checked_add(n)
            .and_then(|end| self.bytes.get(self.pos..end))
            .ok_or_else(|| malformed(at, E_TRUNCATED))?;
        self.pos += n;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], BcfError> {
        let bytes = self.take(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, BcfError> {
        let [b] = self.array::<1>()?;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32, BcfError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn i32(&mut self) -> Result<i32, BcfError> {
        Ok(i32::from_le_bytes(self.array()?))
    }

    fn f32(&mut self) -> Result<f32, BcfError> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    /// Splits off the next `n` bytes as a cursor of their own.
    fn sub(&mut self, n: usize) -> Result<Cursor<'a>, BcfError> {
        let base = self.offset();
        let bytes = self.take(n)?;
        Ok(Cursor::new(bytes, base))
    }
}

/// Converts a `u32` length read from disk to `usize` (lossless on 32-bit and 64-bit targets).
fn to_len(n: u32) -> usize {
    n as usize
}

fn expect_end(cur: &Cursor<'_>) -> Result<(), BcfError> {
    if cur.at_end() {
        Ok(())
    } else {
        Err(malformed(cur.offset(), E_RECORD))
    }
}

/// Bytes per element for a type code, or `None` for a reserved or unknown code.
fn elem_size(ty: u8) -> Option<usize> {
    match ty {
        TYPE_MISSING => Some(0),
        TYPE_INT8 | TYPE_CHAR => Some(1),
        TYPE_INT16 => Some(2),
        TYPE_INT32 | TYPE_FLOAT => Some(4),
        _ => None,
    }
}

/// Byte count of `copies` vectors of `len` elements of type `ty`.
fn byte_count(ty: u8, len: usize, copies: usize, at: usize) -> Result<usize, BcfError> {
    let size = elem_size(ty).unwrap_or(0);
    len.checked_mul(size)
        .and_then(|bytes| bytes.checked_mul(copies))
        .ok_or_else(|| malformed(at, E_TRUNCATED))
}

fn read_header(cur: &mut Cursor<'_>) -> Result<String, BcfError> {
    let at = cur.offset();
    if cur.take(3)? != MAGIC.as_slice() {
        return Err(malformed(at, E_MAGIC));
    }
    let at = cur.offset();
    let [major, minor] = cur.array::<2>()?;
    if major != MAJOR || !(MINOR_MIN..=MINOR_MAX).contains(&minor) {
        return Err(malformed(at, E_VERSION));
    }
    let l_text = to_len(cur.u32()?);
    let at = cur.offset();
    let text = cur.take(l_text)?;
    // VCFv4.3 §6.2: header text is NUL-terminated and may include trailing NUL padding,
    // but interior NULs before non-NUL bytes are malformed.
    if text.last() != Some(&0) {
        return Err(malformed(at, E_HEADER_NUL));
    }
    let mut body = text;
    while let Some((&0, rest)) = body.split_last() {
        body = rest;
    }
    if body.contains(&0) {
        return Err(malformed(at, E_HEADER_NUL));
    }
    String::from_utf8(body.to_vec()).map_err(|_| malformed(at, E_HEADER_UTF8))
}

/// Decodes a typed value's elements from exactly `bytes`.
fn decode(ty: u8, bytes: &[u8]) -> Result<BcfValue, &'static str> {
    match ty {
        TYPE_MISSING => Ok(BcfValue::Missing),
        TYPE_INT8 => Ok(BcfValue::Int8(
            bytes.iter().map(|b| i8::from_le_bytes([*b])).collect(),
        )),
        TYPE_INT16 => Ok(BcfValue::Int16(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c))
                .collect(),
        )),
        TYPE_INT32 => Ok(BcfValue::Int32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect(),
        )),
        TYPE_FLOAT => Ok(BcfValue::Float(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        )),
        TYPE_CHAR => String::from_utf8(bytes.to_vec())
            .map(BcfValue::String)
            .map_err(|_| E_STRING),
        _ => Err(E_TYPE),
    }
}

/// Reads a descriptor byte and its count, returning `(type, count)`.
fn read_descriptor(cur: &mut Cursor<'_>) -> Result<(u8, usize), BcfError> {
    let at = cur.offset();
    let [byte] = cur.array::<1>()?;
    let ty = byte & 0x0F;
    let nibble = byte >> 4;
    let len = if nibble == OVERFLOW_NIBBLE {
        read_overflow(cur)?
    } else {
        usize::from(nibble)
    };
    let valid = elem_size(ty).is_some() && (ty != TYPE_MISSING || len == 0);
    if valid {
        Ok((ty, len))
    } else {
        Err(malformed(at, E_TYPE))
    }
}

/// Reads an overflow count: a one-element typed integer of width 1, 2 or 4.
fn read_overflow(cur: &mut Cursor<'_>) -> Result<usize, BcfError> {
    let at = cur.offset();
    let [byte] = cur.array::<1>()?;
    let ty = byte & 0x0F;
    if byte >> 4 != 1 {
        return Err(malformed(at, E_OVERFLOW));
    }
    let n = match ty {
        TYPE_INT8 => i64::from(i8::from_le_bytes(cur.array()?)),
        TYPE_INT16 => i64::from(i16::from_le_bytes(cur.array()?)),
        TYPE_INT32 => i64::from(i32::from_le_bytes(cur.array()?)),
        _ => return Err(malformed(at, E_OVERFLOW)),
    };
    usize::try_from(n).map_err(|_| malformed(at, E_LENGTH))
}

/// Reads one typed value.
fn read_typed(cur: &mut Cursor<'_>) -> Result<BcfValue, BcfError> {
    let (ty, len) = read_descriptor(cur)?;
    let at = cur.offset();
    let bytes = cur.take(byte_count(ty, len, 1, at)?)?;
    decode(ty, bytes).map_err(|code| malformed(at, code))
}

/// Reads a non-negative integer dictionary key (a one-element integer vector).
fn key_of(value: &BcfValue, at: usize) -> Result<i32, BcfError> {
    let key = match value {
        BcfValue::Int8(v) => match v.as_slice() {
            [k] if *k >= 0 => Some(i32::from(*k)),
            _ => None,
        },
        BcfValue::Int16(v) => match v.as_slice() {
            [k] if *k >= 0 => Some(i32::from(*k)),
            _ => None,
        },
        BcfValue::Int32(v) => match v.as_slice() {
            [k] if *k >= 0 => Some(*k),
            _ => None,
        },
        _ => None,
    };
    key.ok_or_else(|| malformed(at, E_KEY))
}

fn read_core(cur: &mut Cursor<'_>) -> Result<Core, BcfError> {
    let at = cur.offset();
    let chrom = cur.i32()?;
    let pos = cur.i32()?;
    let rlen = cur.i32()?;
    let qual = cur.f32()?;
    let n_info = u16::from_le_bytes(cur.array()?);
    let n_allele = u16::from_le_bytes(cur.array()?);
    let [s0, s1, s2] = cur.array::<3>()?;
    let n_fmt = cur.u8()?;
    // VCFv4.3 §6.3.3: chrom >= 0, rlen >= 0, pos >= -1 (-1 encodes 1-based telomeric POS=0).
    if chrom < 0 || pos < -1 || rlen < 0 {
        return Err(malformed(at, E_RECORD));
    }
    Ok(Core {
        chrom,
        pos,
        rlen,
        qual,
        n_info: usize::from(n_info),
        n_allele: usize::from(n_allele),
        n_fmt: usize::from(n_fmt),
        n_sample: u32::from_le_bytes([s0, s1, s2, 0]),
    })
}

/// The fixed 24-byte shared core, with the packed counts unpacked.
struct Core {
    chrom: i32,
    pos: i32,
    rlen: i32,
    qual: f32,
    n_info: usize,
    n_allele: usize,
    n_fmt: usize,
    n_sample: u32,
}

fn is_valid_id(value: &BcfValue) -> bool {
    matches!(value, BcfValue::Missing | BcfValue::String(_))
}

fn is_valid_allele(value: &BcfValue) -> bool {
    matches!(value, BcfValue::String(_))
}

fn is_valid_filter(value: &BcfValue) -> bool {
    matches!(
        value,
        BcfValue::Missing | BcfValue::Int8(_) | BcfValue::Int16(_) | BcfValue::Int32(_)
    )
}

fn read_record(
    cur: &mut Cursor<'_>,
    zero_width_excess: &mut usize,
    max_record_bytes: u32,
) -> Result<Record, BcfError> {
    let l_shared = cur.u32()?;
    let l_indiv = cur.u32()?;
    // Summed in u64 so two u32 lengths cannot wrap; refused before any section is taken.
    if u64::from(l_shared) + u64::from(l_indiv) > u64::from(max_record_bytes) {
        return Err(BcfError::RecordTooLarge {
            l_shared,
            l_indiv,
            limit: max_record_bytes,
        });
    }
    let mut shared = cur.sub(to_len(l_shared))?;
    let mut indiv = cur.sub(to_len(l_indiv))?;
    let core = read_core(&mut shared)?;
    let id_at = shared.offset();
    // A zero-length typed string (`0x07`) is the spec's missing ID; it reads as `Missing`.
    // On the wire an empty ID string is indistinguishable from a missing ID, so
    // `String("")` normalizes to `Missing` on read (pinned by the tests at the end of this file).
    let id = match read_typed(&mut shared)? {
        BcfValue::String(s) if s.is_empty() => BcfValue::Missing,
        other => other,
    };
    if !is_valid_id(&id) {
        return Err(malformed(id_at, E_TYPE));
    }
    let alleles = read_alleles(&mut shared, core.n_allele)?;
    let filter_at = shared.offset();
    let filter = read_typed(&mut shared)?;
    if !is_valid_filter(&filter) {
        return Err(malformed(filter_at, E_TYPE));
    }
    let info = read_info(&mut shared, core.n_info)?;
    expect_end(&shared)?;
    let mut zero_width_record_used = 0usize;
    let format = read_format(
        &mut indiv,
        core.n_fmt,
        to_len(core.n_sample),
        &mut zero_width_record_used,
        zero_width_excess,
    )?;
    expect_end(&indiv)?;
    Ok(Record {
        chrom: core.chrom,
        pos: core.pos,
        rlen: core.rlen,
        qual: core.qual,
        id,
        alleles,
        filter,
        info,
        n_sample: core.n_sample,
        format,
    })
}

fn read_alleles(cur: &mut Cursor<'_>, n: usize) -> Result<Vec<BcfValue>, BcfError> {
    let mut out = Vec::new();
    for _ in 0..n {
        let at = cur.offset();
        let allele = read_typed(cur)?;
        if !is_valid_allele(&allele) {
            return Err(malformed(at, E_TYPE));
        }
        out.push(allele);
    }
    Ok(out)
}

fn read_info(cur: &mut Cursor<'_>, n: usize) -> Result<Vec<(i32, BcfValue)>, BcfError> {
    let mut out = Vec::new();
    for _ in 0..n {
        let at = cur.offset();
        let key = key_of(&read_typed(cur)?, at)?;
        out.push((key, read_typed(cur)?));
    }
    Ok(out)
}

fn read_format(
    cur: &mut Cursor<'_>,
    n_fmt: usize,
    n_sample: usize,
    record_used: &mut usize,
    file_excess: &mut usize,
) -> Result<Vec<FormatField>, BcfError> {
    let mut out = Vec::new();
    for _ in 0..n_fmt {
        let at = cur.offset();
        let key = key_of(&read_typed(cur)?, at)?;
        let samples = read_samples(cur, n_sample, record_used, file_excess)?;
        out.push(FormatField { key, samples });
    }
    Ok(out)
}

/// Uncharged per-record allowance of zero-width FORMAT sample slots.
///
/// Every BCF record contributes at least 32 bytes to the decompressed payload
/// (`l_shared`, `l_indiv`, and the 24-byte core), so `64` free slots per record
/// (`~2 KiB` of 32-byte [`BcfValue`] slots per >=32-byte record) scales linearly
/// with payload size (`<= 64x`) just like non-zero-width fields, allowing
/// arbitrarily many records in ordinary files (e.g., 100,000 records x 3 samples)
/// without consuming the file-wide excess pool [`MAX_ZERO_WIDTH_SAMPLES`].
pub const ZERO_WIDTH_FREE_PER_RECORD: usize = 64;

/// File-wide cap on zero-width FORMAT sample slots **beyond**
/// [`ZERO_WIDTH_FREE_PER_RECORD`] per record, enforced symmetrically on read
/// and write.
///
/// Sized at `262_144` excess slots (`~8 MiB` for 32-byte [`BcfValue`] slots),
/// bounding total file-wide zero-width allocation to
/// `ZERO_WIDTH_FREE_PER_RECORD * records + MAX_ZERO_WIDTH_SAMPLES`
/// (`O(payload_len) + ~8 MiB`) while still accommodating multi-record cohorts
/// (e.g., 100 records x 1,000 samples = 93,600 excess slots) and arbitrarily
/// many small-sample records. Both single-record and repeated-record zero-width
/// amplification bombs exceeding the pool are refused with `BIO_ERR_BCF_LIMIT`.
pub const MAX_ZERO_WIDTH_SAMPLES: usize = 262_144;

fn charge_zero_width(
    record_used: &mut usize,
    file_excess: &mut usize,
    n_sample: usize,
) -> Result<(), &'static str> {
    let prev_excess = record_used.saturating_sub(ZERO_WIDTH_FREE_PER_RECORD);
    let next_record = record_used.checked_add(n_sample).ok_or(E_LIMIT)?;
    let next_excess = next_record.saturating_sub(ZERO_WIDTH_FREE_PER_RECORD);
    let delta_excess = next_excess - prev_excess;
    let next_file = file_excess.checked_add(delta_excess).ok_or(E_LIMIT)?;
    if next_file > MAX_ZERO_WIDTH_SAMPLES {
        return Err(E_LIMIT);
    }
    *record_used = next_record;
    *file_excess = next_file;
    Ok(())
}

fn empty_value(ty: u8) -> BcfValue {
    match ty {
        TYPE_INT8 => BcfValue::Int8(Vec::new()),
        TYPE_INT16 => BcfValue::Int16(Vec::new()),
        TYPE_INT32 => BcfValue::Int32(Vec::new()),
        TYPE_FLOAT => BcfValue::Float(Vec::new()),
        TYPE_CHAR => BcfValue::String(String::new()),
        _ => BcfValue::Missing,
    }
}

/// Reads one FORMAT field's shared descriptor and then each sample's vector.
fn read_samples(
    cur: &mut Cursor<'_>,
    n_sample: usize,
    record_used: &mut usize,
    file_excess: &mut usize,
) -> Result<Vec<BcfValue>, BcfError> {
    let (ty, len) = read_descriptor(cur)?;
    let at = cur.offset();
    let per_sample = byte_count(ty, len, 1, at)?;
    let data = cur.take(byte_count(ty, len, n_sample, at)?)?;
    if per_sample == 0 {
        charge_zero_width(record_used, file_excess, n_sample)
            .map_err(|code| malformed(at, code))?;
        return Ok(vec![empty_value(ty); n_sample]);
    }
    data.chunks_exact(per_sample)
        .enumerate()
        .map(|(idx, chunk)| {
            decode(ty, chunk).map_err(|code| malformed(at + idx * per_sample, code))
        })
        .collect()
}

fn u16_count(len: usize) -> Result<u16, BcfError> {
    u16::try_from(len).map_err(|_| unwritable(E_LIMIT))
}

fn u32_len(len: u64) -> Result<u32, BcfError> {
    u32::try_from(len).map_err(|_| unwritable(E_LIMIT))
}

fn i32_len(len: u64) -> Result<i32, BcfError> {
    i32::try_from(len).map_err(|_| unwritable(E_LIMIT))
}

fn write_header(out: &mut Vec<u8>, text: &str) -> Result<(), BcfError> {
    if text.as_bytes().contains(&0) {
        return Err(unwritable(E_HEADER_NUL));
    }
    let l_text = u32_len((text.len() as u64).saturating_add(1))?;
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&[MAJOR, MINOR_WRITTEN]);
    out.extend_from_slice(&l_text.to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    out.push(0);
    Ok(())
}

fn write_record(
    out: &mut Vec<u8>,
    rec: &Record,
    zero_width_excess: &mut usize,
) -> Result<(), BcfError> {
    if rec.chrom < 0 || rec.pos < -1 || rec.rlen < 0 {
        return Err(unwritable(E_RECORD));
    }
    if rec.n_sample > MAX_SAMPLES {
        return Err(unwritable(E_LIMIT));
    }
    if !is_valid_id(&rec.id)
        || !rec.alleles.iter().all(is_valid_allele)
        || !is_valid_filter(&rec.filter)
    {
        return Err(unwritable(E_TYPE));
    }
    let n_info = u16_count(rec.info.len())?;
    let n_allele = u16_count(rec.alleles.len())?;
    let n_fmt = u8::try_from(rec.format.len()).map_err(|_| unwritable(E_LIMIT))?;

    let mut shared = core_bytes(rec, n_info, n_allele, n_fmt);
    write_id(&mut shared, &rec.id)?;
    for allele in &rec.alleles {
        write_typed(&mut shared, allele)?;
    }
    write_typed(&mut shared, &rec.filter)?;
    for (key, value) in &rec.info {
        if *key < 0 {
            return Err(unwritable(E_KEY));
        }
        write_typed(&mut shared, &int_value(*key))?;
        write_typed(&mut shared, value)?;
    }

    let mut indiv = Vec::new();
    let mut zero_width_record_used = 0usize;
    for field in &rec.format {
        write_format_field(
            &mut indiv,
            field,
            rec.n_sample,
            &mut zero_width_record_used,
            zero_width_excess,
        )?;
    }

    out.extend_from_slice(&u32_len(shared.len() as u64)?.to_le_bytes());
    out.extend_from_slice(&u32_len(indiv.len() as u64)?.to_le_bytes());
    out.extend_from_slice(&shared);
    out.extend_from_slice(&indiv);
    Ok(())
}

/// Writes the ID column. A missing ID is the typed string of length 0 (`0x07`),
/// not the type-0 MISSING value (`0x00`), which bcftools 1.19 refuses as an ID.
/// Source: hts-specs `VCFv4.3.tex`, BCF2 shared-section table, ID row.
/// An empty `String("")` is written the same way (`0x07`), so it is indistinguishable
/// from `Missing` on the wire and reads back as `Missing`.
fn write_id(out: &mut Vec<u8>, id: &BcfValue) -> Result<(), BcfError> {
    match id {
        BcfValue::Missing => write_typed(out, &BcfValue::String(String::new())),
        other => write_typed(out, other),
    }
}

fn core_bytes(rec: &Record, n_info: u16, n_allele: u16, n_fmt: u8) -> Vec<u8> {
    let [s0, s1, s2, _] = rec.n_sample.to_le_bytes();
    let mut out = Vec::with_capacity(CORE_LEN);
    out.extend_from_slice(&rec.chrom.to_le_bytes());
    out.extend_from_slice(&rec.pos.to_le_bytes());
    out.extend_from_slice(&rec.rlen.to_le_bytes());
    out.extend_from_slice(&rec.qual.to_le_bytes());
    out.extend_from_slice(&n_info.to_le_bytes());
    out.extend_from_slice(&n_allele.to_le_bytes());
    out.extend_from_slice(&[s0, s1, s2, n_fmt]);
    out
}

/// Writes one FORMAT field: key, then the shared descriptor, then every sample's
/// elements. All samples must share one type and element count.
fn write_format_field(
    out: &mut Vec<u8>,
    field: &FormatField,
    n_sample: u32,
    record_used: &mut usize,
    file_excess: &mut usize,
) -> Result<(), BcfError> {
    if field.key < 0 {
        return Err(unwritable(E_KEY));
    }
    if !usize::try_from(n_sample).is_ok_and(|n| n == field.samples.len()) {
        return Err(unwritable(E_SAMPLES));
    }
    let shape_of_first = field.samples.first().map_or((TYPE_MISSING, 0), shape);
    if field.samples.iter().any(|s| shape(s) != shape_of_first) {
        return Err(unwritable(E_SHAPE));
    }
    if shape_of_first.1 == 0 {
        charge_zero_width(record_used, file_excess, field.samples.len()).map_err(unwritable)?;
    }
    write_typed(out, &int_value(field.key))?;
    write_descriptor(out, shape_of_first.0, shape_of_first.1)?;
    for sample in &field.samples {
        push_elements(out, sample);
    }
    Ok(())
}

/// Encodes a non-negative integer in the narrowest signed BCF integer width
/// (`Int8`, `Int16`, or `Int32`).
fn int_value(n: i32) -> BcfValue {
    match (i8::try_from(n), i16::try_from(n)) {
        (Ok(k), _) if k >= 0 => BcfValue::Int8(vec![k]),
        (_, Ok(k)) if k >= 0 => BcfValue::Int16(vec![k]),
        _ => BcfValue::Int32(vec![n]),
    }
}

/// The `(type, element count)` pair that describes a value.
fn shape(value: &BcfValue) -> (u8, usize) {
    match value {
        BcfValue::Missing => (TYPE_MISSING, 0),
        BcfValue::Int8(v) => (TYPE_INT8, v.len()),
        BcfValue::Int16(v) => (TYPE_INT16, v.len()),
        BcfValue::Int32(v) => (TYPE_INT32, v.len()),
        BcfValue::Float(v) => (TYPE_FLOAT, v.len()),
        BcfValue::String(s) => (TYPE_CHAR, s.len()),
    }
}

fn write_typed(out: &mut Vec<u8>, value: &BcfValue) -> Result<(), BcfError> {
    let (ty, len) = shape(value);
    write_descriptor(out, ty, len)?;
    push_elements(out, value);
    Ok(())
}

fn write_descriptor(out: &mut Vec<u8>, ty: u8, len: usize) -> Result<(), BcfError> {
    if let Ok(nibble) = u8::try_from(len) {
        if nibble < OVERFLOW_NIBBLE {
            out.push(ty | (nibble << 4));
            return Ok(());
        }
    }
    out.push(ty | (OVERFLOW_NIBBLE << 4));
    let n = i32_len(len as u64)?;
    write_typed(out, &int_value(n))
}

fn push_elements(out: &mut Vec<u8>, value: &BcfValue) {
    match value {
        BcfValue::Missing => {}
        BcfValue::Int8(v) => {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        BcfValue::Int16(v) => {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        BcfValue::Int32(v) => {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        BcfValue::Float(v) => {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        BcfValue::String(s) => out.extend_from_slice(s.as_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header_text() -> String {
        "##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n"
            .to_string()
    }

    fn rich_record() -> Record {
        Record {
            chrom: 1,
            pos: 100,
            rlen: 3,
            qual: 42.5,
            id: BcfValue::String("rs1".into()),
            alleles: vec![
                BcfValue::String("ACG".into()),
                BcfValue::String("A".into()),
                BcfValue::String("T".into()),
            ],
            filter: BcfValue::Int8(vec![0]),
            info: vec![
                (3, BcfValue::Int8(vec![INT8_MISSING, 5])),
                (4, BcfValue::Int16(vec![-300, INT16_END_OF_VECTOR])),
                (5, BcfValue::Int32(vec![70_000, INT32_MISSING])),
                (6, BcfValue::Float(vec![0.5, -2.25])),
                (7, BcfValue::String("abc".into())),
                (8, BcfValue::Missing),
                (9, BcfValue::Int8((0..40).collect())),
                (10, BcfValue::String("x".repeat(300))),
                (11, BcfValue::Int8(vec![])),
            ],
            n_sample: 2,
            format: vec![
                FormatField {
                    key: 12,
                    samples: vec![
                        BcfValue::Int16(vec![10, 20, 30]),
                        BcfValue::Int16(vec![INT16_MISSING, 7, INT16_END_OF_VECTOR]),
                    ],
                },
                FormatField {
                    key: 13,
                    samples: vec![BcfValue::Missing, BcfValue::Missing],
                },
                FormatField {
                    key: 14,
                    samples: vec![BcfValue::Float(vec![1.0]), BcfValue::Float(vec![2.0])],
                },
                FormatField {
                    key: 15,
                    samples: vec![
                        BcfValue::Int32((0..20).collect()),
                        BcfValue::Int32(vec![INT32_END_OF_VECTOR; 20]),
                    ],
                },
            ],
        }
    }

    fn plain_record() -> Record {
        Record {
            chrom: 2,
            pos: 5,
            rlen: 1,
            qual: 0.0,
            id: BcfValue::Missing,
            alleles: vec![BcfValue::String("G".into())],
            filter: BcfValue::Missing,
            info: vec![],
            n_sample: 0,
            format: vec![],
        }
    }

    fn code_of<T: fmt::Debug>(result: Result<T, BcfError>) -> &'static str {
        match result.expect_err("expected Err") {
            BcfError::Malformed { code, .. } | BcfError::Unwritable { code } => code,
            BcfError::RecordTooLarge { .. } => "BIO_ERR_RECORD_TOO_LARGE",
            BcfError::Bgzf(_) => "BGZF",
        }
    }

    /// Magic, version, and a header text of `text` bytes, uncompressed.
    fn with_header(major: u8, minor: u8, text: &[u8]) -> Vec<u8> {
        let mut p = MAGIC.to_vec();
        p.extend_from_slice(&[major, minor]);
        p.extend_from_slice(&u32::try_from(text.len()).expect("short").to_le_bytes());
        p.extend_from_slice(text);
        p
    }

    /// Appends one record's length prefixes and sections to `payload`.
    fn with_record(mut payload: Vec<u8>, shared: &[u8], indiv: &[u8]) -> Vec<u8> {
        payload.extend_from_slice(&u32::try_from(shared.len()).expect("short").to_le_bytes());
        payload.extend_from_slice(&u32::try_from(indiv.len()).expect("short").to_le_bytes());
        payload.extend_from_slice(shared);
        payload.extend_from_slice(indiv);
        payload
    }

    /// A 24-byte shared core with the given counts and zeroed fields.
    fn core(n_info: u16, n_allele: u16, n_sample: u32, n_fmt: u8) -> Vec<u8> {
        let mut out = vec![0u8; 16];
        out.extend_from_slice(&n_info.to_le_bytes());
        out.extend_from_slice(&n_allele.to_le_bytes());
        out.extend_from_slice(&n_sample.to_le_bytes()[..3]);
        out.push(n_fmt);
        out
    }

    #[test]
    fn header_only_round_trip() {
        let bcf = Bcf {
            header: header_text(),
            records: vec![],
        };
        let bytes = write_bcf(&bcf).expect("write");
        let payload = bgzf::decompress(&bytes).expect("bgzf");
        assert_eq!(&payload[..5], b"BCF\x02\x02");
        assert_eq!(read_bcf(&bytes).expect("read"), bcf);
    }

    #[test]
    fn multi_record_round_trip_covers_every_typed_variant() {
        let bcf = Bcf {
            header: header_text(),
            records: vec![rich_record(), plain_record()],
        };
        let bytes = write_bcf(&bcf).expect("write");
        let back = read_bcf(&bytes).expect("read");
        assert_eq!(back, bcf);
        assert_eq!(write_bcf(&back).expect("rewrite"), bytes);
    }

    #[test]
    fn sentinels_and_float_bit_patterns_survive_round_trip() {
        let mut rec = plain_record();
        rec.info = vec![
            (1, BcfValue::Int8(vec![INT8_END_OF_VECTOR, INT8_MISSING])),
            (2, BcfValue::Int16(vec![INT16_MISSING])),
            (3, BcfValue::Int32(vec![INT32_END_OF_VECTOR])),
            (
                4,
                BcfValue::Float(vec![
                    f32::from_bits(FLOAT_MISSING_BITS),
                    f32::from_bits(FLOAT_END_OF_VECTOR_BITS),
                ]),
            ),
            (5, BcfValue::Int8(vec![])),
            (6, BcfValue::Missing),
        ];
        rec.qual = f32::from_bits(FLOAT_MISSING_BITS);
        let bcf = Bcf {
            header: header_text(),
            records: vec![rec],
        };
        let bytes = write_bcf(&bcf).expect("write");
        let back = read_bcf(&bytes).expect("read");
        assert_eq!(write_bcf(&back).expect("rewrite"), bytes);
        assert_eq!(back.records[0].qual.to_bits(), FLOAT_MISSING_BITS);
        assert_eq!(back.records[0].info[0].1, bcf.records[0].info[0].1);
        assert_eq!(back.records[0].info[4].1, BcfValue::Int8(vec![]));
        assert_eq!(back.records[0].info[5].1, BcfValue::Missing);
        assert_eq!(
            float_bits(&back.records[0].info[3].1),
            Some(vec![FLOAT_MISSING_BITS, FLOAT_END_OF_VECTOR_BITS])
        );
        assert_eq!(float_bits(&back.records[0].info[5].1), None);
    }

    /// Source: hts-specs `VCFv4.3.tex` (master, fetched 2026-12-11). The BCF2
    /// shared-section table gives ID as "typed string; 0x07 for a missing value".
    /// The type-0 `0x00` is "a MISSING value without an explicit type", which
    /// bcftools 1.19 refuses in the ID column (`Invalid ID type 0 (null)`).
    #[test]
    fn missing_id_is_written_as_typed_empty_string() {
        let bcf = Bcf {
            header: header_text(),
            records: vec![plain_record()],
        };
        let bytes = write_bcf(&bcf).expect("write");
        let payload = bgzf::decompress(&bytes).expect("bgzf");
        let l_text = u32::from_le_bytes([payload[5], payload[6], payload[7], payload[8]]);
        // Record = l_shared, l_indiv, then the 24-byte core; the ID is the next byte.
        let id_at = 9 + l_text as usize + 8 + CORE_LEN;
        // ID 0x07 (typed string, length 0), then REF "G" (0x17 0x47), FILTER MISSING (0x00).
        assert_eq!(&payload[id_at..id_at + 4], &[0x07, 0x17, b'G', 0x00]);
    }

    #[test]
    fn typed_empty_string_id_reads_as_missing_and_rewrites_as_0x07() {
        let mut shared = core(0, 1, 0, 0);
        shared.extend_from_slice(&[0x07, 0x17, b'G', 0x00]);
        let payload = with_record(with_header(2, 2, b"x\0"), &shared, &[]);
        let back = read_bcf(&bgzf::compress(&payload)).expect("read");
        assert_eq!(back.records[0].id, BcfValue::Missing);
        let rewritten = write_bcf(&back).expect("rewrite");
        assert_eq!(bgzf::decompress(&rewritten).expect("bgzf"), payload);
    }

    // Pin, not red-first: documents that an empty-string ID is normalized to Missing.
    #[test]
    fn empty_string_id_normalizes_to_missing_on_roundtrip() {
        let mut rec = plain_record();
        rec.id = BcfValue::String(String::new());
        let bcf = Bcf {
            header: header_text(),
            records: vec![rec],
        };
        let bytes = write_bcf(&bcf).expect("write");
        let back = read_bcf(&bytes).expect("read");
        assert_eq!(back.records[0].id, BcfValue::Missing);
        assert_eq!(write_bcf(&back).expect("rewrite"), bytes);
    }

    fn float_bits(v: &BcfValue) -> Option<Vec<u32>> {
        match v {
            BcfValue::Float(fs) => Some(fs.iter().map(|f| f.to_bits()).collect()),
            _ => None,
        }
    }

    #[test]
    fn overflow_descriptors_encode_and_decode() {
        let cases: [(usize, Vec<u8>); 3] = [
            (15, vec![0xF1, 0x11, 15]),
            (300, vec![0xF1, 0x12, 0x2C, 0x01]),
            (40_000, vec![0xF1, 0x13, 0x40, 0x9C, 0x00, 0x00]),
        ];
        for (len, encoded) in cases {
            let mut out = Vec::new();
            write_descriptor(&mut out, TYPE_INT8, len).expect("descriptor");
            assert_eq!(out, encoded, "len {len}");
            let mut cur = Cursor::new(&encoded, 0);
            assert_eq!(read_descriptor(&mut cur).expect("read"), (TYPE_INT8, len));
            assert!(cur.at_end());
        }
    }

    #[test]
    fn overflow_rejects_non_integer_and_negative_sizes() {
        let mut cur = Cursor::new(&[0xF1, 0x17, 0x41], 0);
        assert_eq!(code_of(read_descriptor(&mut cur)), E_OVERFLOW);
        let mut cur = Cursor::new(&[0xF1, 0x11, 0x80], 0);
        assert_eq!(code_of(read_descriptor(&mut cur)), E_LENGTH);
        let mut cur = Cursor::new(&[0xF1, 0x21, 0x05, 0x00], 0);
        assert_eq!(code_of(read_descriptor(&mut cur)), E_OVERFLOW);
    }

    #[test]
    fn reader_accepts_minor_one() {
        let bytes = bgzf::compress(&with_header(2, 1, b"##x\0"));
        assert_eq!(read_bcf(&bytes).expect("minor 1").header, "##x");
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bad = with_header(2, 2, b"x\0");
        bad[2] = b'G';
        assert_eq!(code_of(read_bcf(&bgzf::compress(&bad))), E_MAGIC);
    }

    #[test]
    fn rejects_unsupported_version() {
        for (major, minor) in [(2, 3), (2, 0), (1, 2), (3, 2)] {
            let bytes = bgzf::compress(&with_header(major, minor, b"x\0"));
            assert_eq!(code_of(read_bcf(&bytes)), E_VERSION, "{major}.{minor}");
        }
    }

    #[test]
    fn rejects_header_without_nul() {
        let bytes = bgzf::compress(&with_header(2, 2, b"abc"));
        assert_eq!(code_of(read_bcf(&bytes)), E_HEADER_NUL);
    }

    #[test]
    fn rejects_header_with_interior_nul() {
        let bytes = bgzf::compress(&with_header(2, 2, b"a\0b\0"));
        assert_eq!(code_of(read_bcf(&bytes)), E_HEADER_NUL);
    }

    #[test]
    fn rejects_non_utf8_header() {
        let bytes = bgzf::compress(&with_header(2, 2, b"\xff\0"));
        assert_eq!(code_of(read_bcf(&bytes)), E_HEADER_UTF8);
    }

    #[test]
    fn rejects_truncated_record() {
        let mut payload = with_header(2, 2, b"x\0");
        payload.extend_from_slice(&100u32.to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(&[0u8; 3]);
        assert_eq!(code_of(read_bcf(&bgzf::compress(&payload))), E_TRUNCATED);
    }

    #[test]
    fn rejects_shared_section_shorter_than_core() {
        let payload = with_record(with_header(2, 2, b"x\0"), &[0u8; 10], &[]);
        assert_eq!(code_of(read_bcf(&bgzf::compress(&payload))), E_TRUNCATED);
    }

    #[test]
    fn rejects_invalid_type_tag() {
        let mut shared = core(0, 0, 0, 0);
        shared.push(0x04);
        let payload = with_record(with_header(2, 2, b"x\0"), &shared, &[]);
        assert_eq!(code_of(read_bcf(&bgzf::compress(&payload))), E_TYPE);
    }

    #[test]
    fn rejects_missing_type_with_elements() {
        let mut shared = core(0, 0, 0, 0);
        shared.push(0x10);
        let payload = with_record(with_header(2, 2, b"x\0"), &shared, &[]);
        assert_eq!(code_of(read_bcf(&bgzf::compress(&payload))), E_TYPE);
    }

    #[test]
    fn rejects_non_integer_info_key() {
        let mut shared = core(1, 0, 0, 0);
        shared.extend_from_slice(&[0x00, 0x00, 0x17, b'A']);
        let payload = with_record(with_header(2, 2, b"x\0"), &shared, &[]);
        assert_eq!(code_of(read_bcf(&bgzf::compress(&payload))), E_KEY);
    }

    #[test]
    fn rejects_trailing_bytes_in_shared_section() {
        let mut shared = core(0, 0, 0, 0);
        shared.extend_from_slice(&[0x00, 0x00, 0x00]);
        let payload = with_record(with_header(2, 2, b"x\0"), &shared, &[]);
        assert_eq!(code_of(read_bcf(&bgzf::compress(&payload))), E_RECORD);
    }

    #[test]
    fn rejects_trailing_bytes_in_individual_section() {
        let shared = core(0, 0, 0, 0)
            .into_iter()
            .chain([0x00, 0x00])
            .collect::<Vec<u8>>();
        let payload = with_record(with_header(2, 2, b"x\0"), &shared, &[0x00]);
        assert_eq!(code_of(read_bcf(&bgzf::compress(&payload))), E_RECORD);
    }

    #[test]
    fn rejects_input_without_bgzf_framing() {
        let raw = with_header(2, 2, b"x\0");
        assert_eq!(code_of(read_bcf(&raw)), "BGZF");
    }

    /// A record whose shared section is 26 bytes (valid core, missing ID and
    /// FILTER) and whose individual section is empty: `l_shared + l_indiv == 26`.
    fn sized_record_payload() -> Vec<u8> {
        let mut shared = core(0, 0, 0, 0);
        shared.extend_from_slice(&[0x00, 0x00]);
        with_record(with_header(2, 2, b"x\0"), &shared, &[])
    }

    #[test]
    fn record_ceiling_boundary_passes_and_one_byte_lower_fails() {
        let bytes = bgzf::compress(&sized_record_payload());
        assert_eq!(
            read_bcf_with_limit(&bytes, 26)
                .expect("at limit")
                .records
                .len(),
            1
        );
        match read_bcf_with_limit(&bytes, 25) {
            Err(BcfError::RecordTooLarge {
                l_shared: 26,
                l_indiv: 0,
                limit: 25,
            }) => {}
            other => panic!("expected RecordTooLarge at limit 25, got {other:?}"),
        }
    }

    #[test]
    fn record_ceiling_error_display_starts_with_code() {
        let err = BcfError::RecordTooLarge {
            l_shared: 26,
            l_indiv: 0,
            limit: 25,
        };
        assert!(err.to_string().starts_with("BIO_ERR_RECORD_TOO_LARGE"));
    }

    /// A BGZF file whose only record is its two length prefixes, with no sections.
    fn length_prefix_bytes(l_shared: u32, l_indiv: u32) -> Vec<u8> {
        let mut payload = with_header(2, 2, b"x\0");
        payload.extend_from_slice(&l_shared.to_le_bytes());
        payload.extend_from_slice(&l_indiv.to_le_bytes());
        bgzf::compress(&payload)
    }

    #[test]
    fn record_ceiling_judges_the_sum_of_both_sections() {
        // Each row has a sum above the limit of 25; (13, 13) and (0, 26) cross it
        // through the sum alone, and (20, 6) is refused on the sum with neither
        // length over the limit.
        for (l_shared, l_indiv) in [(13, 13), (0, 26), (26, 0), (20, 6)] {
            let bytes = length_prefix_bytes(l_shared, l_indiv);
            assert_eq!(
                code_of(read_bcf_with_limit(&bytes, 25)),
                "BIO_ERR_RECORD_TOO_LARGE",
                "({l_shared}, {l_indiv}) at limit 25"
            );
        }
        // A sum exactly at the limit is not refused by the ceiling; the missing
        // sections then fail as truncation.
        for (l_shared, l_indiv) in [(13, 12), (0, 25), (25, 0)] {
            let bytes = length_prefix_bytes(l_shared, l_indiv);
            assert!(
                !matches!(
                    read_bcf_with_limit(&bytes, 25),
                    Err(BcfError::RecordTooLarge { .. })
                ),
                "({l_shared}, {l_indiv}) sums to the limit and must not be refused"
            );
        }
    }

    #[test]
    fn crafted_u32_max_shared_length_is_refused_by_ceiling_not_truncation() {
        // u32::MAX + 2 wraps to 1 in u32, which would pass the ceiling and then
        // truncate; the u64 sum must refuse it under the default and the widest limit.
        let bytes = length_prefix_bytes(u32::MAX, 2);
        assert_eq!(code_of(read_bcf(&bytes)), "BIO_ERR_RECORD_TOO_LARGE");
        assert_eq!(
            code_of(read_bcf_with_limit(&bytes, u32::MAX)),
            "BIO_ERR_RECORD_TOO_LARGE"
        );
    }

    #[test]
    fn writer_rejects_nul_in_header() {
        let bcf = Bcf {
            header: "a\0b".into(),
            records: vec![],
        };
        assert_eq!(code_of(write_bcf(&bcf)), E_HEADER_NUL);
    }

    #[test]
    fn writer_rejects_sample_count_mismatch() {
        let mut rec = plain_record();
        rec.n_sample = 2;
        rec.format = vec![FormatField {
            key: 1,
            samples: vec![BcfValue::Missing],
        }];
        let bcf = Bcf {
            header: header_text(),
            records: vec![rec],
        };
        assert_eq!(code_of(write_bcf(&bcf)), E_SAMPLES);
    }

    #[test]
    fn writer_rejects_mixed_sample_shapes() {
        let mut rec = plain_record();
        rec.n_sample = 2;
        rec.format = vec![FormatField {
            key: 1,
            samples: vec![BcfValue::Int8(vec![1]), BcfValue::Int8(vec![1, 2])],
        }];
        let bcf = Bcf {
            header: header_text(),
            records: vec![rec],
        };
        assert_eq!(code_of(write_bcf(&bcf)), E_SHAPE);
    }

    #[test]
    fn writer_rejects_sample_count_beyond_24_bits() {
        let mut rec = plain_record();
        rec.n_sample = MAX_SAMPLES + 1;
        let bcf = Bcf {
            header: header_text(),
            records: vec![rec],
        };
        assert_eq!(code_of(write_bcf(&bcf)), E_LIMIT);
    }

    #[test]
    fn format_field_with_zero_samples_round_trips() {
        let mut rec = plain_record();
        rec.format = vec![FormatField {
            key: 2,
            samples: vec![],
        }];
        let bcf = Bcf {
            header: header_text(),
            records: vec![rec],
        };
        let bytes = write_bcf(&bcf).expect("write");
        assert_eq!(read_bcf(&bytes).expect("read"), bcf);
    }

    #[test]
    fn write_bcf_matches_spec_layout_bytes() {
        // Hand-derived VCFv4.3 §6 wire-layout vectors (not external bcftools fixtures).
        // Header-only BCF v2.2 with empty header (""):
        // magic "BCF" + major=2 + minor=2 + l_text=1 (u32 LE) + NUL byte = 10 bytes.
        let empty = Bcf::default();
        let expected_empty: [u8; 10] = [b'B', b'C', b'F', 2, 2, 1, 0, 0, 0, 0];
        let encoded_empty = write_bcf(&empty).expect("write empty");
        assert_eq!(
            bgzf::decompress(&encoded_empty).expect("bgzf empty"),
            expected_empty
        );

        // Canonical 1-record BCF v2.2 ("##\0", chrom=0, pos=9, rlen=1, qual=0.0,
        // id=Missing, alleles=["A"], filter=Missing, no INFO, n_sample=0, no FORMAT).
        let one = Bcf {
            header: "##".to_string(),
            records: vec![Record {
                chrom: 0,
                pos: 9,
                rlen: 1,
                qual: 0.0,
                id: BcfValue::Missing,
                alleles: vec![BcfValue::String("A".to_string())],
                filter: BcfValue::Missing,
                info: vec![],
                n_sample: 0,
                format: vec![],
            }],
        };
        let mut expected_one = vec![b'B', b'C', b'F', 2, 2, 3, 0, 0, 0, b'#', b'#', 0];
        // l_shared = 24 (core) + 1 (id=0x07, missing as typed empty string) + 2 (allele=0x17,'A') + 1 (filter=0x00) = 28; l_indiv = 0
        expected_one.extend_from_slice(&28u32.to_le_bytes());
        expected_one.extend_from_slice(&0u32.to_le_bytes());
        expected_one.extend_from_slice(&0i32.to_le_bytes()); // chrom
        expected_one.extend_from_slice(&9i32.to_le_bytes()); // pos
        expected_one.extend_from_slice(&1i32.to_le_bytes()); // rlen
        expected_one.extend_from_slice(&0.0f32.to_le_bytes()); // qual
        expected_one.extend_from_slice(&0u16.to_le_bytes()); // n_info
        expected_one.extend_from_slice(&1u16.to_le_bytes()); // n_allele
        expected_one.extend_from_slice(&0u32.to_le_bytes()); // n_sample (24b) | n_fmt (8b)
        expected_one.extend_from_slice(&[0x07, 0x17, b'A', 0x00]);
        let encoded_one = write_bcf(&one).expect("write one");
        assert_eq!(
            bgzf::decompress(&encoded_one).expect("bgzf one"),
            expected_one
        );
        assert_eq!(read_bcf(&encoded_one).expect("read one"), one);
    }

    #[test]
    fn display_and_source_cover_all_bcf_error_variants() {
        let bgzf_err = bgzf::decompress(b"not-bgzf").expect_err("non-bgzf");
        let e_bgzf = BcfError::from(bgzf_err);
        assert!(e_bgzf.to_string().contains("BGZF"));
        assert!(std::error::Error::source(&e_bgzf).is_some());

        let e_mal = BcfError::Malformed {
            offset: 7,
            code: E_MAGIC,
        };
        assert_eq!(
            e_mal.to_string(),
            "BIO_ERR_BCF_MAGIC: byte offset 7 is not valid BCF"
        );
        assert!(std::error::Error::source(&e_mal).is_none());

        let e_unw = BcfError::Unwritable { code: E_SAMPLES };
        assert_eq!(
            e_unw.to_string(),
            "BIO_ERR_BCF_SAMPLES: value cannot be written as BCF"
        );
        assert!(std::error::Error::source(&e_unw).is_none());
    }

    #[test]
    fn covers_wide_keys_zero_width_sample_cap_and_defensive_decoders() {
        // Int16 (300) and Int32 (40_000) dictionary keys round-trip cleanly.
        let mut rec = plain_record();
        rec.info = vec![
            (300, BcfValue::Int8(vec![7])),
            (40_000, BcfValue::Int8(vec![9])),
        ];
        let bcf = Bcf {
            header: "##".to_string(),
            records: vec![rec],
        };
        let bytes = write_bcf(&bcf).expect("write wide keys");
        assert_eq!(read_bcf(&bytes).expect("read wide keys"), bcf);

        // Multi-element Int8/Int16/Int32 keys are refused with E_KEY.
        assert_eq!(code_of(key_of(&BcfValue::Int8(vec![1, 2]), 0)), E_KEY);
        assert_eq!(code_of(key_of(&BcfValue::Int16(vec![1, 2]), 0)), E_KEY);
        assert_eq!(code_of(key_of(&BcfValue::Int32(vec![1, 2]), 0)), E_KEY);

        // Zero-width FORMAT field refuses n_sample > ZERO_WIDTH_FREE_PER_RECORD + MAX_ZERO_WIDTH_SAMPLES.
        let single_over = ZERO_WIDTH_FREE_PER_RECORD + MAX_ZERO_WIDTH_SAMPLES + 1;
        let shared = core(0, 0, single_over as u32, 1)
            .into_iter()
            .chain([0x00, 0x00]) // id=Missing, filter=Missing
            .collect::<Vec<u8>>();
        // indiv: key=1 (0x11, 0x01), value descriptor=0x00 (Missing, 0 bytes per sample)
        let payload = with_record(with_header(2, 2, b"x\0"), &shared, &[0x11, 0x01, 0x00]);
        assert_eq!(code_of(read_bcf(&bgzf::compress(&payload))), E_LIMIT);

        // Overflows in charge_zero_width (both record and file counters) and byte_count are refused.
        let mut sat_rec = usize::MAX;
        let mut ok_file = 0usize;
        assert_eq!(
            charge_zero_width(&mut sat_rec, &mut ok_file, 1),
            Err(E_LIMIT)
        );
        let mut ok_rec = ZERO_WIDTH_FREE_PER_RECORD;
        let mut sat_file = usize::MAX;
        assert_eq!(
            charge_zero_width(&mut ok_rec, &mut sat_file, 1),
            Err(E_LIMIT)
        );
        assert_eq!(
            code_of(byte_count(TYPE_INT32, usize::MAX, 1, 0)),
            E_TRUNCATED
        );

        // Non-UTF-8 TYPE_CHAR string returns E_STRING, unknown type returns E_TYPE.
        assert_eq!(decode(TYPE_CHAR, &[0xFF]), Err(E_STRING));
        assert_eq!(decode(0x04, &[]), Err(E_TYPE));

        // Pin all 8 VCFv4.3 §6.3.3 sentinel constants to exact literal bit patterns.
        assert_eq!(INT8_MISSING.to_le_bytes(), [0x80]);
        assert_eq!(INT8_END_OF_VECTOR.to_le_bytes(), [0x81]);
        assert_eq!(INT16_MISSING.to_le_bytes(), [0x00, 0x80]);
        assert_eq!(INT16_END_OF_VECTOR.to_le_bytes(), [0x01, 0x80]);
        assert_eq!(INT32_MISSING.to_le_bytes(), [0x00, 0x00, 0x00, 0x80]);
        assert_eq!(INT32_END_OF_VECTOR.to_le_bytes(), [0x01, 0x00, 0x00, 0x80]);
        assert_eq!(FLOAT_MISSING_BITS, 0x7F80_0001);
        assert_eq!(FLOAT_END_OF_VECTOR_BITS, 0x7F80_0002);

        // Cover every zero-width empty_value type variant.
        assert_eq!(empty_value(TYPE_MISSING), BcfValue::Missing);
        assert_eq!(empty_value(TYPE_INT8), BcfValue::Int8(Vec::new()));
        assert_eq!(empty_value(TYPE_INT16), BcfValue::Int16(Vec::new()));
        assert_eq!(empty_value(TYPE_INT32), BcfValue::Int32(Vec::new()));
        assert_eq!(empty_value(TYPE_FLOAT), BcfValue::Float(Vec::new()));
        assert_eq!(empty_value(TYPE_CHAR), BcfValue::String(String::new()));

        // Width-bound helpers reject values above their on-disk widths with E_LIMIT
        // (using u64 inputs so 32-bit targets never overflow usize).
        assert_eq!(code_of(u16_count(usize::from(u16::MAX) + 1)), E_LIMIT);
        assert_eq!(code_of(u32_len(u64::from(u32::MAX) + 1)), E_LIMIT);
        assert_eq!(
            code_of(i32_len(u64::try_from(i32::MAX).unwrap_or(0) + 1)),
            E_LIMIT
        );
    }

    #[test]
    fn zero_width_sample_budget_allows_many_small_records_and_blocks_multi_record_bombs() {
        // 1. Exact single-record ceiling (64 free + 262_144 excess = 262_208) succeeds on write & read.
        let single_max = ZERO_WIDTH_FREE_PER_RECORD + MAX_ZERO_WIDTH_SAMPLES;
        let mut at_cap = plain_record();
        at_cap.n_sample = single_max as u32;
        at_cap.format = vec![FormatField {
            key: 1,
            samples: vec![BcfValue::Missing; single_max],
        }];
        let bcf_at_cap = Bcf {
            header: "##".into(),
            records: vec![at_cap],
        };
        let bytes = write_bcf(&bcf_at_cap).expect("262_208 zero-width samples must write");
        assert_eq!(
            read_bcf(&bytes).expect("262_208 zero-width samples must read"),
            bcf_at_cap
        );

        // 2. Single zero-width field at 262_209 fails symmetrically on write (read tested above).
        let mut over_cap = plain_record();
        over_cap.n_sample = (single_max + 1) as u32;
        over_cap.format = vec![FormatField {
            key: 1,
            samples: vec![BcfValue::Missing; single_max + 1],
        }];
        assert_eq!(
            code_of(write_bcf(&Bcf {
                header: "##".into(),
                records: vec![over_cap],
            })),
            E_LIMIT
        );

        // 3. Ordinary many-record file with <=64 samples per record (5_000 records x 64 = 320_000
        // total zero-width slots > 262_144) charges 0 to the file-wide excess pool and SUCCEEDS.
        let mut small_rec = plain_record();
        small_rec.n_sample = ZERO_WIDTH_FREE_PER_RECORD as u32;
        small_rec.format = vec![FormatField {
            key: 1,
            samples: vec![BcfValue::Missing; ZERO_WIDTH_FREE_PER_RECORD],
        }];
        let many_small = Bcf {
            header: "##".into(),
            records: vec![small_rec; 5_000],
        };
        let many_bytes = write_bcf(&many_small).expect("5000 x 64 small records must write");
        assert_eq!(
            read_bcf(&many_bytes).expect("5000 x 64 small records must read"),
            many_small
        );

        // 4. Multi-record amplification bomb (10 small records each claiming 30_000 zero-width
        // samples => 10 x (30_000 - 64) = 299_360 > 262_144 file-wide excess) FAILS symmetrically
        // on both write and read with E_LIMIT.
        let bomb_samples = 30_000usize;
        let mut bomb_rec = plain_record();
        bomb_rec.n_sample = bomb_samples as u32;
        bomb_rec.format = vec![FormatField {
            key: 1,
            samples: vec![BcfValue::Missing; bomb_samples],
        }];
        assert_eq!(
            code_of(write_bcf(&Bcf {
                header: "##".into(),
                records: vec![bomb_rec; 10],
            })),
            E_LIMIT
        );
        let shared_bomb = core(0, 0, bomb_samples as u32, 1)
            .into_iter()
            .chain([0x00, 0x00])
            .collect::<Vec<u8>>();
        let mut payload_bomb = with_header(2, 2, b"x\0");
        for _ in 0..10 {
            payload_bomb = with_record(payload_bomb, &shared_bomb, &[0x11, 0x01, 0x00]);
        }
        assert_eq!(code_of(read_bcf(&bgzf::compress(&payload_bomb))), E_LIMIT);
    }

    #[test]
    fn format_truncation_utf8_offset_and_float_samples_are_verified() {
        // Header "x\0" (11) + record len prefix (8) + shared (26) = indiv starts at offset 45.
        let mut shared = core(0, 0, 2, 1);
        shared.extend_from_slice(&[0x00, 0x00]); // id=Missing, filter=Missing (26 bytes)

        // 1. Truncated per-sample FORMAT data: key=1 (0x11, 0x01), TYPE_INT16 len=1 (0x12)
        // expects 2 samples * 2 bytes = 4 bytes starting at offset 45+3=48, only 3 bytes given.
        let trunc = with_record(
            with_header(2, 2, b"x\0"),
            &shared,
            &[0x11, 0x01, 0x12, 1, 0, 2],
        );
        assert_eq!(
            read_bcf(&bgzf::compress(&trunc)),
            Err(BcfError::Malformed {
                offset: 11 + 8 + 26 + 3,
                code: E_TRUNCATED,
            })
        );

        // 2. Non-UTF-8 FORMAT string in sample 1 reports the exact payload offset of sample 1:
        // key=1 (2 bytes) + descriptor 0x27 (TYPE_CHAR len=2, 1 byte) + sample 0 "ab" (2 bytes)
        // -> sample 1 invalid bytes [0xFF, 0xFE] start at offset 45 + 3 + 2 = 50.
        let bad_utf8 = with_record(
            with_header(2, 2, b"x\0"),
            &shared,
            &[0x11, 0x01, 0x27, b'a', b'b', 0xFF, 0xFE],
        );
        assert_eq!(
            read_bcf(&bgzf::compress(&bad_utf8)),
            Err(BcfError::Malformed {
                offset: 11 + 8 + 26 + 3 + 2,
                code: E_STRING,
            })
        );

        // 3. Float FORMAT field round-trips finite values and preserves NaN sentinel bit patterns.
        let mut rec = plain_record();
        rec.n_sample = 2;
        rec.format = vec![FormatField {
            key: 5,
            samples: vec![
                BcfValue::Float(vec![1.25, f32::from_bits(FLOAT_MISSING_BITS)]),
                BcfValue::Float(vec![-3.5, f32::from_bits(FLOAT_END_OF_VECTOR_BITS)]),
            ],
        }];
        let encoded = write_bcf(&Bcf {
            header: "##".into(),
            records: vec![rec],
        })
        .expect("write float format");
        let decoded = read_bcf(&encoded).expect("read float format");
        let samples = &decoded.records[0].format[0].samples;
        let float_bits = |v: &BcfValue| -> Vec<u32> {
            match v {
                BcfValue::Float(xs) => xs.iter().map(|x| x.to_bits()).collect(),
                _ => Vec::new(),
            }
        };
        assert!(float_bits(&BcfValue::Missing).is_empty());
        let bits: Vec<Vec<u32>> = samples.iter().map(float_bits).collect();
        assert_eq!(
            bits,
            vec![
                vec![1.25f32.to_bits(), FLOAT_MISSING_BITS],
                vec![(-3.5f32).to_bits(), FLOAT_END_OF_VECTOR_BITS],
            ]
        );
    }

    #[test]
    fn enforces_id_allele_filter_types_and_accepts_trailing_nul_header_padding() {
        // Trailing multi-NUL header padding (htslib C-string padding) is accepted.
        let padded = bgzf::compress(&with_header(2, 2, b"##x\0\0\0"));
        assert_eq!(read_bcf(&padded).expect("padded header").header, "##x");

        // Write-side rejects non-string ID, non-string allele, and float/string FILTER.
        let mut bad_id = plain_record();
        bad_id.id = BcfValue::Int8(vec![1]);
        assert_eq!(
            code_of(write_bcf(&Bcf {
                header: "##".into(),
                records: vec![bad_id]
            })),
            E_TYPE
        );

        let mut bad_allele = plain_record();
        bad_allele.alleles = vec![BcfValue::Int8(vec![1])];
        assert_eq!(
            code_of(write_bcf(&Bcf {
                header: "##".into(),
                records: vec![bad_allele]
            })),
            E_TYPE
        );

        let mut bad_filter_float = plain_record();
        bad_filter_float.filter = BcfValue::Float(vec![1.0]);
        assert_eq!(
            code_of(write_bcf(&Bcf {
                header: "##".into(),
                records: vec![bad_filter_float]
            })),
            E_TYPE
        );

        let mut bad_filter_str = plain_record();
        bad_filter_str.filter = BcfValue::String("PASS".into());
        assert_eq!(
            code_of(write_bcf(&Bcf {
                header: "##".into(),
                records: vec![bad_filter_str]
            })),
            E_TYPE
        );

        // Read-side rejects non-string ID, non-string allele, String FILTER, and Float FILTER
        // with exact decompressed payload offsets (header "x\0" = 11 bytes + 8-byte record prefix = 19).
        let mut r_id = core(0, 0, 0, 0);
        r_id.extend_from_slice(&[0x11, 0x01, 0x00]); // id=Int8([1]) at shared offset 24 -> payload offset 43
        assert_eq!(
            read_bcf(&bgzf::compress(&with_record(
                with_header(2, 2, b"x\0"),
                &r_id,
                &[],
            ))),
            Err(BcfError::Malformed {
                offset: 11 + 8 + 24,
                code: E_TYPE,
            })
        );

        let mut r_allele = core(0, 1, 0, 0);
        r_allele.extend_from_slice(&[0x00, 0x11, 0x01, 0x00]); // id=Missing, allele=Int8([1]), filter=Missing
        assert_eq!(
            read_bcf(&bgzf::compress(&with_record(
                with_header(2, 2, b"x\0"),
                &r_allele,
                &[],
            ))),
            Err(BcfError::Malformed {
                offset: 11 + 8 + 25,
                code: E_TYPE,
            })
        );

        let mut r_filter_str = core(0, 0, 0, 0);
        r_filter_str.extend_from_slice(&[0x00, 0x17, b'P']); // id=Missing, filter=String("P")
        assert_eq!(
            read_bcf(&bgzf::compress(&with_record(
                with_header(2, 2, b"x\0"),
                &r_filter_str,
                &[],
            ))),
            Err(BcfError::Malformed {
                offset: 11 + 8 + 25,
                code: E_TYPE,
            })
        );

        let mut r_filter_float = core(0, 0, 0, 0);
        r_filter_float.extend_from_slice(&[0x00, 0x15, 0, 0, 0x80, 0x3F]); // id=Missing, filter=Float([1.0])
        assert_eq!(
            read_bcf(&bgzf::compress(&with_record(
                with_header(2, 2, b"x\0"),
                &r_filter_float,
                &[],
            ))),
            Err(BcfError::Malformed {
                offset: 11 + 8 + 25,
                code: E_TYPE,
            })
        );

        // Verify exact decompressed payload offset inside the individual (FORMAT) section:
        // header "x\0" (11) + record len prefix (8) + shared (26) = indiv starts at 45;
        // indiv bytes [0x17, b'K'] place invalid String FORMAT key right at offset 45.
        let mut shared_fmt = core(0, 0, 1, 1);
        shared_fmt.extend_from_slice(&[0x00, 0x00]); // id=Missing, filter=Missing (len 26)
        assert_eq!(
            read_bcf(&bgzf::compress(&with_record(
                with_header(2, 2, b"x\0"),
                &shared_fmt,
                &[0x17, b'K', 0x00],
            ))),
            Err(BcfError::Malformed {
                offset: 11 + 8 + 26,
                code: E_KEY,
            })
        );
    }

    #[test]
    fn rejects_negative_keys_and_invalid_core_coords_and_allows_telomeric_pos() {
        // Negative keys rejected on read (all widths) and write (INFO & FORMAT).
        assert_eq!(code_of(key_of(&BcfValue::Int8(vec![-1]), 0)), E_KEY);
        assert_eq!(code_of(key_of(&BcfValue::Int16(vec![-1]), 0)), E_KEY);
        assert_eq!(code_of(key_of(&BcfValue::Int32(vec![-1]), 0)), E_KEY);

        let mut bad_info = plain_record();
        bad_info.info = vec![(-1, BcfValue::Missing)];
        assert_eq!(
            code_of(write_bcf(&Bcf {
                header: "##".into(),
                records: vec![bad_info],
            })),
            E_KEY
        );

        let mut bad_fmt = plain_record();
        bad_fmt.format = vec![FormatField {
            key: -1,
            samples: vec![],
        }];
        assert_eq!(
            code_of(write_bcf(&Bcf {
                header: "##".into(),
                records: vec![bad_fmt],
            })),
            E_KEY
        );

        // Telomeric POS=-1 (VCF 1-based POS=0) round-trips cleanly.
        let mut telo = plain_record();
        telo.pos = -1;
        let telo_bcf = Bcf {
            header: "##".into(),
            records: vec![telo],
        };
        let telo_bytes = write_bcf(&telo_bcf).expect("write telomeric");
        assert_eq!(read_bcf(&telo_bytes).expect("read telomeric"), telo_bcf);

        // Invalid core coordinates (chrom < 0, pos < -1, rlen < 0) rejected on write & read.
        for (chrom, pos, rlen) in [(-1, 0, 1), (0, -2, 1), (0, 0, -1)] {
            let mut bad = plain_record();
            bad.chrom = chrom;
            bad.pos = pos;
            bad.rlen = rlen;
            assert_eq!(
                code_of(write_bcf(&Bcf {
                    header: "##".into(),
                    records: vec![bad],
                })),
                E_RECORD
            );

            let mut shared = Vec::new();
            shared.extend_from_slice(&chrom.to_le_bytes());
            shared.extend_from_slice(&pos.to_le_bytes());
            shared.extend_from_slice(&rlen.to_le_bytes());
            shared.extend_from_slice(&0.0f32.to_le_bytes());
            shared.extend_from_slice(&[0u8; 8]); // n_info=0, n_allele=0, n_sample=0, n_fmt=0
            shared.extend_from_slice(&[0x00, 0x00]); // id=Missing, filter=Missing
            let payload = with_record(with_header(2, 2, b"x\0"), &shared, &[]);
            assert_eq!(code_of(read_bcf(&bgzf::compress(&payload))), E_RECORD);
        }

        // >255 FORMAT fields exceeds u8 n_fmt width -> E_LIMIT.
        let mut many_fmt = plain_record();
        many_fmt.format = (0..256)
            .map(|k| FormatField {
                key: k,
                samples: vec![],
            })
            .collect();
        assert_eq!(
            code_of(write_bcf(&Bcf {
                header: "##".into(),
                records: vec![many_fmt],
            })),
            E_LIMIT
        );
    }

    #[test]
    fn trait_impls_clone_debug_and_eq_are_consistent() {
        let bcf = Bcf {
            header: header_text(),
            records: vec![rich_record()],
        };
        let cloned = bcf.clone();
        assert_eq!(cloned, bcf);
        assert!(format!("{bcf:?}").contains("Bcf"));
        assert!(format!("{:?}", bcf.records[0]).contains("Record"));
        assert!(format!("{:?}", bcf.records[0].format[0]).contains("FormatField"));
        assert!(format!("{:?}", bcf.records[0].id).contains("String"));

        let err = BcfError::Unwritable { code: E_KEY };
        let err_clone = err.clone();
        assert_eq!(err_clone, err);
        assert!(format!("{err:?}").contains("Unwritable"));
    }

    proptest::proptest! {
        #[test]
        fn read_bcf_never_panics_on_arbitrary_bytes(raw in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..256)) {
            let _ = read_bcf(&raw);
            let framed = bgzf::compress(&raw);
            let _ = read_bcf(&framed);
        }

        #[test]
        fn read_bcf_never_panics_on_structured_record_bytes(
            n_info in 0u16..4,
            n_allele in 0u16..4,
            n_sample in 0u32..4,
            n_fmt in 0u8..4,
            shared_tail in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..96),
            indiv_body in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..96),
        ) {
            // Valid BCF\x02\x02 header + plausible l_shared/l_indiv + valid 24-byte core
            // so fuzzing exercises read_record, read_typed, and read_overflow.
            let mut shared = core(n_info, n_allele, n_sample, n_fmt);
            shared.extend_from_slice(&shared_tail);
            let payload = with_record(with_header(2, 2, b"##x\0"), &shared, &indiv_body);
            let _ = read_bcf(&bgzf::compress(&payload));
        }

        #[test]
        fn read_bcf_never_panics_on_structured_format_bytes(
            n_sample in 0u32..8,
            key0 in 0u8..=127,
            tail in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..96),
        ) {
            // Valid shared section (26 bytes) + valid non-negative Int8 key prefix (0x11, key0)
            // for FORMAT field 0 guarantees every iteration passes key_of at offset 47 (header
            // "##x\0" = 13 bytes + 8-byte record prefix + 26-byte shared) and enters read_samples.
            let mut shared = core(0, 0, n_sample, 1);
            shared.extend_from_slice(&[0x00, 0x00]);
            let mut indiv_body = Vec::with_capacity(2 + tail.len());
            indiv_body.extend_from_slice(&[0x11, key0]);
            indiv_body.extend_from_slice(&tail);
            let payload = with_record(with_header(2, 2, b"##x\0"), &shared, &indiv_body);
            let res = read_bcf(&bgzf::compress(&payload));
            // Prove field 0 ALWAYS passed key_of and entered read_samples on both Ok and Err:
            // Ok decoded exactly 1 FORMAT field with key0 and n_sample samples; Malformed
            // errors occurred at or past offset 49 (header 13 + prefix 8 + shared 26 + key 2).
            match res {
                Ok(bcf) => {
                    proptest::prop_assert_eq!(bcf.records.len(), 1);
                    proptest::prop_assert_eq!(bcf.records[0].format.len(), 1);
                    proptest::prop_assert_eq!(bcf.records[0].format[0].key, i32::from(key0));
                    proptest::prop_assert_eq!(bcf.records[0].format[0].samples.len(), n_sample as usize);
                }
                Err(BcfError::Malformed { offset, .. }) => {
                    proptest::prop_assert!(
                        offset >= 49,
                        "expected offset >= 49 inside read_samples, got {offset}"
                    );
                }
                Err(other) => proptest::prop_assert!(false, "unexpected error: {other:?}"),
            }
        }

        #[test]
        fn simple_record_round_trips(
            chrom in 0i32..1000,
            pos in -1i32..1_000_000,
            rlen in 0i32..10_000,
            id in "[a-zA-Z0-9._]{0,20}",
            ref_allele in "[ACGTN]{1,10}",
            alt_allele in "[ACGTN]{1,10}",
            info_key in 0i32..50_000,
            info_val in proptest::collection::vec(proptest::prelude::any::<i16>(), 0..20),
        ) {
            let bcf = Bcf {
                header: "##fileformat=VCFv4.3\n".to_string(),
                records: vec![Record {
                    chrom,
                    pos,
                    rlen,
                    qual: 30.0,
                    id: if id.is_empty() { BcfValue::Missing } else { BcfValue::String(id) },
                    alleles: vec![BcfValue::String(ref_allele), BcfValue::String(alt_allele)],
                    filter: BcfValue::Int8(vec![0]),
                    info: vec![(info_key, BcfValue::Int16(info_val))],
                    n_sample: 0,
                    format: vec![],
                }],
            };
            let encoded = write_bcf(&bcf).expect("encode");
            let decoded = read_bcf(&encoded).expect("decode");
            proptest::prop_assert_eq!(decoded, bcf);
        }
    }
}
