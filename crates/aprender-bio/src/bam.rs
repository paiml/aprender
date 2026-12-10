//! BAM v1 binary read and deterministic write (SAMv1 §4.2) over BGZF (`BIO-BAM-001`).
//!
//! A BAM file is a BGZF stream holding `BAM\1`, the SAM header text, the reference
//! dictionary, and then length-prefixed alignment records. [`read_bam`] decodes every
//! field as stored; [`write_bam`] encodes a [`Bam`] so that reading the output gives
//! the same value back. Nothing is normalised: `bin` is kept as stored, auxiliary data
//! stays as raw bytes (use [`BamRecord::aux_fields`] for typed tags), and a record's
//! quality is `None` exactly when its quality bytes are all `0xFF`, the SAM "absent"
//! marker. The writer refuses any value that would not read back unchanged.
//!
//! Sequence bases are the sixteen codes `=ACMGRSVTWYHKDBN` in upper case. The
//! [`BamReader`] and [`BamWriter`] whole-buffer `Read`/`Write` adapters buffer the
//! whole stream, because [`crate::bgzf`] decodes and encodes whole buffers.
//!
//! SAMv1 §4.2.2 long-CIGAR (`CG:B,I`, >65,535 operations) overflow reassembly is not
//! implemented: [`read_bam`] returns the stored `cigar` and `CG` auxiliary bytes as
//! written, and [`write_bam`] refuses records with more than `u16::MAX` CIGAR ops
//! via [`BamError::TooLarge`].
//!
//! [`parse_aux`] validates auxiliary type codes and SAMv1 §1.5 value syntax for `A`,
//! `H` (uppercase `[0-9A-F]` pairs), and `Z`; two-byte tag-name syntax
//! (`[A-Za-z][A-Za-z0-9]`), duplicate-tag uniqueness, empty reference names,
//! `l_ref == 0`, and raw quality bytes `94..=254` (or `0xFF` mixed with non-`0xFF`
//! scores) are accepted as stored and left to callers.

use std::fmt;
use std::io::{self, Read, Write};

use crate::bgzf::{self, BgzfError};
use crate::sam::CigarKind;

/// `BAM\1`.
const MAGIC: [u8; 4] = *b"BAM\x01";
/// Four-bit sequence codes, indexed by code (SAMv1 §4.2.3).
const SEQ_ALPHABET: &[u8; 16] = b"=ACMGRSVTWYHKDBN";
/// CIGAR operations, indexed by op code 0..=8 (SAMv1 §4.2.1).
const CIGAR_KINDS: [CigarKind; 9] = [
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
/// Longest CIGAR operation length: BAM stores it in 28 bits.
const MAX_CIGAR_LEN: u32 = (1 << 28) - 1;
/// Bytes after `block_size` that every record carries before its variable fields.
const FIXED_RECORD_LEN: u32 = 32;
/// Quality byte that marks a whole quality string as absent.
const QUAL_ABSENT: u8 = 0xFF;
/// Default ceiling on one record's `block_size` (BIO-ALLOC-001: 64 MiB).
pub const DEFAULT_MAX_RECORD_BYTES: u32 = 67_108_864;

/// A refusal or failure while reading or writing BAM.
#[derive(Debug)]
pub enum BamError {
    /// The BGZF layer refused the stream.
    Bgzf(BgzfError),
    /// Reading or writing the underlying stream failed.
    Io(io::Error),
    /// The payload does not start with `BAM\1`.
    BadMagic,
    /// A field needs more bytes than the data holds (also an oversized length).
    Truncated {
        /// The field that ran past the end.
        field: &'static str,
    },
    /// A length does not fit its on-disk width (writer side).
    TooLarge {
        /// The field whose length overflowed.
        field: &'static str,
    },
    /// A NUL-terminated field does not end in NUL.
    MissingNul {
        /// The field lacking its terminator.
        field: &'static str,
    },
    /// A NUL-terminated field holds a NUL before its end.
    EmbeddedNul {
        /// The field containing the stray NUL.
        field: &'static str,
    },
    /// A name is not valid UTF-8.
    InvalidUtf8 {
        /// The field that is not UTF-8.
        field: &'static str,
    },
    /// `block_size` is smaller than the 32 fixed bytes a record needs.
    BadBlockSize {
        /// The declared block size.
        block_size: u32,
    },
    /// A CIGAR op code is outside `0..=8`.
    InvalidCigarOp {
        /// The offending op code.
        op: u32,
    },
    /// A CIGAR operation length needs more than 28 bits (writer side).
    CigarLength {
        /// The offending length.
        len: u32,
    },
    /// A sequence byte is not one of `=ACMGRSVTWYHKDBN` (writer side).
    InvalidBase {
        /// The offending byte.
        byte: u8,
    },
    /// The quality string length differs from the sequence length (writer side).
    QualLength {
        /// Number of bases.
        seq: usize,
        /// Number of quality bytes supplied.
        qual: usize,
    },
    /// Every quality byte is `0xFF`, which reads back as absent (writer side).
    QualAllAbsent,
    /// An auxiliary value has an unknown type code.
    AuxType {
        /// The unknown type code.
        ty: u8,
    },
    /// A `B`-array auxiliary value has an unknown element subtype code.
    AuxSubType {
        /// The unknown B-array subtype code.
        sub: u8,
    },
    /// `refID` or `next_refID` is outside `-1..n_ref`.
    InvalidRefId {
        /// Which reference index field failed.
        field: &'static str,
        /// The out-of-range reference index.
        ref_id: i32,
        /// Number of references in the BAM header.
        n_ref: usize,
    },
    /// `pos` or `next_pos` is below `-1`.
    InvalidPos {
        /// Which position field failed.
        field: &'static str,
        /// The invalid position.
        pos: i32,
    },
    /// Query-consuming CIGAR operations do not sum to `l_seq`.
    CigarSeqMismatch {
        /// Sum of query-consuming CIGAR op lengths (`M`/`I`/`S`/`=`/`X`).
        cigar_len: u64,
        /// Number of sequence bases (`l_seq`).
        seq_len: usize,
    },
    /// Query name is empty (SAMv1 §4.2 requires 1..=254 bytes, `*` when unavailable).
    EmptyReadName,
    /// A SAMv1 §4.2 signed `int32_t` length field is negative.
    NegativeLength {
        /// The field holding the negative length.
        field: &'static str,
        /// The negative value.
        value: i32,
    },
    /// Query name contains a byte outside SAMv1 §1.4 `[!-?A-~]`.
    InvalidReadName {
        /// The offending byte.
        byte: u8,
    },
    /// An auxiliary `A`, `H`, or `Z` value violates SAMv1 §1.5 syntax.
    InvalidAuxValue {
        /// Which auxiliary type failed (`aux A`, `aux H`, or `aux Z`).
        field: &'static str,
    },
    /// Odd-length sequence has a non-zero low pad nibble in its final byte.
    InvalidSeqPad {
        /// The offending final packed byte.
        byte: u8,
    },
    /// A record's `block_size` exceeds the read limit (BIO-ALLOC-001).
    RecordTooLarge {
        /// The declared block size.
        block_size: u32,
        /// The limit in force.
        limit: u32,
    },
}

impl fmt::Display for BamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bgzf(e) => write!(f, "BIO_ERR_BAM_BGZF: {e}"),
            Self::Io(e) => write!(f, "BIO_ERR_BAM_IO: {e}"),
            Self::BadMagic => write!(f, "BIO_ERR_BAM_MAGIC: payload does not start with BAM\\1"),
            Self::Truncated { field } => {
                write!(
                    f,
                    "BIO_ERR_BAM_TRUNCATED: {field} runs past the end of the data"
                )
            }
            Self::TooLarge { field } => {
                write!(
                    f,
                    "BIO_ERR_BAM_TOO_LARGE: {field} does not fit its length field"
                )
            }
            Self::MissingNul { field } => {
                write!(f, "BIO_ERR_BAM_NUL: {field} is not NUL-terminated")
            }
            Self::EmbeddedNul { field } => {
                write!(f, "BIO_ERR_BAM_NUL: {field} contains a NUL before its end")
            }
            Self::InvalidUtf8 { field } => write!(f, "BIO_ERR_BAM_UTF8: {field} is not UTF-8"),
            Self::BadBlockSize { block_size } => write!(
                f,
                "BIO_ERR_BAM_BLOCK_SIZE: block_size {block_size} is below the 32-byte fixed record"
            ),
            Self::InvalidCigarOp { op } => {
                write!(f, "BIO_ERR_BAM_CIGAR_OP: op code {op} is outside 0..=8")
            }
            Self::CigarLength { len } => {
                write!(f, "BIO_ERR_BAM_CIGAR_LEN: length {len} exceeds 28 bits")
            }
            Self::InvalidBase { byte } => {
                write!(
                    f,
                    "BIO_ERR_BAM_BASE: byte {byte:#04x} is not in =ACMGRSVTWYHKDBN"
                )
            }
            Self::QualLength { seq, qual } => {
                write!(
                    f,
                    "BIO_ERR_BAM_QUAL_LEN: {qual} quality bytes for {seq} bases"
                )
            }
            Self::QualAllAbsent => {
                write!(
                    f,
                    "BIO_ERR_BAM_QUAL_ABSENT: an all-0xFF quality reads back as absent"
                )
            }
            Self::AuxType { ty } => {
                write!(
                    f,
                    "BIO_ERR_BAM_AUX_TYPE: unknown auxiliary type {:?}",
                    char::from(*ty)
                )
            }
            Self::AuxSubType { sub } => {
                write!(
                    f,
                    "BIO_ERR_BAM_AUX_SUBTYPE: unknown auxiliary B-array subtype {:?}",
                    char::from(*sub)
                )
            }
            Self::InvalidRefId {
                field,
                ref_id,
                n_ref,
            } => write!(
                f,
                "BIO_ERR_BAM_REF_ID: {field} {ref_id} is outside -1..{n_ref}"
            ),
            Self::InvalidPos { field, pos } => {
                write!(f, "BIO_ERR_BAM_POS: {field} {pos} is below -1")
            }
            Self::CigarSeqMismatch { cigar_len, seq_len } => write!(
                f,
                "BIO_ERR_BAM_CIGAR_SEQ: CIGAR query length {cigar_len} does not match sequence length {seq_len}"
            ),
            Self::EmptyReadName => {
                write!(f, "BIO_ERR_BAM_READ_NAME: read name must not be empty")
            }
            Self::NegativeLength { field, value } => {
                write!(f, "BIO_ERR_BAM_NEG_LEN: {field} length {value} is negative")
            }
            Self::InvalidReadName { byte } => write!(
                f,
                "BIO_ERR_BAM_READ_NAME: byte {byte:#04x} is not allowed in QNAME"
            ),
            Self::InvalidAuxValue { field } => {
                write!(f, "BIO_ERR_BAM_AUX_VALUE: {field} violates SAMv1 §1.5")
            }
            Self::InvalidSeqPad { byte } => write!(
                f,
                "BIO_ERR_BAM_SEQ_PAD: odd sequence has non-zero low pad nibble in {byte:#04x}"
            ),
            Self::RecordTooLarge { block_size, limit } => write!(
                f,
                "BIO_ERR_RECORD_TOO_LARGE: block_size {block_size} exceeds limit {limit}"
            ),
        }
    }
}

impl std::error::Error for BamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bgzf(e) => Some(e),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<BgzfError> for BamError {
    fn from(e: BgzfError) -> Self {
        Self::Bgzf(e)
    }
}

impl From<io::Error> for BamError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// One reference sequence in the BAM dictionary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BamRef {
    /// Reference name, without its terminating NUL.
    pub name: String,
    /// Reference length in bases.
    pub length: u32,
}

/// The BAM header: SAM header text (kept as stored) and the reference dictionary.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BamHeader {
    /// SAM header text, exactly as stored.
    pub text: Vec<u8>,
    /// Reference dictionary, in file order.
    pub references: Vec<BamRef>,
}

/// One CIGAR operation with its length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CigarOp {
    /// The operation kind.
    pub kind: CigarKind,
    /// The operation length (at most 28 bits).
    pub len: u32,
}

/// One alignment record. Field names follow SAMv1 §4.2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BamRecord {
    /// Query name, without its terminating NUL.
    pub read_name: String,
    /// SAM FLAG.
    pub flag: u16,
    /// Reference index, or `-1` when unmapped.
    pub ref_id: i32,
    /// 0-based leftmost position, or `-1` when unmapped.
    pub pos: i32,
    /// Mapping quality.
    pub mapq: u8,
    /// Index bin, kept as stored.
    pub bin: u16,
    /// CIGAR operations, in order.
    pub cigar: Vec<CigarOp>,
    /// Mate reference index, or `-1`.
    pub next_ref_id: i32,
    /// Mate 0-based position, or `-1`.
    pub next_pos: i32,
    /// Observed template length.
    pub tlen: i32,
    /// Bases as ASCII from `=ACMGRSVTWYHKDBN`.
    pub seq: Vec<u8>,
    /// Raw Phred scores, one per base; `None` when absent (all `0xFF` on disk).
    pub qual: Option<Vec<u8>>,
    /// Raw auxiliary bytes, exactly as stored. See [`BamRecord::aux_fields`].
    pub aux: Vec<u8>,
}

impl BamRecord {
    /// Parses this record's auxiliary bytes into typed tags.
    ///
    /// # Errors
    ///
    /// Returns [`BamError::AuxType`] for an unknown type code, [`BamError::InvalidAuxValue`]
    /// for a malformed `A`, `H`, or `Z` value, and [`BamError::Truncated`] or
    /// [`BamError::MissingNul`] for a value that runs past the end.
    pub fn aux_fields(&self) -> Result<Vec<AuxField>, BamError> {
        parse_aux(&self.aux)
    }
}

/// A whole BAM file: header plus alignment records.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Bam {
    /// The header.
    pub header: BamHeader,
    /// Alignment records, in file order.
    pub records: Vec<BamRecord>,
}

/// One typed auxiliary tag.
#[derive(Debug, Clone, PartialEq)]
pub struct AuxField {
    /// Two-character tag.
    pub tag: [u8; 2],
    /// The typed value.
    pub value: AuxValue,
}

/// A typed auxiliary value (SAMv1 §4.2.4).
#[derive(Debug, Clone, PartialEq)]
pub enum AuxValue {
    /// `A`: a printable character.
    Char(u8),
    /// `c`: signed 8-bit integer.
    Int8(i8),
    /// `C`: unsigned 8-bit integer.
    UInt8(u8),
    /// `s`: signed 16-bit integer.
    Int16(i16),
    /// `S`: unsigned 16-bit integer.
    UInt16(u16),
    /// `i`: signed 32-bit integer.
    Int32(i32),
    /// `I`: unsigned 32-bit integer.
    UInt32(u32),
    /// `f`: 32-bit float.
    Float(f32),
    /// `Z`: NUL-terminated string, without the NUL.
    Text(Vec<u8>),
    /// `H`: hex string, without the NUL.
    Hex(Vec<u8>),
    /// `B`: numeric array.
    Array(AuxArray),
}

/// A typed auxiliary numeric array (`B` type).
#[derive(Debug, Clone, PartialEq)]
pub enum AuxArray {
    /// Subtype `c`.
    Int8(Vec<i8>),
    /// Subtype `C`.
    UInt8(Vec<u8>),
    /// Subtype `s`.
    Int16(Vec<i16>),
    /// Subtype `S`.
    UInt16(Vec<u16>),
    /// Subtype `i`.
    Int32(Vec<i32>),
    /// Subtype `I`.
    UInt32(Vec<u32>),
    /// Subtype `f`.
    Float(Vec<f32>),
}

/// Decodes a whole BGZF-framed BAM file into its header and records.
///
/// # Errors
///
/// Returns [`BamError::Bgzf`] for a stream BGZF refuses, and the layout variants
/// for a payload that is not well-formed BAM.
pub fn read_bam(bytes: &[u8]) -> Result<Bam, BamError> {
    read_bam_with_limit(bytes, DEFAULT_MAX_RECORD_BYTES)
}

/// Decodes a BGZF-framed BAM file, refusing any record whose `block_size` exceeds
/// `max_record_bytes` before its bytes are taken.
///
/// # Errors
///
/// Returns [`BamError::RecordTooLarge`] for an oversized record, [`BamError::Bgzf`]
/// for a stream BGZF refuses, and the layout variants for a malformed payload.
pub fn read_bam_with_limit(bytes: &[u8], max_record_bytes: u32) -> Result<Bam, BamError> {
    parse_payload_with_limit(&bgzf::decompress(bytes)?, max_record_bytes)
}

/// Encodes `bam` as a BGZF-framed BAM file, ending with the BGZF EOF block.
///
/// # Errors
///
/// Returns a writer-side [`BamError`] for any value that would not read back unchanged.
pub fn write_bam(bam: &Bam) -> Result<Vec<u8>, BamError> {
    Ok(bgzf::compress(&encode_payload(bam)?))
}

/// Reads a BAM file from any [`Read`]. The stream is read to its end first, because
/// [`bgzf::decompress`] works on whole buffers.
pub struct BamReader<R: Read> {
    inner: R,
}

impl<R: Read> BamReader<R> {
    /// Wraps `inner`.
    #[must_use]
    pub fn new(inner: R) -> Self {
        Self { inner }
    }

    /// Reads and decodes the whole stream.
    ///
    /// # Errors
    ///
    /// Returns [`BamError::Io`] if reading fails, and the decoding errors of [`read_bam`].
    pub fn read_bam(mut self) -> Result<Bam, BamError> {
        let mut bytes = Vec::new();
        self.inner.read_to_end(&mut bytes)?;
        read_bam(&bytes)
    }
}

/// Whole-buffer `Write` adapter that writes one complete BGZF-framed BAM file
/// (with its EOF block) to `W` and consumes itself so one [`BamWriter`] instance
/// can only write once.
pub struct BamWriter<W: Write> {
    inner: W,
}

impl<W: Write> BamWriter<W> {
    /// Wraps `inner`.
    #[must_use]
    pub fn new(inner: W) -> Self {
        Self { inner }
    }

    /// Encodes `bam`, writes it to the stream, and returns the underlying writer.
    ///
    /// Consuming `self` enforces at compile time that one [`BamWriter`] instance
    /// emits a single BAM stream; wrapping the returned `W` in a new [`BamWriter`]
    /// is still possible if a caller intentionally constructs another writer.
    ///
    /// # Errors
    ///
    /// Returns a writer-side [`BamError`] for an unencodable value, or [`BamError::Io`].
    pub fn write_bam(mut self, bam: &Bam) -> Result<W, BamError> {
        let bytes = write_bam(bam)?;
        self.inner.write_all(&bytes)?;
        Ok(self.inner)
    }
}

/// Parses auxiliary bytes (SAMv1 §4.2.4) into typed tags.
///
/// # Errors
///
/// Returns [`BamError::AuxType`] for an unknown type code, [`BamError::InvalidAuxValue`]
/// for a malformed `A`, `H`, or `Z` value, and [`BamError::Truncated`] or
/// [`BamError::MissingNul`] for a value that runs past the end of the data.
pub fn parse_aux(bytes: &[u8]) -> Result<Vec<AuxField>, BamError> {
    let mut cur = Cursor::new(bytes);
    let mut fields = Vec::new();
    while !cur.is_empty() {
        let tag = cur.array::<2>("aux tag")?;
        let ty = cur.read_u8("aux type")?;
        let value = aux_value(&mut cur, ty)?;
        fields.push(AuxField { tag, value });
    }
    Ok(fields)
}

/// A bounds-checked reader over a byte slice. Every read names the field it serves,
/// so a refusal says what ran out.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn rest(&self) -> &'a [u8] {
        self.bytes.get(self.pos..).unwrap_or(&[])
    }

    fn take(&mut self, n: usize, field: &'static str) -> Result<&'a [u8], BamError> {
        let slice = self.rest().get(..n).ok_or(BamError::Truncated { field })?;
        self.pos += n;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self, field: &'static str) -> Result<[u8; N], BamError> {
        let slice = self.take(N, field)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn read_u8(&mut self, field: &'static str) -> Result<u8, BamError> {
        let [byte] = self.array::<1>(field)?;
        Ok(byte)
    }

    fn read_u16(&mut self, field: &'static str) -> Result<u16, BamError> {
        Ok(u16::from_le_bytes(self.array::<2>(field)?))
    }

    fn read_u32(&mut self, field: &'static str) -> Result<u32, BamError> {
        Ok(u32::from_le_bytes(self.array::<4>(field)?))
    }

    fn read_i32(&mut self, field: &'static str) -> Result<i32, BamError> {
        Ok(i32::from_le_bytes(self.array::<4>(field)?))
    }

    /// Reads a SAMv1 §4.2 signed `int32_t` length field, refusing negative values.
    fn read_nonneg_i32(&mut self, field: &'static str) -> Result<u32, BamError> {
        let value = self.read_i32(field)?;
        u32::try_from(value).map_err(|_| BamError::NegativeLength { field, value })
    }

    /// Returns the bytes before the next NUL and consumes the NUL too.
    fn nul_terminated(&mut self, field: &'static str) -> Result<&'a [u8], BamError> {
        let rest = self.rest();
        let end = rest
            .iter()
            .position(|&b| b == 0)
            .ok_or(BamError::MissingNul { field })?;
        self.pos += end + 1;
        Ok(rest.get(..end).unwrap_or(&[]))
    }
}

#[cfg(test)]
fn parse_payload(payload: &[u8]) -> Result<Bam, BamError> {
    parse_payload_with_limit(payload, DEFAULT_MAX_RECORD_BYTES)
}

fn parse_payload_with_limit(payload: &[u8], max_record_bytes: u32) -> Result<Bam, BamError> {
    let mut cur = Cursor::new(payload);
    let header = read_header(&mut cur)?;
    let n_ref = header.references.len();
    let records = read_records(&mut cur, n_ref, max_record_bytes, &mut Vec::new())?;
    Ok(Bam { header, records })
}

/// Parses a decompressed BAM payload and reports where its records lie: record `i`
/// is `payload[bounds[i]..bounds[i + 1]]`, its `block_size` field included.
pub(crate) fn parse_payload_with_bounds(payload: &[u8]) -> Result<(Bam, Vec<usize>), BamError> {
    let mut cur = Cursor::new(payload);
    let header = read_header(&mut cur)?;
    let n_ref = header.references.len();
    let mut bounds = vec![cur.pos];
    let records = read_records(&mut cur, n_ref, DEFAULT_MAX_RECORD_BYTES, &mut bounds)?;
    Ok((Bam { header, records }, bounds))
}

fn read_header(cur: &mut Cursor<'_>) -> Result<BamHeader, BamError> {
    if cur.array::<4>("magic")? != MAGIC {
        return Err(BamError::BadMagic);
    }
    let l_text = to_len(cur.read_nonneg_i32("l_text")?);
    let text = cur.take(l_text, "header text")?.to_vec();
    let n_ref = cur.read_nonneg_i32("n_ref")?;
    let mut references = Vec::new();
    for _ in 0..n_ref {
        references.push(read_reference(cur)?);
    }
    Ok(BamHeader { text, references })
}

fn read_reference(cur: &mut Cursor<'_>) -> Result<BamRef, BamError> {
    let l_name = to_len(cur.read_nonneg_i32("l_name")?);
    let name = parse_nul_terminated(cur.take(l_name, "reference name")?, "reference name")?;
    let length = cur.read_nonneg_i32("l_ref")?;
    Ok(BamRef { name, length })
}

fn read_records(
    cur: &mut Cursor<'_>,
    n_ref: usize,
    max_record_bytes: u32,
    bounds: &mut Vec<usize>,
) -> Result<Vec<BamRecord>, BamError> {
    let mut records = Vec::new();
    while !cur.is_empty() {
        let block_size = cur.read_nonneg_i32("block_size")?;
        if block_size > max_record_bytes {
            return Err(BamError::RecordTooLarge {
                block_size,
                limit: max_record_bytes,
            });
        }
        if block_size < FIXED_RECORD_LEN {
            return Err(BamError::BadBlockSize { block_size });
        }
        let body = cur.take(to_len(block_size), "alignment record")?;
        records.push(parse_record(body, n_ref)?);
        bounds.push(cur.pos);
    }
    Ok(records)
}

fn validate_ref_id(field: &'static str, ref_id: i32, n_ref: usize) -> Result<(), BamError> {
    if ref_id == -1 || usize::try_from(ref_id).is_ok_and(|idx| idx < n_ref) {
        Ok(())
    } else {
        Err(BamError::InvalidRefId {
            field,
            ref_id,
            n_ref,
        })
    }
}

fn validate_pos(field: &'static str, pos: i32) -> Result<(), BamError> {
    if pos >= -1 {
        Ok(())
    } else {
        Err(BamError::InvalidPos { field, pos })
    }
}

/// SAMv1 §1.4 QNAME: 1..=254 printable ASCII bytes excluding `@` (`[!-?A-~]`).
/// Returns the on-disk `l_read_name` (including terminating NUL, in `2..=255`).
fn validate_read_name(name: &str) -> Result<u8, BamError> {
    if name.is_empty() {
        return Err(BamError::EmptyReadName);
    }
    let l_read_name = name
        .len()
        .checked_add(1)
        .and_then(|n| u8::try_from(n).ok())
        .ok_or(BamError::TooLarge { field: "read name" })?;
    if let Some(&byte) = name
        .as_bytes()
        .iter()
        .find(|&&b| !(0x21..=0x7E).contains(&b) || b == b'@')
    {
        return Err(BamError::InvalidReadName { byte });
    }
    Ok(l_read_name)
}

/// SAMv1 §1.4.6: when both CIGAR and SEQ are present, query-consuming ops
/// (`M`/`I`/`S`/`=`/`X`) must sum to `l_seq`. Accumulated in `u64` because even
/// `u16::MAX` ops of `MAX_CIGAR_LEN` (`~1.76e13`) fits far below `u64::MAX` on
/// both 32-bit and 64-bit targets.
fn validate_cigar_seq(cigar: &[CigarOp], seq_len: usize) -> Result<(), BamError> {
    if cigar.is_empty() || seq_len == 0 {
        return Ok(());
    }
    let mut query_len: u64 = 0;
    for op in cigar {
        if matches!(
            op.kind,
            CigarKind::Match
                | CigarKind::Insertion
                | CigarKind::SoftClip
                | CigarKind::SeqMatch
                | CigarKind::SeqMismatch
        ) {
            query_len += u64::from(op.len);
        }
    }
    if u64::try_from(seq_len).ok() == Some(query_len) {
        Ok(())
    } else {
        Err(BamError::CigarSeqMismatch {
            cigar_len: query_len,
            seq_len,
        })
    }
}

/// Decodes one alignment record body (everything after `block_size`).
fn parse_record(body: &[u8], n_ref: usize) -> Result<BamRecord, BamError> {
    let mut cur = Cursor::new(body);
    let ref_id = cur.read_i32("refID")?;
    validate_ref_id("refID", ref_id, n_ref)?;
    let pos = cur.read_i32("pos")?;
    validate_pos("pos", pos)?;
    let l_read_name = usize::from(cur.read_u8("l_read_name")?);
    let mapq = cur.read_u8("mapq")?;
    let bin = cur.read_u16("bin")?;
    let n_cigar = usize::from(cur.read_u16("n_cigar_op")?);
    let flag = cur.read_u16("flag")?;
    let l_seq = to_len(cur.read_nonneg_i32("l_seq")?);
    let next_ref_id = cur.read_i32("next_refID")?;
    validate_ref_id("next_refID", next_ref_id, n_ref)?;
    let next_pos = cur.read_i32("next_pos")?;
    validate_pos("next_pos", next_pos)?;
    let tlen = cur.read_i32("tlen")?;
    if l_read_name == 0 {
        return Err(BamError::EmptyReadName);
    }
    let read_name = parse_nul_terminated(cur.take(l_read_name, "read name")?, "read name")?;
    validate_read_name(&read_name)?;
    let cigar = read_cigar(&mut cur, n_cigar)?;
    validate_cigar_seq(&cigar, l_seq)?;
    let seq = unpack_seq(cur.take(l_seq.div_ceil(2), "sequence")?, l_seq)?;
    let qual_raw = cur.take(l_seq, "quality")?;
    let qual = if qual_raw.iter().all(|&q| q == QUAL_ABSENT) {
        None
    } else {
        Some(qual_raw.to_vec())
    };
    let aux = cur.rest().to_vec();
    let _ = parse_aux(&aux)?;
    Ok(BamRecord {
        read_name,
        flag,
        ref_id,
        pos,
        mapq,
        bin,
        cigar,
        next_ref_id,
        next_pos,
        tlen,
        seq,
        qual,
        aux,
    })
}

fn read_cigar(cur: &mut Cursor<'_>, count: usize) -> Result<Vec<CigarOp>, BamError> {
    let mut ops = Vec::new();
    for _ in 0..count {
        ops.push(cigar_op(cur.read_u32("cigar")?)?);
    }
    Ok(ops)
}

/// Splits a packed CIGAR word into its op (low 4 bits) and length (high 28 bits).
fn cigar_op(word: u32) -> Result<CigarOp, BamError> {
    let code = word & 0xF;
    let kind = CIGAR_KINDS
        .get(code as usize)
        .copied()
        .ok_or(BamError::InvalidCigarOp { op: code })?;
    Ok(CigarOp {
        kind,
        len: word >> 4,
    })
}

fn cigar_word(op: CigarOp) -> Result<u32, BamError> {
    if op.len > MAX_CIGAR_LEN {
        return Err(BamError::CigarLength { len: op.len });
    }
    Ok((op.len << 4) | cigar_code(op.kind))
}

fn cigar_code(kind: CigarKind) -> u32 {
    match kind {
        CigarKind::Match => 0,
        CigarKind::Insertion => 1,
        CigarKind::Deletion => 2,
        CigarKind::Skip => 3,
        CigarKind::SoftClip => 4,
        CigarKind::HardClip => 5,
        CigarKind::Padding => 6,
        CigarKind::SeqMatch => 7,
        CigarKind::SeqMismatch => 8,
    }
}

/// Expands packed 4-bit codes (first base in the high nibble) into `len` ASCII bases,
/// refusing a non-zero trailing low pad nibble when `len` is odd.
fn unpack_seq(packed: &[u8], len: usize) -> Result<Vec<u8>, BamError> {
    if len % 2 == 1 {
        let last = packed.get(len / 2).copied().unwrap_or(0);
        if last & 0x0F != 0 {
            return Err(BamError::InvalidSeqPad { byte: last });
        }
    }
    Ok((0..len)
        .map(|i| {
            let byte = packed.get(i / 2).copied().unwrap_or(0);
            let code = if i % 2 == 0 { byte >> 4 } else { byte & 0x0F };
            SEQ_ALPHABET.get(usize::from(code)).copied().unwrap_or(b'N')
        })
        .collect())
}

/// Packs ASCII bases into 4-bit codes, first base in the high nibble. An odd final
/// base leaves its low nibble zero.
fn pack_seq(seq: &[u8]) -> Result<Vec<u8>, BamError> {
    let mut packed = Vec::with_capacity(seq.len().div_ceil(2));
    for pair in seq.chunks(2) {
        let mut byte = 0u8;
        for (i, &base) in pair.iter().enumerate() {
            let code = base_code(base)?;
            byte |= if i == 0 { code << 4 } else { code };
        }
        packed.push(byte);
    }
    Ok(packed)
}

fn base_code(base: u8) -> Result<u8, BamError> {
    SEQ_ALPHABET
        .iter()
        .position(|&b| b == base)
        .and_then(|i| u8::try_from(i).ok())
        .ok_or(BamError::InvalidBase { byte: base })
}

/// Decodes one auxiliary value whose type code has already been read.
fn aux_value(cur: &mut Cursor<'_>, ty: u8) -> Result<AuxValue, BamError> {
    let value = match ty {
        b'A' => {
            let ch = cur.read_u8("aux A")?;
            if !(0x21..=0x7E).contains(&ch) {
                return Err(BamError::InvalidAuxValue { field: "aux A" });
            }
            AuxValue::Char(ch)
        }
        b'c' => AuxValue::Int8(i8::from_le_bytes(cur.array::<1>("aux c")?)),
        b'C' => AuxValue::UInt8(cur.read_u8("aux C")?),
        b's' => AuxValue::Int16(i16::from_le_bytes(cur.array::<2>("aux s")?)),
        b'S' => AuxValue::UInt16(cur.read_u16("aux S")?),
        b'i' => AuxValue::Int32(cur.read_i32("aux i")?),
        b'I' => AuxValue::UInt32(cur.read_u32("aux I")?),
        b'f' => AuxValue::Float(f32::from_le_bytes(cur.array::<4>("aux f")?)),
        b'Z' => {
            let text = cur.nul_terminated("aux Z")?;
            if !text.iter().all(|b| (0x20..=0x7E).contains(b)) {
                return Err(BamError::InvalidAuxValue { field: "aux Z" });
            }
            AuxValue::Text(text.to_vec())
        }
        b'H' => {
            let hex = cur.nul_terminated("aux H")?;
            if hex.len() % 2 != 0 || !hex.iter().all(|b| matches!(b, b'0'..=b'9' | b'A'..=b'F')) {
                return Err(BamError::InvalidAuxValue { field: "aux H" });
            }
            AuxValue::Hex(hex.to_vec())
        }
        b'B' => AuxValue::Array(aux_array(cur)?),
        other => return Err(BamError::AuxType { ty: other }),
    };
    Ok(value)
}

/// Decodes a `B` array: subtype, element count, then the elements.
fn aux_array(cur: &mut Cursor<'_>) -> Result<AuxArray, BamError> {
    let sub = cur.read_u8("aux B subtype")?;
    let count = to_len(cur.read_u32("aux B count")?);
    let field = "aux B array";
    Ok(match sub {
        b'c' => AuxArray::Int8(elements(cur, count, field, i8::from_le_bytes)?),
        b'C' => AuxArray::UInt8(elements(cur, count, field, u8::from_le_bytes)?),
        b's' => AuxArray::Int16(elements(cur, count, field, i16::from_le_bytes)?),
        b'S' => AuxArray::UInt16(elements(cur, count, field, u16::from_le_bytes)?),
        b'i' => AuxArray::Int32(elements(cur, count, field, i32::from_le_bytes)?),
        b'I' => AuxArray::UInt32(elements(cur, count, field, u32::from_le_bytes)?),
        b'f' => AuxArray::Float(elements(cur, count, field, f32::from_le_bytes)?),
        other => return Err(BamError::AuxSubType { sub: other }),
    })
}

/// Reads `count` little-endian elements of `N` bytes each.
fn elements<T, const N: usize>(
    cur: &mut Cursor<'_>,
    count: usize,
    field: &'static str,
    conv: fn([u8; N]) -> T,
) -> Result<Vec<T>, BamError> {
    let total = count.checked_mul(N).ok_or(BamError::Truncated { field })?;
    let raw = cur.take(total, field)?;
    Ok(raw.as_chunks::<N>().0.iter().copied().map(conv).collect())
}

/// Reads a reference or read name whose stored length includes its NUL.
fn parse_nul_terminated(raw: &[u8], field: &'static str) -> Result<String, BamError> {
    let (&last, body) = raw.split_last().ok_or(BamError::MissingNul { field })?;
    if last != 0 {
        return Err(BamError::MissingNul { field });
    }
    if body.contains(&0) {
        return Err(BamError::EmbeddedNul { field });
    }
    String::from_utf8(body.to_vec()).map_err(|_| BamError::InvalidUtf8 { field })
}

fn encode_payload(bam: &Bam) -> Result<Vec<u8>, BamError> {
    let mut out = MAGIC.to_vec();
    let text = &bam.header.text;
    out.extend_from_slice(&len_i32(text.len(), "header text")?.to_le_bytes());
    out.extend_from_slice(text);
    let references = &bam.header.references;
    out.extend_from_slice(&len_i32(references.len(), "reference dictionary")?.to_le_bytes());
    for reference in references {
        let name = nul_terminated_bytes(&reference.name, "reference name")?;
        out.extend_from_slice(&len_i32(name.len(), "reference name")?.to_le_bytes());
        out.extend_from_slice(&name);
        let l_ref =
            i32::try_from(reference.length).map_err(|_| BamError::TooLarge { field: "l_ref" })?;
        out.extend_from_slice(&l_ref.to_le_bytes());
    }
    let n_ref = references.len();
    for record in &bam.records {
        encode_record(record, n_ref, &mut out)?;
    }
    Ok(out)
}

fn encode_record(rec: &BamRecord, n_ref: usize, out: &mut Vec<u8>) -> Result<(), BamError> {
    let body = encode_body(rec, n_ref)?;
    out.extend_from_slice(&len_i32(body.len(), "alignment record")?.to_le_bytes());
    out.extend_from_slice(&body);
    Ok(())
}

/// Encodes one record body in the SAMv1 §4.2 field order.
fn encode_body(rec: &BamRecord, n_ref: usize) -> Result<Vec<u8>, BamError> {
    validate_ref_id("refID", rec.ref_id, n_ref)?;
    validate_pos("pos", rec.pos)?;
    validate_ref_id("next_refID", rec.next_ref_id, n_ref)?;
    validate_pos("next_pos", rec.next_pos)?;
    let name = nul_terminated_bytes(&rec.read_name, "read name")?;
    let l_read_name = validate_read_name(&rec.read_name)?;
    let n_cigar =
        u16::try_from(rec.cigar.len()).map_err(|_| BamError::TooLarge { field: "cigar" })?;
    let mut cigar_words = Vec::with_capacity(rec.cigar.len());
    for &op in &rec.cigar {
        cigar_words.push(cigar_word(op)?);
    }
    validate_cigar_seq(&rec.cigar, rec.seq.len())?;
    let _ = parse_aux(&rec.aux)?;
    let l_seq = len_i32(rec.seq.len(), "sequence")?;
    let qual = encode_qual(rec)?;
    let mut body = Vec::new();
    body.extend_from_slice(&rec.ref_id.to_le_bytes());
    body.extend_from_slice(&rec.pos.to_le_bytes());
    body.push(l_read_name);
    body.push(rec.mapq);
    body.extend_from_slice(&rec.bin.to_le_bytes());
    body.extend_from_slice(&n_cigar.to_le_bytes());
    body.extend_from_slice(&rec.flag.to_le_bytes());
    body.extend_from_slice(&l_seq.to_le_bytes());
    body.extend_from_slice(&rec.next_ref_id.to_le_bytes());
    body.extend_from_slice(&rec.next_pos.to_le_bytes());
    body.extend_from_slice(&rec.tlen.to_le_bytes());
    body.extend_from_slice(&name);
    for word in cigar_words {
        body.extend_from_slice(&word.to_le_bytes());
    }
    body.extend_from_slice(&pack_seq(&rec.seq)?);
    body.extend_from_slice(&qual);
    body.extend_from_slice(&rec.aux);
    Ok(body)
}

/// Quality bytes for a record. `None` becomes all `0xFF`. A `Some` that would read
/// back as `None` (all `0xFF`, including an empty one) is refused.
fn encode_qual(rec: &BamRecord) -> Result<Vec<u8>, BamError> {
    match &rec.qual {
        None => Ok(vec![QUAL_ABSENT; rec.seq.len()]),
        Some(qual) if qual.len() != rec.seq.len() => Err(BamError::QualLength {
            seq: rec.seq.len(),
            qual: qual.len(),
        }),
        Some(qual) if qual.iter().all(|&q| q == QUAL_ABSENT) => Err(BamError::QualAllAbsent),
        Some(qual) => Ok(qual.clone()),
    }
}

/// Encodes `text` as a NUL-terminated byte string.
fn nul_terminated_bytes(text: &str, field: &'static str) -> Result<Vec<u8>, BamError> {
    if text.contains('\0') {
        return Err(BamError::EmbeddedNul { field });
    }
    let mut bytes = Vec::with_capacity(text.len() + 1);
    bytes.extend_from_slice(text.as_bytes());
    bytes.push(0);
    Ok(bytes)
}

fn len_i32(len: usize, field: &'static str) -> Result<u32, BamError> {
    let signed = i32::try_from(len).map_err(|_| BamError::TooLarge { field })?;
    Ok(signed.cast_unsigned())
}

fn to_len(v: u32) -> usize {
    v as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(kind: CigarKind, len: u32) -> CigarOp {
        CigarOp { kind, len }
    }

    fn record(name: &str, seq: &[u8], qual: Option<Vec<u8>>, cigar: Vec<CigarOp>) -> BamRecord {
        BamRecord {
            read_name: name.to_string(),
            flag: 0,
            ref_id: 0,
            pos: 100,
            mapq: 60,
            bin: 4681,
            cigar,
            next_ref_id: -1,
            next_pos: -1,
            tlen: 0,
            seq: seq.to_vec(),
            qual,
            aux: Vec::new(),
        }
    }

    fn sample_header() -> BamHeader {
        BamHeader {
            text: b"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:248956422\n".to_vec(),
            references: vec![
                BamRef {
                    name: "chr1".into(),
                    length: 248_956_422,
                },
                BamRef {
                    name: "chr2".into(),
                    length: 100,
                },
            ],
        }
    }

    fn one_record_bam() -> Bam {
        Bam {
            header: BamHeader {
                text: vec![],
                references: vec![BamRef {
                    name: "chr1".into(),
                    length: 1000,
                }],
            },
            records: vec![record(
                "r",
                b"A",
                Some(vec![30]),
                vec![op(CigarKind::Match, 1)],
            )],
        }
    }

    fn round_trip(bam: &Bam) -> Bam {
        let bytes = write_bam(bam).expect("writes");
        read_bam(&bytes).expect("reads")
    }

    fn payload_of(bam: &Bam) -> Vec<u8> {
        encode_payload(bam).expect("encodes")
    }

    /// Encoded body of the one-record BAM (the record after its `block_size`).
    fn one_body() -> Vec<u8> {
        encode_body(&one_record_bam().records[0], 1).expect("encodes")
    }

    fn tag(aux: &mut Vec<u8>, name: &[u8; 2], ty: u8, value: &[u8]) {
        aux.extend_from_slice(name);
        aux.push(ty);
        aux.extend_from_slice(value);
    }

    fn aux_bytes() -> Vec<u8> {
        let mut aux = Vec::new();
        tag(&mut aux, b"RG", b'Z', b"grp1\0");
        tag(&mut aux, b"NM", b'C', &[3]);
        tag(&mut aux, b"XF", b'i', &(-5i32).to_le_bytes());
        tag(&mut aux, b"ZB", b'B', &[b'S', 2, 0, 0, 0, 1, 0, 7, 0]);
        aux
    }

    fn all_types_aux() -> Vec<u8> {
        let mut aux = Vec::new();
        tag(&mut aux, b"ca", b'A', b"x");
        tag(&mut aux, b"cb", b'c', &[0xFF]);
        tag(&mut aux, b"cc", b'C', &[200]);
        tag(&mut aux, b"cd", b's', &(-2i16).to_le_bytes());
        tag(&mut aux, b"ce", b'S', &65_535u16.to_le_bytes());
        tag(&mut aux, b"cf", b'i', &i32::MIN.to_le_bytes());
        tag(&mut aux, b"cg", b'I', &7u32.to_le_bytes());
        tag(&mut aux, b"ch", b'f', &1.5f32.to_le_bytes());
        tag(&mut aux, b"ci", b'H', b"1AE3\0");
        tag(&mut aux, b"cj", b'Z', b"hi\0");
        tag(&mut aux, b"ck", b'B', &[b'c', 2, 0, 0, 0, 1, 0xFF]);
        tag(&mut aux, b"cl", b'B', &[b'C', 1, 0, 0, 0, 9]);
        tag(&mut aux, b"cm", b'B', &[b's', 1, 0, 0, 0, 0xFD, 0xFF]);
        tag(&mut aux, b"cn", b'B', &[b'S', 1, 0, 0, 0, 4, 0]);
        tag(
            &mut aux,
            b"co",
            b'B',
            &[b'i', 1, 0, 0, 0, 0xFC, 0xFF, 0xFF, 0xFF],
        );
        tag(&mut aux, b"cp", b'B', &[b'I', 1, 0, 0, 0, 8, 0, 0, 0]);
        tag(&mut aux, b"cq", b'B', &[b'f', 1, 0, 0, 0, 0, 0, 0x80, 0x3E]);
        aux
    }

    #[test]
    fn header_only_bam_round_trips() {
        let bam = Bam {
            header: sample_header(),
            records: vec![],
        };
        let bytes = write_bam(&bam).expect("writes");
        let payload = bgzf::decompress(&bytes).expect("valid BGZF");
        assert_eq!(&payload[..4], b"BAM\x01");
        assert_eq!(round_trip(&bam), bam);
    }

    #[test]
    fn record_size_limit_is_enforced_at_the_boundary() {
        let bam = one_record_bam();
        let bytes = write_bam(&bam).expect("writes");
        let block_size = u32::try_from(one_body().len()).expect("fits u32");
        let back = read_bam_with_limit(&bytes, block_size).expect("boundary passes");
        assert_eq!(back, bam);
        let err = read_bam_with_limit(&bytes, block_size - 1).expect_err("refused");
        assert!(matches!(
            err,
            BamError::RecordTooLarge { block_size: b, limit }
                if b == block_size && limit == block_size - 1
        ));
        assert!(err.to_string().starts_with("BIO_ERR_RECORD_TOO_LARGE"));
        assert!(read_bam_with_limit(&bytes, 0).is_err());
        assert_eq!(read_bam(&bytes).expect("default limit"), bam);
    }

    #[test]
    fn default_limit_refuses_an_oversized_record_before_its_bytes() {
        // Header plus a block_size one byte over the default; no record bytes follow,
        // so any read of the body would fail as Truncated instead.
        let mut payload = payload_of(&Bam {
            header: sample_header(),
            records: vec![],
        });
        let too_big = DEFAULT_MAX_RECORD_BYTES + 1;
        payload.extend_from_slice(&too_big.to_le_bytes());
        let err = read_bam(&bgzf::compress(&payload)).expect_err("default refuses");
        assert!(matches!(
            err,
            BamError::RecordTooLarge { block_size, limit }
                if block_size == too_big && limit == DEFAULT_MAX_RECORD_BYTES
        ));
    }

    #[test]
    fn empty_bam_is_magic_and_zero_counts() {
        assert_eq!(
            payload_of(&Bam::default()),
            [b'B', b'A', b'M', 1, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn multi_record_bam_round_trips_through_bgzf() {
        let all_ops = vec![
            op(CigarKind::Match, 1),
            op(CigarKind::Insertion, 2),
            op(CigarKind::Deletion, 3),
            op(CigarKind::Skip, 4),
            op(CigarKind::SoftClip, 5),
            op(CigarKind::HardClip, 6),
            op(CigarKind::Padding, 7),
            op(CigarKind::SeqMatch, 8),
            op(CigarKind::SeqMismatch, 9),
        ];
        let records = vec![
            record(
                "odd",
                b"ACGTA",
                Some(vec![30, 31, 32, 33, 34]),
                vec![op(CigarKind::Match, 5)],
            ),
            record(
                "even",
                b"ACGT",
                Some(vec![40, 41, 42, 43]),
                vec![op(CigarKind::Match, 4)],
            ),
            record(
                "iupac",
                SEQ_ALPHABET,
                Some((0..16).map(|i| 20 + i).collect()),
                vec![op(CigarKind::Match, 16)],
            ),
            record(
                "cigar",
                b"ACGTACGTACGTACGTACGTACGTA",
                Some((1..=25).collect()),
                all_ops,
            ),
            BamRecord {
                read_name: "unmapped".into(),
                flag: 4,
                ref_id: -1,
                pos: -1,
                mapq: 0,
                bin: 4680,
                cigar: vec![],
                next_ref_id: -1,
                next_pos: -1,
                tlen: 0,
                seq: b"GATTACA".to_vec(),
                qual: None,
                aux: vec![],
            },
            BamRecord {
                aux: aux_bytes(),
                ..record(
                    "aux",
                    b"ACG",
                    Some(vec![10, 11, 12]),
                    vec![op(CigarKind::Match, 3)],
                )
            },
        ];
        let bam = Bam {
            header: sample_header(),
            records,
        };
        assert_eq!(round_trip(&bam), bam);
    }

    #[test]
    fn unmapped_read_keeps_negative_positions_and_absent_quality() {
        let rec = BamRecord {
            read_name: "unmapped".into(),
            flag: 4,
            ref_id: -1,
            pos: -1,
            mapq: 0,
            bin: 4680,
            cigar: vec![],
            next_ref_id: -1,
            next_pos: -1,
            tlen: 0,
            seq: b"GATTACA".to_vec(),
            qual: None,
            aux: vec![],
        };
        let back = round_trip(&Bam {
            header: BamHeader::default(),
            records: vec![rec],
        });
        let got = &back.records[0];
        assert_eq!(got.ref_id, -1);
        assert_eq!(got.pos, -1);
        assert_eq!(got.qual, None);
        assert_eq!(got.seq, b"GATTACA".to_vec());
    }

    #[test]
    fn stream_reader_and_writer_round_trip() {
        let bam = Bam {
            header: sample_header(),
            records: one_record_bam().records,
        };
        let bytes = BamWriter::new(Vec::new()).write_bam(&bam).expect("writes");
        assert_eq!(bytes, write_bam(&bam).expect("writes"));
        let back = BamReader::new(bytes.as_slice()).read_bam().expect("reads");
        assert_eq!(back, bam);
    }

    #[test]
    fn sequence_nibbles_follow_the_spec() {
        assert_eq!(pack_seq(b"=A").expect("packs"), vec![0x01]);
        assert_eq!(pack_seq(b"AC").expect("packs"), vec![0x12]);
        assert_eq!(pack_seq(b"N").expect("packs"), vec![0xF0]);
        assert_eq!(unpack_seq(&[0x12], 2).expect("unpacks"), b"AC".to_vec());
        assert_eq!(
            unpack_seq(&[0x12, 0xF0], 3).expect("unpacks"),
            b"ACN".to_vec()
        );
        assert!(matches!(
            unpack_seq(&[0x12, 0xF1], 3),
            Err(BamError::InvalidSeqPad { byte: 0xF1 })
        ));
        let packed = pack_seq(SEQ_ALPHABET).expect("packs");
        assert_eq!(
            unpack_seq(&packed, 16).expect("unpacks"),
            SEQ_ALPHABET.to_vec()
        );
    }

    #[test]
    fn cigar_codes_match_the_spec_order() {
        for (code, kind) in CIGAR_KINDS.iter().enumerate() {
            let word = cigar_word(op(*kind, 3)).expect("encodes");
            assert_eq!(word, (3 << 4) | code as u32);
            assert_eq!(cigar_op(word).expect("decodes"), op(*kind, 3));
        }
        assert!(matches!(
            cigar_op(9),
            Err(BamError::InvalidCigarOp { op: 9 })
        ));
    }

    #[test]
    fn aux_tags_parse_to_typed_values() {
        let fields = parse_aux(&aux_bytes()).expect("parses");
        assert_eq!(
            fields,
            vec![
                AuxField {
                    tag: *b"RG",
                    value: AuxValue::Text(b"grp1".to_vec()),
                },
                AuxField {
                    tag: *b"NM",
                    value: AuxValue::UInt8(3),
                },
                AuxField {
                    tag: *b"XF",
                    value: AuxValue::Int32(-5),
                },
                AuxField {
                    tag: *b"ZB",
                    value: AuxValue::Array(AuxArray::UInt16(vec![1, 7])),
                },
            ]
        );
    }

    #[test]
    fn every_aux_type_parses_and_round_trips_through_a_record() {
        let fields = parse_aux(&all_types_aux()).expect("parses");
        let values: Vec<AuxValue> = fields.into_iter().map(|f| f.value).collect();
        assert_eq!(
            values,
            vec![
                AuxValue::Char(b'x'),
                AuxValue::Int8(-1),
                AuxValue::UInt8(200),
                AuxValue::Int16(-2),
                AuxValue::UInt16(65_535),
                AuxValue::Int32(i32::MIN),
                AuxValue::UInt32(7),
                AuxValue::Float(1.5),
                AuxValue::Hex(b"1AE3".to_vec()),
                AuxValue::Text(b"hi".to_vec()),
                AuxValue::Array(AuxArray::Int8(vec![1, -1])),
                AuxValue::Array(AuxArray::UInt8(vec![9])),
                AuxValue::Array(AuxArray::Int16(vec![-3])),
                AuxValue::Array(AuxArray::UInt16(vec![4])),
                AuxValue::Array(AuxArray::Int32(vec![-4])),
                AuxValue::Array(AuxArray::UInt32(vec![8])),
                AuxValue::Array(AuxArray::Float(vec![0.25])),
            ]
        );
        let mut rec = record("aux", b"A", Some(vec![1]), vec![op(CigarKind::Match, 1)]);
        rec.aux = all_types_aux();
        let back = round_trip(&Bam {
            header: sample_header(),
            records: vec![rec.clone()],
        });
        assert_eq!(back.records[0], rec);
        assert_eq!(back.records[0].aux_fields().expect("parses").len(), 17);
    }

    #[test]
    fn refuses_unknown_and_truncated_aux_values() {
        assert!(matches!(
            parse_aux(b"XQ?"),
            Err(BamError::AuxType { ty: b'?' })
        ));
        assert!(matches!(
            parse_aux(b"XBBx\x01\0\0\0\x01"),
            Err(BamError::AuxSubType { sub: b'x' })
        ));
        assert!(matches!(
            parse_aux(b"XIi\x01"),
            Err(BamError::Truncated { .. })
        ));
        assert!(matches!(
            parse_aux(b"XZZno-nul"),
            Err(BamError::MissingNul { .. })
        ));
        assert!(matches!(
            parse_aux(b"XBBc\x02\0\0\0\x01"),
            Err(BamError::Truncated { .. })
        ));
        // B-array count large enough to overflow `count.checked_mul(N)` on 64-bit usize,
        // plus u32::MAX through parse_aux.
        assert!(matches!(
            elements::<i32, 4>(
                &mut Cursor::new(&[]),
                usize::MAX / 2,
                "aux B array",
                i32::from_le_bytes
            ),
            Err(BamError::Truncated {
                field: "aux B array"
            })
        ));
        assert!(matches!(
            parse_aux(b"XBBi\xFF\xFF\xFF\xFF"),
            Err(BamError::Truncated {
                field: "aux B array"
            })
        ));
        // Exercise truncated aux tag/type and every scalar & B-array subtype truncation.
        for bad in [
            b"X".as_slice(),
            b"XQ",
            b"XQA",
            b"XQc",
            b"XQC",
            b"XQs\x01",
            b"XQS\x01",
            b"XQi\x01",
            b"XQI\x01",
            b"XQf\x01",
            b"XQH12",
            b"XQB",
            b"XQB\x63\x01",
            b"XQBc\x01\0\0\0",
            b"XQBC\x01\0\0\0",
            b"XQBs\x01\0\0\0\x01",
            b"XQBS\x01\0\0\0\x01",
            b"XQBi\x01\0\0\0\x01",
            b"XQBI\x01\0\0\0\x01",
            b"XQBf\x01\0\0\0\x01",
        ] {
            assert!(
                parse_aux(bad).is_err(),
                "truncated aux {bad:?} must fail closed"
            );
        }
    }

    #[test]
    fn refuses_bad_magic() {
        let mut payload = payload_of(&Bam::default());
        payload[3] = 2;
        assert!(matches!(parse_payload(&payload), Err(BamError::BadMagic)));
    }

    #[test]
    fn refuses_truncated_header() {
        assert!(matches!(
            parse_payload(b"BA"),
            Err(BamError::Truncated { field: "magic" })
        ));
        assert!(matches!(
            parse_payload(b"BAM\x01\x05\0\0\0ab"),
            Err(BamError::Truncated {
                field: "header text"
            })
        ));
        assert!(matches!(
            parse_payload(b"BAM\x01\0\0\0\0\x01\0"),
            Err(BamError::Truncated { field: "n_ref" })
        ));
        // Prefix truncation across every byte of a 2-reference header must fail closed.
        let hdr = payload_of(&Bam {
            header: sample_header(),
            records: vec![],
        });
        for cut in 0..hdr.len() {
            assert!(
                parse_payload(&hdr[..cut]).is_err(),
                "truncated header of len {cut} must fail"
            );
        }
    }

    /// A header with one reference whose raw name bytes are `name`.
    fn ref_dictionary(name: &[u8]) -> Vec<u8> {
        let mut p = MAGIC.to_vec();
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.extend_from_slice(&u32::try_from(name.len()).expect("small").to_le_bytes());
        p.extend_from_slice(name);
        p.extend_from_slice(&10u32.to_le_bytes());
        p
    }

    #[test]
    fn refuses_reference_name_that_is_not_one_nul_terminated_utf8_string() {
        assert!(matches!(
            parse_payload(&ref_dictionary(b"chr")),
            Err(BamError::MissingNul {
                field: "reference name"
            })
        ));
        assert!(matches!(
            parse_payload(&ref_dictionary(b"")),
            Err(BamError::MissingNul { .. })
        ));
        assert!(matches!(
            parse_payload(&ref_dictionary(b"c\0r\0")),
            Err(BamError::EmbeddedNul { .. })
        ));
        assert!(matches!(
            parse_payload(&ref_dictionary(&[0xFF, 0])),
            Err(BamError::InvalidUtf8 { .. })
        ));
        assert!(parse_payload(&ref_dictionary(b"chr\0")).is_ok());
    }

    #[test]
    fn refuses_read_name_without_its_nul() {
        let mut body = one_body();
        // Layout: 32 fixed bytes, then the read name "r\0" (l_read_name = 2).
        body[33] = b'x';
        assert!(matches!(
            parse_record(&body, 1),
            Err(BamError::MissingNul { field: "read name" })
        ));
    }

    #[test]
    fn refuses_invalid_cigar_op_nine_through_a_file() {
        let bam = one_record_bam();
        let hdr_len = payload_of(&Bam {
            header: bam.header.clone(),
            records: vec![],
        })
        .len();
        let mut payload = payload_of(&bam);
        // After header: block_size (4) + fixed (32) + read name "r\0" (2) = hdr_len + 38.
        let cigar_off = hdr_len + 38;
        assert_eq!(payload[cigar_off], 0x10);
        payload[cigar_off] = 0x19;
        assert!(matches!(
            parse_payload(&payload),
            Err(BamError::InvalidCigarOp { op: 9 })
        ));
    }

    #[test]
    fn refuses_bad_block_size() {
        let bam = one_record_bam();
        let hdr_len = payload_of(&Bam {
            header: bam.header.clone(),
            records: vec![],
        })
        .len();
        let mut small = payload_of(&bam);
        small[hdr_len..hdr_len + 4].copy_from_slice(&10u32.to_le_bytes());
        assert!(matches!(
            parse_payload(&small),
            Err(BamError::BadBlockSize { block_size: 10 })
        ));
        let mut huge = payload_of(&bam);
        huge[hdr_len..hdr_len + 4].copy_from_slice(&1_000_000u32.to_le_bytes());
        assert!(matches!(
            parse_payload(&huge),
            Err(BamError::Truncated {
                field: "alignment record"
            })
        ));
    }

    #[test]
    fn refuses_truncated_record() {
        let payload = payload_of(&one_record_bam());
        assert!(matches!(
            parse_payload(&payload[..payload.len() - 1]),
            Err(BamError::Truncated {
                field: "alignment record"
            })
        ));
        assert!(matches!(
            parse_record(&one_body()[..one_body().len() - 1], 1),
            Err(BamError::Truncated { field: "quality" })
        ));
        // Prefix truncation across every byte of the record body must fail closed.
        let body = one_body();
        for cut in 0..body.len() {
            assert!(
                parse_record(&body[..cut], 1).is_err(),
                "truncated record of len {cut} must fail"
            );
        }
    }

    #[test]
    fn refuses_a_stream_that_is_not_bgzf() {
        assert!(matches!(
            read_bam(b"BAM\x01 not bgzf at all"),
            Err(BamError::Bgzf(_))
        ));
        let bytes = write_bam(&one_record_bam()).expect("writes");
        let cut = &bytes[..bytes.len() - bgzf::EOF_BLOCK.len()];
        assert!(matches!(read_bam(cut), Err(BamError::Bgzf(_))));
    }

    #[test]
    fn writer_refuses_values_that_would_not_read_back_exactly() {
        assert!(matches!(
            encode_body(
                &record("r", b"x", Some(vec![30]), vec![op(CigarKind::Match, 1)]),
                1
            ),
            Err(BamError::InvalidBase { byte: b'x' })
        ));
        assert!(matches!(
            encode_body(&record("r", b"AC", Some(vec![30]), vec![]), 1),
            Err(BamError::QualLength { seq: 2, qual: 1 })
        ));
        // QualLength through write_bam on a non-empty sequence.
        let mut bad_qual_len = one_record_bam();
        bad_qual_len.records[0].seq = b"ACGT".to_vec();
        bad_qual_len.records[0].cigar = vec![op(CigarKind::Match, 4)];
        bad_qual_len.records[0].qual = Some(vec![30, 31]);
        assert!(matches!(
            write_bam(&bad_qual_len),
            Err(BamError::QualLength { seq: 4, qual: 2 })
        ));
        assert!(matches!(
            encode_body(&record("r", b"A", Some(vec![0xFF]), vec![]), 1),
            Err(BamError::QualAllAbsent)
        ));
        // Some(vec![]) on an empty sequence would read back as None and must be refused.
        let mut empty_some_qual = one_record_bam();
        empty_some_qual.records[0].seq = vec![];
        empty_some_qual.records[0].cigar = vec![];
        empty_some_qual.records[0].qual = Some(vec![]);
        assert!(matches!(
            write_bam(&empty_some_qual),
            Err(BamError::QualAllAbsent)
        ));
        assert!(matches!(
            encode_body(
                &record(
                    "r",
                    b"",
                    None,
                    vec![op(CigarKind::Match, MAX_CIGAR_LEN + 1)]
                ),
                1
            ),
            Err(BamError::CigarLength { .. })
        ));
        assert!(matches!(
            encode_body(&record("a\0b", b"A", None, vec![]), 1),
            Err(BamError::EmbeddedNul { field: "read name" })
        ));
        assert!(matches!(
            encode_body(&record(&"x".repeat(255), b"A", None, vec![]), 1),
            Err(BamError::TooLarge { field: "read name" })
        ));
        // n_cigar_op > u16::MAX (65_536 non-query-consuming HardClip ops) returns TooLarge.
        assert!(matches!(
            encode_body(
                &record("r", b"", None, vec![op(CigarKind::HardClip, 1); 65_536]),
                1
            ),
            Err(BamError::TooLarge { field: "cigar" })
        ));
        // len_i32 overflow (> i32::MAX) directly and l_ref > i32::MAX through write_bam.
        assert!(matches!(
            len_i32((i32::MAX as usize) + 1, "header text"),
            Err(BamError::TooLarge {
                field: "header text"
            })
        ));
        let bad_ref_len = Bam {
            header: BamHeader {
                text: vec![],
                references: vec![BamRef {
                    name: "chr1".into(),
                    length: (i32::MAX as u32) + 1,
                }],
            },
            records: vec![],
        };
        assert!(matches!(
            write_bam(&bad_ref_len),
            Err(BamError::TooLarge { field: "l_ref" })
        ));
        let bad_ref = Bam {
            header: BamHeader {
                text: vec![],
                references: vec![BamRef {
                    name: "a\0".into(),
                    length: 1,
                }],
            },
            records: vec![],
        };
        assert!(matches!(
            write_bam(&bad_ref),
            Err(BamError::EmbeddedNul {
                field: "reference name"
            })
        ));
    }

    #[test]
    fn enforces_strict_samv1_invariants_on_read_and_write() {
        // 1. Out-of-range ref_id and next_ref_id refused on write and read.
        let mut bad_ref_id = one_record_bam();
        bad_ref_id.records[0].ref_id = 1; // n_ref == 1, valid range is -1..1
        assert!(matches!(
            write_bam(&bad_ref_id),
            Err(BamError::InvalidRefId {
                field: "refID",
                ref_id: 1,
                n_ref: 1
            })
        ));
        let mut neg_ref_id = one_record_bam();
        neg_ref_id.records[0].next_ref_id = -2;
        assert!(matches!(
            write_bam(&neg_ref_id),
            Err(BamError::InvalidRefId {
                field: "next_refID",
                ref_id: -2,
                n_ref: 1
            })
        ));
        let mut raw_body = one_body();
        raw_body[0..4].copy_from_slice(&5i32.to_le_bytes());
        assert!(matches!(
            parse_record(&raw_body, 1),
            Err(BamError::InvalidRefId {
                field: "refID",
                ref_id: 5,
                n_ref: 1
            })
        ));
        let mut raw_body_next = one_body();
        raw_body_next[20..24].copy_from_slice(&(-2i32).to_le_bytes());
        assert!(matches!(
            parse_record(&raw_body_next, 1),
            Err(BamError::InvalidRefId {
                field: "next_refID",
                ref_id: -2,
                n_ref: 1
            })
        ));

        // 2. pos < -1 and next_pos < -1 refused on write and read.
        let mut bad_pos = one_record_bam();
        bad_pos.records[0].pos = -2;
        assert!(matches!(
            write_bam(&bad_pos),
            Err(BamError::InvalidPos {
                field: "pos",
                pos: -2
            })
        ));
        let mut bad_next_pos = one_record_bam();
        bad_next_pos.records[0].next_pos = -5;
        assert!(matches!(
            write_bam(&bad_next_pos),
            Err(BamError::InvalidPos {
                field: "next_pos",
                pos: -5
            })
        ));
        let mut raw_bad_pos = one_body();
        raw_bad_pos[4..8].copy_from_slice(&(-2i32).to_le_bytes());
        assert!(matches!(
            parse_record(&raw_bad_pos, 1),
            Err(BamError::InvalidPos {
                field: "pos",
                pos: -2
            })
        ));
        let mut raw_bad_next_pos = one_body();
        raw_bad_next_pos[24..28].copy_from_slice(&(-3i32).to_le_bytes());
        assert!(matches!(
            parse_record(&raw_bad_next_pos, 1),
            Err(BamError::InvalidPos {
                field: "next_pos",
                pos: -3
            })
        ));

        // 3. CIGAR query-consuming sum mismatch refused on write and read.
        let mut bad_cigar = one_record_bam();
        bad_cigar.records[0].cigar = vec![op(CigarKind::Match, 5)];
        assert!(matches!(
            write_bam(&bad_cigar),
            Err(BamError::CigarSeqMismatch {
                cigar_len: 5,
                seq_len: 1
            })
        ));
        let mut raw_bad_cigar = one_body();
        // CIGAR starts at offset 32 + 2 ("r\0") = 34; change 1M (0x10) to 5M (0x50).
        raw_bad_cigar[34..38].copy_from_slice(&(5u32 << 4).to_le_bytes());
        assert!(matches!(
            parse_record(&raw_bad_cigar, 1),
            Err(BamError::CigarSeqMismatch {
                cigar_len: 5,
                seq_len: 1
            })
        ));

        // 4. Empty or invalid-character read_name refused on write and read.
        let mut empty_name = one_record_bam();
        empty_name.records[0].read_name = String::new();
        assert!(matches!(
            write_bam(&empty_name),
            Err(BamError::EmptyReadName)
        ));
        let mut raw_empty_name = one_body();
        // Replace l_read_name=2 ("r\0") with l_read_name=1 ("\0") and drop the 'r' byte.
        raw_empty_name[8] = 1;
        raw_empty_name.remove(32);
        assert!(matches!(
            parse_record(&raw_empty_name, 1),
            Err(BamError::EmptyReadName)
        ));
        // l_read_name=0 also returns EmptyReadName.
        let mut raw_zero_name = one_body();
        raw_zero_name[8] = 0;
        assert!(matches!(
            parse_record(&raw_zero_name, 1),
            Err(BamError::EmptyReadName)
        ));
        for bad_ch in [b' ', b'@', 0x01] {
            let mut bad_qname = one_record_bam();
            bad_qname.records[0].read_name = format!("r{}", char::from(bad_ch));
            assert!(matches!(
                write_bam(&bad_qname),
                Err(BamError::InvalidReadName { byte }) if byte == bad_ch
            ));
            let mut raw_bad_qname = one_body();
            raw_bad_qname[32] = bad_ch;
            assert!(matches!(
                parse_record(&raw_bad_qname, 1),
                Err(BamError::InvalidReadName { byte }) if byte == bad_ch
            ));
        }

        // 5. Malformed aux (incl. non-printable A and odd/non-hex H) refused on BOTH write and read.
        let mut bad_aux = one_record_bam();
        bad_aux.records[0].aux = b"XQ?".to_vec();
        assert!(matches!(
            write_bam(&bad_aux),
            Err(BamError::AuxType { ty: b'?' })
        ));
        bad_aux.records[0].aux = b"XZZno-nul".to_vec();
        assert!(matches!(
            write_bam(&bad_aux),
            Err(BamError::MissingNul { field: "aux Z" })
        ));
        bad_aux.records[0].aux = b"XAA ".to_vec();
        assert!(matches!(
            write_bam(&bad_aux),
            Err(BamError::InvalidAuxValue { field: "aux A" })
        ));
        bad_aux.records[0].aux = b"XHH1AE\0".to_vec();
        assert!(matches!(
            write_bam(&bad_aux),
            Err(BamError::InvalidAuxValue { field: "aux H" })
        ));
        bad_aux.records[0].aux = b"XHH1AG3\0".to_vec();
        assert!(matches!(
            write_bam(&bad_aux),
            Err(BamError::InvalidAuxValue { field: "aux H" })
        ));
        // SAMv1 §1.5 requires uppercase [0-9A-F] for H; lowercase hex is refused on read and write.
        bad_aux.records[0].aux = b"XHH1a\0".to_vec();
        assert!(matches!(
            write_bam(&bad_aux),
            Err(BamError::InvalidAuxValue { field: "aux H" })
        ));
        let mut raw_lower_h = one_body();
        raw_lower_h.extend_from_slice(b"XHH1a\0");
        assert!(matches!(
            parse_record(&raw_lower_h, 1),
            Err(BamError::InvalidAuxValue { field: "aux H" })
        ));
        // Invalid Z (tab, newline, non-ASCII) refused on BOTH write and read.
        for bad_z in [
            b"XZZa\tb\0".as_slice(),
            b"XZZa\nb\0".as_slice(),
            b"XZZa\x80b\0".as_slice(),
        ] {
            bad_aux.records[0].aux = bad_z.to_vec();
            assert!(matches!(
                write_bam(&bad_aux),
                Err(BamError::InvalidAuxValue { field: "aux Z" })
            ));
            let mut raw_bad_z = one_body();
            raw_bad_z.extend_from_slice(bad_z);
            assert!(matches!(
                parse_record(&raw_bad_z, 1),
                Err(BamError::InvalidAuxValue { field: "aux Z" })
            ));
        }
        // BamWriter also propagates write_bam validation errors.
        assert!(matches!(
            BamWriter::new(Vec::new()).write_bam(&bad_aux),
            Err(BamError::InvalidAuxValue { field: "aux Z" })
        ));
        // Odd sequence with non-zero trailing pad nibble is refused on read.
        let mut raw_bad_pad = one_body();
        // one_body: 32 fixed + 2 ("r\0") + 4 (1 CIGAR) = offset 38 is packed seq byte for "A" (0x10).
        raw_bad_pad[38] = 0x11;
        assert!(matches!(
            parse_record(&raw_bad_pad, 1),
            Err(BamError::InvalidSeqPad { byte: 0x11 })
        ));
        let mut raw_bad_aux = one_body();
        raw_bad_aux.extend_from_slice(b"XIi\x01");
        assert!(matches!(
            parse_record(&raw_bad_aux, 1),
            Err(BamError::Truncated { field: "aux i" })
        ));
        let mut raw_bad_a = one_body();
        raw_bad_a.extend_from_slice(b"XAA\x01");
        assert!(matches!(
            parse_record(&raw_bad_a, 1),
            Err(BamError::InvalidAuxValue { field: "aux A" })
        ));
        let mut raw_bad_h = one_body();
        raw_bad_h.extend_from_slice(b"XHHZZ\0");
        assert!(matches!(
            parse_record(&raw_bad_h, 1),
            Err(BamError::InvalidAuxValue { field: "aux H" })
        ));

        // 6. Negative int32_t lengths (l_text, n_ref, l_name, l_ref, block_size, l_seq) refused.
        let neg_l_text = [b'B', b'A', b'M', 1, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0];
        assert!(matches!(
            parse_payload(&neg_l_text),
            Err(BamError::NegativeLength {
                field: "l_text",
                value: -1
            })
        ));
        let neg_n_ref = [b'B', b'A', b'M', 1, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF];
        assert!(matches!(
            parse_payload(&neg_n_ref),
            Err(BamError::NegativeLength {
                field: "n_ref",
                value: -1
            })
        ));
        let mut neg_l_name = MAGIC.to_vec();
        neg_l_name.extend_from_slice(&0i32.to_le_bytes());
        neg_l_name.extend_from_slice(&1i32.to_le_bytes());
        neg_l_name.extend_from_slice(&(-1i32).to_le_bytes());
        assert!(matches!(
            parse_payload(&neg_l_name),
            Err(BamError::NegativeLength {
                field: "l_name",
                value: -1
            })
        ));
        let mut neg_l_ref = ref_dictionary(b"chr1\0");
        let len_off = neg_l_ref.len() - 4;
        neg_l_ref[len_off..].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(matches!(
            parse_payload(&neg_l_ref),
            Err(BamError::NegativeLength {
                field: "l_ref",
                value: -1
            })
        ));
        let mut neg_block_size = payload_of(&Bam::default());
        neg_block_size.extend_from_slice(&(-1i32).to_le_bytes());
        assert!(matches!(
            parse_payload(&neg_block_size),
            Err(BamError::NegativeLength {
                field: "block_size",
                value: -1
            })
        ));
        let mut raw_neg_l_seq = one_body();
        raw_neg_l_seq[16..20].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(matches!(
            parse_record(&raw_neg_l_seq, 1),
            Err(BamError::NegativeLength {
                field: "l_seq",
                value: -1
            })
        ));
    }

    #[test]
    fn write_bam_matches_canonical_golden_bytes() {
        // Empty BAM payload: `BAM\x01` + l_text(0i32) + n_ref(0i32) = 12 bytes, BGZF-wrapped.
        let expected_empty_raw: [u8; 12] = [b'B', b'A', b'M', 1, 0, 0, 0, 0, 0, 0, 0, 0];
        let written_empty = write_bam(&Bam::default()).expect("writes empty BAM");
        assert_eq!(written_empty, bgzf::compress(&expected_empty_raw));
        assert_eq!(
            bgzf::decompress(&written_empty).expect("valid bgzf"),
            expected_empty_raw
        );

        // Full 3-ref + 1-record canonical SAMv1 §4.2 golden vector with a distinct
        // non-zero value in EVERY fixed header & record field (catches field-swap bugs).
        let bam = Bam {
            header: BamHeader {
                text: b"@HD\tVN:1.6\n".to_vec(),
                references: vec![
                    BamRef {
                        name: "chr1".into(),
                        length: 1000,
                    },
                    BamRef {
                        name: "chr2".into(),
                        length: 2000,
                    },
                    BamRef {
                        name: "chr3".into(),
                        length: 3000,
                    },
                ],
            },
            records: vec![BamRecord {
                read_name: "r1".into(),
                flag: 99,
                ref_id: 1,
                pos: 100,
                mapq: 42,
                bin: 4681,
                cigar: vec![op(CigarKind::Match, 2), op(CigarKind::Insertion, 2)],
                next_ref_id: 2,
                next_pos: 250,
                tlen: 180,
                seq: b"ACGT".to_vec(),
                qual: Some(vec![30, 31, 32, 33]),
                aux: b"NMC\x01".to_vec(),
            }],
        };
        let mut expected_raw = Vec::new();
        expected_raw.extend_from_slice(b"BAM\x01");
        expected_raw.extend_from_slice(&11i32.to_le_bytes()); // l_text
        expected_raw.extend_from_slice(b"@HD\tVN:1.6\n");
        expected_raw.extend_from_slice(&3i32.to_le_bytes()); // n_ref
        expected_raw.extend_from_slice(&5i32.to_le_bytes()); // l_name("chr1\0")
        expected_raw.extend_from_slice(b"chr1\0");
        expected_raw.extend_from_slice(&1000i32.to_le_bytes()); // l_ref
        expected_raw.extend_from_slice(&5i32.to_le_bytes()); // l_name("chr2\0")
        expected_raw.extend_from_slice(b"chr2\0");
        expected_raw.extend_from_slice(&2000i32.to_le_bytes()); // l_ref
        expected_raw.extend_from_slice(&5i32.to_le_bytes()); // l_name("chr3\0")
        expected_raw.extend_from_slice(b"chr3\0");
        expected_raw.extend_from_slice(&3000i32.to_le_bytes()); // l_ref
                                                                // Record body: 32 fixed + 3 ("r1\0") + 8 (2 CIGAR) + 2 (seq "ACGT") + 4 (qual) + 4 (aux) = 53
        expected_raw.extend_from_slice(&53i32.to_le_bytes()); // block_size
        expected_raw.extend_from_slice(&1i32.to_le_bytes()); // refID = 1 (non-zero)
        expected_raw.extend_from_slice(&100i32.to_le_bytes()); // pos = 100
        expected_raw.push(3); // l_read_name = 3
        expected_raw.push(42); // mapq = 42
        expected_raw.extend_from_slice(&4681u16.to_le_bytes()); // bin = 4681
        expected_raw.extend_from_slice(&2u16.to_le_bytes()); // n_cigar_op = 2
        expected_raw.extend_from_slice(&99u16.to_le_bytes()); // flag = 99
        expected_raw.extend_from_slice(&4i32.to_le_bytes()); // l_seq = 4
        expected_raw.extend_from_slice(&2i32.to_le_bytes()); // next_refID = 2 (non-zero, distinct)
        expected_raw.extend_from_slice(&250i32.to_le_bytes()); // next_pos = 250
        expected_raw.extend_from_slice(&180i32.to_le_bytes()); // tlen = 180
        expected_raw.extend_from_slice(b"r1\0"); // read_name
        expected_raw.extend_from_slice(&(2u32 << 4).to_le_bytes()); // 2M
        expected_raw.extend_from_slice(&((2u32 << 4) | 1).to_le_bytes()); // 2I
        expected_raw.extend_from_slice(&[0x12, 0x48]); // A=1,C=2 -> 0x12; G=4,T=8 -> 0x48
        expected_raw.extend_from_slice(&[30, 31, 32, 33]); // qual
        expected_raw.extend_from_slice(b"NMC\x01"); // aux NM:C:1
        let written = write_bam(&bam).expect("writes full golden BAM");
        assert_eq!(written, bgzf::compress(&expected_raw));
        assert_eq!(read_bam(&written).expect("reads full golden BAM"), bam);
    }

    #[test]
    fn display_covers_every_bam_error_variant_and_io_from() {
        let io_err: BamError = io::Error::new(io::ErrorKind::UnexpectedEof, "eof").into();
        let bgzf_err: BamError = BgzfError {
            offset: 4,
            rule: "BGZF_MAGIC",
        }
        .into();
        let cases: Vec<(BamError, &str)> = vec![
            (bgzf_err, "BIO_ERR_BAM_BGZF"),
            (io_err, "BIO_ERR_BAM_IO"),
            (BamError::BadMagic, "BIO_ERR_BAM_MAGIC"),
            (
                BamError::Truncated { field: "header" },
                "BIO_ERR_BAM_TRUNCATED",
            ),
            (
                BamError::TooLarge { field: "read name" },
                "BIO_ERR_BAM_TOO_LARGE",
            ),
            (
                BamError::MissingNul { field: "read name" },
                "BIO_ERR_BAM_NUL",
            ),
            (
                BamError::EmbeddedNul { field: "read name" },
                "BIO_ERR_BAM_NUL",
            ),
            (
                BamError::InvalidUtf8 { field: "read name" },
                "BIO_ERR_BAM_UTF8",
            ),
            (
                BamError::BadBlockSize { block_size: 4 },
                "BIO_ERR_BAM_BLOCK_SIZE",
            ),
            (BamError::InvalidCigarOp { op: 9 }, "BIO_ERR_BAM_CIGAR_OP"),
            (
                BamError::CigarLength {
                    len: MAX_CIGAR_LEN + 1,
                },
                "BIO_ERR_BAM_CIGAR_LEN",
            ),
            (BamError::InvalidBase { byte: b'x' }, "BIO_ERR_BAM_BASE"),
            (
                BamError::QualLength { seq: 2, qual: 1 },
                "BIO_ERR_BAM_QUAL_LEN",
            ),
            (BamError::QualAllAbsent, "BIO_ERR_BAM_QUAL_ABSENT"),
            (BamError::AuxType { ty: b'?' }, "BIO_ERR_BAM_AUX_TYPE"),
            (
                BamError::AuxSubType { sub: b'x' },
                "BIO_ERR_BAM_AUX_SUBTYPE",
            ),
            (
                BamError::InvalidRefId {
                    field: "refID",
                    ref_id: 2,
                    n_ref: 1,
                },
                "BIO_ERR_BAM_REF_ID",
            ),
            (
                BamError::InvalidPos {
                    field: "pos",
                    pos: -2,
                },
                "BIO_ERR_BAM_POS",
            ),
            (
                BamError::CigarSeqMismatch {
                    cigar_len: 5,
                    seq_len: 4,
                },
                "BIO_ERR_BAM_CIGAR_SEQ",
            ),
            (BamError::EmptyReadName, "BIO_ERR_BAM_READ_NAME"),
            (
                BamError::NegativeLength {
                    field: "l_text",
                    value: -1,
                },
                "BIO_ERR_BAM_NEG_LEN",
            ),
            (
                BamError::InvalidReadName { byte: b'@' },
                "BIO_ERR_BAM_READ_NAME",
            ),
            (
                BamError::InvalidAuxValue { field: "aux H" },
                "BIO_ERR_BAM_AUX_VALUE",
            ),
            (
                BamError::InvalidSeqPad { byte: 0x11 },
                "BIO_ERR_BAM_SEQ_PAD",
            ),
            (
                BamError::RecordTooLarge {
                    block_size: 2,
                    limit: 1,
                },
                "BIO_ERR_RECORD_TOO_LARGE",
            ),
        ];
        for (err, prefix) in cases {
            let s = err.to_string();
            assert!(
                s.starts_with(prefix),
                "expected '{s}' to start with '{prefix}'"
            );
        }
        // Exercise derived Clone/Debug on public value types with concrete assertions.
        let bam_clone = one_record_bam().clone();
        assert_eq!(bam_clone, one_record_bam());
        assert!(format!("{bam_clone:?}").contains("chr1"));
        let af = AuxField {
            tag: *b"NM",
            value: AuxValue::Array(AuxArray::Int8(vec![1])),
        };
        assert_eq!(af.clone(), af);
        assert!(format!("{af:?}").contains("Int8"));

        struct FailIo;
        impl Read for FailIo {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "read fail"))
            }
        }
        impl Write for FailIo {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "write fail"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let bgzf_err = bgzf::decompress(b"not-bgzf").expect_err("non-bgzf fails");
        assert!(std::error::Error::source(&BamError::Bgzf(bgzf_err)).is_some());
        assert!(std::error::Error::source(&BamError::from(io::Error::other("io"))).is_some());
        assert!(std::error::Error::source(&BamError::BadMagic).is_none());
        assert!(Write::flush(&mut FailIo).is_ok());
        assert!(matches!(
            BamReader::new(FailIo).read_bam(),
            Err(BamError::Io(_))
        ));
        assert!(matches!(
            BamWriter::new(FailIo).write_bam(&Bam::default()),
            Err(BamError::Io(_))
        ));
    }
}
