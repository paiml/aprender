//! BGZF block read and deterministic write (`BIO-BGZF-001`).
//!
//! A BGZF file is a series of gzip members of at most 64 KiB, each carrying its
//! total size in a `BC` extra subfield. [`decompress`] refuses anything outside
//! that layout by rule name and byte offset. [`compress`] writes stored
//! (uncompressed) DEFLATE blocks and [`compress_deflate`] writes compressed ones;
//! the output of each is a pure function of its input.
//! Both directions use the first-party [`deflate`] module: no outside crate is
//! in the dependency closure of `aprender-bio`.

use crate::deflate_encode::deflate_compress;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Largest uncompressed payload a single BGZF block may carry.
pub const MAX_BLOCK_PAYLOAD: usize = 65_536;

/// Uncompressed bytes per written block: 18 + 5 + 65,280 + 8 = 65,311 <= 65,536.
const WRITE_PAYLOAD: usize = 65_280;
/// Gzip fields through `XLEN`: ID1..XLEN, twelve bytes.
const FIXED_LEN: usize = 12;
/// CRC32 and ISIZE.
const TRAILER_LEN: usize = 8;

/// Largest 48-bit compressed block offset representable in a BGZF virtual offset.
pub const MAX_COFFSET: u64 = (1u64 << 48) - 1;

/// A 64-bit BGZF virtual file offset: `(coffset << 16) | uoffset` (SAMv1 §4.1.1).
///
/// `coffset` is the byte offset of the BGZF block in the compressed file (48 bits);
/// `uoffset` is the byte offset inside that block's uncompressed payload (16 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VirtualOffset(u64);

impl VirtualOffset {
    /// Packs a compressed block offset (`<= MAX_COFFSET`) and an uncompressed
    /// in-block offset into a 64-bit BGZF virtual offset. Returns `None` when
    /// `coffset` exceeds 48 bits.
    #[must_use]
    pub const fn pack(coffset: u64, uoffset: u16) -> Option<Self> {
        if coffset > MAX_COFFSET {
            None
        } else {
            Some(Self((coffset << 16) | (uoffset as u64)))
        }
    }

    /// Wraps a raw 64-bit virtual offset value.
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the raw 64-bit virtual offset `(coffset << 16) | uoffset`.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Byte offset of the BGZF block in the compressed file (upper 48 bits).
    #[must_use]
    pub const fn coffset(self) -> u64 {
        self.0 >> 16
    }

    /// Byte offset within the block's uncompressed payload (lower 16 bits).
    #[must_use]
    pub const fn uoffset(self) -> u16 {
        (self.0 & 0xFFFF) as u16
    }
}

/// Compressed and uncompressed boundaries of one decoded BGZF block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSpan {
    /// Byte offset of this block in the compressed BGZF stream (`coffset`).
    pub coffset: usize,
    /// Total compressed byte length of this block (`BSIZE + 1`).
    pub compressed_len: usize,
    /// Uncompressed payload length of this block (`ISIZE`).
    pub uncompressed_len: usize,
}

/// The mandatory 28-byte empty block that ends every BGZF file.
pub const EOF_BLOCK: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 6, 0, 0x42, 0x43, 2, 0, 0x1b, 0, 3, 0, 0, 0, 0, 0,
    0, 0, 0, 0,
];

/// A refusal: the rule that failed and the byte offset of the block it names
/// (`bytes.len()` for a file that ends without its EOF block).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BgzfError {
    pub offset: usize,
    pub rule: &'static str,
}

impl fmt::Display for BgzfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BIO_ERR_{}: byte offset {} is not valid BGZF",
            self.rule, self.offset
        )
    }
}

impl std::error::Error for BgzfError {}

/// Reads a whole BGZF file into its uncompressed payload and returns the byte
/// offset and lengths of every decoded block (including the canonical 28-byte
/// `EOF_BLOCK`). A file that does not end with the exact canonical 28-byte
/// [`EOF_BLOCK`] is refused as `BGZF_EOF_MISSING`.
pub fn decompress_with_blocks(bytes: &[u8]) -> Result<(Vec<u8>, Vec<BlockSpan>), BgzfError> {
    let mut out = Vec::new();
    let mut spans = Vec::new();
    let mut offset = 0;
    let mut last_is_eof = false;
    while offset < bytes.len() {
        let before = out.len();
        let consumed =
            read_block(&bytes[offset..], &mut out).map_err(|rule| BgzfError { offset, rule })?;
        last_is_eof = &bytes[offset..offset + consumed] == EOF_BLOCK.as_slice();
        spans.push(BlockSpan {
            coffset: offset,
            compressed_len: consumed,
            uncompressed_len: out.len() - before,
        });
        offset += consumed;
    }
    if last_is_eof {
        Ok((out, spans))
    } else {
        Err(BgzfError {
            offset: bytes.len(),
            rule: "BGZF_EOF_MISSING",
        })
    }
}

/// Like [`decompress_with_blocks`], on up to `threads` threads. The result, or the
/// refusal (always that of the first bad block in file order), is the same at any
/// thread count.
///
/// # Panics
/// Panics if the system cannot start a thread; one thread starts none.
pub fn decompress_with_blocks_threads(
    bytes: &[u8],
    threads: NonZeroUsize,
) -> Result<(Vec<u8>, Vec<BlockSpan>), BgzfError> {
    let (spans, payloads) = decode_blocks(bytes, threads, |payload| payload)?;
    Ok((payloads.concat(), spans))
}

/// The boundaries of every block, as [`decompress_with_blocks`] reports them and
/// with the same checks and refusals, on up to `threads` threads. Each payload is
/// dropped once it is checked, so memory does not grow with the uncompressed size.
///
/// # Panics
/// Panics if the system cannot start a thread; one thread starts none.
pub fn block_spans_threads(
    bytes: &[u8],
    threads: NonZeroUsize,
) -> Result<Vec<BlockSpan>, BgzfError> {
    decode_blocks(bytes, threads, drop).map(|(spans, _)| spans)
}

/// Decodes and checks every block. Returns their spans and what `keep` made of
/// their payloads, both in file order.
fn decode_blocks<R: Send>(
    bytes: &[u8],
    threads: NonZeroUsize,
    keep: impl Fn(Vec<u8>) -> R + Sync,
) -> Result<(Vec<BlockSpan>, Vec<R>), BgzfError> {
    let (mut blocks, mut offset, mut bad_frame) = (Vec::new(), 0, None);
    while offset < bytes.len() && bad_frame.is_none() {
        match split_block(&bytes[offset..]) {
            Ok((block, cdata)) => {
                blocks.push((offset, block, cdata));
                offset += block.len();
            }
            Err(rule) => bad_frame = Some(rule),
        }
    }
    let payloads = map_ordered(&blocks, threads, |&(_, block, cdata)| {
        read_payload(block, cdata).map(|payload| (payload.len(), keep(payload)))
    });
    let (mut spans, mut kept) = (Vec::new(), Vec::new());
    for (&(coffset, block, _), payload) in blocks.iter().zip(payloads) {
        let (uncompressed_len, payload) = payload.map_err(|rule| BgzfError {
            offset: coffset,
            rule,
        })?;
        spans.push(BlockSpan {
            coffset,
            compressed_len: block.len(),
            uncompressed_len,
        });
        kept.push(payload);
    }
    let last_is_eof = blocks.last().is_some_and(|last| last.1 == EOF_BLOCK);
    if last_is_eof && bad_frame.is_none() {
        return Ok((spans, kept));
    }
    let rule = bad_frame.unwrap_or("BGZF_EOF_MISSING");
    Err(BgzfError { offset, rule })
}

/// Reads a whole BGZF file into its uncompressed payload. The file must end
/// with the canonical 28-byte [`EOF_BLOCK`]; a file without it is refused as
/// `BGZF_EOF_MISSING`.
pub fn decompress(bytes: &[u8]) -> Result<Vec<u8>, BgzfError> {
    decompress_with_blocks(bytes).map(|(out, _)| out)
}

/// Writes `payload` as BGZF: fixed 65,280-byte slices as stored blocks, then the
/// EOF block. The same input always yields the same bytes.
pub fn compress(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + EOF_BLOCK.len() + 64);
    for chunk in payload.chunks(WRITE_PAYLOAD) {
        write_block(&mut out, chunk, &stored(chunk));
    }
    out.extend_from_slice(&EOF_BLOCK);
    out
}

/// Like [`compress`], but each slice becomes the shorter of a dynamic-Huffman block
/// and a stored block. The same input always yields the same bytes.
pub fn compress_deflate(payload: &[u8]) -> Vec<u8> {
    compress_deflate_threads(payload, NonZeroUsize::MIN)
}

/// Like [`compress_deflate`], on up to `threads` threads. The slices are cut before any
/// thread starts and joined in order, so the bytes are the same at any thread count.
///
/// # Panics
/// Panics if the system cannot start a thread; one thread starts none.
pub fn compress_deflate_threads(payload: &[u8], threads: NonZeroUsize) -> Vec<u8> {
    let slices: Vec<&[u8]> = payload.chunks(WRITE_PAYLOAD).collect();
    let blocks = map_ordered(&slices, threads, |chunk| {
        let (plain, packed) = (stored(chunk), deflate_compress(chunk));
        let is_shorter = packed.len() < plain.len();
        let mut block = Vec::new();
        write_block(&mut block, chunk, if is_shorter { &packed } else { &plain });
        block
    });
    let mut out = blocks.concat();
    out.extend_from_slice(&EOF_BLOCK);
    out
}

/// `work` of every item, in item order, on the calling thread and up to `threads - 1`
/// others. A panic in `work` on any of them becomes a panic here.
fn map_ordered<T: Sync, R: Send>(
    items: &[T],
    threads: NonZeroUsize,
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let worker = || {
        let mut done = Vec::new();
        loop {
            let at = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(at) else {
                return done;
            };
            done.push((at, work(item)));
        }
    };
    let mut done = std::thread::scope(|scope| {
        let others = 1..threads.get().min(items.len());
        let others: Vec<_> = others.map(|_| scope.spawn(worker)).collect();
        let mut done = worker();
        for other in others {
            match other.join() {
                Ok(results) => done.extend(results),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        done
    });
    done.sort_unstable_by_key(|&(at, _)| at);
    done.into_iter().map(|(_, result)| result).collect()
}

fn stored(chunk: &[u8]) -> Vec<u8> {
    let mut cdata = Vec::with_capacity(chunk.len() + 5);
    deflate::stored_block(&mut cdata, chunk);
    cdata
}

/// Parses one block at the start of `bytes`, appends its payload to `out`, and
/// returns the number of bytes the block occupies. On a refusal `out` is unchanged.
fn read_block(bytes: &[u8], out: &mut Vec<u8>) -> Result<usize, &'static str> {
    let (block, cdata) = split_block(bytes)?;
    out.extend_from_slice(&read_payload(block, cdata)?);
    Ok(block.len())
}

/// True when `flg` has `FEXTRA` (`0x04`) set and all RFC 1952 reserved bits (`0xE0`) clear.
pub(crate) const fn valid_bgzf_flags(flg: u8) -> bool {
    (flg & 0x04) != 0 && (flg & 0xE0) == 0
}

/// Advances past RFC 1952 optional header fields (`FNAME`, `FCOMMENT`, `FHCRC`)
/// following the extra field at `pos` within `bytes[..limit]`, returning the
/// compressed-data start offset or `None` if a field runs past `limit`.
pub(crate) fn skip_optional_header_fields(
    bytes: &[u8],
    flg: u8,
    mut pos: usize,
    limit: usize,
) -> Option<usize> {
    let end = limit.min(bytes.len());
    if flg & 0x08 != 0 {
        let nul = bytes.get(pos..end)?.iter().position(|&b| b == 0)?;
        pos += nul + 1;
    }
    if flg & 0x10 != 0 {
        let nul = bytes.get(pos..end)?.iter().position(|&b| b == 0)?;
        pos += nul + 1;
    }
    if flg & 0x02 != 0 {
        if end.checked_sub(pos)? < 2 {
            return None;
        }
        pos += 2;
    }
    Some(pos)
}

/// Cuts the block at the start of `bytes` by its BSIZE, without reading its payload.
/// Returns the block and where its DEFLATE stream starts.
fn split_block(bytes: &[u8]) -> Result<(&[u8], usize), &'static str> {
    let fixed = bytes.get(..FIXED_LEN).ok_or("BGZF_TRUNCATED")?;
    if fixed[..3] != [0x1f, 0x8b, 0x08] || !valid_bgzf_flags(fixed[3]) {
        return Err("BGZF_MAGIC");
    }
    let xlen = usize::from(u16::from_le_bytes([fixed[10], fixed[11]]));
    let extra_end = FIXED_LEN + xlen;
    let extra = bytes.get(FIXED_LEN..extra_end).ok_or("BGZF_TRUNCATED")?;
    let total = usize::from(extra_bsize(extra)?) + 1;
    if total < extra_end + TRAILER_LEN {
        return Err("BGZF_BLOCK_SIZE");
    }
    let block = bytes.get(..total).ok_or("BGZF_TRUNCATED")?;
    let cdata = skip_optional_header_fields(block, fixed[3], extra_end, total - TRAILER_LEN)
        .ok_or("BGZF_BLOCK_SIZE")?;
    Ok((block, cdata))
}

/// Inflates and checks the payload of `block`, whose DEFLATE stream starts at `cdata`.
fn read_payload(block: &[u8], cdata: usize) -> Result<Vec<u8>, &'static str> {
    let body_end = block.len() - TRAILER_LEN;
    let crc = le32(&block[body_end..]);
    let isize = le32(&block[body_end + 4..]) as usize;
    if isize > MAX_BLOCK_PAYLOAD {
        return Err("BGZF_BLOCK_OVERSIZE");
    }
    let payload = deflate::inflate(&block[cdata..body_end], MAX_BLOCK_PAYLOAD)?;
    if payload.len() != isize {
        return Err("BGZF_ISIZE");
    }
    if crc32(&payload) != crc {
        return Err("BGZF_CRC");
    }
    Ok(payload)
}

/// Returns the `BSIZE` value (total block length minus one) from the `BC`
/// subfield. Every other subfield is skipped.
fn extra_bsize(mut extra: &[u8]) -> Result<u16, &'static str> {
    while extra.len() >= 4 {
        let slen = usize::from(u16::from_le_bytes([extra[2], extra[3]]));
        let body = extra.get(4..4 + slen).ok_or("BGZF_EXTRA_SUBFIELD")?;
        if &extra[..2] == b"BC" {
            return match body {
                [lo, hi] => Ok(u16::from_le_bytes([*lo, *hi])),
                _ => Err("BGZF_EXTRA_SUBFIELD"),
            };
        }
        extra = &extra[4 + slen..];
    }
    Err("BGZF_EXTRA_SUBFIELD")
}

/// Frames `chunk`, already encoded as the DEFLATE stream `cdata`, as one BGZF block.
fn write_block(out: &mut Vec<u8>, chunk: &[u8], cdata: &[u8]) {
    let total = FIXED_LEN + 6 + cdata.len() + TRAILER_LEN;
    let bsize = u16::try_from(total - 1).expect("a BGZF block is at most 65,536 bytes");
    out.extend_from_slice(&header(bsize));
    out.extend_from_slice(cdata);
    out.extend_from_slice(&crc32(chunk).to_le_bytes());
    out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
}

/// The 18-byte gzip header with a `BC` subfield: FEXTRA set, OS = unknown, MTIME = 0.
fn header(bsize: u16) -> [u8; 18] {
    let [lo, hi] = bsize.to_le_bytes();
    [
        0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 6, 0, b'B', b'C', 2, 0, lo, hi,
    ]
}

fn le32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Bytes that one step of [`crc32`] takes in.
const CRC_STEP: usize = 16;

/// Row `k` holds the CRC of each byte followed by `k` zero bytes.
static CRC_TABLE: [[u32; 256]; CRC_STEP] = crc_table();

const fn crc_table() -> [[u32; 256]; CRC_STEP] {
    let mut table = [[0u32; 256]; CRC_STEP];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 == 1 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[0][n] = c;
        n += 1;
    }
    let mut k = 1;
    while k < CRC_STEP {
        let mut n = 0;
        while n < 256 {
            let c = table[k - 1][n];
            table[k][n] = table[0][(c & 0xFF) as usize] ^ (c >> 8);
            n += 1;
        }
        k += 1;
    }
    table
}

/// The CRC of the eight bytes of `word`, first byte lowest, followed by `zeros` zero bytes.
#[inline]
fn crc_word(word: u64, zeros: usize) -> u32 {
    let byte = |i: usize| ((word >> (8 * i)) & 0xFF) as usize;
    (0..8).fold(0, |c, i| c ^ CRC_TABLE[zeros + 7 - i][byte(i)])
}

/// CRC-32 (IEEE, reflected), as the gzip trailer defines it.
pub fn crc32(data: &[u8]) -> u32 {
    let word = |bytes: &[u8]| u64::from(le32(bytes)) | u64::from(le32(&bytes[4..])) << 32;
    let mut c = !0u32;
    let mut steps = data.chunks_exact(CRC_STEP);
    for step in &mut steps {
        // The running value adds to the first four bytes. Then the CRC of the
        // step is the sum of that of each byte with the zeros that follow it.
        let first = word(&step[..8]) ^ u64::from(c);
        c = crc_word(first, 8) ^ crc_word(word(&step[8..]), 0);
    }
    for &b in steps.remainder() {
        c = CRC_TABLE[0][usize::from((c as u8) ^ b)] ^ (c >> 8);
    }
    !c
}

/// First-party RFC 1951 DEFLATE: a full decoder (stored, fixed and dynamic
/// Huffman blocks) and the stored-block encoder used by [`compress`](super::compress).
pub mod deflate {
    use std::sync::LazyLock;

    type Rule = &'static str;

    pub(crate) const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    pub(crate) const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    pub(crate) const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    pub(crate) const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CODE_LENGTH_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    /// Writes one final stored block (`BFINAL=1`, `BTYPE=00`). `payload` must
    /// fit a 16-bit length field.
    ///
    /// # Panics
    /// Panics if `payload.len() > u16::MAX as usize` (65,535 bytes).
    pub fn stored_block(out: &mut Vec<u8>, payload: &[u8]) {
        let len = u16::try_from(payload.len()).expect("a stored block holds at most 65,535 bytes");
        out.push(0x01);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(payload);
    }

    /// Decodes one raw DEFLATE stream. Refuses by rule name, refuses any output
    /// longer than `limit` bytes, and refuses trailing bytes after the final block.
    pub fn inflate(data: &[u8], limit: usize) -> Result<Vec<u8>, Rule> {
        let mut reader = BitReader {
            data,
            pos: 0,
            buf: 0,
            cnt: 0,
        };
        let mut out = Vec::new();
        loop {
            let last = reader.take(1)? == 1;
            match reader.take(2)? {
                0 => stored(&mut reader, &mut out)?,
                1 => {
                    let (tables, lookups) = &*FIXED;
                    codes(&mut reader, &mut out, tables, Some(lookups), limit)?;
                }
                2 => dynamic_block(&mut reader, &mut out, limit)?,
                _ => return Err("BGZF_DEFLATE_BLOCK_TYPE"),
            }
            if out.len() > limit {
                return Err("BGZF_BLOCK_OVERSIZE");
            }
            if last {
                reader.align();
                if reader.pos != reader.data.len() {
                    return Err("BGZF_DEFLATE_TRAILING");
                }
                return Ok(out);
            }
        }
    }

    /// LSB-first bit reader. It buffers whole bytes ahead of what `take` hands
    /// out; `align` gives the unread ones back, so after it `pos` is the first
    /// byte no bit was taken from.
    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
        buf: u64,
        cnt: u32,
    }

    impl<'a> BitReader<'a> {
        /// Loads whole bytes until more than 55 bits are buffered or `data` ends.
        #[inline]
        fn refill(&mut self) {
            if let Some(&word) = self.data[self.pos..].first_chunk::<8>() {
                let bytes = (63 - self.cnt) / 8;
                let bits = 8 * bytes;
                self.buf |= (u64::from_le_bytes(word) & ((1 << bits) - 1)) << self.cnt;
                self.pos += bytes as usize;
                self.cnt += bits;
                return;
            }
            while let (0..=55, Some(&byte)) = (self.cnt, self.data.get(self.pos)) {
                self.buf |= u64::from(byte) << self.cnt;
                self.pos += 1;
                self.cnt += 8;
            }
        }

        #[inline]
        fn take(&mut self, n: u32) -> Result<u32, Rule> {
            if self.cnt < n {
                self.refill();
                if self.cnt < n {
                    return Err("BGZF_DEFLATE_TRUNCATED");
                }
            }
            let value = (self.buf & ((1 << n) - 1)) as u32;
            self.buf >>= n;
            self.cnt -= n;
            Ok(value)
        }

        fn align(&mut self) {
            self.pos -= (self.cnt / 8) as usize;
            self.buf = 0;
            self.cnt = 0;
        }

        fn bytes(&mut self, n: usize) -> Result<&'a [u8], Rule> {
            let end = self.pos + n;
            let slice = self
                .data
                .get(self.pos..end)
                .ok_or("BGZF_DEFLATE_TRUNCATED")?;
            self.pos = end;
            Ok(slice)
        }
    }

    /// Longest code that a [`Lookup`] resolves in one step.
    const LOOKUP_BITS: u32 = 9;

    /// `symbol << 4 | length` of the code that the next [`LOOKUP_BITS`] bits start
    /// with, 0 if there is none that short.
    type Lookup = [u16; 1 << LOOKUP_BITS];

    /// Compressed bytes of a dynamic block to decode bit by bit before filling its
    /// two lookup tables. A block that ends sooner would not repay them.
    const BYTES_BEFORE_LOOKUP: usize = 16;

    /// Bytes that [`copy_match`] copies at a time.
    const COPY_CHUNK: usize = 16;

    /// A canonical Huffman code: the symbol count per code length, and the
    /// symbols ordered by (length, value).
    struct Huffman {
        counts: [u16; 16],
        symbols: Vec<u16>,
    }

    impl Huffman {
        fn validate_counts(
            counts: &[u16; 16],
            allow_single: bool,
            allow_empty: bool,
        ) -> Result<u16, Rule> {
            let total_syms: u16 = counts[1..].iter().sum();
            if total_syms == 0 {
                return if allow_empty {
                    Ok(0)
                } else {
                    Err("BGZF_DEFLATE_TABLE")
                };
            }
            let mut left: i32 = 1;
            for &count in &counts[1..] {
                left = (left << 1) - i32::from(count);
                if left < 0 {
                    return Err("BGZF_DEFLATE_TABLE");
                }
            }
            let is_single = allow_single && total_syms == 1 && counts[1] == 1;
            if left > 0 && !is_single {
                return Err("BGZF_DEFLATE_TABLE");
            }
            Ok(total_syms)
        }

        /// Builds a canonical Huffman table. Rejects over-subscribed codes, and
        /// rejects incomplete codes except for RFC 1951's single-symbol
        /// (`counts[1] == 1`) or permitted empty (`allow_empty`, for distance
        /// tables with zero back-references) cases.
        fn new(lengths: &[u8], allow_single: bool, allow_empty: bool) -> Result<Self, Rule> {
            let mut counts = [0u16; 16];
            for &len in lengths {
                counts[usize::from(len)] += 1;
            }
            counts[0] = 0;
            let total_syms = Self::validate_counts(&counts, allow_single, allow_empty)?;
            let mut offs = [0usize; 16];
            for len in 1..15 {
                offs[len + 1] = offs[len] + usize::from(counts[len]);
            }
            let mut symbols = vec![0u16; usize::from(total_syms)];
            for (sym, &len) in lengths.iter().enumerate() {
                if len != 0 {
                    let slot = &mut offs[usize::from(len)];
                    symbols[*slot] = sym as u16;
                    *slot += 1;
                }
            }
            Ok(Self { counts, symbols })
        }

        /// The table that spares [`decode`](Self::decode) the walk over single bits.
        fn lookup(&self) -> Lookup {
            let mut table = [0; 1 << LOOKUP_BITS];
            let mut symbols = self.symbols.iter();
            let mut code = 0u32;
            for len in 1..=LOOKUP_BITS {
                // The first `half` slots are done for the codes shorter than
                // `len`, which match whatever the next bit is.
                let half = 1 << (len - 1);
                table.copy_within(..half, half);
                let count = usize::from(self.counts[len as usize]);
                for &symbol in symbols.by_ref().take(count) {
                    // The stream holds a code's first bit lowest.
                    let bits = code.reverse_bits() >> (32 - len);
                    table[bits as usize] = (symbol << 4) | len as u16;
                    code += 1;
                }
                code <<= 1;
            }
            table
        }

        /// Reads the next symbol of this code. `lookup` is its table from
        /// [`lookup`](Self::lookup), which changes nothing but the speed.
        #[inline]
        fn decode(&self, lookup: Option<&Lookup>, reader: &mut BitReader<'_>) -> Result<u16, Rule> {
            if reader.cnt < 15 {
                reader.refill();
            }
            let (bits, cnt) = (reader.buf, reader.cnt);
            let (symbol, len) = match lookup.map(|table| table[bits as usize % table.len()]) {
                None => self.walk(bits, cnt)?,
                // Past the end of the data `bits` are zeros: a code longer than
                // what is left did not really match.
                Some(hit) if hit != 0 && u32::from(hit % 16) <= cnt => {
                    (hit >> 4, u32::from(hit % 16))
                }
                Some(_) => self.walk_long(bits, cnt)?,
            };
            reader.buf >>= len;
            reader.cnt -= len;
            Ok(symbol)
        }

        /// [`walk`](Self::walk) for the rare code that is not in the lookup table.
        #[cold]
        #[inline(never)]
        fn walk_long(&self, bits: u64, cnt: u32) -> Result<(u16, u32), Rule> {
            self.walk(bits, cnt)
        }

        /// Looks at `cnt` bits one at a time until they name a symbol of this
        /// code. Returns it and the length of its code.
        #[inline]
        fn walk(&self, bits: u64, cnt: u32) -> Result<(u16, u32), Rule> {
            let mut code: i32 = 0;
            let mut first: i32 = 0;
            let mut index: i32 = 0;
            for len in 1..16 {
                if len > cnt {
                    return Err("BGZF_DEFLATE_TRUNCATED");
                }
                code |= (bits >> (len - 1)) as i32 & 1;
                let count = i32::from(self.counts[len as usize]);
                if code - count < first {
                    let slot = (index + code - first) as usize;
                    return Ok((self.symbols[slot], len));
                }
                index += count;
                first += count;
                first <<= 1;
                code <<= 1;
            }
            Err("BGZF_DEFLATE_CODE")
        }
    }

    /// The two codes of every fixed block and their lookup tables, built once: a
    /// stream can hold thousands of short fixed blocks.
    static FIXED: LazyLock<((Huffman, Huffman), [Lookup; 2])> = LazyLock::new(|| {
        let (lit, dist) = fixed_tables().expect("RFC 1951 gives two complete codes");
        let lookups = [lit.lookup(), dist.lookup()];
        ((lit, dist), lookups)
    });

    fn fixed_tables() -> Result<(Huffman, Huffman), Rule> {
        let mut lengths = [0u8; 288];
        lengths[..144].fill(8);
        lengths[144..256].fill(9);
        lengths[256..280].fill(7);
        lengths[280..].fill(8);
        Ok((
            Huffman::new(&lengths, false, false)?,
            Huffman::new(&[5u8; 32], false, false)?,
        ))
    }

    fn dynamic_tables(reader: &mut BitReader<'_>) -> Result<(Huffman, Huffman), Rule> {
        let hlit = reader.take(5)? as usize + 257;
        let hdist = reader.take(5)? as usize + 1;
        let hclen = reader.take(4)? as usize + 4;
        if hlit > 286 || hdist > 30 {
            return Err("BGZF_DEFLATE_TABLE");
        }
        let mut cl_lengths = [0u8; 19];
        for &slot in &CODE_LENGTH_ORDER[..hclen] {
            cl_lengths[slot] = reader.take(3)? as u8;
        }
        let cl = Huffman::new(&cl_lengths, false, false)?;
        let lengths = read_lengths(reader, &cl, hlit + hdist)?;
        if lengths[256] == 0 {
            return Err("BGZF_DEFLATE_TABLE");
        }
        Ok((
            Huffman::new(&lengths[..hlit], true, false)?,
            Huffman::new(&lengths[hlit..], true, true)?,
        ))
    }

    /// Reads `total` code lengths, expanding the run-length symbols 16, 17 and 18.
    fn read_lengths(
        reader: &mut BitReader<'_>,
        cl: &Huffman,
        total: usize,
    ) -> Result<Vec<u8>, Rule> {
        let mut lengths: Vec<u8> = Vec::with_capacity(total);
        while lengths.len() < total {
            match cl.decode(None, reader)? {
                sym @ 0..=15 => lengths.push(sym as u8),
                16 => {
                    let prev = *lengths.last().ok_or("BGZF_DEFLATE_TABLE")?;
                    let n = 3 + reader.take(2)? as usize;
                    repeat(&mut lengths, prev, n, total)?;
                }
                17 => {
                    let n = 3 + reader.take(3)? as usize;
                    repeat(&mut lengths, 0, n, total)?;
                }
                _ => {
                    let n = 11 + reader.take(7)? as usize;
                    repeat(&mut lengths, 0, n, total)?;
                }
            }
        }
        Ok(lengths)
    }

    fn repeat(lengths: &mut Vec<u8>, value: u8, n: usize, total: usize) -> Result<(), Rule> {
        if lengths.len() + n > total {
            return Err("BGZF_DEFLATE_TABLE");
        }
        lengths.resize(lengths.len() + n, value);
        Ok(())
    }

    fn stored(reader: &mut BitReader<'_>, out: &mut Vec<u8>) -> Result<(), Rule> {
        reader.align();
        let header = reader.bytes(4)?;
        let len = u16::from_le_bytes([header[0], header[1]]);
        let nlen = u16::from_le_bytes([header[2], header[3]]);
        if nlen != !len {
            return Err("BGZF_DEFLATE_STORED_LEN");
        }
        out.extend_from_slice(reader.bytes(usize::from(len))?);
        Ok(())
    }

    /// Decodes one dynamic block.
    fn dynamic_block(
        reader: &mut BitReader<'_>,
        out: &mut Vec<u8>,
        limit: usize,
    ) -> Result<(), Rule> {
        let tables = dynamic_tables(reader)?;
        if !codes(reader, out, &tables, None, limit)? {
            let lookups = [tables.0.lookup(), tables.1.lookup()];
            codes(reader, out, &tables, Some(&lookups), limit)?;
        }
        Ok(())
    }

    /// Decodes literal and length/distance symbols until end-of-block (256) and
    /// returns true. Without `lookups` it stops once `reader` has loaded
    /// [`BYTES_BEFORE_LOOKUP`] more bytes, and returns false.
    fn codes(
        reader: &mut BitReader<'_>,
        out: &mut Vec<u8>,
        (lit, dist): &(Huffman, Huffman),
        lookups: Option<&[Lookup; 2]>,
        limit: usize,
    ) -> Result<bool, Rule> {
        let (lit_lookup, dist_lookup) = (lookups.map(|l| &l[0]), lookups.map(|l| &l[1]));
        let stop = match lookups {
            Some(_) => usize::MAX,
            None => reader.pos + BYTES_BEFORE_LOOKUP,
        };
        while reader.pos < stop {
            let sym = lit.decode(lit_lookup, reader)?;
            match sym {
                0..=255 => out.push(sym as u8),
                256 => return Ok(true),
                257..=285 => {
                    copy_match(reader, out, dist, dist_lookup, usize::from(sym - 257))?;
                }
                _ => return Err("BGZF_DEFLATE_CODE"),
            }
            if out.len() > limit {
                return Err("BGZF_BLOCK_OVERSIZE");
            }
        }
        Ok(false)
    }

    fn copy_match(
        reader: &mut BitReader<'_>,
        out: &mut Vec<u8>,
        dist: &Huffman,
        dist_lookup: Option<&Lookup>,
        idx: usize,
    ) -> Result<(), Rule> {
        let len = usize::from(LEN_BASE[idx]) + reader.take(u32::from(LEN_EXTRA[idx]))? as usize;
        let dsym = usize::from(dist.decode(dist_lookup, reader)?);
        if dsym >= DIST_BASE.len() {
            return Err("BGZF_DEFLATE_DISTANCE");
        }
        let d = usize::from(DIST_BASE[dsym]) + reader.take(u32::from(DIST_EXTRA[dsym]))? as usize;
        if d > out.len() {
            return Err("BGZF_DEFLATE_DISTANCE");
        }
        let start = out.len() - d;
        let end = out.len() + len;
        // Most matches are short. Whole chunks of a fixed size, cut to length
        // afterwards, are plain moves; a copy of `len` bytes is a call.
        if d >= COPY_CHUNK {
            for from in (start..start + len).step_by(COPY_CHUNK) {
                let mut chunk = [0u8; COPY_CHUNK];
                chunk.copy_from_slice(&out[from..from + COPY_CHUNK]);
                out.extend_from_slice(&chunk);
            }
            out.truncate(end);
            return Ok(());
        }
        // The match reaches into its own output or nearly so. Each pass copies
        // what is there, which doubles it.
        while out.len() < end {
            let ready = (out.len() - start).min(end - out.len());
            out.extend_from_within(start..start + ready);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) mod tests {
        use super::*;

        #[test]
        fn fixed_empty_block_decodes_to_nothing() {
            assert_eq!(inflate(&[0x03, 0x00], 16), Ok(Vec::new()));
        }

        #[test]
        fn stored_block_round_trips() {
            let mut packed = Vec::new();
            stored_block(&mut packed, b"abc");
            assert_eq!(inflate(&packed, 16), Ok(b"abc".to_vec()));
        }

        #[test]
        fn fixed_huffman_hello_decodes() {
            let stream = [0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00];
            assert_eq!(inflate(&stream, 16), Ok(b"hello".to_vec()));
        }

        #[test]
        fn refuses_block_type_three() {
            assert_eq!(inflate(&[0x07], 16), Err("BGZF_DEFLATE_BLOCK_TYPE"));
        }

        #[test]
        fn refuses_stored_length_mismatch() {
            let bad = [0x01, 0x03, 0x00, 0x00, 0x00, b'a', b'b', b'c'];
            assert_eq!(inflate(&bad, 16), Err("BGZF_DEFLATE_STORED_LEN"));
        }

        #[test]
        fn refuses_truncated_stream() {
            assert_eq!(inflate(&[0x01], 16), Err("BGZF_DEFLATE_TRUNCATED"));
        }

        /// Independent dynamic-Huffman vector produced by Python stdlib:
        /// `zlib.compressobj(level=9, wbits=-15)` on the FASTQ fixture below (`crc32 = 0x96b8b938`).
        pub(in crate::bgzf) fn dynamic_fastq_vector() -> (Vec<u8>, &'static [u8], u32) {
            let mut expected = Vec::new();
            for _ in 0..12 {
                expected.extend_from_slice(
                    b"@read_001 lane=1\nACGTACGTACGTNNNNTGCA\n+\nIIIIHHHHGGGGFFFFEEEE\n",
                );
            }
            for _ in 0..8 {
                expected.extend_from_slice(
                    b"@read_002 lane=2\nGGCCAATTCCGGAAttccgg\n+\n!!!!####$$$$%%%%^^^^\n",
                );
            }
            const STREAM: &[u8] = &[
                237, 203, 193, 10, 64, 64, 20, 70, 225, 253, 125, 10, 194, 202, 102, 204, 94, 205,
                237, 198, 101, 99, 53, 107, 210, 144, 141, 44, 228, 253, 243, 151, 188, 3, 53, 95,
                157, 229, 113, 231, 58, 47, 147, 49, 85, 178, 207, 199, 90, 87, 196, 162, 254, 109,
                0, 175, 194, 84, 82, 15, 29, 40, 180, 208, 0, 185, 56, 199, 249, 251, 179, 125,
                102, 75, 170, 34, 204, 222, 139, 168, 50, 95, 87, 8, 219, 134, 57, 133, 12, 114,
                40, 96, 132, 56, 255, 103, 190, 1,
            ];
            (expected, STREAM, 0x96b8_b938)
        }

        #[test]
        fn dynamic_huffman_with_lz77_backrefs_decodes() {
            let (expected, stream, _) = dynamic_fastq_vector();
            assert_eq!((stream[0] >> 1) & 0x3, 2);
            assert_eq!(inflate(stream, 65_536), Ok(expected));
        }

        #[test]
        fn refuses_trailing_bytes_after_final_block() {
            assert_eq!(
                inflate(&[0x03, 0x00, 0xFF], 16),
                Err("BGZF_DEFLATE_TRAILING")
            );
        }

        #[test]
        fn refuses_oversubscribed_incomplete_and_empty_huffman_tables() {
            // Over-subscribed: three length-1 codes exceed 2^1 slots.
            assert_eq!(
                Huffman::new(&[1, 1, 1], false, false).err(),
                Some("BGZF_DEFLATE_TABLE")
            );
            // Incomplete multi-symbol code (two length-2 codes leave 2 slots unused).
            assert_eq!(
                Huffman::new(&[2, 2], true, true).err(),
                Some("BGZF_DEFLATE_TABLE")
            );
            // Single-symbol length-1 is allowed only when allow_single=true.
            assert!(Huffman::new(&[1], true, false).is_ok());
            assert_eq!(
                Huffman::new(&[1], false, false).err(),
                Some("BGZF_DEFLATE_TABLE")
            );
            // Empty table allowed only when allow_empty=true (distance table).
            assert!(Huffman::new(&[0, 0], true, true).is_ok());
            assert_eq!(
                Huffman::new(&[0, 0], true, false).err(),
                Some("BGZF_DEFLATE_TABLE")
            );
        }

        #[test]
        fn refuses_hlit_and_hdist_out_of_range() {
            // BFINAL=1, BTYPE=10 (0x05), HLIT=30 -> 287 (>286), HDIST=0 -> 1 (valid), HCLEN=0.
            let bad_hlit = [0x05 | (30 << 3), 0x00, 0x00];
            let mut r = BitReader {
                data: &bad_hlit,
                pos: 0,
                buf: 0,
                cnt: 0,
            };
            assert_eq!(r.take(3), Ok(0x05));
            assert_eq!(r.take(5).map(|v| v + 257), Ok(287));
            assert_eq!(r.take(5).map(|v| v + 1), Ok(1));
            assert_eq!(inflate(&bad_hlit, 16), Err("BGZF_DEFLATE_TABLE"));

            // BFINAL=1, BTYPE=10 (0x05), HLIT=0 -> 257 (valid), HDIST=30 -> 31 (>30), HCLEN=0.
            let bad_hdist = [0x05, 30, 0x00];
            let mut r2 = BitReader {
                data: &bad_hdist,
                pos: 0,
                buf: 0,
                cnt: 0,
            };
            assert_eq!(r2.take(3), Ok(0x05));
            assert_eq!(r2.take(5).map(|v| v + 257), Ok(257));
            assert_eq!(r2.take(5).map(|v| v + 1), Ok(31));
            assert_eq!(inflate(&bad_hdist, 16), Err("BGZF_DEFLATE_TABLE"));
        }

        #[test]
        fn refuses_repeat_overflow_and_code16_without_prev() {
            let mut v = Vec::new();
            assert_eq!(repeat(&mut v, 0, 5, 4), Err("BGZF_DEFLATE_TABLE"));
            // Minimal cl table: symbol 16 gets len 1, symbol 0 gets len 1 (complete).
            // Code 0 -> sym 0, code 1 -> sym 16.
            let mut cl_lens = [0u8; 19];
            cl_lens[0] = 1;
            cl_lens[16] = 1;
            let cl = Huffman::new(&cl_lens, false, false).expect("valid cl");
            // Bit 1 selects symbol 16 at position 0 (no previous length).
            let mut r = BitReader {
                data: &[0x01],
                pos: 0,
                buf: 0,
                cnt: 0,
            };
            assert_eq!(read_lengths(&mut r, &cl, 4), Err("BGZF_DEFLATE_TABLE"));

            // Bit 0 emits sym 0, bit 1 selects sym 16 with 2-bit count 00 -> repeats prev 3 times.
            let mut r_ok = BitReader {
                data: &[0x02],
                pos: 0,
                buf: 0,
                cnt: 0,
            };
            assert_eq!(read_lengths(&mut r_ok, &cl, 4), Ok(vec![0, 0, 0, 0]));
        }

        #[test]
        fn fixed_huffman_backref_multi_block_and_huffman_limit() {
            // 1. Multi-block stream: BFINAL=0 stored "ab" followed by BFINAL=1 fixed Huffman "hello".
            let mut multi = vec![0x00, 0x02, 0x00, 0xfd, 0xff, b'a', b'b'];
            multi.extend_from_slice(&[0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00]);
            assert_eq!(inflate(&multi, 16), Ok(b"abhello".to_vec()));

            // 2. Successful fixed-Huffman LZ77 back-reference: literal 'a' + match(len=3, dist=1) -> "aaaa".
            let mut bits = 0u64;
            let mut nbits = 0u32;
            let push_lsb = |val: u64, width: u32, b: &mut u64, n: &mut u32| {
                *b |= (val & ((1 << width) - 1)) << *n;
                *n += width;
            };
            let push_msb = |val: u64, width: u32, b: &mut u64, n: &mut u32| {
                for i in (0..width).rev() {
                    *b |= ((val >> i) & 1) << *n;
                    *n += 1;
                }
            };
            push_lsb(1, 1, &mut bits, &mut nbits); // BFINAL=1
            push_lsb(1, 2, &mut bits, &mut nbits); // BTYPE=01 (fixed)
            push_msb(u64::from(b'a') + 48, 8, &mut bits, &mut nbits); // literal 'a'
            push_msb(1, 7, &mut bits, &mut nbits); // sym 257 (length 3, 0 extra bits)
            push_msb(0, 5, &mut bits, &mut nbits); // dist sym 0 (distance 1, 0 extra bits)
            let no_eob_bytes = (nbits as usize).div_ceil(8);
            let fixed_lz77_no_eob = bits.to_le_bytes();
            let fixed_lz77_no_eob = &fixed_lz77_no_eob[..no_eob_bytes];
            push_msb(0, 7, &mut bits, &mut nbits); // sym 256 (EOB)
            let nbytes = (nbits as usize).div_ceil(8);
            let fixed_lz77 = bits.to_le_bytes();
            let fixed_lz77 = &fixed_lz77[..nbytes];
            assert_eq!(inflate(fixed_lz77, 16), Ok(b"aaaa".to_vec()));

            // 3. Output limit check inside Huffman symbol loop (`codes`): both streams lack EOB
            //    so without the inner check they would reach EOF and return `BGZF_DEFLATE_TRUNCATED`.
            let hello_no_eob = &[0xcb, 0x48, 0xcd, 0xc9, 0xc9];
            assert_eq!(inflate(hello_no_eob, 16), Err("BGZF_DEFLATE_TRUNCATED"));
            assert_eq!(inflate(hello_no_eob, 3), Err("BGZF_BLOCK_OVERSIZE"));
            assert_eq!(
                inflate(fixed_lz77_no_eob, 16),
                Err("BGZF_DEFLATE_TRUNCATED")
            );
            assert_eq!(inflate(fixed_lz77_no_eob, 3), Err("BGZF_BLOCK_OVERSIZE"));
        }

        #[test]
        fn refuses_invalid_lit_286_distance_30_and_undecodable_code() {
            // Fixed Huffman: BFINAL=1, BTYPE=01 (LSB header bits), Huffman codes MSB-first.
            let mut bits = 0u32;
            let mut nbits = 0u32;
            let push_lsb = |val: u32, width: u32, b: &mut u32, n: &mut u32| {
                *b |= (val & ((1 << width) - 1)) << *n;
                *n += width;
            };
            let push_msb = |val: u32, width: u32, b: &mut u32, n: &mut u32| {
                for i in (0..width).rev() {
                    *b |= ((val >> i) & 1) << *n;
                    *n += 1;
                }
            };
            // Case 1: fixed Huffman literal symbol 286 (8-bit code 198 = 0b11000110 MSB-first).
            push_lsb(1, 1, &mut bits, &mut nbits);
            push_lsb(1, 2, &mut bits, &mut nbits);
            push_msb(198, 8, &mut bits, &mut nbits);
            let bad_lit = bits.to_le_bytes();
            assert_eq!(inflate(&bad_lit[..2], 16), Err("BGZF_DEFLATE_CODE"));

            // Case 2: fixed Huffman sym 257 (7-bit code 1) followed by dist sym 30 (5-bit code 30).
            bits = 0;
            nbits = 0;
            push_lsb(1, 1, &mut bits, &mut nbits);
            push_lsb(1, 2, &mut bits, &mut nbits);
            push_msb(1, 7, &mut bits, &mut nbits);
            push_msb(30, 5, &mut bits, &mut nbits);
            let bad_dist30 = bits.to_le_bytes();
            assert_eq!(inflate(&bad_dist30[..2], 16), Err("BGZF_DEFLATE_DISTANCE"));

            // Case 3: undecodable code in `Huffman::decode` (single-symbol table fed all 1-bits).
            let single = Huffman::new(&[1], true, false).expect("single");
            let mut r = BitReader {
                data: &[0xFF, 0xFF],
                pos: 0,
                buf: 0,
                cnt: 0,
            };
            assert_eq!(single.decode(None, &mut r), Err("BGZF_DEFLATE_CODE"));
        }

        #[test]
        fn refuses_dynamic_table_missing_eob_symbol_256() {
            // Build a dynamic block (HLIT=257, HDIST=1, HCLEN=19) whose cl table assigns
            // length 1 to symbols 18 and 1 (complete), then emits 18 (repeat 0 x 138),
            // 18 (repeat 0 x 120) -> 258 zeros (symbol 256 has length 0 -> BGZF_DEFLATE_TABLE).
            let mut buf = Vec::<u8>::new();
            let mut cur = 0u32;
            let mut cnt = 0u32;
            let mut push = |val: u32, w: u32| {
                cur |= (val & ((1 << w) - 1)) << cnt;
                cnt += w;
                while cnt >= 8 {
                    buf.push((cur & 0xFF) as u8);
                    cur >>= 8;
                    cnt -= 8;
                }
            };
            push(1, 1); // BFINAL=1
            push(2, 2); // BTYPE=10 (dynamic)
            push(0, 5); // HLIT = 257
            push(0, 5); // HDIST = 1
            push(15, 4); // HCLEN = 19
                         // CODE_LENGTH_ORDER: [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
                         // Give sym 1 (index 17) len 1 -> code 0; sym 18 (index 2) len 1 -> code 1.
            for &sym in &CODE_LENGTH_ORDER {
                push(u32::from(sym == 1 || sym == 18), 3);
            }
            // Emit sym 1 (len=1 for literal 0 -> code 0), then sym 18 (code 1) x 138 (127+11),
            // then sym 18 (code 1) x 119 (108+11): total 1 + 138 + 119 = 258 lengths, lengths[256] == 0.
            push(0, 1);
            push(1, 1);
            push(127, 7);
            push(1, 1);
            push(108, 7);
            if cnt > 0 {
                buf.push(cur as u8);
            }
            assert_eq!(inflate(&buf, 16), Err("BGZF_DEFLATE_TABLE"));
        }

        #[test]
        fn refuses_backref_distance_past_output_start() {
            // BFINAL=1, BTYPE=01 (fixed), sym 257 (len 3: 0000001 MSB-first), dist 0 (d=1: 00000), EOB (0000000).
            let bad_dist = [0x03, 0x02, 0x00];
            assert_eq!(inflate(&bad_dist, 16), Err("BGZF_DEFLATE_DISTANCE"));
        }

        /// The plain RFC 1951 decoder: one byte loaded at a time, one bit per step.
        mod bit_by_bit {
            use super::super::*;

            struct Reader<'a> {
                data: &'a [u8],
                pos: usize,
                buf: u32,
                cnt: u32,
            }

            impl Reader<'_> {
                fn take(&mut self, n: u32) -> Result<u32, Rule> {
                    while self.cnt < n {
                        let byte = *self.data.get(self.pos).ok_or("BGZF_DEFLATE_TRUNCATED")?;
                        self.pos += 1;
                        self.buf |= u32::from(byte) << self.cnt;
                        self.cnt += 8;
                    }
                    let value = self.buf & ((1u32 << n) - 1);
                    self.buf >>= n;
                    self.cnt -= n;
                    Ok(value)
                }

                fn stored(&mut self, out: &mut Vec<u8>) -> Result<(), Rule> {
                    (self.buf, self.cnt) = (0, 0);
                    let mut bytes = |n: usize| {
                        let slice = self.data.get(self.pos..self.pos + n);
                        self.pos += n;
                        slice.ok_or("BGZF_DEFLATE_TRUNCATED")
                    };
                    let h = bytes(4)?;
                    let len = u16::from_le_bytes([h[0], h[1]]);
                    if u16::from_le_bytes([h[2], h[3]]) != !len {
                        return Err("BGZF_DEFLATE_STORED_LEN");
                    }
                    out.extend_from_slice(bytes(usize::from(len))?);
                    Ok(())
                }

                fn symbol(&mut self, table: &Huffman) -> Result<u16, Rule> {
                    let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
                    for len in 1..16 {
                        code |= self.take(1)? as i32;
                        let count = i32::from(table.counts[len]);
                        if code - count < first {
                            return Ok(table.symbols[(index + code - first) as usize]);
                        }
                        index += count;
                        first = (first + count) << 1;
                        code <<= 1;
                    }
                    Err("BGZF_DEFLATE_CODE")
                }

                fn dynamic(&mut self) -> Result<(Huffman, Huffman), Rule> {
                    let hlit = self.take(5)? as usize + 257;
                    let hdist = self.take(5)? as usize + 1;
                    let hclen = self.take(4)? as usize + 4;
                    if hlit > 286 || hdist > 30 {
                        return Err("BGZF_DEFLATE_TABLE");
                    }
                    let mut cl_lengths = [0u8; 19];
                    for &slot in &CODE_LENGTH_ORDER[..hclen] {
                        cl_lengths[slot] = self.take(3)? as u8;
                    }
                    let cl = Huffman::new(&cl_lengths, false, false)?;
                    let mut lengths: Vec<u8> = Vec::new();
                    while lengths.len() < hlit + hdist {
                        let (value, n) = match self.symbol(&cl)? {
                            sym @ 0..=15 => (sym as u8, 1),
                            16 => {
                                let prev = *lengths.last().ok_or("BGZF_DEFLATE_TABLE")?;
                                (prev, 3 + self.take(2)? as usize)
                            }
                            17 => (0, 3 + self.take(3)? as usize),
                            _ => (0, 11 + self.take(7)? as usize),
                        };
                        repeat(&mut lengths, value, n, hlit + hdist)?;
                    }
                    if lengths[256] == 0 {
                        return Err("BGZF_DEFLATE_TABLE");
                    }
                    Ok((
                        Huffman::new(&lengths[..hlit], true, false)?,
                        Huffman::new(&lengths[hlit..], true, true)?,
                    ))
                }

                fn back_reference(
                    &mut self,
                    out: &mut Vec<u8>,
                    dist: &Huffman,
                    sym: u16,
                ) -> Result<(), Rule> {
                    let at = usize::from(sym - 257);
                    let extra = self.take(u32::from(LEN_EXTRA[at]))?;
                    let len = usize::from(LEN_BASE[at]) + extra as usize;
                    let at = usize::from(self.symbol(dist)?);
                    if at >= DIST_BASE.len() {
                        return Err("BGZF_DEFLATE_DISTANCE");
                    }
                    let extra = self.take(u32::from(DIST_EXTRA[at]))?;
                    let d = usize::from(DIST_BASE[at]) + extra as usize;
                    if d > out.len() {
                        return Err("BGZF_DEFLATE_DISTANCE");
                    }
                    for _ in 0..len {
                        out.push(out[out.len() - d]);
                    }
                    Ok(())
                }

                fn codes(
                    &mut self,
                    out: &mut Vec<u8>,
                    (lit, dist): (Huffman, Huffman),
                    limit: usize,
                ) -> Result<(), Rule> {
                    loop {
                        match self.symbol(&lit)? {
                            sym @ 0..=255 => out.push(sym as u8),
                            256 => return Ok(()),
                            sym @ 257..=285 => self.back_reference(out, &dist, sym)?,
                            _ => return Err("BGZF_DEFLATE_CODE"),
                        }
                        if out.len() > limit {
                            return Err("BGZF_BLOCK_OVERSIZE");
                        }
                    }
                }
            }

            pub fn inflate(data: &[u8], limit: usize) -> Result<Vec<u8>, Rule> {
                inflate_counting(data, limit).map(|(out, _)| out)
            }

            /// The payload and how many bits of `data` came before the padding.
            pub fn inflate_counting(data: &[u8], limit: usize) -> Result<(Vec<u8>, usize), Rule> {
                let mut reader = Reader {
                    data,
                    pos: 0,
                    buf: 0,
                    cnt: 0,
                };
                let mut out = Vec::new();
                loop {
                    let last = reader.take(1)? == 1;
                    match reader.take(2)? {
                        0 => reader.stored(&mut out)?,
                        1 => reader.codes(&mut out, fixed_tables()?, limit)?,
                        2 => {
                            let tables = reader.dynamic()?;
                            reader.codes(&mut out, tables, limit)?;
                        }
                        _ => return Err("BGZF_DEFLATE_BLOCK_TYPE"),
                    }
                    if out.len() > limit {
                        return Err("BGZF_BLOCK_OVERSIZE");
                    }
                    if last {
                        if reader.pos != reader.data.len() {
                            return Err("BGZF_DEFLATE_TRAILING");
                        }
                        return Ok((out, 8 * reader.pos - reader.cnt as usize));
                    }
                }
            }
        }

        /// Seeded xorshift values below `bound`.
        fn generator() -> impl FnMut(usize) -> usize {
            let mut state = 0x9E37_79B9_7F4A_7C15_u64;
            move |bound| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % bound as u64) as usize
            }
        }

        /// Writes one block after the other, each starting at the bit where the last
        /// one ended.
        #[derive(Default)]
        struct Blocks {
            out: Vec<u8>,
            bits: usize,
        }

        impl Blocks {
            fn bit(&mut self, bit: u8) {
                if self.bits % 8 == 0 {
                    self.out.push(0);
                }
                self.out[self.bits / 8] |= (bit & 1) << (self.bits % 8);
                self.bits += 1;
            }

            /// Adds the only block of `stream`, as one that is not the last.
            fn huffman(&mut self, stream: &[u8]) {
                let counted = bit_by_bit::inflate_counting(stream, 65_536);
                self.bit(0);
                for at in 1..counted.expect("a valid stream").1 {
                    self.bit(stream[at / 8] >> (at % 8));
                }
            }

            /// Adds a stored block. An empty one is what a sync flush writes.
            fn stored(&mut self, payload: &[u8]) {
                (0..3).for_each(|_| self.bit(0));
                let mut block = Vec::new();
                stored_block(&mut block, payload);
                self.out.extend_from_slice(&block[1..]);
                self.bits = 8 * self.out.len();
            }

            fn finish(mut self) -> Vec<u8> {
                // An empty fixed block that is the last one.
                for bit in [1, 1, 0, 0, 0, 0, 0, 0, 0, 0] {
                    self.bit(bit);
                }
                self.out
            }
        }

        /// Streams of many blocks of `step` payload bytes, with and without a sync
        /// flush after each.
        fn many_block_streams(
            payload: &[u8],
            next: &mut impl FnMut(usize) -> usize,
        ) -> Vec<Vec<u8>> {
            use crate::deflate_encode::{deflate_compress, deflate_fixed};
            let mut streams = Vec::new();
            for step in [0, 1, 4, 16, 64, 256, 4096] {
                let pieces =
                    || (0..payload.len() / step.max(1)).map(|i| &payload[i * step..][..step]);
                for flush in [false, true] {
                    let (mut fixed, mut dynamic, mut mixed) =
                        (Blocks::default(), Blocks::default(), Blocks::default());
                    for piece in pieces().take(12) {
                        fixed.huffman(&deflate_fixed(piece));
                        dynamic.huffman(&deflate_compress(piece));
                        match next(3) {
                            0 => mixed.stored(piece),
                            1 => mixed.huffman(&deflate_fixed(piece)),
                            _ => mixed.huffman(&deflate_compress(piece)),
                        }
                        if flush {
                            for blocks in [&mut fixed, &mut dynamic, &mut mixed] {
                                blocks.stored(&[]);
                            }
                        }
                    }
                    streams.extend([fixed, dynamic, mixed].map(Blocks::finish));
                }
            }
            // Dynamic blocks that end before, at and after `BYTES_BEFORE_LOOKUP`.
            let mut growing = Blocks::default();
            for len in 0..3 * BYTES_BEFORE_LOOKUP {
                let noise: Vec<u8> = (0..len).map(|_| next(256) as u8).collect();
                growing.huffman(&deflate_compress(&noise));
            }
            streams.push(growing.finish());
            streams
        }

        /// Valid streams of every block type, small and large, with one block and
        /// with many.
        fn valid_streams(next: &mut impl FnMut(usize) -> usize) -> Vec<Vec<u8>> {
            let mut payloads = vec![Vec::new(), vec![b'x'], vec![b'x'; 60_000]];
            for (len, distinct) in [(300, 4), (3000, 4), (3000, 90), (20_000, 256)] {
                payloads.push((0..len).map(|_| next(distinct) as u8).collect());
            }
            // Skewed bytes: a few are common and many are rare, which gives long codes.
            let skewed = (0..30_000).map(|_| (0..5).fold(255, |m, _| next(m + 1)) as u8);
            payloads.push(skewed.collect());
            let mut rows = Vec::new();
            for i in 0..600 {
                let (pos, qual) = (1000 + 37 * i, next(100));
                rows.extend_from_slice(format!("chr1\t{pos}\trs{i}\tA\tG\t{qual}\n").as_bytes());
            }
            let mut streams = many_block_streams(&rows, next);
            streams.push(dynamic_fastq_vector().1.to_vec());
            streams.push(SYNC_FLUSH_VECTOR.to_vec());
            payloads.push(rows);
            for payload in &payloads {
                streams.push(crate::deflate_encode::deflate_fixed(payload));
                streams.push(crate::deflate_encode::deflate_compress(payload));
                let mut plain = vec![0x00]; // a stored block that is not the last one
                stored_block(&mut plain, payload);
                plain.remove(1);
                plain.extend(streams.last().expect("just pushed"));
                streams.push(plain);
            }
            streams
        }

        fn assert_same(data: &[u8], limit: usize) -> Result<Vec<u8>, Rule> {
            let got = inflate(data, limit);
            // Not `assert_eq!`: a failure would print two whole payloads.
            assert!(
                got == bit_by_bit::inflate(data, limit),
                "{:?} for {} bytes, limit {limit}",
                got.as_ref().map(Vec::len),
                data.len()
            );
            got
        }

        /// Made by Python's zlib: `zlib.compressobj(6, zlib.DEFLATED, -15)` over six rows
        /// of text, with `flush(zlib.Z_SYNC_FLUSH)` after every 16 bytes.
        const SYNC_FLUSH_VECTOR: &[u8] = &[
            74, 206, 40, 50, 228, 52, 52, 48, 48, 224, 44, 42, 54, 224, 116, 228, 4, 0, 0, 0, 255,
            255, 114, 231, 74, 134, 136, 24, 155, 3, 69, 12, 57, 1, 0, 0, 0, 255, 255, 66, 18, 49,
            55, 1, 138, 0, 0, 0, 0, 255, 255, 50, 66, 18, 1, 2, 78, 0, 0, 0, 0, 255, 255, 42, 42,
            54, 70, 22, 49, 1, 0, 0, 0, 255, 255, 178, 0, 138, 152, 32, 137, 0, 0, 0, 0, 255, 255,
            50, 180, 48, 5, 138, 152, 130, 69, 0, 0, 0, 0, 255, 255, 3, 0,
        ];

        #[test]
        fn stream_with_sync_flushes_decodes() {
            let rows = (0..6).map(|i| format!("chr1\t{}\trs{i}\tA\tG\n", 1000 + 37 * i));
            let expected = rows.collect::<String>().into_bytes();
            assert_eq!(inflate(SYNC_FLUSH_VECTOR, 200), Ok(expected));
        }

        #[test]
        fn lookup_decoder_agrees_with_bit_by_bit_on_valid_streams() {
            let mut next = generator();
            for stream in valid_streams(&mut next) {
                let payload = assert_same(&stream, 130_000).expect("a valid stream");
                assert_same(&stream, payload.len()).expect("exactly at the limit");
                if let Some(short) = payload.len().checked_sub(1) {
                    let refused = assert_same(&stream, short);
                    assert_eq!(refused, Err("BGZF_BLOCK_OVERSIZE"));
                }
            }
        }

        #[test]
        fn lookup_decoder_agrees_with_bit_by_bit_on_damaged_streams() {
            let mut next = generator();
            let mut rules = std::collections::BTreeSet::new();
            let mut check = |data: &[u8]| {
                if let Err(rule) = assert_same(data, 65_536) {
                    rules.insert(rule);
                }
            };
            for stream in valid_streams(&mut next) {
                // Every cut near both ends, and some in between.
                let cuts = (0..stream.len())
                    .filter(|&at| at < 40 || at + 40 > stream.len() || next(stream.len()) < 30);
                for cut in cuts.collect::<Vec<_>>() {
                    check(&stream[..cut]);
                }
                for extra in 1..12 {
                    check(&[&stream[..], &vec![0; extra]].concat());
                }
                for round in 0..120 {
                    let mut bad = stream.clone();
                    // Half the flips hit the header, where the tables are.
                    let span = if round % 2 == 0 { 100 } else { bad.len() };
                    let at = next(span.min(bad.len()));
                    bad[at] ^= 1 << next(8);
                    check(&bad);
                }
            }
            for _ in 0..3000 {
                let noise: Vec<u8> = (0..next(900)).map(|_| next(256) as u8).collect();
                check(&noise);
            }
            assert_eq!(
                rules.into_iter().collect::<Vec<_>>(),
                [
                    "BGZF_BLOCK_OVERSIZE",
                    "BGZF_DEFLATE_BLOCK_TYPE",
                    "BGZF_DEFLATE_CODE",
                    "BGZF_DEFLATE_DISTANCE",
                    "BGZF_DEFLATE_STORED_LEN",
                    "BGZF_DEFLATE_TABLE",
                    "BGZF_DEFLATE_TRAILING",
                    "BGZF_DEFLATE_TRUNCATED",
                ],
                "every refusal of the decoder was compared"
            );
        }

        #[test]
        fn refuses_output_over_limit() {
            let mut packed = Vec::new();
            stored_block(&mut packed, b"abc");
            assert_eq!(inflate(&packed, 2), Err("BGZF_BLOCK_OVERSIZE"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn refusal(bytes: &[u8]) -> &'static str {
        decompress(bytes).expect_err("expected a refusal").rule
    }

    /// A single block with caller-chosen CDATA, CRC and ISIZE.
    fn block(cdata: &[u8], crc: u32, isize: u32) -> Vec<u8> {
        let total = FIXED_LEN + 6 + cdata.len() + TRAILER_LEN;
        let bsize = u16::try_from(total - 1).expect("small test block");
        let mut out = header(bsize).to_vec();
        out.extend_from_slice(cdata);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&isize.to_le_bytes());
        out
    }

    /// Start of the EOF block in a file written by `compress`.
    fn data_end(file: &[u8]) -> usize {
        file.len() - EOF_BLOCK.len()
    }

    #[test]
    fn empty_payload_is_only_the_eof_block() {
        assert_eq!(compress(&[]), EOF_BLOCK.to_vec());
        assert_eq!(decompress(&EOF_BLOCK), Ok(Vec::new()));
    }

    #[test]
    fn eof_block_is_the_standard_28_bytes() {
        assert_eq!(EOF_BLOCK[..18], header(27));
        assert_eq!(EOF_BLOCK[18..], [3, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc_table(), CRC_TABLE);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    /// The CRC by its definition: one bit at a time.
    fn crc32_reference(data: &[u8]) -> u32 {
        !data.iter().fold(!0u32, |c, &b| {
            (0..8).fold(c ^ u32::from(b), |c, _| {
                (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())
            })
        })
    }

    #[test]
    fn crc32_matches_the_bitwise_definition_at_every_length() {
        let data: Vec<u8> = (0..300u32).map(|i| (i * i * 31 + i / 7) as u8).collect();
        for start in 0..17 {
            for end in start..data.len() {
                let part = &data[start..end];
                assert_eq!(crc32(part), crc32_reference(part), "{start}..{end}");
            }
        }
        assert_eq!(crc32(&[0xFF; 100]), crc32_reference(&[0xFF; 100]));
    }

    #[test]
    fn hand_built_fixed_huffman_block_reads_back() {
        let mut file = block(&[0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00], 0x3610_a686, 5);
        file.extend_from_slice(&EOF_BLOCK);
        assert_eq!(decompress(&file), Ok(b"hello".to_vec()));

        // Multi-DEFLATE-block (BFINAL=0 stored "ab" + BFINAL=1 fixed "hello") inside one BGZF block.
        let mut multi = vec![0x00, 0x02, 0x00, 0xfd, 0xff, b'a', b'b'];
        multi.extend_from_slice(&[0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00]);
        let mut bgzf_multi = block(&multi, crc32(b"abhello"), 7);
        bgzf_multi.extend_from_slice(&EOF_BLOCK);
        assert_eq!(decompress(&bgzf_multi), Ok(b"abhello".to_vec()));
    }

    #[test]
    fn blocks_are_capped_at_65280_payload_bytes() {
        let payload = vec![7u8; WRITE_PAYLOAD + 1];
        let packed = compress(&payload);
        assert_eq!(packed[16..18], 65_310u16.to_le_bytes());
        assert_eq!(packed.len(), 65_311 + 32 + EOF_BLOCK.len());
        assert_eq!(decompress(&packed), Ok(payload));
    }

    #[test]
    fn refuses_bad_magic() {
        let mut file = compress(b"abc");
        file[1] = 0;
        assert_eq!(refusal(&file), "BGZF_MAGIC");
    }

    #[test]
    fn refuses_extra_field_without_bc_subfield() {
        let mut file = compress(b"abc");
        file[12] = b'X';
        assert_eq!(refusal(&file), "BGZF_EXTRA_SUBFIELD");
    }

    #[test]
    fn refuses_bc_subfield_with_wrong_length() {
        let mut file = compress(b"abc");
        file[14] = 3;
        assert_eq!(refusal(&file), "BGZF_EXTRA_SUBFIELD");
        // In-bounds BC subfield whose body is 3 bytes (not 2) hits the `_ =>` arm in `extra_bsize`.
        let extra_bad_len = [b'B', b'C', 3, 0, 1, 2, 3];
        assert_eq!(extra_bsize(&extra_bad_len), Err("BGZF_EXTRA_SUBFIELD"));
    }

    #[test]
    fn skips_non_bc_extra_subfields_before_bc() {
        // Build a BGZF block with XLEN=12: 6-byte `XX` subfield (SLEN=2) followed by 6-byte `BC`.
        let cdata = [0x01, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c'];
        let xlen: u16 = 12;
        let total = FIXED_LEN + usize::from(xlen) + cdata.len() + TRAILER_LEN;
        let bsize = (total - 1) as u16;
        let [xlo, xhi] = xlen.to_le_bytes();
        let [blo, bhi] = bsize.to_le_bytes();
        let mut file = vec![
            0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, xlo, xhi, b'X', b'X', 2, 0, 0xDE, 0xAD,
            b'B', b'C', 2, 0, blo, bhi,
        ];
        file.extend_from_slice(&cdata);
        file.extend_from_slice(&crc32(b"abc").to_le_bytes());
        file.extend_from_slice(&3u32.to_le_bytes());
        file.extend_from_slice(&EOF_BLOCK);
        assert_eq!(decompress(&file), Ok(b"abc".to_vec()));
    }

    /// Builds a single BGZF block with caller-chosen FLG, optional post-XLEN header bytes, and EOF.
    fn flagged_block(flg: u8, opt_hdr: &[u8]) -> Vec<u8> {
        let cdata = [0x01, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c'];
        let total = FIXED_LEN + 6 + opt_hdr.len() + cdata.len() + TRAILER_LEN;
        let [blo, bhi] = ((total - 1) as u16).to_le_bytes();
        let hdr = [
            0x1f, 0x8b, 0x08, flg, 0, 0, 0, 0, 0, 0xff, 6, 0, b'B', b'C', 2, 0, blo, bhi,
        ];
        [
            &hdr[..],
            opt_hdr,
            &cdata,
            &crc32(b"abc").to_le_bytes(),
            &3u32.to_le_bytes(),
            &EOF_BLOCK,
        ]
        .concat()
    }

    #[test]
    fn accepts_legal_gzip_flg_combinations_with_fextra_and_refuses_illegal_flg() {
        for (flg, opt) in [
            (0x05, &[][..]),
            (0x06, &[0x12, 0x34][..]),
            (0x0c, &b"file.txt\0"[..]),
            (0x14, &b"note\0"[..]),
            (0x1f, &b"f\0c\0\xAA\xBB"[..]),
        ] {
            let file = flagged_block(flg, opt);
            assert_eq!(decompress(&file), Ok(b"abc".to_vec()), "flg={flg:#04x}");
        }
        for bad_flg in [0x00, 0x08, 0x24, 0x44, 0x84] {
            let mut file = compress(b"abc");
            file[3] = bad_flg;
            assert_eq!(refusal(&file), "BGZF_MAGIC", "bad_flg={bad_flg:#04x}");
        }
        for (flg, opt) in [
            (0x0c, &b"no_nul"[..]),
            (0x14, &b"no_nul"[..]),
            (0x06, &[0x12][..]),
        ] {
            let mut file = flagged_block(flg, opt);
            let tight = ((FIXED_LEN + 6 + opt.len() + TRAILER_LEN - 1) as u16).to_le_bytes();
            file[16..18].copy_from_slice(&tight);
            let mut bad = file[..FIXED_LEN + 6 + opt.len() + TRAILER_LEN].to_vec();
            bad.extend_from_slice(&EOF_BLOCK);
            assert_eq!(refusal(&bad), "BGZF_BLOCK_SIZE", "flg={flg:#04x}");
        }
        let fname = flagged_block(0x0c, b"file.txt\0");
        assert_eq!(refusal(&fname[..22]), "BGZF_TRUNCATED");
    }

    #[test]
    fn refuses_bsize_too_small_for_the_block() {
        let mut file = compress(b"abc");
        file[16] = 5;
        file[17] = 0;
        assert_eq!(refusal(&file), "BGZF_BLOCK_SIZE");
    }

    #[test]
    fn refuses_bad_crc() {
        let mut file = compress(b"abc");
        let end = data_end(&file);
        file[end - 8] ^= 0xFF;
        assert_eq!(refusal(&file), "BGZF_CRC");
    }

    #[test]
    fn refuses_bad_isize() {
        let mut file = compress(b"abc");
        let end = data_end(&file);
        file[end - 4] ^= 1;
        assert_eq!(refusal(&file), "BGZF_ISIZE");
    }

    #[test]
    fn dynamic_huffman_bgzf_block_reads_back() {
        let (expected, stream, crc) = deflate::tests::dynamic_fastq_vector();
        let mut file = block(stream, crc, expected.len() as u32);
        file.extend_from_slice(&EOF_BLOCK);
        assert_eq!(decompress(&file), Ok(expected));
    }

    #[test]
    fn virtual_offset_pack_unpack_and_bounds() {
        let vo = VirtualOffset::pack(0x1234_5678_9ABC, 0xBEEF).expect("48-bit coffset fits");
        assert_eq!(vo.coffset(), 0x1234_5678_9ABC);
        assert_eq!(vo.uoffset(), 0xBEEF);
        assert_eq!(VirtualOffset::from_raw(vo.raw()), vo);
        assert_eq!(
            VirtualOffset::pack(MAX_COFFSET, u16::MAX).map(|v| v.raw()),
            Some(u64::MAX)
        );
        assert_eq!(VirtualOffset::pack(MAX_COFFSET + 1, 0), None);
    }

    #[test]
    fn decompress_with_blocks_reports_compressed_offsets() {
        let payload = vec![b'A'; WRITE_PAYLOAD + 17];
        let packed = compress(&payload);
        let (out, spans) = decompress_with_blocks(&packed).expect("valid multi-block BGZF");
        assert_eq!(out, payload);
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].coffset, 0);
        assert_eq!(spans[0].uncompressed_len, WRITE_PAYLOAD);
        assert_eq!(spans[1].coffset, spans[0].compressed_len);
        assert_eq!(spans[1].uncompressed_len, 17);
        assert_eq!(spans[2].coffset, spans[1].coffset + spans[1].compressed_len);
        assert_eq!(spans[2].compressed_len, EOF_BLOCK.len());
        assert_eq!(spans[2].uncompressed_len, 0);
    }

    #[test]
    fn refuses_non_canonical_empty_eof_block_and_trailing_cdata() {
        // Non-canonical empty block (MTIME=1 instead of 0) is refused as BGZF_EOF_MISSING.
        let mut file = compress(b"abc");
        let eof_start = data_end(&file);
        file[eof_start + 4] = 1;
        assert_eq!(refusal(&file), "BGZF_EOF_MISSING");

        // Non-canonical empty stored DEFLATE block (5 bytes instead of 2-byte fixed empty) is refused.
        let mut alt = compress(b"abc")[..eof_start].to_vec();
        alt.extend_from_slice(&block(&[0x01, 0x00, 0x00, 0xFF, 0xFF], 0, 0));
        assert_eq!(refusal(&alt), "BGZF_EOF_MISSING");

        // Trailing garbage byte inside CDATA after BFINAL is refused as BGZF_DEFLATE_TRAILING.
        let mut junk = block(&[0x03, 0x00, 0xAA], 0, 0);
        junk.extend_from_slice(&EOF_BLOCK);
        assert_eq!(refusal(&junk), "BGZF_DEFLATE_TRAILING");
    }

    #[test]
    fn refuses_oversized_block() {
        let mut file = compress(b"abc");
        let end = data_end(&file);
        file[end - 4..end].copy_from_slice(&65_537u32.to_le_bytes());
        assert_eq!(refusal(&file), "BGZF_BLOCK_OVERSIZE");
    }

    #[test]
    fn refuses_corrupt_deflate_data_by_its_rule() {
        let file = block(&[0x07], 0, 0);
        assert_eq!(refusal(&file), "BGZF_DEFLATE_BLOCK_TYPE");
    }

    #[test]
    fn refuses_truncated_block_and_names_its_offset() {
        let file = compress(b"abc");
        // Shorter than 12-byte fixed header (`bytes.get(..FIXED_LEN)` arm).
        let short_hdr = &file[..4];
        assert_eq!(refusal(short_hdr), "BGZF_TRUNCATED");
        assert_eq!(decompress(short_hdr).expect_err("short hdr").offset, 0);

        // Truncated inside XLEN extra field (`bytes.get(FIXED_LEN..FIXED_LEN + xlen)` arm).
        let short_xlen = &file[..FIXED_LEN + 2];
        assert_eq!(refusal(short_xlen), "BGZF_TRUNCATED");
        assert_eq!(decompress(short_xlen).expect_err("short xlen").offset, 0);

        // Truncated inside block body past extra field.
        let cut = &file[..20];
        assert_eq!(refusal(cut), "BGZF_TRUNCATED");
        assert_eq!(decompress(cut).expect_err("truncated").offset, 0);

        // Truncated inside trailing EOF block names the second block's offset.
        let eof_cut = &file[..file.len() - 1];
        assert_eq!(refusal(eof_cut), "BGZF_TRUNCATED");
        assert_eq!(
            decompress(eof_cut).expect_err("truncated eof").offset,
            data_end(&file)
        );
    }

    #[test]
    fn refuses_missing_eof_block() {
        let file = compress(b"abc");
        assert_eq!(refusal(&file[..data_end(&file)]), "BGZF_EOF_MISSING");
        assert_eq!(refusal(&[]), "BGZF_EOF_MISSING");
    }

    #[test]
    fn display_names_rule_and_offset() {
        let e = BgzfError {
            offset: 7,
            rule: "BGZF_CRC",
        };
        assert_eq!(
            e.to_string(),
            "BIO_ERR_BGZF_CRC: byte offset 7 is not valid BGZF"
        );
    }

    #[test]
    fn compress_matches_canonical_golden_bytes() {
        let mut expected_abc = vec![
            0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 6, 0, b'B', b'C', 2, 0, 33, 0, 0x01, 0x03,
            0x00, 0xfc, 0xff, b'a', b'b', b'c', 0xc2, 0x41, 0x24, 0x35, 0x03, 0x00, 0x00, 0x00,
        ];
        expected_abc.extend_from_slice(&EOF_BLOCK);
        assert_eq!(compress(b"abc"), expected_abc);

        let mut expected_hello = vec![
            0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 6, 0, b'B', b'C', 2, 0, 35, 0, 0x01, 0x05,
            0x00, 0xfa, 0xff, b'h', b'e', b'l', b'l', b'o', 0x86, 0xa6, 0x10, 0x36, 0x05, 0x00,
            0x00, 0x00,
        ];
        expected_hello.extend_from_slice(&EOF_BLOCK);
        assert_eq!(compress(b"hello"), expected_hello);
    }

    /// Bytes with no structure for an encoder to use.
    fn noise(len: usize) -> Vec<u8> {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut byte = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 56) as u8
        };
        (0..len).map(|_| byte()).collect()
    }

    /// Text in the shape of BED rows.
    fn rows(len: usize) -> Vec<u8> {
        let rows = (0..).flat_map(|i| format!("chr1\t{}\t{}\n", i * 37, i * 37 + 25).into_bytes());
        rows.take(len).collect()
    }

    /// Checks every byte of framing around `payload`'s compressed form, walking the
    /// file by BSIZE alone, and returns the blocks.
    fn check_deflate(payload: &[u8]) -> Vec<BlockSpan> {
        let file = compress_deflate(payload);
        assert_eq!(file, compress_deflate(payload), "same input, same bytes");
        let mut at = 0;
        let mut chunks = payload.chunks(65_280);
        while at < file.len() - EOF_BLOCK.len() {
            let total = usize::from(u16::from_le_bytes([file[at + 16], file[at + 17]])) + 1;
            let chunk = chunks.next().expect("one block per slice");
            assert!(total <= 18 + 5 + chunk.len() + 8, "block of {total} bytes");
            let trailer = &file[at + total - 8..at + total];
            assert_eq!(le32(trailer), crc32(chunk), "CRC32");
            assert_eq!(le32(&trailer[4..]) as usize, chunk.len(), "ISIZE");
            at += total;
        }
        assert_eq!(chunks.next(), None);
        assert_eq!(file[at..], EOF_BLOCK, "the last block is the EOF block");
        let (back, spans) = decompress_with_blocks(&file).expect("valid BGZF");
        assert!(back == payload, "round trip");
        let empty = spans.iter().filter(|s| s.uncompressed_len == 0).count();
        assert_eq!(empty, 1, "one EOF block");
        spans
    }

    #[test]
    fn deflate_of_nothing_is_only_the_eof_block() {
        assert_eq!(compress_deflate(&[]), EOF_BLOCK);
        assert_eq!(check_deflate(&[]).len(), 1);
    }

    #[test]
    fn deflate_stores_incompressible_blocks() {
        let payload = noise(65_280 + 100);
        // Every slice falls back, so the file is the stored file.
        assert!(compress_deflate(&payload) == compress(&payload));
        let spans = check_deflate(&payload);
        assert_eq!(spans[0].compressed_len, 65_311);
    }

    #[test]
    fn deflate_splits_exactly_at_65280_bytes() {
        let lens = |n: usize| {
            let spans = check_deflate(&rows(n));
            let lens = spans.iter().map(|s| s.uncompressed_len);
            lens.collect::<Vec<_>>()
        };
        assert_eq!(lens(65_279), [65_279, 0]);
        assert_eq!(lens(65_280), [65_280, 0]);
        assert_eq!(lens(65_281), [65_280, 1, 0]);
        assert_eq!(lens(130_560), [65_280, 65_280, 0]);
    }

    #[test]
    fn deflate_shrinks_text() {
        let payload = rows(200_000);
        check_deflate(&payload);
        let len = compress_deflate(&payload).len();
        assert!(len < payload.len() / 3, "{len} of {}", payload.len());
    }

    #[test]
    fn deflate_matches_golden_bytes() {
        // A payload shorter than the code tables is stored.
        assert_eq!(compress_deflate(b"hello"), compress(b"hello"));
        // Pins the Huffman codes and the LZ77 choices across hosts.
        assert_eq!(crc32(&compress_deflate(&rows(200_000))), 3_075_866_044);
    }

    #[test]
    fn deflate_virtual_offsets_seek_to_the_right_byte() {
        let payload = [rows(100_000), noise(70_000)].concat();
        let file = compress_deflate(&payload);
        let index = crate::gzi::Gzi::from_bgzf(&file).expect("indexable");
        for at in [0, 1, 65_279, 65_280, 65_281, 130_559, 130_560, 169_999] {
            let offset = index.locate(at as u64).expect("inside the payload");
            let tail = decompress(&file[offset.coffset() as usize..]).expect("a block start");
            let tail = &tail[usize::from(offset.uoffset())..];
            assert!(tail == &payload[at..], "seek to {at}");
        }
    }

    const THREADS: [usize; 3] = [1, 2, 16];

    fn threads(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).expect("at least one thread")
    }

    /// Yields until `ready`, or panics after 30 s.
    fn wait_until(ready: impl Fn() -> bool) {
        let start = std::time::Instant::now();
        while !ready() {
            assert!(start.elapsed().as_secs() < 30, "no other thread came");
            std::thread::yield_now();
        }
    }

    /// The most items that `map_ordered` worked on at once, waiting for `expected`.
    fn peak(items: usize, n: usize, expected: usize) -> usize {
        let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        map_ordered(&vec![(); items], threads(n), |()| {
            let now = running.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            wait_until(|| peak.load(Ordering::SeqCst) >= expected);
            // Time for one thread too many to show itself.
            std::thread::sleep(std::time::Duration::from_millis(50));
            running.fetch_sub(1, Ordering::SeqCst);
        });
        peak.into_inner()
    }

    #[test]
    fn map_ordered_uses_exactly_the_threads_it_was_given() {
        assert_eq!(peak(3, 1, 1), 1);
        assert_eq!(peak(3, 2, 2), 2);
        assert_eq!(peak(3, 16, 3), 3);
        assert_eq!(peak(0, 16, 0), 0);
    }

    #[test]
    fn map_ordered_returns_items_in_order_when_threads_share_them_out_of_order() {
        // Items 0 and 1 run at once, then 2 and 3, so neither thread's own list of two
        // items can come whole before the other's.
        let started = AtomicUsize::new(0);
        let results = map_ordered(&[0, 1, 2, 3], threads(2), |&item| {
            started.fetch_add(1, Ordering::SeqCst);
            wait_until(|| started.load(Ordering::SeqCst) >= 2 * (item / 2 + 1));
            item * 10
        });
        assert_eq!(results, [0, 10, 20, 30]);
    }

    #[test]
    fn map_ordered_does_not_lose_a_panic_on_another_thread() {
        let caller = std::thread::current().id();
        for n in [2, 16] {
            let started = AtomicUsize::new(0);
            let run = || {
                map_ordered(&[(), ()], threads(n), |()| {
                    started.fetch_add(1, Ordering::SeqCst);
                    wait_until(|| started.load(Ordering::SeqCst) == 2);
                    assert!(std::thread::current().id() == caller, "worker failed");
                })
            };
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
            let panic = caught.expect_err("the panic must reach the caller");
            assert_eq!(panic.downcast_ref(), Some(&"worker failed"), "{n} threads");
        }
    }

    /// Payloads of 0 to 20 slices around every kind of slice boundary.
    fn payloads() -> Vec<Vec<u8>> {
        let mixed = [rows(100_000), noise(200_000), rows(1_000_000)].concat();
        let lens = [
            0, 1, 65_279, 65_280, 65_281, 130_559, 130_560, 130_561, 1_300_000,
        ];
        lens.map(|len| mixed[..len].to_vec()).to_vec()
    }

    #[test]
    fn parallel_write_is_the_same_bytes_at_any_thread_count() {
        for payload in payloads() {
            // Built one slice at a time, so the order and the one EOF block are checked.
            let mut expected = Vec::new();
            for slice in payload.chunks(65_280) {
                let file = compress_deflate(slice);
                expected.extend_from_slice(&file[..data_end(&file)]);
            }
            expected.extend_from_slice(&EOF_BLOCK);
            for n in THREADS {
                let file = compress_deflate_threads(&payload, threads(n));
                assert!(file == expected, "{} bytes, {n} threads", payload.len());
            }
        }
        let golden = compress_deflate_threads(&rows(200_000), threads(16));
        assert_eq!(crc32(&golden), 3_075_866_044);
    }

    /// Checks that the parallel readers agree with the serial one at every thread count.
    fn check_read(file: &[u8]) -> Result<(Vec<u8>, Vec<BlockSpan>), BgzfError> {
        let serial = decompress_with_blocks(file);
        for n in THREADS {
            let parallel = decompress_with_blocks_threads(file, threads(n));
            assert!(parallel == serial, "{n} threads, {} bytes", file.len());
            let spans = block_spans_threads(file, threads(n));
            let expected = serial.clone().map(|(_, spans)| spans);
            assert_eq!(spans, expected, "{n} threads, {} bytes", file.len());
        }
        serial
    }

    #[test]
    fn parallel_read_is_the_same_at_any_thread_count() {
        for payload in payloads() {
            for file in [compress(&payload), compress_deflate(&payload)] {
                let (back, spans) = check_read(&file).expect("valid BGZF");
                assert!(back == payload, "{} bytes", payload.len());
                let last = spans.last().expect("the EOF block");
                assert_eq!(last.coffset + last.compressed_len, file.len());
            }
        }
    }

    #[test]
    fn parallel_read_refuses_the_first_bad_block_in_file_order() {
        let good = compress_deflate(&rows(1_300_000));
        let (_, spans) = check_read(&good).expect("valid BGZF");
        assert_eq!(spans.len(), 21);
        let crc_of = |block: usize| spans[block + 1].coffset - 8;
        let magic_of = |block: usize| spans[block].coffset;
        for (bad_bytes, block, rule) in [
            (vec![crc_of(7)], 7, "BGZF_CRC"),
            (vec![magic_of(7)], 7, "BGZF_MAGIC"),
            (vec![crc_of(7), crc_of(12), crc_of(19)], 7, "BGZF_CRC"),
            // A frame error is found first but block 7 comes before it.
            (vec![crc_of(7), magic_of(12)], 7, "BGZF_CRC"),
            (vec![magic_of(7), crc_of(12)], 7, "BGZF_MAGIC"),
        ] {
            let mut file = good.clone();
            for &at in &bad_bytes {
                file[at] ^= 0xFF;
            }
            let offset = spans[block].coffset;
            assert_eq!(check_read(&file), Err(BgzfError { offset, rule }));
        }
    }

    #[test]
    fn parallel_read_agrees_with_serial_on_every_cut_and_every_bad_byte() {
        let one = compress(b"abc");
        let file = [&one[..data_end(&one)], &compress(b"defg")].concat();
        for cut in 0..file.len() {
            check_read(&file[..cut]).expect_err("the EOF block is cut");
        }
        for at in 0..file.len() {
            for bit in [0x01, 0x80] {
                let mut bad = file.clone();
                bad[at] ^= bit;
                let _ = check_read(&bad);
            }
        }
        let trailing = [&file[..], b"x"].concat();
        assert_eq!(
            check_read(&trailing).expect_err("a byte after EOF").offset,
            file.len()
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn deflate_round_trip_is_exact(
            text in 0usize..140_000,
            tail in proptest::collection::vec(any::<u8>(), 0..70_000),
        ) {
            check_deflate(&[rows(text), tail].concat());
        }
    }

    proptest! {
        #[test]
        fn round_trip_is_exact(payload in proptest::collection::vec(any::<u8>(), 0..140_000)) {
            let packed = compress(&payload);
            prop_assert_eq!(decompress(&packed).expect("valid BGZF"), payload);
        }
    }
}
