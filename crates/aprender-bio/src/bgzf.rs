//! BGZF block read and deterministic write (`BIO-BGZF-001`).
//!
//! A BGZF file is a series of gzip members of at most 64 KiB, each carrying its
//! total size in a `BC` extra subfield. [`decompress`] refuses anything outside
//! that layout by rule name and byte offset. [`compress`] writes stored
//! (uncompressed) DEFLATE blocks, so its output is a pure function of its input.
//! Both directions use the first-party [`deflate`] module: no outside crate is
//! in the dependency closure of `aprender-bio`.

use std::fmt;

/// Largest uncompressed payload a single BGZF block may carry.
pub const MAX_BLOCK_PAYLOAD: usize = 65_536;

/// Uncompressed bytes per written block: 18 + 5 + 65,280 + 8 = 65,311 <= 65,536.
const WRITE_PAYLOAD: usize = 65_280;
/// Gzip fields through `XLEN`: ID1..XLEN, twelve bytes.
const FIXED_LEN: usize = 12;
/// CRC32 and ISIZE.
const TRAILER_LEN: usize = 8;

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

/// Reads a whole BGZF file into its uncompressed payload. The file must end
/// with an empty block; a file without one is refused as `BGZF_EOF_MISSING`.
pub fn decompress(bytes: &[u8]) -> Result<Vec<u8>, BgzfError> {
    let mut out = Vec::new();
    let mut offset = 0;
    let mut last_empty = false;
    while offset < bytes.len() {
        let before = out.len();
        let consumed =
            read_block(&bytes[offset..], &mut out).map_err(|rule| BgzfError { offset, rule })?;
        last_empty = out.len() == before;
        offset += consumed;
    }
    if last_empty {
        Ok(out)
    } else {
        Err(BgzfError {
            offset: bytes.len(),
            rule: "BGZF_EOF_MISSING",
        })
    }
}

/// Writes `payload` as BGZF: fixed 65,280-byte slices as stored blocks, then the
/// EOF block. The same input always yields the same bytes.
pub fn compress(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + EOF_BLOCK.len() + 64);
    for chunk in payload.chunks(WRITE_PAYLOAD) {
        write_block(&mut out, chunk);
    }
    out.extend_from_slice(&EOF_BLOCK);
    out
}

/// Parses one block at the start of `bytes`, appends its payload to `out`, and
/// returns the number of bytes the block occupies. On a refusal `out` is unchanged.
fn read_block(bytes: &[u8], out: &mut Vec<u8>) -> Result<usize, &'static str> {
    let fixed = bytes.get(..FIXED_LEN).ok_or("BGZF_TRUNCATED")?;
    if fixed[..4] != [0x1f, 0x8b, 0x08, 0x04] {
        return Err("BGZF_MAGIC");
    }
    let xlen = usize::from(u16::from_le_bytes([fixed[10], fixed[11]]));
    let extra = bytes
        .get(FIXED_LEN..FIXED_LEN + xlen)
        .ok_or("BGZF_TRUNCATED")?;
    let total = usize::from(extra_bsize(extra)?) + 1;
    if total < FIXED_LEN + xlen + TRAILER_LEN {
        return Err("BGZF_BLOCK_SIZE");
    }
    let block = bytes.get(..total).ok_or("BGZF_TRUNCATED")?;
    let body_end = total - TRAILER_LEN;
    let crc = le32(&block[body_end..]);
    let isize = le32(&block[body_end + 4..]) as usize;
    if isize > MAX_BLOCK_PAYLOAD {
        return Err("BGZF_BLOCK_OVERSIZE");
    }
    let payload = deflate::inflate(&block[FIXED_LEN + xlen..body_end], MAX_BLOCK_PAYLOAD)?;
    if payload.len() != isize {
        return Err("BGZF_ISIZE");
    }
    if crc32(&payload) != crc {
        return Err("BGZF_CRC");
    }
    out.extend_from_slice(&payload);
    Ok(total)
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

fn write_block(out: &mut Vec<u8>, chunk: &[u8]) {
    let mut cdata = Vec::with_capacity(chunk.len() + 5);
    deflate::stored_block(&mut cdata, chunk);
    let total = FIXED_LEN + 6 + cdata.len() + TRAILER_LEN;
    let bsize = u16::try_from(total - 1).expect("a BGZF block is at most 65,536 bytes");
    out.extend_from_slice(&header(bsize));
    out.extend_from_slice(&cdata);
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

const CRC_TABLE: [u32; 256] = crc_table();

const fn crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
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
        table[n] = c;
        n += 1;
    }
    table
}

/// CRC-32 (IEEE, reflected), as the gzip trailer defines it.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c = CRC_TABLE[usize::from((c as u8) ^ b)] ^ (c >> 8);
    }
    !c
}

/// First-party RFC 1951 DEFLATE: a full decoder (stored, fixed and dynamic
/// Huffman blocks) and the stored-block encoder used by [`compress`](super::compress).
pub mod deflate {
    type Rule = &'static str;

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CODE_LENGTH_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    /// Writes one final stored block (`BFINAL=1`, `BTYPE=00`). `payload` must
    /// fit a 16-bit length field.
    pub fn stored_block(out: &mut Vec<u8>, payload: &[u8]) {
        let len = u16::try_from(payload.len()).expect("a stored block holds at most 65,535 bytes");
        out.push(0x01);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(payload);
    }

    /// Decodes one raw DEFLATE stream. Refuses by rule name, and refuses any
    /// output longer than `limit` bytes. Trailing bytes after the final block are ignored.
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
                    let (lit, dist) = fixed_tables()?;
                    codes(&mut reader, &mut out, &lit, &dist, limit)?;
                }
                2 => {
                    let (lit, dist) = dynamic_tables(&mut reader)?;
                    codes(&mut reader, &mut out, &lit, &dist, limit)?;
                }
                _ => return Err("BGZF_DEFLATE_BLOCK_TYPE"),
            }
            if out.len() > limit {
                return Err("BGZF_BLOCK_OVERSIZE");
            }
            if last {
                return Ok(out);
            }
        }
    }

    /// LSB-first bit reader. It loads one byte at a time, so after any `take`
    /// fewer than eight bits are buffered and `align` only discards them.
    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
        buf: u32,
        cnt: u32,
    }

    impl<'a> BitReader<'a> {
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

        fn align(&mut self) {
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

    /// A canonical Huffman code: the symbol count per code length, and the
    /// symbols ordered by (length, value).
    struct Huffman {
        counts: [u16; 16],
        symbols: Vec<u16>,
    }

    impl Huffman {
        fn new(lengths: &[u8]) -> Result<Self, Rule> {
            let mut counts = [0u16; 16];
            for &len in lengths {
                counts[usize::from(len)] += 1;
            }
            counts[0] = 0;
            let mut left: i32 = 1;
            for &count in &counts[1..] {
                left = (left << 1) - i32::from(count);
                if left < 0 {
                    return Err("BGZF_DEFLATE_TABLE");
                }
            }
            let mut offs = [0usize; 16];
            for len in 1..15 {
                offs[len + 1] = offs[len] + usize::from(counts[len]);
            }
            let mut symbols = vec![0u16; lengths.len()];
            for (sym, &len) in lengths.iter().enumerate() {
                if len != 0 {
                    let slot = &mut offs[usize::from(len)];
                    symbols[*slot] = sym as u16;
                    *slot += 1;
                }
            }
            Ok(Self { counts, symbols })
        }

        /// Reads bits one at a time until they name a symbol of this code.
        fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, Rule> {
            let mut code: i32 = 0;
            let mut first: i32 = 0;
            let mut index: i32 = 0;
            for len in 1..16 {
                code |= reader.take(1)? as i32;
                let count = i32::from(self.counts[len]);
                if code - count < first {
                    let slot =
                        usize::try_from(index + code - first).map_err(|_| "BGZF_DEFLATE_CODE")?;
                    return self.symbols.get(slot).copied().ok_or("BGZF_DEFLATE_CODE");
                }
                index += count;
                first += count;
                first <<= 1;
                code <<= 1;
            }
            Err("BGZF_DEFLATE_CODE")
        }
    }

    fn fixed_tables() -> Result<(Huffman, Huffman), Rule> {
        let mut lengths = [0u8; 288];
        lengths[..144].fill(8);
        lengths[144..256].fill(9);
        lengths[256..280].fill(7);
        lengths[280..].fill(8);
        Ok((Huffman::new(&lengths)?, Huffman::new(&[5u8; 30])?))
    }

    fn dynamic_tables(reader: &mut BitReader<'_>) -> Result<(Huffman, Huffman), Rule> {
        let hlit = reader.take(5)? as usize + 257;
        let hdist = reader.take(5)? as usize + 1;
        let hclen = reader.take(4)? as usize + 4;
        let mut cl_lengths = [0u8; 19];
        for &slot in &CODE_LENGTH_ORDER[..hclen] {
            cl_lengths[slot] = reader.take(3)? as u8;
        }
        let cl = Huffman::new(&cl_lengths)?;
        let lengths = read_lengths(reader, &cl, hlit + hdist)?;
        Ok((
            Huffman::new(&lengths[..hlit])?,
            Huffman::new(&lengths[hlit..])?,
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
            match cl.decode(reader)? {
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
                18 => {
                    let n = 11 + reader.take(7)? as usize;
                    repeat(&mut lengths, 0, n, total)?;
                }
                _ => return Err("BGZF_DEFLATE_TABLE"),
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

    /// Decodes literal and length/distance symbols until end-of-block (256).
    fn codes(
        reader: &mut BitReader<'_>,
        out: &mut Vec<u8>,
        lit: &Huffman,
        dist: &Huffman,
        limit: usize,
    ) -> Result<(), Rule> {
        loop {
            let sym = lit.decode(reader)?;
            match sym {
                0..=255 => out.push(sym as u8),
                256 => return Ok(()),
                257..=285 => copy_match(reader, out, dist, usize::from(sym - 257))?,
                _ => return Err("BGZF_DEFLATE_CODE"),
            }
            if out.len() > limit {
                return Err("BGZF_BLOCK_OVERSIZE");
            }
        }
    }

    fn copy_match(
        reader: &mut BitReader<'_>,
        out: &mut Vec<u8>,
        dist: &Huffman,
        idx: usize,
    ) -> Result<(), Rule> {
        let len = usize::from(LEN_BASE[idx]) + reader.take(u32::from(LEN_EXTRA[idx]))? as usize;
        let dsym = usize::from(dist.decode(reader)?);
        if dsym >= DIST_BASE.len() {
            return Err("BGZF_DEFLATE_DISTANCE");
        }
        let d = usize::from(DIST_BASE[dsym]) + reader.take(u32::from(DIST_EXTRA[dsym]))? as usize;
        if d > out.len() {
            return Err("BGZF_DEFLATE_DISTANCE");
        }
        let start = out.len() - d;
        for i in 0..len {
            let byte = out[start + i];
            out.push(byte);
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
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

        #[test]
        fn dynamic_huffman_with_lz77_backrefs_decodes() {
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
            // RFC 1951 BTYPE=2 (dynamic Huffman + LZ77 back-references) generated for `expected`.
            let stream = [
                237, 203, 193, 10, 64, 64, 20, 70, 225, 253, 125, 10, 194, 202, 102, 204, 94, 205,
                237, 198, 101, 99, 53, 107, 210, 144, 141, 44, 228, 253, 243, 151, 188, 3, 53, 95,
                157, 229, 113, 231, 58, 47, 147, 49, 85, 178, 207, 199, 90, 87, 196, 162, 254, 109,
                0, 175, 194, 84, 82, 15, 29, 40, 180, 208, 0, 185, 56, 199, 249, 251, 179, 125,
                102, 75, 170, 34, 204, 222, 139, 168, 50, 95, 87, 8, 219, 134, 57, 133, 12, 114,
                40, 96, 132, 56, 255, 103, 190, 1,
            ];
            assert_eq!((stream[0] >> 1) & 0x3, 2);
            assert_eq!(inflate(&stream, 65_536), Ok(expected));
        }

        #[test]
        fn refuses_backref_distance_past_output_start() {
            // BFINAL=1, BTYPE=01 (fixed), sym 257 (len 3: 0000001 MSB-first), dist 0 (d=1: 00000), EOB (0000000).
            let bad_dist = [0x03, 0x02, 0x00];
            assert_eq!(inflate(&bad_dist, 16), Err("BGZF_DEFLATE_DISTANCE"));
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
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn hand_built_fixed_huffman_block_reads_back() {
        let mut file = block(&[0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00], 0x3610_a686, 5);
        file.extend_from_slice(&EOF_BLOCK);
        assert_eq!(decompress(&file), Ok(b"hello".to_vec()));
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
        let stream = [
            237, 203, 193, 10, 64, 64, 20, 70, 225, 253, 125, 10, 194, 202, 102, 204, 94, 205, 237,
            198, 101, 99, 53, 107, 210, 144, 141, 44, 228, 253, 243, 151, 188, 3, 53, 95, 157, 229,
            113, 231, 58, 47, 147, 49, 85, 178, 207, 199, 90, 87, 196, 162, 254, 109, 0, 175, 194,
            84, 82, 15, 29, 40, 180, 208, 0, 185, 56, 199, 249, 251, 179, 125, 102, 75, 170, 34,
            204, 222, 139, 168, 50, 95, 87, 8, 219, 134, 57, 133, 12, 114, 40, 96, 132, 56, 255,
            103, 190, 1,
        ];
        let mut file = block(&stream, 0x96b8_b938, expected.len() as u32);
        file.extend_from_slice(&EOF_BLOCK);
        assert_eq!(decompress(&file), Ok(expected));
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
        let cut = &file[..20];
        assert_eq!(refusal(cut), "BGZF_TRUNCATED");
        assert_eq!(decompress(cut).expect_err("truncated").offset, 0);
        assert_eq!(refusal(&file[..file.len() - 1]), "BGZF_TRUNCATED");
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

    proptest! {
        #[test]
        fn round_trip_is_exact(payload in proptest::collection::vec(any::<u8>(), 0..140_000)) {
            let packed = compress(&payload);
            prop_assert_eq!(decompress(&packed).expect("valid BGZF"), payload);
        }

        #[test]
        fn write_is_deterministic(payload in proptest::collection::vec(any::<u8>(), 0..4096)) {
            prop_assert_eq!(compress(&payload), compress(&payload));
        }
    }
}
