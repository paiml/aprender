//! Fixed-Huffman RFC 1951 DEFLATE encoder (`BTYPE=01`, RFC 1951 §3.2.6).
//!
//! The encoder emits literals only, with no LZ77 matches. It exists so that
//! streams can be produced and round-tripped through the first-party
//! [`inflate`](crate::bgzf::deflate::inflate) decoder without an outside crate.

/// Writes bits LSB-first into a byte vector, the order DEFLATE uses.
struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    /// Appends the low `width` bits of `value`, least significant bit first.
    fn put_lsb(&mut self, value: u32, width: u32) {
        self.acc |= u64::from(value) << self.nbits;
        self.nbits += width;
        while self.nbits >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }

    /// Appends a Huffman code of `len` bits, most significant bit first (RFC 1951 §3.1.1).
    fn put_code(&mut self, code: u32, len: u32) {
        let mut reversed = 0;
        for i in 0..len {
            reversed |= ((code >> i) & 1) << (len - 1 - i);
        }
        self.put_lsb(reversed, len);
    }

    /// Pads the final partial byte with zero bits and returns the bytes.
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

/// Fixed-Huffman code and length for a literal byte (RFC 1951 §3.2.6).
fn literal_code(byte: u8) -> (u32, u32) {
    let sym = u32::from(byte);
    if sym < 144 {
        (0x30 + sym, 8)
    } else {
        (0x190 + (sym - 144), 9)
    }
}

/// Encodes `payload` as one final fixed-Huffman DEFLATE block of literals,
/// followed by the end-of-block code (256). The output is padded to a byte.
#[must_use]
pub fn deflate_fixed(payload: &[u8]) -> Vec<u8> {
    let mut writer = BitWriter::new();
    writer.put_lsb(1, 1); // BFINAL = 1
    writer.put_lsb(1, 2); // BTYPE = 01 (fixed Huffman)
    for &byte in payload {
        let (code, len) = literal_code(byte);
        writer.put_code(code, len);
    }
    writer.put_code(0, 7); // end-of-block, symbol 256
    writer.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bgzf::deflate::inflate;
    use proptest::prelude::*;

    const LIMIT: usize = 65_536;

    #[test]
    fn deflate_encode_empty_is_two_bytes() {
        assert_eq!(deflate_fixed(&[]), vec![0x03, 0x00]);
        assert_eq!(inflate(&deflate_fixed(&[]), LIMIT), Ok(Vec::new()));
    }

    #[test]
    fn deflate_encode_single_byte_is_exact() {
        assert_eq!(deflate_fixed(b"a"), vec![0x4b, 0x04, 0x00]);
        assert_eq!(inflate(&deflate_fixed(b"a"), LIMIT), Ok(b"a".to_vec()));
    }

    #[test]
    fn deflate_encode_round_trips_all_byte_values() {
        let all: Vec<u8> = (0..=255u8).collect();
        assert_eq!(inflate(&deflate_fixed(&all), LIMIT), Ok(all));
    }

    #[test]
    fn deflate_encode_round_trips_repeating_bytes() {
        let payload: Vec<u8> = (0..10_000).map(|i| (i % 7) as u8).collect();
        assert_eq!(inflate(&deflate_fixed(&payload), LIMIT), Ok(payload));
    }

    #[test]
    fn deflate_encode_round_trips_lcg_buffers() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..200 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let len = (state >> 33) as usize % 2_001;
            let payload: Vec<u8> = (0..len)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (state >> 56) as u8
                })
                .collect();
            assert_eq!(inflate(&deflate_fixed(&payload), LIMIT), Ok(payload));
        }
    }

    proptest! {
        #[test]
        fn deflate_encode_round_trip_is_exact(payload in proptest::collection::vec(any::<u8>(), 0..2_000)) {
            prop_assert_eq!(inflate(&deflate_fixed(&payload), LIMIT), Ok(payload));
        }
    }
}
