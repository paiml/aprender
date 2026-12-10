//! First-party RFC 1951 DEFLATE encoders, with no outside crate.
//!
//! [`deflate_fixed`] emits one fixed-Huffman block of literals (RFC 1951 §3.2.6).
//! [`deflate_compress`] emits one dynamic-Huffman block with LZ77 matches (§3.2.7) at
//! one fixed level. The output of each is a pure function of its input.

use crate::bgzf::deflate::{DIST_BASE, DIST_EXTRA, LEN_BASE, LEN_EXTRA};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Longest match and farthest distance that RFC 1951 allows.
const MAX_MATCH: usize = 258;
const WINDOW: usize = 32_768;
/// Earlier positions tried per match: the one fixed compression level.
const MAX_CHAIN: usize = 32;
/// End of a hash chain, and the parent of a tree root.
const NIL: usize = usize::MAX;
const END_OF_BLOCK: usize = 256;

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

/// Encodes `payload` as one final dynamic-Huffman DEFLATE block with LZ77 matches.
/// Its code tables take 168 bytes, so a short payload is smaller stored.
#[must_use]
pub fn deflate_compress(payload: &[u8]) -> Vec<u8> {
    let tokens = tokenize(payload);
    let (mut lit_weights, mut dist_weights) = (vec![0; 286], vec![0; 30]);
    lit_weights[END_OF_BLOCK] = 1;
    for &(value, dist) in &tokens {
        if dist == 0 {
            lit_weights[value] += 1;
        } else {
            lit_weights[END_OF_BLOCK + 1 + symbol(value, &LEN_BASE)] += 1;
            dist_weights[symbol(dist, &DIST_BASE)] += 1;
        }
    }
    let (lit, dist) = (code_lengths(lit_weights), code_lengths(dist_weights));
    encode_block(&tokens, &lit, &dist)
}

/// Splits `data` greedily into tokens: `(byte, 0)` is a literal, and
/// `(len, dist)` copies `len` bytes from `dist` bytes back.
fn tokenize(data: &[u8]) -> Vec<(usize, usize)> {
    let mut head = vec![NIL; 1 << 15];
    let mut prev = vec![NIL; data.len()];
    let mut tokens = Vec::new();
    let mut at = 0;
    while at < data.len() {
        let (len, dist) = longest_match(data, &head, &prev, at);
        let value = if dist == 0 { data[at].into() } else { len };
        tokens.push((value, dist));
        for pos in at..at + len {
            if let Some(slot) = hash_at(data, pos) {
                prev[pos] = head[slot];
                head[slot] = pos;
            }
        }
        at += len;
    }
    tokens
}

/// 15-bit hash of the three bytes at `pos`, or `None` when fewer remain.
fn hash_at(data: &[u8], pos: usize) -> Option<usize> {
    let bytes = data.get(pos..pos + 3)?;
    let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]);
    Some((word.wrapping_mul(0x9E37_79B1) >> 17) as usize)
}

/// Longest earlier match of 3 or more bytes for the bytes at `at` as `(len, dist)`,
/// nearest on a tie, or `(1, 0)` for a literal.
fn longest_match(data: &[u8], head: &[usize], prev: &[usize], at: usize) -> (usize, usize) {
    let mut best = (1, 0);
    let mut from = hash_at(data, at).map_or(NIL, |slot| head[slot]);
    let here = &data[at..data.len().min(at + MAX_MATCH)];
    for _ in 0..MAX_CHAIN {
        if from == NIL || at - from > WINDOW {
            break;
        }
        let pairs = here.iter().zip(&data[from..]);
        let len = pairs.take_while(|(a, b)| a == b).count();
        if len > best.0.max(2) {
            best = (len, at - from);
        }
        from = prev[from];
    }
    best
}

/// Index of the length or distance symbol whose range holds `value`.
fn symbol(value: usize, base: &[u16]) -> usize {
    base.partition_point(|&b| usize::from(b) <= value) - 1
}

/// Huffman code lengths of at most 15 bits: the weights are flattened until the tree
/// fits. Symbols 0 and 1 always get a code, so the code is always complete.
fn code_lengths(mut weights: Vec<u32>) -> Vec<u8> {
    weights[..2].iter_mut().for_each(|w| *w = (*w).max(1));
    loop {
        let lengths = huffman_depths(&weights);
        if lengths.iter().all(|&len| len <= 15) {
            return lengths;
        }
        for weight in weights.iter_mut().filter(|w| **w > 0) {
            *weight = (*weight >> 1) | 1;
        }
    }
}

/// Depth of each symbol in its Huffman tree (0 = unused). Ties go to the lower index.
fn huffman_depths(weights: &[u32]) -> Vec<u8> {
    let used = weights.iter().enumerate().filter(|(_, &w)| w > 0);
    let mut heap: BinaryHeap<_> = used.map(|(sym, &w)| Reverse((w, sym))).collect();
    let mut parent = vec![NIL; weights.len()];
    while let (Some(Reverse((wa, a))), Some(Reverse((wb, b)))) = (heap.pop(), heap.pop()) {
        parent[a] = parent.len();
        parent[b] = parent.len();
        heap.push(Reverse((wa + wb, parent.len())));
        parent.push(NIL);
    }
    let mut depth = vec![0u8; parent.len()];
    for node in (0..parent.len()).rev().filter(|&n| parent[n] != NIL) {
        depth[node] = depth[parent[node]] + 1;
    }
    depth.truncate(weights.len());
    depth
}

/// Canonical `(code, length)` pairs for a set of code lengths (RFC 1951 §3.2.2).
fn canonical_codes(lengths: &[u8]) -> Vec<(u32, u32)> {
    let mut codes = vec![(0, 0); lengths.len()];
    let mut next = 0;
    for len in 1..=15 {
        next <<= 1;
        for (code, _) in codes.iter_mut().zip(lengths).filter(|(_, &l)| l == len) {
            *code = (next, u32::from(len));
            next += 1;
        }
    }
    codes
}

/// Writes `tokens` as one final dynamic block with the given 286 + 30 code lengths.
fn encode_block(tokens: &[(usize, usize)], lit: &[u8], dist: &[u8]) -> Vec<u8> {
    let mut writer = BitWriter::new();
    // BFINAL = 1, BTYPE = 10, HLIT = 286, HDIST = 30, HCLEN = 19. Code lengths 0..=15 get
    // the 4-bit code of their own value; run symbols 16, 17, 18 (first) are unused.
    writer.put_lsb(
        0b101 | (286 - 257) << 3 | (30 - 1) << 8 | (19 - 4) << 13,
        26,
    );
    (3..19).for_each(|_| writer.put_lsb(4, 3));
    for &len in lit.iter().chain(dist) {
        writer.put_code(u32::from(len), 4);
    }
    let (lit, dist) = (canonical_codes(lit), canonical_codes(dist));
    let mut put = |(code, len): (u32, u32), extra: usize, width: u8| {
        writer.put_code(code, len);
        writer.put_lsb(extra as u32, u32::from(width));
    };
    for &(value, back) in tokens {
        if back == 0 {
            put(lit[value], 0, 0);
            continue;
        }
        let (l, d) = (symbol(value, &LEN_BASE), symbol(back, &DIST_BASE));
        let len_extra = value - usize::from(LEN_BASE[l]);
        put(lit[END_OF_BLOCK + 1 + l], len_extra, LEN_EXTRA[l]);
        put(dist[d], back - usize::from(DIST_BASE[d]), DIST_EXTRA[d]);
    }
    put(lit[END_OF_BLOCK], 0, 0);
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

    /// Checks that tokens stay inside RFC 1951's ranges and the payload decodes back.
    fn check(payload: &[u8]) -> Vec<(usize, usize)> {
        let tokens = tokenize(payload);
        for &(len, dist) in tokens.iter().filter(|t| t.1 > 0) {
            assert!((3..=258).contains(&len), "len {len}");
            assert!((1..=32_768).contains(&dist), "dist {dist}");
        }
        assert_eq!(
            inflate(&deflate_compress(payload), LIMIT).as_deref(),
            Ok(payload)
        );
        tokens
    }

    #[test]
    fn lz77_caps_a_match_at_258_bytes() {
        assert_eq!(check(&[b'a'; 259]), [(97, 0), (258, 1)]);
        assert_eq!(check(&[b'a'; 262]), [(97, 0), (258, 1), (3, 1)]);
    }

    /// `abc` at the start and again `dist` bytes later, with no other match.
    fn repeat_at(dist: usize) -> (usize, usize) {
        let mut payload = b"abc".to_vec();
        payload.resize(dist, b'.');
        payload.extend_from_slice(b"abc");
        *check(&payload).last().expect("a token")
    }

    #[test]
    fn lz77_reaches_exactly_the_window() {
        assert_eq!(repeat_at(32_768), (3, 32_768));
        assert_eq!(repeat_at(32_769), (usize::from(b'c'), 0));
    }

    #[test]
    fn four_letter_noise_takes_under_three_bits_a_letter() {
        let mut state = 0x9E37_79B9u32;
        let mut letter = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            b"ACGT"[(state >> 30) as usize]
        };
        let noise: Vec<u8> = (0..60_000).map(|_| letter()).collect();
        check(&noise);
        let len = deflate_compress(&noise).len();
        assert!(len < 60_000 * 3 / 8, "{len}");
    }

    #[test]
    fn code_lengths_stay_at_or_under_15_bits_and_complete() {
        // Fibonacci weights give the deepest Huffman tree: 29 levels without a limit.
        let mut weights = vec![0u32; 30];
        let (mut a, mut b) = (1, 1);
        for weight in &mut weights {
            *weight = a;
            (a, b) = (b, a + b);
        }
        assert_eq!(huffman_depths(&weights).iter().max(), Some(&29));
        for weights in [weights, vec![0; 30], vec![0, 0, 9], vec![7, 0, 0]] {
            let lengths = code_lengths(weights);
            let used = lengths.iter().filter(|&&len| len > 0);
            let kraft: u32 = used.map(|&len| (1u32 << 15) >> len).sum();
            assert!(lengths.iter().all(|&len| len <= 15));
            assert_eq!(kraft, 1 << 15, "{lengths:?}");
        }
    }

    proptest! {
        #[test]
        fn deflate_encode_round_trip_is_exact(payload in proptest::collection::vec(any::<u8>(), 0..2_000)) {
            prop_assert_eq!(inflate(&deflate_fixed(&payload), LIMIT), Ok(payload));
        }

        #[test]
        fn deflate_compress_round_trip_is_exact(
            payload in proptest::collection::vec(0u8..4, 0..9_000),
            noise in proptest::collection::vec(any::<u8>(), 0..2_000),
        ) {
            check(&[payload, noise].concat());
        }
    }
}
