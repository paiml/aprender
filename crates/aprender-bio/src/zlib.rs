//! zlib (RFC 1950) wrapper over the first-party DEFLATE in [`crate::bgzf::deflate`].
//!
//! [`zlib_decode`] refuses every malformed header, a set `FDICT`, an Adler-32
//! mismatch, an inflate refusal (carrying its rule name) and output over the
//! caller's limit. [`zlib_encode`] writes stored blocks only, so its output is a
//! pure function of its input.

use std::fmt;

use crate::bgzf::deflate;

/// Largest payload one stored block can carry (16-bit length field).
const MAX_STORED_PAYLOAD: usize = u16::MAX as usize;

/// The fixed two-byte header written by [`zlib_encode`]: CM=8, CINFO=7, FLEVEL=0, FCHECK valid.
const HEADER: [u8; 2] = [0x78, 0x01];

/// A refusal from the zlib wrapper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZlibError {
    /// Input shorter than the 2-byte header plus the 4-byte Adler-32 trailer.
    Truncated,
    /// `CM` (low nibble of CMF) is not 8 (DEFLATE).
    Method,
    /// `CINFO` (high nibble of CMF) is greater than 7.
    WindowSize,
    /// `CMF * 256 + FLG` is not divisible by 31.
    HeaderCheck,
    /// `FDICT` is set; preset dictionaries are not supported.
    FDict,
    /// The Adler-32 trailer does not match the decoded payload.
    Adler { expected: u32, actual: u32 },
    /// The DEFLATE stream was refused; carries the refusing rule name.
    Inflate(&'static str),
    /// The decoded payload exceeds the caller's limit.
    OverLimit,
    /// Encode input exceeds one stored block (65,535 bytes).
    PayloadTooLarge,
}

impl fmt::Display for ZlibError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "BIO_ERR_ZLIB_TRUNCATED: fewer than 6 bytes"),
            Self::Method => write!(f, "BIO_ERR_ZLIB_METHOD: CM is not 8"),
            Self::WindowSize => write!(f, "BIO_ERR_ZLIB_WINDOW: CINFO is greater than 7"),
            Self::HeaderCheck => write!(f, "BIO_ERR_ZLIB_HEADER_CHECK: FCHECK fails"),
            Self::FDict => write!(f, "BIO_ERR_ZLIB_FDICT: preset dictionary is not supported"),
            Self::Adler { expected, actual } => write!(
                f,
                "BIO_ERR_ZLIB_ADLER: expected {expected:08x}, computed {actual:08x}"
            ),
            Self::Inflate(rule) => write!(f, "BIO_ERR_ZLIB_INFLATE: {rule}"),
            Self::OverLimit => write!(f, "BIO_ERR_ZLIB_OVER_LIMIT: output exceeds limit"),
            Self::PayloadTooLarge => write!(f, "BIO_ERR_ZLIB_PAYLOAD_TOO_LARGE: over 65535 bytes"),
        }
    }
}

impl std::error::Error for ZlibError {}

/// Adler-32 checksum (RFC 1950 §8.2).
#[must_use]
pub fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    // 5,552 is the largest run for which `b` cannot overflow a u32.
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5_552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

/// Decodes a zlib stream, refusing output longer than `limit` bytes.
pub fn zlib_decode(data: &[u8], limit: usize) -> Result<Vec<u8>, ZlibError> {
    let [cmf, flg, body @ .., t0, t1, t2, t3] = data else {
        return Err(ZlibError::Truncated);
    };
    if cmf & 0x0F != 8 {
        return Err(ZlibError::Method);
    }
    if cmf >> 4 > 7 {
        return Err(ZlibError::WindowSize);
    }
    if (u16::from(*cmf) * 256 + u16::from(*flg)) % 31 != 0 {
        return Err(ZlibError::HeaderCheck);
    }
    if flg & 0x20 != 0 {
        return Err(ZlibError::FDict);
    }
    let out = deflate::inflate(body, limit).map_err(|rule| {
        if rule == "BGZF_BLOCK_OVERSIZE" {
            ZlibError::OverLimit
        } else {
            ZlibError::Inflate(rule)
        }
    })?;
    let expected = u32::from_be_bytes([*t0, *t1, *t2, *t3]);
    let actual = adler32(&out);
    if expected != actual {
        return Err(ZlibError::Adler { expected, actual });
    }
    Ok(out)
}

/// Encodes `payload` as a zlib stream of one stored DEFLATE block.
pub fn zlib_encode(payload: &[u8]) -> Result<Vec<u8>, ZlibError> {
    if payload.len() > MAX_STORED_PAYLOAD {
        return Err(ZlibError::PayloadTooLarge);
    }
    let mut out = Vec::with_capacity(payload.len() + 11);
    out.extend_from_slice(&HEADER);
    deflate::stored_block(&mut out, payload);
    out.extend_from_slice(&adler32(payload).to_be_bytes());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: usize = 1 << 20;

    #[test]
    fn adler32_wikipedia() {
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn decodes_hello() {
        let data = [
            0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x06, 0x2c, 0x02, 0x15,
        ];
        assert_eq!(zlib_decode(&data, LIMIT).expect("valid stream"), b"hello");
    }

    #[test]
    fn round_trips_edge_sizes() {
        for size in [0usize, 1, 65_535] {
            let payload: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
            let enc = zlib_encode(&payload).expect("fits one stored block");
            assert_eq!(zlib_decode(&enc, LIMIT).expect("round trip"), payload);
        }
    }

    #[test]
    fn flipped_trailer_bit_is_adler_error() {
        let mut enc = zlib_encode(b"hello").expect("encode");
        let last = enc.len() - 1;
        enc[last] ^= 0x01;
        assert!(matches!(
            zlib_decode(&enc, LIMIT),
            Err(ZlibError::Adler { .. })
        ));
    }

    #[test]
    fn refuses_truncated() {
        assert_eq!(
            zlib_decode(&[0x78, 0x01, 0, 0, 0], LIMIT),
            Err(ZlibError::Truncated)
        );
    }

    #[test]
    fn refuses_method() {
        let data = [0x79, 0x00, 0, 0, 0, 0];
        assert_eq!(zlib_decode(&data, LIMIT), Err(ZlibError::Method));
    }

    #[test]
    fn refuses_window_size() {
        // CINFO=8 with CM=8 is refused before FCHECK is considered.
        let data = [0x88, 0x1C, 0, 0, 0, 0];
        assert_eq!(zlib_decode(&data, LIMIT), Err(ZlibError::WindowSize));
    }

    #[test]
    fn refuses_header_check() {
        let data = [0x78, 0x00, 0, 0, 0, 0];
        assert_eq!(zlib_decode(&data, LIMIT), Err(ZlibError::HeaderCheck));
    }

    #[test]
    fn refuses_fdict() {
        // 0x78BB = 31 * 997, so FCHECK passes and only FDICT (0x20) refuses.
        let data = [0x78, 0xBB, 0, 0, 0, 0];
        assert_eq!(zlib_decode(&data, LIMIT), Err(ZlibError::FDict));
    }

    #[test]
    fn refuses_adler_mismatch() {
        // Empty stored block (decodes to nothing, Adler-32 = 1) with a zero trailer.
        let data = [0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0, 0, 0, 0];
        let result = zlib_decode(&data, LIMIT);
        assert!(matches!(result, Err(ZlibError::Adler { expected: 0, .. })));
    }

    #[test]
    fn carries_inflate_rule_name() {
        // Final block with BTYPE=3 is refused by the DEFLATE decoder.
        let data = [0x78, 0x01, 0x07, 0, 0, 0, 0];
        assert_eq!(
            zlib_decode(&data, LIMIT),
            Err(ZlibError::Inflate("BGZF_DEFLATE_BLOCK_TYPE"))
        );
    }

    #[test]
    fn refuses_over_limit_output() {
        let enc = zlib_encode(&[7u8; 100]).expect("encode");
        assert_eq!(zlib_decode(&enc, 10), Err(ZlibError::OverLimit));
    }

    #[test]
    fn refuses_oversized_encode_input() {
        let payload = vec![0u8; MAX_STORED_PAYLOAD + 1];
        assert_eq!(zlib_encode(&payload), Err(ZlibError::PayloadTooLarge));
    }

    #[test]
    fn display_strings_carry_prefix() {
        assert!(ZlibError::Method.to_string().starts_with("BIO_ERR_ZLIB_"));
        assert!(ZlibError::Inflate("X")
            .to_string()
            .starts_with("BIO_ERR_ZLIB_"));
    }
}
