//! SHA-256 helpers. Every hash in the notebook and its record is 64 lowercase hex digits.

use sha2::{Digest, Sha256};

/// SHA-256 of `bytes` as 64 lowercase hex digits.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    to_hex(&Sha256::digest(bytes))
}

/// Lowercase hex encoding.
#[must_use]
pub fn to_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(char::from(DIGITS[usize::from(b >> 4)]));
        out.push(char::from(DIGITS[usize::from(b & 0x0f)]));
    }
    out
}

/// True when `s` is exactly 64 lowercase hex digits. Uppercase is refused: the spec fixes
/// one spelling so that two notebooks naming the same bytes compare equal as text.
#[must_use]
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn hex_shape_table() {
        let good = "a".repeat(64);
        let cases: [(&str, bool); 6] = [
            (&good, true),
            (&"0".repeat(64), true),
            (&"A".repeat(64), false),
            (&"a".repeat(63), false),
            (&"a".repeat(65), false),
            (&"g".repeat(64), false),
        ];
        for (s, want) in cases {
            assert_eq!(is_sha256_hex(s), want, "{s}");
        }
    }

    #[test]
    fn to_hex_covers_every_nibble() {
        assert_eq!(
            to_hex(&[0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]),
            "0123456789abcdef"
        );
    }
}
