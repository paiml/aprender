//! Blob generator for public fixtures (SIMBAKE-001 rev 6 §8.3).
//!
//! `blob(label, n)` is the first `n` bytes of
//! `SHA256(label ‖ u32le(0)) ‖ SHA256(label ‖ u32le(1)) ‖ …`, so any implementation
//! that follows §8.3 regenerates the same bytes and the same shas.

use sha2::{Digest, Sha256};

/// The first `n` bytes of the §8.3 blob for `label`.
pub fn blob(label: &str, n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n + 32);
    while out.len() < n {
        let index = u32::try_from(out.len() / 32).expect("blob block index fits in u32");
        let mut h = Sha256::new();
        h.update(label.as_bytes());
        h.update(index.to_le_bytes());
        out.extend_from_slice(&h.finalize());
    }
    out.truncate(n);
    out
}

/// Lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Known answer from the shell: `printf 'video-a\x00\x00\x00\x00' | sha256sum`.
    #[test]
    fn first_block_matches_shell_known_answer() {
        assert_eq!(
            hex(&blob("video-a", 32)),
            "72acd0aa1f55f9e4356439f67f6a0141fade0ba0c301ace2eb816a803f74898b"
        );
    }

    /// Second block is SHA256(label ‖ u32le(1)): `printf 'video-a\x01\x00\x00\x00' | sha256sum`.
    /// The big-endian bytes `\x00\x00\x00\x01` give a different hash and must not match.
    #[test]
    fn second_block_uses_little_endian_counter() {
        let b = blob("video-a", 64);
        assert_eq!(
            hex(&b[32..]),
            "a2c2d1c358dbfb71af23d91be2df61bb2a352a15995f3402001ae2b5d948ba43"
        );
        assert_ne!(
            hex(&b[32..]),
            "1b23554bde1db7cbb6a7b67e13ae2387d08dbbdfa44c4b65e5ffc0adf8db5a6e"
        );
    }

    #[test]
    fn truncates_to_requested_length_and_is_a_prefix() {
        let long = blob("music", 100);
        assert_eq!(long.len(), 100);
        assert_eq!(blob("music", 37), long[..37]);
        assert!(blob("music", 0).is_empty());
    }

    #[test]
    fn different_labels_give_different_bytes() {
        assert_ne!(blob("dialogue", 64), blob("music", 64));
    }

    #[test]
    fn sha256_hex_of_empty_input() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
