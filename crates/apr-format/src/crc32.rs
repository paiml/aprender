//! Single, deduplicated CRC32 implementation for the `.apr` container.
//!
//! Vendored, zero-dependency IEEE CRC32 (polynomial `0xEDB88320`). This is the
//! ONE source of truth for the integrity trailer, replacing the two byte-identical
//! copies previously living in `aprender-core`:
//!   - `format/core_io.rs::crc32` (v1 APRN trailer)
//!   - `format/v2/mod.rs::crc32`  (v2 APR\0 header/footer checksum)
//!
//! Both originals built the same const lookup table at compile time and folded
//! it with the same `init = 0xFFFFFFFF`, `final = !crc` convention, so this
//! function is byte-for-byte identical to both. The known-answer test below
//! mirrors `format/test_model.rs::test_crc32_known_values`.

/// IEEE CRC32 lookup tables (polynomial `0xEDB88320`), built at compile time.
///
/// `TABLES[0]` is the usual byte table. `TABLES[k][b]` is the state after byte `b`
/// and then `k` zero bytes, which lets [`Crc32::update`] fold eight bytes at once
/// (slicing-by-8). A `static`, not a `const`: indexing a `const` array may copy the
/// whole array at each use in a debug build.
static TABLES: [[u32; 256]; 8] = build_tables();

const fn build_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut byte = 0;
    while byte < 256 {
        let mut crc = byte as u32;
        let mut bit = 0;
        while bit < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][byte] = crc;
        byte += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut byte = 0;
        while byte < 256 {
            let prev = tables[k - 1][byte];
            tables[k][byte] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            byte += 1;
        }
        k += 1;
    }
    tables
}

/// Running IEEE CRC32 over data that arrives in pieces of any size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Crc32 {
    state: u32,
}

impl Crc32 {
    pub(crate) const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    pub(crate) fn update(&mut self, data: &[u8]) {
        let mut crc = self.state;
        let (blocks, tail) = data.as_chunks::<8>();
        for block in blocks {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = *block;
            let [s0, s1, s2, s3] = (crc ^ u32::from_le_bytes([b0, b1, b2, b3])).to_le_bytes();
            crc = TABLES[7][usize::from(s0)]
                ^ TABLES[6][usize::from(s1)]
                ^ TABLES[5][usize::from(s2)]
                ^ TABLES[4][usize::from(s3)]
                ^ TABLES[3][usize::from(b4)]
                ^ TABLES[2][usize::from(b5)]
                ^ TABLES[1][usize::from(b6)]
                ^ TABLES[0][usize::from(b7)];
        }
        for &byte in tail {
            let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
            crc = (crc >> 8) ^ TABLES[0][idx];
        }
        self.state = crc;
    }

    pub(crate) const fn finish(self) -> u32 {
        !self.state
    }
}

/// Compute the IEEE CRC32 checksum of `data`.
///
/// Byte-identical to the legacy `aprender-core` v1 and v2 implementations.
#[must_use]
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = Crc32::new();
    crc.update(data);
    crc.finish()
}

#[cfg(test)]
mod tests {
    use super::{crc32, Crc32};

    /// The byte-at-a-time fold that wrote every existing `.apr` trailer, with the
    /// table replaced by its definition.
    fn bytewise_crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ if crc & 1 != 0 { 0xEDB8_8320 } else { 0 };
            }
        }
        !crc
    }

    /// Deterministic pseudo-random bytes (xorshift64).
    fn random_bytes(len: usize) -> Vec<u8> {
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 32) as u8
            })
            .collect()
    }

    #[test]
    fn test_crc32_equals_bytewise_fold() {
        let bytes = random_bytes(262_147);
        // Every short length, from every start within a block.
        for len in 0..=64 {
            for start in 0..8 {
                let data = &bytes[start..start + len];
                assert_eq!(crc32(data), bytewise_crc32(data), "start {start} len {len}");
            }
        }
        for len in [1000, 4099, 65_536, 262_147] {
            let data = &bytes[..len];
            assert_eq!(crc32(data), bytewise_crc32(data), "len {len}");
        }
    }

    /// The streaming writer feeds whatever a file read returns, so the split points
    /// must not matter.
    #[test]
    fn test_crc32_in_pieces_equals_whole() {
        let bytes = random_bytes(5000);
        for piece in [1, 3, 7, 8, 9, 64, 1021, 5000] {
            let mut crc = Crc32::new();
            for part in bytes.chunks(piece) {
                crc.update(part);
            }
            assert_eq!(crc.finish(), crc32(&bytes), "pieces of {piece}");
        }
    }

    #[test]
    fn test_crc32_empty() {
        // Empty input — IEEE convention yields 0.
        assert_eq!(crc32(&[]), 0x0000_0000);
    }

    #[test]
    fn test_crc32_known_values() {
        // Mirrors format/test_model.rs::test_crc32_known_values.
        // "123456789" is the canonical CRC32 check vector → 0xCBF43926.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn test_crc32_single_byte() {
        // Mirrors format/test_model.rs::test_crc32_single_byte.
        assert_eq!(crc32(&[0x00]), 0xD202_EF8D);
        assert_eq!(crc32(&[0xFF]), 0xFF00_0000);
    }

    #[test]
    fn test_crc32_deterministic_and_distinct() {
        let crc = crc32(b"Hello, World!");
        assert_eq!(crc, crc32(b"Hello, World!"));
        assert_ne!(crc, crc32(b"Hello, World"));
    }
}
