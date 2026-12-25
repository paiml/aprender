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

/// Bytes folded per step.
const STEP: usize = 16;

/// IEEE CRC32 lookup tables (polynomial `0xEDB88320`), built at compile time.
///
/// `TABLES[0]` is the usual byte table. `TABLES[k][b]` is the CRC of byte `b` followed by
/// `k` zero bytes, which lets [`Crc32::update`] look up 16 bytes independently of each other
/// instead of waiting for the previous byte's result ("slicing-by-16").
static TABLES: [[u32; 256]; STEP] = {
    let mut tables = [[0u32; 256]; STEP];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut k = 1;
    while k < STEP {
        let mut i = 0;
        while i < 256 {
            let prev = tables[k - 1][i];
            tables[k][i] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            i += 1;
        }
        k += 1;
    }
    tables
};

/// A CRC32 computed piece by piece: the result does not depend on how the data is split.
pub(crate) struct Crc32(u32);

impl Crc32 {
    pub(crate) const fn new() -> Self {
        Self(0xFFFF_FFFF)
    }

    pub(crate) fn update(&mut self, data: &[u8]) {
        let mut crc = self.0;
        let (steps, tail) = data.as_chunks::<STEP>();
        for step in steps {
            let mut bytes = *step;
            for (byte, prev) in bytes.iter_mut().zip(crc.to_le_bytes()) {
                *byte ^= prev;
            }
            crc = 0;
            for (table, &byte) in TABLES.iter().rev().zip(&bytes) {
                crc ^= table[usize::from(byte)];
            }
        }
        for &byte in tail {
            let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
            crc = (crc >> 8) ^ TABLES[0][idx];
        }
        self.0 = crc;
    }

    pub(crate) const fn finalize(&self) -> u32 {
        !self.0
    }
}

/// Compute the IEEE CRC32 checksum of `data`.
///
/// Byte-identical to the legacy `aprender-core` v1 and v2 implementations.
#[must_use]
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = Crc32::new();
    crc.update(data);
    crc.finalize()
}

#[cfg(test)]
mod tests {
    use super::{crc32, Crc32};

    /// One byte at a time, one bit at a time: the definition, sharing no table with `crc32`.
    fn crc32_bitwise(data: &[u8]) -> u32 {
        !data.iter().fold(0xFFFF_FFFF_u32, |crc, &byte| {
            (0..8).fold(crc ^ u32::from(byte), |c, _| {
                (c >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(c & 1))
            })
        })
    }

    fn pseudo_random(n: usize) -> Vec<u8> {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 32) as u8
            })
            .collect()
    }

    #[test]
    fn test_crc32_matches_bitwise_at_every_length_and_offset() {
        let data = pseudo_random(400);
        for offset in 0..17 {
            for len in 0..=(data.len() - offset) {
                let piece = &data[offset..offset + len];
                assert_eq!(
                    crc32(piece),
                    crc32_bitwise(piece),
                    "offset {offset} len {len}"
                );
            }
        }
        for constant in [vec![0u8; 1000], vec![0xFF; 1000]] {
            assert_eq!(crc32(&constant), crc32_bitwise(&constant));
        }
    }

    #[test]
    fn test_crc32_does_not_depend_on_how_the_data_is_split() {
        let data = pseudo_random(200);
        let whole = crc32_bitwise(&data);
        for first in 0..=data.len() {
            for second in [first, (first + 1).min(200), (first + 37).min(200), 200] {
                let mut crc = Crc32::new();
                crc.update(&data[..first]);
                crc.update(&data[first..second]);
                crc.update(&data[second..]);
                assert_eq!(crc.finalize(), whole, "split at {first} and {second}");
            }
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
