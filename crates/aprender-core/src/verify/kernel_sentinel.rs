//! CRUX Magnitude K-1 (#8150): declared write-region sentinel guard for kernels.
//!
//! Fills all bytes outside `[offset, offset + len)` of an output buffer with a
//! deterministic sentinel byte (`0xA5`) and verifies after kernel execution that
//! every byte outside the declared write region is bit-identical.

use std::fmt;

/// Deterministic sentinel byte written outside the kernel's declared write region.
pub const SENTINEL_BYTE: u8 = 0xA5;

/// Half-open byte range `[offset, offset + len)` a kernel is allowed to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteRegion {
    pub offset: usize,
    pub len: usize,
}

impl WriteRegion {
    /// End byte offset (`offset + len`), checked for overflow.
    #[must_use]
    pub fn end(self) -> Option<usize> {
        self.offset.checked_add(self.len)
    }
}

/// Violation reported when a kernel writes outside its declared [`WriteRegion`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutOfBoundsWrite {
    pub kernel: String,
    pub byte_offset: usize,
    pub expected: u8,
    pub actual: u8,
}

impl fmt::Display for OutOfBoundsWrite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "kernel `{}` wrote outside declared region at byte offset {} (expected 0x{:02X}, got 0x{:02X})",
            self.kernel, self.byte_offset, self.expected, self.actual
        )
    }
}

impl std::error::Error for OutOfBoundsWrite {}

/// Output buffer surrounded by sentinel bytes outside a declared [`WriteRegion`].
#[derive(Debug, Clone)]
pub struct SentinelBuffer {
    buf: Vec<u8>,
    region: WriteRegion,
}

impl SentinelBuffer {
    /// Allocate a buffer of `total_bytes` filled with [`SENTINEL_BYTE`] outside `region`
    /// and zeroed inside `region`. Returns `None` if `region` exceeds `total_bytes`.
    #[must_use]
    pub fn new(total_bytes: usize, region: WriteRegion) -> Option<Self> {
        let end = region.end()?;
        if end > total_bytes {
            return None;
        }
        let mut buf = vec![SENTINEL_BYTE; total_bytes];
        buf[region.offset..end].fill(0);
        Some(Self { buf, region })
    }

    /// Mutable access to the entire backing buffer (for passing to a kernel under test).
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf
    }

    /// Read-only view of the declared write region.
    #[must_use]
    pub fn region_slice(&self) -> &[u8] {
        let end = self.region.offset + self.region.len;
        &self.buf[self.region.offset..end]
    }

    /// Verify every byte outside `region` is still bit-identical to [`SENTINEL_BYTE`].
    pub fn verify_sentinels(&self, kernel: &str) -> Result<(), OutOfBoundsWrite> {
        let end = self.region.offset + self.region.len;
        for (idx, &b) in self.buf[..self.region.offset].iter().enumerate() {
            if b != SENTINEL_BYTE {
                return Err(OutOfBoundsWrite {
                    kernel: kernel.to_string(),
                    byte_offset: idx,
                    expected: SENTINEL_BYTE,
                    actual: b,
                });
            }
        }
        for (rel, &b) in self.buf[end..].iter().enumerate() {
            if b != SENTINEL_BYTE {
                return Err(OutOfBoundsWrite {
                    kernel: kernel.to_string(),
                    byte_offset: end + rel,
                    expected: SENTINEL_BYTE,
                    actual: b,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "kernel_sentinel_tests.rs"]
mod tests;
