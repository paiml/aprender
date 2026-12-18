//! FFT error types.

use std::fmt;

/// Errors from FFT operations.
#[derive(Debug)]
pub enum FftError {
    /// Input length is zero.
    ZeroLength,

    /// Input length is not a power of two.
    NotPowerOfTwo(usize),

    /// Output buffer has wrong length.
    OutputLengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        got: usize,
    },

    /// R2C output buffer has wrong length.
    R2cOutputLengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        got: usize,
    },

    /// 2D dimension mismatch.
    DimensionMismatch2d {
        /// Input length.
        len: usize,
        /// X dimension.
        nx: usize,
        /// Y dimension.
        ny: usize,
    },

    /// 3D dimension mismatch.
    DimensionMismatch3d {
        /// Input length.
        len: usize,
        /// X dimension.
        nx: usize,
        /// Y dimension.
        ny: usize,
        /// Z dimension.
        nz: usize,
    },
}

impl fmt::Display for FftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroLength => write!(f, "FFT input length must be > 0"),
            Self::NotPowerOfTwo(n) => {
                write!(f, "FFT input length {n} is not a power of two")
            }
            Self::OutputLengthMismatch { expected, got } => {
                write!(f, "output length {got} does not match expected {expected}")
            }
            Self::R2cOutputLengthMismatch { expected, got } => write!(
                f,
                "R2C output length {got} does not match expected {expected} (N/2+1)"
            ),
            Self::DimensionMismatch2d { len, nx, ny } => {
                write!(f, "2D FFT: input length {len} does not match {nx}x{ny}")
            }
            Self::DimensionMismatch3d { len, nx, ny, nz } => write!(
                f,
                "3D FFT: input length {len} does not match {nx}x{ny}x{nz}"
            ),
        }
    }
}

impl std::error::Error for FftError {}

#[cfg(test)]
mod tests {
    use super::FftError;

    /// Pins the exact Display text of every variant so it cannot drift.
    #[test]
    fn display_text_of_every_variant_is_stable() {
        let cases: Vec<(FftError, &str)> = vec![
            (FftError::ZeroLength, "FFT input length must be > 0"),
            (
                FftError::NotPowerOfTwo(6),
                "FFT input length 6 is not a power of two",
            ),
            (
                FftError::OutputLengthMismatch {
                    expected: 8,
                    got: 7,
                },
                "output length 7 does not match expected 8",
            ),
            (
                FftError::R2cOutputLengthMismatch {
                    expected: 5,
                    got: 4,
                },
                "R2C output length 4 does not match expected 5 (N/2+1)",
            ),
            (
                FftError::DimensionMismatch2d {
                    len: 10,
                    nx: 3,
                    ny: 4,
                },
                "2D FFT: input length 10 does not match 3x4",
            ),
            (
                FftError::DimensionMismatch3d {
                    len: 10,
                    nx: 2,
                    ny: 3,
                    nz: 4,
                },
                "3D FFT: input length 10 does not match 2x3x4",
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            let as_dyn: &dyn std::error::Error = &err;
            assert!(as_dyn.source().is_none());
        }
    }
}
