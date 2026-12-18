//! RNG error types.

use std::fmt;

/// Errors from RNG operations.
#[derive(Debug)]
pub enum RngError {
    /// Output buffer is empty.
    EmptyBuffer,

    /// Invalid standard deviation for normal distribution.
    InvalidStdDev(f32),
}

impl fmt::Display for RngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBuffer => write!(f, "output buffer must not be empty"),
            Self::InvalidStdDev(v) => {
                write!(f, "standard deviation must be positive, got {v}")
            }
        }
    }
}

impl std::error::Error for RngError {}

#[cfg(test)]
mod tests {
    use super::RngError;

    /// Pins the exact Display text of every variant so it cannot drift.
    #[test]
    fn display_text_of_every_variant_is_stable() {
        let cases: Vec<(RngError, &str)> = vec![
            (RngError::EmptyBuffer, "output buffer must not be empty"),
            (
                RngError::InvalidStdDev(-1.5),
                "standard deviation must be positive, got -1.5",
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            let as_dyn: &dyn std::error::Error = &err;
            assert!(as_dyn.source().is_none());
        }
    }
}
