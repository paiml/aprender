//! Error types for `aprender-physics`.

use std::fmt;

/// Errors produced by model construction, XML parsing, or physics stepping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhysicsError {
    /// Invalid model or solver configuration parameter.
    InvalidConfig(String),
    /// Non-finite floating-point value (`NaN` or `±Inf`) encountered.
    NonFinite(String),
    /// Vector or matrix dimension mismatch.
    DimensionMismatch(String),
    /// Matrix is singular or not symmetric positive definite.
    SingularMatrix(String),
    /// Unsupported feature in an MJCF or URDF XML document.
    UnsupportedXml {
        /// Source format name (e.g., `"MJCF"` or `"URDF"`).
        format: &'static str,
        /// Human-readable description of the unsupported element or attribute.
        detail: String,
    },
    /// Malformed or invalid XML document.
    InvalidXml(String),
    /// Referenced body, joint, geom, or actuator name was not found.
    UnknownName(String),
}

impl fmt::Display for PhysicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid physics configuration: {msg}"),
            Self::NonFinite(msg) => write!(f, "non-finite value: {msg}"),
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular or non-SPD matrix: {msg}"),
            Self::UnsupportedXml { format, detail } => {
                write!(f, "unsupported {format} feature: {detail}")
            }
            Self::InvalidXml(msg) => write!(f, "invalid XML: {msg}"),
            Self::UnknownName(msg) => write!(f, "unknown name: {msg}"),
        }
    }
}

impl std::error::Error for PhysicsError {}

/// Convenience result alias for physics operations.
pub type PhysicsResult<T> = Result<T, PhysicsError>;

/// Verify that a scalar is finite.
pub(crate) fn check_finite(val: f64, label: &str) -> PhysicsResult<f64> {
    if val.is_finite() {
        Ok(val)
    } else {
        Err(PhysicsError::NonFinite(format!("{label} is not finite")))
    }
}

/// Verify that all elements in a slice are finite.
pub(crate) fn check_finite_slice(vals: &[f64], label: &str) -> PhysicsResult<()> {
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(PhysicsError::NonFinite(format!(
                "{label}[{idx}] is not finite"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display_formats() {
        let e = PhysicsError::UnsupportedXml {
            format: "MJCF",
            detail: "mesh".to_string(),
        };
        assert_eq!(e.to_string(), "unsupported MJCF feature: mesh");
        assert!(PhysicsError::NonFinite("x".to_string())
            .to_string()
            .contains("non-finite"));
    }

    #[test]
    fn check_finite_rejects_nan_and_inf() {
        assert!(check_finite(1.0, "a").is_ok());
        assert!(matches!(
            check_finite(f64::NAN, "a"),
            Err(PhysicsError::NonFinite(_))
        ));
        assert!(matches!(
            check_finite(f64::INFINITY, "a"),
            Err(PhysicsError::NonFinite(_))
        ));
        assert!(matches!(
            check_finite_slice(&[0.0, f64::NEG_INFINITY], "v"),
            Err(PhysicsError::NonFinite(_))
        ));
    }
}
