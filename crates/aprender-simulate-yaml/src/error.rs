//! Exhaustive error types for `aprender-simulate-yaml`.

use thiserror::Error;

/// All errors produced by parsing, validating, repairing, or stepping a `sim_version: "1.0"` manifest.
#[derive(Debug, Error)]
pub enum SimYamlError {
    /// YAML deserialization failed.
    #[cfg(feature = "yaml")]
    #[error("YAML parse error: {0}")]
    YamlParse(String),

    /// JSON deserialization failed.
    #[error("JSON parse error: {0}")]
    JsonParse(#[from] serde_json::Error),

    /// Unsupported `sim_version` field.
    #[error("unsupported sim_version `{0}` (expected \"1.0\")")]
    UnsupportedVersion(String),

    /// Integrator method is not supported for the declared `kind`.
    #[error("integrator `{method}` is not supported for kind `{kind}`")]
    UnsupportedIntegrator {
        /// Integrator method name.
        method: String,
        /// Manifest kind.
        kind: String,
    },

    /// Invalid manifest identifier or schema field.
    #[error("invalid manifest field `{field}`: {reason}")]
    InvalidField {
        /// Field path in the manifest.
        field: String,
        /// Explanation of why the field is invalid.
        reason: String,
    },

    /// Missing required section for the declared `kind`.
    #[error("missing required section `{section}` for kind `{kind}`")]
    MissingSection {
        /// Manifest kind (`simulation` or `game`).
        kind: String,
        /// Missing section name.
        section: String,
    },

    /// Unexpected section present for the declared `kind`.
    #[error("unexpected section `{section}` for kind `{kind}`")]
    UnexpectedSection {
        /// Manifest kind (`simulation` or `game`).
        kind: String,
        /// Unexpected section name.
        section: String,
    },

    /// Expression syntax error.
    #[error("expression parse error in `{expr}`: {reason}")]
    ExprParse {
        /// Original expression text.
        expr: String,
        /// Parse failure reason.
        reason: String,
    },

    /// Expression exceeded static AST depth or node count limit.
    #[error("expression `{expr}` exceeded limit: {reason}")]
    ExprLimitExceeded {
        /// Original expression text.
        expr: String,
        /// Limit exceeded description.
        reason: String,
    },

    /// Expression referenced an undeclared symbol.
    #[error("unknown symbol `{symbol}` in expression `{expr}`")]
    UnknownSymbol {
        /// Referenced symbol name.
        symbol: String,
        /// Expression containing the symbol.
        expr: String,
    },

    /// Expression evaluation encountered a type mismatch (number vs boolean).
    #[error("type mismatch in expression `{expr}`: {reason}")]
    ExprTypeMismatch {
        /// Expression text.
        expr: String,
        /// Mismatch description.
        reason: String,
    },

    /// Non-finite floating-point value (`NaN` or `±Inf`) encountered.
    #[error("non-finite value encountered in `{context}`")]
    NonFinite {
        /// Context where non-finite value occurred.
        context: String,
    },

    /// Repair dependency graph contains a cycle.
    #[error("cyclic repair dependency graph involving parameter `{0}`")]
    CyclicRepairGraph(String),

    /// Repair solver failed to reach a valid fixed point within the pass limit.
    #[error("parameters are unrepairable: {0}")]
    Unrepairable(String),

    /// Contract falsified in `Strict` mode.
    #[error("contract `{id}` falsified (`{expr}`): lhs={lhs}, rhs={rhs}, residual={residual}")]
    ContractFalsified {
        /// Contract identifier.
        id: String,
        /// Contract expression.
        expr: String,
        /// Evaluated left-hand side.
        lhs: f64,
        /// Evaluated right-hand side.
        rhs: f64,
        /// Violation residual magnitude.
        residual: f64,
    },

    /// Base64 decoding error for embedded `.apr` weights.
    #[error("invalid base64 in weights_b64: {0}")]
    InvalidBase64(String),

    /// Binary `.apr` v1/v2 MLP tensor parsing error.
    #[error("invalid .apr MLP weights: {0}")]
    InvalidAprModel(String),

    /// SHA-256 digest mismatch for `.apr` weights.
    #[error("SHA-256 mismatch for .apr weights: expected {expected}, actual {actual}")]
    Sha256Mismatch {
        /// Declared SHA-256 hex digest.
        expected: String,
        /// Computed SHA-256 hex digest.
        actual: String,
    },

    /// Invalid `#p=` URL parameter override string.
    #[error("invalid parameter URL override `{0}`")]
    InvalidUrlOverride(String),

    /// I/O error reading external files (e.g., `model_path`).
    #[error("I/O error for `{path}`: {reason}")]
    Io {
        /// File path.
        path: String,
        /// OS error string.
        reason: String,
    },
}
