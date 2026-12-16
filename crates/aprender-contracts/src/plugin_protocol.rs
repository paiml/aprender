//! #8971 PV-2: `pv-plugin-v1` sandboxed JSON-over-stdio plugin protocol.
//!
//! External authors extend `pv` by shipping an executable or WASM plugin
//! (`pv-plugin-<name>`) declared via [`PluginManifest`], pinned by SHA-256
//! digest, and required to pass its own `--self-test` before verifying any
//! contract (anti-vacuity).

use serde::{Deserialize, Serialize};
use std::fmt;

/// Current `pv` external plugin protocol identifier.
pub const PV_PLUGIN_PROTOCOL_V1: &str = "pv-plugin-v1";

/// Declarative manifest registering an external `pv` plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginManifest {
    pub protocol: String,
    pub name: String,
    pub version: String,
    pub binary: String,
    pub sha256: String,
    pub supported_styles: Vec<String>,
    pub self_test_arg: String,
}

/// JSON request sent on stdin to a `pv-plugin-v1` plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginVerifyRequest {
    pub protocol: String,
    pub style: String,
    pub contract_path: String,
    pub contract_yaml: String,
}

/// JSON response read from stdout of a `pv-plugin-v1` plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginVerifyResponse {
    pub ok: bool,
    pub checked_rules: usize,
    pub diagnostics: Vec<String>,
}

/// Refusal reasons when validating or invoking a `pv-plugin-v1` plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginError {
    UnsupportedProtocol(String),
    InvalidName(String),
    MalformedSha256(String),
    DigestMismatch { expected: String, actual: String },
    NoSupportedStyles,
    MissingSelfTestArg,
    SelfTestFailed,
    VacuousVerification,
}

impl fmt::Display for PluginError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedProtocol(p) => {
                write!(
                    f,
                    "unsupported plugin protocol `{p}` (expected `{PV_PLUGIN_PROTOCOL_V1}`)"
                )
            }
            Self::InvalidName(n) => {
                write!(
                    f,
                    "invalid plugin name `{n}` (must start with `pv-plugin-`)"
                )
            }
            Self::MalformedSha256(s) => {
                write!(f, "plugin sha256 must be 64 lowercase hex chars, got `{s}`")
            }
            Self::DigestMismatch { expected, actual } => {
                write!(
                    f,
                    "plugin sha256 mismatch: expected {expected}, got {actual}"
                )
            }
            Self::NoSupportedStyles => {
                write!(f, "plugin manifest must declare >= 1 supported_styles")
            }
            Self::MissingSelfTestArg => {
                write!(f, "plugin manifest must declare a non-empty self_test_arg")
            }
            Self::SelfTestFailed => write!(f, "plugin self-test failed; refusing to run verifier"),
            Self::VacuousVerification => {
                write!(f, "vacuous plugin response: ok=true with checked_rules=0")
            }
        }
    }
}

impl std::error::Error for PluginError {}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Validate a plugin manifest, verify its binary SHA-256 digest, and require passing `--self-test`.
pub fn validate_plugin_manifest(
    manifest: &PluginManifest,
    actual_sha256: &str,
    self_test_passed: bool,
) -> Result<(), PluginError> {
    if manifest.protocol != PV_PLUGIN_PROTOCOL_V1 {
        return Err(PluginError::UnsupportedProtocol(manifest.protocol.clone()));
    }
    if !manifest.name.starts_with("pv-plugin-") || manifest.name.len() <= "pv-plugin-".len() {
        return Err(PluginError::InvalidName(manifest.name.clone()));
    }
    if !is_sha256_hex(&manifest.sha256) {
        return Err(PluginError::MalformedSha256(manifest.sha256.clone()));
    }
    if manifest.sha256 != actual_sha256 {
        return Err(PluginError::DigestMismatch {
            expected: manifest.sha256.clone(),
            actual: actual_sha256.to_string(),
        });
    }
    if manifest.supported_styles.is_empty() {
        return Err(PluginError::NoSupportedStyles);
    }
    if manifest.self_test_arg.trim().is_empty() {
        return Err(PluginError::MissingSelfTestArg);
    }
    if !self_test_passed {
        return Err(PluginError::SelfTestFailed);
    }
    Ok(())
}

/// Anti-vacuity guard on plugin verification responses: `ok == true` with `checked_rules == 0` fails closed.
pub fn check_plugin_response(resp: &PluginVerifyResponse) -> Result<(), PluginError> {
    if resp.ok && resp.checked_rules == 0 {
        return Err(PluginError::VacuousVerification);
    }
    Ok(())
}

#[cfg(test)]
#[path = "plugin_protocol_tests.rs"]
mod tests;
