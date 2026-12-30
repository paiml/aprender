//! PVHF-001 H6: Fail-closed pre-upload SHACL gate for `apr publish` (#10101).
//!
//! Invokes `pv shape-validate --shapes contracts/hf-model-card-v1.ttl <model_card.nt>`
//! before any Hub upload. Missing card, missing shapes file, unavailable `pv`, or
//! any non-zero exit code refuses the upload.

use crate::error::CliError;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Default SHACL shape file governing HF model cards (PVHF-001 H0).
pub const DEFAULT_HF_MODEL_CARD_SHAPES: &str = "contracts/hf-model-card-v1.ttl";

/// Configuration for the fail-closed pre-upload SHACL gate.
#[derive(Debug, Clone)]
pub struct PreUploadGateConfig {
    /// Path to `model_card.nt` in the publish directory.
    pub model_card_nt: PathBuf,
    /// Path to `contracts/hf-model-card-v1.ttl`.
    pub shapes_ttl: PathBuf,
    /// `pv` executable path (defaults to `"pv"` on `PATH`).
    pub pv_bin: PathBuf,
}

impl PreUploadGateConfig {
    /// Build default gate config for a publish directory.
    #[must_use]
    pub fn for_directory(dir: &Path) -> Self {
        Self {
            model_card_nt: dir.join("model_card.nt"),
            shapes_ttl: PathBuf::from(DEFAULT_HF_MODEL_CARD_SHAPES),
            pv_bin: PathBuf::from("pv"),
        }
    }
}

/// Output captured when the pre-upload SHACL gate passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreUploadGateVerdict {
    /// Exit code returned by `pv shape-validate` (always `0` on `Ok`).
    pub exit_code: i32,
    /// Captured stdout from `pv shape-validate`.
    pub stdout: String,
}

/// Run `pv shape-validate --shapes <shapes_ttl> <model_card_nt>` fail-closed.
pub fn run_pre_upload_shacl_gate(
    cfg: &PreUploadGateConfig,
) -> Result<PreUploadGateVerdict, CliError> {
    if !cfg.model_card_nt.is_file() {
        return Err(CliError::ValidationFailed(format!(
            "pre-upload SHACL gate refused: missing {}",
            cfg.model_card_nt.display()
        )));
    }
    if !cfg.shapes_ttl.is_file() {
        return Err(CliError::ValidationFailed(format!(
            "pre-upload SHACL gate refused: missing shapes {}",
            cfg.shapes_ttl.display()
        )));
    }
    let out = Command::new(&cfg.pv_bin)
        .arg("shape-validate")
        .arg("--shapes")
        .arg(&cfg.shapes_ttl)
        .arg(&cfg.model_card_nt)
        .output()
        .map_err(|e| {
            CliError::ValidationFailed(format!(
                "pre-upload SHACL gate refused: failed to invoke {}: {e}",
                cfg.pv_bin.display()
            ))
        })?;

    let code = out.status.code().unwrap_or(-1);
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(CliError::ValidationFailed(format!(
            "pre-upload SHACL gate refused (exit {code}): {}{}",
            stderr.trim(),
            if stdout.trim().is_empty() {
                String::new()
            } else {
                format!(" | {}", stdout.trim())
            }
        )));
    }

    Ok(PreUploadGateVerdict {
        exit_code: code,
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
    })
}

/// Pre-upload hook called by `apr publish` before any Hub upload (#10101).
///
/// When `model_card.nt` is present in `directory`, enforces the fail-closed
/// `pv shape-validate --shapes contracts/hf-model-card-v1.ttl` gate.
pub fn enforce_if_model_card_present(directory: &Path) -> Result<(), CliError> {
    let cfg = PreUploadGateConfig::for_directory(directory);
    if cfg.model_card_nt.exists() {
        run_pre_upload_shacl_gate(&cfg)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "pvhf_gate_tests.rs"]
mod tests;
