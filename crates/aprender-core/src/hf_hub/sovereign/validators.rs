//! Identifier, tag, pipeline slug, and relative path validators for `APR-PUBLISH-001`.

use super::manifest::{is_valid_hex_digest, PublishManifest, VerifiedMetric};
use super::PublishError;
use std::path::{Component, Path};

fn is_valid_slug_segment(seg: &str) -> bool {
    let safe_dots = !seg.is_empty() && seg != "." && seg != ".." && !seg.contains("..");
    safe_dots
        && seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Validate a Hugging Face repository ID (`org/repo`, ASCII `[A-Za-z0-9._-]`, no `..`).
#[must_use]
pub fn is_valid_hf_repo_id(repo: &str) -> bool {
    let mut parts = repo.split('/');
    let (Some(org), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    is_valid_slug_segment(org) && is_valid_slug_segment(name)
}

/// Validate an immutable release tag (non-empty ASCII `[A-Za-z0-9._+-]`, no `..`).
#[must_use]
pub fn is_valid_release_tag(tag: &str) -> bool {
    let safe_dots = !tag.is_empty() && tag != "." && tag != ".." && !tag.contains("..");
    safe_dots
        && tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-'))
}

/// Validate a Hugging Face `pipeline_tag` slug (lowercase ASCII `[a-z0-9-]`).
#[must_use]
pub fn is_valid_pipeline_tag(tag: &str) -> bool {
    let bounded = !tag.is_empty() && !tag.starts_with('-') && !tag.ends_with('-');
    bounded
        && tag
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Validate that a bundle artifact path is relative, non-empty, and free of traversal/controls.
#[must_use]
pub fn is_safe_rel_path(path: &Path) -> bool {
    if path.as_os_str().is_empty() || path.is_absolute() {
        return false;
    }
    let mut count = 0usize;
    for comp in path.components() {
        let Component::Normal(s) = comp else {
            return false;
        };
        let Some(text) = s.to_str() else {
            return false;
        };
        if text.is_empty() || !has_no_control_chars(text) {
            return false;
        }
        count += 1;
    }
    count > 0
}

/// Return true iff `s` contains no control characters (including `\n`, `\r`, `\0`).
#[must_use]
pub fn has_no_control_chars(s: &str) -> bool {
    !s.chars().any(char::is_control)
}

fn is_non_empty_clean(s: &str) -> bool {
    !s.trim().is_empty() && has_no_control_chars(s)
}

fn validate_optional_fields(manifest: &PublishManifest) -> Result<(), PublishError> {
    if let Some(tag) = &manifest.pipeline_tag {
        if !is_valid_pipeline_tag(tag) {
            return Err(PublishError::InvalidManifest(format!(
                "invalid pipeline_tag '{tag}'"
            )));
        }
    }
    if let Some(base) = &manifest.base_model {
        if !is_valid_hf_repo_id(base) {
            return Err(PublishError::InvalidManifest(format!(
                "invalid base_model '{base}'"
            )));
        }
    }
    Ok(())
}

/// Validate all manifest string identifiers against YAML/path injection.
pub(crate) fn validate_manifest_identifiers(
    manifest: &PublishManifest,
) -> Result<(), PublishError> {
    if !is_valid_hf_repo_id(&manifest.repo_id) {
        return Err(PublishError::InvalidManifest(format!(
            "invalid repo_id '{}'",
            manifest.repo_id
        )));
    }
    if !is_valid_release_tag(&manifest.crate_version_tag) {
        return Err(PublishError::InvalidManifest(format!(
            "invalid crate_version_tag '{}'",
            manifest.crate_version_tag
        )));
    }
    if !is_non_empty_clean(&manifest.git_sha) {
        return Err(PublishError::InvalidManifest("invalid git_sha".to_string()));
    }
    validate_optional_fields(manifest)?;
    for ds in &manifest.dataset_repos {
        if !is_valid_hf_repo_id(ds) {
            return Err(PublishError::InvalidManifest(format!(
                "invalid dataset repo '{ds}'"
            )));
        }
    }
    Ok(())
}

fn is_valid_metric_fields(m: &VerifiedMetric) -> bool {
    is_non_empty_clean(&m.benchmark_name)
        && is_non_empty_clean(&m.dataset_repo_id)
        && is_non_empty_clean(&m.metric_name)
}

/// Validate artifact relative paths, lowercase hex digests, and metric identifier safety.
pub(crate) fn validate_artifact_and_metric_fields(
    manifest: &PublishManifest,
) -> Result<(), PublishError> {
    for a in &manifest.artifacts {
        if !is_safe_rel_path(&a.rel_path) {
            return Err(PublishError::InvalidManifest(format!(
                "disallowed artifact path '{}'",
                a.rel_path.display()
            )));
        }
        if !is_valid_hex_digest(&a.sha256) || !is_valid_hex_digest(&a.blake3) {
            return Err(PublishError::InvalidManifest(format!(
                "invalid hex digest for '{}'",
                a.rel_path.display()
            )));
        }
    }
    for m in &manifest.receipts.metrics {
        if !is_valid_metric_fields(m) {
            return Err(PublishError::UnverifiedMetric(m.metric_name.clone()));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "validators_tests.rs"]
mod tests;
