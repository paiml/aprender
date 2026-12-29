//! Identifier, tag, pipeline slug, and relative path validators for `APR-PUBLISH-001`.

use std::path::{Component, Path};

/// Validate a Hugging Face repository ID (`org/repo`, ASCII `[A-Za-z0-9._-]`, no `..`).
#[must_use]
pub fn is_valid_hf_repo_id(repo: &str) -> bool {
    let mut parts = repo.split('/');
    let (Some(org), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    [org, name].into_iter().all(|seg| {
        !seg.is_empty()
            && seg != "."
            && seg != ".."
            && !seg.contains("..")
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    })
}

/// Validate an immutable release tag (non-empty ASCII `[A-Za-z0-9._+-]`, no `..`).
#[must_use]
pub fn is_valid_release_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag != "."
        && tag != ".."
        && !tag.contains("..")
        && tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-'))
}

/// Validate a Hugging Face `pipeline_tag` slug (lowercase ASCII `[a-z0-9-]`).
#[must_use]
pub fn is_valid_pipeline_tag(tag: &str) -> bool {
    !tag.is_empty()
        && !tag.starts_with('-')
        && !tag.ends_with('-')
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
        match comp {
            Component::Normal(s) => {
                let Some(text) = s.to_str() else {
                    return false;
                };
                if text.is_empty() || !has_no_control_chars(text) {
                    return false;
                }
                count += 1;
            }
            _ => return false,
        }
    }
    count > 0
}

/// Return true iff `s` contains no control characters (including `\n`, `\r`, `\0`).
#[must_use]
pub fn has_no_control_chars(s: &str) -> bool {
    !s.chars().any(char::is_control)
}

#[cfg(test)]
#[path = "validators_tests.rs"]
mod tests;
