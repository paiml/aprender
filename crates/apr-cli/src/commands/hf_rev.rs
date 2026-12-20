//! Strict `--revision` validation and symmetric `pull`/`rm` cache keys (FUJ-05a2b).
use crate::error::{CliError, Result};

pub(crate) const DEFAULT_REV: &str = super::revision::DEFAULT_REVISION;

pub(crate) fn validate_rev(rev: &str) -> Result<String> {
    let err = |m: &str| CliError::InvalidFormat(format!("Invalid revision '{rev}': {m}"));
    super::revision::classify_revision(rev).map_err(err)?;
    let ok = rev.len() <= 128
        && rev != "."
        && !rev.contains("..")
        && !rev.starts_with('-')
        && rev
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    ok.then(|| rev.into()).ok_or_else(|| err("forbidden char"))
}

pub(crate) fn resolve_hf_revision(model_ref: &str, rev: Option<&str>) -> Result<String> {
    let Some(v) = rev else {
        return Ok(DEFAULT_REV.into());
    };
    let clean = validate_rev(v)?;
    (clean == DEFAULT_REV || super::pull::normalize_hf_uri(model_ref).starts_with("hf://"))
        .then_some(clean)
        .ok_or_else(|| {
            CliError::InvalidFormat(format!(
                "--revision is only supported for HuggingFace sources, got: {model_ref}"
            ))
        })
}

pub(crate) fn single_cache_key(model_ref: &str, rev: &str) -> String {
    (rev != DEFAULT_REV)
        .then(|| format!("{model_ref}\0rev={rev}"))
        .unwrap_or_else(|| model_ref.into())
}

pub(crate) fn store_name_for_ref(model_ref: &str, rev: &str) -> String {
    let bare = model_ref.strip_prefix("hf://").unwrap_or(model_ref);
    let mut parts = bare.split('/');
    let base = match (parts.next(), parts.next()) {
        (Some(o), Some(r)) if !o.is_empty() && !r.is_empty() => format!("{o}/{r}"),
        _ => bare.into(),
    };
    (rev != DEFAULT_REV)
        .then(|| format!("{base}@{rev}"))
        .unwrap_or(base)
}

#[cfg(test)]
#[path = "hf_rev_tests.rs"]
mod tests;
