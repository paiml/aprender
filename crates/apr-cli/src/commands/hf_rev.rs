//! Strict `--revision` validation, bearer-token host guard, and revision-scoped cache keys (FUJ-05a2).
use crate::commands::hf_endpoint as ep;
use crate::error::{CliError, Result};

pub(crate) const DEFAULT_REV: &str = super::revision::DEFAULT_REVISION;

pub(crate) fn hf_hub_endpoint() -> Result<String> {
    std::env::var(ep::HF_ENDPOINT_ENV).map_or_else(
        |_| Ok(ep::DEFAULT_HF_ENDPOINT.into()),
        |r| ep::parse_endpoint(&r).map_err(|e| CliError::ValidationFailed(e.to_string())),
    )
}
pub(crate) fn is_huggingface_host(url: &str) -> bool {
    url.strip_prefix("https://")
        .and_then(|r| r.split(['/', '?', '#']).next())
        .filter(|a| !a.contains('@') && !a.contains('\\'))
        .and_then(|a| a.split(':').next())
        .filter(|h| {
            h.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-'))
        })
        .is_some_and(|h| {
            h.eq_ignore_ascii_case("huggingface.co")
                || h.to_ascii_lowercase().ends_with(".huggingface.co")
        })
}
pub(crate) fn hf_bearer_header(url: &str, token: Option<&str>) -> Option<String> {
    token
        .filter(|_| is_huggingface_host(url))
        .map(|t| format!("Bearer {t}"))
}
pub(crate) fn validate_rev(rev: &str) -> Result<String> {
    let err = |m: &str| CliError::InvalidFormat(format!("Invalid revision '{rev}': {m}"));
    super::revision::classify_revision(rev).map_err(err)?;
    let ok_char = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-');
    let ok = rev.len() <= 128
        && rev != "."
        && !rev.contains("..")
        && !rev.starts_with('-')
        && rev.chars().all(ok_char);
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
pub(crate) fn revision_scoped_name(base: &str, rev: &str) -> String {
    (rev != DEFAULT_REV)
        .then(|| format!("{base}@{rev}"))
        .unwrap_or_else(|| base.into())
}
#[cfg(test)]
#[path = "hf_rev_tests.rs"]
mod tests;
