//! Strict `--revision` validation and revision-scoped cache keys for `apr pull` (FUJ-05a2).
use crate::commands::hf_endpoint as ep;
use crate::error::{CliError, Result};

pub(crate) const DEFAULT_REV: &str = super::revision::DEFAULT_REVISION;

pub(crate) fn hf_hub_endpoint() -> Result<String> {
    let Ok(r) = std::env::var(ep::HF_ENDPOINT_ENV) else {
        return Ok(ep::DEFAULT_HF_ENDPOINT.into());
    };
    ep::parse_endpoint(&r).map_err(|e| CliError::ValidationFailed(e.to_string()))
}

pub(crate) fn validate_rev(rev: &str) -> Result<String> {
    let err = |m: &str| CliError::InvalidFormat(format!("Invalid revision '{rev}': {m}"));
    super::revision::classify_revision(rev).map_err(err)?;
    if rev.len() > 128
        || rev == "."
        || rev.contains("..")
        || rev.chars().any(|c| r"\?#:/%".contains(c))
    {
        return Err(err("forbidden char"));
    }
    Ok(rev.into())
}

/// Validate `--revision` and refuse non-default revisions on non-HuggingFace sources.
pub(crate) fn resolve_hf_revision(model_ref: &str, rev: Option<&str>) -> Result<String> {
    let Some(v) = rev else {
        return Ok(DEFAULT_REV.into());
    };
    let clean = validate_rev(v)?;
    if clean == DEFAULT_REV {
        return Ok(clean);
    }
    if !super::pull::normalize_hf_uri(model_ref).starts_with("hf://") {
        return Err(CliError::InvalidFormat(format!(
            "--revision is only supported for HuggingFace sources, got: {model_ref}"
        )));
    }
    Ok(clean)
}

/// Null-separated cache key for BLAKE3 hashing so literal `file@v1` at `main` never collides with `v1`.
pub(crate) fn revision_cache_key(base: &str, rev: &str) -> String {
    if rev == DEFAULT_REV {
        base.into()
    } else {
        format!("{base}\0rev={rev}")
    }
}

/// Append `@{rev}` when `rev != "main"` so store names & shard dirs never alias across revisions.
pub(crate) fn revision_scoped_key(base: &str, rev: &str) -> String {
    if rev == DEFAULT_REV {
        base.into()
    } else {
        format!("{base}@{rev}")
    }
}

/// Split `hf://org/repo/file.ext@rev` ONLY when `@rev` follows a known model extension,
/// so literal `@` inside filenames (`hf://org/m/model@v1.gguf`) is never misparsed as a revision.
pub(crate) fn cache_key_for_rm_ref(model_ref: &str) -> String {
    if let Some((base, rev)) = model_ref.rsplit_once('@') {
        let has_ext = std::path::Path::new(base).extension().is_some_and(|e| {
            e.eq_ignore_ascii_case("gguf")
                || e.eq_ignore_ascii_case("safetensors")
                || e.eq_ignore_ascii_case("apr")
                || e.eq_ignore_ascii_case("pt")
        });
        if model_ref.starts_with("hf://") && has_ext && validate_rev(rev).is_ok() {
            return revision_cache_key(base, rev);
        }
    }
    model_ref.to_string()
}

#[cfg(test)]
#[path = "hf_rev_tests.rs"]
mod tests;
