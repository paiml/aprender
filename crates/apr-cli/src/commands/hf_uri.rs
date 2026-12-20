//! HuggingFace `hf://org/repo[@rev][/file]` URI parser & strict `--revision` attachment (FUJ-05a2).
use crate::commands::hf_endpoint as ep;
use crate::error::{CliError, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedHfUri {
    pub org: String,
    pub repo: String,
    pub file: Option<String>,
    pub revision: Option<String>,
}

pub(crate) const DEFAULT_REV: &str = super::revision::DEFAULT_REVISION;

pub(crate) fn hf_hub_endpoint() -> Result<String> {
    let Ok(r) = std::env::var(ep::HF_ENDPOINT_ENV) else {
        return Ok(ep::DEFAULT_HF_ENDPOINT.into());
    };
    ep::parse_endpoint(&r).map_err(|e| CliError::ValidationFailed(e.to_string()))
}

fn bad_tok(s: &str) -> bool {
    let bad = |c: char| r"\?#:@%".contains(c) || c.is_control() || c.is_whitespace();
    s.is_empty() || s == "." || s.contains("..") || s.contains('/') || s.chars().any(bad)
}

fn validate_rev(rev: &str) -> Result<String> {
    let err = |m: &str| CliError::InvalidFormat(format!("Invalid revision '{rev}': {m}"));
    super::revision::classify_revision(rev).map_err(err)?;
    if rev == "." || rev.contains("..") || rev.chars().any(|c| r"\?#:/%".contains(c)) {
        return Err(err("forbidden char"));
    }
    Ok(rev.into())
}

pub(crate) fn parse_hf_uri(source: &str) -> Result<ParsedHfUri> {
    let err = || CliError::InvalidFormat(format!("Invalid HuggingFace source: {source}"));
    let rest = source.strip_prefix("hf://").ok_or_else(err)?;
    let p: Vec<&str> = rest.split('/').collect();
    if p.len() < 2 || bad_tok(p[0]) {
        return Err(err());
    }
    let (repo, mut rev) = match p[1].rsplit_once('@') {
        Some((l, r)) => (l, Some(validate_rev(r)?)),
        None => (p[1], None),
    };
    if bad_tok(repo) {
        return Err(err());
    }
    let mut file = None;
    if p.len() >= 3 {
        if let Some(ref r) = rev {
            if p.len() > 3 || !p[2].contains('.') {
                validate_rev(&format!("{r}/{}", p[2..].join("/")))?;
            }
        }
        let joined = p[2..].join("/");
        let f: String = match (rev.is_none(), joined.rsplit_once('@')) {
            (true, Some((l, r))) => {
                rev = Some(validate_rev(r)?);
                l.into()
            }
            _ => joined,
        };
        if f.split('/').any(bad_tok) {
            return Err(err());
        }
        file = f.contains('.').then_some(f);
    }
    Ok(ParsedHfUri {
        org: p[0].into(),
        repo: repo.into(),
        file,
        revision: rev,
    })
}

fn is_hf_source(r: &str) -> bool {
    let bare = !r.contains("://") && !r.starts_with('/') && !r.starts_with('.') && r.contains('/');
    r.starts_with("hf://") || bare
}

pub(crate) fn attach_revision_if_hf(r: &str, rev: Option<&str>) -> Result<String> {
    let Some(v) = rev else { return Ok(r.into()) };
    validate_rev(v)?;
    match (is_hf_source(r), r.contains('@')) {
        (true, true) => Err(CliError::InvalidFormat(format!("Conflicting @rev/{v}"))),
        (true, false) => Ok(format!("{r}@{v}")),
        (false, _) => Err(CliError::InvalidFormat(format!(
            "--revision is only supported for HuggingFace sources, got: {r}"
        ))),
    }
}

/// Attach `--revision` (strictly refusing non-HF sources), validate, and return `(clean_uri, rev)`.
pub(crate) fn strip_hf_revision(r: &str, rev: Option<&str>) -> Result<(String, String)> {
    let eff = attach_revision_if_hf(r, rev)?;
    if !is_hf_source(&eff) {
        return Ok((eff, DEFAULT_REV.into()));
    }
    let norm = format!("hf://{}", eff.trim_start_matches("hf://"));
    let p = parse_hf_uri(&norm)?;
    let clean = match p.file {
        Some(f) => format!("hf://{}/{}/{f}", p.org, p.repo),
        None => format!("hf://{}/{}", p.org, p.repo),
    };
    Ok((clean, p.revision.unwrap_or_else(|| DEFAULT_REV.into())))
}

/// Include `@rev` in cache key whenever `rev != DEFAULT_REV` so revisions never alias.
pub(crate) fn revision_scoped_key(base: &str, rev: &str) -> String {
    if rev == DEFAULT_REV {
        base.into()
    } else {
        format!("{base}@{rev}")
    }
}

#[cfg(test)]
#[path = "hf_uri_tests.rs"]
mod tests;
