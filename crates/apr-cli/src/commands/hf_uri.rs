//! HuggingFace `hf://org/repo[:quant][@rev][/file]` URI parser & quant matcher (FUJ-05a).
use crate::commands::hf_endpoint as ep;
use crate::error::{CliError, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedHfUri {
    pub org: String,
    pub repo: String,
    pub file: Option<String>,
    pub quant: Option<String>,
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
    let (rq, mut rev) = match p[1].rsplit_once('@') {
        Some((l, r)) => (l, Some(validate_rev(r)?)),
        None => (p[1], None),
    };
    let (repo, quant) = match rq.rsplit_once(':') {
        Some((r, q)) if !bad_tok(q) => (r, Some(q.into())),
        Some(_) => return Err(err()),
        None => (rq, None),
    };
    if bad_tok(repo) {
        return Err(err());
    }
    let mut file = None;
    if p.len() >= 3 {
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
        quant,
        revision: rev,
    })
}
pub(crate) fn quant_match_rank(name: &str, quant: &str) -> Option<u8> {
    let (low, q) = (name.to_ascii_lowercase(), quant.to_ascii_lowercase());
    let trim = low.strip_suffix(".gguf").unwrap_or(&low);
    if q.is_empty() {
        return None;
    }
    let b = trim.rsplit('/').next().unwrap_or(trim);
    if b == q {
        return Some(0);
    }
    if "-_.".chars().any(|d| b.ends_with(&format!("{d}{q}"))) {
        let ud =
            !q.starts_with("ud-") && (b.ends_with(&format!("-ud-{q}")) || b == format!("ud-{q}"));
        return Some(if ud { 2 } else { 1 });
    }
    trim.rsplit_once('/')
        .is_some_and(|(d, _)| d.split('/').any(|s| s == q))
        .then_some(2)
}
pub(crate) fn pick_gguf_shard_group(
    c: &[(String, Vec<String>)],
    quant: Option<&str>,
) -> Option<Vec<String>> {
    if let Some(q) = quant {
        let best = c
            .iter()
            .filter_map(|(p, f)| quant_match_rank(p, q).map(|r| (r, p.len(), f)));
        return best.min_by_key(|x| (x.0, x.1)).map(|(_, _, f)| f.clone());
    }
    for pr in ["ud-q4_k_m", "q4_k_m", "q4_k_s", "q4_0", "q8_0"] {
        if let Some((_, f)) = c.iter().find(|(p, _)| quant_match_rank(p, pr).is_some()) {
            return Some(f.clone());
        }
    }
    c.first().map(|(_, f)| f.clone())
}
pub(crate) fn format_hf_file_uri(org: &str, repo: &str, rev: &str, file: &str) -> String {
    let at = (rev != DEFAULT_REV).then(|| format!("@{rev}"));
    format!("hf://{org}/{repo}{}/{file}", at.as_deref().unwrap_or(""))
}
pub(crate) fn attach_revision_if_hf(r: &str, rev: Option<&str>) -> Result<String> {
    let Some(v) = rev else { return Ok(r.into()) };
    validate_rev(v)?;
    let bare = !r.contains("://") && !r.starts_with('/') && !r.starts_with('.') && r.contains('/');
    match (r.starts_with("hf://") || bare, r.contains('@')) {
        (true, true) => Err(CliError::InvalidFormat(format!("Conflicting @rev/{v}"))),
        (true, false) => Ok(format!("{r}@{v}")),
        (false, _) => Ok(r.into()),
    }
}
#[cfg(test)]
#[path = "hf_uri_tests.rs"]
mod tests;
