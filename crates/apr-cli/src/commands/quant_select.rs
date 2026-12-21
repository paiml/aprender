//! Default quant priority ladder and `:quant` suffix selection for GGUF repos (FUJ-05).

use crate::error::{CliError, Result};

pub(crate) fn split_repo_quant(repo_seg: &str) -> Result<(&str, Option<&str>)> {
    let Some((repo, quant)) = repo_seg.split_once(':') else {
        if repo_seg.is_empty() {
            return Err(CliError::ValidationFailed(
                "Empty HuggingFace repository name".to_string(),
            ));
        }
        return Ok((repo_seg, None));
    };
    let valid_quant = !quant.is_empty()
        && quant != "."
        && quant != ".."
        && quant
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    if repo.is_empty() || !valid_quant {
        return Err(CliError::ValidationFailed(format!(
            "Invalid quant specifier in '{repo_seg}'"
        )));
    }
    Ok((repo, Some(quant)))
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

pub(crate) fn pick_gguf_shard_group(c: &[(String, Vec<String>)]) -> Option<Vec<String>> {
    for pr in ["ud-q4_k_m", "q4_k_m", "q4_k_s", "q4_0", "q8_0"] {
        if let Some((_, f)) = c
            .iter()
            .filter_map(|(p, f)| quant_match_rank(p, pr).map(|r| (r, f)))
            .min_by_key(|(r, _)| *r)
        {
            return Some(f.clone());
        }
    }
    c.iter()
        .min_by_key(|(p, _)| (p.to_ascii_lowercase(), p.as_str()))
        .map(|(_, f)| f.clone())
}

pub(crate) fn exact_quant_match_rank(name: &str, quant: &str) -> Option<u8> {
    let (low, q) = (name.to_ascii_lowercase(), quant.to_ascii_lowercase());
    let trim = low.strip_suffix(".gguf").unwrap_or(&low);
    if q.is_empty() {
        return None;
    }
    let b = trim.rsplit('/').next().unwrap_or(trim);
    if b == q {
        return Some(0);
    }
    let ud_mismatch = !q.starts_with("ud-")
        && (b == format!("ud-{q}")
            || b.strip_suffix(&format!("ud-{q}"))
                .is_some_and(|p| p.ends_with(|c: char| !c.is_ascii_alphanumeric())));
    if !ud_mismatch && (b.ends_with(&format!("-{q}")) || b.ends_with(&format!(".{q}"))) {
        return Some(1);
    }
    trim.rsplit_once('/')
        .is_some_and(|(d, _)| d.split('/').any(|s| s == q))
        .then_some(2)
}

fn unique_best_match<'a, T>(mut matches: Vec<(u8, &'a str, T)>, quant: &str) -> Result<Option<T>> {
    let Some(best_rank) = matches.iter().map(|(r, _, _)| *r).min() else {
        return Ok(None);
    };
    matches.retain(|(r, _, _)| *r == best_rank);
    if matches.len() > 1 {
        let mut names: Vec<&str> = matches.iter().map(|(_, n, _)| *n).collect();
        names.sort_unstable();
        return Err(CliError::ValidationFailed(format!(
            "Ambiguous quant '{quant}' matches multiple GGUF candidates: {}",
            names.join(", ")
        )));
    }
    Ok(matches.into_iter().next().map(|(_, _, v)| v))
}

pub(crate) fn pick_gguf_shard_group_for_quant(
    c: &[(String, Vec<String>)],
    quant: Option<&str>,
) -> Result<Option<Vec<String>>> {
    let Some(q) = quant else {
        return Ok(pick_gguf_shard_group(c));
    };
    let matches = c
        .iter()
        .filter_map(|(p, f)| exact_quant_match_rank(p, q).map(|r| (r, p.as_str(), f.clone())))
        .collect();
    unique_best_match(matches, q)
}

pub(crate) fn select_single_gguf_for_quant<'a>(
    gguf_files: &[&'a str],
    quant: &str,
) -> Result<Option<&'a str>> {
    let matches = gguf_files
        .iter()
        .copied()
        .filter_map(|f| exact_quant_match_rank(f, quant).map(|r| (r, f, f)))
        .collect();
    unique_best_match(matches, quant)
}

#[cfg(test)]
#[path = "quant_select_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "quant_suffix_tests.rs"]
mod suffix_tests;
