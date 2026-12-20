//! Default quant priority ladder for sharded GGUF group selection (FUJ-05a1).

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

#[cfg(test)]
#[path = "quant_select_tests.rs"]
mod tests;
