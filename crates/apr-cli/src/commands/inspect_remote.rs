//! Remote pre-download inspection for `apr inspect hf://org/repo[:quant][@rev]` (FUJ-07b).
use crate::error::{CliError, Result};
use serde::Serialize;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub(crate) struct RemoteInspectReport {
    pub source: String,
    pub quant: Option<String>,
    pub files: Vec<String>,
    pub size_bytes: u64,
    pub license: Option<String>,
    pub vram_required_bytes: u64,
    pub fit_tier: String,
    pub gguf_magic_ok: Option<bool>,
}

pub(crate) fn estimate_fit_tier(size_bytes: u64) -> (u64, String) {
    let req = ((size_bytes as f64) * 1.15).ceil() as u64;
    let g = 1_073_741_824u64;
    let tier = match req {
        r if r <= 8 * g => "fits 8 GB",
        r if r <= 16 * g => "fits 16 GB",
        r if r <= 24 * g => "fits 24 GB",
        r if r <= 48 * g => "fits 48 GB",
        r if r <= 128 * g => "fits 128 GB UMA / hybrid",
        _ => "requires multi-GPU / >128 GB",
    };
    (req, tier.into())
}

fn parse_remote_ref(source: &str) -> Result<(String, String, Option<String>, String)> {
    let path = source
        .strip_prefix("hf://")
        .ok_or_else(|| CliError::InvalidFormat(source.into()))?;
    let (org, rest) = path.split_once('/').unwrap_or(("", ""));
    let (rq, rev) = rest
        .rsplit_once('@')
        .map_or((rest, "main"), |(l, r)| (l, r));
    let (repo, quant) = rq
        .rsplit_once(':')
        .map_or((rq, None), |(r, q)| (r, Some(q.into())));
    if org.is_empty() || repo.is_empty() || rev.is_empty() || quant.as_deref() == Some("") {
        return Err(CliError::InvalidFormat(format!(
            "Invalid hf:// target: {source}"
        )));
    }
    Ok((org.into(), repo.into(), quant, rev.into()))
}

fn probe_gguf_magic(url: &str) -> Option<bool> {
    let mut magic = [0u8; 4];
    let resp = ureq::get(url).header("Range", "bytes=0-3").call().ok()?;
    resp.into_body().into_reader().read_exact(&mut magic).ok()?;
    Some(&magic == b"GGUF")
}

fn extract_license(body: &serde_json::Value) -> Option<String> {
    body["cardData"]["license"]
        .as_str()
        .map(String::from)
        .or_else(|| {
            body["tags"]
                .as_array()?
                .iter()
                .find_map(|t| t.as_str()?.strip_prefix("license:").map(String::from))
        })
}

fn collect_matching_ggufs(body: &serde_json::Value, quant: Option<&str>) -> (Vec<String>, u64) {
    let q_low = quant.map(str::to_ascii_lowercase);
    let (mut files, mut size_bytes) = (Vec::new(), 0u64);
    for s in body["siblings"].as_array().into_iter().flatten() {
        let Some(name) = s["rfilename"].as_str() else {
            continue;
        };
        let low = name.to_ascii_lowercase();
        let Some(stem) = low.strip_suffix(".gguf") else {
            continue;
        };
        let matched = q_low.as_deref().is_none_or(|q| {
            stem == q || stem.contains(&format!("-{q}")) || stem.starts_with(&format!("{q}-"))
        });
        if matched {
            files.push(name.into());
            size_bytes += s["size"]
                .as_u64()
                .or_else(|| s["lfs"]["size"].as_u64())
                .unwrap_or(0);
        }
    }
    (files, size_bytes)
}

pub(crate) fn inspect_remote_hf(source: &str) -> Result<RemoteInspectReport> {
    super::offline::guard(&format!("inspect {source}"))?;
    let (org, repo, quant, rev) = parse_remote_ref(source)?;
    let ep = match std::env::var(super::hf_endpoint::HF_ENDPOINT_ENV) {
        Ok(r) => super::hf_endpoint::parse_endpoint(&r)
            .map_err(|e| CliError::ValidationFailed(e.to_string()))?,
        Err(_) => super::hf_endpoint::DEFAULT_HF_ENDPOINT.into(),
    };
    let seg = if rev == "main" {
        String::new()
    } else {
        format!("/revision/{rev}")
    };
    let mut resp = ureq::get(&format!("{ep}/api/models/{org}/{repo}{seg}?blobs=true"))
        .call()
        .map_err(|e| CliError::NetworkError(e.to_string()))?;
    let txt = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| CliError::NetworkError(e.to_string()))?;
    let body: serde_json::Value =
        serde_json::from_str(&txt).map_err(|e| CliError::ValidationFailed(e.to_string()))?;
    let license = extract_license(&body);
    let (files, size_bytes) = collect_matching_ggufs(&body, quant.as_deref());
    if files.is_empty() && quant.is_some() {
        return Err(CliError::ValidationFailed(format!(
            "No GGUF matching quant in {org}/{repo}"
        )));
    }
    let gguf_magic_ok = files
        .first()
        .and_then(|f| probe_gguf_magic(&format!("{ep}/{org}/{repo}/resolve/{rev}/{f}")));
    let (vram_required_bytes, fit_tier) = estimate_fit_tier(size_bytes);
    Ok(RemoteInspectReport {
        source: source.into(),
        quant,
        files,
        size_bytes,
        license,
        vram_required_bytes,
        fit_tier,
        gguf_magic_ok,
    })
}

pub(crate) fn run_remote_inspect(source: &str, json_output: bool) -> Result<()> {
    let r = inspect_remote_hf(source)?;
    if json_output {
        println!("{}", serde_json::to_string_pretty(&r).unwrap_or_default());
        return Ok(());
    }
    let g = 1_073_741_824.0;
    println!(
        "Source:   {}\nQuant:    {}\nFiles:    {} ({:.2} GB)\nLicense:  {}\nRAM/VRAM: {:.2} GB est. ({})",
        r.source,
        r.quant.as_deref().unwrap_or("all"),
        r.files.len(),
        r.size_bytes as f64 / g,
        r.license.as_deref().unwrap_or("unknown"),
        r.vram_required_bytes as f64 / g,
        r.fit_tier
    );
    Ok(())
}

/// Dispatch `apr inspect`: handle `hf://` URIs remotely without downloading, else local inspect.
pub(crate) fn run_or_local(
    path: &Path,
    vocab: bool,
    filters: bool,
    weights: bool,
    json: bool,
    quality: bool,
) -> Result<()> {
    if let Some(s) = path.to_str().filter(|s| s.starts_with("hf://")) {
        return run_remote_inspect(s, json);
    }
    super::inspect::run(path, vocab, filters, weights, json, quality)
}

#[cfg(test)]
#[path = "inspect_remote_tests.rs"]
mod tests;
