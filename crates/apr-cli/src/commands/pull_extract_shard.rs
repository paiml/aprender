/// Extract a shard filename from a "key": "value" pair.
///
/// GH-490: Validates that filenames contain no path separators or traversal
/// sequences to prevent writes outside the cache directory.
fn extract_shard_filename(kv_pair: &str) -> Option<String> {
    let colon_pos = kv_pair.rfind(':')?;
    let value = kv_pair[colon_pos + 1..].trim();
    let filename = value.trim_matches(|c: char| c == '"' || c.is_whitespace());
    if filename.ends_with(".safetensors")
        && !filename.is_empty()
        && !filename.contains('/')
        && !filename.contains('\\')
        && !filename.contains("..")
    {
        Some(filename.to_string())
    } else {
        None
    }
}

fn extract_shard_files_from_index(json: &str) -> Vec<String> {
    let Some(weight_map_start) = json.find("\"weight_map\"") else {
        return Vec::new();
    };
    let Some(entries) = find_brace_content(&json[weight_map_start..]) else {
        return Vec::new();
    };
    let mut sorted: Vec<String> = entries
        .split(',')
        .filter_map(extract_shard_filename)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    sorted.sort();
    sorted
}

fn home_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(std::path::PathBuf::from)
}

/// GH-229: Resolve HuggingFace auth token for gated models.
///
/// Priority: HF_TOKEN env var → ~/.huggingface/token file → ~/.cache/huggingface/token
fn resolve_hf_token() -> Option<String> {
    // Priority 1: Environment variable
    if let Ok(token) = std::env::var("HF_TOKEN") {
        if !token.is_empty() {
            return Some(token);
        }
    }
    // Priority 2: HuggingFace CLI token file
    if let Some(home) = home_dir() {
        for path in [
            home.join(".huggingface/token"),
            home.join(".cache/huggingface/token"),
        ] {
            if let Ok(token) = std::fs::read_to_string(&path) {
                let token = token.trim().to_string();
                if !token.is_empty() {
                    return Some(token);
                }
            }
        }
    }
    None
}

/// Build an authenticated ureq request if HF token is available.
///
/// CRUX-A-20: this is the single place every HuggingFace request in the
/// `pull` family (model API lookup, single-file streaming, shard index,
/// dataset listing, dataset file download) is constructed, so it is where
/// `--offline` is enforced. Returning `Result` rather than a bare `Request`
/// is deliberate: a future call site cannot reach the network without first
/// acknowledging that the request may be refused.
fn hf_get(url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithoutBody>> {
    hf_get_with_token(url, resolve_hf_token().as_deref())
}

pub(crate) fn hf_get_with_token(
    url: &str,
    token: Option<&str>,
) -> Result<ureq::RequestBuilder<ureq::typestate::WithoutBody>> {
    crate::commands::offline::guard(&format!("fetch {url}"))?;
    let req = ureq::get(url);
    Ok(match super::hf_host_guard::hf_bearer_header(url, token) {
        Some(hdr) => req.header("Authorization", &hdr),
        None => req,
    })
}

/// GH-355: Format a user-friendly error for HTTP 401 from HuggingFace gated models.
fn format_gated_model_error(url: &str) -> String {
    format_gated_model_error_inner(url, resolve_hf_token().is_some())
}

/// Inner implementation that takes has_token directly (testable without env var races).
fn format_gated_model_error_inner(url: &str, has_token: bool) -> String {
    if has_token {
        format!(
            "Access denied (HTTP 401) for {url}\n\
             Your HF_TOKEN was sent but lacks access to this gated model.\n\
             Request access at the model page on huggingface.co, then retry."
        )
    } else {
        format!(
            "Access denied (HTTP 401) for {url}\n\
             This is a gated model that requires authentication.\n\
             Set HF_TOKEN=hf_... or run: huggingface-cli login"
        )
    }
}

pub(crate) fn download_file(url: &str, path: &Path) -> Result<()> {
    let response = hf_get(url)?.call().map_err(|e| match &e {
        ureq::Error::StatusCode(404) => CliError::HttpNotFound(format!("HTTP 404: {url}")),
        ureq::Error::StatusCode(401) => CliError::NetworkError(format_gated_model_error(url)),
        _ => CliError::NetworkError(format!("Download failed: {e}")),
    })?;

    let mut file = std::fs::File::create(path)?;
    let mut reader = response.into_body().into_reader();
    std::io::copy(&mut reader, &mut file)?;

    Ok(())
}

fn parse_sha256_etag(raw: &str) -> Option<String> {
    let hex = raw.trim().trim_start_matches("W/").trim_matches('"');
    (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| hex.to_ascii_lowercase())
}

struct HashPair(blake3::Hasher, sha2::Sha256);

impl HashPair {
    fn seed_from_part(&mut self, part: &Path) -> Result<u64> {
        use sha2::Digest;
        let (mut f, mut buf, mut total) = (std::fs::File::open(part)?, [0u8; 64 * 1024], 0u64);
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                return Ok(total);
            }
            self.0.update(&buf[..n]);
            self.1.update(&buf[..n]);
            total += n as u64;
        }
    }
    fn verify_and_commit(
        self,
        sha: Option<&str>,
        (path, part, ep): (&Path, &Path, &Path),
        size: u64,
    ) -> Result<FileChecksum> {
        use sha2::Digest;
        if let Some(hex) = sha {
            let actual = format!("{:x}", self.1.finalize());
            if actual != hex {
                let _ = std::fs::remove_file(part);
                let _ = std::fs::remove_file(ep);
                return Err(CliError::NetworkError(format!(
                    "SHA-256 digest mismatch for '{}': expected {hex}, got {actual}",
                    part.display()
                )));
            }
        }
        std::fs::rename(part, path)?;
        let _ = std::fs::remove_file(ep);
        let blake3 = self.0.finalize().to_hex().to_string();
        Ok(FileChecksum { size, blake3 })
    }
}

fn handle_http_416(
    paths: (&Path, &Path, &Path),
    resume: u64,
    sha: Option<&str>,
    cr: Option<&str>,
) -> Result<FileChecksum> {
    let (path, part, ep) = paths;
    if let (Some(hex), true) = (
        sha,
        resume > 0 && cr == Some(format!("bytes */{resume}").as_str()),
    ) {
        use sha2::Digest;
        let mut h = HashPair(blake3::Hasher::new(), sha2::Sha256::new());
        let size = h.seed_from_part(part)?;
        return h.verify_and_commit(Some(hex), paths, size);
    }
    if resume > 0 {
        let _ = std::fs::remove_file(part);
        let _ = std::fs::remove_file(ep);
    }
    Err(CliError::NetworkError(format!(
        "HTTP 416 Range Not Satisfiable for '{}'; retry pull",
        path.display()
    )))
}

fn open_resume_part(
    part: &Path,
    resume: u64,
    (saved, resp): (Option<String>, Option<String>),
    (cr, cl): (Option<&str>, u64),
    h: &mut HashPair,
) -> Result<(std::fs::File, u64, u64, Option<String>)> {
    let Some(exp) = saved.filter(|_| resume > 0) else {
        return Err(CliError::NetworkError(
            "Unexpected HTTP 206 without Range request".into(),
        ));
    };
    let prefix = format!("bytes {resume}-");
    if !cr.is_some_and(|v| v.starts_with(&prefix)) {
        return Err(CliError::NetworkError(format!(
            "HTTP 206 Content-Range mismatch: expected prefix '{prefix}', got {cr:?}"
        )));
    }
    if resp.as_deref() != Some(exp.as_str()) {
        return Err(CliError::NetworkError(format!(
            "HTTP 206 ETag mismatch: expected {exp}, got {resp:?}"
        )));
    }
    let existing = h.seed_from_part(part)?;
    let file = std::fs::OpenOptions::new().append(true).open(part)?;
    let cr_tot = cr
        .and_then(|v| v.rsplit_once('/'))
        .and_then(|(_, t)| t.trim().parse().ok())
        .unwrap_or(0);
    let total = if cl > 0 {
        existing.saturating_add(cl)
    } else {
        cr_tot
    };
    Ok((file, existing, total, Some(exp)))
}

fn stream_body(
    r: &mut dyn Read,
    (f, h): (&mut std::fs::File, &mut HashPair),
    (mut dl, tot): (u64, u64),
) -> Result<u64> {
    use sha2::Digest;
    let (mut buf, mut last_pct) = (vec![0u8; 64 * 1024], 0u64);
    loop {
        let n = r
            .read(&mut buf)
            .map_err(|e| CliError::NetworkError(format!("Read failed: {e}")))?;
        if n == 0 {
            return Ok(dl);
        }
        io::Write::write_all(f, &buf[..n])?;
        h.0.update(&buf[..n]);
        h.1.update(&buf[..n]);
        dl += n as u64;
        if tot > 0 && dl * 100 / tot / 10 > last_pct / 10 {
            last_pct = dl * 100 / tot;
            print!(" {last_pct}%");
            io::stdout().flush().ok();
        }
    }
}

/// GH-213 / FUJ-07: Download with HTTP Range resume, ETag/SHA-256 verification, and BLAKE3.
pub(crate) fn download_file_with_progress(url: &str, path: &Path) -> Result<FileChecksum> {
    let part = std::path::PathBuf::from(format!("{}.part", path.display()));
    let ep = part.with_extension("part.etag");
    let p = (path, part.as_path(), ep.as_path());
    let resume = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let saved = (resume > 0)
        .then(|| std::fs::read_to_string(&ep).ok())
        .flatten()
        .and_then(|s| parse_sha256_etag(&s).map(|sha| (s.trim().to_string(), sha)));
    let mut req = hf_get(url)?;
    if let Some((ref raw, _)) = saved {
        req = req
            .header("Range", &format!("bytes={resume}-"))
            .header("If-Range", raw);
    }
    let cfg = req.config().http_status_as_error(false).build();
    let resp = cfg
        .call()
        .map_err(|e| CliError::NetworkError(format!("Download failed: {e}")))?;
    let status = resp.status().as_u16();
    let hdr = |k| {
        resp.headers()
            .get(k)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
    };
    let resp_etag = hdr("ETag").map(str::to_string);
    let cr = hdr("Content-Range");
    let resp_sha = resp_etag.as_deref().and_then(parse_sha256_etag);
    let saved_sha = saved.map(|s| s.1);
    match status {
        401 => return Err(CliError::NetworkError(format_gated_model_error(url))),
        416 => return handle_http_416(p, resume, saved_sha.as_deref(), cr),
        200 | 206 => {}
        _ => {
            return Err(CliError::NetworkError(format!(
                "Download failed: HTTP {status} for '{url}'"
            )))
        }
    }
    let cl = hdr("Content-Length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if status == 200 && cl == 0 && resp_sha.is_none() {
        let msg = format!(
            "Cannot verify completeness for '{}': missing Content-Length and 64-hex ETag",
            path.display()
        );
        return Err(CliError::NetworkError(msg));
    }
    use sha2::Digest;
    let mut h = HashPair(blake3::Hasher::new(), sha2::Sha256::new());
    let (mut file, downloaded, total, active_sha) = if status == 206 {
        open_resume_part(&part, resume, (saved_sha, resp_sha), (cr, cl), &mut h)?
    } else {
        let _ = std::fs::remove_file(&ep);
        let f = std::fs::File::create(&part)?;
        if let Some(ref raw) = resp_etag.filter(|_| resp_sha.is_some()) {
            let _ = std::fs::write(&ep, raw);
        }
        (f, 0, cl, resp_sha)
    };
    let mut reader = resp.into_body().into_reader();
    let downloaded = stream_body(&mut reader, (&mut file, &mut h), (downloaded, total))?;
    if total > 0 && downloaded != total {
        return Err(CliError::NetworkError(format!(
            "Download incomplete for '{}': expected {total} bytes, got {downloaded} bytes",
            path.display()
        )));
    }
    file.flush()?;
    drop(file);
    h.verify_and_commit(active_sha.as_deref(), p, downloaded)
}

/// Backward-compatible wrapper: resolve URI to string (for existing callers that expect String)
#[allow(dead_code)]
pub fn resolve_hf_uri(uri: &str) -> Result<String> {
    match resolve_hf_model(uri)? {
        ResolvedModel::SingleFile(s) => Ok(s),
        ResolvedModel::Sharded { org, repo, .. } => {
            // Return the index.json URI for backward compatibility
            Ok(format!(
                "hf://{}/{}/model.safetensors.index.json",
                org, repo
            ))
        }
    }
}
