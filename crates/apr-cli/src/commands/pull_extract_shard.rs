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

/// FUJ-07b: Format download progress as `% • GB • MB/s • ETA`.
pub(crate) fn format_download_progress(downloaded: u64, total: u64, elapsed_secs: f64) -> String {
    let pct = if total > 0 {
        ((u128::from(downloaded.min(total)) * 100) / u128::from(total)) as u64
    } else {
        0
    };
    let dl_gb = downloaded as f64 / 1_000_000_000.0;
    let tot_gb = total as f64 / 1_000_000_000.0;
    let valid_t = elapsed_secs.is_finite() && elapsed_secs > 0.0;
    let mbps = if valid_t {
        (downloaded as f64 / 1_000_000.0) / elapsed_secs
    } else {
        0.0
    };
    let eta = if total > 0 && downloaded >= total {
        "0s".to_string()
    } else if valid_t && downloaded > 0 && total > downloaded {
        let rem = ((total - downloaded) as f64 * elapsed_secs / downloaded as f64).round() as u64;
        if rem >= 60 {
            format!("{}m{:02}s", rem / 60, rem % 60)
        } else {
            format!("{rem}s")
        }
    } else {
        "--".to_string()
    };
    format!("{pct}% • {dl_gb:.2}/{tot_gb:.2} GB • {mbps:.1} MB/s • ETA {eta}")
}

pub(crate) fn emit_download_progress(
    out: &mut dyn io::Write,
    downloaded: u64,
    total: u64,
    elapsed_secs: f64,
    last_bucket: &mut u64,
) -> io::Result<bool> {
    if total == 0 {
        return Ok(false);
    }
    let pct = ((u128::from(downloaded.min(total)) * 100) / u128::from(total)) as u64;
    let bucket = pct / 10;
    if bucket <= *last_bucket {
        return Ok(false);
    }
    *last_bucket = bucket;
    let line = format_download_progress(downloaded, total, elapsed_secs);
    if pct >= 100 {
        writeln!(out, "\r{line}")?;
    } else {
        write!(out, "\r{line}")?;
    }
    out.flush()?;
    Ok(true)
}

pub(crate) fn stream_download_with_progress(
    reader: &mut dyn Read,
    file: &mut dyn io::Write,
    progress: &mut dyn io::Write,
    total: u64,
    elapsed: &mut dyn FnMut() -> f64,
) -> Result<(u64, blake3::Hash)> {
    let mut hasher = blake3::Hasher::new();
    let mut downloaded: u64 = 0;
    let mut buf = vec![0u8; 64 * 1024];
    let mut last_bucket: u64 = 0;

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| CliError::NetworkError(format!("Read failed: {e}")))?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        file.write_all(chunk)?;
        hasher.update(chunk);
        downloaded += n as u64;
        emit_download_progress(progress, downloaded, total, elapsed(), &mut last_bucket)?;
    }
    Ok((downloaded, hasher.finalize()))
}

/// GH-213: Download a file with progress, computing BLAKE3 hash incrementally.
///
/// Returns a `FileChecksum` with the downloaded size and BLAKE3 hash.
/// Verifies that downloaded bytes match Content-Length when available.
fn download_file_with_progress(url: &str, path: &Path) -> Result<FileChecksum> {
    let response = hf_get(url)?.call().map_err(|e| match &e {
        ureq::Error::StatusCode(401) => CliError::NetworkError(format_gated_model_error(url)),
        _ => CliError::NetworkError(format!("Download failed: {e}")),
    })?;
    let started = std::time::Instant::now();
    download_response_with_progress(response, path, &mut io::stdout(), &mut || {
        started.elapsed().as_secs_f64()
    })
}

pub(crate) fn download_response_with_progress(
    response: ureq::http::Response<ureq::Body>,
    path: &Path,
    progress: &mut dyn io::Write,
    elapsed: &mut dyn FnMut() -> f64,
) -> Result<FileChecksum> {
    let total = response
        .headers()
        .get("Content-Length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);

    let mut file = std::fs::File::create(path)?;
    let mut reader = response.into_body().into_reader();
    let (downloaded, hash) =
        stream_download_with_progress(&mut reader, &mut file, progress, total, elapsed)?;

    // GH-213: Verify Content-Length match (catches incomplete transfers)
    if total > 0 && downloaded != total {
        // Remove the partial file
        let _ = std::fs::remove_file(path);
        return Err(CliError::NetworkError(format!(
            "Download incomplete for '{}': expected {} bytes, got {} bytes",
            path.display(),
            total,
            downloaded
        )));
    }

    Ok(FileChecksum {
        size: downloaded,
        blake3: hash.to_hex().to_string(),
    })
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
