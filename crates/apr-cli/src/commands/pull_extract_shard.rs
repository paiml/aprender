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

fn part_path_for(path: &Path) -> std::path::PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".part");
    std::path::PathBuf::from(os)
}

fn validate_content_range(header: Option<&str>, expected_start: u64) -> Result<()> {
    let prefix = format!("bytes {expected_start}-");
    match header {
        Some(val) if val.starts_with(&prefix) => Ok(()),
        other => Err(CliError::NetworkError(format!(
            "HTTP 206 Content-Range mismatch: expected prefix '{prefix}', got {other:?}"
        ))),
    }
}

fn seed_hasher_from_part(part_path: &Path, hasher: &mut blake3::Hasher) -> Result<u64> {
    let mut f = std::fs::File::open(part_path)?;
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok(total)
}

/// GH-213 / FUJ-07: Download a file with HTTP Range resume and incremental BLAKE3 hashing.
///
/// Stages into `<path>.part` and atomically renames to `<path>` on completion.
/// Preserves `<path>.part` on incomplete transfers so subsequent pulls resume via
/// `Range: bytes=<offset>-` and verifies `Content-Range` before appending.
pub(crate) fn download_file_with_progress(url: &str, path: &Path) -> Result<FileChecksum> {
    let part_path = part_path_for(path);
    let resume_from = std::fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    let mut req = hf_get(url)?;
    if resume_from > 0 {
        req = req.header("Range", &format!("bytes={resume_from}-"));
    }
    let response = req.call().map_err(|e| match &e {
        ureq::Error::StatusCode(401) => CliError::NetworkError(format_gated_model_error(url)),
        ureq::Error::StatusCode(416) if resume_from > 0 => {
            let _ = std::fs::remove_file(&part_path);
            CliError::NetworkError(format!(
                "Stale partial download cleared (HTTP 416) for '{}'; retry pull",
                path.display()
            ))
        }
        _ => CliError::NetworkError(format!("Download failed: {e}")),
    })?;

    let content_len = response
        .headers()
        .get("Content-Length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);

    let mut hasher = blake3::Hasher::new();
    let (mut file, mut downloaded, total) = if resume_from > 0 && response.status() == 206 {
        let cr = response
            .headers()
            .get("Content-Range")
            .and_then(|v| v.to_str().ok());
        validate_content_range(cr, resume_from)?;
        let existing = seed_hasher_from_part(&part_path, &mut hasher)?;
        let f = std::fs::OpenOptions::new().append(true).open(&part_path)?;
        let total = if content_len > 0 {
            existing.saturating_add(content_len)
        } else {
            0
        };
        (f, existing, total)
    } else {
        (std::fs::File::create(&part_path)?, 0u64, content_len)
    };

    let mut reader = response.into_body().into_reader();
    let mut buf = vec![0u8; 64 * 1024];
    let mut last_pct: u64 = 0;

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| CliError::NetworkError(format!("Read failed: {e}")))?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        io::Write::write_all(&mut file, chunk)?;
        hasher.update(chunk);
        downloaded += n as u64;

        if total > 0 {
            let pct = downloaded * 100 / total;
            if pct / 10 > last_pct / 10 {
                print!(" {}%", pct);
                io::stdout().flush().ok();
                last_pct = pct;
            }
        }
    }

    // GH-213: Verify Content-Length match (keep .part on disk for HTTP Range resume)
    if total > 0 && downloaded != total {
        return Err(CliError::NetworkError(format!(
            "Download incomplete for '{}': expected {} bytes, got {} bytes",
            path.display(),
            total,
            downloaded
        )));
    }

    file.flush()?;
    drop(file);
    std::fs::rename(&part_path, path)?;

    Ok(FileChecksum {
        size: downloaded,
        blake3: hasher.finalize().to_hex().to_string(),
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
