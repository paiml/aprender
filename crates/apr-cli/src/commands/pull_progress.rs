//! TTY progress formatting, Range resume & ETag/SHA-256 verification (FUJ-07a).
use crate::commands::pull::FileChecksum;
use crate::error::{CliError, Result};
use sha2::{Digest, Sha256};
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

/// Format a TTY progress bar line: `% • GB • MB/s • ETA`.
pub(crate) fn format_progress_line(downloaded: u64, total: u64, elapsed_secs: f64) -> String {
    let gb_done = downloaded as f64 / 1_073_741_824.0;
    let mb_s = if elapsed_secs > 1e-6 {
        (downloaded as f64 / 1_048_576.0) / elapsed_secs
    } else {
        0.0
    };
    if total == 0 {
        return format!("  {gb_done:.2} GB • {mb_s:.1} MB/s");
    }
    let gb_total = total as f64 / 1_073_741_824.0;
    let pct = ((downloaded as f64 / total as f64) * 100.0).min(100.0);
    let filled = ((pct / 5.0).round() as usize).min(20);
    let rem = total.saturating_sub(downloaded);
    let eta_s = if rem == 0 || mb_s <= 1e-6 {
        0
    } else {
        ((rem as f64 / 1_048_576.0) / mb_s).ceil() as u64
    };
    format!(
        "  [{}{}] {pct:5.1}% • {gb_done:.2}/{gb_total:.2} GB • {mb_s:.1} MB/s • ETA {eta_s}s",
        "=".repeat(filled),
        " ".repeat(20 - filled)
    )
}

/// Extract a lowercase 64-hex SHA-256 digest from an HTTP `ETag` or `X-Linked-Etag` header.
pub(crate) fn normalize_etag_sha256(raw: Option<&str>) -> Option<String> {
    let t = raw?.trim();
    let c = t.strip_prefix("W/").unwrap_or(t).trim_matches('"');
    (c.len() == 64 && c.bytes().all(|b| b.is_ascii_hexdigit())).then(|| c.to_ascii_lowercase())
}

/// Staging `.part` path for resumable HTTP Range downloads.
pub(crate) fn part_path_for(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.part", path.display()))
}

fn open_part_file(
    part: &Path,
    resumed: bool,
    hasher: &mut blake3::Hasher,
    sha: &mut Sha256,
) -> Result<(std::fs::File, u64)> {
    if !resumed {
        return Ok((std::fs::File::create(part)?, 0));
    }
    let mut prev = std::fs::File::open(part)?;
    let mut buf = vec![0u8; 64 * 1024];
    let mut done = 0u64;
    loop {
        let n = prev.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        sha.update(&buf[..n]);
        done += n as u64;
    }
    Ok((std::fs::OpenOptions::new().append(true).open(part)?, done))
}

fn emit_progress(
    downloaded: u64,
    total: u64,
    started: std::time::Instant,
    is_tty: bool,
    last_pct: &mut u64,
) {
    if total == 0 {
        return;
    }
    if is_tty {
        eprint!(
            "\r{}",
            format_progress_line(downloaded, total, started.elapsed().as_secs_f64())
        );
        io::stderr().flush().ok();
    } else {
        let pct = downloaded * 100 / total;
        if pct / 10 > *last_pct / 10 {
            print!(" {}%", pct);
            io::stdout().flush().ok();
            *last_pct = pct;
        }
    }
}

fn verify_etag_sha256(
    expected: Option<String>,
    sha: Sha256,
    part: &Path,
    path: &Path,
) -> Result<()> {
    if let Some(exp) = expected {
        let actual = format!("{:x}", sha.finalize());
        if actual != exp {
            let _ = std::fs::remove_file(part);
            return Err(CliError::NetworkError(format!(
                "SHA-256 mismatch for '{}': expected {exp}, got {actual}",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Resumable HTTP Range download with TTY progress & BLAKE3/SHA-256 verification.
pub(crate) fn stream_resumable_download(
    mut req: ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    path: &Path,
    on_401: impl FnOnce() -> String,
) -> Result<FileChecksum> {
    let part = part_path_for(path);
    let existing = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if existing > 0 {
        req = req.header("Range", &format!("bytes={existing}-"));
    }
    let resp = req.call().map_err(|e| match &e {
        ureq::Error::StatusCode(401) => CliError::NetworkError(on_401()),
        _ => CliError::NetworkError(format!("Download failed: {e}")),
    })?;
    let resumed = resp.status() == 206 && existing > 0;
    let etag = resp
        .headers()
        .get("X-Linked-Etag")
        .or_else(|| resp.headers().get("ETag"))
        .and_then(|v| v.to_str().ok());
    let expected_sha = normalize_etag_sha256(etag);
    let clen = resp
        .headers()
        .get("Content-Length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let total = if clen == 0 {
        0
    } else if resumed {
        existing + clen
    } else {
        clen
    };
    let (mut hasher, mut sha) = (blake3::Hasher::new(), Sha256::new());
    let (mut file, mut downloaded) = open_part_file(&part, resumed, &mut hasher, &mut sha)?;
    let (started, is_tty) = (std::time::Instant::now(), io::stderr().is_terminal());
    let mut reader = resp.into_body().into_reader();
    let (mut buf, mut last_pct) = (vec![0u8; 64 * 1024], 0u64);
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| CliError::NetworkError(format!("Read failed: {e}")))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        sha.update(&buf[..n]);
        downloaded += n as u64;
        emit_progress(downloaded, total, started, is_tty, &mut last_pct);
    }
    if is_tty && total > 0 {
        eprintln!();
    }
    if total > 0 && downloaded != total {
        return Err(CliError::NetworkError(format!(
            "Download incomplete for '{}': expected {total} bytes, got {downloaded} bytes",
            path.display()
        )));
    }
    verify_etag_sha256(expected_sha, sha, &part, path)?;
    drop(file);
    std::fs::rename(&part, path)?;
    Ok(FileChecksum {
        size: downloaded,
        blake3: hasher.finalize().to_hex().to_string(),
    })
}

#[cfg(test)]
#[path = "pull_progress_tests.rs"]
mod tests;
