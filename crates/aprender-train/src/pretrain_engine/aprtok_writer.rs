//! Streaming atomic writer for `.aprtok` binary token shards.

use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use super::aprtok_header::{AprtokHeader, TokenDtype, APRTOK_HEADER_BYTES, APRTOK_VERSION};
use super::{Blake3Digest, PretrainError, Result, TokenId};

/// Streams an `.aprtok` shard to a sibling temp file, fsyncs, and atomically renames into `path`.
pub fn write_aprtok(
    path: &Path,
    dtype: TokenDtype,
    vocab_hash: Blake3Digest,
    tokens: &[TokenId],
    doc_offsets: &[u64],
) -> Result<Blake3Digest> {
    validate_write_inputs(dtype, tokens, doc_offsets)?;
    let tmp_path = temp_path_for(path);
    let result = write_temp_and_commit(&tmp_path, path, dtype, vocab_hash, tokens, doc_offsets);
    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

fn validate_write_inputs(dtype: TokenDtype, tokens: &[TokenId], doc_offsets: &[u64]) -> Result<()> {
    if doc_offsets.is_empty() || doc_offsets[0] != 0 {
        return Err(PretrainError::InvalidConfig(
            "doc_offsets must be non-empty and start at 0".into(),
        ));
    }
    let _ = u32::try_from(doc_offsets.len())
        .map_err(|_| PretrainError::InvalidConfig("doc_offsets length exceeds u32::MAX".into()))?;
    for pair in doc_offsets.windows(2) {
        if pair[1] <= pair[0] || pair[1] > tokens.len() as u64 {
            return Err(PretrainError::InvalidConfig(
                "doc_offsets must be strictly increasing and <= token_count".into(),
            ));
        }
    }
    if dtype == TokenDtype::U16 && tokens.iter().any(|&t| u16::try_from(t).is_err()) {
        return Err(PretrainError::InvalidConfig("token exceeds u16::MAX".into()));
    }
    Ok(())
}

fn write_temp_and_commit(
    tmp_path: &Path,
    final_path: &Path,
    dtype: TokenDtype,
    vocab_hash: Blake3Digest,
    tokens: &[TokenId],
    doc_offsets: &[u64],
) -> Result<Blake3Digest> {
    let file = File::create(tmp_path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&[0u8; APRTOK_HEADER_BYTES])?;

    let mut hasher = blake3::Hasher::new();
    write_and_hash(&mut writer, &mut hasher, &vocab_hash)?;
    write_tokens(&mut writer, &mut hasher, dtype, tokens)?;
    for &off in doc_offsets {
        write_and_hash(&mut writer, &mut hasher, &off.to_le_bytes())?;
    }
    writer.flush()?;

    let digest = *hasher.finalize().as_bytes();
    let header = AprtokHeader {
        version: APRTOK_VERSION,
        dtype,
        flags: 0,
        token_count: tokens.len() as u64,
        doc_count: doc_offsets.len() as u64,
        blake3_digest: digest,
    };
    let mut file = writer.into_inner().map_err(|e| e.into_error())?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header.to_bytes())?;
    file.sync_all()?;
    drop(file);

    fs::rename(tmp_path, final_path)?;
    if let Some(parent) = final_path.parent() {
        sync_parent_dir(parent)?;
    }
    Ok(digest)
}

fn write_tokens(
    writer: &mut BufWriter<File>,
    hasher: &mut blake3::Hasher,
    dtype: TokenDtype,
    tokens: &[TokenId],
) -> Result<()> {
    match dtype {
        TokenDtype::U16 => {
            for &tok in tokens {
                let id = u16::try_from(tok).map_err(|_| {
                    PretrainError::InvalidConfig(format!("token {tok} exceeds u16::MAX"))
                })?;
                write_and_hash(writer, hasher, &id.to_le_bytes())?;
            }
        }
        TokenDtype::U32 => {
            for &tok in tokens {
                write_and_hash(writer, hasher, &tok.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

fn write_and_hash(
    writer: &mut BufWriter<File>,
    hasher: &mut blake3::Hasher,
    bytes: &[u8],
) -> Result<()> {
    writer.write_all(bytes)?;
    hasher.update(bytes);
    Ok(())
}

fn temp_path_for(path: &Path) -> PathBuf {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("shard.aprtok");
    let tmp_name = format!(".tmp_{name}_{}", std::process::id());
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

fn sync_parent_dir(dir: &Path) -> Result<()> {
    let target = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    let handle = File::open(target)?;
    if let Err(err) = handle.sync_all() {
        if !matches!(err.kind(), std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported)
        {
            return Err(err.into());
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "aprtok_tests.rs"]
mod tests;
