//! `model_kind_gate` for a build without the `inference` feature (#7294).
//!
//! The real gate reads a GGUF header through `realizar`, which `--no-default-features` does not link.
//! Without it no GGUF file is read, so no gate can refuse by kind: the kind-based entry points pass, as the
//! real gate does for a file whose header it cannot read. `refuse_gguf_path` still refuses by GGUF magic.

use crate::error::CliError;
use std::path::Path;

/// No header reader is linked, so nothing is refused.
pub(crate) fn refuse_non_generative_path(_path: &Path, _verb: &str) -> Result<(), CliError> {
    Ok(())
}

/// No header reader is linked, so nothing is refused.
pub(crate) fn refuse_non_generative_bytes(
    _model_bytes: &[u8],
    _verb: &str,
) -> Result<(), CliError> {
    Ok(())
}

/// No header reader is linked, so no file reads as an embedding model.
pub(crate) fn is_embedding_path(_path: &Path) -> bool {
    false
}

/// Refuse GGUF files and fail closed on unreadable paths (#7294, UMD-08).
///
/// `apr rerank` takes a BERT cross-encoder APR file and never GGUF, whatever its kind. Without
/// `inference` the kind is not parsed, so this gate refuses by GGUF magic bytes or `.gguf`
/// extension (including missing or empty `.gguf` files) and fails closed on non-`NotFound` read
/// errors (`EISDIR`, `EACCES`, `ENOTDIR`); only non-GGUF magic or nonexistent non-`.gguf` paths pass.
pub(crate) fn refuse_gguf_path(path: &Path, verb: &str) -> Result<(), CliError> {
    let is_gguf_ext = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let prefix = match super::model_header::read_prefix(path, 4) {
        Ok(p) => p,
        Err(e) if is_gguf_ext || e.kind() != std::io::ErrorKind::NotFound => {
            return Err(CliError::ModelLoadFailed(format!(
                "NOT_SUPPORTED: {}: {e}",
                path.display()
            )));
        }
        Err(_) => return Ok(()),
    };
    if prefix.as_slice() == b"GGUF" || is_gguf_ext {
        return Err(CliError::ModelLoadFailed(format!(
            "NOT_SUPPORTED: '{}' is a GGUF file: `apr {verb}` takes a BERT cross-encoder APR file, \
             not GGUF. This build has no `inference` feature, so its kind is not read; use `apr embed` \
             for an embedding model or `apr run` for a generative one.",
            path.display()
        )));
    }
    Ok(())
}
