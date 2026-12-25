//! Repo-relative paths as the compiler reads them, and a file compared whole.

use std::path::Path;

use proc_macro2::TokenStream;

use super::tokens::canonical;

/// The folder a repo-relative path is in; empty at the root.
pub fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(folder, _)| folder)
}

/// `path` as written in a file of `folder`, repo-relative. `None` when it leaves the repository.
pub fn join(folder: &str, path: &str) -> Option<String> {
    let mut parts: Vec<&str> = folder.split('/').filter(|p| !p.is_empty()).collect();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }
    Some(parts.join("/"))
}

/// Does the file's name end in `.extension`?
pub fn has_extension(file: &str, extension: &str) -> bool {
    Path::new(file).extension().is_some_and(|e| e == extension)
}

/// A whole file in one form: its tokens when it is Rust that reads as tokens, else the hash of its bytes.
///
/// # Errors
/// The file cannot be read.
pub fn whole_form(at: &Path, file: &str) -> Result<String, String> {
    let bytes = std::fs::read(at).map_err(|e| format!("{file}: {e}"))?;
    let rust = has_extension(file, "rs").then(|| {
        std::str::from_utf8(&bytes)
            .ok()?
            .parse::<TokenStream>()
            .ok()
    });
    Ok(match rust.flatten() {
        Some(tokens) => canonical(tokens),
        None => blake3::hash(&bytes).to_hex().to_string(),
    })
}

#[cfg(test)]
#[path = "paths_tests.rs"]
mod tests;
