//! Repo-relative paths as the compiler reads them, and a file compared whole.

use std::path::Path;

/// The folder a repo-relative path is in; empty at the root.
pub fn parent(_path: &str) -> &str {
    ""
}

/// `path` as written in a file of `folder`, repo-relative. `None` when it leaves the repository.
pub fn join(_folder: &str, _path: &str) -> Option<String> {
    None
}

/// Does the file's name end in `.extension`?
pub fn has_extension(_file: &str, _extension: &str) -> bool {
    false
}

/// A whole file in one form.
///
/// # Errors
/// The file cannot be read.
pub fn whole_form(_at: &Path, _file: &str) -> Result<String, String> {
    Ok(String::new())
}

#[cfg(test)]
#[path = "paths_tests.rs"]
mod tests;
