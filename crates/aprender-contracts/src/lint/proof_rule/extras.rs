//! What a crate pulls in besides its Rust items: files read into an item, and what its manifest says about the code.

/// The files the items of `file` pull in with `include_str!` or `include_bytes!`, repo-relative.
pub fn included_data(_forms: &[String], _file: &str, _crate_dir: &str) -> Vec<String> {
    Vec::new()
}

/// What a manifest says about the code. Versions are left out.
///
/// # Errors
/// The text is not TOML.
pub fn manifest_code(_text: &str) -> Result<String, String> {
    Ok(String::new())
}

#[cfg(test)]
use super::tokens::canonical;

#[cfg(test)]
#[path = "extras_tests.rs"]
mod tests;
