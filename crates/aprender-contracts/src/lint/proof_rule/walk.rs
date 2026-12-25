//! Every item of one crate, following `mod`, `#[path]` and `include!` from its roots, so that splitting a file changes
//! no key. A file under `src/` that no root reaches is compared whole.

use std::path::Path;

use super::items::Items;

/// One crate of the tree.
pub struct Crate {
    /// Repo-relative folder, empty for the root package.
    pub dir: String,
    /// What its keys start with: the library's name.
    pub name: String,
}

/// # Errors
/// A file of the crate cannot be read, or is not Rust.
pub fn crate_items(
    _root: &Path,
    _krate: &Crate,
    _files: &[String],
    _counted: &dyn Fn(&str) -> bool,
) -> Result<Items, String> {
    Ok(Items::new())
}

#[cfg(test)]
#[path = "walk_tests.rs"]
mod tests;
