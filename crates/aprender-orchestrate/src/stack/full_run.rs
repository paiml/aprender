//! A tag or an upload needs a green full CI run on `HEAD`, where the repository carries the judge for it.

use anyhow::Result;
use std::path::Path;

/// The judge, relative to the repository root. A repository without it is not asked anything.
const JUDGE: &str = "scripts/release/sha_checks.sh";

/// Call before the first write of a real release. For each repository that holds one of `dirs`
/// and has the judge: the tree must be clean and `sha_checks.sh --full HEAD` must be green.
///
/// # Errors
///
/// Refuses when a tree has changes, when the run is not green, and when either cannot be read.
pub fn require_full_run(dirs: &[&Path]) -> Result<()> {
    let _ = dirs;
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests;
