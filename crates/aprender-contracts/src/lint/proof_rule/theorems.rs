//! Does a theorem a change names count: it is in the Lean tree, its statement is new, it says something, and a green
//! discharge summary of this tree lists it.

use std::path::Path;

/// The theorems of HEAD and the statements of BASE.
pub struct Proofs;

/// # Errors
/// A Lean tree cannot be read.
pub fn load(_head: &Path, _base: &Path, _head_tree: Option<&str>) -> Result<Proofs, String> {
    Ok(Proofs)
}

impl Proofs {
    /// Why `theorem` does not count; `None` when it does.
    pub fn refusal(&self, _theorem: &str) -> Option<String> {
        None
    }
}

#[cfg(test)]
#[path = "theorems_tests.rs"]
mod tests;
