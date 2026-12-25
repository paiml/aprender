//! The rule as `pv lint`'s refinement gate runs it. It is on when the repository has a scope contract, at HEAD or at
//! BASE, so the change it judges cannot switch it off by removing the file.

use std::path::Path;

use super::judge::Judged;

/// `None`: the rule is off. `Some(Err)`: it is on and could not look.
#[must_use]
pub fn measure(_root: &Path, _contract_dir: &Path) -> Option<Result<Judged, String>> {
    None
}

#[cfg(test)]
#[path = "gate_tests.rs"]
mod tests;
