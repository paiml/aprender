//! The `lean_proofs:` entries of the contracts: which theorem proves which changed item, and which test ties them.

use std::path::Path;

use crate::discharge::reach::Crates;
use crate::ontology::extract::pv_contract::Document;

/// One `lean_proofs:` entry.
pub struct Claim {
    pub item: String,
    pub theorem: String,
    pub test: String,
}

/// A claim with the contract file it stands in.
pub struct Bound {
    pub claim: Claim,
    pub contract: String,
}

/// Every entry of the corpus, and one line for each that is not an entry.
pub fn claims(_documents: &[Document]) -> (Vec<Bound>, Vec<String>) {
    (Vec::new(), Vec::new())
}

impl Bound {
    /// Why the theorem is not bound.
    pub fn unbound(&self) -> Option<String> {
        None
    }

    /// Why the entry's test does not tie its theorem to the code.
    pub fn test_refusal(&self, _root: &Path, _crates: &mut Crates) -> Option<String> {
        None
    }
}

#[cfg(test)]
#[path = "claims_tests.rs"]
mod tests;
