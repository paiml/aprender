//! `pv discharge gate`: every proof obligation of the three areas (inference, compute, training) is proved, exempt
//! or open, and the open ones may only get fewer.
//!
//! - [`registry`]: `contracts/proof-areas.json` says which contracts and which code belong to an area.
//! - [`standing`]: what one obligation is worth. Only a theorem that a fresh discharge lists and that a Challenge
//!   file pins is a proof; only a written reason with a Rust test that runs is an exemption.
//! - [`evidence`]: which contracts are tied to the code of an area, whatever the registry says.
//! - [`base`]: what the tree looked like at the merge base.
//! - [`judge`]: the rules. It starts no Lean.

pub mod base;
pub mod evidence;
pub mod judge;
pub mod registry;
pub mod standing;

use std::collections::BTreeMap;

use crate::schema::{Contract, ProofObligation};

/// The obligations of a contract by a name that stays when others come and go: the id, else the property. A name
/// used twice gets a number, so dropping one of the two is still seen.
#[must_use]
pub fn named(contract: &Contract) -> Vec<(String, &ProofObligation)> {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    contract
        .proof_obligations
        .iter()
        .map(|ob| {
            let id = ob.id.as_deref().map(str::trim).filter(|id| !id.is_empty());
            let base = id.map_or_else(|| one_line(&ob.property), str::to_string);
            let n = seen.entry(base.clone()).or_default();
            *n += 1;
            let name = if *n == 1 { base } else { format!("{base}~{n}") };
            (name, ob)
        })
        .collect()
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests;
