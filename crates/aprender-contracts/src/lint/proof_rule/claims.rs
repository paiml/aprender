//! The `lean_proofs:` entries of the contracts: which theorem proves which changed item, and which test ties them.

use std::path::Path;

use serde::Deserialize;
use serde_yaml::Value;

use crate::discharge::reach::Crates;
use crate::discharge::tested::{self, Cited};
use crate::ontology::extract::lean::references_of;
use crate::ontology::extract::pv_contract::Document;

/// One `lean_proofs:` entry.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Claim {
    /// The changed item's key, as the rule prints it.
    pub item: String,
    /// The theorem's full name.
    pub theorem: String,
    /// `crates/<crate>/src/<file>.rs::<fn>`.
    pub test: String,
}

/// A claim with the contract file it stands in.
pub struct Bound {
    pub claim: Claim,
    /// The contract's path. Names are not unique: two files may share one.
    pub contract: String,
    cited: Vec<Cited>,
    /// The names this file binds the way `pv discharge` reads them.
    read: Vec<String>,
    /// Other keys of this file that write the theorem, for the message.
    elsewhere: Vec<String>,
}

/// Every entry of the corpus, and one line for each that is not an entry.
pub fn claims(documents: &[Document]) -> (Vec<Bound>, Vec<String>) {
    let (mut bound, mut bad) = (Vec::new(), Vec::new());
    for (_, path, doc) in documents {
        let Some(list) = doc.get("lean_proofs") else {
            continue;
        };
        match serde_yaml::from_value::<Vec<Claim>>(list.clone()) {
            Ok(list) => bound.extend(list.into_iter().map(|claim| Bound {
                read: references_of(doc),
                elsewhere: keys_naming(doc, &claim.theorem),
                claim,
                contract: path.clone(),
                cited: tested::cited_in(doc),
            })),
            Err(e) => bad.push(format!(
                "{path}: `lean_proofs` is not a list of `item`, `theorem`, `test`: {e}"
            )),
        }
    }
    (bound, bad)
}

impl Bound {
    /// Why the theorem is not bound: `pv discharge` reads `lean_theorem:` of an equation or a proof obligation, so a
    /// name under any other key is pinned by no axiom check.
    pub fn unbound(&self) -> Option<String> {
        let name = &self.claim.theorem;
        if self.read.iter().any(|r| r == name) {
            return None;
        }
        let other: String = self
            .elsewhere
            .iter()
            .map(|key| format!("; this file writes it under `{key}`, which is not read"))
            .collect();
        Some(format!(
            "{}: `{name}` is not bound: only `lean_theorem:` of an equation or a proof obligation binds a theorem, by \
             its full name{other}",
            self.contract
        ))
    }

    /// Why the entry's test does not tie its theorem to the code; `None` when it runs and its own file cites it.
    pub fn test_refusal(&self, root: &Path, crates: &mut Crates) -> Option<String> {
        test_refusal(root, crates, &self.claim.test, &self.cited, &self.contract)
    }
}

/// Why `test` does not tie an entry of `contract` to the code: it does not run, or `cited` does not name it.
pub(super) fn test_refusal(
    root: &Path,
    crates: &mut Crates,
    test: &str,
    cited: &[Cited],
    contract: &str,
) -> Option<String> {
    let (name, package) = match tested::runs(root, test, false, crates) {
        Ok(found) => found,
        Err(why) => return Some(format!("{contract}: {why}")),
    };
    let cites = cited.iter().filter(|c| c.selects(&name, &package));
    let bare: Vec<bool> = cites.map(|c| c.bare).collect();
    if bare.is_empty() {
        return Some(format!(
            "{contract}: no `falsification_tests` entry of this file runs `{test}`: the entry and the test's citation \
             must stand in the same file, another file of the same name does not count"
        ));
    }
    if !bare.iter().all(|b| *b) {
        return None;
    }
    // Every command that names it has the flag: it must run without the default features.
    let why = tested::runs(root, test, true, crates).err()?;
    Some(format!("{contract}: with --no-default-features {why}"))
}

/// The key paths under which `doc` writes `name`, the `lean_proofs` block aside.
fn keys_naming(doc: &Value, name: &str) -> Vec<String> {
    let mut out = Vec::new();
    find(doc, "", name, &mut out);
    out
}

fn find(node: &Value, at: &str, name: &str, out: &mut Vec<String>) {
    match node {
        Value::String(text) if text == name => out.push(at.to_string()),
        Value::Sequence(list) => list.iter().for_each(|v| find(v, at, name, out)),
        Value::Mapping(map) => {
            for (key, value) in map {
                let Some(key) = key.as_str() else {
                    continue;
                };
                if at.is_empty() && key == "lean_proofs" {
                    continue;
                }
                let below = if at.is_empty() {
                    key.to_string()
                } else {
                    format!("{at}.{key}")
                };
                find(value, &below, name, out);
            }
        }
        _ => {}
    }
}
#[cfg(test)]
#[path = "claims_tests.rs"]
mod tests;
