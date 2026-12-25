//! The `inner_counters:` entries of the contracts. A number that only serves the code itself and never leaves it owes
//! a test and no theorem. `pv` cannot see whether it leaves, so every entry it uses is printed for the reader.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::discharge::reach::Crates;
use crate::ontology::extract::pv_contract::Document;

/// One `inner_counters:` entry.
#[derive(Debug, Clone, Deserialize)]
pub struct Counter {
    pub item: String,
    pub counter: String,
    pub why: String,
    pub test: String,
    pub form: String,
}

/// An entry with the contract file it stands in.
pub struct Entry {
    pub counter: Counter,
    pub contract: String,
}

/// Every entry of the corpus, and one line for each that cannot be one.
pub fn entries(_documents: &[Document]) -> (Vec<Entry>, Vec<String>) {
    (Vec::new(), Vec::new())
}

/// The name of an item's form, which its entry must give.
pub fn form_name(_forms: &[String]) -> String {
    String::new()
}

impl Entry {
    /// Why the entry does not cover its item in the form `now`; `None` when it does.
    pub fn refusal(&self, _now: &str, _root: &Path, _crates: &mut Crates) -> Option<String> {
        None
    }

    /// The line the reader of the gate gets.
    pub fn note(&self) -> String {
        String::new()
    }
}

/// One line for each entry this change writes for an item it does not change.
pub fn ahead(_now: &[Entry], _was: &[Entry], _changed: &BTreeMap<String, String>) -> Vec<String> {
    Vec::new()
}

#[cfg(test)]
#[path = "counters_tests.rs"]
mod tests;
