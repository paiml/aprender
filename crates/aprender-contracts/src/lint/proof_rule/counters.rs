//! The `inner_counters:` entries of the contracts. A number that only serves the code itself and never leaves it owes
//! a test and no theorem. `pv` cannot see whether it leaves, so every entry it uses is printed for the reader.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use super::claims::test_refusal;
use crate::discharge::reach::Crates;
use crate::discharge::tested::{self, Cited};
use crate::ontology::extract::pv_contract::Document;

/// One `inner_counters:` entry.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Counter {
    /// The changed item's key, as the rule prints it. One item: no pattern, no file.
    pub item: String,
    /// Which number of the item it is.
    pub counter: String,
    /// Why that number does not leave the code.
    pub why: String,
    /// `crates/<crate>/src/<file>.rs::<fn>`.
    pub test: String,
    /// The form of the item the entry was judged for, as the rule prints it.
    pub form: String,
}

/// An entry with the contract file it stands in.
pub struct Entry {
    pub counter: Counter,
    pub contract: String,
    cited: Vec<Cited>,
}

/// Every entry of the corpus, and one line for each that cannot be one.
pub fn entries(documents: &[Document]) -> (Vec<Entry>, Vec<String>) {
    let (mut out, mut bad) = (Vec::new(), Vec::new());
    for (_, path, doc) in documents {
        let Some(list) = doc.get("inner_counters") else {
            continue;
        };
        let list = match serde_yaml::from_value::<Vec<Counter>>(list.clone()) {
            Ok(list) => list,
            Err(e) => {
                bad.push(format!(
                    "{path}: `inner_counters` is not a list of `item`, `counter`, `why`, `test`, `form`: {e}"
                ));
                continue;
            }
        };
        for counter in list {
            if counter.item.starts_with("file:") {
                let item = counter.item;
                bad.push(format!(
                    "{path}: `{item}`: an entry covers one item of code, never a file"
                ));
                continue;
            }
            out.push(Entry {
                counter,
                contract: path.clone(),
                cited: tested::cited_in(doc),
            });
        }
    }
    (out, bad)
}

/// The name of an item's form, which its entry must give.
pub fn form_name(forms: &[String]) -> String {
    blake3::hash(forms.join("\n").as_bytes()).to_hex()[..16].to_string()
}

impl Entry {
    /// Why the entry does not cover its item in the form `now`; `None` when it does.
    pub fn refusal(&self, now: &str, root: &Path, crates: &mut Crates) -> Option<String> {
        if self.counter.form != now {
            return Some(format!(
                "{}: the entry was judged for form {}, and the item has another now",
                self.contract, self.counter.form
            ));
        }
        test_refusal(
            root,
            crates,
            &self.counter.test,
            &self.cited,
            &self.contract,
        )
    }

    /// The line the reader of the gate gets.
    pub fn note(&self) -> String {
        let Counter {
            item, counter, why, ..
        } = &self.counter;
        format!(
            "`{item}` owes no theorem as an inner counter (`{counter}`): {why} [{}]",
            self.contract
        )
    }
}

/// One line for each entry this change writes for an item it does not change: written ahead, it would cover a later
/// change that nobody judged. An entry BASE already has is silent.
pub fn ahead(now: &[Entry], was: &[Entry], changed: &BTreeMap<String, String>) -> Vec<String> {
    let old = |e: &Entry| {
        let same = |w: &Counter| w.item == e.counter.item && w.form == e.counter.form;
        was.iter().any(|w| same(&w.counter))
    };
    now.iter()
        .filter(|e| !changed.contains_key(&e.counter.item) && !old(e))
        .map(|e| {
            format!(
                "{}: `{}` has a new `inner_counters:` entry and this change does not change it (a key is exact, never \
                 a pattern)",
                e.contract, e.counter.item
            )
        })
        .collect()
}

#[cfg(test)]
#[path = "counters_tests.rs"]
mod tests;
