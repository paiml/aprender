//! One parse per distinct contract text, shared by every reader in a run.
//!
//! A full `pv lint` asks for the whole corpus more than a dozen times: each gate lists the files and reads
//! them for itself, and the `refinement` gate reads a second tree that is mostly the same text. While a
//! [`Share`] is held, texts are kept with what they parsed to, so a reader that meets the same text again
//! gets the same document.
//!
//! The text itself is the key. Files are still read every time, so a file that changes during a run is
//! parsed again, and the readers need no agreement about paths or times.

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use serde_yaml::Value;

use crate::error::ContractError;
use crate::schema::{complete, Contract};

/// A contract file's text and, once somebody asked, what it parses to.
#[derive(Debug)]
pub(crate) struct Text {
    yaml: String,
    /// The strict parse, or the message it failed with.
    value: OnceLock<Result<Arc<Value>, String>>,
    /// `None` when the text is no contract. The error is not kept: it cannot be copied, and only the few
    /// files that fail to parse pay for asking twice.
    contract: OnceLock<Option<Arc<Contract>>>,
}

impl Text {
    pub(crate) fn yaml(&self) -> &str {
        &self.yaml
    }

    fn strict(&self) -> Result<&Arc<Value>, &str> {
        self.value
            .get_or_init(|| {
                serde_yaml::from_str(&self.yaml)
                    .map(Arc::new)
                    .map_err(|e: serde_yaml::Error| e.to_string())
            })
            .as_ref()
            .map_err(String::as_str)
    }

    /// `serde_yaml::from_str::<Value>(yaml).ok()`.
    pub(crate) fn value(&self) -> Option<Arc<Value>> {
        self.strict().ok().cloned()
    }

    /// `parse_contract_str(yaml)`.
    pub(crate) fn contract(&self) -> Result<Arc<Contract>, ContractError> {
        let parse = || {
            let contract = serde_yaml::from_str(&self.yaml)?;
            complete(contract, &self.yaml, self.strict().map(AsRef::as_ref))
        };
        let mut failed = None;
        let kept = self.contract.get_or_init(|| match parse() {
            Ok(c) => Some(Arc::new(c)),
            Err(e) => {
                failed = Some(e);
                None
            }
        });
        match (kept, failed) {
            (Some(c), _) => Ok(Arc::clone(c)),
            (None, Some(e)) => Err(e),
            (None, None) => parse().map(Arc::new),
        }
    }
}

/// The texts of the open shares. Nothing is kept while none is open.
#[derive(Default)]
struct Kept {
    shares: usize,
    texts: HashMap<u64, Vec<Arc<Text>>>,
}

impl Kept {
    /// The kept text equal to `yaml`, or a new one.
    fn text(&mut self, yaml: String) -> Arc<Text> {
        let key = hash_of(&yaml);
        let mut same_hash = self.texts.get(&key).into_iter().flatten();
        if let Some(known) = same_hash.find(|t| t.yaml == yaml) {
            return Arc::clone(known);
        }
        let new = Arc::new(Text {
            yaml,
            value: OnceLock::new(),
            contract: OnceLock::new(),
        });
        if self.shares > 0 {
            self.texts.entry(key).or_default().push(Arc::clone(&new));
        }
        new
    }

    /// One share less. The last one hands back the texts, to be freed after the lock.
    fn close(&mut self) -> HashMap<u64, Vec<Arc<Text>>> {
        self.shares -= 1;
        if self.shares > 0 {
            return HashMap::new();
        }
        std::mem::take(&mut self.texts)
    }
}

fn hash_of(yaml: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    yaml.hash(&mut hasher);
    hasher.finish()
}

fn kept() -> MutexGuard<'static, Kept> {
    static KEPT: OnceLock<Mutex<Kept>> = OnceLock::new();
    KEPT.get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// While this is held, equal texts are parsed once. Shares may overlap, on any thread; the last one to be
/// dropped frees the documents.
#[derive(Debug)]
#[must_use = "the documents are shared only while this is held"]
pub struct Share(());

/// Start sharing parsed contracts.
pub fn share() -> Share {
    kept().shares += 1;
    Share(())
}

impl Drop for Share {
    fn drop(&mut self) {
        let unused = kept().close();
        drop(unused);
    }
}

/// `yaml`, with whatever an equal text has already been parsed to.
pub(crate) fn text(yaml: String) -> Arc<Text> {
    kept().text(yaml)
}

/// [`text`] of the file at `path`.
pub(crate) fn read(path: &Path) -> std::io::Result<Arc<Text>> {
    std::fs::read_to_string(path).map(text)
}

#[cfg(test)]
#[path = "corpus_tests.rs"]
mod tests;
