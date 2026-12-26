//! What one run has already read, shared by the gates of that run.
//!
//! `pv lint` runs over twenty gates and most of them walk the same `contracts/` tree. Each used to read and parse
//! it again. While a [`Scope`] is open on this thread, a contract document is parsed once, the typed contracts the
//! run loaded are looked up by path, and the bindings are resolved once. Every gate of the run therefore judges the
//! same bytes. When the outermost scope closes, everything is freed. Outside a scope nothing is kept and every call
//! reads the disk, so a caller that edits a tree between two calls sees its edit.

use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use serde_yaml::Value;

use crate::ontology::extract::code::Resolution;
use crate::schema::{parse_contract, Contract};

#[derive(Default)]
struct Memo {
    /// Open scopes. Nothing is stored at zero.
    scopes: usize,
    /// `None` for a file that is unreadable or not YAML.
    documents: HashMap<PathBuf, Option<Rc<Value>>>,
    contracts: Rc<Vec<(String, Contract)>>,
    /// Path to index in `contracts`.
    contract_at: HashMap<PathBuf, usize>,
    /// By contract dir.
    resolutions: HashMap<PathBuf, Rc<Resolution>>,
}

thread_local! {
    static MEMO: RefCell<Memo> = RefCell::new(Memo::default());
}

/// Keeps this thread's memo alive. Scopes nest: only the outermost one frees it.
#[must_use = "the memo is freed as soon as the scope is dropped"]
pub(crate) struct Scope {
    /// The memo is per thread, so the scope must be dropped on the thread that opened it.
    _same_thread: PhantomData<Rc<()>>,
}

/// Open a scope.
pub(crate) fn scope() -> Scope {
    MEMO.with_borrow_mut(|m| m.scopes += 1);
    Scope {
        _same_thread: PhantomData,
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        MEMO.with_borrow_mut(|m| {
            m.scopes -= 1;
            if m.scopes == 0 {
                *m = Memo::default();
            }
        });
    }
}

/// `file` as raw YAML, or `None` when it is unreadable or not YAML.
pub(crate) fn document(file: &Path) -> Option<Rc<Value>> {
    documents(&[file.to_path_buf()]).pop().flatten()
}

/// [`document`] of every file, in the order of `files`. The files this run has not read yet are read on several
/// threads.
pub(crate) fn documents(files: &[PathBuf]) -> Vec<Option<Rc<Value>>> {
    let mut docs: Vec<Option<Option<Rc<Value>>>> =
        MEMO.with_borrow(|m| files.iter().map(|f| m.documents.get(f).cloned()).collect());
    let unread: Vec<usize> = (0..files.len()).filter(|&i| docs[i].is_none()).collect();
    let read = crate::par::map(&unread, |&i| {
        let text = std::fs::read_to_string(&files[i]).ok()?;
        serde_yaml::from_str::<Value>(&text).ok()
    });
    MEMO.with_borrow_mut(|m| {
        for (i, doc) in unread.into_iter().zip(read) {
            let doc = doc.map(Rc::new);
            if m.scopes > 0 {
                m.documents.insert(files[i].clone(), doc.clone());
            }
            docs[i] = Some(doc);
        }
    });
    docs.into_iter().map(Option::flatten).collect()
}

/// Offer the contracts a run has loaded to its later gates; `paths[i]` is the file `contracts[i]` was read from.
pub(crate) fn share_contracts(paths: Vec<PathBuf>, contracts: &Rc<Vec<(String, Contract)>>) {
    debug_assert_eq!(paths.len(), contracts.len());
    MEMO.with_borrow_mut(|m| {
        if m.scopes > 0 {
            m.contracts = Rc::clone(contracts);
            m.contract_at = paths.into_iter().zip(0..).collect();
        }
    });
}

/// `read` over the contract in each file, in the order of `files`: the shared contract when the run loaded it, else
/// one parsed here, on several threads. `None` for a file that does not parse.
pub(crate) fn each_contract<R>(files: &[PathBuf], read: impl Fn(&Contract) -> R) -> Vec<Option<R>> {
    let (shared, at): (_, Vec<Option<usize>>) = MEMO.with_borrow(|m| {
        let at = files.iter().map(|f| m.contract_at.get(f).copied());
        (Rc::clone(&m.contracts), at.collect())
    });
    let unread: Vec<&PathBuf> = files
        .iter()
        .zip(&at)
        .filter_map(|(file, at)| at.is_none().then_some(file))
        .collect();
    let mut parsed = crate::par::map(&unread, |file| parse_contract(file).ok()).into_iter();
    at.into_iter()
        .map(|at| match at {
            Some(at) => Some(read(&shared[at].1)),
            None => parsed.next().flatten().map(|contract| read(&contract)),
        })
        .collect()
}

/// The binding resolution of `contract_dir`, computed by `resolve` the first time a scope asks for it.
pub(crate) fn resolution(
    contract_dir: &Path,
    resolve: impl FnOnce() -> Resolution,
) -> Rc<Resolution> {
    if let Some(hit) = MEMO.with_borrow(|m| m.resolutions.get(contract_dir).cloned()) {
        return hit;
    }
    let fresh = Rc::new(resolve());
    MEMO.with_borrow_mut(|m| {
        if m.scopes > 0 {
            m.resolutions
                .insert(contract_dir.to_path_buf(), Rc::clone(&fresh));
        }
    });
    fresh
}

#[cfg(test)]
#[path = "run_memo_tests.rs"]
mod tests;
