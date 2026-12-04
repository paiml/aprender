//! A shared, in-memory part store and the loader that drives an open over it (`bundle` feature).
//!
//! No I/O of its own: the caller puts part bytes into the store, and the store records every
//! request so a test (or a browser shim) can see exactly which parts were asked for. A part the
//! caller has not supplied is refused by name, and that refusal is never cached, so supplying
//! the part later still works.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use arrow_array::RecordBatch;

use super::decode::BundleError;
use super::manifest::{Manifest, PartKind};
use super::source::PartSource;
use super::verify::Bundle;

/// What a caller that wants a lazy part should do next. See [`SharedStore::lazy_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LazyStep {
    /// The part is in the store: read it.
    Ready,
    /// This caller is the first to ask: fetch the part, then finish the fetch.
    Fetch,
    /// Another fetch of this part is in flight: do not fetch.
    Loading,
}

#[derive(Debug, Default)]
struct Inner {
    parts: BTreeMap<String, Vec<u8>>,
    log: Vec<String>,
    in_flight: BTreeSet<String>,
}

/// A cloneable handle to one shared store. Clones see the same parts and the same request log.
#[derive(Debug, Clone, Default)]
pub struct SharedStore {
    inner: Rc<RefCell<Inner>>,
}

impl SharedStore {
    /// An empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Put the bytes of one part into the store, replacing any earlier bytes under that name.
    /// Clears the name's in-flight mark, if any.
    pub fn insert(&self, name: &str, bytes: Vec<u8>) {
        let mut inner = self.inner.borrow_mut();
        inner.in_flight.remove(name);
        inner.parts.insert(name.to_string(), bytes);
    }

    /// Claim the fetch of one part. Returns `true` for exactly one caller per name, until the
    /// part is inserted ([`SharedStore::insert`]) or the claimed fetch fails
    /// ([`SharedStore::fail_fetch`]). Overlapping callers get `false` and must not fetch.
    /// A name the store already holds gets `false`.
    #[must_use]
    pub fn begin_fetch(&self, name: &str) -> bool {
        let mut inner = self.inner.borrow_mut();
        if inner.parts.contains_key(name) {
            return false;
        }
        inner.in_flight.insert(name.to_string())
    }

    /// Release the claim of a fetch that failed, so a later [`SharedStore::begin_fetch`] may retry.
    pub fn fail_fetch(&self, name: &str) {
        self.inner.borrow_mut().in_flight.remove(name);
    }

    /// Decide what a caller that wants a lazy part should do. [`LazyStep::Ready`] when the part
    /// is in the store; [`LazyStep::Fetch`] when this caller is the first to ask and must fetch
    /// it, then call [`SharedStore::finish_fetch`]; [`LazyStep::Loading`] when another fetch of
    /// the same part is already in flight, so this caller must not fetch.
    #[must_use]
    pub fn lazy_step(&self, name: &str) -> LazyStep {
        if self.contains(name) {
            LazyStep::Ready
        } else if self.begin_fetch(name) {
            LazyStep::Fetch
        } else {
            LazyStep::Loading
        }
    }

    /// Finish the fetch that [`SharedStore::lazy_step`] sent the caller to make. Fetched bytes
    /// are stored, which also clears the in-flight mark. A failed fetch releases the mark so a
    /// later call may retry, and its error is returned unchanged.
    ///
    /// # Errors
    ///
    /// The fetch's own error `E`, returned unchanged.
    pub fn finish_fetch<E>(&self, name: &str, fetched: Result<Vec<u8>, E>) -> Result<(), E> {
        match fetched {
            Ok(bytes) => {
                self.insert(name, bytes);
                Ok(())
            }
            Err(e) => {
                self.fail_fetch(name);
                Err(e)
            }
        }
    }

    /// Whether the store holds bytes under this part name.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.inner.borrow().parts.contains_key(name)
    }

    /// Every part name asked of the store through [`PartSource::fetch`], in request order.
    #[must_use]
    pub fn requests(&self) -> Vec<String> {
        self.inner.borrow().log.clone()
    }
}

impl PartSource for SharedStore {
    /// Records the request, then returns a copy of the bytes.
    ///
    /// # Errors
    ///
    /// [`BundleError::MissingPart`] naming the part when the store does not hold it.
    fn fetch(&self, name: &str) -> Result<Vec<u8>, BundleError> {
        let mut inner = self.inner.borrow_mut();
        inner.log.push(name.to_string());
        inner
            .parts
            .get(name)
            .cloned()
            .ok_or_else(|| BundleError::MissingPart { name: name.to_string() })
    }
}

/// A parsed manifest, ready to open over a store. Holds the manifest bytes so that `open` hands
/// the exact bytes that were verified to [`Bundle::open`].
#[derive(Debug, Clone)]
pub struct Loader {
    manifest_bytes: Vec<u8>,
    manifest: Manifest,
}

/// A refusal of the part names a caller supplies. Each variant names the part.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SupplyError {
    /// The name is not a part the manifest lists.
    #[error("bundle part `{name}` is not in the manifest")]
    Unknown {
        /// The supplied name.
        name: String,
    },
    /// The same name was supplied more than once.
    #[error("bundle part `{name}` was supplied more than once")]
    Duplicate {
        /// The repeated name.
        name: String,
    },
}

impl Loader {
    /// Refuse a supplied name list that names a part the manifest does not list, or that repeats
    /// a name. A listed part that is missing is not refused here: `open` refuses that.
    ///
    /// # Errors
    ///
    /// [`SupplyError::Unknown`] or [`SupplyError::Duplicate`], for the first offender in order.
    pub fn check_supplied(&self, names: &[String]) -> Result<(), SupplyError> {
        let mut seen = BTreeSet::new();
        for name in names {
            if !self.manifest.parts.iter().any(|p| &p.name == name) {
                return Err(SupplyError::Unknown { name: name.clone() });
            }
            if !seen.insert(name.as_str()) {
                return Err(SupplyError::Duplicate { name: name.clone() });
            }
        }
        Ok(())
    }

    /// Parse and validate the manifest.
    ///
    /// # Errors
    ///
    /// Any refusal [`Manifest::parse`] makes.
    pub fn from_manifest(manifest_bytes: &[u8]) -> Result<Self, BundleError> {
        let manifest = Manifest::parse(manifest_bytes)?;
        Ok(Self { manifest_bytes: manifest_bytes.to_vec(), manifest })
    }

    /// The eager part names, in manifest order: the parts the caller must supply before `open`.
    #[must_use]
    pub fn eager_names(&self) -> Vec<String> {
        names_of_kind(&self.manifest, PartKind::Eager)
    }

    /// Open the bundle over `store`. Eager parts are fetched, verified and decoded here; lazy
    /// parts are not fetched.
    ///
    /// # Errors
    ///
    /// Any error [`Bundle::open`] returns, e.g. [`BundleError::MissingPart`] or
    /// [`BundleError::PartMismatch`] naming an eager part.
    pub fn open(self, store: SharedStore) -> Result<OpenBundle, BundleError> {
        let bundle = Bundle::open(&self.manifest_bytes, store.clone())?;
        Ok(OpenBundle { bundle, store })
    }
}

/// An opened bundle together with the store it reads from.
pub struct OpenBundle {
    bundle: Bundle<SharedStore>,
    store: SharedStore,
}

impl OpenBundle {
    /// The part the caller must supply before [`OpenBundle::lazy`] for this table. `None` when no
    /// lazy part carries the table.
    #[must_use]
    pub fn lazy_name(&self, table: &str) -> Option<String> {
        self.bundle
            .manifest()
            .parts
            .iter()
            .find(|p| p.table == table && p.kind == PartKind::Lazy)
            .map(|p| p.name.clone())
    }

    /// Row count of a lazy table. A part the store does not hold is refused by name, before the
    /// bundle is asked, so the refusal is not cached and a later call can still succeed.
    ///
    /// # Errors
    ///
    /// [`BundleError::MissingPart`] naming the lazy part when it is not in the store;
    /// otherwise any error [`Bundle::lazy`] returns, including the cached error of a first
    /// fetch that failed verification.
    pub fn lazy(&self, table: &str) -> Result<usize, BundleError> {
        if let Some(name) = self.lazy_name(table) {
            if !self.store.contains(&name) {
                return Err(BundleError::MissingPart { name });
            }
        }
        let batches = self.bundle.lazy(table)?;
        Ok(rows_of(batches))
    }

    /// Row count of an eager table, or `None` when the manifest has no eager table by that name.
    #[must_use]
    pub fn eager_rows(&self, table: &str) -> Option<usize> {
        self.bundle.eager(table).map(rows_of)
    }

    /// Every part name in the manifest, in manifest order.
    #[must_use]
    pub fn part_names(&self) -> Vec<String> {
        self.bundle.manifest().parts.iter().map(|p| p.name.clone()).collect()
    }
}

fn names_of_kind(manifest: &Manifest, kind: PartKind) -> Vec<String> {
    manifest.parts.iter().filter(|p| p.kind == kind).map(|p| p.name.clone()).collect()
}

fn rows_of(batches: &[RecordBatch]) -> usize {
    batches.iter().map(RecordBatch::num_rows).sum()
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod store_tests;
