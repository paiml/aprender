//! Merkle DAG record for the APR-NB-001 runner (R291d/e/f): replaces the linear
//! chain. Reactive steps form a DAG; a cycle is an error. SHA-256 everywhere.
//!
//! `node_hash = SHA256("APR-NB-001-NODE:" ‖ JCS({decl_sha256, deps: [dep node hashes, sorted],
//! id, output_sha256}))`. Keys are ASCII, so JCS key order is plain lexicographic and
//! `serde_json`'s sorted map writes the canonical form. `root = SHA256("APR-NB-001-GENESIS:" ‖
//! notebook ‖ 0x00 ‖ node hashes in id order)`.

use crate::entries::{sha256_hex, EntryContainer};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Record build or verification failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordError {
    /// Two nodes share an id.
    DuplicateId(String),
    /// A node depends on an id that is not in the record.
    UnknownDep {
        /// The depending node.
        node: String,
        /// The missing dependency.
        dep: String,
    },
    /// The graph has a cycle; the ids still unresolved when it was found.
    Cycle(Vec<String>),
    /// A stored hash or bound entry does not match.
    Mismatch(String),
}

impl std::fmt::Display for RecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateId(i) => write!(f, "duplicate node id: {i}"),
            Self::UnknownDep { node, dep } => write!(f, "node {node} depends on unknown {dep}"),
            Self::Cycle(ids) => write!(f, "cycle among nodes: {}", ids.join(", ")),
            Self::Mismatch(m) => write!(f, "record mismatch: {m}"),
        }
    }
}

impl std::error::Error for RecordError {}

/// One step of the notebook as recorded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DagNode {
    /// Step id.
    pub id: String,
    /// SHA-256 of the canonical step declaration.
    pub decl_sha256: String,
    /// Ids of the steps this one reads.
    pub deps: Vec<String>,
    /// Container entry holding the output, if bound.
    pub output_entry: Option<String>,
    /// SHA-256 of the output bytes.
    pub output_sha256: String,
}

/// The built record: nodes in topological order plus their hashes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleRecord {
    notebook: String,
    nodes: Vec<DagNode>,
    hashes: BTreeMap<String, String>,
    root: String,
}

fn node_hash(n: &DagNode, hashes: &BTreeMap<String, String>) -> String {
    let mut dep_hashes: Vec<&str> = n
        .deps
        .iter()
        .filter_map(|d| hashes.get(d).map(String::as_str))
        .collect();
    dep_hashes.sort_unstable();
    let canon: Value = json!({
        "decl_sha256": n.decl_sha256,
        "deps": dep_hashes,
        "id": n.id,
        "output_sha256": n.output_sha256,
    });
    let mut buf = b"APR-NB-001-NODE:".to_vec();
    buf.extend_from_slice(canon.to_string().as_bytes());
    sha256_hex(&buf)
}

fn root_hash(notebook: &str, hashes: &BTreeMap<String, String>) -> String {
    let mut buf = format!("APR-NB-001-GENESIS:{notebook}\0").into_bytes();
    for h in hashes.values() {
        buf.extend_from_slice(h.as_bytes());
    }
    sha256_hex(&buf)
}

fn compute(
    notebook: &str,
    nodes: Vec<DagNode>,
) -> Result<(Vec<DagNode>, BTreeMap<String, String>, String), RecordError> {
    let mut seen = BTreeSet::new();
    for n in &nodes {
        if !seen.insert(n.id.clone()) {
            return Err(RecordError::DuplicateId(n.id.clone()));
        }
    }
    for n in &nodes {
        for d in &n.deps {
            if !seen.contains(d) {
                return Err(RecordError::UnknownDep {
                    node: n.id.clone(),
                    dep: d.clone(),
                });
            }
        }
    }
    // Kahn's algorithm; keeps input order among ready nodes. A self-loop is a cycle.
    let mut done: BTreeMap<String, String> = BTreeMap::new();
    let mut order: Vec<DagNode> = Vec::new();
    let mut pending = nodes;
    while !pending.is_empty() {
        let (ready, rest): (Vec<_>, Vec<_>) = pending
            .into_iter()
            .partition(|n| n.deps.iter().all(|d| done.contains_key(d)));
        if ready.is_empty() {
            let mut ids: Vec<String> = rest.iter().map(|n| n.id.clone()).collect();
            ids.sort();
            return Err(RecordError::Cycle(ids));
        }
        for n in ready {
            let h = node_hash(&n, &done);
            done.insert(n.id.clone(), h);
            order.push(n);
        }
        pending = rest;
    }
    let root = root_hash(notebook, &done);
    Ok((order, done, root))
}

impl MerkleRecord {
    /// Build the record; rejects duplicate ids, unknown deps and cycles.
    ///
    /// # Errors
    /// See [`RecordError`].
    pub fn build(notebook: &str, nodes: Vec<DagNode>) -> Result<Self, RecordError> {
        let (nodes, hashes, root) = compute(notebook, nodes)?;
        Ok(Self {
            notebook: notebook.to_string(),
            nodes,
            hashes,
            root,
        })
    }

    /// Root hash (64 hex).
    #[must_use]
    pub fn root(&self) -> &str {
        &self.root
    }

    /// Hash of one node.
    #[must_use]
    pub fn node_hash(&self, id: &str) -> Option<&str> {
        self.hashes.get(id).map(String::as_str)
    }

    /// Nodes in topological order.
    #[must_use]
    pub fn nodes(&self) -> &[DagNode] {
        &self.nodes
    }

    #[doc(hidden)]
    pub fn nodes_mut_for_test(&mut self) -> &mut Vec<DagNode> {
        &mut self.nodes
    }

    /// Recompute every hash from the stored nodes and compare with the stored ones.
    ///
    /// # Errors
    /// [`RecordError::Mismatch`] if any node or the root was altered.
    pub fn verify(&self) -> Result<(), RecordError> {
        let (_, hashes, root) = compute(&self.notebook, self.nodes.clone())?;
        if hashes != self.hashes || root != self.root {
            return Err(RecordError::Mismatch(
                "stored hashes differ from recomputed".into(),
            ));
        }
        Ok(())
    }

    /// `verify`, then check each bound output entry in `c` against its recorded SHA-256.
    ///
    /// # Errors
    /// [`RecordError::Mismatch`] on a missing entry, a bad entry hash, or a hash that
    /// differs from the record.
    pub fn verify_against(&self, c: &EntryContainer<'_>) -> Result<(), RecordError> {
        self.verify()?;
        for n in &self.nodes {
            let Some(name) = &n.output_entry else {
                continue;
            };
            let bytes = c
                .get(name)
                .map_err(|e| RecordError::Mismatch(format!("{}: {e}", n.id)))?;
            if sha256_hex(bytes) != n.output_sha256 {
                return Err(RecordError::Mismatch(format!(
                    "{}: entry {name} differs from recorded output",
                    n.id
                )));
            }
        }
        Ok(())
    }
}
