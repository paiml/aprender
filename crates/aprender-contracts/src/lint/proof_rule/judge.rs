//! The rule's answer for one change: the items it touched, and the ones no theorem and test cover.

use std::collections::BTreeSet;
use std::path::Path;

use super::change::Change;
use super::scope::Scope;
use super::theorems::Proofs;
use crate::ontology::extract::pv_contract::Document;

/// What the rule reads.
pub struct Input<'a> {
    /// The repository's root.
    pub root: &'a Path,
    /// Where BASE's files stand, and how to put more of them there.
    pub was_root: &'a Path,
    pub extract: &'a dyn Fn(&[&str]) -> Result<(), String>,
    pub change: &'a Change,
    pub scope: &'a Scope,
    pub was_scope: Option<&'a Scope>,
    pub documents: &'a [Document],
    pub proofs: &'a Proofs,
}

/// The changed items, and each finding with its rule.
pub struct Judged {
    pub items: BTreeSet<String>,
    pub findings: Vec<(&'static str, String)>,
}

/// # Errors
/// A file of either side cannot be read.
pub fn judge(_input: &Input) -> Result<Judged, String> {
    Ok(Judged {
        items: BTreeSet::new(),
        findings: Vec::new(),
    })
}

#[cfg(test)]
#[path = "judge_tests.rs"]
mod tests;
