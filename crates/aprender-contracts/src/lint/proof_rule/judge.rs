//! The rule's answer for one change: the items it touched, and the ones no theorem and test cover.

use std::collections::BTreeSet;
use std::path::Path;

use super::change::{crate_dirs, name_of, owner, whole, Change};
use super::claims::{claims, Bound};
use super::paths::has_extension;
use super::scope::{counts, is_data, Scope};
use super::theorems::{Proofs, RECIPE};
use super::walk::{crate_items, Crate};
use crate::discharge::reach::Crates;
use crate::lint::refinement_gate::{git, LEAN_DIR};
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
pub fn judge(input: &Input) -> Result<Judged, String> {
    let mut findings: Vec<(&'static str, String)> = Vec::new();
    for (file, side) in input.scope.misnamed(&input.change.head_files) {
        let why = format!(
            "{file}: the proof scope has it on {side:?} and it needs exactly one side, IN or OUT"
        );
        findings.push(("PV-ONT-036", why));
    }
    let items = changed_items(input)?;
    let (claims, bad) = claims(input.documents);
    let unproved = unproved(input, &items, &claims);
    findings.extend(
        bad.into_iter()
            .chain(unproved)
            .map(|why| ("PV-ONT-035", why)),
    );
    findings.extend(undischarged(input, &items).map(|why| ("PV-ONT-035", why)));
    Ok(Judged { items, findings })
}

/// The keys that differ between BASE and HEAD.
fn changed_items(input: &Input) -> Result<BTreeSet<String>, String> {
    let change = input.change;
    let counted = |f: &str| counts(input.was_scope, input.scope, f);
    let dirs = crate_dirs(change.head_files.iter().chain(&change.base_files));
    let affected = affected(input, &dirs, &counted)?;
    let mut paths: Vec<&str> = change.changed.iter().map(String::as_str).collect();
    for dir in &affected {
        match dir.as_str() {
            "" => paths.extend(["src", "build.rs", "Cargo.toml"]),
            dir => paths.push(dir),
        }
    }
    (input.extract)(&paths)?;
    let mut out = BTreeSet::new();
    for dir in affected {
        let name = name_of([input.root, input.was_root], &dir);
        let krate = Crate { dir, name };
        let now = crate_items(input.root, &krate, &change.head_files, &counted)?;
        let was = crate_items(input.was_root, &krate, &change.base_files, &counted)?;
        let differ = now
            .keys()
            .chain(was.keys())
            .filter(|k| now.get(*k) != was.get(*k));
        out.extend(differ.cloned());
    }
    for file in change
        .changed
        .iter()
        .filter(|f| is_data(input.was_scope, input.scope, f))
    {
        if whole(input.root, file)? != whole(input.was_root, file)? {
            out.insert(format!("file:{file}"));
        }
    }
    // A file that did not change is the same, whether BASE's copy of it was put there or not.
    out.retain(|k| {
        k.strip_prefix("file:")
            .is_none_or(|f| change.changed.contains(f))
    });
    Ok(out)
}

/// The crates a change can have touched: the owners of the counted changed files, and the crates whose code reads a
/// changed file in.
fn affected(
    input: &Input,
    dirs: &BTreeSet<String>,
    counted: &dyn Fn(&str) -> bool,
) -> Result<BTreeSet<String>, String> {
    let changed = &input.change.changed;
    let owners = changed
        .iter()
        .filter(|f| counted(f))
        .filter_map(|f| owner(dirs, f));
    let mut out: BTreeSet<String> = owners.map(String::from).collect();
    let data = changed.iter().filter(|f| !has_extension(f, "rs"));
    let names: Vec<&str> = data.filter_map(|f| f.rsplit('/').next()).collect();
    if names.is_empty() {
        return Ok(out);
    }
    for file in input
        .change
        .head_files
        .iter()
        .filter(|f| has_extension(f, "rs") && counted(f))
    {
        let bytes = std::fs::read(input.root.join(file)).map_err(|e| format!("{file}: {e}"))?;
        let text = String::from_utf8_lossy(&bytes);
        if text.contains("include_") && names.iter().any(|n| text.contains(n)) {
            out.extend(owner(dirs, file).map(String::from));
        }
    }
    Ok(out)
}

/// One line for each item that no entry of the corpus proves.
fn unproved(input: &Input, items: &BTreeSet<String>, claims: &[Bound]) -> Vec<String> {
    let mut crates = Crates::default();
    let mut out = Vec::new();
    for item in items {
        let mut why = Vec::new();
        let proved = claims.iter().filter(|c| c.claim.item == *item).any(|c| {
            let refused = c
                .unbound()
                .or_else(|| input.proofs.refusal(&c.claim.theorem));
            match refused.or_else(|| c.test_refusal(input.root, &mut crates)) {
                Some(refused) => {
                    why.push(refused);
                    false
                }
                None => true,
            }
        });
        if proved {
            continue;
        }
        if why.is_empty() {
            why.push(
                "no `lean_proofs:` entry names it (a `lean:` block of an obligation binds nothing)"
                    .to_string(),
            );
        }
        out.push(format!(
            "`{item}` changed without a proof: {}",
            why.join("; ")
        ));
    }
    out
}

/// The summary speaks of the committed Lean tree. A change of that tree needs a fresh one.
fn undischarged(input: &Input, items: &BTreeSet<String>) -> Option<String> {
    let under = format!("{LEAN_DIR}/");
    let moved = input.change.changed.iter().any(|f| f.starts_with(&under));
    if !moved && items.is_empty() {
        return None;
    }
    match git(input.root, &["status", "--porcelain", "--", LEAN_DIR]) {
        Some(clean) if clean.is_empty() => {}
        _ => {
            return Some(format!(
                "{LEAN_DIR} has files that are not committed: {RECIPE}"
            ))
        }
    }
    let withheld = input.proofs.withheld().filter(|_| moved)?;
    Some(format!(
        "the Lean tree changed and is not discharged ({withheld}): {RECIPE}"
    ))
}

#[cfg(test)]
#[path = "judge_tests.rs"]
mod tests;
