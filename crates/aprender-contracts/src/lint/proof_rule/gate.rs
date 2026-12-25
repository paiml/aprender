//! The rule as `pv lint`'s refinement gate runs it. It is on when the repository has a scope contract, at HEAD or at
//! BASE, so the change it judges cannot switch it off by removing the file.

use std::path::Path;

use super::change::Change;
use super::judge::{judge, Input, Judged};
use super::scope::{Scope, SCOPE_FILE};
use super::theorems::load;
use crate::discharge::summary::current_tree_sha;
use crate::lint::refinement_gate::{default_commit, git, BaseTree, LEAN_DIR};
use crate::ontology::extract::pv_contract::documents;

/// `None`: the rule is off. `Some(Err)`: it is on and could not look.
#[must_use]
pub fn measure(root: &Path, contract_dir: &Path) -> Option<Result<Judged, String>> {
    let here = contract_dir.join(SCOPE_FILE);
    let at_base = |(commit, _): (String, String)| {
        git(contract_dir, &["show", &format!("{commit}:./{SCOPE_FILE}")])
    };
    let was = default_commit(root).and_then(at_base);
    if here.is_file() {
        return Some(look(root, contract_dir, &here, was.as_deref()));
    }
    let removed = format!("{SCOPE_FILE} was removed: a change cannot take the proof rule away");
    was.map(|_| Err(removed))
}

/// Read both sides and judge the change between them.
fn look(
    root: &Path,
    contract_dir: &Path,
    here: &Path,
    was: Option<&str>,
) -> Result<Judged, String> {
    let text = std::fs::read_to_string(here).map_err(|e| format!("{SCOPE_FILE}: {e}"))?;
    let scope = Scope::parse(&text)?;
    let was_scope = was.map(Scope::parse).transpose()?;
    let change = Change::read(root)?;
    let base = BaseTree::extract(root, contract_dir)?;
    let lean = root.join(LEAN_DIR);
    let proofs = load(&lean, base.lean(), current_tree_sha(&lean).as_deref())?;
    let at = |what| git(root, &["rev-parse", what]).ok_or("not a git work tree");
    // `root` can be a folder of the repository: BASE's copy of it stands the same way below the scratch folder.
    let (top, prefix) = (at("--show-toplevel")?, at("--show-prefix")?);
    let was_root = base.dir().join(&prefix);
    let extract = |paths: &[&str]| -> Result<(), String> {
        let full: Vec<String> = paths.iter().map(|p| format!("{prefix}{p}")).collect();
        let full: Vec<&str> = full.iter().map(String::as_str).collect();
        base.archive(Path::new(&top), &change.base, &full)
    };
    judge(&Input {
        root,
        was_root: &was_root,
        extract: &extract,
        change: &change,
        scope: &scope,
        was_scope: was_scope.as_ref(),
        documents: &documents(contract_dir),
        was_documents: &documents(base.contracts()),
        proofs: &proofs,
    })
}

#[cfg(test)]
#[path = "gate_tests.rs"]
mod tests;
