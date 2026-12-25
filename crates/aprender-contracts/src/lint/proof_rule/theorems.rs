//! Does a theorem a change names count: it is in the Lean tree, its statement is new, it says something, and a green
//! discharge summary of this tree lists it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::statement::{says_nothing, statement, symbols};
use crate::discharge::summary::{self, Discharged};
use crate::discharge::{lex, Tree};

/// How an author gets a theorem into the summary.
pub const RECIPE: &str = "name the theorem as `lean_theorem:` of an equation or proof obligation, run `pv discharge \
    gen-axioms crates/aprender-contracts-staging/lean` and `pv challenge gen contracts \
    crates/aprender-contracts-staging/lean`, commit, then run `pv discharge run crates/aprender-contracts-staging/lean` \
    (x86_64 with elan, a warm Mathlib cache and a systemd user session; 274 s measured), commit discharge-summary.json, \
    and do it again after main changed a file under lean/";

/// Words that bind a value inside a statement. `pv challenge` cuts a statement at its first `:=`.
const LOCAL: &[&str] = &["let", "have", "letI", "haveI", "let_fun", "let_delayed"];

/// The theorems of HEAD and the statements of BASE.
pub struct Proofs {
    /// Each theorem of HEAD by its full name, with its statement.
    head: BTreeMap<String, String>,
    base: BTreeSet<String>,
    granted: Discharged,
}

/// # Errors
/// A Lean tree cannot be read.
pub fn load(head: &Path, base: &Path, head_tree: Option<&str>) -> Result<Proofs, String> {
    let granted = match summary::load(&summary::summary_path(head)) {
        Ok(s) => summary::discharged(&s, head_tree),
        Err(why) => Discharged {
            withheld: Some(why),
            ..Discharged::default()
        },
    };
    Ok(Proofs {
        head: statements(head)?,
        base: statements(base)?.into_values().collect(),
        granted,
    })
}

impl Proofs {
    /// Why the whole discharge summary grants nothing: stale, red or missing.
    pub fn withheld(&self) -> Option<&str> {
        self.granted.withheld.as_deref()
    }

    /// Why `theorem` does not count; `None` when it does.
    pub fn refusal(&self, theorem: &str) -> Option<String> {
        let Some(statement) = self.head.get(theorem) else {
            return Some(format!(
                "there is no theorem `{theorem}` in the Lean tree (give its full name, `ProvableContracts.…`)"
            ));
        };
        let why = if self.base.contains(statement) {
            "its statement is already proved at BASE: a change needs a new statement"
        } else if statement.split(' ').any(|w| LOCAL.contains(&w)) {
            "its statement uses `let` or `have`: state it without"
        } else if says_nothing(statement) {
            "its statement says nothing (`True`, `X = X`, a `False` hypothesis)"
        } else if self.granted.theorems.contains(theorem) {
            return None;
        } else if let Some(withheld) = &self.granted.withheld {
            return Some(format!(
                "`{theorem}` is not discharged ({withheld}): {RECIPE}"
            ));
        } else {
            return Some(format!(
                "`{theorem}` is not in the discharge summary: {RECIPE}"
            ));
        };
        Some(format!("`{theorem}` does not count: {why}"))
    }
}

/// Every theorem of the tree under `lean` with its statement, one space between symbols.
fn statements(lean: &Path) -> Result<BTreeMap<String, String>, String> {
    let tree = Tree::load(lean)?;
    let mut out = BTreeMap::new();
    for file in &tree.files {
        let path = lean.join(&file.rel);
        let source =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let symbols = symbols(&lex::blank(&source));
        let starts = symbols
            .iter()
            .enumerate()
            .filter(|(_, s)| s.text == "theorem" || s.text == "lemma");
        let declared = file
            .decls
            .iter()
            .filter(|d| d.keyword == "theorem" || d.keyword == "lemma");
        for (decl, (at, _)) in declared.zip(starts) {
            let after = symbols.get(at + 2..).unwrap_or_default();
            out.insert(decl.fqn.clone(), statement(after));
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "theorems_tests.rs"]
mod tests;
