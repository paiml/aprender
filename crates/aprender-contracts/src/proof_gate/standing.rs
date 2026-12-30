//! What one obligation is worth: proved, exempt or open.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::discharge::comparator;
use crate::discharge::reach::Crates;
use crate::discharge::summary::{self, Discharged};
use crate::discharge::tested;
use crate::schema::{LeanProof, LeanStatus, ProofObligation};

/// Fewer words than this are no reason ("n/a", "not in Lean").
const REASON_WORDS: usize = 4;

#[must_use]
pub fn is_reason(text: &str) -> bool {
    text.split_whitespace().count() >= REASON_WORDS
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Standing {
    Proved,
    Exempt,
    /// Neither, and why.
    Open(String),
}

/// What the Lean tree has to say, read once: files and one `git rev-parse`, no Lean.
#[derive(Debug, Default)]
pub struct Grounds {
    discharged: Discharged,
    /// Theorems whose statement a `Challenge/*.lean` file restates.
    pinned: BTreeSet<String>,
    /// Modules whose file is no longer the one that was discharged.
    changed: BTreeSet<String>,
}

impl Grounds {
    #[must_use]
    pub fn read(lean_dir: &Path) -> Self {
        let summary = match summary::load(&summary::summary_path(lean_dir)) {
            Ok(s) => s,
            Err(why) => return Self::withheld(why),
        };
        let files = comparator::challenge_files(lean_dir);
        let pinned = match comparator::expected_roots(lean_dir, &files) {
            Ok(p) => p,
            Err(why) => return Self::withheld(why),
        };
        let now = |path: &str| {
            std::fs::read(lean_dir.join(path)).map(|b| blake3::hash(&b).to_hex().to_string())
        };
        let changed = summary.modules.iter().filter(|m| {
            // An uncommitted edit: the tree sha below is HEAD's and does not see it.
            now(&m.path).map_or(true, |hash| hash != m.blake3)
        });
        Self {
            pinned,
            changed: changed.map(|m| m.path.clone()).collect(),
            discharged: summary::discharged(
                &summary,
                summary::current_tree_sha(lean_dir).as_deref(),
            ),
        }
    }

    /// Nothing is proved, and why.
    #[must_use]
    pub fn withheld(why: String) -> Self {
        Self {
            discharged: Discharged {
                withheld: Some(why),
                ..Discharged::default()
            },
            ..Self::default()
        }
    }

    #[must_use]
    pub fn why_withheld(&self) -> Option<&str> {
        self.discharged.withheld.as_deref()
    }

    /// `Err` names the first link of the chain that is missing.
    fn proves(&self, theorem: &str) -> Result<(), String> {
        if let Some(why) = self.why_withheld() {
            return Err(why.to_string());
        }
        let name = theorem.trim();
        let full = [name.to_string(), format!("ProvableContracts.{name}")];
        let listed = full.iter().find(|n| self.discharged.theorems.contains(*n));
        let Some(full) = listed else {
            return Err(format!(
                "discharge-summary.json lists no theorem `{name}` (wrong name, or its module is not imported by \
                 ProvableContracts.lean)"
            ));
        };
        let module = self.discharged.module_of.get(full);
        if module.is_some_and(|m| self.changed.contains(m)) {
            return Err(format!("the file of `{full}` changed after its discharge"));
        }
        if !self.pinned.contains(full) {
            return Err(format!("no Challenge file pins the statement of `{full}`"));
        }
        Ok(())
    }
}

/// Judges obligations; remembers which files each crate compiles.
#[derive(Debug, Default)]
pub struct Judge {
    root: PathBuf,
    grounds: Grounds,
    crates: Crates,
}

impl Judge {
    #[must_use]
    pub fn new(root: &Path, grounds: Grounds) -> Self {
        Self {
            root: root.to_path_buf(),
            grounds,
            crates: Crates::default(),
        }
    }

    pub fn standing(&mut self, ob: &ProofObligation) -> Standing {
        let Some(lean) = ob.lean.as_ref() else {
            return Standing::Open("no `lean:` entry".into());
        };
        match lean.status {
            LeanStatus::Proved => match self.grounds.proves(&lean.theorem) {
                Ok(()) => Standing::Proved,
                Err(why) => Standing::Open(why),
            },
            LeanStatus::NotApplicable => match self.exempts(lean) {
                Ok(()) => Standing::Exempt,
                Err(why) => Standing::Open(format!("not exempt: {why}")),
            },
            LeanStatus::Sorry | LeanStatus::Wip => {
                Standing::Open(format!("`lean.status: {}`", lean.status))
            }
        }
    }

    fn exempts(&mut self, lean: &LeanProof) -> Result<(), String> {
        if !lean.reason.as_deref().is_some_and(is_reason) {
            return Err("`lean.reason` does not say why Lean cannot prove it".into());
        }
        let Some(test) = lean.test.as_deref() else {
            return Err("`lean.test` names no Rust test".into());
        };
        tested::runs(&self.root, test.trim(), false, &mut self.crates).map(|_| ())
    }
}
