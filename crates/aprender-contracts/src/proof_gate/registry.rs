//! `contracts/proof-areas.json`: the areas as data. A contract is in an area because this file names it, never
//! because of how it is called.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

pub const REGISTRY_FILE: &str = "proof-areas.json";
/// The command that moves the numbers down; the file carries it.
pub const LOWER_COMMAND: &str = "pv discharge gate contracts --lower";

/// The code of one area.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Code {
    /// Directories from the repo root, each ending in `/`.
    pub paths: BTreeSet<String>,
    /// Rust paths as `binding.yaml` writes them (`realizar`, `aprender::nn`).
    #[serde(default)]
    pub modules: BTreeSet<String>,
}

/// Something that left the gate on purpose. `what` is `<contract>` (all of it), `<contract>#<obligation>` or
/// `code:<path or module>`. It counts only in the change that adds it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Removed {
    pub what: String,
    pub reason: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Registry {
    pub command: String,
    pub code: BTreeMap<String, Code>,
    /// Open obligations per area. The measured number may not be higher.
    pub open: BTreeMap<String, usize>,
    /// Contracts per area, relative to the contracts directory.
    pub contracts: BTreeMap<String, BTreeSet<String>>,
    /// Contracts tied to the code of an area that are not about it, each with the reason.
    #[serde(default)]
    pub outside: BTreeMap<String, String>,
    #[serde(default)]
    pub removed: Vec<Removed>,
}

impl Registry {
    pub fn parse(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|e| format!("{REGISTRY_FILE}: {e}"))
    }

    pub fn load(contracts_dir: &Path) -> Result<Self, String> {
        let p = contracts_dir.join(REGISTRY_FILE);
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        Self::parse(&text)
    }

    #[must_use]
    pub fn render(&self) -> String {
        let mut s = serde_json::to_string_pretty(self).unwrap_or_default();
        s.push('\n');
        s
    }

    #[must_use]
    pub fn area_of(&self, contract: &str) -> Option<&str> {
        let mut areas = self.contracts.iter();
        areas
            .find(|(_, list)| list.contains(contract))
            .map(|(area, _)| area.as_str())
    }

    /// Every directory and module, as `code:` entries of [`Removed`] name them.
    #[must_use]
    pub fn code_names(&self) -> BTreeSet<String> {
        self.code
            .iter()
            .flat_map(|(_, c)| c.paths.iter().chain(&c.modules))
            .map(|c| format!("code:{c}"))
            .collect()
    }

    /// What is wrong with the file itself, whatever the tree holds.
    #[must_use]
    pub fn defects(&self, root: &Path) -> Vec<String> {
        let mut out = Vec::new();
        let mut areas: BTreeSet<&String> = self.code.keys().collect();
        areas.extend(self.contracts.keys());
        areas.extend(self.open.keys());
        for area in areas {
            if !(self.code.contains_key(area)
                && self.contracts.contains_key(area)
                && self.open.contains_key(area))
            {
                out.push(format!(
                    "area `{area}` needs an entry under code, contracts and open"
                ));
            }
        }
        let paths = self.code.values().flat_map(|c| &c.paths);
        out.extend(
            paths
                .filter(|p| !p.ends_with('/') || !root.join(p).is_dir())
                .map(|p| format!("code path `{p}` is not a directory of this repo ending in `/`")),
        );
        let mut seen = BTreeSet::new();
        for c in self.contracts.values().flatten().chain(self.outside.keys()) {
            if !seen.insert(c) {
                out.push(format!("{c} is named twice"));
            }
        }
        let blank = |r: &str| !super::standing::is_reason(r);
        out.extend(
            self.outside
                .iter()
                .filter(|(_, r)| blank(r))
                .map(|(c, _)| format!("{c} is under `outside` without a written reason")),
        );
        out.extend(
            self.removed
                .iter()
                .filter(|r| blank(&r.reason))
                .map(|r| format!("{} is under `removed` without a written reason", r.what)),
        );
        out
    }
}
