//! ONT-001 ONT-3b (#4073) — refinement: a Lean module earns L4 only when `formalization.yaml` names the Rust item it
//! models (`model_of`), that item resolves in the workspace (ONT-3a's `syn` walk), the module's theorems are
//! discharged (PVL-001 EV-8b), and the relation is `extraction` or `simulation`. A statement with no model earns no
//! L4: that closes PVL F5, "nothing checks the Rust implements what Lean proves".
//!
//! `test_witnessed` earns L3 only with a good `test:` (the owner's decision of 2026-12-23): a named lib test that
//! runs ([`super::tested`]), named too by a contract that binds a theorem of the module, the module's own Lean file
//! having no escape. An entry without `test:` is well-formed and earns no level.
//!
//! ```yaml
//! models:
//!   - module: ProvableContracts/Theorems/Softmax/Kernel.lean   # relative to the lean dir, as the summary lists it
//!     model_of: trueno::softmax::softmax_row                   # a Rust path the workspace resolves
//!     relation: { kind: extraction, evidence: "how the Lean model was obtained from the Rust" }
//!   - module: ProvableContracts/Theorems/Silu/Mono.lean
//!     model_of: trueno::silu::silu
//!     relation: { kind: test_witnessed, evidence: "what the test checks", test: "crates/x/src/t.rs::falsify_silu" }
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::ontology::extract::code::{Parsed, Resolver, Workspace};

/// How the Lean model relates to the Rust item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// The Lean definition was extracted from the Rust (e.g. Aeneas/Charon).
    Extraction,
    /// A simulation proof relates the Lean model to the Rust semantics.
    Simulation,
    /// Only tests witness the correspondence.
    TestWitnessed,
}

impl Kind {
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "extraction" => Some(Self::Extraction),
            "simulation" => Some(Self::Simulation),
            "test_witnessed" => Some(Self::TestWitnessed),
            _ => None,
        }
    }

    /// The highest verification level this relation can earn (spec Q1 default).
    #[must_use]
    pub fn level(self) -> u8 {
        match self {
            Self::Extraction | Self::Simulation => 4,
            Self::TestWitnessed => 3,
        }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Extraction => "extraction",
            Self::Simulation => "simulation",
            Self::TestWitnessed => "test_witnessed",
        }
    }
}

/// One `models:` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    pub module: String,
    pub model_of: String,
    pub kind: Kind,
    pub evidence: String,
    /// `relation.test`: `<file>.rs::<fn>`, the test that ties the statement to the Rust.
    pub test: Option<String>,
}

/// `formalization.yaml`'s refinement record: the well-formed models, what was malformed, and the baseline.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Record {
    pub models: Vec<Model>,
    pub malformed: Vec<String>,
    pub unrefined_baseline: Option<usize>,
}

/// Read `<lean_dir>/formalization.yaml`'s `models` and `unrefined_baseline`. `Err` only when the file is unreadable.
pub fn load(lean_dir: &Path) -> Result<Record, String> {
    let p = lean_dir.join("formalization.yaml");
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let doc: serde_yaml::Value =
        serde_yaml::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(parse(&doc))
}

fn parse(doc: &serde_yaml::Value) -> Record {
    let mut rec = Record {
        unrefined_baseline: doc
            .get("unrefined_baseline")
            .and_then(serde_yaml::Value::as_u64)
            .and_then(|n| usize::try_from(n).ok()),
        ..Record::default()
    };
    let entries = doc
        .get("models")
        .and_then(serde_yaml::Value::as_sequence)
        .cloned()
        .unwrap_or_default();
    let mut seen = BTreeSet::new();
    for (i, e) in entries.iter().enumerate() {
        let s = |k: &str| e.get(k).and_then(serde_yaml::Value::as_str).map(str::trim);
        let rel = |k: &str| {
            e.get("relation")
                .and_then(|r| r.get(k))
                .and_then(serde_yaml::Value::as_str)
                .map(str::trim)
        };
        let (Some(module), Some(model_of)) = (s("module"), s("model_of")) else {
            rec.malformed
                .push(format!("models[{i}] needs `module` and `model_of`"));
            continue;
        };
        let Some(kind) = rel("kind").and_then(Kind::parse) else {
            rec.malformed.push(format!(
                "models[{i}] ({module}): relation.kind {:?} is not extraction, simulation or test_witnessed",
                rel("kind")
            ));
            continue;
        };
        let evidence = rel("evidence").unwrap_or_default();
        if module.is_empty() || !model_of.contains("::") || evidence.is_empty() {
            rec.malformed.push(format!(
                "models[{i}] ({module}): needs a module, a `crate::path::item` model_of and relation.evidence"
            ));
            continue;
        }
        if !seen.insert(module.to_string()) {
            rec.malformed
                .push(format!("models[{i}]: {module} is modelled twice"));
            continue;
        }
        rec.models.push(Model {
            module: module.into(),
            model_of: model_of.into(),
            kind,
            evidence: evidence.into(),
            test: rel("test").map(str::to_string),
        });
    }
    rec
}

/// One model, judged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Judged {
    pub model: Model,
    /// `Err(why)`: `model_of` names no workspace item (a ghost formalization).
    pub resolved: Result<(), String>,
    /// The module is one the discharge summary lists.
    pub in_tree: bool,
    /// `Ok` when `test:` was checked and is good; `judge` cannot check it, the refinement gate does.
    pub tested: Result<(), String>,
}

impl Judged {
    /// The level this model grants its module: none unless it resolves and names a module in the tree, and for
    /// `test_witnessed` none unless its test is good.
    #[must_use]
    pub fn level(&self) -> Option<u8> {
        let tied = self.model.kind != Kind::TestWitnessed || self.tested.is_ok();
        (self.resolved.is_ok() && self.in_tree && tied).then(|| self.model.kind.level())
    }

    /// The level the record claims, with no look at any Rust source: what BASE is worth, its sources not being
    /// extracted. It does not ask that `model_of` resolve, since the resolver reads HEAD's sources.
    #[must_use]
    pub fn claim(&self) -> u8 {
        let named = self.model.kind != Kind::TestWitnessed || self.model.test.is_some();
        if self.in_tree && named {
            self.model.kind.level()
        } else {
            0
        }
    }
}

/// Judge every model. `resolve` answers for a Rust path (`crate::module::item`); `tree_modules` are the summary's paths.
pub fn judge(
    models: &[Model],
    tree_modules: &BTreeSet<String>,
    mut resolve: impl FnMut(&str) -> Result<(), String>,
) -> Vec<Judged> {
    models
        .iter()
        .map(|m| Judged {
            resolved: resolve(&m.model_of),
            in_tree: tree_modules.contains(&m.module),
            tested: Err(match m.test {
                Some(_) => "the test was not checked".to_string(),
                None => "names no test".to_string(),
            }),
            model: m.clone(),
        })
        .collect()
}

/// The modules whose model earns L4.
#[must_use]
pub fn l4_modules(judged: &[Judged]) -> BTreeSet<String> {
    judged
        .iter()
        .filter(|j| j.level() == Some(4))
        .map(|j| j.model.module.clone())
        .collect()
}

/// The theorem-bearing modules (`module -> theorems`) that no L4 model covers.
#[must_use]
pub fn unrefined<'a>(
    theorem_modules: &'a BTreeMap<String, Vec<String>>,
    l4: &BTreeSet<String>,
) -> Vec<&'a str> {
    theorem_modules
        .iter()
        .filter(|(m, ts)| !ts.is_empty() && !l4.contains(*m))
        .map(|(m, _)| m.as_str())
        .collect()
}

/// A resolver over the workspace at `root` (ONT-3a's walk), as the closure [`judge`] takes. Paths asked of one
/// closure share what the walk parsed, so the closure stays on one thread (it is not `Send`).
pub fn workspace_resolver(root: &Path) -> impl FnMut(&str) -> Result<(), String> {
    let ws = Workspace::scan(root);
    let mut parsed = Parsed::default();
    let mut cache: BTreeMap<String, Result<(), String>> = BTreeMap::new();
    move |path: &str| {
        cache
            .entry(path.to_string())
            .or_insert_with(|| resolve_item(&ws, &mut parsed, path))
            .clone()
    }
}

/// Resolve one `crate::path::item`, starting from what earlier paths left in `parsed`.
fn resolve_item(ws: &Workspace, parsed: &mut Parsed, path: &str) -> Result<(), String> {
    let Some((module, item)) = path.rsplit_once("::") else {
        return Err(format!("`{path}` is not a crate::path::item"));
    };
    let mut r = Resolver::with_parsed(ws, std::mem::take(parsed));
    let found = r.resolve(module, item);
    *parsed = r.into_parsed();
    found.map(|_| ()).map_err(|u| u.reason)
}

#[cfg(test)]
#[path = "refinement_tests.rs"]
mod tests;
