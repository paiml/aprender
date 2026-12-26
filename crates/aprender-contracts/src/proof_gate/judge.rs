//! The rules of the gate, over a registry, the tree and the merge base.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::base::{self, Base, Change};
use super::evidence;
use super::named;
use super::registry::Registry;
use super::standing::{Grounds, Judge, Standing};
use crate::ontology::extract::lean::base_under;
use crate::schema::{parse_contract_str, Contract};

/// What the obligations of one area add up to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tally {
    pub contracts: usize,
    /// Contracts that state no obligation at all: nothing about them is proved.
    pub silent: usize,
    pub proved: usize,
    pub exempt: usize,
    pub open: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Verdict {
    pub tallies: BTreeMap<String, Tally>,
    /// Each one fails the gate.
    pub rejects: Vec<String>,
    /// Information only.
    pub notes: Vec<String>,
}

/// The tree under judgement.
pub struct Tree {
    pub root: PathBuf,
    /// The contracts directory, relative to `root`.
    pub contracts: String,
    pub registry: Registry,
}

/// The open obligations of each listed contract: `(name, why)`.
type Open = BTreeMap<String, Vec<(String, String)>>;

impl Tree {
    fn dir(&self) -> PathBuf {
        self.root.join(&self.contracts)
    }

    fn load(&self, contract: &str) -> Result<Contract, String> {
        let p = self.dir().join(contract);
        let text = std::fs::read_to_string(p).map_err(|e| {
            format!("{contract} is listed in an area and cannot be read ({e}): list its new path, or record its removal")
        })?;
        parse_contract_str(&text).map_err(|e| format!("{contract} does not parse: {e}"))
    }

    fn lean_dir(&self) -> Option<PathBuf> {
        base_under(&self.root)
    }

    /// Rule 1 and the count: the registry is sound, and no area has more open obligations than it records.
    #[must_use]
    pub fn measure(&self) -> Verdict {
        self.tally().0
    }

    fn tally(&self) -> (Verdict, Open) {
        let grounds = self.lean_dir().map_or_else(
            || Grounds::withheld("there is no Lean tree".into()),
            |d| Grounds::read(&d),
        );
        let mut v = Verdict {
            rejects: self.registry.defects(&self.root),
            ..Verdict::default()
        };
        if let Some(why) = grounds.why_withheld() {
            v.notes.push(format!("no theorem counts: {why}"));
        }
        let mut judge = Judge::new(&self.root, grounds);
        let mut open = Open::new();
        for (area, contracts) in &self.registry.contracts {
            let t = v.tallies.entry(area.clone()).or_default();
            for path in contracts {
                t.contracts += 1;
                let contract = match self.load(path) {
                    Ok(c) => c,
                    Err(why) => {
                        v.rejects.push(why);
                        continue;
                    }
                };
                t.silent += usize::from(contract.proof_obligations.is_empty());
                for (name, ob) in named(&contract) {
                    match judge.standing(ob) {
                        Standing::Proved => t.proved += 1,
                        Standing::Exempt => t.exempt += 1,
                        Standing::Open(why) => {
                            t.open += 1;
                            open.entry(path.clone()).or_default().push((name, why));
                        }
                    }
                }
            }
            let limit = self.registry.open.get(area).copied().unwrap_or_default();
            if t.open > limit {
                v.rejects.push(format!(
                    "{area}: {} open obligations, {limit} recorded; the number may only fall",
                    t.open
                ));
            }
        }
        (v, open)
    }

    /// Every rule.
    pub fn judge(&self, base: &Base) -> Result<Verdict, String> {
        let (mut v, open) = self.tally();
        self.unlisted(&mut v)?;
        let Some(before) = &base.registry else {
            v.notes.push(format!(
                "the gate starts here: {} has no {}, so nothing counts as changed or removed",
                base.sha,
                super::registry::REGISTRY_FILE
            ));
            return Ok(v);
        };
        for (area, was) in &before.open {
            let now = self.registry.open.get(area).copied().unwrap_or_default();
            if now > *was {
                v.rejects.push(format!(
                    "{area}: the recorded number was raised by hand, {was} to {now}"
                ));
            }
        }
        self.touched(base, &open, &mut v);
        self.removals(base, before, &mut v)?;
        self.code_only(base, &mut v);
        Ok(v)
    }

    /// A contract tied to the code of an area must be in an area, or outside with a reason.
    fn unlisted(&self, v: &mut Verdict) -> Result<(), String> {
        let files = evidence::contract_files(&self.dir());
        let ties = evidence::ties(&self.root, &self.dir(), &self.registry, &files)?;
        for (file, why) in ties {
            if self.registry.area_of(&file).is_none() && !self.registry.outside.contains_key(&file)
            {
                v.rejects.push(format!("{file} is in no area ({why})"));
            }
        }
        Ok(())
    }

    /// The path of a changed file inside the contracts directory.
    fn contract_of<'a>(&self, path: Option<&'a String>) -> Option<&'a str> {
        path?.strip_prefix(&self.contracts)?.strip_prefix('/')
    }

    /// A contract that changed may have no open obligation left.
    fn touched(&self, base: &Base, open: &Open, v: &mut Verdict) {
        let changed: BTreeSet<&str> = base
            .changes
            .iter()
            .filter_map(|c| self.contract_of(c.new.as_ref()))
            .collect();
        for contract in changed {
            self.unknown(base, contract, v);
            for (name, why) in open.get(contract).into_iter().flatten() {
                v.rejects
                    .push(format!("{contract} changed and {name} is open: {why}"));
            }
        }
    }

    /// A new contract that names no area and has no tie to one is let through, and named here.
    fn unknown(&self, base: &Base, contract: &str, v: &mut Verdict) {
        let is_new =
            |c: &Change| c.old.is_none() && self.contract_of(c.new.as_ref()) == Some(contract);
        if base.changes.iter().any(is_new)
            && crate::schema::is_contract_yaml(Path::new(contract))
            && self.registry.area_of(contract).is_none()
            && !self.registry.outside.contains_key(contract)
        {
            v.notes.push(format!(
                "{contract} is new and in no area; nothing ties it to the code of one"
            ));
        }
    }

    /// An obligation of the base that is gone must be recorded, in this change, with a reason.
    fn removals(&self, base: &Base, before: &Registry, v: &mut Verdict) -> Result<(), String> {
        let recorded: BTreeSet<&str> = self
            .registry
            .removed
            .iter()
            .filter(|r| !before.removed.contains(r))
            .map(|r| r.what.as_str())
            .collect();
        let changes: BTreeMap<&str, &Change> = base
            .changes
            .iter()
            .filter_map(|c| Some((self.contract_of(c.old.as_ref())?, c)))
            .collect();
        let mut gone: Vec<(String, bool)> = before
            .code_names()
            .difference(&self.registry.code_names())
            .map(|c| (c.clone(), recorded.contains(c.as_str())))
            .collect();
        for old in before.contracts.values().flatten() {
            let change = changes.get(old.as_str());
            if change.is_none() && self.registry.area_of(old).is_some() {
                continue;
            }
            let path = format!("{}/{old}", self.contracts);
            let text = base::file_at(&self.root, &base.sha, &path)?;
            let was = parse_contract_str(&text).map_err(|e| format!("{path} at the base: {e}"))?;
            let new = change.map_or(Some(old.as_str()), |c| self.contract_of(c.new.as_ref()));
            let new = new.filter(|n| self.registry.area_of(n).is_some());
            let now = new.and_then(|n| self.load(n).ok());
            self.compare(old, &was, now.as_ref(), &recorded, &mut gone, v);
        }
        for (what, is_recorded) in gone {
            if is_recorded {
                v.notes.push(format!("removed with a reason: {what}"));
            } else {
                v.rejects.push(format!(
                    "{what} was removed: record it under `removed` with the reason"
                ));
            }
        }
        Ok(())
    }

    /// The obligations `old` had and has no more, and the ones that say something else now.
    fn compare(
        &self,
        old: &str,
        was: &Contract,
        now: Option<&Contract>,
        recorded: &BTreeSet<&str>,
        gone: &mut Vec<(String, bool)>,
        v: &mut Verdict,
    ) {
        let now: BTreeMap<_, _> = now.map(named).unwrap_or_default().into_iter().collect();
        let whole = now.is_empty() && recorded.contains(old);
        let was = named(was);
        if was.is_empty() && now.is_empty() && self.registry.area_of(old).is_none() {
            gone.push((old.to_string(), whole));
        }
        for (name, ob) in was {
            let what = format!("{old}#{name}");
            match now.get(&name) {
                None => {
                    let ok = whole || recorded.contains(what.as_str());
                    gone.push((what, ok));
                }
                Some(new) if new.property != ob.property || new.formal != ob.formal => {
                    v.notes.push(format!("{what} states something else now"));
                }
                Some(_) => {}
            }
        }
    }

    /// Code of an area changed and no contract of it: worth a look, nothing more. The same for the Lean side, which
    /// this gate reads and does not check.
    fn code_only(&self, base: &Base, v: &mut Verdict) {
        let paths = || {
            let both = base.changes.iter().flat_map(|c| [&c.old, &c.new]);
            both.flatten().collect::<BTreeSet<_>>()
        };
        for (area, code) in &self.registry.code {
            let listed = self.registry.contracts.get(area);
            let contract = paths().into_iter().any(|p| {
                self.contract_of(Some(p))
                    .is_some_and(|c| listed.is_some_and(|l| l.contains(c)))
            });
            let n = paths()
                .into_iter()
                .filter(|p| code.paths.iter().any(|d| p.starts_with(d.as_str())))
                .count();
            if n > 0 && !contract {
                v.notes.push(format!(
                    "{area}: {n} file(s) of its code changed and none of its contracts"
                ));
            }
        }
        let lean = self.lean_dir().and_then(|d| {
            let crate_dir = d.parent()?.strip_prefix(&self.root).ok()?;
            Some(crate_dir.to_string_lossy().replace('\\', "/"))
        });
        let is_lean = |d: &str, p: &str| {
            p.starts_with(&format!("{d}/lean/")) || p == format!("{d}/discharge-summary.json")
        };
        if lean.is_some_and(|d| paths().into_iter().any(|p| is_lean(&d, p))) {
            v.notes.push(
                "the Lean tree or its summary changed: this gate reads the summary, only `pv discharge run` checks it"
                    .into(),
            );
        }
    }
}

/// The registry with each number lowered to what was measured. `None` when nothing falls.
#[must_use]
pub fn lowered(registry: &Registry, v: &Verdict) -> Option<Registry> {
    let mut next = registry.clone();
    for (area, t) in &v.tallies {
        if let Some(n) = next.open.get_mut(area) {
            *n = t.open.min(*n);
        }
    }
    (next != *registry).then_some(next)
}

/// The repo root and the contracts directory below it.
pub fn locate(contracts_dir: &Path) -> Result<(PathBuf, String), String> {
    let dir = std::fs::canonicalize(contracts_dir)
        .map_err(|e| format!("{}: {e}", contracts_dir.display()))?;
    match (dir.parent(), dir.file_name()) {
        (Some(root), Some(name)) => Ok((root.to_path_buf(), name.to_string_lossy().into_owned())),
        _ => Err(format!("{} has no parent", contracts_dir.display())),
    }
}
