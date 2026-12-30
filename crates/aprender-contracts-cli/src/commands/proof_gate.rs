//! `pv discharge gate`: prints the verdict of [`provable_contracts::proof_gate`].
//!
//! Exit: 0 accept, 1 reject, 2 decline (no base to compare with), 3 error (a file or git could not be read).

use std::fmt;
use std::path::Path;

use provable_contracts::proof_gate::base::{self, Refusal};
use provable_contracts::proof_gate::judge::{locate, lowered, Tree, Verdict};
use provable_contracts::proof_gate::registry::{Registry, LOWER_COMMAND, REGISTRY_FILE};

use super::discharge::{DischargeDeclined, DischargeRejected};

type Res = Result<(), Box<dyn std::error::Error>>;

/// The gate itself could not run. Exit 3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateBroken(pub String);

impl fmt::Display for GateBroken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GateBroken {}

pub fn run(contracts: &Path, reference: &str, lower: bool) -> Res {
    let (root, name) = locate(contracts).map_err(GateBroken)?;
    let tree = Tree {
        registry: Registry::load(&root.join(&name)).map_err(GateBroken)?,
        root,
        contracts: name,
    };
    if lower {
        return write_lower(&tree);
    }
    let base = base::read(&tree.root, &tree.contracts, reference).map_err(|r| match r {
        Refusal::NoBase(why) => Box::<dyn std::error::Error>::from(DischargeDeclined(why)),
        Refusal::Broken(why) => GateBroken(why).into(),
    })?;
    println!("base  {} (merge base with {reference})", base.sha);
    let v = tree.judge(&base).map_err(GateBroken)?;
    print(&tree, &v);
    let slack = lowered(&tree.registry, &v).is_some();
    if slack {
        println!("note  a recorded number is too high now: `{LOWER_COMMAND}` lowers it");
    }
    finish(&v)
}

fn write_lower(tree: &Tree) -> Res {
    let v = tree.measure();
    print(tree, &v);
    if v.rejects.is_empty() {
        if let Some(next) = lowered(&tree.registry, &v) {
            let path = tree.root.join(&tree.contracts).join(REGISTRY_FILE);
            std::fs::write(&path, next.render())
                .map_err(|e| GateBroken(format!("{}: {e}", path.display())))?;
            println!("wrote {}", path.display());
        }
    }
    finish(&v)
}

fn print(tree: &Tree, v: &Verdict) {
    for (area, t) in &v.tallies {
        let recorded = tree.registry.open.get(area).copied().unwrap_or_default();
        println!(
            "{area:<10} {:>4} contracts ({} without obligations)  {:>4} proved  {:>4} exempt  {:>4} open (recorded {recorded})",
            t.contracts, t.silent, t.proved, t.exempt, t.open
        );
    }
    for n in &v.notes {
        println!("note  {n}");
    }
    for r in &v.rejects {
        println!("FAIL  {r}");
    }
}

fn finish(v: &Verdict) -> Res {
    match v.rejects.len() {
        0 => {
            println!("ok    proof gate");
            Ok(())
        }
        n => Err(DischargeRejected(format!("{n} failure(s) in the proof gate")).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract_walk::{exit_code_for, verdict_for};

    #[test]
    fn each_outcome_has_its_own_exit_code() {
        let outcomes: [(Box<dyn std::error::Error>, i32, &str); 3] = [
            (DischargeRejected("r".into()).into(), 1, "reject"),
            (DischargeDeclined("d".into()).into(), 2, "decline"),
            (GateBroken("e".into()).into(), 3, "error"),
        ];
        for (err, code, word) in outcomes {
            assert_eq!((exit_code_for(&*err), verdict_for(&*err)), (code, word));
        }
    }

    #[test]
    fn no_registry_is_an_error_and_no_base_a_decline() {
        let dir = tempfile::tempdir().expect("tempdir");
        let contracts = dir.path().join("contracts");
        std::fs::create_dir(&contracts).expect("mkdir");
        let code = || run(&contracts, "main", false).map_err(|e| exit_code_for(&*e));
        assert_eq!(code(), Err(3));
        std::fs::write(contracts.join(REGISTRY_FILE), Registry::default().render()).expect("write");
        assert_eq!(code(), Err(2));
    }

    #[test]
    fn lower_writes_the_measured_number() {
        let dir = tempfile::tempdir().expect("tempdir");
        let contracts = dir.path().join("contracts");
        std::fs::create_dir_all(&contracts).expect("mkdir");
        let mut reg = Registry::default();
        reg.code.insert("training".into(), Default::default());
        reg.contracts.insert("training".into(), Default::default());
        reg.open.insert("training".into(), 5);
        std::fs::write(contracts.join(REGISTRY_FILE), reg.render()).expect("write");
        run(&contracts, "main", true).expect("lowered");
        let now = Registry::load(&contracts).expect("registry");
        assert_eq!(now.open["training"], 0);
    }
}
