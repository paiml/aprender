---
name: pv-cli-subcommand-patterns
description: How to add a pv subcommand (aprender-contracts-cli) and where pins/quirks live
metadata:
  type: project
---

New `pv` verb = commands/<name>.rs + `pub mod` in commands/mod.rs + clap variant in cli.rs + arm in lib.rs `dispatch` (Census/Crux are templates). Errors: return `Box<dyn Error>`; reuse `contract_walk::ZeroContracts` (exit 2) for vacuity. `json!` macro is banned (unwrap): use `json_obj::obj`. YAML to `serde_json::Value` via `crate::yaml::from_str`.

`contracts/bin-aprender-contracts-cli--pv-v1.yaml` `bin:command` list is a stale snapshot pin (check-symbolic was never added); do not touch it for a new verb without the surface snapshot/ledger.

RED-commit trick when cargo can't run locally: stub 2-3 pure fns, `git stash push` the wiring files, commit, run the remote acceptance, `git stash pop`, restore GREEN from a scratch copy.
