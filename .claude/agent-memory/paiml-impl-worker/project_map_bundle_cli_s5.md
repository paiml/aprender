---
name: apr map bundle CLI wiring (PMAT-7512 S5)
description: apr map verb wiring in apr-cli (Commands::Map + MapCommand::Bundle), bundle::cli logic in aprender-viz, FALSIFY-CLI-006 needs subcommands key, csv crate already strips the UTF-8 BOM
metadata:
  type: project
---

`apr map bundle` = `Commands::Map(MapCommand::Bundle(MapBundleFlags))` in `crates/apr-cli/src/commands_enum.rs`
(clap flags live in apr-cli, as the brief asked); arm in `dispatch.rs` calls
`trueno_viz::bundle::cli::run_map_bundle`. The verb logic and report (`Summary::render`) live in
`crates/aprender-viz/src/bundle/cli.rs`, gated `bundle-build`; `visualization` in apr-cli enables
`trueno-viz/bundle-build`.

**Why:** FALSIFY-CLI-006 (`every_subcommand_in_the_binary_is_declared`) fails for any depth-2 verb
whose parent registry entry lacks `subcommands: [...]`. The brief said "same shape as plot", which
has no subcommands key; the test wins.

**How to apply:** a new parent verb with a subcommand needs `subcommands: [child]` in
`contracts/apr-cli-commands-v1.yaml` and a `registered_commands()` entry in `cli_commands.rs`.

**Traps seen:**
- `csv` 1.x already skips a leading UTF-8 BOM on the header; a BOM test passes without code.
- Cargo.lock did not change when `visualization` gained `trueno-viz/bundle-build`.
- A `$VAR` holding a full cargo command does not word-split in zsh; spell the env prefix out.
- `rustfmt <file>` on `dispatch.rs` reports pre-existing diffs; `cargo fmt --all -- --check` is the real gate.
