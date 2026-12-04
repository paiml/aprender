---
name: d6 spec-conformance port: §12 DAG rules in aprender-ci-tools
description: Where the Rust DAG/D1-D4 port lives, why D4 cannot fire from the text path, and the cargo/hook quirks hit while porting it (2026-11-28)
metadata:
  type: project
---

Rust port of `scripts/lib/spec_conformance.py` DAG half (D0-D4) is `crates/aprender-ci-tools/src/spec_conformance_dag.rs`, fixtures under `crates/aprender-ci-tools/tests/fixtures/spec_dag/`. Python stays the reference until PR2+ wires parity.

**Why:** PR1 of option A for the D6 port. Sizing is `/mnt/nvme-raid0/tmp/d6-port-size/result.md`.

**How to apply:**
- D4 (unknown blocker) is unreachable from the text path: Python `_blockers` only returns ids that are rows, and the Python selftest has no D4 case. The Rust text path matches it the same way, so D4 is exercised only via `Dag::new` with explicit `blocked_by`. Decide before any PR that expects D4 from a markdown table.
- The workspace regex crate has no lookaround. Blocker matching is a char-boundary scan (`names_whole_token`), not a regex.
- Pre-commit hook runs fmt, complexity, SATD and doc checks. It does NOT run tests, so run `cargo test` yourself before committing.
- `ladder_cells_produce::e2e::*` (fake-apr re-exec via `temp_dir`) failed 11/28 on a load-22 host, then passed 17/17 alone and 163/163 on rerun. Under load, rerun before blaming the diff.
- Shell may export `CARGO_PROFILE_RELEASE_*`; the cargo-memcap wrapper refuses that. Use `env -u CARGO_PROFILE_RELEASE_CODEGEN_UNITS -u CARGO_PROFILE_RELEASE_LTO CARGO_TARGET_DIR=... HOME=... nice -n 10 cargo test -j 8 --lib` from the crate dir. See [[project_cargo_memcap_wrapper]].
