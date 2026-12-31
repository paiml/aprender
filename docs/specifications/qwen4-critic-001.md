# QWEN4-CRITIC-001 — Superseded by APR-STUDIO-CRITIC-001 (v2.1.0)

This specification has been unified and upgraded into
[**`docs/specifications/apr-studio-critic-001.md`**](apr-studio-critic-001.md) (v2.1.0),
which merges `QWEN4-CRITIC-001` and `APR-CODE-UI-001` into a single root-workspace
architecture (`crates/apr-cli/src/commands/critic/`, `crates/aprender-orchestrate/src/agent/`,
and `crates/aprender-present-lib/`) with deterministic `i32` millipoint rewards, two-stage
`bwrap` isolation (`CARGO_HOME` + persistent target dir + read-only Step 2b), W3C SHACL
contracts (`contracts/qwen4-critic.shapes.ttl`), and decoupled release waves
(`v0.85.0` → `v0.85.1` → `v0.86.0`).
