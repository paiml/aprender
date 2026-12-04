---
name: qwen4_exp tool tests fail only when serde_json preserve_order is unified in
description: tests_qwen4_exp.rs tool fixtures must be written in sorted key order; workspace-test shards red on insertion order; fixed on main by #7463
metadata:
  type: project
---

`tests_qwen4_exp.rs` compares the Rust renderer to a sorted-key golden. The renderer
(`qwen35_thinking.rs` `qwen35_json_write`) emits object keys in `serde_json::Value` order.
That order is sorted only when serde_json `preserve_order` is off. `aprender-ci-tools`
turns it on, so a workspace build (`workspace-test` shards) emits insertion order.

**Why:** #7459 (red shards (1,4) and (4,4) on branches whose base was a5e08bd70) was this
exact mechanism. The CI log showed the renderer output `{"type": ..., "function": ...}` against
the sorted golden. Fixed on main by 1afd738ae (#7463): fixtures written sorted.

**How to apply:** any new `serde_json::json!` tool fixture in a golden test must have sorted
keys at every depth. To reproduce RED: swap in the pre-#7463 test file and run
`cargo test -p aprender-core -p aprender-ci-tools --lib -- qwen4`. That gave 5 FAILED. The
fixed file gives 24 passed, with or without `aprender-ci-tools`.

Also: a Cargo.lock-only branch diff can look like the cause but is not. Compare the test
file across the failing base and main before fixing anything. Check `git log a5e08bd70..origin/main -- <dir>`.
