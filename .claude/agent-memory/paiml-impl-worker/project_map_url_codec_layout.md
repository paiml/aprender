---
name: map-url codec module layout and proptest/rustfmt quirks (PMAT-7547)
description: aprender-present-core src/map_url/ layout (codec, history, falsify tests), proptest persistence off, zsh rustfmt file-list trap
metadata:
  type: project
---

`crates/aprender-present-core/src/map_url/` holds the MAP-6 slice 1 URL hash codec and headless
history policy. Files: `state.rs` (types, FIXED_KEYS, EXTENSION_KEYS, MapUrlError, bitwise_eq),
`codec.rs` (encode/decode, percent escape), `history.rs` (HistorySink, FakeHistory, HistoryPolicy
with explicit u64 tick), `generators.rs` and `falsify_tests.rs` (cfg(test) only).
Contract: `contracts/aprender-viz-map-url-state-v1.yaml`.

**Why:** proptest is a dev-dependency of aprender-present-core, so the FALSIFY properties use it
with 1000 cases. `failure_persistence: None` is set because the default writes `proptest-regressions/`
into src/, which would land outside the scope of a ticket.

**How to apply:**
- Camera floats use `{}` (shortest round-trip); `-0.0` encodes as `-0`. NaN and inf return `NonFinite`.
- Planted mutations are applied in place with `sed -i` and reverted with `git checkout -- <file>`
  from the committed GREEN tree. Check `git status --short` is empty afterwards.
- rustfmt on a file list: the Bash tool runs zsh, which does not word-split `$VAR`. Pass the glob
  directly (`rustfmt --edition 2021 crates/.../map_url/*.rs`) or use `$=VAR`.
- The pre-commit gate runs `cargo fmt --check` first. Format the new files before committing.
