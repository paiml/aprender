---
name: present-widgets-build-and-test-patterns
description: How aprender-present-widgets widgets are built/tested (remote acceptance script, Widget/Brick pattern, test idioms)
metadata:
  type: project
---

- Crate `crates/aprender-present-widgets` (lib name `presentar_widgets`) uses `presentar_core` = `aprender-present-core`; it does NOT depend on `aprender-present-layout`, so write cell math locally.
- Builds/tests never run on lambda; the orchestrator supplies an acceptance script that rsyncs the worktree to t2yoga. A stub that compiles but fails tests gives the RED run (the script also fails clippy on dead code in the stub, which is fine).
- Widget pattern: see `row.rs` (Widget + Brick, `#[serde(skip)]` children/bounds, event forwards to children until one returns a message) and `video.rs` (test helpers, Modal composition test, `BrickVerification` via `record`).
- Test idioms: read a child's bounds through `Widget::bounds()` (Video overrides it); count `RecordingCanvas` commands per child to tell paused (rect+path) from playing (rect only); to isolate a content widget's commands inside Modal, paint a bare `Modal::new()` first and slice off its prefix.
- `BrickVerification::is_valid()` exists; `BrickBudget` is PartialEq+Debug.
- Hardening pattern (PMAT-6890): present-widgets files clamp coords with `COORD_LIMIT = 1.0e15` + `sane()` (grid.rs original); tests carry an independent oracle (own LIMIT const), proptests use `proptest::num::f32::ANY`. `Constraints::constrain` panics on NaN/inverted constraints (f32::clamp), so widgets use a local NaN-safe `fit()`.
- `cargo clippy -p aprender-present-widgets --lib --tests -D warnings` hit a pre-existing error in `sample_window.rs` test code (clamp-like pattern, line ~169) on toolchain 1.93; `.last()` on DoubleEnded iterators also trips it.
- Remote runs: write a bash script that logs + writes `.rc` files, scp it, `nohup` it, then wait with one blocking ssh. t2yoga has no wasm32 target (E0463); t2fw13 does. Check `/proc/loadavg` vs nproc before builds (other sessions load t2fw13). `cargo llvm-cov report` after the fact gave an empty lcov; use `cargo llvm-cov test ... --lcov --output-path` in one go and awk the `DA:n,0` lines.
- Perl `s|..|..|` edits: never use `|` as delimiter when the pattern contains `\|`; heredoc terminators for old/new pairs must each be matched (a typo swallows the file).
