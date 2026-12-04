---
name: map9 cfg-form scanner (PMAT-7771)
description: syn target-gate scanner in tests/map9_cfg_form.rs; frozen pre_map_baseline.txt; span-locations for lines; gated-file rule
metadata:
  type: project
---

`crates/aprender-present-lib/tests/map9_cfg_form.rs` (LAB, dark target) walks the scan roots with
`syn` (`visit` + `full`) and flags any cfg / cfg_attr / cfg! whose predicate mentions target_arch,
target_family, target_os or feature = "wasm", except an out-of-line `mod name;` with
`cfg(target_arch = "wasm32")` or `cfg(not(target_arch = "wasm32"))`.

- Line numbers come from `Span::start().line`, which is 0 unless proc-macro2 has `span-locations`.
  That is why the dev-dep `proc-macro2 = { workspace = true, features = ["span-locations"] }` exists.
- Allowed attributes are recorded by address in `visit_item_mod` before the default visit, then
  skipped in `visit_attribute`.
- Wasm-only set: BFS from wasm32-gated `mod x;` via rustc resolution (`x.rs` or `x/mod.rs`).
  Derived set: 9 files under browser/, no recursive children.
- `tests/map9/pre_map_baseline.txt` is the frozen pre-MAP state: `violations <file> <n>` (router 35,
  storage 21, mod.rs 8, shell_autocomplete 3, websocket 2, lib.rs 1) and `gated <file>` for the 8
  pre-MAP wasm modules. Rule: a count may not exceed its baseline (absent = 0); a gated file must be
  in the baseline or in `tests/map9/wasm_only.txt` with a real lab case. NONE is never accepted.
- `wasm_only.txt` holds only `browser/map_lab.rs -> BRUSH_SCATTER_TO_MAP`.
- The pre-commit hook fails on unformatted test files; run `rustfmt --edition 2021 <file>`.

**Why:** the orchestrator ruled to keep the spec scan roots and freeze the pre-MAP state rather than
narrow the roots or fix pre-existing code.
**How to apply:** a new target-gate violation in map/ or browser/ fails repo_is_clean because its
baseline is 0. Lowering a count or removing a gated module does not need a baseline edit.

## Splitting the proof for the 600-line cap (PMAT-7771 d1a)
- Slice 1 = `tests/map9/scan.rs` + plants + plant tests, root file `#[path = "map9/scan.rs"] mod scan;`. Slice 2 = `tests/map9/lists.rs` (`#[path = "map9/lists.rs"] mod lists; use lists::*;`) + list/baseline tests. Each slice built and ran A1 alone.
- The wasm mod-gate helper lives with the lists, not the scanner (the scanner never calls it).
- LD1 cargo form needs `env -u CARGO_PROFILE_RELEASE_CODEGEN_UNITS -u CARGO_PROFILE_RELEASE_LTO`; without the -u the memcap wrapper refuses.
- Every commit needs a `PMAT-Ticket:` trailer as well as Co-Authored-By; the first slice-1 commit lacked it and was amended before any push.
