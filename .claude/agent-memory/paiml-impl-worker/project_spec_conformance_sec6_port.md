---
name: spec_conformance section 6 Rust port (aprender-ci-tools)
description: Where the §6 port lives, how its surface scanner avoids regex lookaround, and the fixture/test traps found while porting it (PMAT-7534)
metadata:
  type: project
---

`crates/aprender-ci-tools/src/spec_conformance_sec6.rs` ports `section_lines`, `selftest_names`,
`Surfaces`, `_check_case`, `check_section_6`, `check_id_contiguity` from
`scripts/lib/spec_conformance.py`. Parity check: run the Python with
`SPEC_CONFORMANCE_TODAY=... python3 scripts/lib/spec_conformance.py . --no-out` and the ignored test
`live_tree_records` with `SEC6_PARITY_OUT=...`; filter both to ROW/CASE/VIOLATION C0-C3,C5.

**Why:** the workspace `regex` crate has no lookaround, so Python's `SURFACE_TOKEN`
(`(?<![\w:.-])...(?![\w.-])`) is a hand scanner (`surface_end`, `items`). Hand-coding the small
line patterns (`SECTION_6`, `ID_ROW_RE`, `CASE_LINE`, `LIST_TOKEN`) avoids regex entirely.

**How to apply:**
- A surface must be written UNTICKED (`rs:crate name`) to re-bind the surface. A backticked
  `rs:crate` is a prefixed name (`prefix="rs"`, `name="crate"`) and yields a bogus C3.
- The `__` alias only applies when the LONG name is also named in the same row AND found.
  A row naming only the short names is C1 by design (Python does the same).
- `rs:` fixture traps: `#[test]` counts when it is within the three lines above a `fn`. A
  plain `pub fn` placed three lines under a `#[test]` is included by the Python too.
- `section_lines` never emits the heading line; a test expecting a leading "" needs a blank line
  after the heading in its input.
- Use `str::lines()` after normalising `\r\n` and `\r` for the spec text. It matches Python's
  text-mode iteration.
- Known divergences to keep flagged: Python `\d` accepts non-ASCII digits (Rust port: ASCII).
  The `.py` surface runs via `python3` from PATH, and the Rust cwd is the tree root (Python
  inherits the caller's cwd).
