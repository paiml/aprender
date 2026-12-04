---
name: fmt gate on new viz files
description: `cargo fmt --all -- --check` prints nightly-only config warnings and exits 1 on any diff; fix new files with rustfmt --edition 2021 on those files
metadata:
  type: project
---

`cargo fmt --all -- --check` in the aprender worktrees prints many "can't set `...` unstable features are only available in nightly" lines. Those are noise. The real signal is the exit code and the `Diff in <file>` lines.

**Why:** new modules written in one pass (e.g. geo/simplify.rs, PMAT-7509) hit fmt diffs on long fn signatures and array literals. Fixing them by hand costs turns.

**How to apply:** run `rustfmt --edition 2021 <the new .rs files>`, then re-run `cargo fmt --all -- --check` for exit 0. Re-run the acceptance test after reformatting, since acceptance ran on the pre-format source. The workspace edition is 2021 (root Cargo.toml `[workspace.package]`); passing 2024 by habit produced a second, different diff set (aprender-db bundle, PMAT-7512, 2026-11-28). Read the Diff lines with `grep "^Diff in"`, not the config warnings.
