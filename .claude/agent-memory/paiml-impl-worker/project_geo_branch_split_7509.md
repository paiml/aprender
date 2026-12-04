---
name: geo branch split (PMAT-7509 ph1) - stacked slices of one reviewed branch
metadata:
  type: project
---

Splitting one reviewed aprender-viz branch into stacked slices (core, then render) via
`git diff <merge-base> <src> -- <paths> | git apply --3way` on a fresh worktree.

- Test fixtures read by `include_str!` in a slice's tests (geo/testdata/shapes.*) must travel with
  the slice that compiles them; the brief placed all testdata in the render slice, which left the
  core slice red (`couldn't read ... testdata/shapes.geojson`).
- A reduced `geo/mod.rs` for the core slice (pub mod only for its three modules and re-exports);
  the render slice restores the full file with `git show <src>:<path>`.
- `git apply --3way` on a new file that is absent from the index prints "does not exist in index"
  and then falls back to direct application; the result is still correct, verify with git status.
- zsh: `"$S:path"` parses as a modifier; write `"${S}:path"`.
- Use `git diff --shortstat <base> <branch>` WITHOUT a path filter only when main has moved;
  unfiltered numbers include main drift outside the slice.

Why: the split is mechanical, but its acceptance (each branch's gate green, <3000 lines) depends
on which files each slice owns, so the fixture placement is the first thing to check.
How to apply: before committing a core slice, run its gate; a missing include_str! fixture shows
up as a compile error, not a test failure.
