---
name: map7-lens-histogram
description: MAP-7 slice 1 (lens registry, histogram brush, lens switch) in aprender-present-core map/ — where the switch and brush live, and the traps hit while building it
metadata:
  type: project
---

Lens registry (`map/lens.rs`), histogram + brush (`map/histogram.rs`), and the interaction entry
points `Interaction::switch_lens` / `Interaction::brush` (`map/interact.rs`) with `Layers::set_brush`
(`map/layers.rs`). Brush selection is a set held by Layers, separate from the single `selected`.

**Why:** Interaction had no lens switch; the layer scheduler's `Event::LensSwitch` was reachable only
through Layers. `UrlEvent::Lens` already existed in urlstate.

**How to apply:**
- `HistoryPolicy::commit_push` always returns `Nav::Push`, even for an unchanged value. Same-value
  guards (lens switch to the current lens, brush) belong in Interaction, as `select` does.
- `Event` is `Copy`, so a set cannot ride an `Event`. Add a direct Layers method that invalidates the
  one layer and calls `refresh()`.
- Brush oracles must not call the code under test's `color_t`. A stub that returns `None` makes the
  expected set empty, and the test passes in RED. Compute the oracle position from domain and scale.
- Only `MapError` variants used inside `map/` exist outside nothing else; adding variants is safe.
- Shell: zsh does not word-split a variable holding `env ... CARGO_TARGET_DIR=...`. Inline the env.
- The pre-commit hook runs `fmt --check` on the staged files; run `rustfmt --edition 2021 <files>`
  on the touched files before committing, not the whole workspace.
- `pmat query` timed out at 110-120 s (rc 124) in this worktree again; read cited lines instead.
