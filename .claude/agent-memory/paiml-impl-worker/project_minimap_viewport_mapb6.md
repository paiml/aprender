---
name: minimap viewport rect + click-to-world (PMAT-7651, MAP-6)
description: map/minimap.rs layout, the visible-world-box arithmetic (screen centre is viewport/2), clamp semantics, and the RED-stub-then-implement loop used
metadata:
  type: project
---

`crates/aprender-present-core/src/map/minimap.rs` (+ `minimap_tests.rs`, wired with
`#[cfg(test)] #[path = "minimap_tests.rs"] mod tests;`, the same form `layers.rs` uses).

- Fit scale = `min(sw/world_w, sh/world_h)`, anchored at minimap px (0,0) = world min. No centring offset.
- Visible world box for camera (c, s, v): `world_at((0,0)) = c - (v/2)/s` and `world_at(v) = c + (v/2)/s`.
  Worked example: centre (500,250), scale 2, viewport (400,200) gives world x 400..600, y 200..300
  (NOT 150..350; I first got this wrong by using the viewport size instead of half of it).
- `viewport_rect` clamps each corner per axis into the world. A camera wholly outside collapses to a
  zero-area box on the nearest world edge. This is a design choice the ticket did not spell out.
- Size is checked with `check_scale` then `check_coord`, so a size beyond MAX_COORD is OutOfRange.
- Fit-scale overflow (tiny world, huge size) is refused as `NonFinite("minimap scale")`.

Why: the brief said "clamped to the world". Clamping each corner is the literal reading.

How to apply: when adding a test with a camera offset, derive the expected box from the half-viewport
formula above, not from the viewport size. Run the RED test against a stub before the impl, and
keep the stub-to-impl step in the same worktree so the log shows both runs.
