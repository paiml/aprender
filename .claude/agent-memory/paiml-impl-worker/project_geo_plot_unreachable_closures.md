---
name: geo_plot unreachable error closures (PMAT-7507 coverage pass)
description: Which error closures in grammar/geo_plot.rs are unreachable and why; named fill_error conversion; zsh --include glob trap
metadata:
  type: project
---

Coverage flagged never-run `map_err`/`ok_or_else` closures in `crates/aprender-viz/src/grammar/geo_plot.rs`.
Both were unreachable from public input and were removed without new tests.

- `hex_colours` flat-range branch: `ColorScale::{viridis,midnight_sequential}` only fail for
  `|domain.0 - domain.1| < f32::EPSILON`, so `(0.0, 1.0)` always builds. The flat case now shares the
  single scale construction. Keep the f32-finite check skipped for the flat case, or huge equal values
  (1e300) change from Ok to an error.
- `svg_polygons` `svg_path_d` error: `to_svg` runs `draw_frame` first, which calls `geo_plot::draw`,
  which runs `fill_polygon_even_odd` (same `validate`) on the same `map_shapes` output. So the SVG path
  error is always pre-empted by the framebuffer error. A named `fill_error(FillError) -> Error` is now
  shared by both sites; `FillError` has no `From` impl.
- Pattern: before testing a `map_err` on a second render path, check whether the first render path
  of the same entry point (`to_svg` -> `draw_frame`) already refuses the same input.

**Why:** the brief asked for a behavioural test or a removal per closure, and the decisive fact was
the call order in `ggplot.rs::to_svg`, not the local code.

**How to apply:** `geo::FillError` is re-exported from `crate::geo`. In zsh, `grep --include=*.rs`
fails with "no matches found" when the glob has no match in cwd. Run `grep -rn ... src` instead.
