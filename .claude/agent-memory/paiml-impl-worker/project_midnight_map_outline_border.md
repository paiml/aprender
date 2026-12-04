---
name: midnight map outlines (PMAT-7507 map_border)
description: Theme::map_border draws 1px ring outlines in grammar/geo_plot.rs (framebuffer draw_outlines, SVG stroked path after even-odd fills); build traps hit while doing it
metadata:
  type: project
---

`Theme::map_border: Option<Rgba>` (grammar/theme.rs). Midnight = grid colour #2A3552; every other constructor = None.
Outlines are drawn in `geo_plot.rs`: `draw` calls `draw_outlines` after all fills; `svg_polygons` pushes every
`path_even_odd` first and only then the stroked `path(d, None, Some(border), 1.0)` elements, so borders sit on top.

**Why:** the operator wanted region and hex edges visible under midnight without changing the default output.
**How to apply:** new map decorations go after the fill loop in both `draw` and `svg_polygons`. Keep the None path
byte-identical. Use `crate::render::draw_line` (the `render::primitives` module is private).

Build traps:
- `$VAR` holding an `env ... cargo` prefix does not work: the shell takes it as one word and exits 127. Write the full
  command inline.
- `pmat query` in a fresh worktree spent about 110 s in `load_index` (ANDON) and returned unrelated hits. Identifier
  checks fell back to grep inside the crate.
