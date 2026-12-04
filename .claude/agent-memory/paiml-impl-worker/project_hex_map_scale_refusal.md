---
name: hex map position-scale refusal (PMAT-7511 review fix)
description: geom_hex plots take the geo_plot::draw early return, so any refusal placed after it is skipped for hex; scale refusal now uses geo_plot::is_map
metadata:
  type: project
---

`draw_frame` in `crates/aprender-viz/src/grammar/ggplot.rs` returns early through `geo_plot::draw`
for both `coord_geo` and `geom_hex`. Any refusal placed after that early return is skipped for hex
plots. The position-scale refusal now keys on `geo_plot::is_map(layers, coord)`, not `is_geo`.

**Why:** a hex plot with `scale_x`/`scale_y` rendered Ok with the scale silently dropped, in both
`to_framebuffer` and `to_svg`.

**How to apply:**
- Refusals for hex plots belong before the `geo_plot::draw` call, or inside `hex_shapes`.
- Known doc drift, not fixed: `to_framebuffer` docs promise `UnsupportedCoord` for Polar and Fixed.
  A hex plot under those coords gets `UnsupportedLayer` from `hex_shapes`. It is still refused.
- The rect-family refusal is skipped for hex, but `hex_shapes` refuses any second layer, so it is covered.
- Tests live in `crates/aprender-viz/src/grammar/geo_hex_tests.rs`. Polygon-map equivalents are in
  `crates/aprender-viz/src/geo/plot_tests.rs`.
- zsh: `grep --include=*.rs` fails with "no matches found" because the glob is expanded. Quote it.
