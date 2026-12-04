---
name: map polygon layer colour + one fit over all layers (PMAT-7509 map1b)
description: how geo_plot.rs gives each polygon layer its fill; the single fit across layers; the no-plot-area refusal; cargo check refused by memcap while cargo test passes
metadata:
  type: project
---

Polygon layers are filled with their effective fill, `plot_aes.merge(&layer.aes)`: `fill_value`
first, then `color_value`, then `POLYGON_FILL` (geo/plot.rs). Any other aesthetic a polygon does
not draw (colour/fill/size/shape/alpha columns, fixed size or alpha, including one inherited from
the plot aes) is refused by `refuse_undrawn_polygon_aesthetics` in geo_plot.rs (PMAT-7509 map1b,
dd0097c28). Geom builders `alpha()`/`shape()`/`width()` on a polygon are still silent no-ops, since
they never write an Aes field.

`geo_plot::map_pixels` projects and fits ALL layers in one `pixel_features` call (one scale and
offset for every layer), then splits the fitted rings back per layer by ring count. Fitting per
layer would give each layer its own scale.

A margin that leaves zero plot area (e.g. 80x80 with margin 40) is `Error::Rendering` from
`map_pixels`, so both to_framebuffer and to_svg refuse it. This also fires for a 0x0 plot, which
used to return `InvalidDimensions` from Framebuffer::new.

**Why:** review (quorum lane O, PMAT-7509 @4c63b8b88) found the silent colour drop newly reachable
through the midnight palette hunk.
**How to apply:** when a map layer needs another per-layer attribute, extend `FilledLayers` in
geo_plot.rs; keep the one-fit-over-all-layers property.

Build quirk: `~/.local/bin/cargo check -p aprender-viz --lib` was refused by the cargo-memcap
wrapper (exit 2), while `cargo test -p aprender-viz --lib` with the same env went through. Do not
route around it; run the no-feature check as a test build instead.
