---
name: midnight palette on maps (PMAT-7507)
description: where map colours come from under Theme::midnight (polygon palette index, hex midnight ramp) and the test module that pins it
metadata:
  type: project
---

Map colours under a palette theme are chosen in `grammar/geo_plot.rs`: `polygon_colours` (feature k takes `palette[k % len]` unless the layer has its own colour) and `hex_colours(cells, midnight)` (midnight ramp when `layer.palette_default`, viridis otherwise). `geo_midnight_tests.rs` pins them.

**Why:** the merge of PMAT-7507-midnight-theme into the hex branch conflicted only in `ggplot.rs` `build()`, where refuse-off-map and the palette fill both belong.

**How to apply:** `build()` copies a plot-level colour onto layers that lack one; a palette default sets `palette_default`. Polygons and hexes have no outline stroke in `geo_plot`, so there is no outline colour to choose. A hex layer with its own colour still uses viridis (no user-colour path for hex yet).
