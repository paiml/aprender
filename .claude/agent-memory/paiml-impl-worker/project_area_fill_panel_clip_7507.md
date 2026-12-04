---
name: area fill panel clip traps (PMAT-7507)
description: palette-theme area fill is clipped to its panel rect; probe geometry (x 5% expansion, right margin = theme bg), facet overpaint, YAML apostrophe in contract formula
metadata:
  type: project
---

Palette-theme area fill is clipped to the panel rectangle (`area_fill::Clip`, built in `ggplot.rs` render_panel from the panel rect). Full-canvas mutation of `Clip::new` reds the x-axis/top margin tests and the facet test.

- Continuous x is expanded 5% per side. A 300 px plot with panel x 40..260 and data x 0..100 puts the first point at column 50 and the last at column 250. The fill ends at 250, not at the panel edge (259). This is correct, not a bug.
- Right of the panel (columns 260..299) is the theme background, not the panel background. Any probe helper that counts "not panel bg" without an upper bound (`width - margin`) reads that margin as fill.
- Facet panel b's background is painted after panel a's layers, so a leaked fill in panel b's own rows is overpainted. The gap rows between panels are the probe that catches leaks.
- Bars still run to the canvas bottom; areas are now read on the panel bottom row. Bar tests keep the canvas-bottom probe.
- Contract YAML: single-quoted formula scalars break on a bare apostrophe (`panel's`). Double it (`panel''s`) or `pv validate` fails at the column of the quote.

Why: these cost a full diagnosis run each time. How to apply: when an area test fails at a column past the last point, check the helper bound before touching the code.

See [[project_fmt_gate_new_files]] for the fmt gate and [[project_geo_plot_unreachable_closures]] for the geo_plot draw path.
