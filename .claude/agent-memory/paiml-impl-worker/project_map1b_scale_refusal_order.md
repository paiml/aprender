---
name: map1b-scale-refusal-order
description: draw_frame in grammar/ggplot.rs: coord_geo scale refusal must run before geo_plot::draw; non-geo refusal order is pinned by existing errors
metadata:
  type: project
---

`GGPlot::draw_frame` (grammar/ggplot.rs) ran `geo_plot::draw` before the `uses_position_scales()` refusal, so a map with `scale_x`/`scale_y` returned Ok and dropped the scale (PMAT-7509 MAP-1b review fix, commit 917514661).

**Why:** a refusal placed after a draw call is silently bypassed. The map draw returns Ok before the later check runs.

**How to apply:** the fix is scoped with `geo_plot::is_geo(&self.coord)`, not a move of the whole check. Moving the generic check above the draw would change non-geo error variants (rects and polygon-without-coord_geo cases). Tests: `geo/plot_tests.rs::position_scale_on_a_map_is_refused_by_{to_framebuffer,to_svg}`.

Build quirk: `pmat query` rebuilds its whole index (~90 s) in a fresh worktree on every call, so prefer reading the cited file over querying there.
