---
name: viz theme renderer colour audit (PMAT-7507)
description: Which Theme fields the GGPlot renderers honour; text_color is ignored; facet strip is a hardcoded light grey with axis-coloured text
metadata:
  type: project
---

Renderer facts in `crates/aprender-viz/src/grammar/ggplot.rs` (checked 2026-11-29):

- `to_framebuffer` honours `background` (fb.clear in draw_frame), `panel_background` (draw_rect in render_panel), `grid_color` (draw_grid), `axis_color` (draw_axes and the panel border). It draws no text, so `text_color` never reaches it.
- `to_svg` embeds the framebuffer as a PNG (`SvgEncoder::from_framebuffer` sets background None), so the background and panel colours arrive through the image.
- `to_svg` text (title, xlab, ylab, tick labels, facet strip labels) all use `theme.axis_color`. `text_color` is ignored.
- Facet strip fill is hardcoded `Rgba::rgb(217,217,217)` (ggplot.rs ~490). Under midnight the strip label (axis #9AA3B8) is about 1.8:1 on that fill, by hand, not measured.

Why it matters: making text follow `text_color` would change the output of existing themes (minimal has axis 100 grey vs text black), so it cannot be done byte-identically. A theme-derived strip fill has the same problem.

How to apply: before touching renderer colours, re-run the byte-identical check for every existing theme. Midnight is readable on the navy background (axis text 7.35:1 on background, 6.82:1 on panel, hand-computed).
