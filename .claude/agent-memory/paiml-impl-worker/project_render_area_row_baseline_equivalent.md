---
name: render_area_row no-baseline return is an equivalent mutant (PMAT-7507)
description: ggplot.rs render_area_row `let Some(baseline) = pixel(y,0) else { return }` cannot be turned RED by any output; area_fill::slice opaque top is pinned by area_fill_tests
metadata:
  type: project
---

`render_area_row` returns early when the y scale maps 0.0 to a non-finite pixel. No plot input
distinguishes that return from a fallback baseline: a non-finite baseline implies every y maps
non-finite on the same LinearScale (t(0) NaN/inf-inf implies t(y) the same for finite y), so
`area_fill::points` drops every point and nothing draws either way. A test can REACH the branch
(reach-check: `panic!` in place of the return fails it; `ylim(f64::NEG_INFINITY, 1.0)` gets there),
but a fallback-baseline mutant stays GREEN.

**Why:** the brief asked for mutation-RED on this return; the honest result is equivalence.
**How to apply:** do not spend turns hunting a RED mutant for that return; report it as equivalent
or remove the dead branch in a scoped change.

area_fill::slice's opaque top pixel is pinned by `area_fill_tests::a_slice_has_one_opaque_top_pixel_at_its_point`
(RED when the top alpha is mutated from 255 to colour.a).

Shell trap: under zsh a `$VAR` holding `env -u ... cargo` does not word-split, so it exits 127.
Write the full env prefix inline.
