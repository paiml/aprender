---
name: hex grid (aprender-viz geo/hex.rs) pattern and hand-derivable fixture
description: MAP-3 hex grid layout, cube rounding, and how to derive a partly-cut fixture by hand for a pointy-top hex tiling. Use for any map/hex ticket.
metadata:
  type: project
---

Hex grid lives at `crates/aprender-viz/src/geo/hex.rs` (+ `hex_tests.rs`, `testdata/hex_cut_fixture.json`), gated by `--features geo`. Commits PMAT-7511 (MAP-3 phase 1).

- Pointy-top, circumradius R: centre of (q,r) = (ox + R*sqrt3*(q + r/2), oy + 1.5*R*r). Corners at -30+60k degrees. Hex half-width at centre = sqrt3/2 R; half-height = R.
- Cube rounding returns (rx, rz); pick is deterministic, so shared-edge ties need no extra tie-break. Edge midpoints = midpoint of the two centres.
- Rasterise clips each ring with Sutherland-Hodgman against the hexagon, uses |shoelace| per ring, subtracts holes (first ring = exterior). Candidate range = bbox-corner cells +/- 2; a reached cell outside the window is an error.
- Hand derivation trick for reference areas: for R=1, a hex has full width sqrt3 for |y| <= 1/2 and width 2*sqrt3*(1-|y|) for 1/2 <= |y| <= 1. A band y in [1/4, 1] over row 0 and row 1 gives sqrt3/4 per cap, so the areas are k*sqrt3/8 with integer k, and the sum checks against the rectangle area. Put the derivation in the fixture `description`.
- The fixture test passed on the first GREEN run. The contract's MAP-3 row was not read by this worker, so the epsilon used is the brief's 1e-9 relative.

**Why:** the hand derivation is independent of the implementation, which is the point of a committed reference.
**How to apply:** reuse the cap-area trick for any future partly-cut fixture. Do not copy the implementation's output into the reference.

Review-fix follow-up (PMAT-7511 phase 4) patterns:
- Far-from-origin precision: shoelace and clipping run in coordinates relative to an anchor (first exterior vertex). Absolute products near 1e8 are near 1e16, where the ulp is 2, so unshifted areas go to 0 or 2.
- `hex_shapes` in `grammar/geo_plot.rs`: `Coord::Cartesian { xlim, ylim, flip }`, so a refusal must match all three fields. `fit_to_area` returns three nested levels (features, rings, vertices).
- Mutation proof for an aspect test: wrap the fitted rings in a temporary x*1.1 stretch, run the single test module, then restore from a saved copy. Verify with a marker count of 0.
- A `pmat query` first call in a fresh worktree builds the index (2+ min) and can time out the Bash call. Use `timeout` and read the file directly.

See also [[project_fmt_gate_new_files]] (run rustfmt on new files before commit; the pre-commit format check blocks the commit otherwise).
