---
name: geo review fixes (PMAT-7509 MAP-1a): units wording, AlbersUsa bound, underflow fixture, geo CI fragment
description: aprender-viz geo: outputs already include R (not "units of R"); contiguous AlbersUsa min y = -0.2358 R; fragment 895 enables --features geo; underflow test needs a second fixture to catch point-distance fallback
metadata:
  type: project
---

- Projection outputs in `crates/aprender-viz/src/geo/` are absolute lengths (`radius *` is applied in the code). Only shifts (`SubRegion::shift`) and `Mercator::y_max` are in units of R. Doc wording must say so.
- Measured contiguous AlbersUsa minimum y = -0.2358 R at 24 N, 95.94 W (401x401 grid). Pinned by `albers_usa_contiguous_minimum_y_matches_doc`.
- The `geo` feature was dark in CI until fragment `ci/explicit-test-commands.d/895-aprender-viz-geo.cmd`. Before that, nothing in `ci/` mentioned geo.
- Underflow test (`tiny_coordinates_do_not_underflow_the_line_distance`): a fixture where the squared chord underflows and the perpendicular distance is below tolerance while the distance to the first endpoint is above it catches a point-distance fallback. The NaN-division fixture alone does not.
- Mutation check that worked: `sed` the `if len <= 0.0` line in `simplify.rs` to a squared-length test, run the geo lib, then `git checkout -- <file>`.
- Probe pattern: a temporary test that panics with the measured value, read from the log, then restore the test file from a `/tmp` copy. This avoids a separate measurement harness.
