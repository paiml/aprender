---
name: geo spatial index (PolygonIndex / PointIndex) in aprender-viz
description: geo/index.rs uniform-grid pick and nearest; ring-search stop bound and slack; the oracle shares rings_contain
metadata:
  type: project
---

`crates/aprender-viz/src/geo/index.rs` (MAP-3 phase 2, PMAT-7511). Tests in `index_tests.rs`, `--features geo --lib`.

- One shared `Grid` + per-cell id lists (`Layout`) serves both indexes. Lists are built in ascending id order, so the first hit is the lowest id.
- `pick`: bbox-clamped cell of the query, then the first containing polygon in that cell's list. Points outside the global extent return None early.
- `nearest`: Chebyshev rings around the query cell. Stop when `outside_bound` (distance to the nearest unvisited side) exceeds best distance plus a `1e-9 * scale` slack. The slack covers float rounding between cell boundaries and the floor-based cell assignment. It only ever visits more cells, never fewer.
- Degenerate axis (zero or subnormal span) gets one cell.
- Oracle in tests calls `rings_contain`, the same predicate the index uses. The tests check candidate selection, lowest-id ties and the ring search. The predicate has its own hand-derived unit cases.
- Proptest coordinates are multiples of 1/8 and edge midpoints of 1/16, so on-edge points are exact.

**Why:** the spec row is "index equals brute-force scan". Sharing the predicate keeps the oracle from disagreeing on float boundary cases.
**How to apply:** if a future change touches the grid or the ring bound, rerun `nearest_matches_brute_force` with the tie-heavy proptest (`nearest_ties_match_brute_force`).
