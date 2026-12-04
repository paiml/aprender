---
name: geo reader (GeoJSON/TopoJSON) in aprender-viz
description: where the geo reader lives, how its TopoJSON fixture is built so decode is exact, and the fmt-gate fix for one new file
metadata:
  type: project
---

The `geo` feature of crates/aprender-viz holds `geo/reader.rs` (read_geojson, read_topojson, GeoReadError) with tests in `geo/reader_tests.rs` and fixtures in `geo/testdata/shapes.{geojson,topojson}`. `geo = ["dep:serde_json"]`; serde_json is `{ workspace = true, optional = true }`. Cargo.lock already lists serde_json under aprender-viz, so no lock change.

- Exact TopoJSON fixtures: pick a dyadic transform (scale 0.5, translate integers) so `q*scale+translate` is exact in f64 and the test can use plain `==`. Delta-encode each arc from 0.
- Arc join rule: each arc after the first in a ring drops its first position. Reversed arc `~i` is `-i-1` in JSON.
- Single-file fmt fix: `cargo fmt --all -- --check` lists diffs; `rustfmt --edition 2021 <file>` fixes only that file (no repo-wide reformat).
- Clippy is refused on the gate host; do not try it.

**Why:** PMAT-7509 ticket shape; the reader is the base for the map feature's data input.
**How to apply:** extend the reader here, not a new module; add error variants with a test each.
