---
name: restacking MAP-3 commits onto the split geo branch (PMAT-7511 restack)
metadata:
  type: project
---

Cherry-picking a reviewed MAP-3 stack onto a newer geo render branch conflicts in three places.

- `geo/projection_tests.rs` (split commit 3f1944b0e): the base still holds the review-round tests
  at the bottom. Resolve by keeping the base's non-review lines and moving the review block to
  `projection_tests_review.rs`. Base-only tests added after the commit (mercator slack, wrap180,
  equirectangular half-open) travel with the review block. Shared helpers need `pub(super)`.
  Trap: rebuilding the file from `git show HEAD:<path>` silently drops the auto-merged `pub(super)`
  edits, which fails the lib test build with E0603 (`albers_snyder is private`).
- `docs/roadmaps/roadmap.yaml` (refold 5a4d850ef): HEAD side empty, keep the commit side. The
  result is byte-identical to the commit's blob.
- Source conflicts are rare; the base's fixes are newer, so keep them and add only the commit's
  additions.

Known semantic clash: the base's `refuse_polygons_off_map` (geo_plot.rs) refuses a
`geom_polygon` under any non-`coord_geo` coord with `UnsupportedCoord`. The MAP-3 test
`hex_beside_another_layer_is_refused_in_either_order` expects `UnsupportedLayer` for hex+polygon
without coord_geo. Whether the polygon check or the layer check should win is a design call.

MAP-1b into MAP-3 merge (f062d9b4a, resolved in f6c967e95): geo_plot.rs had 7 hunks. The merged
shape is `map_shapes(layers, plot_aes, coord, facet, size, margin) -> Option<FilledLayers>`
(`Vec<(Rgba, Features)>`). Hex dispatch lives in `map_shapes` and `hex_shapes` returns one entry
per cell as `(colour, vec![cell])`, so the MAP-1b nested fill loop in `draw` and `svg_polygons`
serves both paths. The `Shape` alias is gone. Undrawn-aesthetic refusals stay polygon-only: a hex
layer with a colour/fill mapping is not refused by that check (open question, unchanged behaviour).
`docs/roadmaps/roadmap.yaml` 3-way merge: `scripts/lib/roadmap_merge.py` resolved it cleanly, with
no markers and `check_roadmap_sorted.sh` PASS. A fresh worktree's `pmat query` rebuilds its index
(~100 s) and returned no matches for names in geo_plot.rs, so read the file and let rustc find callers.

Why: the 3-test-per-file quirks and the pub(super) trap cost time on the restack.
How to apply: after resolving any test-file conflict, diff test fn NAMES (not `#[test]` lines)
against the base branch; moved tests show up as removed `#[test]` lines in a path-level diff.
