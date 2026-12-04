---
name: map tooltip model (PMAT-7735, MAP-6)
description: map/tooltip.rs Tooltip::for_cell API, its MapError refusals, and the stub-RED trick used to get an assertion (not compile) RED
metadata:
  type: project
---

`crates/aprender-present-core/src/map/tooltip.rs` holds `Column<'a>` and `Tooltip::for_cell(grid, cell, label, columns)`.
Refusals: unknown cell id -> `OutOfRange("cell")`; any column shorter than `cell_count` -> `OutOfRange("column values")`.
Value text is `format!("{v}")` when finite, `no data` otherwise. Only `Tooltip` is re-exported from `map/mod.rs`; `Column` is at `map::tooltip::Column`.

**Why:** the brief asked for a RED run before implementation. A stub body that returns `Err(OutOfRange("tooltip"))`
lets the test file compile, so RED is an assertion failure and not a missing-symbol error.

**How to apply:** for a new map module, write the test file and a stub with the final signatures first, run the acceptance filter
(RED = assertion failures, existing tests still pass), then implement. Camera for picking tests: `Camera2D::new((0,0), scale, (800,600))` and `pick(&grid, &cam, cam.screen_at(grid.centre(id)))`.
