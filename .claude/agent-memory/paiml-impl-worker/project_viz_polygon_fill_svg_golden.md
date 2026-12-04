---
name: viz polygon fill and SVG golden fixtures
description: aprender-viz geo::fill layout, SvgEncoder path_even_odd hook, golden-SVG traps (default white background, quantised path data, format_coord i64 saturation)
metadata:
  type: project
---

Codepaths (aprender-viz, `geo` feature):
- `src/geo/fill.rs`: `fill_polygon_even_odd` (scanline, pixel centres, half-open crossing rule) and `svg_path_d` (closed subpaths joined by a space). Tests in `src/geo/fill_tests.rs`, golden fixture `src/geo/testdata/three_shapes.svg`.
- `src/output/svg.rs`: `SvgEncoder::path_even_odd` emits `SvgElement::PathEvenOdd` as `<path d=".." fill=".." fill-rule="evenodd"/>`.
- No pre-existing polygon filler exists in `render/` or `framebuffer.rs` (only lines, rects, circles, points).

Traps:
- `SvgEncoder::new` defaults to a white background `<rect>`. Golden fixtures must call `.background(None)` or the file must include the rect line.
- `render()` re-quantises path data through `quantise_path_data`, so the golden bytes are the quantised form, not the raw `d`.
- `format_coord` casts to i64 when the value is integral, so magnitudes above about 9.2e18 saturate. Out of scope for geo; the fill and path code inherit it.
- A hand-written golden must be derived from the format strings, then compared. Never regenerated from the output.

Build quirks:
- `cargo fmt --all` on this box prints about 46 KB of nightly-only option warnings. Redirect to a log and read the exit code.
- `pmat query` with a free-text intent timed out at 120 s on this host. Fall back to grep only for name checks, and say so in the receipt.

**Why:** these cost time on PMAT-7509 (a golden that was not background-free, and a fmt run whose output buried the exit code).
**How to apply:** when touching SVG output or adding a golden, check the three traps first.
