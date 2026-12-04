---
name: map overlay set (PMAT-7736, MAP-6)
description: map::overlays OverlaySet in aprender-present-core - MapError has no duplicate/unknown variant, so refusals reuse Malformed/OutOfRange labels; check_point enforces MAX_COORD too
metadata:
  type: project
---

`crates/aprender-present-core/src/map/overlays.rs` (+ `overlays_tests.rs`, wired in `map/mod.rs`
as `pub mod overlays` and `pub use overlays::OverlaySet`).

- `MapError` has no Duplicate/Unknown/Empty variant. Overlay refusals reuse `Malformed` with
  distinct static labels: "overlay name", "overlay name (duplicate)", "overlay name (unknown)";
  a short line is `OutOfRange("overlay line point count")`. A new variant would need a ticket.
- Coordinates go through `check_point`, so a finite value above `MAX_COORD` is `OutOfRange`
  and NaN/inf is `NonFinite("overlay point")`.
- Draw order is insertion order; `draw_list` filters on `visible` and never reorders.
- Test-first trick that worked: stub bodies (`Ok(())`, `None`, `Vec::new()`) make the RED
  fail on an assertion, not a compile error.
- `cargo fmt --check` flagged only the test file (one long `.expect` chain); `rustfmt` on the two
  new files fixed it.

**How to apply:** when adding another map overlay-style refusal, check MapError first and reuse
a label before adding a variant.
