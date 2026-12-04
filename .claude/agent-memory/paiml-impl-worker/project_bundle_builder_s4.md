---
name: bundle builder (PMAT-7512 S4) in aprender-viz
description: bundle-build feature (csv, flate2) builder files, BundleError::Build still missing (decode.rs out of slice scope), rustfmt-before-commit trap
metadata:
  type: project
---

Bundle builder lives in `crates/aprender-viz/src/bundle/build.rs` + `build_tests.rs`, gated by
feature `bundle-build` (= bundle + csv + flate2). CI fragment `ci/explicit-test-commands.d/897-*.cmd`.

- Refusals are `BundleError::Build { what }`, defined in `bundle/decode.rs`. The first pass
  refused through `Manifest { field: "build" }` because decode.rs was out of scope; the coordinator
  then widened scope and the variant landed. **How to apply:** when a slice needs a new error
  variant, check that the enum's file is in scope before writing the refusals.
- Cells reached only by unmatched shapes (no CSV row) still get a row, with nulls in each value column.
  Read "one row per hex cell any region reaches" literally.
- The pre-commit hook runs `cargo fmt --check`. A failing hook inside a `git commit && ...` chain
  skips the rest of the chain. Run `rustfmt --edition 2021` on new files before committing.
- New optional deps change Cargo.lock. Commit the lock edge in its own commit; a `git add -A` can
  sweep unrelated files into the wrong commit.
