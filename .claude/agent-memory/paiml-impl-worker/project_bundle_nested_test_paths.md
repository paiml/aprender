---
name: bundle nested test modules need crate::bundle paths (PMAT-7512 S2)
description: aprender-viz bundle/ test files declared with #[path] inside a submodule see super as that submodule; use crate::bundle:: imports; gate cargo test without bundle feature omits bundle tests
metadata:
  type: project
---

Test files declared as `#[cfg(test)] #[path = "x_tests.rs"] mod x_tests;` inside
`bundle/x.rs` have `super` = `bundle::x`, not `bundle`. Import siblings with
`crate::bundle::<mod>::...`. Only `decode_tests.rs` (declared in `bundle/mod.rs`) can use `super::`.

**Why:** RED build failed with E0432 on `super::decode` from manifest_tests.rs.

**How to apply:** for any new bundle test file, pick the declaring module first, then write absolute `crate::` imports.

The gate `cargo test -p aprender-viz --features geo --lib` does not compile `bundle` tests
(1269 run); the acceptance filter `--features bundle ... bundle::` runs 29 (25 new + 4 decode).
