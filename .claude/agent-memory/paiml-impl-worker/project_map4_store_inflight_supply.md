---
name: map4 store in-flight claim and supplied-name check (PMAT-7512 S6c)
description: SharedStore begin_fetch/fail_fetch claim pattern, Loader::check_supplied with a store-local SupplyError, and why the wasm side refuses overlapping lazy fetches instead of awaiting
metadata:
  type: project
---

`bundle::store` gained an in-flight set. `begin_fetch(name)` is true for one caller until `insert` or `fail_fetch(name)`. `insert` clears the claim. The wasm `lazy_rows` path refuses an overlapping call with "lazy part `<name>` is already loading" rather than awaiting, because native tests can see the claim but not the await.

`Loader::check_supplied(&[String])` returns a store-local `SupplyError` (Unknown / Duplicate, both naming the part). It is not a `BundleError` variant because `decode.rs` was outside that ticket's scope.

**Why:** S6c review nits n2 and n6 (agy lane, e01b6b9). **How to apply:** when a future nit needs a new refusal kind in `bundle::`, check whether `decode.rs` is in scope before adding a `BundleError` variant. The `wasm_map4` module compiles natively under `--features bundle,wasm`, so `cargo test` covers its type-check, but no wasm32 build is run in this lab.
