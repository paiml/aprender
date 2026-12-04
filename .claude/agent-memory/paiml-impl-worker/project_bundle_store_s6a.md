---
name: bundle store + loader (PMAT-7512 S6a)
description: bundle::store SharedStore/Loader/OpenBundle in aprender-viz; lazy refusal is checked before Bundle::lazy so it is not cached; identical part bytes collide digests in test fixtures
metadata:
  type: project
---

`crates/aprender-viz/src/bundle/store.rs` (native, feature `bundle`): `SharedStore` is an
`Rc<RefCell>` part map plus a fetch log, implementing `PartSource`. `Loader::from_manifest` ->
`eager_names` -> `open(store)` gives `OpenBundle`, which has `lazy_name`, `lazy` (rows), `eager_rows`,
`part_names`.

**Why:** `Bundle::lazy` caches its first result in a OnceCell, errors included. A missing part must be
checked against the store *before* calling `Bundle::lazy`, or a later insert would still see the cached
MissingPart error.

**How to apply:** when a test fixture writes two parts with the same rows, the sha256 digests are equal,
so a manifest digest flip via `replacen` hits the wrong entry. Give each part distinct values and assert
`matches(&digest).count() == 1`.

The wasm glue (`wasm_map4.rs`) was not built: `wasm-bindgen-futures` is only a transitive lock entry
(0.4.75), not a declared dep of aprender-viz. `cargo check` with `--features bundle,wasm` is refused by
the cargo-memcap wrapper on this host, so record it as not_measured. Also see [[project_bundle_builder_s4]].
