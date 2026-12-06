# aprender-simulate-webgl

WebGL2 + WASM 3D orbital mechanics renderer for `aprender-simulate`.

- `src/` — pure-Rust orbit math, mesh and shader generation, and the WebGL2 driver. The
  pure logic is exercised by native `cargo test` without a browser.
- `scripts/build_wasm.sh` — builds the browser bundle (`cdylib`, `wasm-bindgen --target web`).
- `examples/sim_boot.rs` — native boot example.
- `tests/probar_webgl_e2e.rs` — end-to-end browser checks.

Part of the aprender monorepo; see the workspace `README.md` for install and usage.
