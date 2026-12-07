# aprender-simulate-webgl

WebGL2 + WASM 3D orbital mechanics renderer for [`aprender-simulate`](../aprender-simulate).

## Architecture

- **Pure-Rust core** (`shaders`, `mesh`, `controller`, `boot`, `e2e`): builds and tests natively with no `web-sys` dependency.
- **Browser glue** (`webgl`, `dom`, compiled only on `wasm32`): finds `[data-sim-canvas]`, defers WebGL2 init until the canvas is visible, wires sibling controls, handles context loss and restore, and caps DPR at 2. It renders instanced spheres and triangle-strip trails in camera-relative AU coordinates.

Physics (Yoshida 4th-order integrator, Jidoka guards, EMCs, `OrbitCamera3D`) comes from `aprender-simulate`.

## Build

```text
cargo test -p aprender-simulate-webgl --lib      # native logic
bash crates/aprender-simulate-webgl/scripts/build_wasm.sh   # wasm32 bundle
cargo run -p aprender-simulate-webgl --example sim_boot
```

The probar end-to-end test is `tests/probar_webgl_e2e.rs`.

## License

Part of the [paiml/aprender](https://github.com/paiml/aprender) monorepo. See the workspace `LICENSE`.
