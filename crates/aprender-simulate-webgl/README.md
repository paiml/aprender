# aprender-simulate-webgl

WebGL2 + WASM 3D orbital mechanics renderer for `aprender-simulate`.

Part of the [Aprender](https://github.com/paiml/aprender) monorepo.

## Build

The crate builds two ways:

- **Native** (`rlib`): `cargo test -p aprender-simulate-webgl` exercises the pure-Rust logic without a browser.
- **WASM** (`cdylib`): `wasm-bindgen --target web` produces the browser loader and the `.wasm` module.

## Scope

The physics (Yoshida 4th-order integrator, Jidoka guards, EMCs, `OrbitCamera3D`) comes from `aprender-simulate`. This crate supplies the WebGL2 rendering and the WASM entry points.
