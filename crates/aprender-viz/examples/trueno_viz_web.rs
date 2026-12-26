//! The browser build of this crate: a cdylib that exports what `trueno_viz` marks `#[wasm_bindgen]`.
//!
//! The library itself is an rlib only (see `[lib]` in Cargo.toml), so the `.wasm` is this target:
//!
//! ```bash
//! cargo build -p aprender-viz --example trueno_viz_web --features wasm \
//!     --target wasm32-unknown-unknown --release
//! ```
//!
//! The artifact is `target/wasm32-unknown-unknown/release/examples/trueno_viz_web.wasm`.

pub use trueno_viz::*;
