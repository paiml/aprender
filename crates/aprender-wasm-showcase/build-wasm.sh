#!/usr/bin/env bash
set -euo pipefail
CRATE_DIR="$(cd "$(dirname "$0")" && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(cd "$CRATE_DIR/../.." && pwd)/target}"
cargo build --release --target wasm32-unknown-unknown -p aprender-wasm-showcase
wasm-bindgen --target web --out-dir "$CRATE_DIR/web/pkg" \
  "$TARGET_DIR/wasm32-unknown-unknown/release/aprender_wasm_showcase.wasm"
