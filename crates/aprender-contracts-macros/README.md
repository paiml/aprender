# aprender-contracts-macros

[![Crates.io](https://img.shields.io/crates/v/aprender-contracts-macros.svg)](https://crates.io/crates/aprender-contracts-macros)
[![docs.rs](https://docs.rs/aprender-contracts-macros/badge.svg)](https://docs.rs/aprender-contracts-macros)
[![CI](https://github.com/paiml/aprender/actions/workflows/ci.yml/badge.svg)](https://github.com/paiml/aprender/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Procedural macros for compile-time contract enforcement in the [Aprender](https://github.com/paiml/aprender) ML framework. Bind Rust functions to YAML contracts and express pre/post-conditions that are checked at runtime in debug builds.

> Previously published as `provable-contracts-macros`.

## Install

```toml
[dependencies]
aprender-contracts-macros = "0.76"
```

Or with cargo-add:

```bash
cargo add aprender-contracts-macros
```

The crate's library name is `provable_contracts_macros`, so import from that path.

## Quick Start

```rust
use provable_contracts_macros::{ensures, requires};

// Enforce a precondition: checked with debug_assert! in debug builds, elided in release.
#[requires(!xs.is_empty())]
pub fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

// Enforce a postcondition on the return value, bound as `ret`.
#[ensures(ret >= 0.0)]
pub fn mean_squared_error(predictions: &[f64], targets: &[f64]) -> f64 {
    let n = predictions.len() as f64;
    predictions.iter().zip(targets).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / n
}

fn main() {
    assert_eq!(mean(&[1.0, 3.0]), 2.0);
    assert!(mean_squared_error(&[1.0, 2.0], &[1.0, 2.0]) >= 0.0);
}
```

## Macros

| Macro | Description |
|---|---|
| `#[contract("name")]` | Bind a function to a named YAML contract. Reads the pre/post assertions from env vars that the consuming crate's `build.rs` sets, so it needs that build step and is not exercised by this crate's doctests |
| `#[contract("name", equation = "...")]` | Same, with the governing equation named in the binding |
| `#[requires(expr)]` | Assert a precondition with `debug_assert!` before the function body runs |
| `#[ensures(expr)]` | Assert a postcondition with `debug_assert!` on the return value (bound as `ret`) |
| `#[invariant(expr)]` | Assert a predicate with `debug_assert!` before and after the annotated function |

## Documentation

- [API docs (docs.rs)](https://docs.rs/aprender-contracts-macros)
- [Full monorepo](https://github.com/paiml/aprender)
- [Contract library crate](https://crates.io/crates/aprender-contracts)

## License

MIT. See [LICENSE](../../LICENSE).
