# aprender-contracts

[![Crates.io](https://img.shields.io/crates/v/aprender-contracts.svg)](https://crates.io/crates/aprender-contracts)
[![docs.rs](https://docs.rs/aprender-contracts/badge.svg)](https://docs.rs/aprender-contracts)
[![CI](https://github.com/paiml/aprender/actions/workflows/ci.yml/badge.svg)](https://github.com/paiml/aprender/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Provable contracts for the [Aprender](https://github.com/paiml/aprender) ML framework — YAML contract parsing, validation, lint reporting, and falsification scaffolding.

> Previously published as `provable-contracts`.

## Install

```toml
[dependencies]
aprender-contracts = "0.76"
```

Or with cargo-add:

```bash
cargo add aprender-contracts
```

The package is `aprender-contracts`, but its library name is `provable_contracts`: import from `provable_contracts`, not `aprender_contracts`.

## Quick Start

```rust,no_run
use provable_contracts::error::Violation;
use provable_contracts::schema::{parse_contract, validate_contract};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Parse one YAML contract, then run the schema validator over it
    let contract = parse_contract(Path::new("contracts/linear-bias-init-v1.yaml"))?;
    let violations: Vec<Violation> = validate_contract(&contract);

    for v in &violations {
        println!("{}: {}", v.rule, v.message);
    }
    Ok(())
}
```

## Key Items

| Item | Module | Description |
|---|---|---|
| `parse_contract` / `parse_contract_str` | `schema` | Parse one YAML contract from a file or string into a `Contract` |
| `validate_contract` | `schema` | Check a `Contract` and return its `Violation`s |
| `Violation` | `error` | One finding: severity, rule id, message, optional location |
| `LintReport` | `lint` | Aggregated lint result: per-gate results, findings, and a `passed` flag |

## Features

- YAML contract parsing and schema validation, kind-aware (kernel contracts get the full provability checks)
- Lint rules for missing falsification conditions, placeholder preconditions, and schema conformance
- Falsification test scaffolding for [Kani](https://github.com/model-checking/kani) harness generation

## Documentation

- [API docs (docs.rs)](https://docs.rs/aprender-contracts)
- [Full monorepo](https://github.com/paiml/aprender)
- [Contract files](https://github.com/paiml/aprender/tree/main/contracts)

## License

MIT. See [LICENSE](../../LICENSE).
