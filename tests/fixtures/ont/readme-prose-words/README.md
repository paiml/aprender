---
schema_version: "1.0"
kind: library
entrypoints: [src]
contract_count: 1
---

# gold

A golden fixture crate.

[![ci.yml](https://github.com/example/gold/actions/workflows/ci.yml/badge.svg)](https://github.com/example/gold/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/gold.svg)](https://crates.io/crates/gold)
[![docs.rs](https://docs.rs/gold/badge.svg)](https://docs.rs/gold)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/example/gold/blob/HEAD/LICENSE)

## What it is

Gold is a fixture that renders a README from files.

## Install

```console
cargo install gold  # CPU build
```

## Usage

`gold --help` lists **3** commands (**2** excluding `help`).

| Command | What it does |
|---|---|
| `gold run` | Run it |
| `gold stamp` | Stamp a file with a very long description |

```rust
fn main() {}
```

## Workspace

| Metric | Count |
|---|---|
| Workspace crates | **1** workspace crates |

| Crate | Description |
|---|---|
| `gold` | A golden fixture crate. |

## Make targets

| Target | What it does |
|---|---|
| `make lint` | Lint the tree |
| `make build` | Build \| all |

## Quality signal

```bash
cargo test
make lint
```

The tree carries **<!-- CONTRACT_COUNT_START -->1<!-- CONTRACT_COUNT_END -->** provable contracts under `contracts/`.

## Contributing

word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word word Open a pull request.

## License

MIT. See [LICENSE](https://github.com/example/gold/blob/HEAD/LICENSE).
