<div align="center">
<h1 align="center">trueno-db</h1>

<img src=".github/trueno-db-hero.svg" alt="trueno-db" width="600">

**GPU-first embedded analytics database built on Apache Arrow and Parquet.**

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Architecture](#architecture)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)


**GPU-First Embedded Analytics with SIMD Fallback**

[![CI](https://github.com/paiml/aprender/actions/workflows/ci.yml/badge.svg)](https://github.com/paiml/aprender/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/aprender-db.svg)](https://crates.io/crates/aprender-db)
[![Documentation](https://docs.rs/aprender-db/badge.svg)](https://docs.rs/aprender-db)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)]()

</div>

---

GPU-first embedded analytics database with graceful degradation: **GPU → SIMD → Scalar**

## Features

- **Cost-based dispatch**: GPU only when compute > 5x transfer time
- **Morsel-based paging**: Out-of-core execution (128MB chunks)
- **JIT WGSL compiler**: Kernel fusion for single-pass execution
- **GPU kernels**: SUM, MIN, MAX, COUNT, AVG, fused filter+sum
- **SIMD fallback**: Trueno integration (AVX-512/AVX2/SSE2)
- **SQL interface**: SELECT, WHERE, aggregations, ORDER BY, LIMIT

## Installation

```toml
[dependencies]
aprender-db = "0.75"

# Optional: GPU acceleration
aprender-db = { version = "0.75", features = ["gpu"] }
```

The package is `aprender-db`, but its library name is `trueno_db`: import from `trueno_db`.

## Quick Start

```rust,no_run
use trueno_db::query::{QueryEngine, QueryExecutor};
use trueno_db::storage::StorageEngine;

fn main() -> trueno_db::Result<()> {
    // no_run: needs data/events.parquet on disk
    let storage = StorageEngine::load_parquet("data/events.parquet")?;
    let engine = QueryEngine::new();
    let executor = QueryExecutor::new();

    let plan = engine.parse(
        "SELECT COUNT(*), SUM(value), AVG(value) FROM events WHERE value > 100"
    )?;
    let result = executor.execute(&plan, &storage)?;
    println!("{} rows", result.num_rows());
    Ok(())
}
```

## Performance

**SIMD Aggregation (1M rows, AMD Threadripper 7960X)**:

| Operation | SIMD | Scalar | Speedup |
|-----------|------|--------|---------|
| SUM | 228µs | 634µs | 2.78x |
| MIN | 228µs | 1,048µs | 4.60x |
| MAX | 228µs | 257µs | 1.13x |
| AVG | 228µs | 634µs | 2.78x |

## Architecture

```text
┌─────────────────────────────────────────────┐
│              SQL Interface                   │
│         (QueryEngine / Parser)               │
├─────────────────────────────────────────────┤
│           Query Executor                     │
│    (cost-based dispatch, morsel paging)       │
├──────────┬──────────┬───────────────────────┤
│  GPU     │  SIMD    │  Scalar               │
│  (WGSL)  │ (Trueno) │  (fallback)           │
├──────────┴──────────┴───────────────────────┤
│         Storage Engine                       │
│   (columnar, Parquet, morsel-based I/O)      │
└─────────────────────────────────────────────┘
```

- **Query Layer**: SQL parser produces logical plans, cost-based optimizer selects GPU/SIMD/Scalar backend
- **Execution Layer**: Morsel-based paging (128MB chunks) enables out-of-core processing
- **GPU Backend**: JIT-compiled WGSL kernels with fused filter+aggregate passes
- **SIMD Backend**: Trueno-powered AVX-512/AVX2/SSE2 vectorized aggregations
- **Storage Layer**: Columnar storage with Parquet I/O and late materialization

## API Reference

### `StorageEngine`

Load and manage columnar data:

```rust
use trueno_db::storage::StorageEngine;

// Empty in-memory engine; load_parquet("data.parquet") reads a file instead
let storage = StorageEngine::new(vec![]);
assert!(storage.batches().is_empty());
```

### `QueryEngine` / `QueryExecutor`

Parse SQL into a `QueryPlan`, then execute it against a `StorageEngine`:

```rust
use trueno_db::query::{QueryEngine, QueryExecutor};
use trueno_db::storage::StorageEngine;

fn run() -> trueno_db::Result<()> {
    let storage = StorageEngine::new(vec![]);
    let engine = QueryEngine::new();
    let plan = engine.parse("SELECT SUM(value) FROM data WHERE id > 10")?;
    let _result = QueryExecutor::new().execute(&plan, &storage)?;
    Ok(())
}
```

### `GpuEngine`

Direct GPU kernel access, behind the `gpu` feature. Its async methods `GpuEngine::new`, `sum_i32`, `sum_f32` and `fused_filter_sum` need a GPU adapter, so they are not part of the doctests.

### `TopKSelection`

Heap-based top-K selection for `ORDER BY ... LIMIT` queries. The trait `trueno_db::topk::TopKSelection` is implemented for `RecordBatch` as `top_k(column_index, k, order: SortOrder)`.

## Examples

```bash
cargo run --example sql_query_interface --release
cargo run --example benchmark_shootout --release
cargo run --example gaming_leaderboards --release
cargo run --example gpu_aggregations --features gpu --release
```

## Testing

```bash
cargo test --lib          # Unit tests
cargo test                # All tests including integration
cargo test --doc          # Documentation tests
make quality-gate         # Full quality gate: lint + test + coverage
```

Property-based tests cover storage invariants and top-K correctness via `proptest`.

## Development

```bash
make build           # Build
make test            # Run tests
make quality-gate    # lint + test + coverage
make bench-comparison
```

## Contributing

Contributions are welcome! Please see the [CONTRIBUTING.md](CONTRIBUTING.md) guide for details.


## MSRV

Minimum Supported Rust Version: **1.75**

## See Also

- [Cookbook](examples/) — runnable examples

## License

MIT

---

Part of the [Aprender monorepo](https://github.com/paiml/aprender).
