# Installation

## Requirements

- Rust 1.75 or later
- Cargo (comes with Rust)

## Adding to Your Project

Add `aprender-data` (library module `alimentar`) to your `Cargo.toml`:

```toml
[dependencies]
aprender-data = "0.83"
```

### Feature Flags

`aprender-data` uses feature flags to control optional functionality:

```toml
[dependencies]
# Default features (local filesystem, tokio runtime, cli, repl, mmap, shuffle, provenance)
aprender-data = "0.83"

# With S3 support
aprender-data = { version = "0.83", features = ["s3"] }

# With HuggingFace Hub integration
aprender-data = { version = "0.83", features = ["hf-hub"] }

# For WASM targets
aprender-data = { version = "0.83", default-features = false, features = ["wasm"] }

# All features
aprender-data = { version = "0.83", features = ["s3", "hf-hub", "http"] }
```

### Available Features

| Feature | Description | Default |
|---------|-------------|---------|
| `local` | Local filesystem backend | Yes |
| `tokio-runtime` | Async runtime for non-WASM targets | Yes |
| `s3` | S3-compatible storage backend | No |
| `http` | HTTP data sources | No |
| `hf-hub` | HuggingFace Hub integration | No |
| `wasm` | WebAssembly target support | No |

## Verifying Installation

Create a simple test program:

```rust
use alimentar::{ArrowDataset, Dataset};

fn main() -> alimentar::Result<()> {
    // Create a simple dataset from a CSV string
    let csv_data = "name,age,score\nAlice,30,95.5\nBob,25,87.3\n";

    // For testing, we'll use the library's types
    println!("Alimentar {} installed successfully!", env!("CARGO_PKG_VERSION"));

    Ok(())
}
```

Run with:

```bash
cargo run
```

## CLI Installation

`aprender-data` includes the `aprender-data` command-line tool (gated behind the `cli` feature, enabled by default). Install it globally:

```bash
cargo install aprender-data --features cli
```

Verify the CLI:

```bash
aprender-data --version
aprender-data --help
```

## Building from Source

```bash
git clone https://github.com/paiml/aprender.git
cd aprender

# Run tests
cargo test -p aprender-data --all-features

# Build release
cargo build --release -p aprender-data --features cli

# Install CLI
cargo install --path crates/aprender-data --features cli
```

## WASM Setup

For WebAssembly targets:

```bash
# Install wasm-pack
cargo install wasm-pack

# Build for WASM
wasm-pack build --target web
```

See [Browser Integration](../serve/browser-integration.md) for detailed WASM usage.
