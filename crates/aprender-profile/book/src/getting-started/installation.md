# Installation

## From crates.io (Recommended)

Once published, install the latest stable version (`aprender-profile` crate, library module `renacer`):

```bash
cargo install aprender-profile
```

## From GitHub (Latest Development Version)

Install directly from the main branch:

```bash
cargo install --git https://github.com/paiml/aprender aprender-profile
```

## From Source

For development or contributing:

```bash
# Clone the repository
git clone https://github.com/paiml/aprender
cd aprender

# Build and install locally
cargo install --path crates/aprender-profile
```

## Verify Installation

Check that `aprender-profile` is installed correctly:

```bash
# Check version
aprender-profile --version
# Output: aprender-profile 0.83.1 (...)

# Try a simple trace
aprender-profile -- echo "Hello, aprender-profile!"
# Should show syscalls like write(1, "Hello, aprender-profile!\n", 25) = 25
```

## System Requirements

- **Linux** - Renacer uses ptrace, which is Linux-specific
- **Rust 1.70+** - For building from source
- **Debug symbols** (optional) - For source correlation features

## Next Steps

Now that you have renacer installed, proceed to:
- [Quick Start](./quick-start.md) - Run your first traces
- [Basic Tracing](./basic-tracing.md) - Learn tracing fundamentals
