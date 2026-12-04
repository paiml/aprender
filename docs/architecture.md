# Architecture

The repository is a monorepo with a flat `crates/aprender-*` layout, the same pattern as [Polars](https://github.com/pola-rs/polars), [Burn](https://github.com/tracel-ai/burn) and [Nushell](https://github.com/nushell/nushell):

```text
paiml/aprender/
├── Cargo.toml                      # Workspace root + `cargo install aprender`
├── crates/
│   ├── aprender-core/              # ML library (use aprender::*)
│   ├── apr-cli/                    # CLI logic
│   ├── aprender-compute/           # SIMD/GPU compute kernels
│   ├── aprender-gpu/               # CUDA PTX
│   ├── aprender-serve/             # Inference server
│   ├── aprender-train/             # Training loops
│   ├── aprender-orchestrate/       # Agents + RAG
│   ├── aprender-contracts/         # Provable contracts engine
│   ├── aprender-profile/           # Profiling
│   ├── aprender-db/ aprender-graph/ aprender-rag/
│   └── ...                         # more crates; `cargo metadata --no-deps` lists them all
├── contracts/                      # provable YAML contracts
└── book/                           # mdBook documentation
```

The authoritative list of workspace members is `cargo metadata --no-deps`. Directory listings under `crates/` also include excluded and non-crate directories, so they are not a crate count.
