---
schema_version: "1.0"
kind: library
entrypoints: [crates/aprender-contracts-cli]
---

<p align="center">
  <img src="docs/hero.svg" alt="aprender" width="100%">
</p>

<p align="center">
  <a href="https://crates.io/crates/aprender">
    <img src="https://img.shields.io/crates/v/aprender.svg" alt="crates.io">
  </a>
  <a href="https://docs.rs/aprender">
    <img src="https://docs.rs/aprender/badge.svg" alt="docs.rs">
  </a>
  <a href="https://github.com/paiml/aprender/actions/workflows/ci.yml">
    <img src="https://github.com/paiml/aprender/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License">
  </a>
</p>

# aprender

A machine-learning framework in pure Rust. One `cargo install` gives you `apr`, a single binary that runs, serves, fine-tunes, quantizes and inspects models in GGUF, SafeTensors and its own `.apr` format. The same code is available as a Rust library.

## Quick start

```text
cargo install aprender
apr run hf://Qwen/Qwen2.5-Coder-0.5B-Instruct "Explain quicksort in three sentences."
```

`apr run` downloads the model, caches it and generates. `apr list` shows what is cached and `apr rm` removes it. These are the target commands of the first-run plan; not all of them work in the current release yet, and [#7477](https://github.com/paiml/aprender/issues/7477) tracks which do.

## Install

From crates.io:

```text
cargo install aprender                    # CPU only
cargo install aprender --features cuda    # NVIDIA GPU
cargo install aprender --features full    # training, visualization and zram as well
apr --version
```

Pre-built binary, for Linux x86_64 and aarch64:

```text
curl -LsSf https://paiml.com/apr/install.sh | sh
```

The installer is POSIX `sh` and checks the release archive against its published SHA-256 before it installs. To read it first, download it with `-o install.sh` and run `sh install.sh`. Release notes are on [GitHub Releases](https://github.com/paiml/aprender/releases).

## What `apr` does

| Stage | Commands |
|---|---|
| Inference | `apr run`, `apr chat`, `apr serve` |
| Training | `apr finetune`, `apr train`, `apr pretrain`, `apr distill` |
| Model operations | `apr convert`, `apr quantize`, `apr merge`, `apr export`, `apr compile` |
| Inspection | `apr inspect`, `apr validate`, `apr tensors`, `apr diff`, `apr trace`, `apr lint` |
| Profiling | `apr profile`, `apr bench`, `apr qa` |
| Registry | `apr pull`, `apr list`, `apr rm`, `apr publish`, `apr registry` |
| GPU | `apr gpu`, `apr parity`, `apr ptx` |
| Observability | `apr tui`, `apr monitor`, `apr cbtop` |

`apr --help` lists every command, and the [book](book/src/SUMMARY.md) has a chapter for each. The [command tour](docs/command-tour.md) takes one model through them.

## Serve a model

`apr serve` exposes an OpenAI-style chat completions endpoint:

```text
apr serve run Qwen/Qwen2.5-Coder-0.5B-Instruct --port 18080 &

curl -sf localhost:18080/v1/chat/completions -H content-type:application/json \
  -d '{"model":"Qwen/Qwen2.5-Coder-0.5B-Instruct","messages":[{"role":"user","content":"What is 2+2?"}]}'
```

Wait until the server answers on `/health` before the first request. It runs until you stop it (`kill %1`).

## Library usage

```toml
[dependencies]
aprender = "0.75"
```

```rust
use aprender::linear_model::LinearRegression;
use aprender::prelude::{Matrix, Vector};
use aprender::traits::Estimator;

// Train on y = 2*x + 1
let x = Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("valid matrix dimensions");
let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

let mut model = LinearRegression::new();
model.fit(&x, &y).expect("linear regression fit should succeed");
let predictions = model.predict(&x);
let r2 = model.score(&x, &y);
assert!(r2 > 0.99);
```

The library covers linear and logistic regression, decision trees, random forests, gradient boosting, naive Bayes, KNN, SVM, k-means, PCA, ICA, ARIMA, GLMs, graph algorithms, Bayesian inference, and text and audio processing. API documentation is on [docs.rs](https://docs.rs/aprender).

## Provable contracts

Each CLI command and compute kernel is bound to a YAML contract that states its equations, preconditions and postconditions, with tests written to falsify them. CI fails when code and contract disagree.

```yaml
equations:
  validate_exit_code:
    formula: exit_code = if score < 50 then 5 else 0
    invariants:
    - score < 50 implies exit_code != 0
falsification_tests:
- id: FALSIFY-CLI-001
  prediction: apr validate bad-model.apr exits non-zero
```

The contracts live under [`contracts/`](contracts/) and cover inference, training, quantization, tokenization, model formats and the CLI.

## Documentation

- [Book](book/src/SUMMARY.md): a chapter for each CLI command and library module.
- [`paiml/apr-cookbook`](https://github.com/paiml/apr-cookbook): worked examples, from data preparation to serving.
- [Command tour](docs/command-tour.md): one model through download, inspection, conversion, inference, serving and profiling.
- [Migration guide](docs/migration.md): moving from the `trueno`, `entrenar`, `realizar` and `batuta` crates.
- [GPU support](docs/GPU-SUPPORT.md).
- [Architecture](docs/architecture.md): the crate layout.
- [Known issues](docs/known-issues.md): open limits on particular hardware and models.
- [Performance](docs/performance.md): where a throughput figure comes from and when it may be quoted.
- Benchmarks you can rerun: [`paiml/candle-vs-apr`](https://github.com/paiml/candle-vs-apr) for inference and [`paiml/ground-truth-apr-ludwig`](https://github.com/paiml/ground-truth-apr-ludwig) for training.

## Contributing

```text
git clone https://github.com/paiml/aprender
cd aprender
cargo test --workspace --lib
```

See [CONTRIBUTING.md](CONTRIBUTING.md). This page is checked too; CI runs:

```bash
setsid --wait bash scripts/check_readme_claims.sh
```

## License

MIT. See [LICENSE](LICENSE).
