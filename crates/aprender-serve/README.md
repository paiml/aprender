<p align="center">
  <img src="assets/hero.svg" width="800" alt="realizar - Production LLM Inference Engine">
</p>

<h1 align="center">realizar</h1>

<p align="center">
  <strong>Production LLM Inference Engine for the Sovereign AI Stack</strong>
</p>

<p align="center">
  <a href="https://crates.io/crates/aprender-serve">
    <img src="https://img.shields.io/crates/v/aprender-serve.svg" alt="crates.io">
  </a>
  <a href="https://docs.rs/aprender-serve">
    <img src="https://docs.rs/aprender-serve/badge.svg" alt="docs.rs">
  </a>
  <a href="https://github.com/paiml/aprender/actions/workflows/ci.yml">
    <img src="https://github.com/paiml/aprender/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License">
  </a>
  <a href="https://www.rust-lang.org">
    <img src="https://img.shields.io/badge/rust-1.89%2B-orange.svg" alt="Rust 1.89+">
  </a>
</p>

<p align="center">
  <a href="#what-is-realizar">What is realizar?</a> |
  <a href="#installation">Installation</a> |
  <a href="#usage">Usage</a> |
  <a href="#features">Features</a> |
  <a href="#quality">Quality</a> |
  <a href="#sovereign-ai-stack">Stack</a> |
  <a href="#documentation">Docs</a>
</p>

---

## Table of Contents

- [What is realizar?](#what-is-realizar)
- [Installation](#installation)
- [Usage](#usage)
- [Features](#features)
- [Benchmarks](#benchmarks)
- [Quality](#quality)
- [Sovereign AI Stack](#sovereign-ai-stack)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

## What is realizar?

realizar is a pure Rust LLM inference engine. It loads models in APR v2,
GGUF, and SafeTensors formats, runs transformer inference with quantized
kernels (Q4\_K through Q8\_0), and serves predictions over an
OpenAI-compatible REST API.

Key design decisions:

- **Row-major mandate** -- All tensors are row-major internally. GGUF
  column-major data is transposed at import by aprender. This matches
  PyTorch/SafeTensors layout and simplifies kernel implementations.
- **Pure Rust CUDA** -- GPU acceleration via trueno-gpu generates PTX
  directly from Rust. No nvcc, no LLVM, no C++ dependencies.
- **Cost-based dispatch** -- Backend selection (GPU/SIMD/scalar) uses a
  5x PCIe cost model to avoid GPU overhead on small workloads.

## Installation

### CLI

```bash
cargo install aprender   # installs `apr`; this crate ships no binary of its own
```

### Library

Add to your `Cargo.toml`:

```toml
[dependencies]
aprender-serve = "0.76.0"
```

## Usage

### Serving

```bash
# Start demo server
realizar serve --demo --port 8080

# Health check
curl http://localhost:8080/health

# Prometheus metrics
curl http://localhost:8080/metrics
```

### OpenAI-Compatible API

```bash
# Chat completions
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 50
  }'

# Streaming
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

### Library API

```rust
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use realizar::chat_template::{auto_detect_template, ChatMessage};

let template = auto_detect_template("Qwen2-0.5B-Instruct");
let messages = vec![
    ChatMessage::system("You are a helpful assistant."),
    ChatMessage::user("Hello!"),
];
let formatted = template.format_conversation(&messages)?;
# Ok(())
# }
```

### Tracing

Use the `X-Trace-Level` header for inference debugging:

```bash
# Brick-level: token-by-token timing
curl -H "X-Trace-Level: brick" -X POST http://localhost:8080/v1/chat/completions ...

# Layer-level: per-layer timing breakdown
curl -H "X-Trace-Level: layer" -X POST http://localhost:8080/v1/chat/completions ...
```

## Features

### Model Formats

| Format | Description |
|--------|-------------|
| APR v2 | Native format with LZ4/ZSTD compression, zero-copy loading, Int4/Int8 quantization |
| GGUF | llama.cpp-compatible quantized models |
| SafeTensors | HuggingFace full-precision format |

### GPU Kernels

| Kernel | Purpose |
|--------|---------|
| `GemmKernel` | Matrix multiplication (naive, tiled, tensor core) |
| `AttentionKernel` | FlashAttention-style tiled attention |
| `SoftmaxKernel` | Numerically stable with warp shuffle |
| `LayerNormKernel` | Fused layer normalization |
| `QuantizeKernel` | Q4\_K dequantization fused with matmul |
| `Q5KKernel` | Q5\_K dequantization |
| `Q6KKernel` | Q6\_K dequantization |

### Quantization

Q4\_0, Q8\_0, Q4\_K, Q5\_K, Q6\_K -- SIMD-accelerated on AVX2, AVX-512,
and NEON. GPU dequantization fused with matrix operations to avoid
memory round-trips.

### KV Cache

Autoregressive decoding with persistent key-value cache. Supports
grouped-query attention (GQA) for models like Qwen2.5 and Llama 3.

### Chat Templates

Automatic template detection from model metadata:

| Format | Models | System Prompt |
|--------|--------|---------------|
| ChatML | Qwen2, Yi, OpenHermes | Yes |
| Llama2 | TinyLlama, Vicuna, LLaMA 2 | Yes |
| Mistral | Mistral-7B, Mixtral | No |
| Phi | Phi-2, Phi-3 | Yes |
| Alpaca | Alpaca, Guanaco | Yes |
| Raw | Fallback | Passthrough |
| Custom | Any (Jinja2) | Configurable |

### Feature Flags

| Flag | Description |
|------|-------------|
| `default` | server + cli + gpu |
| `cuda` | NVIDIA CUDA support (pure Rust PTX, no nvcc) |
| `minimal` | Core inference only |
| `bench-http` | External server benchmarking |

## Benchmarks

### LLM Inference (GPU)

| Model | Size | Format | Backend | Throughput |
|-------|------|--------|---------|------------|
| Qwen2.5-Coder Q4\_K\_M | 1.5B | APR | RTX 4090 (CUDA) | 240 tok/s |
| Phi-2 Q4\_K\_M | 2.7B | GGUF | RTX 4090 (CUDA) | 276 tok/s |
| Phi-2 Q4\_K\_M | 2.7B | GGUF | llama.cpp CUDA | 256 tok/s |
| Phi-2 Q4\_K\_M | 2.7B | GGUF | Ollama CUDA | 228 tok/s |

realizar achieves 8--21% faster inference than llama.cpp/Ollama via pure
Rust CUDA PTX generation.

### Classical ML (APR Format)

| Model | Parameters | Latency | Throughput |
|-------|------------|---------|------------|
| Iris | 131 | 103ns | 9.6M inferences/sec |
| MNIST | 103K | 73us | 13.6K inferences/sec |
| Large NN | 1M | 410us | 2.4K inferences/sec |

Methodology follows Hoefler & Belli SC'15 (CV-based stopping, warmup
iterations discarded).

## Quality

- Test counts: derive with `cargo test -p aprender-serve`; no hand-typed total
- **95%+ line coverage** via cargo-llvm-cov
- **Zero clippy warnings** with `-D warnings`
- **Mutation testing** via cargo-mutants
- **Provable contracts** -- 1,725 bindings with AllImplemented policy

## Sovereign AI Stack

realizar is the inference layer of the PAIML Sovereign AI Stack:

| Layer | Crate | Purpose |
|-------|-------|---------|
| Compute | [trueno](https://crates.io/crates/aprender-compute) | SIMD/GPU primitives (AVX2/AVX-512/NEON, wgpu) |
| ML | [aprender](https://crates.io/crates/aprender) | ML algorithms, APR v2 format |
| Training | [entrenar](https://crates.io/crates/aprender-train) | Autograd, LoRA/QLoRA, quantization |
| Inference | **realizar** | LLM inference, GPU kernels, model serving |
| Speech | [whisper-apr](https://crates.io/crates/whisper-apr) | Pure Rust Whisper ASR |
| Distribution | [repartir](https://crates.io/crates/aprender-distribute) | Distributed compute (CPU/GPU/Remote) |
| Registry | [pacha](https://crates.io/crates/aprender-registry) | Model registry with Ed25519 signatures |
| Orchestration | [batuta](https://crates.io/crates/aprender-orchestrate) | Stack coordination and CLI |

## Documentation

- **API docs**: [docs.rs/aprender-serve](https://docs.rs/aprender-serve)
- **Repository**: [https://github.com/paiml/aprender/tree/main/crates/aprender-serve](https://github.com/paiml/aprender/tree/main/crates/aprender-serve)
- **Cookbook**: [github.com/paiml/apr-cookbook](https://github.com/paiml/apr-cookbook)

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines, or open an issue to discuss your idea first.

## License

MIT -- [Pragmatic AI Labs](https://paiml.com)

---

Part of the [Aprender monorepo](https://github.com/paiml/aprender) — 70 workspace crates.

## Crate Documentation

# Realizar

Pure Rust, portable, high-performance ML library with unified CPU/GPU/WASM support.

Realizar (Spanish: "to accomplish, to achieve") provides a unified API for machine learning
operations that automatically dispatches to the optimal backend based on data size,
operation complexity, and available hardware.

## Features

- **Unified API**: Single interface for CPU SIMD, GPU, and WASM execution
- **Native Integration**: First-class support for `trueno` and `aprender`
- **Memory Safe**: Zero unsafe code in public API, leveraging Rust's type system
- **Production Ready**: EXTREME TDD, 85%+ coverage, zero tolerance for defects

## Example

```rust
use realizar::Tensor;

// Create tensors
let a = Tensor::from_vec(vec![3, 3], vec![
    1.0, 2.0, 3.0,
    4.0, 5.0, 6.0,
    7.0, 8.0, 9.0,
]).expect("test");

// Check tensor properties
assert_eq!(a.shape(), &[3, 3]);
assert_eq!(a.ndim(), 2);
assert_eq!(a.size(), 9);
```

## Future Operations (Phase 1+)

```rust,ignore
// Element-wise operations (SIMD-accelerated) - Coming in Phase 1
let sum = a.add(&b).expect("test");

// Matrix multiplication (GPU-accelerated for large matrices) - Coming in Phase 2
let product = a.matmul(&b).expect("test");
```

## Architecture

Realizar is built on top of:
- **Trueno**: Low-level compute primitives with SIMD/GPU/WASM backends
- **Aprender**: High-level ML algorithms (will be refactored to use Realizar)

## Quality Standards

Following EXTREME TDD methodology:
- Test Coverage: ≥85%
- Mutation Score: ≥80%
- TDG Score: ≥90/100
- Clippy Warnings: 0 (enforced)
- Cyclomatic Complexity: ≤10 per function
