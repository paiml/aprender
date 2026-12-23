# Canonical Datasets

Alimentar provides built-in access to well-known ML datasets for tutorials, benchmarking, and quick experimentation. All datasets follow a **sovereign-first** design: embedded samples work offline without any network dependency.

## Design Philosophy

- **Offline by default**: Small embedded samples work without downloads
- **Optional full data**: Enable `hf-hub` feature for complete datasets
- **Uniform API**: All datasets implement `CanonicalDataset` trait
- **Zero configuration**: One-liner loading with sensible defaults

## Available Datasets

> **Important:** The default offline functions `mnist()`, `fashion_mnist()`, `cifar10()`, and `cifar100()` return **100 synthetic code-drawn patterns or flat-color images each** (NOT the real benchmark datasets). Enable `hf-hub` and call `load_full()` to download the real datasets from HuggingFace Hub. `iris()` embeds the real 150-row Iris dataset.

| Dataset | Function | Embedded (offline) | Full (`load_full()`, `hf-hub`) | Use Case |
|---------|----------|--------------------|-------------------------------|----------|
| Iris | `iris()` | 150 (real) | N/A | Classification intro |
| MNIST | `mnist()` | 100 (synthetic drawn, 10 identical copies/digit) | 70,000 (real) | Digit recognition |
| Fashion-MNIST | `fashion_mnist()` | 100 (synthetic drawn, 10/class) | 70,000 (real) | Clothing classification |
| CIFAR-10 | `cifar10()` | 100 (synthetic flat-color, 10/class) | 60,000 (real) | Image classification |
| CIFAR-100 | `cifar100()` | 100 (synthetic flat-color, 1/fine class) | 60,000 (real) | Fine-grained classification |

## Quick Start

```rust
use alimentar::datasets::{iris, mnist, cifar10, CanonicalDataset};

// Load datasets (no network required)
let iris = iris()?;
let mnist = mnist()?;
let cifar = cifar10()?;

// Common trait methods
println!("Iris: {} samples, {} features", iris.len(), iris.num_features());
println!("MNIST: {} classes", mnist.num_classes());
println!("CIFAR-10: {}", cifar.description());
```

## The CanonicalDataset Trait

All canonical datasets implement this trait:

```rust
pub trait CanonicalDataset {
    fn data(&self) -> &ArrowDataset;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool;
    fn num_features(&self) -> usize;
    fn num_classes(&self) -> usize;
    fn feature_names(&self) -> &'static [&'static str];
    fn target_name(&self) -> &'static str;
    fn description(&self) -> &'static str;
}
```

## Train/Test Splits

MNIST and CIFAR-10 provide built-in 80/20 splits:

```rust
let mnist = mnist()?;
let split = mnist.split()?;

println!("Train: {} samples", split.train.len());
println!("Test: {} samples", split.test.len());
```

## Full Datasets (Optional)

For production use, enable the `hf-hub` feature to download complete datasets:

```toml
[dependencies]
alimentar = { version = "0.1", features = ["hf-hub"] }
```

```rust
// Downloads from HuggingFace Hub on first use
let full_mnist = MnistDataset::load_full()?;
let full_cifar = Cifar10Dataset::load_full()?;
```
