//! Explicit host storage state for frozen transformer base weights (`#10234`).
//!
//! Replaces any "empty `Vec`" sentinel with an explicit two-state enum so
//! CPU-only operations fail loudly with [`crate::Error::UnsupportedOperation`]
//! when frozen transformer layers are resident exclusively in GPU NF4 VRAM.
//!
//! # Tensor Placement Contract (`#10234`)
//!
//! | Tensor class | `CpuBase` | `CudaNf4Base` |
//! |---|---|---|
//! | Transformer layers (`0..L`) | Host FP32 (`Box<Transformer>`) | GPU NF4 (`CudaNf4TransformerBlock`), zero host copy |
//! | `embed_tokens` | Host FP32 | Host FP32 (+ optional GPU mirror when VRAM allows) |
//! | Final `norm` | Host FP32 | Host FP32 + GPU `final_norm_weight` |
//! | `lm_head` (tied) | `None` (uses `embed_tokens`) | `None` (uses `embed_tokens`) |
//! | `lm_head` (untied) | `Some(Tensor)` Host FP32 | `Some(Tensor)` Host FP32 |
//! | RoPE tables | Derived from `config` | Derived from `config` |
//! | NF4 quantization scales | N/A | GPU-resident inside `CudaNf4TransformerBlock` |
//! | `ClassifyPipeline.classifier` | Host FP32 (+ GPU mirror) | Host FP32 (+ GPU mirror) |

use crate::error::{Error, Result};
use crate::transformer::{Embedding, RMSNorm, Transformer, TransformerConfig};
use crate::Tensor;
use std::path::{Path, PathBuf};

/// Explicit host storage state for frozen transformer base weights.
#[allow(clippy::large_enum_variant)]
pub enum BaseWeightStorage {
    /// Full FP32 transformer resident in host RAM.
    CpuBase(Box<Transformer>),
    /// Frozen transformer layers quantized and resident in GPU NF4 VRAM;
    /// host RAM retains ONLY config, embeddings, final RMSNorm, and optional untied `lm_head`.
    CudaNf4Base {
        /// Model hyperparameters (includes RoPE theta, eps, layer count, dims).
        config: TransformerConfig,
        /// Token embedding table (`[vocab_size, hidden_size]`).
        embed_tokens: Embedding,
        /// Final RMSNorm weight (`[hidden_size]`).
        norm: RMSNorm,
        /// Separate output projection when untied; `None` when tied to `embed_tokens.weight`.
        lm_head: Option<Tensor>,
        /// Original base checkpoint path (for provenance / streaming merge).
        source_path: Option<PathBuf>,
    },
}

impl BaseWeightStorage {
    /// Wrap a full CPU [`Transformer`] as [`BaseWeightStorage::CpuBase`].
    #[must_use]
    pub fn cpu(model: Transformer) -> Self {
        Self::CpuBase(Box::new(model))
    }

    /// Model configuration (available in both storage modes).
    #[must_use]
    pub fn config(&self) -> &TransformerConfig {
        match self {
            Self::CpuBase(model) => &model.config,
            Self::CudaNf4Base { config, .. } => config,
        }
    }

    /// Token embedding table (available in both storage modes).
    #[must_use]
    pub fn embed_tokens(&self) -> &Embedding {
        match self {
            Self::CpuBase(model) => &model.embed_tokens,
            Self::CudaNf4Base { embed_tokens, .. } => embed_tokens,
        }
    }

    /// Final RMSNorm layer (available in both storage modes).
    #[must_use]
    pub fn norm(&self) -> &RMSNorm {
        match self {
            Self::CpuBase(model) => &model.norm,
            Self::CudaNf4Base { norm, .. } => norm,
        }
    }

    /// Optional untied language model head (`None` when tied to `embed_tokens`).
    #[must_use]
    pub fn lm_head(&self) -> Option<&Tensor> {
        match self {
            Self::CpuBase(model) => model.lm_head.as_ref(),
            Self::CudaNf4Base { lm_head, .. } => lm_head.as_ref(),
        }
    }

    /// Effective language model head weight (`lm_head` if untied, else `embed_tokens.weight`).
    #[must_use]
    pub fn lm_head_weight(&self) -> &Tensor {
        self.lm_head().unwrap_or(&self.embed_tokens().weight)
    }

    /// Optional base checkpoint path (set on `CudaNf4Base` when loaded from disk).
    #[must_use]
    pub fn source_path(&self) -> Option<&Path> {
        match self {
            Self::CpuBase(_) => None,
            Self::CudaNf4Base { source_path, .. } => source_path.as_deref(),
        }
    }

    /// Whether frozen transformer layers live exclusively in GPU NF4 VRAM.
    #[must_use]
    pub fn is_cuda_nf4(&self) -> bool {
        matches!(self, Self::CudaNf4Base { .. })
    }

    /// Borrow the full CPU [`Transformer`], or fail closed with
    /// [`Error::UnsupportedOperation`] when in `CudaNf4Base` mode.
    ///
    /// # Errors
    /// Returns [`Error::UnsupportedOperation`] if frozen layers are GPU NF4-only.
    pub fn cpu_model(&self) -> Result<&Transformer> {
        match self {
            Self::CpuBase(model) => Ok(model),
            Self::CudaNf4Base { config, .. } => Err(Error::UnsupportedOperation(format!(
                "CPU transformer layers are unavailable in CudaNf4Base mode ({} layers reside in GPU NF4 VRAM); \
                 use GPU execution or load a CpuBase model",
                config.num_hidden_layers
            ))),
        }
    }

    /// Mutably borrow the full CPU [`Transformer`], or fail closed with
    /// [`Error::UnsupportedOperation`] when in `CudaNf4Base` mode.
    ///
    /// # Errors
    /// Returns [`Error::UnsupportedOperation`] if frozen layers are GPU NF4-only.
    pub fn cpu_model_mut(&mut self) -> Result<&mut Transformer> {
        match self {
            Self::CpuBase(model) => Ok(model),
            Self::CudaNf4Base { config, .. } => Err(Error::UnsupportedOperation(format!(
                "CPU transformer layers are unavailable in CudaNf4Base mode ({} layers reside in GPU NF4 VRAM); \
                 use GPU execution or load a CpuBase model",
                config.num_hidden_layers
            ))),
        }
    }

    /// Transition `CpuBase(Box<Transformer>)` into `CudaNf4Base`, dropping all host
    /// FP32 `TransformerBlock`s while preserving `config`, `embed_tokens`, `norm`,
    /// and optional untied `lm_head`.
    #[must_use]
    pub fn into_cuda_nf4_base(self, source_path: Option<PathBuf>) -> Self {
        match self {
            Self::CpuBase(model) => {
                let Transformer { config, embed_tokens, layers, norm, lm_head } = *model;
                let num_layers = layers.len();
                drop(layers);
                if num_layers > 0 {
                    eprintln!(
                        "[CUDA] Transitioned BaseWeightStorage CpuBase -> CudaNf4Base \
                         (freed {num_layers} host FP32 transformer layers)"
                    );
                }
                Self::CudaNf4Base { config, embed_tokens, norm, lm_head, source_path }
            }
            already @ Self::CudaNf4Base { .. } => already,
        }
    }
}

/// Estimate minimum host RAM (bytes) required to materialize and train a full
/// FP32 CPU `Transformer` (`embed_tokens` + `lm_head` + all layers + 75% working
/// overhead for loader buffers/page cache, autograd activations, and optimizer state;
/// empirically ~53.4 GiB for 7B models).
#[must_use]
pub fn estimate_cpu_fp32_host_bytes(config: &TransformerConfig) -> u64 {
    let layer_elems =
        (config.per_layer_weight_elements() as u64).saturating_mul(config.num_hidden_layers as u64);
    let embed_elems = (config.vocab_size as u64).saturating_mul(config.hidden_size as u64);
    // Conservative untied accounting: embed + lm_head + layers, 4 bytes/f32.
    let weight_bytes = layer_elems.saturating_add(embed_elems.saturating_mul(2)).saturating_mul(4);
    // 75% working overhead (loader/dequant buffers + autograd activations + optimizer state).
    weight_bytes.saturating_add((weight_bytes / 4).saturating_mul(3))
}

/// Detect the effective host memory ceiling (bytes) from Linux cgroup v2 `memory.max`
/// and `/proc/meminfo` `MemTotal`, taking the minimum of any finite limits.
#[must_use]
pub fn detect_effective_host_memory_limit_bytes() -> Option<u64> {
    let cgroup_limit = read_cgroup_v2_memory_max();
    let host_total = read_proc_meminfo_total_bytes();
    match (cgroup_limit, host_total) {
        (Some(cg), Some(tot)) => Some(cg.min(tot)),
        (Some(cg), None) => Some(cg),
        (None, Some(tot)) => Some(tot),
        (None, None) => None,
    }
}

fn read_cgroup_v2_memory_max() -> Option<u64> {
    let cgroup_proc = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    for line in cgroup_proc.lines() {
        if let Some(rel) = line.strip_prefix("0::") {
            let trimmed = rel.trim_start_matches('/');
            let mut path = PathBuf::from("/sys/fs/cgroup");
            if !trimmed.is_empty() {
                path.push(trimmed);
            }
            // Walk up the cgroup hierarchy to find the tightest finite `memory.max`.
            let mut tightest: Option<u64> = None;
            let mut cur = path.as_path();
            loop {
                let mem_max = cur.join("memory.max");
                if let Ok(raw) = std::fs::read_to_string(&mem_max) {
                    let s = raw.trim();
                    if s != "max" {
                        if let Ok(bytes) = s.parse::<u64>() {
                            tightest = Some(tightest.map_or(bytes, |prev| prev.min(bytes)));
                        }
                    }
                }
                if cur == Path::new("/sys/fs/cgroup") {
                    break;
                }
                let Some(parent) = cur.parent() else {
                    break;
                };
                cur = parent;
            }
            return tightest;
        }
    }
    None
}

fn read_proc_meminfo_total_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb_str = rest.split_whitespace().next()?;
            let kb = kb_str.parse::<u64>().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Fail fast if materializing a full FP32 CPU `Transformer` would exceed 90% of
/// the detected host/cgroup memory ceiling (`#10234`).
///
/// # Errors
/// Returns [`Error::ConfigError`] with exact estimated GiB, limit GiB, and
/// actionable remediation (`--quantize-nf4` on CUDA) when the model cannot fit.
pub fn check_cpu_fp32_memory_budget(config: &TransformerConfig) -> Result<()> {
    let Some(limit_bytes) = detect_effective_host_memory_limit_bytes() else {
        return Ok(());
    };
    check_cpu_fp32_memory_budget_with_limit(config, limit_bytes)
}

/// Pure, testable variant of [`check_cpu_fp32_memory_budget`] against an explicit
/// `limit_bytes` ceiling.
///
/// # Errors
/// Returns [`Error::ConfigError`] if estimated FP32 CPU host RAM exceeds 90% of `limit_bytes`.
pub fn check_cpu_fp32_memory_budget_with_limit(
    config: &TransformerConfig,
    limit_bytes: u64,
) -> Result<()> {
    let estimated = estimate_cpu_fp32_host_bytes(config);
    let safe_ceiling = limit_bytes / 10 * 9;
    if estimated > safe_ceiling {
        let est_gib = estimated as f64 / (1024.0 * 1024.0 * 1024.0);
        let lim_gib = limit_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        return Err(Error::ConfigError(format!(
            "CPU FP32 model load refuses to start: estimated host RAM {est_gib:.1} GiB \
             exceeds 90% of effective memory limit {lim_gib:.1} GiB ({} layers, hidden={}). \
             Enable --quantize-nf4 on CUDA for streaming layer-by-layer NF4 loading, \
             or raise the host/cgroup MemoryMax ceiling.",
            config.num_hidden_layers, config.hidden_size
        )));
    }
    Ok(())
}
