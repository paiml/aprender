//! Qwen4-35B-A3B LoRA memory budget planner and analytical CPU backward reference.
//!
//! Foundation for `#8079` T3.6 (GB10 memory budget) and T3.7 (CPU backward
//! reference verified by central finite differences). All size arithmetic is
//! checked, and every public entry point refuses bad input with
//! [`Qwen4LoraError`] instead of panicking.

use thiserror::Error;

/// Bytes per fp32 element.
const BYTES_F32: u64 = 4;
/// AdamW state per trainable scalar: two fp32 moments plus one fp32 gradient.
const ADAMW_STATE_MULTIPLIER: u64 = 3;
/// One GiB in bytes.
const GIB: u64 = 1024 * 1024 * 1024;
/// Qwen4-35B-A3B layer count (30 GDN + 10 QSA).
const QWEN4_NUM_LAYERS: usize = 40;
/// Qwen4-35B-A3B hidden width.
const QWEN4_HIDDEN_DIM: usize = 2048;
/// Qwen4-35B-A3B Hyper-Connections stream count.
const QWEN4_HC_STREAMS: usize = 4;
/// Qwen4-35B-A3B routed expert count.
const QWEN4_NUM_EXPERTS: usize = 256;
/// Qwen4-35B-A3B experts routed per token.
const QWEN4_TOP_K: usize = 8;
/// Qwen4-35B-A3B vocabulary size (logits width).
const QWEN4_VOCAB_SIZE: usize = 248_320;
/// Qwen4-35B-A3B routed expert intermediate width.
const QWEN4_MOE_INTERMEDIATE: usize = 512;
/// Approximate `Q4_K_M` footprint of the frozen 35B base weights.
const QWEN4_FROZEN_BASE_BYTES: u64 = 22_000_000_000;
/// GB10 unified-memory ceiling (110 GiB).
const GB10_CEILING_BYTES: u64 = 110 * GIB;
/// Message for any checked arithmetic that overflows.
const OVERFLOW: &str = "arithmetic overflow";

/// Errors from the Qwen4 LoRA planner and CPU reference kernels.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum Qwen4LoraError {
    /// A configuration value is zero, out of range, or would overflow.
    #[error("invalid Qwen4 LoRA config: {0}")]
    InvalidConfig(&'static str),
    /// Two tensors disagree on length or shape.
    #[error("shape mismatch: {0}")]
    ShapeMismatch(&'static str),
    /// An input is NaN or infinite.
    #[error("non-finite value in {0}")]
    NonFinite(&'static str),
    /// The planned footprint exceeds the memory ceiling.
    #[error("memory budget exceeded: need {required_bytes} bytes, ceiling {ceiling_bytes} bytes")]
    MemoryBudgetExceeded {
        /// Total planned bytes.
        required_bytes: u64,
        /// Ceiling the plan must fit under.
        ceiling_bytes: u64,
    },
}

// ---------------------------------------------------------------------------
// Checked-arithmetic and validation helpers
// ---------------------------------------------------------------------------

fn invalid(what: &'static str) -> Qwen4LoraError {
    Qwen4LoraError::InvalidConfig(what)
}

fn checked_add_u64(a: u64, b: u64) -> Result<u64, Qwen4LoraError> {
    a.checked_add(b)
        .ok_or(Qwen4LoraError::InvalidConfig(OVERFLOW))
}

fn checked_mul_u64(a: u64, b: u64) -> Result<u64, Qwen4LoraError> {
    a.checked_mul(b)
        .ok_or(Qwen4LoraError::InvalidConfig(OVERFLOW))
}

fn checked_mul_usize(a: usize, b: usize) -> Result<usize, Qwen4LoraError> {
    a.checked_mul(b)
        .ok_or(Qwen4LoraError::InvalidConfig(OVERFLOW))
}

fn to_u64(v: usize) -> Result<u64, Qwen4LoraError> {
    u64::try_from(v).map_err(|_| invalid(OVERFLOW))
}

fn to_f64(v: usize) -> Result<f64, Qwen4LoraError> {
    u32::try_from(v)
        .map(f64::from)
        .map_err(|_| invalid("dimension exceeds u32"))
}

fn require_nonzero(v: usize, what: &'static str) -> Result<(), Qwen4LoraError> {
    if v == 0 {
        Err(invalid(what))
    } else {
        Ok(())
    }
}

fn require_len(actual: usize, expected: usize, what: &'static str) -> Result<(), Qwen4LoraError> {
    if actual == expected {
        Ok(())
    } else {
        Err(Qwen4LoraError::ShapeMismatch(what))
    }
}

fn require_finite(xs: &[f64], what: &'static str) -> Result<(), Qwen4LoraError> {
    if xs.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Qwen4LoraError::NonFinite(what))
    }
}

/// Smallest `r` with `r * r >= n`.
fn ceil_sqrt(n: u64) -> Result<u64, Qwen4LoraError> {
    let root = n.isqrt();
    if root * root < n {
        checked_add_u64(root, 1)
    } else {
        Ok(root)
    }
}

/// Dot product of two equal-length slices.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Row `idx` of a row-major matrix with `width` columns.
fn row(buf: &[f64], idx: usize, width: usize) -> &[f64] {
    &buf[idx * width..(idx + 1) * width]
}

// ---------------------------------------------------------------------------
// P9 GB10 memory budget planner
// ---------------------------------------------------------------------------

/// One adapted projection inside a layer: a frozen `out_dim x in_dim` weight
/// carrying rank-`rank` LoRA factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdapterTarget {
    /// Input width of the projection.
    pub in_dim: usize,
    /// Output width of the projection.
    pub out_dim: usize,
}

/// Configuration for the Qwen4 LoRA memory budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4LoraConfig {
    /// Total decoder layers.
    pub num_layers: usize,
    /// Hidden width.
    pub hidden_dim: usize,
    /// Hyper-Connections stream count.
    pub hc_streams: usize,
    /// Routed expert count.
    pub num_experts: usize,
    /// Experts routed per token.
    pub top_k: usize,
    /// Vocabulary size (logits are `seq * batch * vocab_size` fp32).
    pub vocab_size: usize,
    /// Routed expert intermediate width.
    pub moe_intermediate: usize,
    /// LoRA rank.
    pub rank: usize,
    /// Tokens per sequence.
    pub seq_len: usize,
    /// Sequences per step.
    pub batch_size: usize,
    /// Whether activations are checkpointed in `O(sqrt(L))` segments.
    pub grad_checkpointing: bool,
    /// Bytes held by the frozen base weights.
    pub frozen_base_bytes: u64,
    /// Ceiling the total footprint must fit under.
    pub ceiling_bytes: u64,
    /// Adapted projections present in every layer.
    pub adapter_targets_per_layer: Vec<AdapterTarget>,
}

impl Qwen4LoraConfig {
    /// Exact Qwen4-35B-A3B geometry (40 layers, `hidden_dim` 2048, 4 HC streams,
    /// 256 experts, top-8 routing) with four square attention-style adapters per layer.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` when `rank`, `seq_len` or `batch_size` is zero.
    pub fn qwen4_35b_a3b(
        rank: usize,
        seq_len: usize,
        batch_size: usize,
        grad_checkpointing: bool,
    ) -> Result<Self, Qwen4LoraError> {
        require_nonzero(rank, "rank")?;
        require_nonzero(seq_len, "seq_len")?;
        require_nonzero(batch_size, "batch_size")?;
        let square = AdapterTarget {
            in_dim: QWEN4_HIDDEN_DIM,
            out_dim: QWEN4_HIDDEN_DIM,
        };
        Ok(Self {
            num_layers: QWEN4_NUM_LAYERS,
            hidden_dim: QWEN4_HIDDEN_DIM,
            hc_streams: QWEN4_HC_STREAMS,
            num_experts: QWEN4_NUM_EXPERTS,
            top_k: QWEN4_TOP_K,
            vocab_size: QWEN4_VOCAB_SIZE,
            moe_intermediate: QWEN4_MOE_INTERMEDIATE,
            rank,
            seq_len,
            batch_size,
            grad_checkpointing,
            frozen_base_bytes: QWEN4_FROZEN_BASE_BYTES,
            ceiling_bytes: GB10_CEILING_BYTES,
            adapter_targets_per_layer: vec![square; 4],
        })
    }
}

/// Byte breakdown of a planned Qwen4 LoRA run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4LoraBudget {
    /// Trainable adapter scalars across all layers.
    pub adapter_params: u64,
    /// Adapter weights in fp32.
    pub adapter_bytes: u64,
    /// AdamW moments plus gradients in fp32.
    pub optimizer_bytes: u64,
    /// Activation bytes, checkpointed or not (HC streams, branch, routed
    /// experts, router logits, expert intermediates).
    pub activation_bytes: u64,
    /// Output logits `seq * batch * vocab_size` in fp32.
    pub logits_bytes: u64,
    /// Frozen base weight bytes.
    pub frozen_base_bytes: u64,
    /// Sum of every component above.
    pub total_bytes: u64,
}

fn validate_budget_config(cfg: &Qwen4LoraConfig) -> Result<(), Qwen4LoraError> {
    require_nonzero(cfg.num_layers, "num_layers")?;
    require_nonzero(cfg.hidden_dim, "hidden_dim")?;
    require_nonzero(cfg.hc_streams, "hc_streams")?;
    require_nonzero(cfg.num_experts, "num_experts")?;
    require_nonzero(cfg.top_k, "top_k")?;
    require_nonzero(cfg.vocab_size, "vocab_size")?;
    require_nonzero(cfg.moe_intermediate, "moe_intermediate")?;
    require_nonzero(cfg.rank, "rank")?;
    require_nonzero(cfg.seq_len, "seq_len")?;
    require_nonzero(cfg.batch_size, "batch_size")?;
    if cfg.top_k > cfg.num_experts {
        return Err(invalid("top_k exceeds num_experts"));
    }
    if cfg.adapter_targets_per_layer.is_empty() {
        return Err(invalid("adapter_targets_per_layer"));
    }
    for target in &cfg.adapter_targets_per_layer {
        require_nonzero(target.in_dim, "adapter in_dim")?;
        require_nonzero(target.out_dim, "adapter out_dim")?;
    }
    Ok(())
}

fn adapter_param_count(cfg: &Qwen4LoraConfig) -> Result<u64, Qwen4LoraError> {
    let rank = to_u64(cfg.rank)?;
    let mut per_layer: u64 = 0;
    for target in &cfg.adapter_targets_per_layer {
        let dims = checked_add_u64(to_u64(target.in_dim)?, to_u64(target.out_dim)?)?;
        per_layer = checked_add_u64(per_layer, checked_mul_u64(rank, dims)?)?;
    }
    checked_mul_u64(per_layer, to_u64(cfg.num_layers)?)
}

/// Number of layer-sized activation blocks held at peak.
///
/// Uncheckpointed: every layer is stored. Checkpointed: `ceil(sqrt(L))`
/// segment boundaries are stored and one segment of `ceil(L / segments)`
/// layers is recomputed during backward.
fn layer_units(cfg: &Qwen4LoraConfig) -> Result<u64, Qwen4LoraError> {
    let layers = to_u64(cfg.num_layers)?;
    if !cfg.grad_checkpointing {
        return Ok(layers);
    }
    let segments = ceil_sqrt(layers)?.max(1);
    let segment_len = layers.div_ceil(segments);
    checked_add_u64(segments, segment_len)
}

/// fp32 bytes one token occupies in one layer: HC streams, branch output,
/// routed top-k expert outputs, router logits, and the three saved expert
/// intermediates (gate, up, activated product) per routed expert.
fn per_token_layer_bytes(cfg: &Qwen4LoraConfig) -> Result<u64, Qwen4LoraError> {
    let hidden = to_u64(cfg.hidden_dim)?;
    let routed = to_u64(cfg.top_k)?;
    let expert_mid = checked_mul_u64(routed, checked_mul_u64(to_u64(cfg.moe_intermediate)?, 3)?)?;
    let parts = [
        checked_mul_u64(to_u64(cfg.hc_streams)?, hidden)?,
        hidden,
        checked_mul_u64(routed, hidden)?,
        to_u64(cfg.num_experts)?,
        expert_mid,
    ];
    let width = parts.into_iter().try_fold(0u64, checked_add_u64)?;
    checked_mul_u64(width, BYTES_F32)
}

/// Tokens in one step: `seq_len * batch_size`.
fn step_tokens(cfg: &Qwen4LoraConfig) -> Result<u64, Qwen4LoraError> {
    checked_mul_u64(to_u64(cfg.seq_len)?, to_u64(cfg.batch_size)?)
}

fn activation_bytes(cfg: &Qwen4LoraConfig) -> Result<u64, Qwen4LoraError> {
    let per_token = per_token_layer_bytes(cfg)?;
    let units = layer_units(cfg)?;
    checked_mul_u64(checked_mul_u64(step_tokens(cfg)?, per_token)?, units)
}

/// fp32 logits for every token of the step: `seq * batch * vocab`.
fn logits_bytes(cfg: &Qwen4LoraConfig) -> Result<u64, Qwen4LoraError> {
    let elems = checked_mul_u64(step_tokens(cfg)?, to_u64(cfg.vocab_size)?)?;
    checked_mul_u64(elems, BYTES_F32)
}

/// Lower-bound byte footprint of a Qwen4 LoRA run against its memory ceiling.
///
/// Counts frozen base, adapters, AdamW state, activations and logits. KV cache
/// and GDN recurrent state are NOT counted (their head geometry is not in this
/// config), so `Ok` means only "not refuted by the counted terms". It is never a
/// fit verdict and must not certify a run.
///
/// # Errors
///
/// Returns `InvalidConfig` for zero dimensions, an empty target list, or
/// overflow; `MemoryBudgetExceeded` when the counted terms alone exceed
/// `cfg.ceiling_bytes`.
pub fn plan_qwen4_lora_budget_lower_bound(
    cfg: &Qwen4LoraConfig,
) -> Result<Qwen4LoraBudget, Qwen4LoraError> {
    validate_budget_config(cfg)?;
    let adapter_params = adapter_param_count(cfg)?;
    let adapter_bytes = checked_mul_u64(adapter_params, BYTES_F32)?;
    let optimizer_bytes = checked_mul_u64(adapter_bytes, ADAMW_STATE_MULTIPLIER)?;
    let activation = activation_bytes(cfg)?;
    let logits = logits_bytes(cfg)?;
    let total_bytes = [
        cfg.frozen_base_bytes,
        adapter_bytes,
        optimizer_bytes,
        activation,
        logits,
    ]
    .into_iter()
    .try_fold(0u64, checked_add_u64)?;
    if total_bytes > cfg.ceiling_bytes {
        return Err(Qwen4LoraError::MemoryBudgetExceeded {
            required_bytes: total_bytes,
            ceiling_bytes: cfg.ceiling_bytes,
        });
    }
    Ok(Qwen4LoraBudget {
        adapter_params,
        adapter_bytes,
        optimizer_bytes,
        activation_bytes: activation,
        logits_bytes: logits,
        frozen_base_bytes: cfg.frozen_base_bytes,
        total_bytes,
    })
}

// ---------------------------------------------------------------------------
// LoRA-adapted linear layer
// ---------------------------------------------------------------------------

/// Shape of one LoRA-adapted linear layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoraLinearShape {
    /// Rows of `x` and `y`.
    pub batch: usize,
    /// Columns of `x` and `w`.
    pub in_dim: usize,
    /// Columns of `y` and rows of `w`.
    pub out_dim: usize,
    /// LoRA rank.
    pub rank: usize,
    /// LoRA alpha; the scale is `alpha / rank`.
    pub alpha: f64,
}

/// Borrowed row-major tensors of one LoRA-adapted linear layer.
#[derive(Debug, Clone, Copy)]
pub struct LoraLinearTensors<'a> {
    /// Input `[batch, in_dim]`.
    pub x: &'a [f64],
    /// Frozen weight `[out_dim, in_dim]`.
    pub w: &'a [f64],
    /// Adapter down-projection `[rank, in_dim]`.
    pub a: &'a [f64],
    /// Adapter up-projection `[out_dim, rank]`.
    pub b: &'a [f64],
}

/// Gradients of a LoRA-adapted linear layer. The frozen `w` has none.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraLinearGrads {
    /// Gradient with respect to `x`, `[batch, in_dim]`.
    pub dx: Vec<f64>,
    /// Gradient with respect to `a`, `[rank, in_dim]`.
    pub da: Vec<f64>,
    /// Gradient with respect to `b`, `[out_dim, rank]`.
    pub db: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
struct Dims {
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
}

impl From<LoraLinearShape> for Dims {
    fn from(shape: LoraLinearShape) -> Self {
        Self {
            batch: shape.batch,
            in_dim: shape.in_dim,
            out_dim: shape.out_dim,
            rank: shape.rank,
        }
    }
}

fn validate_lora(shape: LoraLinearShape, t: &LoraLinearTensors<'_>) -> Result<(), Qwen4LoraError> {
    require_nonzero(shape.batch, "batch")?;
    require_nonzero(shape.in_dim, "in_dim")?;
    require_nonzero(shape.out_dim, "out_dim")?;
    require_nonzero(shape.rank, "rank")?;
    if !shape.alpha.is_finite() {
        return Err(Qwen4LoraError::NonFinite("alpha"));
    }
    require_len(
        t.x.len(),
        checked_mul_usize(shape.batch, shape.in_dim)?,
        "lora x",
    )?;
    require_len(
        t.w.len(),
        checked_mul_usize(shape.out_dim, shape.in_dim)?,
        "lora w",
    )?;
    require_len(
        t.a.len(),
        checked_mul_usize(shape.rank, shape.in_dim)?,
        "lora a",
    )?;
    require_len(
        t.b.len(),
        checked_mul_usize(shape.out_dim, shape.rank)?,
        "lora b",
    )?;
    require_finite(t.x, "lora x")?;
    require_finite(t.w, "lora w")?;
    require_finite(t.a, "lora a")?;
    require_finite(t.b, "lora b")
}

fn lora_scale(shape: LoraLinearShape) -> Result<f64, Qwen4LoraError> {
    Ok(shape.alpha / to_f64(shape.rank)?)
}

/// `h[t, r] = sum_i x[t, i] * a[r, i]`, shape `[batch, rank]`.
fn project_down(x: &[f64], a: &[f64], dims: Dims) -> Vec<f64> {
    let mut h = Vec::with_capacity(dims.batch * dims.rank);
    for t in 0..dims.batch {
        for r in 0..dims.rank {
            h.push(dot(row(x, t, dims.in_dim), row(a, r, dims.in_dim)));
        }
    }
    h
}

/// `dh[t, r] = scale * sum_o dy[t, o] * b[o, r]`, shape `[batch, rank]`.
fn rank_grad(dims: Dims, dy: &[f64], b: &[f64], scale: f64) -> Vec<f64> {
    let mut dh = Vec::with_capacity(dims.batch * dims.rank);
    for t in 0..dims.batch {
        for r in 0..dims.rank {
            let s: f64 = (0..dims.out_dim)
                .map(|o| dy[t * dims.out_dim + o] * b[o * dims.rank + r])
                .sum();
            dh.push(scale * s);
        }
    }
    dh
}

/// `dx[t, i] = sum_o dy[t, o] * w[o, i] + sum_r dh[t, r] * a[r, i]`.
fn grad_x(dims: Dims, w: &[f64], a: &[f64], dy: &[f64], dh: &[f64]) -> Vec<f64> {
    let mut dx = Vec::with_capacity(dims.batch * dims.in_dim);
    for t in 0..dims.batch {
        for i in 0..dims.in_dim {
            let from_w: f64 = (0..dims.out_dim)
                .map(|o| dy[t * dims.out_dim + o] * w[o * dims.in_dim + i])
                .sum();
            let from_a: f64 = (0..dims.rank)
                .map(|r| dh[t * dims.rank + r] * a[r * dims.in_dim + i])
                .sum();
            dx.push(from_w + from_a);
        }
    }
    dx
}

/// `da[r, i] = sum_t dh[t, r] * x[t, i]`.
fn grad_a(dims: Dims, x: &[f64], dh: &[f64]) -> Vec<f64> {
    let mut da = Vec::with_capacity(dims.rank * dims.in_dim);
    for r in 0..dims.rank {
        for i in 0..dims.in_dim {
            let s: f64 = (0..dims.batch)
                .map(|t| dh[t * dims.rank + r] * x[t * dims.in_dim + i])
                .sum();
            da.push(s);
        }
    }
    da
}

/// `db[o, r] = scale * sum_t dy[t, o] * h[t, r]`.
fn grad_b(dims: Dims, dy: &[f64], h: &[f64], scale: f64) -> Vec<f64> {
    let mut db = Vec::with_capacity(dims.out_dim * dims.rank);
    for o in 0..dims.out_dim {
        for r in 0..dims.rank {
            let s: f64 = (0..dims.batch)
                .map(|t| dy[t * dims.out_dim + o] * h[t * dims.rank + r])
                .sum();
            db.push(scale * s);
        }
    }
    db
}

/// Forward pass `y = x W^T + scale * (x A^T) B^T`, with `scale = alpha / rank`.
///
/// # Errors
///
/// Returns `InvalidConfig` for zero dimensions, `ShapeMismatch` for wrong
/// tensor lengths, and `NonFinite` for NaN or infinite inputs.
pub fn lora_linear_forward(
    shape: LoraLinearShape,
    t: LoraLinearTensors,
) -> Result<Vec<f64>, Qwen4LoraError> {
    validate_lora(shape, &t)?;
    let scale = lora_scale(shape)?;
    let dims = Dims::from(shape);
    let h = project_down(t.x, t.a, dims);
    let mut y = Vec::with_capacity(dims.batch * dims.out_dim);
    for tok in 0..dims.batch {
        for o in 0..dims.out_dim {
            let base = dot(row(t.x, tok, dims.in_dim), row(t.w, o, dims.in_dim));
            let lora = dot(row(&h, tok, dims.rank), row(t.b, o, dims.rank));
            y.push(base + scale * lora);
        }
    }
    Ok(y)
}

/// Analytical backward pass for [`lora_linear_forward`], given `dy`.
///
/// # Errors
///
/// Same refusals as [`lora_linear_forward`], plus `ShapeMismatch` and
/// `NonFinite` for `dy`.
pub fn lora_linear_backward(
    shape: LoraLinearShape,
    t: LoraLinearTensors,
    dy: &[f64],
) -> Result<LoraLinearGrads, Qwen4LoraError> {
    validate_lora(shape, &t)?;
    require_len(
        dy.len(),
        checked_mul_usize(shape.batch, shape.out_dim)?,
        "lora dy",
    )?;
    require_finite(dy, "lora dy")?;
    let scale = lora_scale(shape)?;
    let dims = Dims::from(shape);
    let h = project_down(t.x, t.a, dims);
    let dh = rank_grad(dims, dy, t.b, scale);
    Ok(LoraLinearGrads {
        dx: grad_x(dims, t.w, t.a, dy, &dh),
        da: grad_a(dims, t.x, &dh),
        db: grad_b(dims, dy, &h, scale),
    })
}

// ---------------------------------------------------------------------------
// 4-stream Hyper-Connections residual block
// ---------------------------------------------------------------------------

/// Shape of one Hyper-Connections residual block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcShape {
    /// Token count.
    pub tokens: usize,
    /// Residual stream count.
    pub streams: usize,
    /// Width of each stream.
    pub dim: usize,
}

/// Borrowed tensors of one Hyper-Connections residual block.
#[derive(Debug, Clone, Copy)]
pub struct HcTensors<'a> {
    /// Residual streams `[tokens, streams, dim]`.
    pub streams: &'a [f64],
    /// Branch output `[tokens, dim]`.
    pub branch_out: &'a [f64],
    /// Pre-mix weights `[streams]`.
    pub alpha_pre: &'a [f64],
    /// Post-update branch weights `[streams]`.
    pub alpha_post: &'a [f64],
    /// Stream mixing matrix `[streams, streams]`.
    pub mix: &'a [f64],
}

/// Forward outputs of a Hyper-Connections block.
#[derive(Debug, Clone, PartialEq)]
pub struct HcForward {
    /// Pre-mixed input `[tokens, dim]`.
    pub h_in: Vec<f64>,
    /// Updated streams `[tokens, streams, dim]`.
    pub out: Vec<f64>,
}

/// Gradients of a Hyper-Connections block.
#[derive(Debug, Clone, PartialEq)]
pub struct HcGrads {
    /// Gradient with respect to the streams.
    pub d_streams: Vec<f64>,
    /// Gradient with respect to `alpha_pre`.
    pub d_alpha_pre: Vec<f64>,
    /// Gradient with respect to `alpha_post`.
    pub d_alpha_post: Vec<f64>,
    /// Gradient with respect to `mix`.
    pub d_mix: Vec<f64>,
    /// Gradient with respect to the branch output.
    pub d_branch_out: Vec<f64>,
}

/// Flat index of `[tok, s, d]` in a `[tokens, streams, dim]` tensor.
fn hc_idx(shape: HcShape, tok: usize, s: usize, d: usize) -> usize {
    (tok * shape.streams + s) * shape.dim + d
}

fn validate_hc(shape: HcShape, t: &HcTensors<'_>) -> Result<(), Qwen4LoraError> {
    require_nonzero(shape.tokens, "tokens")?;
    require_nonzero(shape.streams, "streams")?;
    require_nonzero(shape.dim, "dim")?;
    let stream_len = checked_mul_usize(shape.tokens, checked_mul_usize(shape.streams, shape.dim)?)?;
    require_len(t.streams.len(), stream_len, "hc streams")?;
    require_len(
        t.branch_out.len(),
        checked_mul_usize(shape.tokens, shape.dim)?,
        "hc branch_out",
    )?;
    require_len(t.alpha_pre.len(), shape.streams, "hc alpha_pre")?;
    require_len(t.alpha_post.len(), shape.streams, "hc alpha_post")?;
    require_len(
        t.mix.len(),
        checked_mul_usize(shape.streams, shape.streams)?,
        "hc mix",
    )?;
    require_finite(t.streams, "hc streams")?;
    require_finite(t.branch_out, "hc branch_out")?;
    require_finite(t.alpha_pre, "hc alpha_pre")?;
    require_finite(t.alpha_post, "hc alpha_post")?;
    require_finite(t.mix, "hc mix")
}

/// Forward pass:
/// `h_in[t, d] = sum_s alpha_pre[s] * streams[t, s, d]` and
/// `out[t, s, d] = sum_k mix[s, k] * streams[t, k, d] + alpha_post[s] * branch_out[t, d]`.
///
/// # Errors
///
/// Returns `InvalidConfig` for zero dimensions, `ShapeMismatch` for wrong
/// tensor lengths, and `NonFinite` for NaN or infinite inputs.
pub fn hc_residual_forward(shape: HcShape, t: HcTensors) -> Result<HcForward, Qwen4LoraError> {
    validate_hc(shape, &t)?;
    let mut h_in = vec![0.0; shape.tokens * shape.dim];
    let mut out = vec![0.0; t.streams.len()];
    for tok in 0..shape.tokens {
        for d in 0..shape.dim {
            h_in[tok * shape.dim + d] = (0..shape.streams)
                .map(|s| t.alpha_pre[s] * t.streams[hc_idx(shape, tok, s, d)])
                .sum();
        }
        for s in 0..shape.streams {
            for d in 0..shape.dim {
                let mixed: f64 = (0..shape.streams)
                    .map(|k| t.mix[s * shape.streams + k] * t.streams[hc_idx(shape, tok, k, d)])
                    .sum();
                out[hc_idx(shape, tok, s, d)] =
                    mixed + t.alpha_post[s] * t.branch_out[tok * shape.dim + d];
            }
        }
    }
    Ok(HcForward { h_in, out })
}

/// Backward pass for [`hc_residual_forward`], given `(d_h_in, d_out)`.
///
/// # Errors
///
/// Same refusals as [`hc_residual_forward`], plus `ShapeMismatch` and
/// `NonFinite` for the incoming gradients.
pub fn hc_residual_backward(
    shape: HcShape,
    t: HcTensors,
    d_h_in: &[f64],
    d_out: &[f64],
) -> Result<HcGrads, Qwen4LoraError> {
    validate_hc(shape, &t)?;
    require_len(d_h_in.len(), shape.tokens * shape.dim, "hc d_h_in")?;
    require_len(d_out.len(), t.streams.len(), "hc d_out")?;
    require_finite(d_h_in, "hc d_h_in")?;
    require_finite(d_out, "hc d_out")?;
    Ok(HcGrads {
        d_streams: hc_grad_streams(shape, &t, d_h_in, d_out),
        d_alpha_pre: hc_grad_alpha_pre(shape, t.streams, d_h_in),
        d_alpha_post: hc_grad_alpha_post(shape, t.branch_out, d_out),
        d_mix: hc_grad_mix(shape, t.streams, d_out),
        d_branch_out: hc_grad_branch(shape, &t, d_out),
    })
}

/// `d_streams[t, k, d] = alpha_pre[k] * d_h_in[t, d] + sum_s mix[s, k] * d_out[t, s, d]`.
fn hc_grad_streams(shape: HcShape, t: &HcTensors<'_>, d_h_in: &[f64], d_out: &[f64]) -> Vec<f64> {
    let mut grad = vec![0.0; t.streams.len()];
    for tok in 0..shape.tokens {
        for k in 0..shape.streams {
            for d in 0..shape.dim {
                let via_pre = t.alpha_pre[k] * d_h_in[tok * shape.dim + d];
                let via_mix: f64 = (0..shape.streams)
                    .map(|s| t.mix[s * shape.streams + k] * d_out[hc_idx(shape, tok, s, d)])
                    .sum();
                grad[hc_idx(shape, tok, k, d)] = via_pre + via_mix;
            }
        }
    }
    grad
}

/// `d_alpha_pre[s] = sum_{t, d} d_h_in[t, d] * streams[t, s, d]`.
fn hc_grad_alpha_pre(shape: HcShape, streams: &[f64], d_h_in: &[f64]) -> Vec<f64> {
    (0..shape.streams)
        .map(|s| {
            (0..shape.tokens)
                .flat_map(|tok| (0..shape.dim).map(move |d| (tok, d)))
                .map(|(tok, d)| d_h_in[tok * shape.dim + d] * streams[hc_idx(shape, tok, s, d)])
                .sum()
        })
        .collect()
}

/// `d_alpha_post[s] = sum_{t, d} d_out[t, s, d] * branch_out[t, d]`.
fn hc_grad_alpha_post(shape: HcShape, branch_out: &[f64], d_out: &[f64]) -> Vec<f64> {
    (0..shape.streams)
        .map(|s| {
            (0..shape.tokens)
                .flat_map(|tok| (0..shape.dim).map(move |d| (tok, d)))
                .map(|(tok, d)| d_out[hc_idx(shape, tok, s, d)] * branch_out[tok * shape.dim + d])
                .sum()
        })
        .collect()
}

/// `d_mix[s, k] = sum_{t, d} d_out[t, s, d] * streams[t, k, d]`.
fn hc_grad_mix(shape: HcShape, streams: &[f64], d_out: &[f64]) -> Vec<f64> {
    let mut grad = Vec::with_capacity(shape.streams * shape.streams);
    for s in 0..shape.streams {
        for k in 0..shape.streams {
            let total: f64 = (0..shape.tokens)
                .flat_map(|tok| (0..shape.dim).map(move |d| (tok, d)))
                .map(|(tok, d)| d_out[hc_idx(shape, tok, s, d)] * streams[hc_idx(shape, tok, k, d)])
                .sum();
            grad.push(total);
        }
    }
    grad
}

/// `d_branch_out[t, d] = sum_s alpha_post[s] * d_out[t, s, d]`.
fn hc_grad_branch(shape: HcShape, t: &HcTensors<'_>, d_out: &[f64]) -> Vec<f64> {
    let mut grad = Vec::with_capacity(shape.tokens * shape.dim);
    for tok in 0..shape.tokens {
        for d in 0..shape.dim {
            let total: f64 = (0..shape.streams)
                .map(|s| t.alpha_post[s] * d_out[hc_idx(shape, tok, s, d)])
                .sum();
            grad.push(total);
        }
    }
    grad
}

// ---------------------------------------------------------------------------
// Gated DeltaNet single-step recurrence
// ---------------------------------------------------------------------------

/// Per-head dimensions of a Gated DeltaNet step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnShape {
    /// Key dimension `d_k`.
    pub d_k: usize,
    /// Value dimension `d_v`.
    pub d_v: usize,
}

/// Inputs to one Gated DeltaNet step. `s_prev` is row-major `[d_k, d_v]`.
#[derive(Debug, Clone, Copy)]
pub struct GdnStepInputs<'a> {
    /// Previous state `[d_k, d_v]`.
    pub s_prev: &'a [f64],
    /// Query `[d_k]`.
    pub q: &'a [f64],
    /// Key `[d_k]`.
    pub k: &'a [f64],
    /// Value `[d_v]`.
    pub v: &'a [f64],
    /// Log-decay; `decay = exp(g)`. Must be finite and `<= 0`.
    pub g: f64,
    /// Write strength. Must be finite and in `[0, 2]`.
    pub beta: f64,
}

/// Forward outputs of one Gated DeltaNet step.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnStepOutput {
    /// Readout `[d_v]`.
    pub y: Vec<f64>,
    /// Next state `[d_k, d_v]`.
    pub s_next: Vec<f64>,
}

/// Gradients of one Gated DeltaNet step.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnStepGrads {
    /// Gradient with respect to `q`.
    pub dq: Vec<f64>,
    /// Gradient with respect to `k`.
    pub dk: Vec<f64>,
    /// Gradient with respect to `v`.
    pub dv: Vec<f64>,
    /// Gradient with respect to `g`.
    pub dg: f64,
    /// Gradient with respect to `beta`.
    pub dbeta: f64,
    /// Gradient with respect to `s_prev`.
    pub ds_prev: Vec<f64>,
}

fn validate_gdn(shape: GdnShape, x: &GdnStepInputs<'_>) -> Result<(), Qwen4LoraError> {
    require_nonzero(shape.d_k, "d_k")?;
    require_nonzero(shape.d_v, "d_v")?;
    require_len(
        x.s_prev.len(),
        checked_mul_usize(shape.d_k, shape.d_v)?,
        "gdn s_prev",
    )?;
    require_len(x.q.len(), shape.d_k, "gdn q")?;
    require_len(x.k.len(), shape.d_k, "gdn k")?;
    require_len(x.v.len(), shape.d_v, "gdn v")?;
    require_finite(x.s_prev, "gdn s_prev")?;
    require_finite(x.q, "gdn q")?;
    require_finite(x.k, "gdn k")?;
    require_finite(x.v, "gdn v")?;
    if !x.g.is_finite() {
        return Err(Qwen4LoraError::NonFinite("gdn g"));
    }
    if x.g > 0.0 {
        return Err(invalid("gdn g must be <= 0"));
    }
    if !x.beta.is_finite() {
        return Err(Qwen4LoraError::NonFinite("gdn beta"));
    }
    if !(0.0..=2.0).contains(&x.beta) {
        return Err(invalid("gdn beta must be in [0, 2]"));
    }
    Ok(())
}

/// Intermediates shared by the forward and backward passes.
struct GdnCore {
    decay: f64,
    s_decayed: Vec<f64>,
    delta: Vec<f64>,
    s_next: Vec<f64>,
    y: Vec<f64>,
}

fn gdn_core(shape: GdnShape, x: &GdnStepInputs<'_>) -> GdnCore {
    let (dim_k, dim_v) = (shape.d_k, shape.d_v);
    let decay = x.g.exp();
    // Gated DeltaNet decays state before the delta read:
    // s_decayed = decay * s_prev; pred = s_decayed^T k; delta = v - pred;
    // s_next = s_decayed + beta * k * delta^T = decay * s_prev * (I - beta k k^T) + beta k v^T.
    let s_decayed: Vec<f64> = x.s_prev.iter().map(|&s| decay * s).collect();
    let pred: Vec<f64> = (0..dim_v)
        .map(|j| {
            (0..dim_k)
                .map(|i| s_decayed[i * dim_v + j] * x.k[i])
                .sum::<f64>()
        })
        .collect();
    let delta: Vec<f64> = (0..dim_v).map(|j| x.v[j] - pred[j]).collect();
    let s_next: Vec<f64> = (0..dim_k * dim_v)
        .map(|idx| {
            let (i, j) = (idx / dim_v, idx % dim_v);
            s_decayed[idx] + x.beta * x.k[i] * delta[j]
        })
        .collect();
    // y[j] = sum_i s_next[i, j] * q[i]
    let y: Vec<f64> = (0..dim_v)
        .map(|j| {
            (0..dim_k)
                .map(|i| s_next[i * dim_v + j] * x.q[i])
                .sum::<f64>()
        })
        .collect();
    GdnCore {
        decay,
        s_decayed,
        delta,
        s_next,
        y,
    }
}

/// Forward pass of one Gated DeltaNet step.
///
/// # Errors
///
/// Returns `InvalidConfig` for zero dimensions, `g > 0`, or `beta` outside
/// `[0, 2]`; `ShapeMismatch` for wrong lengths; `NonFinite` for NaN or infinite inputs.
pub fn gdn_step_forward(
    shape: GdnShape,
    x: GdnStepInputs,
) -> Result<GdnStepOutput, Qwen4LoraError> {
    validate_gdn(shape, &x)?;
    let core = gdn_core(shape, &x);
    Ok(GdnStepOutput {
        y: core.y,
        s_next: core.s_next,
    })
}

/// Backward pass of one Gated DeltaNet step, given `dy` (`[d_v]`) and
/// `ds_next` (`[d_k, d_v]`).
///
/// # Errors
///
/// Same refusals as [`gdn_step_forward`], plus `ShapeMismatch` and
/// `NonFinite` for the incoming gradients.
pub fn gdn_step_backward(
    shape: GdnShape,
    x: GdnStepInputs,
    dy: &[f64],
    ds_next: &[f64],
) -> Result<GdnStepGrads, Qwen4LoraError> {
    validate_gdn(shape, &x)?;
    require_len(dy.len(), shape.d_v, "gdn dy")?;
    require_len(
        ds_next.len(),
        checked_mul_usize(shape.d_k, shape.d_v)?,
        "gdn ds_next",
    )?;
    require_finite(dy, "gdn dy")?;
    require_finite(ds_next, "gdn ds_next")?;
    let core = gdn_core(shape, &x);
    Ok(gdn_grads(shape, &x, dy, ds_next, &core))
}

/// Exact gradients of `L = dot(y, dy) + dot(s_next, ds_next)`.
///
/// `g_tot[i, j] = ds_next[i, j] + q[i] * dy[j]` is the total gradient with
/// respect to `s_next`. `dd[j] = beta * sum_i g_tot[i, j] * k[i]` is the
/// gradient with respect to `delta[j]`. Because `pred` reads `s_decayed = decay * s_prev`,
/// `ds_decayed[i, j] = g_tot[i, j] - dd[j] * k[i]`, whence `ds_prev = decay * ds_decayed`
/// and `dg = decay * sum_{i,j} ds_decayed[i, j] * s_prev[i, j]`.
fn gdn_grads(
    shape: GdnShape,
    x: &GdnStepInputs<'_>,
    dy: &[f64],
    ds_next: &[f64],
    core: &GdnCore,
) -> GdnStepGrads {
    let (dim_k, dim_v) = (shape.d_k, shape.d_v);
    let g_tot: Vec<f64> = (0..dim_k * dim_v)
        .map(|idx| ds_next[idx] + x.q[idx / dim_v] * dy[idx % dim_v])
        .collect();
    let dq: Vec<f64> = (0..dim_k)
        .map(|i| dot(dy, row(&core.s_next, i, dim_v)))
        .collect();
    let dd: Vec<f64> = (0..dim_v)
        .map(|j| {
            x.beta
                * (0..dim_k)
                    .map(|i| g_tot[i * dim_v + j] * x.k[i])
                    .sum::<f64>()
        })
        .collect();
    let ds_decayed: Vec<f64> = (0..dim_k * dim_v)
        .map(|idx| g_tot[idx] - dd[idx % dim_v] * x.k[idx / dim_v])
        .collect();
    let dg: f64 = core.decay
        * ds_decayed
            .iter()
            .zip(x.s_prev.iter())
            .map(|(g, s)| g * s)
            .sum::<f64>();
    let dbeta: f64 = (0..dim_k * dim_v)
        .map(|idx| g_tot[idx] * x.k[idx / dim_v] * core.delta[idx % dim_v])
        .sum();
    let dk: Vec<f64> = (0..dim_k)
        .map(|i| {
            let from_s: f64 = (0..dim_v)
                .map(|j| g_tot[i * dim_v + j] * x.beta * core.delta[j])
                .sum();
            let from_pred: f64 = (0..dim_v)
                .map(|j| dd[j] * core.s_decayed[i * dim_v + j])
                .sum();
            from_s - from_pred
        })
        .collect();
    let ds_prev: Vec<f64> = ds_decayed.iter().map(|&g| core.decay * g).collect();
    GdnStepGrads {
        dq,
        dk,
        dv: dd,
        dg,
        dbeta,
        ds_prev,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const FD_EPS: f64 = 1e-5;
    const FD_TOL: f64 = 1e-5;

    fn ramp(n: usize, seed: f64) -> Vec<f64> {
        (0..n)
            .map(|i| ((i as f64) * 0.731 + seed).sin() * 0.8 + 0.05)
            .collect()
    }

    /// Central finite differences of `f` with respect to every element of `base`.
    fn fd_grad(base: &[f64], f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
        (0..base.len())
            .map(|idx| {
                let mut plus = base.to_vec();
                plus[idx] += FD_EPS;
                let mut minus = base.to_vec();
                minus[idx] -= FD_EPS;
                (f(&plus) - f(&minus)) / (2.0 * FD_EPS)
            })
            .collect()
    }

    /// Max mixed relative/absolute error, denominator floored at 1.0.
    fn max_rel_err(analytic: &[f64], numeric: &[f64]) -> f64 {
        assert_eq!(analytic.len(), numeric.len(), "gradient length");
        analytic
            .iter()
            .zip(numeric)
            .map(|(a, n)| (a - n).abs() / a.abs().max(n.abs()).max(1.0))
            .fold(0.0, f64::max)
    }

    fn assert_grad_close(name: &str, analytic: &[f64], numeric: &[f64]) {
        let err = max_rel_err(analytic, numeric);
        assert!(err <= FD_TOL, "{name}: max_rel_err {err:e} > {FD_TOL:e}");
    }

    fn lora_shape() -> LoraLinearShape {
        LoraLinearShape {
            batch: 3,
            in_dim: 5,
            out_dim: 4,
            rank: 2,
            alpha: 1.5,
        }
    }

    #[test]
    fn lora_forward_matches_definition() {
        let shape = LoraLinearShape {
            batch: 1,
            in_dim: 2,
            out_dim: 2,
            rank: 1,
            alpha: 2.0,
        };
        let x = [1.0, 2.0];
        let w = [1.0, 0.0, 0.0, 1.0];
        let a = [3.0, 4.0];
        let b = [1.0, -1.0];
        let t = LoraLinearTensors {
            x: &x,
            w: &w,
            a: &a,
            b: &b,
        };
        // x A^T = 11, scale = 2, so y = x + 2 * 11 * b.
        let y = lora_linear_forward(shape, t).expect("forward");
        assert!((y[0] - (1.0 + 22.0)).abs() < 1e-12);
        assert!((y[1] - (2.0 - 22.0)).abs() < 1e-12);
    }

    #[test]
    fn lora_linear_backward_matches_finite_difference() {
        let shape = lora_shape();
        let x = ramp(15, 0.1);
        let w = ramp(20, 0.7);
        let a = ramp(10, 1.3);
        let b = ramp(8, 2.1);
        let dy = ramp(12, 2.9);
        let t = LoraLinearTensors {
            x: &x,
            w: &w,
            a: &a,
            b: &b,
        };
        let grads = lora_linear_backward(shape, t, &dy).expect("backward");
        let loss = |xv: &[f64], av: &[f64], bv: &[f64]| {
            let tt = LoraLinearTensors {
                x: xv,
                w: &w,
                a: av,
                b: bv,
            };
            dot(&lora_linear_forward(shape, tt).expect("forward"), &dy)
        };
        assert_grad_close("dx", &grads.dx, &fd_grad(&x, |v| loss(v, &a, &b)));
        assert_grad_close("da", &grads.da, &fd_grad(&a, |v| loss(&x, v, &b)));
        assert_grad_close("db", &grads.db, &fd_grad(&b, |v| loss(&x, &a, v)));
    }

    fn hc_shape() -> HcShape {
        HcShape {
            tokens: 2,
            streams: 4,
            dim: 3,
        }
    }

    /// Verifies the STATIC-MIX HC block only (fixed `mix`, `alpha_pre`,
    /// `alpha_post`). It does NOT cover the deployed HC, which mixes
    /// input-dependently; real-HC parity is tracked under #8467.
    #[test]
    fn hc_static_mix_residual_backward_matches_finite_difference() {
        let shape = hc_shape();
        let streams = ramp(24, 0.2);
        let branch = ramp(6, 0.9);
        let pre = ramp(4, 1.1);
        let post = ramp(4, 1.7);
        let mix = ramp(16, 2.3);
        let d_h_in = ramp(6, 2.6);
        let d_out = ramp(24, 3.0);
        let t = HcTensors {
            streams: &streams,
            branch_out: &branch,
            alpha_pre: &pre,
            alpha_post: &post,
            mix: &mix,
        };
        let grads = hc_residual_backward(shape, t, &d_h_in, &d_out).expect("backward");
        let loss = |st: &[f64], pr: &[f64], po: &[f64], mx: &[f64], br: &[f64]| {
            let tt = HcTensors {
                streams: st,
                branch_out: br,
                alpha_pre: pr,
                alpha_post: po,
                mix: mx,
            };
            let f = hc_residual_forward(shape, tt).expect("forward");
            dot(&f.h_in, &d_h_in) + dot(&f.out, &d_out)
        };
        assert_grad_close(
            "d_streams",
            &grads.d_streams,
            &fd_grad(&streams, |v| loss(v, &pre, &post, &mix, &branch)),
        );
        assert_grad_close(
            "d_alpha_pre",
            &grads.d_alpha_pre,
            &fd_grad(&pre, |v| loss(&streams, v, &post, &mix, &branch)),
        );
        assert_grad_close(
            "d_alpha_post",
            &grads.d_alpha_post,
            &fd_grad(&post, |v| loss(&streams, &pre, v, &mix, &branch)),
        );
        assert_grad_close(
            "d_mix",
            &grads.d_mix,
            &fd_grad(&mix, |v| loss(&streams, &pre, &post, v, &branch)),
        );
        assert_grad_close(
            "d_branch_out",
            &grads.d_branch_out,
            &fd_grad(&branch, |v| loss(&streams, &pre, &post, &mix, v)),
        );
    }

    /// Verifies the STATIC GDN recurrence only (`gdn_step_forward` without the
    /// deployed q scaling or l2 norm). It does NOT cover the deployed GDN
    /// forward; real-GDN parity is tracked under #8467.
    #[test]
    fn gdn_static_step_backward_matches_finite_difference() {
        let shape = GdnShape { d_k: 3, d_v: 2 };
        let s_prev = ramp(6, 0.4);
        let q = ramp(3, 0.8);
        let k = ramp(3, 1.2);
        let val = ramp(2, 1.6);
        let (g, beta) = (-0.3, 0.7);
        let dy = ramp(2, 2.0);
        let ds_next = ramp(6, 2.4);
        let inputs = GdnStepInputs {
            s_prev: &s_prev,
            q: &q,
            k: &k,
            v: &val,
            g,
            beta,
        };
        let grads = gdn_step_backward(shape, inputs, &dy, &ds_next).expect("backward");
        let loss = |sp: &[f64], qv: &[f64], kv: &[f64], vv: &[f64], gv: f64, bv: f64| {
            let inp = GdnStepInputs {
                s_prev: sp,
                q: qv,
                k: kv,
                v: vv,
                g: gv,
                beta: bv,
            };
            let out = gdn_step_forward(shape, inp).expect("forward");
            dot(&out.y, &dy) + dot(&out.s_next, &ds_next)
        };
        assert_grad_close(
            "dq",
            &grads.dq,
            &fd_grad(&q, |v| loss(&s_prev, v, &k, &val, g, beta)),
        );
        assert_grad_close(
            "dk",
            &grads.dk,
            &fd_grad(&k, |v| loss(&s_prev, &q, v, &val, g, beta)),
        );
        assert_grad_close(
            "dv",
            &grads.dv,
            &fd_grad(&val, |v| loss(&s_prev, &q, &k, v, g, beta)),
        );
        assert_grad_close(
            "dg",
            &[grads.dg],
            &fd_grad(&[g], |v| loss(&s_prev, &q, &k, &val, v[0], beta)),
        );
        assert_grad_close(
            "dbeta",
            &[grads.dbeta],
            &fd_grad(&[beta], |v| loss(&s_prev, &q, &k, &val, g, v[0])),
        );
        assert_grad_close(
            "ds_prev",
            &grads.ds_prev,
            &fd_grad(&s_prev, |v| loss(v, &q, &k, &val, g, beta)),
        );
    }

    fn default_cfg(grad_checkpointing: bool) -> Qwen4LoraConfig {
        Qwen4LoraConfig::qwen4_35b_a3b(16, 4096, 1, grad_checkpointing).expect("config")
    }

    #[test]
    fn qwen4_default_plan_not_refuted_by_counted_terms() {
        let cfg = default_cfg(true);
        let budget = plan_qwen4_lora_budget_lower_bound(&cfg).expect("not refuted");
        assert!(budget.total_bytes <= GB10_CEILING_BYTES);
        assert_eq!(budget.frozen_base_bytes, 22_000_000_000);
        // 40 layers * 4 targets * rank 16 * (2048 + 2048)
        assert_eq!(budget.adapter_params, 10_485_760);
        assert_eq!(budget.adapter_bytes, 41_943_040);
        assert_eq!(budget.optimizer_bytes, 3 * 41_943_040);
    }

    #[test]
    fn oversized_uncheckpointed_batch_exceeds_budget() {
        let cfg = Qwen4LoraConfig::qwen4_35b_a3b(16, 4096, 16, false).expect("config");
        match plan_qwen4_lora_budget_lower_bound(&cfg) {
            Err(Qwen4LoraError::MemoryBudgetExceeded {
                required_bytes,
                ceiling_bytes,
            }) => {
                assert!(required_bytes > ceiling_bytes);
                assert_eq!(ceiling_bytes, GB10_CEILING_BYTES);
            }
            other => panic!("expected MemoryBudgetExceeded, got {other:?}"),
        }
    }

    #[test]
    fn logits_and_experts_refuse_8192x4_on_gb10() {
        // Logits alone are seq * batch * 248320 * 4 bytes (about 30 GiB at 8192x4).
        let cfg = Qwen4LoraConfig::qwen4_35b_a3b(16, 8192, 4, true).expect("config");
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::MemoryBudgetExceeded { .. })
        ));
    }

    #[test]
    fn logits_bytes_are_counted_in_budget() {
        let budget = plan_qwen4_lora_budget_lower_bound(&default_cfg(true)).expect("not refuted");
        // 4096 tokens * 248320 vocab * 4 bytes
        assert_eq!(budget.logits_bytes, 4096 * 248_320 * 4);
    }

    #[test]
    fn lowered_ceiling_exceeds_budget() {
        let mut cfg = default_cfg(true);
        cfg.ceiling_bytes = GIB;
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::MemoryBudgetExceeded { .. })
        ));
    }

    #[test]
    fn hc_forward_matches_hand_computed_values() {
        let shape = HcShape {
            tokens: 1,
            streams: 2,
            dim: 2,
        };
        // stream 0 = [1, 2], stream 1 = [3, 4]
        let streams = [1.0, 2.0, 3.0, 4.0];
        let branch_out = [5.0, 6.0];
        let alpha_pre = [0.25, 0.75];
        let alpha_post = [1.0, -0.5];
        // mix = [[0.5, 0.5], [1.0, 0.0]]
        let mix = [0.5, 0.5, 1.0, 0.0];
        let t = HcTensors {
            streams: &streams,
            branch_out: &branch_out,
            alpha_pre: &alpha_pre,
            alpha_post: &alpha_post,
            mix: &mix,
        };
        let f = hc_residual_forward(shape, t).expect("forward");
        // h_in = 0.25*[1,2] + 0.75*[3,4] = [2.5, 3.5]
        assert!((f.h_in[0] - 2.5).abs() < 1e-12);
        assert!((f.h_in[1] - 3.5).abs() < 1e-12);
        // out[0] = 0.5*[1,2] + 0.5*[3,4] + 1.0*[5,6] = [7.0, 9.0]
        // out[1] = 1.0*[1,2] + 0.0*[3,4] - 0.5*[5,6] = [-1.5, -1.0]
        let expected_out = [7.0, 9.0, -1.5, -1.0];
        for (got, exp) in f.out.iter().zip(expected_out) {
            assert!((got - exp).abs() < 1e-12, "got {got}, expected {exp}");
        }
    }

    #[test]
    fn gdn_forward_matches_hand_computed_decayed_state_rule() {
        // Exact non-zero decay (g = -ln(2) => decay = 0.5) proves the delta read
        // uses decayed state: S_next = alpha*S_prev*(I - beta*k*k^T) + beta*k*v^T.
        let shape = GdnShape { d_k: 2, d_v: 2 };
        let s_prev = [2.0, 4.0, 6.0, 8.0];
        let k = [1.0, 0.5];
        let v = [3.0, 5.0];
        let q = [0.5, 1.0];
        let g = -2.0_f64.ln();
        let beta = 0.5;
        let out = gdn_step_forward(
            shape,
            GdnStepInputs {
                s_prev: &s_prev,
                q: &q,
                k: &k,
                v: &v,
                g,
                beta,
            },
        )
        .expect("forward");
        // s_decayed = [[1, 2], [3, 4]]
        // pred = s_decayed^T k = [1*1 + 3*0.5, 2*1 + 4*0.5] = [2.5, 4.0]
        // delta = v - pred = [0.5, 1.0]
        // s_next = s_decayed + 0.5 * k * delta^T = [[1.25, 2.5], [3.125, 4.25]]
        // y = s_next^T q = [0.5*1.25 + 1.0*3.125, 0.5*2.5 + 1.0*4.25] = [3.75, 5.5]
        let expected_s = [1.25, 2.5, 3.125, 4.25];
        for (got, exp) in out.s_next.iter().zip(expected_s) {
            assert!(
                (got - exp).abs() < 1e-12,
                "s_next got {got}, expected {exp}"
            );
        }
        assert!((out.y[0] - 3.75).abs() < 1e-12);
        assert!((out.y[1] - 5.5).abs() < 1e-12);
    }

    #[test]
    fn ceil_sqrt_and_layer_units_match_exact_segment_formula() {
        assert_eq!(ceil_sqrt(1).expect("1"), 1);
        assert_eq!(ceil_sqrt(16).expect("16"), 4);
        assert_eq!(ceil_sqrt(17).expect("17"), 5);
        assert_eq!(ceil_sqrt(40).expect("40"), 7);

        let mut cfg = default_cfg(true);
        // L = 40: segments = ceil(sqrt(40)) = 7, segment_len = ceil(40 / 7) = 6 => 13 units.
        assert_eq!(layer_units(&cfg).expect("L=40"), 13);
        cfg.num_layers = 16;
        // Perfect square L = 16: segments = 4, segment_len = 4 => 8 units.
        assert_eq!(layer_units(&cfg).expect("L=16"), 8);
        cfg.num_layers = 1;
        // L = 1: segments = 1, segment_len = 1 => 2 units.
        assert_eq!(layer_units(&cfg).expect("L=1"), 2);
        cfg.grad_checkpointing = false;
        assert_eq!(layer_units(&cfg).expect("L=1 unckpt"), 1);
    }

    #[test]
    fn checkpointing_matches_exact_layer_unit_ratio() {
        let ckpt = plan_qwen4_lora_budget_lower_bound(&default_cfg(true)).expect("ckpt");
        let full = plan_qwen4_lora_budget_lower_bound(&default_cfg(false)).expect("full");
        // Exact per-token-layer width: (4 + 1 + 8) * 2048 + 256 + 8 * 512 * 3
        // = 39_168 f32 = 156_672 B (includes the 3 saved expert intermediates).
        // 4096 tokens * 156_672 B = 641_728_512 B per layer unit.
        let one_layer_bytes = 4096_u64 * ((4 + 1 + 8) * 2048 + 256 + 8 * 512 * 3) * 4;
        assert_eq!(ckpt.activation_bytes, 13 * one_layer_bytes);
        assert_eq!(full.activation_bytes, 40 * one_layer_bytes);
        assert_eq!(ckpt.adapter_bytes, full.adapter_bytes);
    }

    #[test]
    fn budget_refuses_all_invalid_config_branches() {
        let mut cfg = default_cfg(true);
        cfg.hidden_dim = 0;
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::InvalidConfig("hidden_dim"))
        ));
        let mut cfg = default_cfg(true);
        cfg.hc_streams = 0;
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::InvalidConfig("hc_streams"))
        ));
        let mut cfg = default_cfg(true);
        cfg.num_experts = 0;
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::InvalidConfig("num_experts"))
        ));
        let mut cfg = default_cfg(true);
        cfg.top_k = 0;
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::InvalidConfig("top_k"))
        ));
        let mut cfg = default_cfg(true);
        cfg.top_k = cfg.num_experts + 1;
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::InvalidConfig("top_k exceeds num_experts"))
        ));
        let mut cfg = default_cfg(true);
        cfg.adapter_targets_per_layer.clear();
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::InvalidConfig("adapter_targets_per_layer"))
        ));
        let mut cfg = default_cfg(true);
        cfg.adapter_targets_per_layer[0].in_dim = 0;
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::InvalidConfig("adapter in_dim"))
        ));
        let mut cfg = default_cfg(true);
        cfg.adapter_targets_per_layer[0].out_dim = 0;
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::InvalidConfig("adapter out_dim"))
        ));
    }

    #[test]
    fn backward_and_zero_dim_refusals_cover_all_kernels() {
        // LoRA: non-finite alpha and non-finite dy
        let mut lshape = lora_shape();
        let x = ramp(15, 0.1);
        let w = ramp(20, 0.7);
        let a = ramp(10, 1.3);
        let b = ramp(8, 2.1);
        let dy = ramp(12, 2.9);
        let lt = LoraLinearTensors {
            x: &x,
            w: &w,
            a: &a,
            b: &b,
        };
        lshape.alpha = f64::NAN;
        assert!(matches!(
            lora_linear_forward(lshape, lt),
            Err(Qwen4LoraError::NonFinite("alpha"))
        ));
        lshape.alpha = 1.5;
        let mut nan_dy = dy.clone();
        nan_dy[0] = f64::NEG_INFINITY;
        assert!(matches!(
            lora_linear_backward(lshape, lt, &nan_dy),
            Err(Qwen4LoraError::NonFinite("lora dy"))
        ));

        // HC: zero dim + backward d_h_in/d_out refusals
        let mut hshape = hc_shape();
        let streams = ramp(24, 0.2);
        let branch = ramp(6, 0.9);
        let pre = ramp(4, 1.1);
        let post = ramp(4, 1.7);
        let mix = ramp(16, 2.3);
        let d_h_in = ramp(6, 2.6);
        let d_out = ramp(24, 3.0);
        let ht = HcTensors {
            streams: &streams,
            branch_out: &branch,
            alpha_pre: &pre,
            alpha_post: &post,
            mix: &mix,
        };
        hshape.dim = 0;
        assert!(matches!(
            hc_residual_forward(hshape, ht),
            Err(Qwen4LoraError::InvalidConfig("dim"))
        ));
        hshape.dim = 3;
        assert!(matches!(
            hc_residual_backward(hshape, ht, &d_h_in[..5], &d_out),
            Err(Qwen4LoraError::ShapeMismatch("hc d_h_in"))
        ));
        assert!(matches!(
            hc_residual_backward(hshape, ht, &d_h_in, &d_out[..23]),
            Err(Qwen4LoraError::ShapeMismatch("hc d_out"))
        ));
        let mut nan_dh = d_h_in.clone();
        nan_dh[0] = f64::NAN;
        assert!(matches!(
            hc_residual_backward(hshape, ht, &nan_dh, &d_out),
            Err(Qwen4LoraError::NonFinite("hc d_h_in"))
        ));

        // GDN: zero d_k/d_v, negative beta, NaN g, shape mismatch, backward dy/ds_next refusals
        let gshape = GdnShape { d_k: 2, d_v: 2 };
        let s = [0.1, 0.2, 0.3, 0.4];
        let q = [0.5, 0.6];
        let k = [0.7, 0.8];
        let v = [0.9, 1.0];
        let gdy = [0.2, -0.3];
        let gds = [0.1, 0.2, 0.3, 0.4];
        let base = GdnStepInputs {
            s_prev: &s,
            q: &q,
            k: &k,
            v: &v,
            g: -0.1,
            beta: 1.0,
        };
        assert!(matches!(
            gdn_step_forward(GdnShape { d_k: 0, d_v: 2 }, base),
            Err(Qwen4LoraError::InvalidConfig("d_k"))
        ));
        assert!(matches!(
            gdn_step_forward(
                gshape,
                GdnStepInputs {
                    beta: -0.01,
                    ..base
                }
            ),
            Err(Qwen4LoraError::InvalidConfig(_))
        ));
        assert!(matches!(
            gdn_step_forward(
                gshape,
                GdnStepInputs {
                    g: f64::NAN,
                    ..base
                }
            ),
            Err(Qwen4LoraError::NonFinite("gdn g"))
        ));
        assert!(matches!(
            gdn_step_forward(
                gshape,
                GdnStepInputs {
                    s_prev: &s[..3],
                    ..base
                }
            ),
            Err(Qwen4LoraError::ShapeMismatch("gdn s_prev"))
        ));
        assert!(matches!(
            gdn_step_backward(gshape, base, &gdy[..1], &gds),
            Err(Qwen4LoraError::ShapeMismatch("gdn dy"))
        ));
        assert!(matches!(
            gdn_step_backward(gshape, base, &gdy, &gds[..3]),
            Err(Qwen4LoraError::ShapeMismatch("gdn ds_next"))
        ));
        let nan_gds = [0.1, f64::NAN, 0.3, 0.4];
        assert!(matches!(
            gdn_step_backward(gshape, base, &gdy, &nan_gds),
            Err(Qwen4LoraError::NonFinite("gdn ds_next"))
        ));
    }

    #[test]
    fn zero_rank_or_dims_are_refused() {
        assert!(matches!(
            Qwen4LoraConfig::qwen4_35b_a3b(0, 1, 1, true),
            Err(Qwen4LoraError::InvalidConfig(_))
        ));
        assert!(matches!(
            Qwen4LoraConfig::qwen4_35b_a3b(1, 0, 1, true),
            Err(Qwen4LoraError::InvalidConfig(_))
        ));
        assert!(matches!(
            Qwen4LoraConfig::qwen4_35b_a3b(1, 1, 0, true),
            Err(Qwen4LoraError::InvalidConfig(_))
        ));
        let mut cfg = default_cfg(true);
        cfg.num_layers = 0;
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::InvalidConfig(_))
        ));
    }

    #[test]
    fn budget_arithmetic_overflow_is_refused() {
        let cfg = Qwen4LoraConfig::qwen4_35b_a3b(usize::MAX, 1, 1, true).expect("config");
        assert!(matches!(
            plan_qwen4_lora_budget_lower_bound(&cfg),
            Err(Qwen4LoraError::InvalidConfig(_))
        ));
    }

    #[test]
    fn lora_refuses_zero_rank_shape_mismatch_and_nonfinite() {
        let mut shape = lora_shape();
        let x = ramp(15, 0.1);
        let w = ramp(20, 0.7);
        let a = ramp(10, 1.3);
        let b = ramp(8, 2.1);
        let t = LoraLinearTensors {
            x: &x,
            w: &w,
            a: &a,
            b: &b,
        };
        shape.rank = 0;
        assert!(matches!(
            lora_linear_forward(shape, t),
            Err(Qwen4LoraError::InvalidConfig(_))
        ));
        shape.rank = 2;
        let short = &x[..14];
        let bad_len = LoraLinearTensors { x: short, ..t };
        assert!(matches!(
            lora_linear_forward(shape, bad_len),
            Err(Qwen4LoraError::ShapeMismatch(_))
        ));
        let mut nan_x = x.clone();
        nan_x[0] = f64::NAN;
        let nan_t = LoraLinearTensors { x: &nan_x, ..t };
        assert!(matches!(
            lora_linear_forward(shape, nan_t),
            Err(Qwen4LoraError::NonFinite(_))
        ));
        let dy = ramp(12, 2.9);
        assert!(matches!(
            lora_linear_backward(shape, t, &dy[..11]),
            Err(Qwen4LoraError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn hc_refuses_shape_mismatch_and_nonfinite() {
        let shape = hc_shape();
        let streams = ramp(24, 0.2);
        let branch = ramp(6, 0.9);
        let pre = ramp(4, 1.1);
        let post = ramp(4, 1.7);
        let mix = ramp(16, 2.3);
        let t = HcTensors {
            streams: &streams,
            branch_out: &branch,
            alpha_pre: &pre[..3],
            alpha_post: &post,
            mix: &mix,
        };
        assert!(matches!(
            hc_residual_forward(shape, t),
            Err(Qwen4LoraError::ShapeMismatch(_))
        ));
        let mut nan_branch = branch.clone();
        nan_branch[2] = f64::INFINITY;
        let t_nan = HcTensors {
            streams: &streams,
            branch_out: &nan_branch,
            alpha_pre: &pre,
            alpha_post: &post,
            mix: &mix,
        };
        assert!(matches!(
            hc_residual_forward(shape, t_nan),
            Err(Qwen4LoraError::NonFinite(_))
        ));
    }

    #[test]
    fn gdn_refuses_positive_decay_and_bad_beta() {
        let shape = GdnShape { d_k: 2, d_v: 2 };
        let s = [0.1, 0.2, 0.3, 0.4];
        let q = [0.5, 0.6];
        let k = [0.7, 0.8];
        let v = [0.9, 1.0];
        let base = GdnStepInputs {
            s_prev: &s,
            q: &q,
            k: &k,
            v: &v,
            g: -0.1,
            beta: 1.0,
        };
        assert!(gdn_step_forward(shape, base).is_ok());
        let positive_g = GdnStepInputs { g: 0.01, ..base };
        assert!(matches!(
            gdn_step_forward(shape, positive_g),
            Err(Qwen4LoraError::InvalidConfig(_))
        ));
        let big_beta = GdnStepInputs { beta: 2.5, ..base };
        assert!(matches!(
            gdn_step_forward(shape, big_beta),
            Err(Qwen4LoraError::InvalidConfig(_))
        ));
        let nan_beta = GdnStepInputs {
            beta: f64::NAN,
            ..base
        };
        assert!(matches!(
            gdn_step_forward(shape, nan_beta),
            Err(Qwen4LoraError::NonFinite(_))
        ));
    }
}
