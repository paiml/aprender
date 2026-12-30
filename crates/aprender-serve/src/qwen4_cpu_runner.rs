//! QWEN4-001 Q4-1 (#8079): Full trunk quantized CPU forward engine over [`Qwen4SplitReader`].

#[rustfmt::skip]
use crate::{
    gguf::{forward_qwen35::silu, ops::rms_norm, qwen4_split_reader::*, GGUFValue, GGUF_TYPE_BF16, GGUF_TYPE_F16, GGUF_TYPE_F32},
    inference::simd_bf16_to_f32, quantize::dequant::dequantize_f16, qwen4_cpu_model::Qwen4CpuModelConfig,
    qwen4_exp_attn::{ensure_finite, hc_combine, hc_stream_init, sigmoid, AttnCache, HcOut, HcShape, OpResult},
    qwen4_exp_embed::{NgramConfig, PleHashTables}, qwen4_layer_qmat::*, qwen4_p1_state::{GdnJournal, LayerStateKind, Qwen4LiteSnapshot, Qwen4RequestState, Qwen4StateShape, Qwen4StepMarks},
    qwen4_ple_gguf::{decode_ple_conv1d, PleGgufState}, qwen4_qmat::{QExperts, QMat},
    qwen4_qsa_qmat::{qmat_qsa_step, QsaQWeights},
};
use std::path::Path;

type Raw = (String, u32, Vec<u64>, std::sync::Arc<[u8]>);

/// One merged `ffn_*_exps` tensor of a CPU MoE step.
enum ExpertStack {
    /// Small enough for the raw cache: held whole.
    Whole(Raw),
    /// Too large to cache: a token routes to a few of hundreds of experts, so each routed
    /// expert is read on its own, into `buf`.
    OnDemand {
        name: String,
        qtype: u32,
        dims: Vec<u64>,
        buf: Vec<u8>,
    },
}

impl ExpertStack {
    fn qtype(&self) -> u32 {
        match self {
            Self::Whole(raw) => raw.1,
            Self::OnDemand { qtype, .. } => *qtype,
        }
    }

    fn shape(&self) -> OpResult<[usize; 3]> {
        match self {
            Self::Whole(raw) => qe(raw).map(|e| e.shape()),
            Self::OnDemand {
                name, qtype, dims, ..
            } => QExperts::shape_of(name, *qtype, dims),
        }
    }

    /// Expert `id`'s matrix. The caller routes `id` below [`Self::shape`]'s expert count.
    fn expert(&mut self, reader: &Qwen4SplitReader, id: usize) -> OpResult<QMat<'_>> {
        match self {
            Self::Whole(raw) => qe(raw)?.expert(id),
            Self::OnDemand {
                name,
                qtype,
                dims,
                buf,
            } => {
                let expert_dims = &dims[1..];
                let bytes = es(tensor_byte_len(*qtype, expert_dims))?;
                let offset = (id as u64)
                    .checked_mul(bytes)
                    .ok_or_else(|| format!("{name}: expert {id} offset overflow"))?;
                buf.resize(tu(name, bytes)?, 0);
                es(reader.read_tensor_range_into(name, offset, buf))?;
                QMat::new(name, *qtype, expert_dims, buf)
            },
        }
    }
}

/// Rollback snapshot for [`Qwen4CpuRunner::forward_token_with_streams`].
#[derive(Debug)]
pub(crate) enum RunnerSnapshot {
    /// CPU decode: undone with the runner's [`GdnJournal`].
    Full(Box<Qwen4StepMarks>, Option<(NgramConfig, PleGgufState)>),
    Lite(Qwen4LiteSnapshot, Option<(NgramConfig, PleGgufState)>),
}

/// Internal device accelerator seam implemented by `Qwen4GpuRunner` (CUDA) and test doubles.
#[allow(clippy::too_many_arguments)]
#[rustfmt::skip]
pub(crate) trait Qwen4LayerAccel: Send {
    fn step_gdn_state_gpu(&mut self, il: usize, q: &[f32], k: &[f32], v: &[f32], al: &[f32], br: &[f32]) -> OpResult<Vec<f32>>;
    fn step_qsa_gpu(&mut self, il: usize, pos: u32, q: &[f32], k: &[f32], v: &[f32], g: &[f32]) -> OpResult<Vec<f32>>;
    fn step_moe_gpu(&mut self, il: usize, x: &[f32], ids: &[u32], wts: &[f32], sh_h: &[f32], sg: f32) -> OpResult<Vec<f32>>;
    fn lm_head_gpu(&mut self, x: &[f32]) -> OpResult<Vec<f32>>;
    fn matvec_q8_gpu(&mut self, layer: Option<usize>, key: &str, x: &[f32]) -> OpResult<Vec<f32>>;
    fn matvec_q8_multi_gpu(&mut self, il: usize, keys: &[&str], x: &[f32]) -> OpResult<Vec<Vec<f32>>>;
    fn reset_gpu(&mut self) -> OpResult<()>;
    #[cfg(feature = "cuda")]
    fn telemetry(&self) -> Option<&crate::cuda::qwen4_gpu_runner::Qwen4GpuTelemetry> { None }
}
#[cfg(feature = "cuda")]
#[rustfmt::skip]
impl Qwen4LayerAccel for crate::cuda::qwen4_gpu_runner::Qwen4GpuRunner {
    fn step_gdn_state_gpu(&mut self, il: usize, q: &[f32], k: &[f32], v: &[f32], al: &[f32], br: &[f32]) -> OpResult<Vec<f32>> { es(self.step_gdn_state_gpu(il, q, k, v, al, br)) }
    fn step_qsa_gpu(&mut self, il: usize, pos: u32, q: &[f32], k: &[f32], v: &[f32], g: &[f32]) -> OpResult<Vec<f32>> { es(self.step_qsa_gpu(il, pos, q, k, v, g)) }
    fn step_moe_gpu(&mut self, il: usize, x: &[f32], ids: &[u32], wts: &[f32], sh_h: &[f32], sg: f32) -> OpResult<Vec<f32>> { es(self.step_moe_gpu(il, x, ids, wts, sh_h, sg)) }
    fn lm_head_gpu(&mut self, x: &[f32]) -> OpResult<Vec<f32>> { es(self.lm_head_gpu(x)) }
    fn matvec_q8_gpu(&mut self, layer: Option<usize>, key: &str, x: &[f32]) -> OpResult<Vec<f32>> { es(self.matvec_q8_gpu(layer, key, x)) }
    fn matvec_q8_multi_gpu(&mut self, il: usize, keys: &[&str], x: &[f32]) -> OpResult<Vec<Vec<f32>>> { es(self.matvec_q8_multi_gpu(il, keys, x)) }
    fn reset_gpu(&mut self) -> OpResult<()> { es(self.reset()) }
    fn telemetry(&self) -> Option<&crate::cuda::qwen4_gpu_runner::Qwen4GpuTelemetry> { Some(&self.telemetry) }
}

/// Max elements per cached decoded `f32` norm/conv/bias tensor (256 KiB; skips large weights).
const F32_CACHE_MAX_ELEMS: usize = 65_536;

/// Returns `true` when a decoded `f32` tensor fits the small-norm cache budget.
#[must_use]
pub(crate) const fn should_cache_f32_len(len: usize) -> bool {
    len <= F32_CACHE_MAX_ELEMS
}

/// Max byte length per cached raw tensor (`2 MiB`; covers 2 MiB `ffn_gate_inp.weight` routers).
const RAW_CACHE_MAX_BYTES: usize = 2_097_152;
/// Max cached raw tensors per runner.
const RAW_CACHE_MAX_ENTRIES: usize = 512;
/// Hard total byte budget for `raw_cache` (`128 MiB` worst-case footprint).
const RAW_CACHE_MAX_TOTAL_BYTES: usize = 128 * 1024 * 1024;

/// Returns `true` when a raw tensor fits per-tensor, entry-count, and total-byte cache budgets.
#[must_use]
pub(crate) const fn should_cache_raw(
    byte_len: usize,
    current_entries: usize,
    current_bytes: usize,
) -> bool {
    byte_len <= RAW_CACHE_MAX_BYTES
        && current_entries < RAW_CACHE_MAX_ENTRIES
        && current_bytes <= RAW_CACHE_MAX_TOTAL_BYTES.saturating_sub(byte_len)
}

/// Quantized CPU forward runner for `qwen4exp` split-GGUF models.
pub struct Qwen4CpuRunner {
    reader: Qwen4SplitReader,
    cfg: Qwen4CpuModelConfig,
    hc: HcShape,
    state: Qwen4RequestState,
    ple: Option<(NgramConfig, PleGgufState)>,
    /// The GDN state the last CPU step replaced, to take that step back.
    gdn_journal: GdnJournal,
    gpu: Option<Box<dyn Qwen4LayerAccel>>,
    last_gpu_reset_error: Option<String>,
    gpu_ops: u64,
    cpu_fallback_ops: u64,
    first_cpu_fallback: Option<(String, u32)>,
    f32_cache: std::sync::Mutex<std::collections::HashMap<String, Vec<f32>>>,
    raw_cache: std::sync::Mutex<(usize, std::collections::HashMap<String, Raw>)>,
    #[cfg(test)]
    last_step_used_lite_snapshot: bool,
}

/// Returns `true` iff a GPU accelerator is attached, at least one GPU-capable
/// op ran on GPU, and zero GPU-capable dispatch sites (`matvec_gpu_or_cpu`,
/// `matvec_gpu_or_cpu_multi`, `run_ple`, `run_moe`, `logits_with_hc_gpu`) fell
/// back to CPU. Small intentionally CPU-hosted ops (F32 MoE router/shared gate,
/// norms, conv1d) are not counted as fallbacks.
#[must_use]
pub const fn qwen4_gpu_fully_engaged(
    gpu_active: bool,
    gpu_ops: u64,
    cpu_fallback_ops: u64,
) -> bool {
    gpu_active && gpu_ops > 0 && cpu_fallback_ops == 0
}

#[rustfmt::skip]
fn qm(t: &Raw) -> OpResult<QMat<'_>> { QMat::new(&t.0, t.1, &t.2, &t.3) }
#[rustfmt::skip]
fn qe(t: &Raw) -> OpResult<QExperts<'_>> { QExperts::new(&t.0, t.1, &t.2, &t.3) }
#[rustfmt::skip]
fn es<T, E: ToString>(r: Result<T, E>) -> OpResult<T> { r.map_err(|e| e.to_string()) }
#[rustfmt::skip]
fn tu(k: &str, v: u64) -> OpResult<usize> { usize::try_from(v).map_err(|_| format!("{k} overflows usize")) }
#[rustfmt::skip]
fn ti(k: &str, v: u64) -> OpResult<i64> { i64::try_from(v).map_err(|_| format!("{k} overflows i64")) }
#[rustfmt::skip]
fn u64_arr(md: &std::collections::HashMap<String, GGUFValue>, k: &str) -> OpResult<Vec<u64>> {
    match md.get(k) {
        Some(GGUFValue::Array(xs)) => xs.iter().map(|v| es(metadata_u64(k, v))).collect(),
        _ => Err(format!("missing or non-array {k}")),
    }
}
#[rustfmt::skip]
fn init_ple_from_md(md: &std::collections::HashMap<String, GGUFValue>, c: &Qwen4CpuModelConfig, hc: HcShape) -> OpResult<Option<(NgramConfig, PleGgufState)>> {
    let m = &c.meta;
    if m.ple_layers.is_empty() { return Ok(None); }
    let u = |k| es(metadata_u64(k, md.get(k).ok_or_else(|| format!("missing {k}"))?));
    let ngram_size = tu("ple_ngram_size", m.ple_ngram_size)?;
    let ed = tu("ple_embed_dim", m.ple_n_heads.checked_mul(m.ple_head_dim).ok_or("ple embed_dim overflow")?)?;
    let k = tu("ple_conv_kernel", m.ple_conv_kernel)?;
    let mut ng = NgramConfig { vocab_size: m.n_vocab, ngram_size, heads_per_ngram: tu("ple.heads_per_ngram", u("qwen4exp.ple.heads_per_ngram")?)?, ngram_vocab_size_base: 1, seed: 0, eos_token_id: ti("ple.eos_token_id", u("qwen4exp.ple.eos_token_id")?)?, embed_dim: ed, ple_layer_index: 0 };
    if md.contains_key("qwen4exp.ple.layer_multipliers") {
        let (sizes, offsets) = (u64_arr(md, "qwen4exp.ple.head_vocab_sizes")?, u64_arr(md, "qwen4exp.ple.head_offsets")?);
        if sizes.len() != offsets.len() { return Err(format!("qwen4exp.ple.head_vocab_sizes len {} != head_offsets len {}", sizes.len(), offsets.len())); }
        let multipliers = u64_arr(md, "qwen4exp.ple.layer_multipliers")?;
        if multipliers.len() != ngram_size { return Err(format!("qwen4exp.ple.layer_multipliers len {} != {ngram_size}", multipliers.len())); }
        ng.ngram_vocab_size_base = u("qwen4exp.ple.ngram_vocab_size_base").or_else(|_| sizes.first().copied().ok_or_else(|| "missing ple vocab size base".to_string()))?;
        let tables = PleHashTables { multipliers, heads: sizes.into_iter().zip(offsets).collect() };
        Ok(Some((ng.clone(), PleGgufState::new_with_tables(&ng, tables, hc.count, hc.hidden, k, hc.eps)?)))
    } else {
        ng.ngram_vocab_size_base = u("qwen4exp.ple.ngram_vocab_size_base").or_else(|_| {
            u64_arr(md, "qwen4exp.ple.head_vocab_sizes")?.first().copied().ok_or_else(|| "missing ple vocab size base".to_string())
        })?;
        ng.seed = match md.get("qwen4exp.ple.seed") {
            Some(v) => es(metadata_u64("qwen4exp.ple.seed", v))?,
            None => 0,
        };
        Ok(Some((ng.clone(), PleGgufState::new(&ng, hc.count, hc.hidden, k, hc.eps)?)))
    }
}
#[rustfmt::skip]
pub(crate) fn init_ple_with_avail_ram(
    r: &Qwen4SplitReader,
    c: &Qwen4CpuModelConfig,
    hc: HcShape,
    avail_ram_bytes: Option<u64>,
) -> OpResult<Option<(NgramConfig, PleGgufState)>> {
    let mut ple = init_ple_from_md(r.metadata(), c, hc)?;
    if let Some((_, st)) = &mut ple {
        let _ = st.preload_resident_if_fits(r, avail_ram_bytes)?;
    }
    Ok(ple)
}
#[rustfmt::skip]
pub(crate) fn init_ple_from_meminfo_path(
    r: &Qwen4SplitReader,
    c: &Qwen4CpuModelConfig,
    hc: HcShape,
    meminfo_path: &Path,
    mut on_warn: impl FnMut(&str),
) -> OpResult<Option<(NgramConfig, PleGgufState)>> {
    let avail = match crate::qwen4_ple_gguf::host_available_ram_bytes_from(meminfo_path) {
        Ok(bytes) => Some(bytes),
        Err(e) => {
            on_warn(&format!("[apr] PLE resident preload skipped ({}): {e}", meminfo_path.display()));
            None
        }
    };
    init_ple_with_avail_ram(r, c, hc, avail)
}

#[rustfmt::skip]
fn make_shape(c: &Qwen4CpuModelConfig, hc: HcShape, max_ctx: usize) -> OpResult<Qwen4StateShape> {
    let (l, g, m) = (&c.layer, &c.layer.gdn, &c.meta);
    let nl = tu("n_layer", m.n_layer)?;
    let layer_kinds = (0..nl).map(|i| if m.recurrent.get(i) == Some(&true) { LayerStateKind::Gdn } else { LayerStateKind::Qsa }).collect();
    let ple_dim = tu("ple_dim", m.ple_n_heads.checked_mul(m.ple_head_dim).ok_or("ple_dim overflow")?)?;
    Ok(Qwen4StateShape { layer_kinds, max_ctx, gdn_num_v_heads: g.num_v_heads, gdn_key_dim: g.head_k_dim, gdn_val_dim: g.head_v_dim, gdn_conv_dim: 2 * g.num_k_heads * g.head_k_dim + g.num_v_heads * g.head_v_dim, gdn_conv_kernel: g.conv_kernel, qsa_num_kv_heads: l.attn.n_kv, qsa_head_dim: l.attn.head_dim, hc_streams: hc.count, hidden_dim: hc.hidden, ngram_config: None, ple_conv_kernel: tu("ple_conv_kernel", m.ple_conv_kernel)?, ple_conv_dilation: tu("ple_ngram_size", m.ple_ngram_size)?, ple_dim })
}

impl Qwen4CpuRunner {
    /// Opens a split or single-file `qwen4exp` GGUF and initializes cold request state (MVP-1 2048 cap).
    #[rustfmt::skip]
    pub fn open(path: &Path, max_ctx: usize) -> OpResult<Self> {
        Self::open_with_ctx_limit(path, max_ctx, crate::qwen4_p1_state::MVP1_STATE_MAX_CTX)
    }
    /// Opens a split or single-file `qwen4exp` GGUF allowing up to 32,768 context tokens (FUJ-01 / #8079).
    #[rustfmt::skip]
    pub fn open_32k(path: &Path, max_ctx: usize) -> OpResult<Self> {
        Self::open_with_ctx_limit(path, max_ctx, crate::qwen4_p1_state::QWEN4_MAX_CTX_32K)
    }
    /// Opens a split or single-file `qwen4exp` GGUF bounded by `max_allowed_ctx` (`1..=32768`).
    #[rustfmt::skip]
    pub fn open_with_ctx_limit(path: &Path, max_ctx: usize, max_allowed_ctx: usize) -> OpResult<Self> {
        Self::open_with_ctx_limit_and_meminfo(
            path,
            max_ctx,
            max_allowed_ctx,
            Path::new(crate::qwen4_ple_gguf::PROC_MEMINFO_PATH),
            |msg| eprintln!("{msg}"),
        )
    }
    /// Opens a split or single-file `qwen4exp` GGUF using an explicit meminfo path for PLE preloading.
    #[rustfmt::skip]
    pub fn open_with_ctx_limit_and_meminfo(
        path: &Path,
        max_ctx: usize,
        max_allowed_ctx: usize,
        meminfo_path: &Path,
        on_warn: impl FnMut(&str),
    ) -> OpResult<Self> {
        let reader = es(Qwen4SplitReader::open_from_shard(path))?;
        let cfg = Qwen4CpuModelConfig::from_reader_with_ctx_limit(&reader, max_ctx, max_allowed_ctx)?;
        let l = &cfg.layer;
        let hc = HcShape { hidden: l.attn.indexer.hidden, count: l.hc_count, lowrank: l.hc_lowrank, eps: l.attn.indexer.eps };
        let state = es(Qwen4RequestState::new_with_ctx_limit(make_shape(&cfg, hc, max_ctx)?, max_allowed_ctx))?;
        let ple = init_ple_from_meminfo_path(&reader, &cfg, hc, meminfo_path, on_warn)?;
        Ok(Self {
            reader,
            cfg,
            hc,
            state,
            ple,
            gdn_journal: GdnJournal::default(),
            gpu: None,
            last_gpu_reset_error: None,
            gpu_ops: 0,
            cpu_fallback_ops: 0,
            first_cpu_fallback: None,
            f32_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            raw_cache: std::sync::Mutex::new((0, std::collections::HashMap::new())),
            #[cfg(test)]
            last_step_used_lite_snapshot: false,
        })
    }
    /// Returns true when the PLE embedding table was preloaded into RAM.
    #[cfg(test)]
    pub(crate) fn ple_table_is_resident(&self) -> bool {
        self.ple
            .as_ref()
            .is_some_and(|(_, st)| st.has_resident_table())
    }
    /// Opens a split/single `qwen4exp` GGUF with a device-resident CUDA QSA accelerator (#8079).
    #[cfg(feature = "cuda")]
    #[rustfmt::skip]
    pub fn open_32k_cuda(path: &Path, max_ctx: usize, device_ordinal: i32) -> OpResult<Self> {
        let mut runner = Self::open_32k(path, max_ctx)?;
        let budget = runner.cfg.layer.attn.indexer.budget;
        if max_ctx > budget { return Err(format!("Qwen4 CUDA QSA requires max_ctx ({max_ctx}) <= indexer.budget ({budget})")); }
        runner.gpu = Some(Box::new(es(crate::cuda::qwen4_gpu_runner::Qwen4GpuRunner::open(path, max_ctx, device_ordinal, false))?));
        Ok(runner)
    }
    /// Returns live CUDA Qwen4 telemetry when a GPU accelerator is attached.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub fn gpu_telemetry(&self) -> Option<&crate::cuda::qwen4_gpu_runner::Qwen4GpuTelemetry> {
        self.gpu.as_deref().and_then(Qwen4LayerAccel::telemetry)
    }
    /// Returns `(gpu_ops, cpu_fallback_ops)` recorded since open or last reset.
    #[must_use]
    pub fn gpu_op_counts(&self) -> (u64, u64) {
        (self.gpu_ops, self.cpu_fallback_ops)
    }
    /// Returns the first `(tensor_name, gguf_qtype)` that fell back to CPU while GPU was attached.
    #[must_use]
    pub fn first_cpu_fallback(&self) -> Option<(&str, u32)> {
        self.first_cpu_fallback
            .as_ref()
            .map(|(n, q)| (n.as_str(), *q))
    }
    fn note_cpu_fallback(&mut self, name: &str, qtype: u32) {
        self.cpu_fallback_ops += 1;
        if self.first_cpu_fallback.is_none() {
            self.first_cpu_fallback = Some((name.to_string(), qtype));
        }
    }
    /// Returns `true` iff GPU is attached, >=1 GPU-capable op ran on GPU, and
    /// zero GPU-capable dispatch sites fell back to CPU (excludes intentionally
    /// CPU-hosted F32 router/shared-gate, norm, and conv ops).
    #[must_use]
    pub fn gpu_fully_engaged(&self) -> bool {
        let (gpu_ops, cpu_fallback_ops) = self.gpu_op_counts();
        qwen4_gpu_fully_engaged(self.gpu.is_some(), gpu_ops, cpu_fallback_ops)
    }
    /// Returns the validated model configuration.
    #[rustfmt::skip]
    pub fn config(&self) -> &Qwen4CpuModelConfig { &self.cfg }
    /// Returns the underlying split-GGUF tensor reader.
    #[rustfmt::skip]
    pub fn reader(&self) -> &Qwen4SplitReader { &self.reader }
    /// Resets per-request recurrent, KV-cache, and PLE decode state to cold zeros.
    #[rustfmt::skip]
    pub fn reset(&mut self) {
        self.state.reset();
        self.gdn_journal.clear();
        if let Some((_, st)) = &mut self.ple { st.reset(); }
        self.last_gpu_reset_error = None;
        self.gpu_ops = 0;
        self.cpu_fallback_ops = 0;
        self.first_cpu_fallback = None;
        if let Some(g) = &mut self.gpu { if let Err(e) = g.reset_gpu() { eprintln!("[apr] Qwen4 GPU reset failed: {e}"); self.last_gpu_reset_error = Some(e); } }
    }
    /// Resets per-request CPU and CUDA states, returning any CUDA reset error.
    #[rustfmt::skip]
    pub fn reset_checked(&mut self) -> OpResult<()> {
        self.state.reset();
        self.gdn_journal.clear();
        if let Some((_, st)) = &mut self.ple { st.reset(); }
        if let Some(g) = &mut self.gpu { if let Err(e) = g.reset_gpu() { self.last_gpu_reset_error = Some(e.clone()); return Err(e); } }
        self.last_gpu_reset_error = None;
        self.gpu_ops = 0;
        self.cpu_fallback_ops = 0;
        self.first_cpu_fallback = None;
        Ok(())
    }
    #[rustfmt::skip]
    pub(crate) fn hc_shape(&self) -> HcShape { self.hc }
    #[rustfmt::skip]
    pub(crate) fn position(&self) -> usize { self.state.position() }
    #[rustfmt::skip]
    pub(crate) fn snapshot_state(&self) -> (Qwen4RequestState, Option<(NgramConfig, PleGgufState)>) { (self.state.snapshot(), self.ple.clone()) }
    #[rustfmt::skip]
    pub(crate) fn restore_state(&mut self, s: (Qwen4RequestState, Option<(NgramConfig, PleGgufState)>)) -> OpResult<()> { es(self.state.restore(&s.0))?; self.gdn_journal.clear(); self.ple = s.1; Ok(()) }
    #[rustfmt::skip]
    pub(crate) fn snapshot_state_for_step(&self) -> RunnerSnapshot {
        if self.gpu.is_some() { RunnerSnapshot::Lite(self.state.snapshot_lite(), self.ple.clone()) }
        else { RunnerSnapshot::Full(Box::new(self.state.step_marks()), self.ple.clone()) }
    }
    #[rustfmt::skip]
    pub(crate) fn restore_state_for_step(&mut self, s: RunnerSnapshot) -> OpResult<()> {
        match s {
            RunnerSnapshot::Full(marks, ple) => { es(self.state.undo_step(&marks, &mut self.gdn_journal))?; self.ple = ple; #[cfg(test)] { self.last_step_used_lite_snapshot = false; } }
            RunnerSnapshot::Lite(st, ple) => { es(self.state.restore_lite(st))?; self.ple = ple; #[cfg(test)] { self.last_step_used_lite_snapshot = true; } }
        }
        Ok(())
    }
    #[rustfmt::skip]
    pub(crate) fn raw(&self, n: &str) -> OpResult<Raw> {
        if let Some(hit) = self.raw_cache.lock().map_err(|_| "raw cache poisoned".to_string())?.1.get(n) {
            return Ok(hit.clone());
        }
        let loc = self.reader.locate(n).ok_or_else(|| format!("missing tensor {n}"))?;
        let raw: Raw = (n.into(), loc.qtype, loc.dims.clone(), self.read_shared(n, loc.byte_len)?);
        let mut guard = self.raw_cache.lock().map_err(|_| "raw cache poisoned".to_string())?;
        let (total_bytes, map) = &mut *guard;
        if should_cache_raw(raw.3.len(), map.len(), *total_bytes) && map.insert(n.to_string(), raw.clone()).is_none() {
            *total_bytes += raw.3.len();
        }
        Ok(raw)
    }
    /// All `byte_len` bytes of tensor `n`, read straight into the shared buffer: going through
    /// a `Vec` copied every weight matrix a second time.
    fn read_shared(&self, n: &str, byte_len: u64) -> OpResult<std::sync::Arc<[u8]>> {
        let mut bytes: std::sync::Arc<[u8]> = std::iter::repeat_n(0u8, tu(n, byte_len)?).collect();
        let buf = std::sync::Arc::get_mut(&mut bytes).ok_or("raw buffer is already shared")?;
        es(self.reader.read_tensor_range_into(n, 0, buf))?;
        Ok(bytes)
    }
    #[rustfmt::skip]
    pub(crate) fn f32s(&self, n: &str) -> OpResult<Vec<f32>> {
        if let Some(hit) = self.f32_cache.lock().map_err(|_| "f32 cache poisoned".to_string())?.get(n) {
            return Ok(hit.clone());
        }
        let loc = self.reader.locate(n).ok_or_else(|| format!("missing tensor {n}"))?;
        let b = es(self.reader.read_tensor_bytes(n))?;
        let v = match loc.qtype {
            GGUF_TYPE_F32 => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            GGUF_TYPE_F16 => es(dequantize_f16(&b))?,
            GGUF_TYPE_BF16 => simd_bf16_to_f32(&b),
            o => return Err(format!("{n}: unsupported float qtype {o}")),
        };
        ensure_finite(n, &v)?;
        if should_cache_f32_len(v.len()) {
            self.f32_cache.lock().map_err(|_| "f32 cache poisoned".to_string())?.insert(n.to_string(), v.clone());
        }
        Ok(v)
    }
    #[rustfmt::skip]
    fn rl(&self, il: usize, ks: &str) -> OpResult<Vec<Raw>> { ks.split_whitespace().map(|s| self.raw(&format!("blk.{il}.{s}"))).collect() }
    #[rustfmt::skip]
    fn fl(&self, il: usize, ks: &str) -> OpResult<Vec<Vec<f32>>> { ks.split_whitespace().map(|s| self.f32s(&format!("blk.{il}.{s}"))).collect() }
    #[rustfmt::skip]
    fn hc_mix_gpu(&mut self, il: usize, k: &str, x: &[f32]) -> OpResult<HcOut> {
        let norm = self.f32s(&format!("blk.{il}.{k}_norm.weight"))?;
        let (dk, uk, hc) = (format!("{k}_down_inject.weight"), format!("{k}_up.weight"), self.hc);
        let s = std::cell::RefCell::new(self);
        qmat_hc_mix_with(&norm, &hc, x, |_, _, v| s.borrow_mut().matvec_gpu_or_cpu(Some(il), &dk, v), |_, _, v| s.borrow_mut().matvec_gpu_or_cpu(Some(il), &uk, v))
    }
    #[rustfmt::skip]
    fn dim2d(&self, name: &str) -> OpResult<(usize, usize)> {
        let loc = self.reader.locate(name).ok_or_else(|| format!("missing tensor {name}"))?;
        let [r, c] = *loc.dims.as_slice() else { return Err(format!("{name}: expected 2D tensor")); };
        Ok((tu(name, r)?, tu(name, c)?))
    }
    #[rustfmt::skip]
    pub(crate) fn ple_conv1d_cached(&self, il: usize, ch: usize, k: usize) -> OpResult<Vec<f32>> {
        let name = format!("blk.{il}.ple_conv1d.weight");
        let key = format!("{name}:{ch}x{k}");
        if let Some(hit) = self.f32_cache.lock().map_err(|_| "f32 cache poisoned".to_string())?.get(&key) {
            return Ok(hit.clone());
        }
        let cw = decode_ple_conv1d(&self.reader, &name, ch, k)?;
        if should_cache_f32_len(cw.len()) {
            self.f32_cache.lock().map_err(|_| "f32 cache poisoned".to_string())?.insert(key, cw.clone());
        }
        Ok(cw)
    }
    #[rustfmt::skip]
    fn run_ple(&mut self, il: usize, tok: u32, x: &[f32]) -> OpResult<Vec<f32>> {
        let dims = [self.dim2d(&format!("blk.{il}.ple_key.weight"))?, self.dim2d(&format!("blk.{il}.ple_value.weight"))?];
        let ns = self.fl(il, "ple_norm_key.weight ple_norm_query.weight ple_norm_conv.weight")?;
        let (hc, k) = (self.hc, self.cfg.meta.ple_conv_kernel as usize);
        let cw = self.ple_conv1d_cached(il, hc.count * hc.hidden, k)?;
        let mut ple = self.ple.take().ok_or("PLE state uninitialized")?;
        let gpu = std::cell::RefCell::new(self.gpu.take());
        let (g_ops, c_ops) = (std::cell::Cell::new(0u64), std::cell::Cell::new(0u64));
        let first_fb: std::cell::RefCell<Option<(String, u32)>> = std::cell::RefCell::new(None);
        let mv = |key: &str, t: &[f32]| -> OpResult<Vec<f32>> {
            let full = format!("blk.{il}.{key}");
            if gpu.borrow().is_some() && self.reader.locate(&full).is_some_and(|l| crate::qwen4_gpu_plan::supports_dense_gpu_matvec_spec(l.qtype, &l.dims, t.len())) {
                let out = gpu.borrow_mut().as_mut().ok_or("missing gpu")?.matvec_q8_gpu(Some(il), key, t)?;
                g_ops.set(g_ops.get() + 1);
                return Ok(out);
            }
            let raw = self.raw(&full)?;
            let out = qm(&raw)?.matvec(t)?;
            if gpu.borrow().is_some() {
                c_ops.set(c_ops.get() + 1);
                if first_fb.borrow().is_none() { *first_fb.borrow_mut() = Some((full, raw.1)); }
            }
            Ok(out)
        };
        let res = ple.1.step_with(&self.reader, &ple.0, (hc.count, hc.hidden, k), hc.eps, [&ns[0], &ns[1], &ns[2]], &cw, dims, x, &[i64::from(tok)],
            |t| mv("ple_key.weight", t), |t| mv("ple_value.weight", t));
        self.gpu = gpu.into_inner();
        self.ple = Some(ple);
        if res.is_ok() {
            self.gpu_ops += g_ops.get();
            self.cpu_fallback_ops += c_ops.get();
            if self.first_cpu_fallback.is_none() { self.first_cpu_fallback = first_fb.into_inner(); }
        }
        res
    }
    #[rustfmt::skip]
    fn matvec_gpu_or_cpu(&mut self, layer: Option<usize>, key: &str, x: &[f32]) -> OpResult<Vec<f32>> {
        let full = match layer { Some(il) => format!("blk.{il}.{key}"), None => key.to_string() };
        if self.gpu.is_some() && self.reader.locate(&full).is_some_and(|l| crate::qwen4_gpu_plan::supports_dense_gpu_matvec_spec(l.qtype, &l.dims, x.len())) {
            let out = self.gpu.as_mut().ok_or("missing gpu")?.matvec_q8_gpu(layer, key, x)?;
            self.gpu_ops += 1;
            return Ok(out);
        }
        let raw = self.raw(&full)?;
        let out = qm(&raw)?.matvec(x)?;
        if self.gpu.is_some() { self.note_cpu_fallback(&full, raw.1); }
        Ok(out)
    }
    #[rustfmt::skip]
    fn matvec_gpu_or_cpu_multi(&mut self, il: usize, keys: &[&str], x: &[f32]) -> OpResult<Vec<Vec<f32>>> {
        if self.gpu.is_some() && !keys.is_empty() && keys.len() <= 3 && keys.iter().all(|&k| {
            self.reader.locate(&format!("blk.{il}.{k}")).is_some_and(|l| crate::qwen4_gpu_plan::supports_q8_matvec_spec(l.qtype, &l.dims, x.len()))
        }) {
            let out = self.gpu.as_mut().ok_or("missing gpu")?.matvec_q8_multi_gpu(il, keys, x)?;
            self.gpu_ops += keys.len() as u64;
            return Ok(out);
        }
        keys.iter().map(|&k| self.matvec_gpu_or_cpu(Some(il), k, x)).collect()
    }
    #[rustfmt::skip]
    pub(crate) fn run_gdn_with_step(
        &mut self, il: usize, x: &[f32],
        step_fn: impl FnOnce(&mut Self, &[f32], &[f32], &[f32], &[f32], &[f32]) -> OpResult<Vec<f32>>,
    ) -> OpResult<Vec<f32>> {
        let (hkd, n, vr, ck, nv, eps) = { let d = &self.cfg.layer.gdn; (d.head_k_dim, d.num_k_heads * d.head_k_dim, d.num_v_heads * d.head_v_dim, d.conv_kernel, d.num_v_heads, self.cfg.layer.attn.indexer.eps) };
        let rows = 2 * n + vr;
        let f = self.fl(il, "ssm_conv1d.weight ssm_norm.weight")?;
        let mut ps = self.matvec_gpu_or_cpu_multi(il, &["attn_qkv_gate.weight", "ssm_beta_alpha.weight"], x)?;
        let (ba, qkvz) = (ps.pop().ok_or("missing ba")?, ps.pop().ok_or("missing qkvz")?);
        if qkvz.len() != rows + vr || ba.len() != 2 * nv { return Err("GDN projection length mismatch".into()); }
        let ((qkv, z), mut y) = (qkvz.split_at(rows), vec![0.0; rows]);
        let mut next_conv = es(self.state.gdn_mut(il))?.conv_ring.clone();
        crate::gguf::forward_qwen35::causal_conv1d(qkv, &mut next_conv, &f[0], ck, rows, &mut y);
        for v in &mut y { *v = silu(*v); }
        crate::gguf::forward_qwen35::l2_norm_per_head(&mut y[..2 * n], hkd, eps);
        let o = step_fn(self, &y[..n], &y[n..2 * n], &y[2 * n..], &ba[nv..], &ba[..nv])?;
        let out = crate::qwen4_exp_embed::gated_rms_norm(&o, z, &f[1], eps, crate::qwen4_exp_embed::GateAct::Sigmoid);
        let y_out = self.matvec_gpu_or_cpu(Some(il), "ssm_out.weight", &out)?;
        ensure_finite("ssm_out", &y_out)?;
        es(self.state.gdn_mut(il))?.conv_ring.copy_from_slice(&next_conv);
        Ok(y_out)
    }
    #[rustfmt::skip]
    fn run_attn(&mut self, il: usize, x: &[f32]) -> OpResult<Vec<f32>> {
        if self.cfg.meta.recurrent.get(il) == Some(&true) {
            if self.gpu.is_some() {
                return self.run_gdn_with_step(il, x, |s, q, k, v, al, br| s.gpu.as_mut().ok_or("missing gpu")?.step_gdn_state_gpu(il, q, k, v, al, br));
            }
            let (r, f) = (self.rl(il, "attn_qkv_gate.weight ssm_beta_alpha.weight ssm_out.weight")?, self.fl(il, "ssm_dt.bias ssm_a ssm_conv1d.weight ssm_norm.weight")?);
            let w = GdnQWeights { qkv_gate: qm(&r[0])?, beta_alpha: qm(&r[1])?, dt_bias: &f[0], a: &f[1], conv: &f[2], norm: &f[3], out: qm(&r[2])? };
            let (mut conv, mut rec) = self.gdn_journal.take_spare();
            let g = es(self.state.gdn_mut(il))?;
            let out = qmat_gdn_next(&self.cfg.layer, &w, &g.conv_ring, &g.recurrent, (&mut conv, &mut rec), x)?;
            self.gdn_journal.replace(il, g, conv, rec);
            Ok(out)
        } else {
            if self.gpu.is_some() {
                let (d, pos) = (self.cfg.layer.attn.head_dim, u32::try_from(self.state.position()).map_err(|_| "pos overflows u32".to_string())?);
                let mut ps = self.matvec_gpu_or_cpu_multi(il, &["attn_q.weight", "attn_k.weight", "attn_v.weight"], x)?;
                let (v_raw, k_raw, q_all) = (ps.pop().ok_or("missing v")?, ps.pop().ok_or("missing k")?, ps.pop().ok_or("missing q")?);
                let (mut q_raw, mut gate) = (Vec::new(), Vec::new());
                for hd in q_all.chunks_exact(2 * d) { q_raw.extend_from_slice(&hd[..d]); gate.extend_from_slice(&hd[d..]); }
                let attn_out = self.gpu.as_mut().ok_or("missing gpu")?.step_qsa_gpu(il, pos, &q_raw, &k_raw, &v_raw, &gate)?;
                let out = self.matvec_gpu_or_cpu(Some(il), "attn_output.weight", &attn_out)?;
                return ensure_finite("attn_output", &out).map(|()| out);
            }
            let (r, f) = (self.rl(il, "attn_q.weight attn_k.weight attn_v.weight attn_output.weight indexer.q_proj.weight indexer.k_proj.weight")?, self.fl(il, "attn_q_norm.weight attn_k_norm.weight indexer.q_norm.weight indexer.k_norm.weight")?);
            let w = QsaQWeights { qkvo: [qm(&r[0])?, qm(&r[1])?, qm(&r[2])?, qm(&r[3])?], idx_qk: [qm(&r[4])?, qm(&r[5])?], norms: [&f[0], &f[1], &f[2], &f[3]] };
            let q = es(self.state.qsa_mut(il))?;
            qmat_qsa_step(&self.cfg.layer, &w, &mut q.cache, x, self.cfg.max_ctx)
        }
    }
    #[rustfmt::skip]
    pub(crate) fn run_qsa_moe_layer(&self, il: usize, cache: &mut AttnCache, mut x: Vec<f32>) -> OpResult<Vec<f32>> {
        let hc_cpu = |k: &str, v: &[f32]| -> OpResult<HcOut> {
            let r = self.rl(il, &format!("{k}_down_inject.weight {k}_up.weight"))?;
            let norm = self.f32s(&format!("blk.{il}.{k}_norm.weight"))?;
            qmat_hc_mix(&HcQWeights { norm: &norm, down_inject: qm(&r[0])?, up: qm(&r[1])? }, &self.hc, v)
        };
        let ah = hc_cpu("hc_attn", &x)?;
        let (r, f) = (self.rl(il, "attn_q.weight attn_k.weight attn_v.weight attn_output.weight indexer.q_proj.weight indexer.k_proj.weight")?, self.fl(il, "attn_q_norm.weight attn_k_norm.weight indexer.q_norm.weight indexer.k_norm.weight")?);
        let w = QsaQWeights { qkvo: [qm(&r[0])?, qm(&r[1])?, qm(&r[2])?, qm(&r[3])?], idx_qk: [qm(&r[4])?, qm(&r[5])?], norms: [&f[0], &f[1], &f[2], &f[3]] };
        x = hc_combine(&self.hc, &x, &qmat_qsa_step(&self.cfg.layer, &w, cache, &ah.mixed, self.cfg.max_ctx)?, &ah.inject)?;
        let fh = hc_cpu("hc_ffn", &x)?;
        hc_combine(&self.hc, &x, &self.moe_cpu(il, &fh.mixed, RAW_CACHE_MAX_BYTES)?.0, &fh.inject)
    }
    #[rustfmt::skip]
    fn hidden_for_logits_with(&self, x: &[f32], pfx: &str, mut mv: impl FnMut(&str, &[f32]) -> OpResult<Vec<f32>>) -> OpResult<Vec<f32>> {
        let (h, c, ch, mut hid) = (self.hc.hidden, self.hc.count, self.hc.count * self.hc.hidden, vec![0.0f32; self.hc.hidden]);
        if x.len() != ch { return Err(format!("logits input len {} != {ch}", x.len())); }
        let (nk, dk, uk) = (format!("{pfx}_norm.weight"), format!("{pfx}_down.weight"), format!("{pfx}_up.weight"));
        if self.reader.locate(&nk).is_some() {
            let nm = self.f32s(&nk)?;
            if nm.len() != ch { return Err(format!("{nk} len {} != {ch}", nm.len())); }
            let xn: Vec<f32> = x.chunks_exact(h).zip(nm.chunks_exact(h)).flat_map(|(a, b)| rms_norm(a, b, self.hc.eps)).collect();
            let low: Vec<f32> = mv(&dk, &xn)?.into_iter().map(|v| silu(v / c as f32)).collect();
            let mix = mv(&uk, &low)?;
            if mix.len() != ch { return Err(format!("{uk} output len {} != {ch}", mix.len())); }
            (0..ch).for_each(|i| hid[i % h] += sigmoid(mix[i]) * xn[i] / c as f32);
        } else { (0..ch).for_each(|i| hid[i % h] += x[i] / c as f32); }
        if self.reader.locate("output_norm.weight").is_some() {
            let on = self.f32s("output_norm.weight")?;
            if on.len() != h { return Err(format!("output_norm.weight len {} != {h}", on.len())); }
            hid = rms_norm(&hid, &on, self.hc.eps);
        }
        Ok(hid)
    }
    #[rustfmt::skip]
    fn hidden_for_logits(&self, x: &[f32], pfx: &str) -> OpResult<Vec<f32>> {
        self.hidden_for_logits_with(x, pfx, |k, v| qm(&self.raw(k)?)?.matvec(v))
    }
    #[rustfmt::skip]
    pub(crate) fn logits_with_hc(&self, x: &[f32], pfx: &str) -> OpResult<Vec<f32>> {
        let hid = self.hidden_for_logits(x, pfx)?;
        let out = qm(&self.raw("output.weight")?)?.matvec(&hid)?;
        ensure_finite("logits", &out).map(|()| out)
    }
    #[rustfmt::skip]
    fn logits_with_hc_gpu(&mut self, x: &[f32], pfx: &str) -> OpResult<Vec<f32>> {
        let mut gpu = self.gpu.take();
        let (mut g_ops, mut c_ops) = (0u64, 0u64);
        let mut first_fb: Option<(String, u32)> = None;
        let hid_res = self.hidden_for_logits_with(x, pfx, |k, v| {
            if gpu.is_some() && self.reader.locate(k).is_some_and(|l| crate::qwen4_gpu_plan::supports_dense_gpu_matvec_spec(l.qtype, &l.dims, v.len())) {
                let out = gpu.as_mut().ok_or("missing gpu")?.matvec_q8_gpu(None, k, v)?;
                g_ops += 1;
                return Ok(out);
            }
            let raw = self.raw(k)?;
            let out = qm(&raw)?.matvec(v)?;
            if gpu.is_some() {
                c_ops += 1;
                if first_fb.is_none() { first_fb = Some((k.to_string(), raw.1)); }
            }
            Ok(out)
        });
        self.gpu = gpu;
        let hid = hid_res?;
        self.gpu_ops += g_ops;
        self.cpu_fallback_ops += c_ops;
        if self.first_cpu_fallback.is_none() { self.first_cpu_fallback = first_fb; }
        let out = if self.gpu.is_some() && crate::qwen4_gpu_plan::supports_lm_head_gpu_for_reader(&self.reader, self.hc.hidden) {
            let out = self.gpu.as_mut().ok_or("missing gpu")?.lm_head_gpu(&hid)?;
            self.gpu_ops += 1;
            out
        } else { self.matvec_gpu_or_cpu(None, "output.weight", &hid)? };
        ensure_finite("logits", &out).map(|()| out)
    }
    #[rustfmt::skip]
    pub(crate) fn run_moe_with_step(
        &mut self, il: usize, x: &[f32],
        step_fn: impl FnOnce(&mut Self, &[u32], &[f32], &[f32], f32) -> OpResult<Vec<f32>>,
    ) -> OpResult<Vec<f32>> {
        let m = self.rl(il, "ffn_gate_inp.weight ffn_gate_inp_shexp.weight")?;
        let logits = qm(&m[0])?.matvec(x)?;
        if self.gpu.is_some() && m[0].1 != GGUF_TYPE_F32 { self.note_cpu_fallback(&format!("blk.{il}.ffn_gate_inp.weight"), m[0].1); }
        let routed = es(crate::qwen4_parity::route_top_k(&logits, self.cfg.layer.top_k, true, crate::qwen4_parity::TieBreakOrder::LowestIndex))?;
        let (mut ids, mut wts) = (Vec::with_capacity(routed.len()), Vec::with_capacity(routed.len()));
        for (id, wt) in routed { ids.push(u32::try_from(id).map_err(|_| "expert id overflows u32".to_string())?); wts.push(wt); }
        let sg = qm(&m[1])?.matvec(x)?;
        if self.gpu.is_some() && m[1].1 != GGUF_TYPE_F32 { self.note_cpu_fallback(&format!("blk.{il}.ffn_gate_inp_shexp.weight"), m[1].1); }
        let mut ps = self.matvec_gpu_or_cpu_multi(il, &["ffn_gate_shexp.weight", "ffn_up_shexp.weight"], x)?;
        let (sh_u, sh_g) = (ps.pop().ok_or("missing sh_u")?, ps.pop().ok_or("missing sh_g")?);
        let sh_h: Vec<f32> = sh_g.into_iter().zip(sh_u).map(|(a, b)| silu(a) * b).collect();
        let out = step_fn(self, &ids, &wts, &sh_h, sigmoid(*sg.first().ok_or("empty shared gate")?))?;
        ensure_finite("moe out", &out).map(|()| out)
    }
    /// `blk.{il}.{key}`, held whole when it is at most `whole_max` bytes.
    fn expert_stack(&self, il: usize, key: &str, whole_max: usize) -> OpResult<ExpertStack> {
        let name = format!("blk.{il}.{key}");
        match self.reader.locate(&name) {
            Some(loc) if loc.byte_len > whole_max as u64 => Ok(ExpertStack::OnDemand {
                qtype: loc.qtype,
                dims: loc.dims.clone(),
                buf: Vec::new(),
                name,
            }),
            _ => self.raw(&name).map(ExpertStack::Whole),
        }
    }
    /// One token through layer `il`'s MoE on the CPU, and the stored type of its experts.
    /// Expert tensors over `whole_max` bytes are read one routed expert at a time.
    fn moe_cpu(&self, il: usize, x: &[f32], whole_max: usize) -> OpResult<(Vec<f32>, u32)> {
        let router = self.raw(&format!("blk.{il}.ffn_gate_inp.weight"))?;
        let mut experts = [
            self.expert_stack(il, "ffn_gate_exps.weight", whole_max)?,
            self.expert_stack(il, "ffn_up_exps.weight", whole_max)?,
            self.expert_stack(il, "ffn_down_exps.weight", whole_max)?,
        ];
        let s = self.rl(il, "ffn_gate_shexp.weight ffn_up_shexp.weight ffn_down_shexp.weight ffn_gate_inp_shexp.weight")?;
        let w = MoeDenseQWeights {
            router: qm(&router)?,
            expert_shapes: [
                experts[0].shape()?,
                experts[1].shape()?,
                experts[2].shape()?,
            ],
            shared: [qm(&s[0])?, qm(&s[1])?, qm(&s[2])?],
            shared_gate: qm(&s[3])?,
        };
        let qtype = experts[0].qtype();
        let out = qmat_moe_with(&self.cfg.layer, &w, x, |id, wt, out| {
            let [gate, up, down] = &mut experts;
            let e = [
                gate.expert(&self.reader, id)?,
                up.expert(&self.reader, id)?,
                down.expert(&self.reader, id)?,
            ];
            swiglu(e, x, wt, out)
        })?;
        Ok((out, qtype))
    }
    #[rustfmt::skip]
    fn run_moe(&mut self, il: usize, x: &[f32]) -> OpResult<Vec<f32>> {
        if self.gpu.is_some() && crate::qwen4_gpu_plan::supports_moe_gpu_for_reader(&self.reader, il, self.cfg.layer.attn.indexer.hidden, self.cfg.layer.expert_ffn) {
            let out = self.run_moe_with_step(il, x, |s, ids, wts, sh_h, sg| s.gpu.as_mut().ok_or("missing gpu")?.step_moe_gpu(il, x, ids, wts, sh_h, sg))?;
            self.gpu_ops += 1;
            return Ok(out);
        }
        let (out, experts_qtype) = self.moe_cpu(il, x, RAW_CACHE_MAX_BYTES)?;
        if self.gpu.is_some() { self.note_cpu_fallback(&format!("blk.{il}.ffn_gate_exps.weight"), experts_qtype); }
        Ok(out)
    }
    #[rustfmt::skip]
    fn step_trunk(&mut self, tok: u32, mut x: Vec<f32>) -> OpResult<Vec<f32>> {
        let (hc, nl) = (self.hc, tu("n_layer", self.cfg.meta.n_layer)?);
        for il in 0..nl {
            if self.cfg.meta.ple_layers.contains(&(il as u64)) { x = self.run_ple(il, tok, &x)?; }
            let ah = self.hc_mix_gpu(il, "hc_attn", &x)?;
            let ao = self.run_attn(il, &ah.mixed)?;
            x = hc_combine(&hc, &x, &ao, &ah.inject)?;
            let fh = self.hc_mix_gpu(il, "hc_ffn", &x)?;
            let mo = self.run_moe(il, &fh.mixed)?;
            x = hc_combine(&hc, &x, &mo, &fh.inject)?;
        }
        Ok(x)
    }
    #[rustfmt::skip]
    pub(crate) fn embed_row(&self, token_id: u32) -> OpResult<Vec<f32>> {
        let loc = self.reader.locate("token_embd.weight").ok_or("missing token_embd.weight")?;
        let [rows, cols] = *loc.dims.as_slice() else { return Err("token_embd.weight non-2D".into()); };
        if u64::from(token_id) >= rows { return Err(format!("token_id {token_id} out of range 0..{rows}")); }
        let rb = es(tensor_byte_len(loc.qtype, &[1, cols]))?;
        let off = u64::from(token_id).checked_mul(rb).ok_or("token_embd offset overflow")?;
        let b = es(self.reader.read_tensor_range("token_embd.weight", off, tu("token_embd row bytes", rb)?))?;
        QMat::new("token_embd.weight", loc.qtype, &[1, cols], &b)?.row(0)
    }
    /// Runs one token through all trunk layers and returns `(logits, trunk_streams)`.
    #[rustfmt::skip]
    pub fn forward_token_with_streams(&mut self, token_id: u32) -> OpResult<(Vec<f32>, Vec<f32>)> {
        if let Some(e) = &self.last_gpu_reset_error { return Err(format!("prior GPU reset failed: {e}")); }
        if self.state.position() >= self.cfg.max_ctx { return Err(format!("context limit {} reached", self.cfg.max_ctx)); }
        let x = hc_stream_init(&self.hc, &self.embed_row(token_id)?);
        self.gdn_journal.begin(self.state.position());
        let snap = self.snapshot_state_for_step();
        let res = self.step_trunk(token_id, x).and_then(|s| Ok((self.logits_with_hc_gpu(&s, "output_hc")?, s)).and_then(|o| es(self.state.advance_token(i64::from(token_id))).map(|_| o)));
        if let Err(ref e) = res {
            if let Err(re) = self.restore_state_for_step(snap) { eprintln!("[apr] Qwen4 state rollback failed: {re}"); }
            if self.gpu.is_some() { self.last_gpu_reset_error = Some(format!("GPU forward failed (device state dirty; call reset): {e}")); }
        }
        res
    }
    /// Runs one token through all trunk layers and returns vocabulary logits.
    #[rustfmt::skip]
    pub fn forward_token(&mut self, token_id: u32) -> OpResult<Vec<f32>> { self.forward_token_with_streams(token_id).map(|(l, _)| l) }
    /// Prefills `prompt_tokens` and greedily generates up to `max_new_tokens` tokens.
    #[rustfmt::skip]
    pub fn generate_greedy(&mut self, prompt_tokens: &[u32], max_new_tokens: usize, eos_id: Option<u32>) -> OpResult<Vec<u32>> {
        if prompt_tokens.is_empty() { return Err("prompt_tokens must not be empty".into()); }
        self.reset_checked()?;
        let mut logits = Vec::new();
        for &t in prompt_tokens { logits = self.forward_token(t)?; }
        let mut out = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
            for (i, &v) in logits.iter().enumerate() { if v > bv { (bi, bv) = (i, v); } }
            let tok = u32::try_from(bi).map_err(|_| format!("argmax token {bi} overflows u32"))?;
            out.push(tok);
            if eos_id == Some(tok) || out.len() == max_new_tokens { break; }
            logits = self.forward_token(tok)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "qwen4_cpu_runner_tests.rs"]
mod tests;
