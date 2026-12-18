//! QWEN4-001 C1-1 / Q4-CUDA-01 (#8079): `cudaMalloc` full-dtype streaming CUDA weight uploader
//! across all trunk (`0..n_layer`) and trailing MTP (`blk.{n_layer}` `nextn`) blocks.

use super::*;
use crate::gguf::qwen4_split_reader::Qwen4SplitReader;
use crate::gguf::qwen4exp_load::Qwen4ExpGgufMeta;
use std::collections::BTreeMap;

pub(super) const STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

const GDN_SUFFIXES: &str = "attn_qkv_gate.weight ssm_beta_alpha.weight ssm_dt.bias ssm_a ssm_conv1d.weight ssm_norm.weight ssm_out.weight";
const QSA_SUFFIXES: &str = "attn_q.weight attn_k.weight attn_v.weight attn_output.weight attn_q_norm.weight attn_k_norm.weight indexer.q_proj.weight indexer.k_proj.weight indexer.q_norm.weight indexer.k_norm.weight";
const PLE_SUFFIXES: &str = "ple_key.weight ple_value.weight ple_norm_key.weight ple_norm_query.weight ple_norm_conv.weight ple_conv1d.weight";
const NEXTN_SUFFIXES: &str = "nextn.enorm.weight nextn.hnorm.weight nextn.eh_proj.weight nextn.hc_head_norm.weight nextn.hc_head_down.weight nextn.hc_head_up.weight";

/// Supported GGUF tensor dtypes preserved natively on `cudaMalloc` device buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4WeightDtype {
    /// 32-bit float (ggml type 0).
    F32,
    /// 16-bit IEEE float (ggml type 1).
    F16,
    /// 8-bit block quantization, 34 B / 32 elems (ggml type 8).
    Q8_0,
    /// 4-bit K-quant super-block, 144 B / 256 elems (ggml type 12).
    Q4K,
    /// 5-bit K-quant super-block, 176 B / 256 elems (ggml type 13).
    Q5K,
    /// 6-bit K-quant super-block, 210 B / 256 elems (ggml type 14).
    Q6K,
    /// 4-bit non-linear IQ quantization, 18 B / 32 elems (ggml type 20).
    IQ4NL,
    /// 4-bit extra-small IQ quantization, 136 B / 256 elems (ggml type 23).
    IQ4XS,
    /// 16-bit brain float (ggml type 30).
    BF16,
}

/// Native `cudaMalloc` device-resident tensor buffer with preserved GGUF dtype and dims.
pub struct Qwen4DeviceTensor {
    /// Device buffer holding raw GGUF bytes (`cuMemAlloc` / `cudaMalloc`, 241.24 GB/s GB10 winner).
    pub buf: GpuBuffer<u8>,
    /// Native storage dtype.
    pub dtype: Qwen4WeightDtype,
    /// Row-major dims (`ne0` last).
    pub dims: Vec<u64>,
}

/// Device-resident HC and MoE weights for one Qwen4 decoder layer, keyed by suffix.
pub struct Qwen4LayerHcMoeDeviceWeights {
    /// Native device buffers keyed by `blk.{il}.<suffix>` suffix.
    pub tensors: BTreeMap<String, Qwen4DeviceTensor>,
}

/// Architectural role of an uploaded Qwen4 block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4BlockKind {
    /// Gated DeltaNet recurrent trunk layer.
    Gdn,
    /// Full sparse-attention (QSA) trunk layer.
    Qsa,
    /// Trailing `blk.{n_layer}` (`nextn`) MTP speculative head block.
    Mtp,
}

/// Device-resident weights for one complete Qwen4 block (HC + MoE + attn/GDN + optional PLE/MTP).
pub struct Qwen4BlockDeviceWeights {
    /// Block index in the GGUF (`0..block_count`).
    pub layer: usize,
    /// Block kind (`Gdn`, `Qsa`, or `Mtp`).
    pub kind: Qwen4BlockKind,
    /// Native `cudaMalloc` device buffers keyed by `blk.{layer}.<suffix>` suffix.
    pub tensors: BTreeMap<String, Qwen4DeviceTensor>,
}

/// Full `cudaMalloc`-resident Qwen4 model weights (globals + all trunk blocks + optional MTP block).
pub struct Qwen4ModelDeviceWeights {
    /// Global tensors (`token_embd.weight`, `output.weight`, `output_hc_*`, `output_norm.weight`).
    pub globals: BTreeMap<String, Qwen4DeviceTensor>,
    /// Trunk decoder blocks `0..n_layer`.
    pub blocks: Vec<Qwen4BlockDeviceWeights>,
    /// Optional trailing `blk.{n_layer}` (`nextn`) MTP block.
    pub mtp_block: Option<Qwen4BlockDeviceWeights>,
    /// Exact total `cudaMalloc` device bytes uploaded across all tensors.
    pub total_device_bytes: usize,
}

fn bad(name: &str, msg: impl std::fmt::Display) -> GpuError {
    GpuError::InvalidParameter(format!("{name}: {msg}"))
}

/// Validate dtype, row-major dims (`checked_mul`), and byte length before `cudaMalloc` allocation.
pub fn validate_tensor_spec(
    name: &str,
    qt: u32,
    dims: &[u64],
    bytes: u64,
) -> Result<(Qwen4WeightDtype, usize), GpuError> {
    use Qwen4WeightDtype::*;
    let (dtype, blk, bsz) = match qt {
        0 => (F32, 1, 4),
        1 => (F16, 1, 2),
        8 => (Q8_0, 32, 34),
        12 => (Q4K, 256, 144),
        13 => (Q5K, 256, 176),
        14 => (Q6K, 256, 210),
        20 => (IQ4NL, 32, 18),
        23 => (IQ4XS, 256, 136),
        30 => (BF16, 1, 2),
        _ => return Err(bad(name, format_args!("unsupported qtype {qt}"))),
    };
    let ne0 = *dims.last().ok_or_else(|| bad(name, "empty dims"))?;
    if dims.contains(&0) || ne0 % blk != 0 {
        return Err(bad(
            name,
            format_args!("invalid dims {dims:?} for blk={blk}"),
        ));
    }
    let want = dims[..dims.len() - 1]
        .iter()
        .try_fold(1u64, |a, &d| a.checked_mul(d))
        .and_then(|r| (ne0 / blk).checked_mul(bsz)?.checked_mul(r))
        .ok_or_else(|| bad(name, "size overflow"))?;
    if bytes != want {
        return Err(bad(name, format_args!("byte_len {bytes} != {want}")));
    }
    let n = usize::try_from(want).map_err(|_| bad(name, "usize"))?;
    Ok((dtype, n))
}

pub(super) fn upload_chunked(
    exec: &CudaExecutor,
    r: &Qwen4SplitReader,
    name: &str,
    step: usize,
) -> Result<Qwen4DeviceTensor, GpuError> {
    let loc = r.locate(name).ok_or_else(|| bad(name, "missing tensor"))?;
    let (dtype, total) = validate_tensor_spec(name, loc.qtype, &loc.dims, loc.byte_len)?;
    let step = step.max(1);
    // Use explicit `cuMemAlloc` (`new_device`), never `cuMemAllocManaged`, to capture full
    // 241.24 GB/s GB10 UMA bandwidth vs 163.37 GB/s managed (+47.7%, Q4-BANDWIDTH-01).
    let mut buf = GpuBuffer::<u8>::new_device(&exec.context, total)?;
    for off in (0..total).step_by(step) {
        let len = (total - off).min(step);
        let chunk = r
            .read_tensor_range(name, off as u64, len)
            .map_err(|e| GpuError::Transfer(format!("{name}: {e}")))?;
        buf.copy_from_host_at(&chunk, off)?;
    }
    Ok(Qwen4DeviceTensor {
        buf,
        dtype,
        dims: loc.dims.clone(),
    })
}

/// Stream one Qwen4 layer's HC and MoE weights from `reader` onto `cudaMalloc` device buffers.
pub fn upload_qwen4_hc_moe_layer(
    exec: &mut CudaExecutor,
    reader: &Qwen4SplitReader,
    layer: usize,
) -> Result<Qwen4LayerHcMoeDeviceWeights, GpuError> {
    let mut tensors = BTreeMap::new();
    let mut push = |s: &str| -> Result<(), GpuError> {
        let n = format!("blk.{layer}.{s}.weight");
        tensors.insert(
            format!("{s}.weight"),
            upload_chunked(exec, reader, &n, STREAM_CHUNK_BYTES)?,
        );
        Ok(())
    };
    for s in "hc_attn_norm hc_attn_up hc_ffn_norm hc_ffn_up ffn_gate_inp ffn_down_exps ffn_gate_inp_shexp ffn_gate_shexp ffn_up_shexp ffn_down_shexp".split_whitespace() {
        push(s)?;
    }
    for spec in "hc_attn_down_inject:hc_attn_down:hc_attn_inject hc_ffn_down_inject:hc_ffn_down:hc_ffn_inject ffn_gate_up_exps:ffn_gate_exps:ffn_up_exps".split_whitespace() {
        let mut it = spec.split(':');
        let (m, a, b) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
        if reader.locate(&format!("blk.{layer}.{m}.weight")).is_some() { push(m)?; } else { push(a)?; push(b)?; }
    }
    Ok(Qwen4LayerHcMoeDeviceWeights { tensors })
}

fn push_block_suffixes(
    exec: &CudaExecutor,
    reader: &Qwen4SplitReader,
    layer: usize,
    suffixes: &str,
    out: &mut BTreeMap<String, Qwen4DeviceTensor>,
) -> Result<(), GpuError> {
    for s in suffixes.split_whitespace() {
        let full = format!("blk.{layer}.{s}");
        out.insert(
            s.to_string(),
            upload_chunked(exec, reader, &full, STREAM_CHUNK_BYTES)?,
        );
    }
    Ok(())
}

/// Upload one complete Qwen4 block (`Gdn`, `Qsa`, or `Mtp`) onto `cudaMalloc` device buffers.
pub fn upload_qwen4_block(
    exec: &mut CudaExecutor,
    reader: &Qwen4SplitReader,
    layer: usize,
    kind: Qwen4BlockKind,
    has_ple: bool,
) -> Result<Qwen4BlockDeviceWeights, GpuError> {
    let mut tensors = upload_qwen4_hc_moe_layer(exec, reader, layer)?.tensors;
    let attn = match kind {
        Qwen4BlockKind::Gdn => GDN_SUFFIXES,
        Qwen4BlockKind::Qsa | Qwen4BlockKind::Mtp => QSA_SUFFIXES,
    };
    push_block_suffixes(exec, reader, layer, attn, &mut tensors)?;
    if has_ple {
        push_block_suffixes(exec, reader, layer, PLE_SUFFIXES, &mut tensors)?;
    }
    if kind == Qwen4BlockKind::Mtp {
        push_block_suffixes(exec, reader, layer, NEXTN_SUFFIXES, &mut tensors)?;
    }
    Ok(Qwen4BlockDeviceWeights {
        layer,
        kind,
        tensors,
    })
}

/// Upload globals + all trunk blocks (`0..n_layer`) + optional `blk.{n_layer}` MTP block via `cudaMalloc`.
pub fn upload_qwen4_model(
    exec: &mut CudaExecutor,
    reader: &Qwen4SplitReader,
    include_mtp: bool,
) -> Result<Qwen4ModelDeviceWeights, GpuError> {
    let dims = reader
        .locate("token_embd.weight")
        .map(|l| l.dims.as_slice());
    let meta =
        Qwen4ExpGgufMeta::from_metadata(reader.metadata(), dims).map_err(|e| bad("qwen4exp", e))?;
    let n_layer = usize::try_from(meta.n_layer).map_err(|_| bad("n_layer", "usize"))?;
    let mut globals = BTreeMap::new();
    for req in ["token_embd.weight", "output.weight"] {
        globals.insert(
            req.to_string(),
            upload_chunked(exec, reader, req, STREAM_CHUNK_BYTES)?,
        );
    }
    for opt in [
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        "output_norm.weight",
    ] {
        if reader.locate(opt).is_some() {
            globals.insert(
                opt.to_string(),
                upload_chunked(exec, reader, opt, STREAM_CHUNK_BYTES)?,
            );
        }
    }
    let mut blocks = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let kind = if meta.recurrent.get(il) == Some(&true) {
            Qwen4BlockKind::Gdn
        } else {
            Qwen4BlockKind::Qsa
        };
        let has_ple = meta.ple_layers.contains(&(il as u64));
        blocks.push(upload_qwen4_block(exec, reader, il, kind, has_ple)?);
    }
    let mtp_block = if include_mtp && meta.nextn_predict_layers > 0 {
        Some(upload_qwen4_block(
            exec,
            reader,
            n_layer,
            Qwen4BlockKind::Mtp,
            false,
        )?)
    } else {
        None
    };
    let sum_map =
        |m: &BTreeMap<String, Qwen4DeviceTensor>| m.values().map(|t| t.buf.len()).sum::<usize>();
    let total_device_bytes = sum_map(&globals)
        + blocks.iter().map(|b| sum_map(&b.tensors)).sum::<usize>()
        + mtp_block.as_ref().map_or(0, |b| sum_map(&b.tensors));
    Ok(Qwen4ModelDeviceWeights {
        globals,
        blocks,
        mtp_block,
        total_device_bytes,
    })
}

#[cfg(test)]
#[path = "qwen4_weights_tests.rs"]
mod tests;
