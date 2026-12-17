//! QWEN4-001 C1-1 (#8079): streaming shard-0 HC and MoE CUDA weight upload.

use super::*;
use crate::gguf::qwen4_split_reader::Qwen4SplitReader;
use std::collections::BTreeMap;

pub(crate) const STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Supported GGUF tensor dtypes preserved natively on CUDA device buffers.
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
    /// 16-bit brain float (ggml type 30).
    BF16,
}

/// Native device-resident tensor buffer with preserved GGUF dtype and dims.
pub struct Qwen4DeviceTensor {
    /// Device buffer holding raw GGUF bytes.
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

fn bad(name: &str, msg: impl std::fmt::Display) -> GpuError {
    GpuError::InvalidParameter(format!("{name}: {msg}"))
}

/// Validate dtype, row-major dims (`checked_mul`), and byte length before CUDA allocation.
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

pub(crate) fn upload_chunked(
    exec: &CudaExecutor,
    r: &Qwen4SplitReader,
    name: &str,
    step: usize,
) -> Result<Qwen4DeviceTensor, GpuError> {
    let loc = r.locate(name).ok_or_else(|| bad(name, "missing tensor"))?;
    let (dtype, total) = validate_tensor_spec(name, loc.qtype, &loc.dims, loc.byte_len)?;
    let step = step.max(1);
    let mut buf = GpuBuffer::<u8>::new(&exec.context, total)?;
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

/// Stream one Qwen4 layer's HC and MoE weights from `reader` onto CUDA device buffers.
pub fn upload_qwen4_hc_moe_layer(
    exec: &mut CudaExecutor,
    reader: &Qwen4SplitReader,
    layer: usize,
) -> Result<Qwen4LayerHcMoeDeviceWeights, GpuError> {
    let mut tensors = BTreeMap::new();
    let mut push = |s: &str| -> Result<(), GpuError> {
        let n = format!("blk.{layer}.{s}.weight");
        let t = upload_chunked(exec, reader, &n, STREAM_CHUNK_BYTES)?;
        tensors.insert(format!("{s}.weight"), t);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_factory::GGUFBuilder;
    use std::fs;

    #[test]
    fn refuses_unsupported_dtype_overflow_and_size_mismatch() {
        use Qwen4WeightDtype::*;
        let c = |q, d: &[u64], l, w| assert_eq!(validate_tensor_spec("t", q, d, l).ok(), w);
        c(10, &[256], 84, None);
        c(0, &[u64::MAX, 4], 16, None);
        c(0, &[0, 4], 0, None);
        c(8, &[33], 34, None);
        c(8, &[64], 67, None);
        c(0, &[4], 16, Some((F32, 16)));
        c(1, &[4, 8], 64, Some((F16, 64)));
        c(8, &[2, 32], 68, Some((Q8_0, 68)));
        c(12, &[2, 256], 288, Some((Q4K, 288)));
        c(30, &[4, 8], 64, Some((BF16, 64)));
    }

    #[test]
    fn uploads_hc_moe_layer_from_two_shard_synthetic_gguf_and_roundtrips() {
        let mut exec = crate::cuda_executor_or_skip!(0);
        struct Rm(std::path::PathBuf);
        impl Drop for Rm {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let dir = Rm(std::env::temp_dir().join(format!("q4w_{}", std::process::id())));
        fs::create_dir_all(&dir.0).expect("mkdir");
        let (f32s, h16) = (vec![1.5f32; 8], vec![0x3Cu8; 32]);
        let q8: Vec<u8> = (0..544).map(|i| (i ^ 0x5A) as u8).collect();
        let q4k: Vec<u8> = (0..288).map(|i| i as u8).collect();
        let wr = |n: u32, b: GGUFBuilder| {
            let p = dir.0.join(format!("s{n}.gguf"));
            let g = b.add_u32("split.no", n).add_u32("split.count", 2);
            fs::write(&p, g.add_u32("split.tensors.count", 15).build()).unwrap();
            p
        };
        let mut b0 = GGUFBuilder::new();
        for spec in "hc_attn_norm:0 hc_ffn_norm:0 ffn_gate_inp:0 ffn_gate_inp_shexp:0 hc_attn_up:30 hc_ffn_up:30 ffn_down_shexp:30 hc_attn_down_inject:1 hc_ffn_down_inject:1 ffn_gate_exps:8 ffn_down_exps:8 ffn_up_shexp:8 ffn_up_exps:12 ffn_gate_shexp:12".split_whitespace() {
            let (s, q) = spec.split_once(':').unwrap();
            let n = format!("blk.0.{s}.weight");
            b0 = match q {
                "0" => b0.add_f32_tensor(&n, &[8], &f32s),
                "30" => b0.add_bf16_tensor(&n, &[2, 8], &h16),
                "1" => b0.add_f16_tensor(&n, &[4, 4], &h16),
                "8" => b0.add_q8_0_tensor(&n, &[16, 32], &q8),
                _ => b0.add_q4_k_tensor(&n, &[2, 256], &q4k),
            };
        }
        let b1 = GGUFBuilder::new().add_q8_0_tensor("per_layer_token_embd.weight", &[16, 32], &q8);
        let r = Qwen4SplitReader::open(&[wr(0, b0), wr(1, b1)]).expect("open");
        assert!(upload_qwen4_hc_moe_layer(&mut exec, &r, 99).is_err());
        let w = upload_qwen4_hc_moe_layer(&mut exec, &r, 0).expect("upload");
        let c = upload_chunked(&exec, &r, "blk.0.ffn_gate_shexp.weight", 64).expect("chunked");
        let t8 = &w.tensors["ffn_down_exps.weight"];
        use Qwen4WeightDtype::*;
        assert_eq!((w.tensors.len(), t8.dtype, c.dtype), (14, Q8_0, Q4K));
        assert_eq!(t8.dims, [16, 32]);
        for (buf, want) in [(&t8.buf, &q8), (&c.buf, &q4k)] {
            let mut got = vec![0u8; want.len()];
            buf.copy_to_host(&mut got).expect("d2h");
            assert_eq!(&got, want);
        }
    }
}
