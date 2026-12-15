//! G9 S10 (#8892): real Qwen4 Layer 3 QSA block loader from a [`Qwen4SplitReader`].

use super::qwen4_moe::Qwen4FrozenMoe;
use super::qwen4_real_load::{read_dequant_f32, read_quant};
use super::qwen4_real_qsa_block::Qwen4RealQsaBlock;
use crate::{Error, Result, Tensor};
use realizar::gguf::qwen4_split_reader::Qwen4SplitReader;
use realizar::qwen4_cpu_model::Qwen4CpuModelConfig;

fn load_tensor_checked(reader: &Qwen4SplitReader, name: &str, want: usize) -> Result<Tensor> {
    let v = read_dequant_f32(reader, name)?;
    if v.len() != want {
        return Err(Error::InvalidParameter(format!(
            "tensor {name}: expected {want} elements, got {}",
            v.len()
        )));
    }
    Ok(Tensor::from_vec(v, true))
}

/// Loaded Qwen4 QSA layer: trainable [`Qwen4RealQsaBlock`], optional packed Q-gate tensor
/// when `attn_q.weight` stores `[2 * n_heads * head_dim, hidden]`, and per-head Q/K RMSNorm weights.
#[derive(Clone)]
pub struct Qwen4LoadedQsaLayer {
    pub block: Qwen4RealQsaBlock,
    pub q_gate: Option<Tensor>,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

/// Split `attn_q.weight` into `(w_q, optional q_gate)` matching GGUF per-head interleaved layout
/// (`[Q_h (head_dim rows), gate_h (head_dim rows)]` per head, as in `qwen4_qsa_qmat.rs`).
///
/// Refuses any element count other than `num_heads * head_dim * hidden` (ungated) or
/// `2 * num_heads * head_dim * hidden` (gated).
pub fn split_q_and_gate(
    q_full: Vec<f32>,
    num_heads: usize,
    head_dim: usize,
    hidden: usize,
    tensor_name: &str,
) -> Result<(Tensor, Option<Tensor>)> {
    let q_rows = num_heads * head_dim;
    let ungated = q_rows * hidden;
    if q_full.len() == ungated {
        return Ok((Tensor::from_vec(q_full, true), None));
    }
    if q_full.len() == 2 * ungated {
        let head_elems = head_dim * hidden;
        let mut q = Vec::with_capacity(ungated);
        let mut gate = Vec::with_capacity(ungated);
        for head_chunk in q_full.chunks_exact(2 * head_elems) {
            q.extend_from_slice(&head_chunk[..head_elems]);
            gate.extend_from_slice(&head_chunk[head_elems..]);
        }
        return Ok((Tensor::from_vec(q, true), Some(Tensor::from_vec(gate, true))));
    }
    Err(Error::InvalidParameter(format!(
        "tensor {tensor_name}: expected {ungated} or {} elements, got {}",
        2 * ungated,
        q_full.len()
    )))
}

/// Load QSA layer `il` (e.g. layer 3) from `reader` into a [`Qwen4LoadedQsaLayer`].
pub fn load_qsa_block(reader: &Qwen4SplitReader, il: usize) -> Result<Qwen4LoadedQsaLayer> {
    let cfg = Qwen4CpuModelConfig::from_reader(reader, 1).map_err(Error::InvalidParameter)?;
    let l = &cfg.layer;
    let (h, nh, nkv, hd) = (l.attn.indexer.hidden, l.attn.n_heads, l.attn.n_kv, l.attn.head_dim);
    let (ne, ff, hc) = (l.num_experts, l.expert_ffn, l.hc_count);
    let t = |s: &str| format!("blk.{il}.{s}");

    let attn_norm_full = read_dequant_f32(reader, &t("hc_attn_norm.weight"))?;
    let ffn_norm_full = read_dequant_f32(reader, &t("hc_ffn_norm.weight"))?;
    if attn_norm_full.len() != hc * h || ffn_norm_full.len() != hc * h {
        return Err(Error::InvalidParameter(format!(
            "blk.{il}: expected hc_norm len {}, got {} / {}",
            hc * h,
            attn_norm_full.len(),
            ffn_norm_full.len()
        )));
    }
    let attn_norm = Tensor::from_vec(attn_norm_full[..h].to_vec(), true);
    let ffn_norm = Tensor::from_vec(ffn_norm_full[..h].to_vec(), true);

    let q_full = read_dequant_f32(reader, &t("attn_q.weight"))?;
    let q_rows = nh * hd;
    let (w_q, q_gate) = split_q_and_gate(q_full, nh, hd, h, &t("attn_q.weight"))?;
    let w_k = load_tensor_checked(reader, &t("attn_k.weight"), nkv * hd * h)?;
    let w_v = load_tensor_checked(reader, &t("attn_v.weight"), nkv * hd * h)?;
    let w_o = load_tensor_checked(reader, &t("attn_output.weight"), h * q_rows)?;
    let q_norm = load_tensor_checked(reader, &t("attn_q_norm.weight"), hd)?;
    let k_norm = load_tensor_checked(reader, &t("attn_k_norm.weight"), hd)?;

    let moe = Qwen4FrozenMoe {
        hidden: h,
        expert_inter: ff,
        shared_inter: ff,
        num_experts: ne,
        top_k: l.top_k,
        router: read_quant(reader, &t("ffn_gate_inp.weight"))?,
        gate_exps: read_quant(reader, &t("ffn_gate_exps.weight"))?,
        up_exps: read_quant(reader, &t("ffn_up_exps.weight"))?,
        down_exps: read_quant(reader, &t("ffn_down_exps.weight"))?,
        shexp_gate: load_tensor_checked(reader, &t("ffn_gate_shexp.weight"), ff * h)?,
        shexp_up: load_tensor_checked(reader, &t("ffn_up_shexp.weight"), ff * h)?,
        shexp_down: load_tensor_checked(reader, &t("ffn_down_shexp.weight"), h * ff)?,
        ffn_gate_inp_shexp: load_tensor_checked(reader, &t("ffn_gate_inp_shexp.weight"), h)?,
    };

    Ok(Qwen4LoadedQsaLayer {
        block: Qwen4RealQsaBlock {
            hidden: h,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            value_dim: hd,
            rotary_dim: l.rope_dim,
            rope_theta: l.rope_theta as f32,
            rms_eps: l.attn.indexer.eps,
            attn_norm,
            w_q,
            w_k,
            w_v,
            w_o,
            ffn_norm,
            moe,
        },
        q_gate,
        q_norm,
        k_norm,
    })
}
