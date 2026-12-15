//! G9 S2 (#8892): real Qwen4 GDN layer loader from a [`Qwen4SplitReader`].

use super::qwen4_real_load::{read_dequant_f32, read_either_dequant, read_quant, QuantTensor};
use crate::{Error, Result};
use realizar::gguf::qwen4_split_reader::Qwen4SplitReader;
use realizar::qwen4_cpu_model::Qwen4CpuModelConfig;

/// Real Qwen4 Gated DeltaNet (GDN) decoder layer tensors loaded from a split GGUF set.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4RealGdnLayer {
    pub hc_attn_norm: Vec<f32>,
    pub hc_attn_down: Vec<f32>,
    pub hc_attn_inject: Vec<f32>,
    pub hc_attn_up: Vec<f32>,
    pub hc_ffn_norm: Vec<f32>,
    pub hc_ffn_down: Vec<f32>,
    pub hc_ffn_inject: Vec<f32>,
    pub hc_ffn_up: Vec<f32>,
    /// `attn_qkv_gate` QKV rows (`qkv_rows * hidden`).
    pub w0: Vec<f32>,
    /// `attn_qkv_gate` Z gate rows (`v_rows * hidden`).
    pub w1: Vec<f32>,
    pub ssm_conv1d: Vec<f32>,
    pub ssm_dt_bias: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub ssm_norm: Vec<f32>,
    /// `ssm_beta_alpha` beta rows (first `nv * hidden`).
    pub w3: Vec<f32>,
    /// `ssm_beta_alpha` alpha rows (last `nv * hidden`).
    pub w2: Vec<f32>,
    /// `ssm_out` (`hidden * v_rows`).
    pub w4: Vec<f32>,
    pub ffn_gate_inp: QuantTensor,
    pub ffn_gate_exps: QuantTensor,
    pub ffn_up_exps: QuantTensor,
    pub ffn_down_exps: QuantTensor,
    pub ffn_gate_shexp: Vec<f32>,
    pub ffn_up_shexp: Vec<f32>,
    pub ffn_down_shexp: Vec<f32>,
    pub ffn_gate_inp_shexp: Vec<f32>,
}

fn refuse_layer(il: usize, kind: &str, tensor: &str) -> Error {
    Error::InvalidParameter(format!(
        "blk.{il}: {kind} layer not supported by load_gdn_layer ({tensor})"
    ))
}

fn f32_checked(reader: &Qwen4SplitReader, name: &str, want: usize) -> Result<Vec<f32>> {
    let v = read_dequant_f32(reader, name)?;
    if v.len() != want {
        return Err(Error::InvalidParameter(format!(
            "tensor {name}: expected {want} elements, got {}",
            v.len()
        )));
    }
    Ok(v)
}

fn quant_checked(reader: &Qwen4SplitReader, name: &str, want_dims: &[u64]) -> Result<QuantTensor> {
    let q = read_quant(reader, name)?;
    if q.dims != want_dims {
        return Err(Error::InvalidParameter(format!(
            "tensor {name}: expected dims {want_dims:?}, got {:?}",
            q.dims
        )));
    }
    Ok(q)
}

fn split_at_checked(mut v: Vec<f32>, at: usize) -> (Vec<f32>, Vec<f32>) {
    let tail = v.split_off(at);
    (v, tail)
}

/// Load GDN layer `il` from `reader`, validating all tensor shapes against GGUF header metadata.
/// Refuses PLE, MTP, and QSA layers by name.
pub fn load_gdn_layer(reader: &Qwen4SplitReader, il: usize) -> Result<Qwen4RealGdnLayer> {
    for (kind, suffix) in [
        ("PLE", "ple_embed.weight"),
        ("PLE", "ple_proj.weight"),
        ("PLE", "ple_norm.weight"),
        ("MTP", "mtp_norm.weight"),
        ("MTP", "mtp_proj.weight"),
        ("QSA", "attn_q_norm.weight"),
        ("QSA", "attn_k_norm.weight"),
        ("QSA", "attn_qkv.weight"),
    ] {
        let name = format!("blk.{il}.{suffix}");
        if reader.locate(&name).is_some() {
            return Err(refuse_layer(il, kind, &name));
        }
    }
    let cfg = Qwen4CpuModelConfig::from_reader(reader, 1).map_err(Error::InvalidParameter)?;
    let l = &cfg.layer;
    let (h, hc, lr) = (l.attn.indexer.hidden, l.hc_count, l.hc_lowrank);
    let (nk, nv, hk, hv) =
        (l.gdn.num_k_heads, l.gdn.num_v_heads, l.gdn.head_k_dim, l.gdn.head_v_dim);
    let (conv_k, ne, ff) = (l.gdn.conv_kernel, l.num_experts, l.expert_ffn);
    let v_rows = nv * hv;
    let qkv_rows = 2 * nk * hk + v_rows;
    let t = |s: &str| format!("blk.{il}.{s}");

    let hc_attn_norm = f32_checked(reader, &t("hc_attn_norm.weight"), hc * h)?;
    let (hc_attn_down, hc_attn_inject) = split_at_checked(
        f32_checked(reader, &t("hc_attn_down_inject.weight"), (lr + hc) * hc * h)?,
        lr * hc * h,
    );
    let hc_attn_up = f32_checked(reader, &t("hc_attn_up.weight"), hc * h * lr)?;
    let hc_ffn_norm = f32_checked(reader, &t("hc_ffn_norm.weight"), hc * h)?;
    let (hc_ffn_down, hc_ffn_inject) = split_at_checked(
        f32_checked(reader, &t("hc_ffn_down_inject.weight"), (lr + hc) * hc * h)?,
        lr * hc * h,
    );
    let hc_ffn_up = f32_checked(reader, &t("hc_ffn_up.weight"), hc * h * lr)?;

    let (w0, w1) = split_at_checked(
        f32_checked(reader, &t("attn_qkv_gate.weight"), (qkv_rows + v_rows) * h)?,
        qkv_rows * h,
    );
    let ssm_conv1d = f32_checked(reader, &t("ssm_conv1d.weight"), qkv_rows * conv_k)?;
    let ssm_dt_bias = f32_checked(reader, &t("ssm_dt.bias"), nv)?;
    let ssm_a = f32_checked(reader, &t("ssm_a"), nv)?;
    let ssm_norm = f32_checked(reader, &t("ssm_norm.weight"), hv)?;
    let beta_alpha = read_either_dequant(
        reader,
        il,
        "ssm_beta_alpha.weight",
        ["ssm_beta.weight", "ssm_alpha.weight"],
    )?;
    if beta_alpha.len() != 2 * nv * h {
        return Err(Error::InvalidParameter(format!(
            "tensor blk.{il}.ssm_beta_alpha.weight: expected {} elements, got {}",
            2 * nv * h,
            beta_alpha.len()
        )));
    }
    let (w3, w2) = split_at_checked(beta_alpha, nv * h);
    let w4 = f32_checked(reader, &t("ssm_out.weight"), h * v_rows)?;

    let (ne64, h64, ff64) = (ne as u64, h as u64, ff as u64);
    let ffn_gate_inp = quant_checked(reader, &t("ffn_gate_inp.weight"), &[ne64, h64])?;
    let ffn_gate_exps = quant_checked(reader, &t("ffn_gate_exps.weight"), &[ne64, ff64, h64])?;
    let ffn_up_exps = quant_checked(reader, &t("ffn_up_exps.weight"), &[ne64, ff64, h64])?;
    let ffn_down_exps = quant_checked(reader, &t("ffn_down_exps.weight"), &[ne64, h64, ff64])?;
    let ffn_gate_shexp = f32_checked(reader, &t("ffn_gate_shexp.weight"), ff * h)?;
    let ffn_up_shexp = f32_checked(reader, &t("ffn_up_shexp.weight"), ff * h)?;
    let ffn_down_shexp = f32_checked(reader, &t("ffn_down_shexp.weight"), h * ff)?;
    let ffn_gate_inp_shexp = f32_checked(reader, &t("ffn_gate_inp_shexp.weight"), h)?;

    Ok(Qwen4RealGdnLayer {
        hc_attn_norm,
        hc_attn_down,
        hc_attn_inject,
        hc_attn_up,
        hc_ffn_norm,
        hc_ffn_down,
        hc_ffn_inject,
        hc_ffn_up,
        w0,
        w1,
        ssm_conv1d,
        ssm_dt_bias,
        ssm_a,
        ssm_norm,
        w3,
        w2,
        w4,
        ffn_gate_inp,
        ffn_gate_exps,
        ffn_up_exps,
        ffn_down_exps,
        ffn_gate_shexp,
        ffn_up_shexp,
        ffn_down_shexp,
        ffn_gate_inp_shexp,
    })
}
