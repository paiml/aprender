//! QWEN4-001 R323d: loader for the `qwen35moe` architecture (Qwen3.5-35B-A3B).
//!
//! The file is a hybrid stack: Gated `DeltaNet` and full-attention blocks on the
//! same schedule as the dense `qwen35` loader, but every block's FFN is
//! Mixture-of-Experts (routed experts plus one shared expert). Trailing MTP
//! (`nextn_predict_layers`) blocks are part of `block_count` but are never read as
//! decoder layers.

use crate::error::{RealizarError, Result};
use crate::gguf::keys::arch_key;
use crate::gguf::quantized::QuantizedTensorRef;
use crate::gguf::types::GGUFValue;
use crate::gguf::GGUFModel;
use crate::gguf::QuantizedGGUFTransformer;

/// The `general.architecture` value this loader accepts.
pub const QWEN35MOE_ARCH: &str = "qwen35moe";

/// Hyper-parameters read from the `qwen35moe.*` metadata keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35MoeMeta {
    /// `qwen35moe.block_count`, including trailing MTP blocks.
    pub block_count: usize,
    /// `qwen35moe.nextn_predict_layers` (0 when the key is absent).
    pub nextn_predict_layers: usize,
    /// Decoder layers: `block_count - nextn_predict_layers`.
    pub decoder_layers: usize,
    /// `qwen35moe.full_attention_interval`: every `interval`-th decoder block is attention.
    pub full_attention_interval: usize,
    /// `qwen35moe.expert_count`: routed experts per MoE layer.
    pub expert_count: usize,
    /// `qwen35moe.expert_used_count`: experts selected per token.
    pub expert_used_count: usize,
}

/// The MoE FFN of one decoder block. Every field is a byte-range descriptor.
#[derive(Clone, Debug)]
pub struct Qwen35MoeFfn {
    /// `blk.{i}.ffn_gate_inp.weight`: router.
    pub ffn_gate_inp: QuantizedTensorRef,
    /// `blk.{i}.ffn_gate_exps.weight`: routed expert gate projections.
    pub ffn_gate_exps: QuantizedTensorRef,
    /// `blk.{i}.ffn_up_exps.weight`: routed expert up projections.
    pub ffn_up_exps: QuantizedTensorRef,
    /// `blk.{i}.ffn_down_exps.weight`: routed expert down projections.
    pub ffn_down_exps: QuantizedTensorRef,
    /// `blk.{i}.ffn_gate_shexp.weight`: shared expert gate projection.
    pub ffn_gate_shexp: QuantizedTensorRef,
    /// `blk.{i}.ffn_up_shexp.weight`: shared expert up projection.
    pub ffn_up_shexp: QuantizedTensorRef,
    /// `blk.{i}.ffn_down_shexp.weight`: shared expert down projection.
    pub ffn_down_shexp: QuantizedTensorRef,
    /// `blk.{i}.ffn_gate_inp_shexp.weight`: shared expert gate (sigmoid) router.
    pub ffn_gate_inp_shexp: QuantizedTensorRef,
}

/// A Gated `DeltaNet` decoder block with an MoE FFN.
#[derive(Clone, Debug)]
pub struct Qwen35MoeDeltaNetLayer {
    /// `attn_norm.weight`.
    pub attn_norm: QuantizedTensorRef,
    /// `attn_qkv.weight`.
    pub attn_qkv: QuantizedTensorRef,
    /// `attn_gate.weight`.
    pub attn_gate: QuantizedTensorRef,
    /// `ssm_alpha.weight`.
    pub ssm_alpha: QuantizedTensorRef,
    /// `ssm_beta.weight`.
    pub ssm_beta: QuantizedTensorRef,
    /// `ssm_a`.
    pub ssm_a: QuantizedTensorRef,
    /// `ssm_dt.bias`.
    pub ssm_dt_bias: QuantizedTensorRef,
    /// `ssm_conv1d.weight`.
    pub ssm_conv1d_weight: QuantizedTensorRef,
    /// `ssm_norm.weight`.
    pub ssm_norm_weight: QuantizedTensorRef,
    /// `ssm_out.weight`.
    pub ssm_out: QuantizedTensorRef,
    /// `post_attention_norm.weight`.
    pub post_attention_norm: QuantizedTensorRef,
    /// The MoE FFN.
    pub ffn: Qwen35MoeFfn,
}

/// A full-attention decoder block with an MoE FFN.
#[derive(Clone, Debug)]
pub struct Qwen35MoeAttentionLayer {
    /// `attn_norm.weight`.
    pub attn_norm: QuantizedTensorRef,
    /// `attn_q.weight`.
    pub attn_q: QuantizedTensorRef,
    /// `attn_k.weight`.
    pub attn_k: QuantizedTensorRef,
    /// `attn_v.weight`.
    pub attn_v: QuantizedTensorRef,
    /// `attn_q_norm.weight`.
    pub attn_q_norm: QuantizedTensorRef,
    /// `attn_k_norm.weight`.
    pub attn_k_norm: QuantizedTensorRef,
    /// `attn_output.weight`.
    pub attn_output: QuantizedTensorRef,
    /// `post_attention_norm.weight`.
    pub post_attention_norm: QuantizedTensorRef,
    /// The MoE FFN.
    pub ffn: Qwen35MoeFfn,
}

/// One decoder block of a `qwen35moe` model.
#[derive(Clone, Debug)]
pub enum Qwen35MoeLayer {
    /// Gated `DeltaNet` block.
    DeltaNet(Qwen35MoeDeltaNetLayer),
    /// Full-attention block.
    Attention(Qwen35MoeAttentionLayer),
}

fn refuse(reason: String) -> RealizarError {
    RealizarError::InvalidShape { reason }
}

/// Read `qwen35moe.{suffix}` as a non-negative integer of any GGUF integer type.
/// Absent is `Ok(None)`; a non-integer or negative value is refused by name.
fn meta_integer(model: &GGUFModel, suffix: &str) -> Result<Option<usize>> {
    let key = arch_key(QWEN35MOE_ARCH, suffix);
    let Some(v) = model.metadata.get(&key) else {
        return Ok(None);
    };
    let n = match v {
        GGUFValue::UInt8(x) => Some(u64::from(*x)),
        GGUFValue::UInt16(x) => Some(u64::from(*x)),
        GGUFValue::UInt32(x) => Some(u64::from(*x)),
        GGUFValue::UInt64(x) => Some(*x),
        GGUFValue::Int8(x) => u64::try_from(*x).ok(),
        GGUFValue::Int16(x) => u64::try_from(*x).ok(),
        GGUFValue::Int32(x) => u64::try_from(*x).ok(),
        GGUFValue::Int64(x) => u64::try_from(*x).ok(),
        _ => None,
    };
    n.and_then(|n| usize::try_from(n).ok())
        .map(Some)
        .ok_or_else(|| {
            refuse(format!(
                "qwen35moe loader: {key} must be a non-negative integer, got {v:?}"
            ))
        })
}

/// Read a required `qwen35moe.{suffix}`; absence is refused by name, never defaulted.
fn required_integer(model: &GGUFModel, suffix: &str) -> Result<usize> {
    meta_integer(model, suffix)?.ok_or_else(|| {
        refuse(format!(
            "qwen35moe loader: {} is missing from the GGUF metadata; refusing to guess",
            arch_key(QWEN35MOE_ARCH, suffix)
        ))
    })
}

/// Parse and validate the `qwen35moe.*` hyper-parameters. Fail-closed.
///
/// # Errors
/// The architecture is not `qwen35moe`; a required key is missing or not a
/// non-negative integer; `block_count == 0`; `nextn_predict_layers >= block_count`;
/// `full_attention_interval`, `expert_count` or `expert_used_count` is 0; or
/// `expert_used_count > expert_count`.
pub fn parse_qwen35moe_meta(model: &GGUFModel) -> Result<Qwen35MoeMeta> {
    let arch = model.architecture();
    if arch != Some(QWEN35MOE_ARCH) {
        return Err(refuse(format!(
            "qwen35moe loader: general.architecture is {}, expected {QWEN35MOE_ARCH}",
            arch.unwrap_or("<none>")
        )));
    }
    let block_count = required_integer(model, "block_count")?;
    let nextn = meta_integer(model, "nextn_predict_layers")?.unwrap_or(0);
    let full_attention_interval = required_integer(model, "full_attention_interval")?;
    let expert_count = required_integer(model, "expert_count")?;
    let expert_used_count = required_integer(model, "expert_used_count")?;
    check_hyper_parameters(
        block_count,
        nextn,
        full_attention_interval,
        expert_count,
        expert_used_count,
    )?;

    Ok(Qwen35MoeMeta {
        block_count,
        nextn_predict_layers: nextn,
        decoder_layers: block_count - nextn,
        full_attention_interval,
        expert_count,
        expert_used_count,
    })
}

/// Refuse zero or mutually inconsistent hyper-parameters, each by name.
fn check_hyper_parameters(
    block_count: usize,
    nextn: usize,
    full_attention_interval: usize,
    expert_count: usize,
    expert_used_count: usize,
) -> Result<()> {
    let zero = |key: &str| refuse(format!("qwen35moe loader: {key} must be > 0"));
    if block_count == 0 {
        return Err(zero("block_count"));
    }
    // The decoder stack is pre-sized from block_count, so an untrusted header value is capped by name.
    const MAX_BLOCK_COUNT: usize = 4096;
    if block_count > MAX_BLOCK_COUNT {
        return Err(refuse(format!(
            "qwen35moe loader: block_count {block_count} exceeds the {MAX_BLOCK_COUNT} limit (corrupted header?)"
        )));
    }
    if nextn >= block_count {
        return Err(refuse(format!(
            "qwen35moe loader: nextn_predict_layers {nextn} >= block_count {block_count}; \
             no decoder layer is left"
        )));
    }
    if full_attention_interval == 0 {
        return Err(zero("full_attention_interval"));
    }
    if expert_count == 0 {
        return Err(zero("expert_count"));
    }
    if expert_used_count == 0 {
        return Err(zero("expert_used_count"));
    }
    if expert_used_count > expert_count {
        return Err(refuse(format!(
            "qwen35moe loader: expert_used_count {expert_used_count} > expert_count {expert_count}"
        )));
    }
    Ok(())
}

fn tensor(
    model: &GGUFModel,
    data: &[u8],
    layer: usize,
    suffix: &str,
) -> Result<QuantizedTensorRef> {
    QuantizedGGUFTransformer::get_tensor_ref(model, data, &format!("blk.{layer}.{suffix}"))
}

fn load_ffn(model: &GGUFModel, data: &[u8], layer: usize) -> Result<Qwen35MoeFfn> {
    Ok(Qwen35MoeFfn {
        ffn_gate_inp: tensor(model, data, layer, "ffn_gate_inp.weight")?,
        ffn_gate_exps: tensor(model, data, layer, "ffn_gate_exps.weight")?,
        ffn_up_exps: tensor(model, data, layer, "ffn_up_exps.weight")?,
        ffn_down_exps: tensor(model, data, layer, "ffn_down_exps.weight")?,
        ffn_gate_shexp: tensor(model, data, layer, "ffn_gate_shexp.weight")?,
        ffn_up_shexp: tensor(model, data, layer, "ffn_up_shexp.weight")?,
        ffn_down_shexp: tensor(model, data, layer, "ffn_down_shexp.weight")?,
        ffn_gate_inp_shexp: tensor(model, data, layer, "ffn_gate_inp_shexp.weight")?,
    })
}

fn load_deltanet_layer(
    model: &GGUFModel,
    data: &[u8],
    layer: usize,
) -> Result<Qwen35MoeDeltaNetLayer> {
    Ok(Qwen35MoeDeltaNetLayer {
        attn_norm: tensor(model, data, layer, "attn_norm.weight")?,
        attn_qkv: tensor(model, data, layer, "attn_qkv.weight")?,
        attn_gate: tensor(model, data, layer, "attn_gate.weight")?,
        ssm_alpha: tensor(model, data, layer, "ssm_alpha.weight")?,
        ssm_beta: tensor(model, data, layer, "ssm_beta.weight")?,
        ssm_a: tensor(model, data, layer, "ssm_a")?,
        ssm_dt_bias: tensor(model, data, layer, "ssm_dt.bias")?,
        ssm_conv1d_weight: tensor(model, data, layer, "ssm_conv1d.weight")?,
        ssm_norm_weight: tensor(model, data, layer, "ssm_norm.weight")?,
        ssm_out: tensor(model, data, layer, "ssm_out.weight")?,
        post_attention_norm: tensor(model, data, layer, "post_attention_norm.weight")?,
        ffn: load_ffn(model, data, layer)?,
    })
}

fn load_attention_layer(
    model: &GGUFModel,
    data: &[u8],
    layer: usize,
) -> Result<Qwen35MoeAttentionLayer> {
    Ok(Qwen35MoeAttentionLayer {
        attn_norm: tensor(model, data, layer, "attn_norm.weight")?,
        attn_q: tensor(model, data, layer, "attn_q.weight")?,
        attn_k: tensor(model, data, layer, "attn_k.weight")?,
        attn_v: tensor(model, data, layer, "attn_v.weight")?,
        attn_q_norm: tensor(model, data, layer, "attn_q_norm.weight")?,
        attn_k_norm: tensor(model, data, layer, "attn_k_norm.weight")?,
        attn_output: tensor(model, data, layer, "attn_output.weight")?,
        post_attention_norm: tensor(model, data, layer, "post_attention_norm.weight")?,
        ffn: load_ffn(model, data, layer)?,
    })
}

/// Load the decoder stack of a `qwen35moe` model.
///
/// Reads `meta.decoder_layers` blocks; block `i` is full attention when
/// `(i + 1) % full_attention_interval == 0`, Gated `DeltaNet` otherwise. Every block
/// carries an MoE FFN. Trailing MTP blocks are never read as decoder layers.
///
/// # Errors
/// Any [`parse_qwen35moe_meta`] refusal, or a layer tensor the file does not carry.
pub fn load_qwen35moe_layers(
    model: &GGUFModel,
    data: &[u8],
) -> Result<(Qwen35MoeMeta, Vec<Qwen35MoeLayer>)> {
    let meta = parse_qwen35moe_meta(model)?;
    let mut layers = Vec::with_capacity(meta.decoder_layers);
    for i in 0..meta.decoder_layers {
        let layer = if (i + 1) % meta.full_attention_interval == 0 {
            Qwen35MoeLayer::Attention(load_attention_layer(model, data, i)?)
        } else {
            Qwen35MoeLayer::DeltaNet(load_deltanet_layer(model, data, i)?)
        };
        layers.push(layer);
    }
    Ok((meta, layers))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DELTANET_TENSORS: &[&str] = &[
        "attn_norm.weight",
        "attn_qkv.weight",
        "attn_gate.weight",
        "ssm_alpha.weight",
        "ssm_beta.weight",
        "ssm_a",
        "ssm_dt.bias",
        "ssm_conv1d.weight",
        "ssm_norm.weight",
        "ssm_out.weight",
        "post_attention_norm.weight",
    ];

    const ATTENTION_TENSORS: &[&str] = &[
        "attn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "attn_output.weight",
        "post_attention_norm.weight",
    ];

    const MOE_TENSORS: &[&str] = &[
        "ffn_gate_inp.weight",
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
        "ffn_gate_inp_shexp.weight",
    ];

    /// (key, GGUF value type id, little-endian value bytes)
    type Kv = (String, u32, Vec<u8>);

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn kv_u32(key: &str, v: u32) -> Kv {
        (key.to_string(), 4, v.to_le_bytes().to_vec())
    }

    fn kv_str(key: &str, v: &str) -> Kv {
        let mut bytes = Vec::new();
        put_str(&mut bytes, v);
        (key.to_string(), 8, bytes)
    }

    /// Base metadata: block_count 3, interval 2, 4 experts, 2 used, no nextn.
    fn base_kvs(arch: &str) -> Vec<Kv> {
        vec![
            kv_str("general.architecture", arch),
            kv_u32("qwen35moe.block_count", 3),
            kv_u32("qwen35moe.full_attention_interval", 2),
            kv_u32("qwen35moe.expert_count", 4),
            kv_u32("qwen35moe.expert_used_count", 2),
        ]
    }

    /// Replace `key` with `val` (or remove it when `val` is `None`).
    fn with_kv(mut kvs: Vec<Kv>, key: &str, val: Option<Kv>) -> Vec<Kv> {
        kvs.retain(|(k, _, _)| k != key);
        kvs.extend(val);
        kvs
    }

    /// Tensor names in file order: blk.0 DeltaNet+MoE, blk.1 attention+MoE, blk.2 MTP.
    fn tensor_names(skip: Option<&str>) -> Vec<String> {
        let mut names = Vec::new();
        for (blk, attn) in [(0, DELTANET_TENSORS), (1, ATTENTION_TENSORS)] {
            for s in attn.iter().chain(MOE_TENSORS.iter()) {
                names.push(format!("blk.{blk}.{s}"));
            }
        }
        names.push("blk.2.nextn.eh_proj.weight".to_string());
        names.retain(|n| Some(n.as_str()) != skip);
        names
    }

    /// In-memory GGUF v3: every tensor is F32 x 8 at a 32-byte stride.
    fn gguf(kvs: &[Kv], skip: Option<&str>) -> Vec<u8> {
        const ELEMS: u64 = 8;
        let names = tensor_names(skip);
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(names.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (key, ty, bytes) in kvs {
            put_str(&mut out, key);
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(bytes);
        }
        for (i, name) in names.iter().enumerate() {
            put_str(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&ELEMS.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&((i as u64) * ELEMS * 4).to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.resize(out.len() + names.len() * (ELEMS as usize) * 4, 0);
        out
    }

    /// The refusal message of a file that must not load.
    fn refusal(data: &[u8]) -> String {
        let model = GGUFModel::from_bytes(data).expect("synthetic GGUF parses");
        load_qwen35moe_layers(&model, data)
            .expect_err("the loader must refuse this file")
            .to_string()
    }

    #[test]
    fn positive_hybrid_moe_load_skips_the_mtp_block() {
        let kvs = with_kv(
            base_kvs(QWEN35MOE_ARCH),
            "qwen35moe.nextn_predict_layers",
            Some(kv_u32("qwen35moe.nextn_predict_layers", 1)),
        );
        let data = gguf(&kvs, None);
        let model = GGUFModel::from_bytes(&data).expect("synthetic GGUF parses");
        let (meta, layers) = load_qwen35moe_layers(&model, &data).expect("hybrid MoE loads");

        assert_eq!(
            meta,
            Qwen35MoeMeta {
                block_count: 3,
                nextn_predict_layers: 1,
                decoder_layers: 2,
                full_attention_interval: 2,
                expert_count: 4,
                expert_used_count: 2,
            }
        );
        assert_eq!(layers.len(), 2, "block_count 3 - nextn 1 decoder layers");

        // Tensor offsets follow file order at a 32-byte stride, so every named
        // tensor resolves to its own entry in the list.
        let names = tensor_names(None);
        let at = |name: &str| {
            names
                .iter()
                .position(|n| n == name)
                .expect("fixture lists the tensor")
                * 32
        };

        let Qwen35MoeLayer::DeltaNet(delta) = &layers[0] else {
            panic!("block 0 must be DeltaNet with interval 2");
        };
        let base = delta.attn_norm.offset;
        assert_eq!(delta.attn_qkv.offset - base, at("blk.0.attn_qkv.weight"));
        assert_eq!(delta.ssm_a.offset - base, at("blk.0.ssm_a"));
        assert_eq!(delta.ssm_dt_bias.offset - base, at("blk.0.ssm_dt.bias"));
        assert_eq!(
            delta.ffn.ffn_down_exps.offset - base,
            at("blk.0.ffn_down_exps.weight")
        );
        assert_eq!(
            delta.ffn.ffn_gate_inp_shexp.offset - base,
            at("blk.0.ffn_gate_inp_shexp.weight")
        );
        assert_eq!(delta.ffn.ffn_gate_inp_shexp.num_elements, 8);

        let Qwen35MoeLayer::Attention(attn) = &layers[1] else {
            panic!("block 1 must be full attention with interval 2");
        };
        assert_eq!(
            attn.attn_output.offset - base,
            at("blk.1.attn_output.weight")
        );
        assert_eq!(
            attn.ffn.ffn_up_exps.offset - base,
            at("blk.1.ffn_up_exps.weight")
        );
        assert_eq!(
            attn.ffn.ffn_down_shexp.offset - base,
            at("blk.1.ffn_down_shexp.weight")
        );
    }

    #[test]
    fn refuses_wrong_architecture_and_names_it() {
        for arch in ["qwen35", "llama"] {
            let data = gguf(&base_kvs(arch), None);
            let msg = refusal(&data);
            assert!(
                msg.contains(&format!("is {arch}, expected qwen35moe")),
                "{msg}"
            );
        }
    }

    #[test]
    fn refuses_missing_required_keys_by_name() {
        for key in [
            "qwen35moe.block_count",
            "qwen35moe.expert_count",
            "qwen35moe.expert_used_count",
            "qwen35moe.full_attention_interval",
        ] {
            let data = gguf(&with_kv(base_kvs(QWEN35MOE_ARCH), key, None), None);
            let msg = refusal(&data);
            assert!(msg.contains(&format!("{key} is missing")), "{msg}");
        }
    }

    #[test]
    fn refuses_zero_and_inconsistent_hyper_parameters() {
        let cases: Vec<(Vec<Kv>, &str)> = vec![
            (
                with_kv(
                    base_kvs(QWEN35MOE_ARCH),
                    "qwen35moe.block_count",
                    Some(kv_u32("qwen35moe.block_count", 0)),
                ),
                "block_count must be > 0",
            ),
            (
                with_kv(
                    base_kvs(QWEN35MOE_ARCH),
                    "qwen35moe.full_attention_interval",
                    Some(kv_u32("qwen35moe.full_attention_interval", 0)),
                ),
                "full_attention_interval must be > 0",
            ),
            (
                with_kv(
                    base_kvs(QWEN35MOE_ARCH),
                    "qwen35moe.expert_count",
                    Some(kv_u32("qwen35moe.expert_count", 0)),
                ),
                "expert_count must be > 0",
            ),
            (
                with_kv(
                    base_kvs(QWEN35MOE_ARCH),
                    "qwen35moe.expert_used_count",
                    Some(kv_u32("qwen35moe.expert_used_count", 0)),
                ),
                "expert_used_count must be > 0",
            ),
            (
                with_kv(
                    base_kvs(QWEN35MOE_ARCH),
                    "qwen35moe.expert_used_count",
                    Some(kv_u32("qwen35moe.expert_used_count", 5)),
                ),
                "expert_used_count 5 > expert_count 4",
            ),
            (
                with_kv(
                    base_kvs(QWEN35MOE_ARCH),
                    "qwen35moe.nextn_predict_layers",
                    Some(kv_u32("qwen35moe.nextn_predict_layers", 3)),
                ),
                "nextn_predict_layers 3 >= block_count 3",
            ),
        ];
        for (kvs, expected) in cases {
            let msg = refusal(&gguf(&kvs, None));
            assert!(msg.contains(expected), "expected `{expected}` in: {msg}");
        }
    }

    #[test]
    fn refuses_float_nextn_predict_layers() {
        let kvs = with_kv(
            base_kvs(QWEN35MOE_ARCH),
            "qwen35moe.nextn_predict_layers",
            Some((
                "qwen35moe.nextn_predict_layers".to_string(),
                6,
                1.0f32.to_le_bytes().to_vec(),
            )),
        );
        let msg = refusal(&gguf(&kvs, None));
        assert!(
            msg.contains("nextn_predict_layers must be a non-negative integer"),
            "{msg}"
        );
    }

    #[test]
    fn refuses_a_missing_moe_tensor_by_name() {
        let data = gguf(
            &with_kv(
                base_kvs(QWEN35MOE_ARCH),
                "qwen35moe.nextn_predict_layers",
                Some(kv_u32("qwen35moe.nextn_predict_layers", 1)),
            ),
            Some("blk.0.ffn_gate_inp_shexp.weight"),
        );
        let msg = refusal(&data);
        assert!(msg.contains("blk.0.ffn_gate_inp_shexp.weight"), "{msg}");
    }
}
