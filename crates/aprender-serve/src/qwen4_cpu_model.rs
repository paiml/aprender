//! QWEN4-001 P1 (#8079): bridges [`Qwen4SplitReader`] shard-0 metadata and [`Qwen4ExpGgufMeta`]
//! into [`LayerConfig`] under the MVP-1 context bound.

use crate::gguf::qwen4_split_reader::{metadata_u64, Qwen4SplitReader};
use crate::gguf::qwen4exp_load::Qwen4ExpGgufMeta;
use crate::gguf::GGUFValue;
use crate::qwen4_exp_attn::{AttentionShape, IndexerShape, OpResult};
use crate::qwen4_layer_cpu::{GdnDims, LayerConfig};
use crate::qwen4_p1_state::{MVP1_STATE_MAX_CTX, QWEN4_MAX_CTX_32K};
use std::collections::HashMap;

const EPS_KEY: &str = "qwen4exp.attention.layer_norm_rms_epsilon";
const RATIO_KEY: &str = "qwen4exp.attention.compress_ratios";

fn md_pos_f64(md: &HashMap<String, GGUFValue>, key: &str) -> OpResult<f64> {
    let v = match md.get(key) {
        Some(GGUFValue::Float32(x)) => f64::from(*x),
        Some(GGUFValue::Float64(x)) => *x,
        _ => return Err(format!("missing or non-float key {key}")),
    };
    (v.is_finite() && v > 0.0)
        .then_some(v)
        .ok_or_else(|| format!("{key}: must be positive finite, got {v}"))
}

fn parse_ratio(md: &HashMap<String, GGUFValue>) -> OpResult<usize> {
    match md.get(RATIO_KEY) {
        None => Ok(4),
        Some(GGUFValue::Array(xs)) => {
            let vals: Vec<u64> = xs
                .iter()
                .map(|v| metadata_u64(RATIO_KEY, v).map_err(|e| e.to_string()))
                .collect::<OpResult<_>>()?;
            vals.into_iter().find(|&r| r > 0).map_or(Ok(4), |r| {
                usize::try_from(r).map_err(|_| format!("{RATIO_KEY}: {r}"))
            })
        },
        _ => Err(format!("{RATIO_KEY} is not an array")),
    }
}

fn parse_rope_eps(md: &HashMap<String, GGUFValue>, head_dim: u64) -> OpResult<(f64, usize, f32)> {
    let theta = md_pos_f64(md, "qwen4exp.rope.freq_base")?;
    let eps = md_pos_f64(md, EPS_KEY)? as f32;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(format!("{EPS_KEY} underflows f32"));
    }
    let rk = "qwen4exp.rope.dimension_count";
    let rv = md.get(rk).ok_or_else(|| format!("missing key {rk}"))?;
    let rdim = metadata_u64(rk, rv).map_err(|e| e.to_string())?;
    (rdim > 0 && rdim % 2 == 0 && rdim <= head_dim)
        .then_some((theta, rdim as usize, eps))
        .ok_or_else(|| format!("rope_dim {rdim} invalid (head_dim {head_dim})"))
}

/// Validated runtime configuration extracted from a `qwen4exp` split GGUF header.
#[derive(Clone)]
pub struct Qwen4CpuModelConfig {
    /// Parsed `qwen4exp.*` header metadata.
    pub meta: Qwen4ExpGgufMeta,
    /// Per-layer execution shape for [`crate::qwen4_layer_cpu::layer_step`].
    pub layer: LayerConfig,
    /// Maximum context tokens permitted (`1..=2048` in MVP-1).
    pub max_ctx: usize,
}

impl Qwen4CpuModelConfig {
    /// Extracts runtime configuration from an opened [`Qwen4SplitReader`] (MVP-1 bound).
    pub fn from_reader(r: &Qwen4SplitReader, max_ctx: usize) -> OpResult<Self> {
        Self::from_reader_with_ctx_limit(r, max_ctx, MVP1_STATE_MAX_CTX)
    }

    /// Extracts runtime configuration from an opened [`Qwen4SplitReader`] allowing up to
    /// [`QWEN4_MAX_CTX_32K`] (32,768) tokens (#8079 P4a).
    pub fn from_reader_32k(r: &Qwen4SplitReader, max_ctx: usize) -> OpResult<Self> {
        Self::from_reader_with_ctx_limit(r, max_ctx, QWEN4_MAX_CTX_32K)
    }

    /// Extracts runtime configuration from an opened [`Qwen4SplitReader`] bounded by
    /// `max_allowed_ctx` (`1..=QWEN4_MAX_CTX_32K`).
    pub fn from_reader_with_ctx_limit(
        r: &Qwen4SplitReader,
        max_ctx: usize,
        max_allowed_ctx: usize,
    ) -> OpResult<Self> {
        let dims = r.locate("token_embd.weight").map(|l| l.dims.as_slice());
        Self::from_metadata_with_ctx_limit(r.metadata(), dims, max_ctx, max_allowed_ctx)
    }

    /// Extracts runtime configuration from GGUF metadata and `token_embd.weight` dims (MVP-1 bound).
    pub fn from_metadata(
        md: &HashMap<String, GGUFValue>,
        dims: Option<&[u64]>,
        max_ctx: usize,
    ) -> OpResult<Self> {
        Self::from_metadata_with_ctx_limit(md, dims, max_ctx, MVP1_STATE_MAX_CTX)
    }

    /// Extracts runtime configuration from GGUF metadata bounded by `max_allowed_ctx`
    /// (`1..=QWEN4_MAX_CTX_32K`).
    pub fn from_metadata_with_ctx_limit(
        md: &HashMap<String, GGUFValue>,
        dims: Option<&[u64]>,
        max_ctx: usize,
        max_allowed_ctx: usize,
    ) -> OpResult<Self> {
        if !(1..=QWEN4_MAX_CTX_32K).contains(&max_allowed_ctx) {
            return Err(format!(
                "max_allowed_ctx {max_allowed_ctx} not in 1..={QWEN4_MAX_CTX_32K}"
            ));
        }
        if !(1..=max_allowed_ctx).contains(&max_ctx) {
            return Err(format!("max_ctx {max_ctx} not in 1..={max_allowed_ctx}"));
        }
        let m = Qwen4ExpGgufMeta::from_metadata(md, dims).map_err(|e| e.to_string())?;
        if m.n_ff_exp != m.n_ff_shexp || m.head_dim != m.value_dim {
            return Err("asymmetric FFN or attention key/value dims unsupported".into());
        }
        let (rope_theta, rope_dim, eps) = parse_rope_eps(md, m.head_dim)?;
        // Every meta scalar is validated <= MAX_HEADER_VALUE (2^20), so usize casts are exact.
        let layer = LayerConfig {
            attn: AttentionShape {
                n_heads: m.n_head as usize,
                n_kv: m.n_head_kv as usize,
                head_dim: m.head_dim as usize,
                indexer: IndexerShape {
                    hidden: m.n_embd as usize,
                    n_heads: m.indexer_n_head as usize,
                    head_dim: m.indexer_head_dim as usize,
                    budget: m.indexer_top_k as usize,
                    ratio: parse_ratio(md)?,
                    eps,
                },
            },
            gdn: GdnDims {
                num_k_heads: m.ssm_n_group as usize,
                num_v_heads: m.ssm_dt_rank as usize,
                head_k_dim: m.ssm_d_state as usize,
                head_v_dim: m.ssm_d_state as usize,
                conv_kernel: m.ssm_d_conv as usize,
            },
            hc_count: m.hc_count as usize,
            hc_lowrank: m.hc_low_rank as usize,
            rope_dim,
            rope_theta,
            num_experts: m.n_expert as usize,
            top_k: m.n_expert_used as usize,
            expert_ffn: m.n_ff_exp as usize,
        };
        Ok(Self {
            meta: m,
            layer,
            max_ctx,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GGUFValue::{Array, Float32, Float64, String as GStr, UInt32};

    #[test]
    fn builds_layer_config_and_refuses_bad_ctx_rope_eps_and_dims() {
        let (fk, dk) = ("qwen4exp.rope.freq_base", "qwen4exp.rope.dimension_count");
        let mut md = HashMap::from([
            ("general.architecture".into(), GStr("qwen4exp".into())),
            (fk.into(), Float32(1e7)),
            (EPS_KEY.into(), Float32(1e-6)),
            (RATIO_KEY.into(), Array(vec![UInt32(0), UInt32(4)])),
        ]);
        let keys = "block_count=4 embedding_length=32 attention.head_count=2 \
            attention.head_count_kv=1 attention.key_length=8 attention.value_length=8 \
            rope.dimension_count=4 expert_count=4 expert_used_count=2 ssm.conv_kernel=4 \
            expert_feed_forward_length=8 expert_shared_feed_forward_length=8 ssm.inner_size=16 \
            ssm.state_size=4 ssm.time_step_rank=4 ssm.group_count=2 hyper_connection.count=4 \
            hyper_connection.low_rank=16 attention.indexer.head_count=2 \
            attention.indexer.key_length=4 attention.indexer.top_k=16";
        for (k, v) in keys.split_whitespace().map(|s| s.split_once('=').unwrap()) {
            md.insert(format!("qwen4exp.{k}"), UInt32(v.parse().unwrap()));
        }
        let go = |m: &_, ctx| Qwen4CpuModelConfig::from_metadata(m, Some(&[64, 32]), ctx);
        let l = go(&md, 2048).unwrap().layer;
        assert_eq!((l.rope_dim, l.rope_theta), (4, 1e7));
        assert_eq!(l.attn.indexer.ratio, 4);
        assert!(go(&md, 0).err().unwrap().contains("max_ctx"));
        assert!(go(&md, 2049).err().unwrap().contains("max_ctx"));
        let chk = |k: &str, v: GGUFValue, want: &str| {
            let mut m = md.clone();
            m.insert(k.into(), v);
            assert!(go(&m, 16).err().unwrap().contains(want), "{k}");
        };
        chk(fk, Float32(f32::NAN), "finite");
        chk(EPS_KEY, Float64(1e-50), "underflows");
        chk(dk, UInt32(3), "rope_dim");
        chk(dk, UInt32(10), "rope_dim");
        chk(RATIO_KEY, UInt32(4), "compress_ratios");
        md.remove(fk);
        assert!(go(&md, 16).err().unwrap().contains("rope.freq_base"));
    }
}
