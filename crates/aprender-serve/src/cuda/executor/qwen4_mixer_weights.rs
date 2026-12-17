//! QWEN4-001 P2-1 (#8079): streaming CUDA upload for Qwen4 GDN and QSA layer mixer weights.

use super::qwen4_weights::{
    upload_chunked, validate_tensor_spec, Qwen4DeviceTensor, Qwen4WeightDtype, STREAM_CHUNK_BYTES,
};
use super::*;
use crate::gguf::qwen4_split_reader::Qwen4SplitReader;
use std::collections::BTreeMap;

/// Exact `blk.{layer}.<suffix>` tensor suffixes required for a Qwen4 recurrent (GDN) mixer layer.
pub const QWEN4_GDN_SUFFIXES: &[&str] = &[
    "attn_qkv_gate.weight",
    "ssm_beta_alpha.weight",
    "ssm_dt.bias",
    "ssm_a",
    "ssm_conv1d.weight",
    "ssm_norm.weight",
    "ssm_out.weight",
];

/// Exact `blk.{layer}.<suffix>` tensor suffixes required for a Qwen4 sparse-attention (QSA) layer.
pub const QWEN4_QSA_SUFFIXES: &[&str] = &[
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "indexer.q_proj.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.k_norm.weight",
];

/// Device-resident mixer weights for one Qwen4 decoder layer (either recurrent GDN or QSA).
pub enum Qwen4MixerDeviceWeights {
    /// Gated DeltaNet recurrent mixer tensors keyed by `blk.{layer}.<suffix>` suffix.
    Gdn(BTreeMap<String, Qwen4DeviceTensor>),
    /// Query-Sparse Attention + indexer tensors keyed by `blk.{layer}.<suffix>` suffix.
    Qsa(BTreeMap<String, Qwen4DeviceTensor>),
}

/// Planned upload entry: `(suffix, native_dtype, dims, byte_len)`.
pub type MixerUploadEntry = (String, Qwen4WeightDtype, Vec<u64>, usize);

/// Validate every required GDN or QSA mixer tensor for `layer` before any CUDA allocation.
pub fn plan_mixer_layer_upload(
    reader: &Qwen4SplitReader,
    layer: usize,
    is_recurrent: bool,
) -> Result<Vec<MixerUploadEntry>, GpuError> {
    let suffixes = if is_recurrent {
        QWEN4_GDN_SUFFIXES
    } else {
        QWEN4_QSA_SUFFIXES
    };
    let mut plan = Vec::with_capacity(suffixes.len());
    for &suffix in suffixes {
        let full_name = format!("blk.{layer}.{suffix}");
        let loc = reader
            .locate(&full_name)
            .ok_or_else(|| GpuError::InvalidParameter(format!("{full_name}: missing tensor")))?;
        let (dtype, total) = validate_tensor_spec(&full_name, loc.qtype, &loc.dims, loc.byte_len)?;
        plan.push((suffix.to_string(), dtype, loc.dims.clone(), total));
    }
    Ok(plan)
}

impl CudaExecutor {
    /// Stream one Qwen4 layer's GDN or QSA mixer weights from `reader` onto CUDA device buffers.
    pub fn upload_qwen4_mixer_layer(
        &mut self,
        reader: &Qwen4SplitReader,
        layer: usize,
        is_recurrent: bool,
    ) -> Result<Qwen4MixerDeviceWeights, GpuError> {
        let plan = plan_mixer_layer_upload(reader, layer, is_recurrent)?;
        let mut tensors = BTreeMap::new();
        for (suffix, _, _, _) in plan {
            let full_name = format!("blk.{layer}.{suffix}");
            let dev = upload_chunked(self, reader, &full_name, STREAM_CHUNK_BYTES)?;
            tensors.insert(suffix, dev);
        }
        if is_recurrent {
            Ok(Qwen4MixerDeviceWeights::Gdn(tensors))
        } else {
            Ok(Qwen4MixerDeviceWeights::Qsa(tensors))
        }
    }
}

#[cfg(test)]
#[path = "qwen4_mixer_weights_tests.rs"]
mod tests;
