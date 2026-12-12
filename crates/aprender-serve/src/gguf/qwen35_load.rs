#![allow(missing_docs)]
use crate::error::Result;
use crate::gguf::quantized::QuantizedTensorRef;
use crate::gguf::types::GGUFValue;
use crate::gguf::GGUFModel;
use crate::gguf::QuantizedGGUFTransformer;

#[derive(Clone, Debug)]
pub struct Qwen35DeltaNetLayer {
    pub attn_norm: QuantizedTensorRef,
    pub attn_qkv: QuantizedTensorRef,
    pub attn_gate: QuantizedTensorRef,
    pub ssm_alpha: QuantizedTensorRef,
    pub ssm_beta: QuantizedTensorRef,
    pub ssm_a: QuantizedTensorRef,
    pub ssm_dt_bias: QuantizedTensorRef,
    pub ssm_conv1d_weight: QuantizedTensorRef,
    pub ssm_norm_weight: QuantizedTensorRef,
    pub ssm_out: QuantizedTensorRef,
    pub post_attention_norm: QuantizedTensorRef,
    pub ffn_gate: QuantizedTensorRef,
    pub ffn_up: QuantizedTensorRef,
    pub ffn_down: QuantizedTensorRef,
}

#[derive(Clone, Debug)]
pub struct Qwen35AttentionLayer {
    pub attn_norm: QuantizedTensorRef,
    pub attn_q: QuantizedTensorRef,
    pub attn_k: QuantizedTensorRef,
    pub attn_v: QuantizedTensorRef,
    pub attn_q_norm: QuantizedTensorRef,
    pub attn_k_norm: QuantizedTensorRef,
    pub attn_output: QuantizedTensorRef,
    pub post_attention_norm: QuantizedTensorRef,
    pub ffn_gate: QuantizedTensorRef,
    pub ffn_up: QuantizedTensorRef,
    pub ffn_down: QuantizedTensorRef,
}

#[derive(Clone, Debug)]
pub enum Qwen35Layer {
    DeltaNet(Qwen35DeltaNetLayer),
    Attention(Qwen35AttentionLayer),
}

fn as_u32(v: &GGUFValue) -> Option<u32> {
    match v {
        GGUFValue::UInt32(x) => Some(*x),
        _ => None,
    }
}

/// Read `{arch}.{suffix}` — GGUF metadata keys are architecture-prefixed
/// (`qwen35.block_count`, never a bare `block_count`).
///
/// PMAT-3477 (#3346/#3510): this loader used to read the BARE keys and fall back to
/// `24` layers / interval `4`. Both lookups always missed, so every Qwen3.5 file was
/// built with exactly 24 layers. 0.8B and 2B *have* 24 blocks, so they were right by
/// coincidence and the default looked correct; 4B and 9B have 32 and 27B has 48, so
/// their last 8 (resp. 24) blocks were silently dropped and `lm_head` ran on a
/// three-quarters-deep residual stream. That is the whole "near-coherent drift"
/// symptom — the shapes are all consistent, the logits are all finite, and the model
/// is simply not finished. The head mapping was never the second defect.
fn arch_u32(model: &GGUFModel, suffix: &str) -> Option<u32> {
    let arch = model.architecture()?;
    model
        .metadata
        .get(&crate::gguf::keys::arch_key(arch, suffix))
        .and_then(as_u32)
}

/// `{arch}.nextn_predict_layers` as any non-negative GGUF integer; absent is 0.
///
/// # Errors
/// The key is present with a non-integer or negative value.
fn nextn_predict_layers(model: &GGUFModel) -> Result<usize> {
    let Some(arch) = model.architecture() else {
        return Ok(0);
    };
    let key = crate::gguf::keys::arch_key(arch, "nextn_predict_layers");
    let Some(v) = model.metadata.get(&key) else {
        return Ok(0);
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
    n.and_then(|n| usize::try_from(n).ok()).ok_or_else(|| {
        crate::error::RealizarError::InvalidShape {
            reason: format!("Qwen3.5 loader: {key} must be a non-negative integer, got {v:?}"),
        }
    })
}

/// # Errors
/// A missing `{arch}.block_count`, `nextn_predict_layers` that is not a non-negative integer
/// or leaves no decoder layer, or a layer tensor the file does not carry.
pub fn load_qwen35_layers(model: &GGUFModel, data: &[u8]) -> Result<Vec<Qwen35Layer>> {
    let mut layers = Vec::new();
    // Fail closed: a guessed depth is a silently truncated model, not a degraded one.
    let num_layers =
        arch_u32(model, "block_count").ok_or_else(|| crate::error::RealizarError::InvalidShape {
            reason: format!(
                "Qwen3.5 loader: {}.block_count is missing from the GGUF metadata; refusing to \
                 guess the layer count",
                model.architecture().unwrap_or("<no architecture>")
            ),
        })? as usize;
    // GH-7329: `block_count` counts the trailing MTP (nextn) block(s) too (Qwen3.8-27B:
    // block_count 65, nextn_predict_layers 1, `blk.64.*` carries only the MTP tensors).
    // The decoder stack is the first `block_count - nextn_predict_layers` blocks.
    // PR #7356 lane-1 finding 7: any non-negative integer type is read (a UInt64/Int32 key
    // is not 0), a non-integer value is refused, and nextn >= block_count (no decoder layer
    // left) is refused rather than loading an empty stack.
    let nextn = nextn_predict_layers(model)?;
    if nextn > 0 && nextn >= num_layers {
        return Err(crate::error::RealizarError::InvalidShape {
            reason: format!(
                "Qwen3.5 loader: nextn_predict_layers {nextn} >= block_count {num_layers}; \
                 no decoder layer is left"
            ),
        });
    }
    let num_layers = num_layers - nextn;

    let interval = arch_u32(model, "full_attention_interval").unwrap_or(4) as usize;
    // #8601: `(i + 1) % interval` below divides by zero; refuse a zero schedule instead.
    if interval == 0 {
        return Err(crate::error::RealizarError::InvalidShape {
            reason: "Qwen3.5 loader: full_attention_interval must be at least 1, got 0".to_string(),
        });
    }

    for i in 0..num_layers {
        if (i + 1) % interval == 0 {
            // Full attention
            layers.push(Qwen35Layer::Attention(Qwen35AttentionLayer {
                attn_norm: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.attn_norm.weight", i),
                )?,
                attn_q: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.attn_q.weight", i),
                )?,
                attn_k: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.attn_k.weight", i),
                )?,
                attn_v: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.attn_v.weight", i),
                )?,
                attn_q_norm: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.attn_q_norm.weight", i),
                )?,
                attn_k_norm: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.attn_k_norm.weight", i),
                )?,
                attn_output: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.attn_output.weight", i),
                )?,
                post_attention_norm: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.post_attention_norm.weight", i),
                )?,
                ffn_gate: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ffn_gate.weight", i),
                )?,
                ffn_up: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ffn_up.weight", i),
                )?,
                ffn_down: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ffn_down.weight", i),
                )?,
            }));
        } else {
            // DeltaNet
            layers.push(Qwen35Layer::DeltaNet(Qwen35DeltaNetLayer {
                attn_norm: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.attn_norm.weight", i),
                )?,
                attn_qkv: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.attn_qkv.weight", i),
                )?,
                attn_gate: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.attn_gate.weight", i),
                )?,
                ssm_alpha: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ssm_alpha.weight", i),
                )?,
                ssm_beta: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ssm_beta.weight", i),
                )?,
                ssm_a: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ssm_a", i),
                )?,
                ssm_dt_bias: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ssm_dt.bias", i),
                )?,
                ssm_conv1d_weight: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ssm_conv1d.weight", i),
                )?,
                ssm_norm_weight: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ssm_norm.weight", i),
                )?,
                ssm_out: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ssm_out.weight", i),
                )?,
                post_attention_norm: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.post_attention_norm.weight", i),
                )?,
                ffn_gate: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ffn_gate.weight", i),
                )?,
                ffn_up: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ffn_up.weight", i),
                )?,
                ffn_down: QuantizedGGUFTransformer::get_tensor_ref(
                    model,
                    data,
                    &format!("blk.{}.ffn_down.weight", i),
                )?,
            }));
        }
    }

    Ok(layers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qwen35_load_fixture() {
        let fixture_path = std::path::PathBuf::from("/home/noah/models/Qwen3.5-0.8B-Q4_K_M.gguf");
        if !fixture_path.exists() {
            println!("SKIP: {} absent", fixture_path.display());
            return;
        }

        let data = std::fs::read(&fixture_path).expect("failed to read fixture file");
        let model = GGUFModel::from_bytes(&data).expect("failed to load fixture");
        let layers = load_qwen35_layers(&model, &data).expect("failed to extract layers");

        assert_eq!(layers.len(), 24);

        let mut num_full_attn = 0;
        let mut num_delta_net = 0;

        for (i, layer) in layers.iter().enumerate() {
            match layer {
                Qwen35Layer::Attention(attn) => {
                    num_full_attn += 1;
                    assert_eq!((i + 1) % 4, 0);
                    // Check some shapes
                    assert_eq!(attn.attn_q.num_elements, 1024 * 4096);
                    assert_eq!(attn.attn_k.num_elements, 1024 * 512);
                    assert_eq!(attn.attn_v.num_elements, 1024 * 512);
                },
                Qwen35Layer::DeltaNet(delta) => {
                    num_delta_net += 1;
                    assert_ne!((i + 1) % 4, 0);
                    // Check some shapes
                    assert_eq!(delta.attn_qkv.num_elements, 1024 * 6144);
                    assert_eq!(delta.ssm_alpha.num_elements, 1024 * 16);
                    assert_eq!(delta.ssm_conv1d_weight.num_elements, 4 * 6144);
                },
            }
        }

        assert_eq!(num_delta_net, 18);
        assert_eq!(num_full_attn, 6);
    }

    /// PMAT-3477 (#3346/#3510): the depth must come from `{arch}.block_count`, not from a
    /// default.
    ///
    /// `test_qwen35_load_fixture` above cannot see this defect: 0.8B (and 2B) have exactly
    /// 24 blocks, which is the number the old bare-key lookup fell back to, so it passed
    /// while every deeper file was silently truncated. 4B declares 32 and 9B/27B more, so
    /// this is the first case where the fallback and the file disagree. Mutate
    /// `arch_u32(model, "block_count")` back to `model.metadata.get("block_count")` and this
    /// goes RED at 24 != 32; the 0.8B test stays green.
    #[test]
    fn qwen35_layer_count_is_read_from_the_arch_prefixed_block_count() {
        const MODEL_PATH: &str = "/home/noah/models/Qwen3.5-4B-Q4_K_M.gguf";
        if !std::path::Path::new(MODEL_PATH).exists() {
            eprintln!("SKIP: {MODEL_PATH} is absent");
            return;
        }
        let data = std::fs::read(MODEL_PATH).expect("read the 4B GGUF");
        let model = GGUFModel::from_bytes(&data).expect("parse the 4B GGUF");

        let declared = model
            .num_layers()
            .expect("qwen35.block_count is present in the 4B file");
        assert_ne!(
            declared, 24,
            "this file no longer falsifies the 24-layer fallback"
        );

        let layers = load_qwen35_layers(&model, &data).expect("extract the 4B layers");
        assert_eq!(
            layers.len(),
            declared,
            "the loader built {} layers for a {declared}-block file",
            layers.len()
        );

        // The hybrid schedule is (i + 1) % interval, so the last block is a full-attention
        // one: a truncated stack would also end on the wrong kind.
        assert!(
            matches!(layers.last(), Some(Qwen35Layer::Attention(_))),
            "the last block of a 32-block, interval-4 file is a full-attention block"
        );
    }

    // -----------------------------------------------------------------------
    // GH-7329: in-memory GGUF v3 (header + str/u32 KVs + F32 tensors + data)
    // -----------------------------------------------------------------------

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
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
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
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
    ];

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// Two decoder blocks (0 = DeltaNet, 1 = full attention, interval 2) plus one
    /// trailing MTP block `blk.2` that carries only a `nextn.*` tensor, as in the
    /// Qwen3.8-27B file (block_count 65, nextn_predict_layers 1).
    fn gguf_with_mtp_block(nextn_predict_layers: Option<u32>) -> Vec<u8> {
        gguf_with_mtp_block_kv(
            nextn_predict_layers.map(|n| (4, n.to_le_bytes().to_vec())),
            2,
        )
    }

    /// `nextn`: (GGUF value type id, little-endian value bytes) of `nextn_predict_layers`.
    /// `interval`: the `full_attention_interval` value written to the header.
    fn gguf_with_mtp_block_kv(nextn: Option<(u32, Vec<u8>)>, interval: u32) -> Vec<u8> {
        const ELEMS: u64 = 8; // F32 x 8 = 32 bytes, keeps every offset 32-aligned
        let mut tensors: Vec<String> = Vec::new();
        tensors.extend(DELTANET_TENSORS.iter().map(|t| format!("blk.0.{t}")));
        tensors.extend(ATTENTION_TENSORS.iter().map(|t| format!("blk.1.{t}")));
        tensors.push("blk.2.nextn.eh_proj.weight".to_string());

        let mut kvs: Vec<(&str, Option<&str>, (u32, Vec<u8>))> = vec![
            ("general.architecture", Some("qwen35"), (0, vec![])),
            ("qwen35.block_count", None, (4, 3u32.to_le_bytes().to_vec())),
            (
                "qwen35.full_attention_interval",
                None,
                (4, interval.to_le_bytes().to_vec()),
            ),
        ];
        if let Some(kv) = nextn {
            kvs.push(("qwen35.nextn_predict_layers", None, kv));
        }

        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (key, s, n) in &kvs {
            put_str(&mut out, key);
            match s {
                Some(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    put_str(&mut out, s);
                },
                None => {
                    out.extend_from_slice(&n.0.to_le_bytes());
                    out.extend_from_slice(&n.1);
                },
            }
        }
        for (i, name) in tensors.iter().enumerate() {
            put_str(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&ELEMS.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // F32
            out.extend_from_slice(&((i as u64) * ELEMS * 4).to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.resize(out.len() + tensors.len() * (ELEMS as usize) * 4, 0);
        out
    }

    /// GH-7329: `block_count` includes the MTP (nextn) block, which has no decoder
    /// tensors. Remove the `nextn_predict_layers` subtraction in `load_qwen35_layers`
    /// and this goes RED with "Tensor 'blk.2.attn_norm.weight' not found".
    #[test]
    fn qwen35_nextn_mtp_block_is_not_loaded_as_a_decoder_layer() {
        let data = gguf_with_mtp_block(Some(1));
        let model = GGUFModel::from_bytes(&data).expect("synthetic GGUF parses");
        let layers = load_qwen35_layers(&model, &data)
            .expect("the MTP block must not be read as a decoder layer");
        assert_eq!(layers.len(), 2, "block_count 3 - nextn_predict_layers 1");
        assert!(matches!(layers[0], Qwen35Layer::DeltaNet(_)));
        assert!(matches!(layers[1], Qwen35Layer::Attention(_)));
    }

    /// PR #7356 lane-1 finding 7: nextn == block_count used to load `Ok(vec![])`.
    #[test]
    fn qwen35_nextn_equal_to_block_count_is_refused() {
        let data = gguf_with_mtp_block(Some(3));
        let model = GGUFModel::from_bytes(&data).expect("synthetic GGUF parses");
        let err = load_qwen35_layers(&model, &data).expect_err("no decoder layer left");
        assert!(
            err.to_string()
                .contains("nextn_predict_layers 3 >= block_count 3"),
            "{err}"
        );
    }

    /// PR #7356 lane-1 finding 7: a UInt64/Int32 key used to read as 0 (then blk.2 failed
    /// as a decoder layer); a float is refused by name.
    #[test]
    fn qwen35_nextn_is_read_from_any_integer_type() {
        for kv in [
            (10, 1u64.to_le_bytes().to_vec()),
            (5, 1i32.to_le_bytes().to_vec()),
        ] {
            let data = gguf_with_mtp_block_kv(Some(kv.clone()), 2);
            let model = GGUFModel::from_bytes(&data).expect("synthetic GGUF parses");
            let layers = load_qwen35_layers(&model, &data).expect("an integer nextn reads as 1");
            assert_eq!(layers.len(), 2, "type {}", kv.0);
        }
        let data = gguf_with_mtp_block_kv(Some((6, 1.0f32.to_le_bytes().to_vec())), 2);
        let model = GGUFModel::from_bytes(&data).expect("synthetic GGUF parses");
        let err = load_qwen35_layers(&model, &data).expect_err("float refused");
        assert!(
            err.to_string().contains("nextn_predict_layers must be"),
            "{err}"
        );
    }

    /// #8601: interval 0 divided by zero (panic). It must be refused by name; 1 and 4 must
    /// not be refused by the interval (this fixture lacks their tensors, so they fail later).
    #[test]
    fn qwen35_full_attention_interval_zero_is_refused_not_a_panic() {
        let nextn = Some((4, 1u32.to_le_bytes().to_vec()));
        let data = gguf_with_mtp_block_kv(nextn.clone(), 0);
        let model = GGUFModel::from_bytes(&data).expect("synthetic GGUF parses");
        let err = load_qwen35_layers(&model, &data).expect_err("interval 0 is refused");
        assert!(
            matches!(err, crate::error::RealizarError::InvalidShape { .. }),
            "{err}"
        );
        assert!(err.to_string().contains("full_attention_interval"), "{err}");
        for interval in [1, 4] {
            let data = gguf_with_mtp_block_kv(nextn.clone(), interval);
            let model = GGUFModel::from_bytes(&data).expect("synthetic GGUF parses");
            let refused = load_qwen35_layers(&model, &data)
                .err()
                .is_some_and(|e| e.to_string().contains("full_attention_interval"));
            assert!(!refused, "interval {interval} must not be refused");
        }
    }

    /// Without the key the loader still reads every block, so the same file fails
    /// closed on the MTP block instead of being silently truncated.
    #[test]
    fn qwen35_without_nextn_key_reads_every_block() {
        let data = gguf_with_mtp_block(None);
        let model = GGUFModel::from_bytes(&data).expect("synthetic GGUF parses");
        let err = load_qwen35_layers(&model, &data).expect_err("blk.2 has no decoder tensors");
        assert!(
            err.to_string().contains("blk.2.attn_norm.weight"),
            "unexpected error: {err}"
        );
    }
}
