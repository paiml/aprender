//! `qwen4_exp` (Qwen 4 preview architecture) — S1 of paiml/aprender#7169.
//!
//! RECOGNISE and load as METADATA only. No forward exists for the new ops, so
//! every inference entry refuses BY NAME ([`refusal_reason`]) instead of
//! running a Qwen3.5-shaped forward over weights it cannot interpret.
//!
//! Source of the key list: `Qwen/Qwen3.8-Flash-Next` `config.json`
//! (fixture: `tests/fixtures/qwen4_exp/`).

use serde::Deserialize;

// One source for ids and the refusal text: `apr-format` (shared with `apr import`).
pub use apr_format::qwen4_exp::{
    is_qwen4_exp, ARCHITECTURE, GGUF_ARCH_EXP, GGUF_ARCH_MOE, MODEL_TYPE, MOE_ARCHITECTURE,
    MOE_COND_ARCHITECTURE, MOE_MODEL_TYPE, MOE_TEXT_MODEL_TYPE, TEXT_MODEL_TYPE,
};

/// `mtp` sub-object (multi-token-prediction head).
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct MtpConfig {
    /// Hybrid (linear + full attention) MTP layers.
    pub hybrid: Option<bool>,
    /// Layer types of the MTP stack.
    pub layer_types: Option<Vec<String>>,
    /// Number of MTP layers.
    pub num_hidden_layers: Option<usize>,
    /// RoPE theta of the MTP layers.
    pub rope_theta: Option<f64>,
}

/// `rope_parameters` sub-object.
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct RopeParameters {
    /// Interleaved multimodal RoPE.
    pub mrope_interleaved: Option<bool>,
    /// mrope section sizes.
    pub mrope_section: Option<Vec<usize>>,
    /// Fraction of head_dim that is rotated.
    pub partial_rotary_factor: Option<f32>,
    /// RoPE base.
    pub rope_theta: Option<f64>,
    /// RoPE type.
    pub rope_type: Option<String>,
}

/// `vision_config` sub-object (tower is parsed, not run).
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct VisionConfig {
    /// Transformer depth.
    pub depth: Option<usize>,
    /// Hidden size.
    pub hidden_size: Option<usize>,
    /// Patch size.
    pub patch_size: Option<usize>,
    /// Output hidden size (projects into the text hidden size).
    pub out_hidden_size: Option<usize>,
}

/// Typed `text_config` of a `qwen4_exp` checkpoint. Every new key is a named
/// field so none is silently dropped.
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct Qwen4ExpConfig {
    /// Top-level `architectures` (not in `text_config`; filled by the parser).
    #[serde(skip)]
    pub architectures: Vec<String>,
    /// `model_type` of the text config.
    pub model_type: Option<String>,
    /// Hidden size.
    pub hidden_size: Option<usize>,
    /// Decoder layers.
    pub num_hidden_layers: Option<usize>,
    /// Attention heads.
    pub num_attention_heads: Option<usize>,
    /// KV heads.
    pub num_key_value_heads: Option<usize>,
    /// Head dim.
    pub head_dim: Option<usize>,
    /// Vocabulary size.
    pub vocab_size: Option<usize>,
    /// Max positions.
    pub max_position_embeddings: Option<usize>,
    /// RMSNorm epsilon.
    pub rms_norm_eps: Option<f32>,
    /// Tied embeddings.
    pub tie_word_embeddings: Option<bool>,
    /// Per-layer `linear_attention` / `full_attention`.
    pub layer_types: Option<Vec<String>>,
    /// Every Nth layer is full attention.
    pub full_attention_interval: Option<usize>,
    /// Partial rotary factor (also inside `rope_parameters`).
    pub partial_rotary_factor: Option<f32>,
    /// RoPE parameters.
    pub rope_parameters: Option<RopeParameters>,
    // --- Gated DeltaNet (already in tree via Qwen3.5) ---
    /// Conv kernel.
    pub linear_conv_kernel_dim: Option<usize>,
    /// Key head dim.
    pub linear_key_head_dim: Option<usize>,
    /// Value head dim.
    pub linear_value_head_dim: Option<usize>,
    /// Key heads.
    pub linear_num_key_heads: Option<usize>,
    /// Value heads.
    pub linear_num_value_heads: Option<usize>,
    /// SSM state dtype.
    pub mamba_ssm_dtype: Option<String>,
    // --- MoE ---
    /// Routed experts.
    pub num_experts: Option<usize>,
    /// Experts per token (top-k).
    pub num_experts_per_tok: Option<usize>,
    /// Routed expert FFN size.
    pub moe_intermediate_size: Option<usize>,
    /// Shared expert FFN size.
    pub shared_expert_intermediate_size: Option<usize>,
    /// Router aux-loss coefficient.
    pub router_aux_loss_coef: Option<f32>,
    // --- NEW: sparse-attention lightning indexer ---
    /// Indexer token budget.
    pub indexer_budget: Option<usize>,
    /// Indexer KV compress ratio.
    pub indexer_compress_ratio: Option<usize>,
    /// Indexer head dim.
    pub indexer_head_dim: Option<usize>,
    /// Indexer KV heads.
    pub indexer_kv_heads: Option<usize>,
    /// Indexer heads.
    pub indexer_n_heads: Option<usize>,
    // --- NEW: n-gram embedding ---
    /// N-gram order.
    pub ngram_size: Option<usize>,
    /// Base hashed vocabulary.
    pub ngram_vocab_size_base: Option<usize>,
    /// Heads per n-gram.
    pub heads_per_ngram: Option<usize>,
    /// Shards of the n-gram table.
    pub split_ngram_parts: Option<usize>,
    /// Vocabulary divisibility.
    pub make_ngram_vocab_size_divisible_by: Option<usize>,
    // --- NEW: per-layer embedding ---
    /// Layers that carry a PLE block.
    pub ple_layer_ids: Option<Vec<usize>>,
    /// PLE embedding dim.
    pub ple_embed_dim: Option<usize>,
    /// PLE conv kernel.
    pub ple_conv_kernel_size: Option<usize>,
    // --- NEW: multi-stream (hyper-connection) residuals ---
    /// Number of residual streams.
    pub hc_count: Option<usize>,
    /// Low-rank mixer width.
    pub hc_lowrank: Option<usize>,
    // --- NEW: output gate, MTP ---
    /// `sigmoid` output gate on attention.
    pub output_gate_type: Option<String>,
    /// MTP sub-config.
    pub mtp: Option<MtpConfig>,
    /// MTP layer count.
    pub mtp_num_hidden_layers: Option<usize>,
    /// MTP uses its own embeddings.
    pub mtp_use_dedicated_embeddings: Option<bool>,
    /// Vision tower (parsed from the composite config, not `text_config`).
    #[serde(skip)]
    pub vision_config: Option<VisionConfig>,
}

impl Qwen4ExpConfig {
    /// Parse a composite (`text_config`-nested) or flat config.json.
    ///
    /// # Errors
    ///
    /// Invalid JSON, or the config is not a `qwen4_exp` one.
    pub fn parse_config_json(content: &str) -> Result<Self, String> {
        let raw: serde_json::Value =
            serde_json::from_str(content).map_err(|e| format!("invalid config.json: {e}"))?;
        let text = raw.get("text_config").unwrap_or(&raw);
        let mut cfg: Self =
            serde_json::from_value(text.clone()).map_err(|e| format!("bad text_config: {e}"))?;
        cfg.architectures = raw
            .get("architectures")
            .and_then(|a| serde_json::from_value(a.clone()).ok())
            .unwrap_or_default();
        cfg.vision_config = raw
            .get("vision_config")
            .and_then(|v| serde_json::from_value(v.clone()).ok());
        let top_type = raw.get("model_type").and_then(|v| v.as_str());
        if !is_qwen4_exp(top_type.or(cfg.model_type.as_deref()), &cfg.architectures) {
            return Err(format!(
                "not a {MODEL_TYPE} config (model_type={top_type:?}, architectures={:?})",
                cfg.architectures
            ));
        }
        Ok(cfg)
    }

    /// The ops this config needs that this build has no implementation of.
    #[must_use]
    pub fn unsupported_ops(&self) -> Vec<UnsupportedOp> {
        let mut ops = Vec::new();
        if self.indexer_budget.is_some() || self.indexer_n_heads.is_some() {
            ops.push(UnsupportedOp::SparseAttentionIndexer);
        }
        if self.ngram_size.is_some() {
            ops.push(UnsupportedOp::NgramEmbedding);
        }
        if self.ple_layer_ids.as_ref().is_some_and(|l| !l.is_empty()) {
            ops.push(UnsupportedOp::PerLayerEmbedding);
        }
        if self.hc_count.is_some() {
            ops.push(UnsupportedOp::HyperConnectionResidual);
        }
        if self.output_gate_type.as_deref() == Some("sigmoid") {
            ops.push(UnsupportedOp::SigmoidOutputGate);
        }
        if self.mtp.is_some() || self.mtp_num_hidden_layers.unwrap_or(0) > 0 {
            ops.push(UnsupportedOp::MultiTokenPrediction);
        }
        ops
    }
}

/// An op `qwen4_exp` needs that has no forward in this build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedOp {
    /// Qwen Sparse Attention lightning indexer (`indexer_*`).
    SparseAttentionIndexer,
    /// Hashed n-gram embedding (`ngram_*`).
    NgramEmbedding,
    /// Per-layer embedding (`ple_*`).
    PerLayerEmbedding,
    /// Multi-stream residual (`hc_*`).
    HyperConnectionResidual,
    /// Sigmoid output gate (`output_gate_type`).
    SigmoidOutputGate,
    /// Multi-token-prediction head (`mtp`).
    MultiTokenPrediction,
}

impl UnsupportedOp {
    /// Stable name used in the refusal.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SparseAttentionIndexer => "sparse-attention indexer",
            Self::NgramEmbedding => "ngram embedding",
            Self::PerLayerEmbedding => "ple",
            Self::HyperConnectionResidual => "hc residual",
            Self::SigmoidOutputGate => "sigmoid output gate",
            Self::MultiTokenPrediction => "mtp",
        }
    }
}

/// The named refusal for inference on `qwen4_exp`.
#[must_use]
pub fn refusal_reason(ops: &[UnsupportedOp]) -> String {
    let names: Vec<&str> = ops.iter().map(|o| o.name()).collect();
    apr_format::qwen4_exp::refusal_reason(&names)
}

/// Refusal for a `qwen4_exp` safetensors config, `None` for any other arch.
#[must_use]
pub fn refusal_for(model_type: Option<&str>, architectures: &[String]) -> Option<String> {
    apr_format::qwen4_exp::refusal_for(model_type, architectures)
}

/// Fail closed if `config` is `qwen4_exp`. Not feature-gated: shared by the CPU
/// converter and the CUDA loader so both refuse by name before reading tensors.
///
/// # Errors
/// `UnsupportedOperation` naming every unsupported op.
pub fn check_config(config: &crate::SafetensorsConfig) -> crate::error::Result<()> {
    match refusal_for(
        config.model_type.as_deref(),
        config.architectures.as_deref().unwrap_or(&[]),
    ) {
        Some(reason) => Err(crate::error::RealizarError::UnsupportedOperation {
            operation: "qwen4_exp_forward".to_string(),
            reason,
        }),
        None => Ok(()),
    }
}

/// [`check_config`] plus the MTP refusal on the checkpoint's tensor names: a `qwen4_exp`
/// checkpoint carrying `mtp.*` tensors is refused led by [`MTP_REFUSAL_ID`] (#7333) on every
/// SafeTensors load path, before the forward refusal. Non-`qwen4_exp` configs are untouched,
/// whatever their tensor names (other families' `mtp.*` heads are not this refusal).
///
/// # Errors
/// `UnsupportedOperation`: the MTP refusal when `mtp.*` tensors are present, else the
/// forward refusal.
pub fn check_checkpoint<'a>(
    config: &crate::SafetensorsConfig,
    tensor_names: impl IntoIterator<Item = &'a str>,
) -> crate::error::Result<()> {
    if let Err(e) = check_config(config) {
        check_mtp_tensors(tensor_names).map_err(|reason| {
            crate::error::RealizarError::UnsupportedOperation {
                operation: "qwen4_exp_mtp".to_string(),
                reason,
            }
        })?;
        return Err(e);
    }
    Ok(())
}

/// Tensor families of a `qwen4_exp` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TensorFamily {
    /// Token embedding / lm_head.
    Embedding,
    /// Gated DeltaNet layer tensors.
    LinearAttention,
    /// Full (sparse) attention q/k/v/o and q/k norms.
    FullAttention,
    /// Lightning indexer.
    Indexer,
    /// Router, routed experts, shared expert.
    Moe,
    /// Hyper-connection residual tensors.
    HyperConnection,
    /// N-gram embedding table shards and offsets.
    NgramEmbedding,
    /// Per-layer embedding block (non n-gram part).
    PerLayerEmbedding,
    /// MTP head.
    Mtp,
    /// Vision tower.
    Vision,
}

/// Layer-suffix prefix table, first match wins (`self_attn.indexer.` before `self_attn.`).
const LAYER_PREFIXES: [(&str, TensorFamily); 8] = [
    ("linear_attn.", TensorFamily::LinearAttention),
    ("self_attn.indexer.", TensorFamily::Indexer),
    ("self_attn.", TensorFamily::FullAttention),
    ("mlp.", TensorFamily::Moe),
    ("attn_hyper_connection.", TensorFamily::HyperConnection),
    ("mlp_hyper_connection.", TensorFamily::HyperConnection),
    ("ple.ple_embedding.", TensorFamily::NgramEmbedding),
    ("ple.", TensorFamily::PerLayerEmbedding),
];

/// Classify a name below `layers.<idx>.`; `None` means unknown.
fn classify_layer_suffix(rest: &str) -> Option<TensorFamily> {
    LAYER_PREFIXES
        .iter()
        .find(|(p, _)| rest.starts_with(p))
        .map(|&(_, f)| f)
}

/// Classify a tensor name; `None` means unknown.
#[must_use]
pub fn classify_tensor(name: &str) -> Option<TensorFamily> {
    use TensorFamily as F;
    if name.starts_with("mtp.") {
        return Some(F::Mtp);
    }
    if name.starts_with("model.visual.") {
        return Some(F::Vision);
    }
    if name == "lm_head.weight" || name == "model.language_model.embed_tokens.weight" {
        return Some(F::Embedding);
    }
    let rest = name.strip_prefix("model.language_model.")?;
    if rest.starts_with("hyper_connection_mixer.") {
        return Some(F::HyperConnection);
    }
    let (idx, rest) = rest.strip_prefix("layers.")?.split_once('.')?;
    idx.parse::<usize>().ok()?;
    classify_layer_suffix(rest)
}

/// Stable error id of the MTP-head refusal (#7333).
pub const MTP_REFUSAL_ID: &str = "QWEN4EXP-MTP-REFUSED";

/// Names of the MTP-head tensors (`mtp.` prefix) among `names`, in input order.
#[must_use]
pub fn mtp_tensor_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    names
        .into_iter()
        .filter(|n| classify_tensor(n) == Some(TensorFamily::Mtp))
        .collect()
}

/// Refuse by name when MTP-head tensors are present (#7333). No llama.cpp reference is
/// available offline to check MTP logits against, so the head is refused, never silently
/// skipped or approximated; checkpoints without `mtp.*` tensors are unaffected.
///
/// # Errors
/// A message led by [`MTP_REFUSAL_ID`] naming every `mtp.*` tensor.
pub fn check_mtp_tensors<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<(), String> {
    mtp_refusal(&mtp_tensor_names(names))
}

/// The one MTP refusal message, shared by the safetensors names (`mtp.*`) and the GGUF
/// loader (`blk.N.nextn.*`, `gguf::qwen4exp_load::load_qwen4exp_gguf`).
///
/// The message names the trunk's unsupported ops too, so it never implies the trunk would
/// run once the MTP head is removed (PR #7356 round 4, lane 1 F3).
///
/// # Errors
/// A message led by [`MTP_REFUSAL_ID`] naming every tensor in `mtp`, when it is non-empty,
/// followed by the full forward refusal (every op of [`UnsupportedOp`]).
pub fn mtp_refusal<S: AsRef<str>>(mtp: &[S]) -> Result<(), String> {
    if mtp.is_empty() {
        return Ok(());
    }
    let names: Vec<&str> = mtp.iter().map(AsRef::as_ref).collect();
    Err(format!(
        "{MTP_REFUSAL_ID}: qwen4_exp multi-token-prediction head is not implemented; \
         MTP tensors present: [{}]. This is a refusal, not a fallback: no logits are produced. \
         The trunk is refused too, not only the MTP head: {}",
        names.join(", "),
        apr_format::qwen4_exp::refusal_reason(&apr_format::qwen4_exp::UNSUPPORTED_OP_NAMES)
    ))
}

// ---------------------------------------------------------------------------
// QWEN4-001 P0-B (#8079): checkpoint variant profile and context refusal
// ---------------------------------------------------------------------------

/// Stable error id when a config does not match the variant it is checked against.
pub const CONFIG_MISMATCH_ID: &str = "QWEN4-CONFIG-MISMATCH";

/// Stable error id of the context-length refusal.
pub const CTX_REFUSAL_ID: &str = "QWEN4-CTX-REFUSED";

/// Largest context the 0.77.0 Qwen4 path accepts; `ctx > 32768` is deferred to 0.78+
/// (`docs/roadmaps/releases/0.77.0-release-plan.md`, refused by name).
pub const MAX_CONTEXT: usize = 32_768;

/// A known `qwen4_exp` checkpoint shape. Both share the config keys; only values differ
/// (QWEN4-001 rev 4 §0: "Qwen4-35B-A3B config = same keys, new values").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4Variant {
    /// `Qwen/Qwen3.8-Flash-Next` preview (48L / 2560d / 512 experts), the
    /// `tests/fixtures/qwen4_exp/` checkpoint.
    FlashNextPreview,
    /// Qwen4-35B-A3B (40L = 10 x (3 GDN + 1 QSA) / 2048d / 256 experts top-8).
    A3b35b,
}

/// Keys compared by [`Qwen4ExpConfig::mismatches`], in report order.
const VARIANT_KEYS: [&str; 26] = [
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "full_attention_interval",
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "indexer_budget",
    "indexer_compress_ratio",
    "indexer_head_dim",
    "indexer_n_heads",
    "indexer_kv_heads",
    "hc_count",
    "hc_lowrank",
    "ngram_size",
    "ngram_vocab_size_base",
    "mtp_num_hidden_layers",
];

/// Expected values, index-aligned with [`VARIANT_KEYS`].
const PREVIEW_VALUES: [u64; 26] = [
    48, 2560, 24, 2, 256, 248_320, 4, 4, 128, 128, 16, 48, 512, 10, 640, 640, 2048, 4, 128, 4, 1,
    4, 320, 3, 20_000_000, 1,
];

/// Expected values, index-aligned with [`VARIANT_KEYS`] (QWEN4-001 rev 4 §2, verified
/// from config.json and the model card).
const A3B_VALUES: [u64; 26] = [
    40, 2048, 16, 2, 256, 248_320, 4, 4, 128, 128, 16, 32, 256, 8, 512, 512, 2048, 4, 128, 4, 1, 4,
    256, 3, 10_000_000, 1,
];

/// Shared by both variants: partial RoPE 0.25, theta 1e7, untied embeddings, PLE on HF layer 2.
const PARTIAL_ROTARY_FACTOR: f64 = 0.25;
const ROPE_THETA: f64 = 1.0e7;
/// The one PLE layer of every known variant in 1-based HuggingFace `config.json` numbering
/// (`ple_layer_ids: [2]`). GGUF files store 0-based `qwen4exp.ple.layers: [1]` (`blk.1.ple_*`,
/// converted via `i - 1` by llama.cpp `conversion/qwen4exp.py`).
pub const PLE_LAYER_IDS: [usize; 1] = [2];

impl Qwen4Variant {
    /// Every known variant, in classification order.
    pub const ALL: [Self; 2] = [Self::FlashNextPreview, Self::A3b35b];

    /// Stable name used in messages.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FlashNextPreview => "Qwen3.8-Flash-Next (qwen4_exp preview)",
            Self::A3b35b => "Qwen4-35B-A3B",
        }
    }

    const fn values(self) -> &'static [u64; 26] {
        match self {
            Self::FlashNextPreview => &PREVIEW_VALUES,
            Self::A3b35b => &A3B_VALUES,
        }
    }

    /// Expected value of an integer config key, `None` for a key not in the profile.
    #[must_use]
    pub fn expected(self, key: &str) -> Option<u64> {
        VARIANT_KEYS
            .iter()
            .position(|k| *k == key)
            .map(|i| self.values()[i])
    }
}

/// One config key whose value differs from the variant profile.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigMismatch {
    /// Config key (`rope_parameters.*` for the nested RoPE keys).
    pub key: &'static str,
    /// Expected value, rendered.
    pub expected: String,
    /// Value found, rendered (`missing` when absent).
    pub found: String,
}

fn render<T: std::fmt::Debug>(v: Option<T>) -> String {
    v.map_or_else(|| "missing".to_string(), |x| format!("{x:?}"))
}

impl Qwen4ExpConfig {
    /// The integer value of a profile key, `None` when absent or not in the profile.
    fn int_key(&self, key: &str) -> Option<u64> {
        let v = match key {
            "num_hidden_layers" => self.num_hidden_layers,
            "hidden_size" => self.hidden_size,
            "num_attention_heads" => self.num_attention_heads,
            "num_key_value_heads" => self.num_key_value_heads,
            "head_dim" => self.head_dim,
            "vocab_size" => self.vocab_size,
            "full_attention_interval" => self.full_attention_interval,
            "linear_conv_kernel_dim" => self.linear_conv_kernel_dim,
            "linear_key_head_dim" => self.linear_key_head_dim,
            "linear_value_head_dim" => self.linear_value_head_dim,
            "linear_num_key_heads" => self.linear_num_key_heads,
            "linear_num_value_heads" => self.linear_num_value_heads,
            _ => self.moe_attn_key(key),
        };
        v.and_then(|x| u64::try_from(x).ok())
    }

    fn moe_attn_key(&self, key: &str) -> Option<usize> {
        match key {
            "num_experts" => self.num_experts,
            "num_experts_per_tok" => self.num_experts_per_tok,
            "moe_intermediate_size" => self.moe_intermediate_size,
            "shared_expert_intermediate_size" => self.shared_expert_intermediate_size,
            "indexer_budget" => self.indexer_budget,
            "indexer_compress_ratio" => self.indexer_compress_ratio,
            "indexer_head_dim" => self.indexer_head_dim,
            "indexer_n_heads" => self.indexer_n_heads,
            "indexer_kv_heads" => self.indexer_kv_heads,
            "hc_count" => self.hc_count,
            "hc_lowrank" => self.hc_lowrank,
            "ngram_size" => self.ngram_size,
            "ngram_vocab_size_base" => self.ngram_vocab_size_base,
            "mtp_num_hidden_layers" => self
                .mtp_num_hidden_layers
                .or_else(|| self.mtp.as_ref().and_then(|m| m.num_hidden_layers)),
            _ => None,
        }
    }

    /// `rope_parameters.partial_rotary_factor`, else the top-level key.
    fn partial_rotary(&self) -> Option<f64> {
        self.rope_parameters
            .as_ref()
            .and_then(|r| r.partial_rotary_factor)
            .or(self.partial_rotary_factor)
            .map(f64::from)
    }

    /// `layer_types` has `num_hidden_layers` entries and layer `i` is `full_attention`
    /// iff `(i + 1) % full_attention_interval == 0`, every other one `linear_attention`.
    #[must_use]
    pub fn layer_pattern_ok(&self) -> bool {
        let (Some(types), Some(n), Some(interval)) = (
            self.layer_types.as_ref(),
            self.num_hidden_layers,
            self.full_attention_interval,
        ) else {
            return false;
        };
        interval != 0
            && types.len() == n
            && types.iter().enumerate().all(|(i, t)| {
                let want = if (i + 1) % interval == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                };
                t == want
            })
    }

    /// Every key whose value differs from `variant`'s profile, in a fixed order.
    #[must_use]
    pub fn mismatches(&self, variant: Qwen4Variant) -> Vec<ConfigMismatch> {
        let mut out: Vec<ConfigMismatch> = VARIANT_KEYS
            .iter()
            .zip(variant.values())
            .filter(|(k, want)| self.int_key(k) != Some(**want))
            .map(|(k, want)| ConfigMismatch {
                key: k,
                expected: want.to_string(),
                found: render(self.int_key(k)),
            })
            .collect();
        self.shared_mismatches(&mut out);
        out
    }

    fn shared_mismatches(&self, out: &mut Vec<ConfigMismatch>) {
        let theta = self.rope_parameters.as_ref().and_then(|r| r.rope_theta);
        let checks = [
            (
                "rope_parameters.partial_rotary_factor",
                self.partial_rotary() == Some(PARTIAL_ROTARY_FACTOR),
                format!("{PARTIAL_ROTARY_FACTOR:?}"),
                render(self.partial_rotary()),
            ),
            (
                "rope_parameters.rope_theta",
                theta == Some(ROPE_THETA),
                format!("{ROPE_THETA:?}"),
                render(theta),
            ),
            (
                "tie_word_embeddings",
                self.tie_word_embeddings == Some(false),
                "false".to_string(),
                render(self.tie_word_embeddings),
            ),
            (
                "ple_layer_ids",
                self.ple_layer_ids.as_deref() == Some(&PLE_LAYER_IDS[..]),
                format!("{PLE_LAYER_IDS:?}"),
                render(self.ple_layer_ids.as_ref()),
            ),
            (
                "layer_types",
                self.layer_pattern_ok(),
                "linear x3 + full, every full_attention_interval".to_string(),
                self.layer_types
                    .as_ref()
                    .map_or_else(|| "missing".to_string(), |t| format!("{} entries", t.len())),
            ),
        ];
        out.extend(checks.into_iter().filter(|(_, ok, _, _)| !ok).map(
            |(key, _, expected, found)| ConfigMismatch {
                key,
                expected,
                found,
            },
        ));
    }

    /// The known variant this config matches on every profile key, if any.
    #[must_use]
    pub fn variant(&self) -> Option<Qwen4Variant> {
        Qwen4Variant::ALL
            .into_iter()
            .find(|v| self.mismatches(*v).is_empty())
    }

    /// Fail closed unless this config is exactly `variant`.
    ///
    /// # Errors
    /// A message led by [`CONFIG_MISMATCH_ID`] naming every mismatched key with its
    /// expected and found value.
    pub fn check_variant(&self, variant: Qwen4Variant) -> Result<(), String> {
        mismatch_report(variant, &self.mismatches(variant))
    }
}

/// The one variant-mismatch refusal, shared by the config.json profile
/// ([`Qwen4ExpConfig::check_variant`]) and the GGUF header profile
/// (`gguf::qwen4exp_load::Qwen4ExpGgufMeta::check_variant`).
///
/// # Errors
/// `bad` is non-empty: a message led by [`CONFIG_MISMATCH_ID`] naming every key with its
/// expected and found value.
pub fn mismatch_report(variant: Qwen4Variant, bad: &[ConfigMismatch]) -> Result<(), String> {
    if bad.is_empty() {
        return Ok(());
    }
    let parts: Vec<String> = bad
        .iter()
        .map(|m| format!("{} expected {} found {}", m.key, m.expected, m.found))
        .collect();
    Err(format!(
        "{CONFIG_MISMATCH_ID}: config is not {}: {}",
        variant.name(),
        parts.join("; ")
    ))
}

/// Refuse a requested context above [`MAX_CONTEXT`] by name, before any weight is
/// allocated. A request of 0 is refused too: it has no prompt room.
///
/// # Errors
/// A message led by [`CTX_REFUSAL_ID`] naming the requested and the supported context.
pub fn check_context(requested: usize) -> Result<(), String> {
    if (1..=MAX_CONTEXT).contains(&requested) {
        return Ok(());
    }
    Err(format!(
        "{CTX_REFUSAL_ID}: requested context {requested} is outside 1..={MAX_CONTEXT}; \
         qwen4 ctx > {MAX_CONTEXT} is deferred to 0.78+. This is a refusal, not a \
         fallback: no weights were allocated."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The fixture-backed tests live in tests/qwen4_exp_refusal.rs: the package excludes /tests/,
    // so an include_str! of a fixture here breaks `cargo test` from the published tarball (#4114).

    #[test]
    fn refusal_for_only_fires_on_qwen4_exp() {
        assert!(refusal_for(Some("qwen4_exp_text"), &[]).is_some());
        assert!(refusal_for(Some("qwen3_5"), &[]).is_none());
    }

    #[test]
    fn qwen4_moe_returns_explicit_named_refusal_never_qwen3_fallback() {
        let expected =
            apr_format::qwen4_exp::refusal_reason(&apr_format::qwen4_exp::UNSUPPORTED_OP_NAMES);
        for mt in [
            MOE_MODEL_TYPE,
            MOE_TEXT_MODEL_TYPE,
            GGUF_ARCH_MOE,
            GGUF_ARCH_EXP,
        ] {
            assert_eq!(refusal_for(Some(mt), &[]), Some(expected.clone()), "{mt}");
            let cfg = crate::SafetensorsConfig {
                model_type: Some(mt.to_string()),
                ..Default::default()
            };
            let err = check_config(&cfg).expect_err("qwen4_moe must fail closed");
            let msg = err.to_string();
            assert!(msg.contains("refusal, not a fallback"), "{mt}: {msg}");
            assert!(!msg.contains("qwen3"), "{mt}: {msg}");
        }
        for arch in [MOE_ARCHITECTURE, MOE_COND_ARCHITECTURE] {
            assert_eq!(
                refusal_for(None, &[arch.to_string()]),
                Some(expected.clone())
            );
        }
        assert!(refusal_for(Some("qwen3"), &[]).is_none());
        assert!(refusal_for(Some("qwen3_moe"), &[]).is_none());
    }

    #[test]
    fn classify_tensor_unknown_names_are_none() {
        for n in [
            "foo.weight",
            "",
            "model.language_model.layers.0.bogus.weight",
            "model.language_model.layers.x.mlp.gate.weight",
            "model.language_model.bogus",
            "model.language_model.layers.0",
        ] {
            assert_eq!(classify_tensor(n), None, "{n}");
        }
    }

    #[test]
    fn qwen4_exp_mtp_refusal_has_stable_id_and_names_tensors() {
        let names = [
            "model.language_model.layers.0.mlp.gate.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.fc.weight",
        ];
        let err = check_mtp_tensors(names.iter().copied()).expect_err("MTP weights must refuse");
        assert!(err.contains(MTP_REFUSAL_ID), "{err}");
        assert_eq!(MTP_REFUSAL_ID, "QWEN4EXP-MTP-REFUSED");
        assert!(
            err.contains("mtp.layers.0.self_attn.q_proj.weight"),
            "{err}"
        );
        assert!(err.contains("mtp.fc.weight"), "{err}");
        assert!(
            !err.contains("layers.0.mlp.gate"),
            "main tensor named: {err}"
        );
        assert!(err.contains("refusal, not a fallback"), "{err}");
    }

    /// PR #7356 round 4, lane 1 F3: the MTP-led refusal also names every trunk op, on the
    /// real convert path (`check_checkpoint`), so it never implies the trunk would run.
    #[test]
    fn qwen4_exp_mtp_led_refusal_names_every_unsupported_op() {
        let config = crate::SafetensorsConfig {
            model_type: Some("qwen4_exp".to_string()),
            ..Default::default()
        };
        let names = ["model.language_model.embed_tokens.weight", "mtp.fc.weight"];
        let msg = check_checkpoint(&config, names.iter().copied())
            .expect_err("must refuse")
            .to_string();
        assert!(msg.contains(MTP_REFUSAL_ID), "{msg}");
        assert!(msg.contains("The trunk is refused too"), "{msg}");
        for op in [
            UnsupportedOp::SparseAttentionIndexer,
            UnsupportedOp::NgramEmbedding,
            UnsupportedOp::PerLayerEmbedding,
            UnsupportedOp::HyperConnectionResidual,
            UnsupportedOp::SigmoidOutputGate,
            UnsupportedOp::MultiTokenPrediction,
        ] {
            assert!(msg.contains(op.name()), "{} missing: {msg}", op.name());
        }
        assert!(msg.contains("[sparse-attention indexer, ngram embedding, ple, hc residual, sigmoid output gate, mtp]"), "{msg}");
    }

    #[test]
    fn qwen4_exp_mtp_absent_leaves_main_decode_tensors_untouched() {
        let names = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "lm_head.weight",
        ];
        assert!(check_mtp_tensors(names.iter().copied()).is_ok());
        assert_eq!(mtp_tensor_names(names.iter().copied()), Vec::<&str>::new());
    }

    #[test]
    fn qwen4_exp_mtp_lookalike_prefix_is_not_mtp() {
        // `mtpx.` and a layer path containing "mtp" are not the MTP head.
        let names = ["mtpx.weight", "model.language_model.layers.0.mtp.weight"];
        assert!(check_mtp_tensors(names.iter().copied()).is_ok());
    }

    // --- QWEN4-001 P0-B (#8079): variant profile and context refusal ---

    /// A flat Qwen4-35B-A3B text config with the given key overrides.
    fn a3b_json(overrides: &[(&str, serde_json::Value)]) -> String {
        let types: Vec<&str> = (0..40)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        let mut v = serde_json::json!({
            "model_type": "qwen4_exp_text",
            "layer_types": types,
            "tie_word_embeddings": false,
            "ple_layer_ids": [2],
            "output_gate_type": "sigmoid",
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10_000_000.0},
            "mtp": {"num_hidden_layers": 1},
        });
        let obj = v.as_object_mut().expect("object");
        for (k, x) in VARIANT_KEYS.iter().zip(A3B_VALUES) {
            obj.insert((*k).to_string(), serde_json::json!(x));
        }
        for (k, x) in overrides {
            obj.insert((*k).to_string(), x.clone());
        }
        v.to_string()
    }

    fn parse(s: &str) -> Qwen4ExpConfig {
        Qwen4ExpConfig::parse_config_json(s).expect("parses")
    }

    #[test]
    fn qwen4_a3b_profile_matches_spec_facts() {
        let v = Qwen4Variant::A3b35b;
        for (k, want) in [
            ("num_hidden_layers", 40),
            ("hidden_size", 2048),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 2),
            ("head_dim", 256),
            ("linear_num_key_heads", 16),
            ("linear_num_value_heads", 32),
            ("num_experts", 256),
            ("num_experts_per_tok", 8),
            ("moe_intermediate_size", 512),
            ("hc_count", 4),
            ("hc_lowrank", 256),
            ("indexer_n_heads", 4),
            ("indexer_kv_heads", 1),
            ("indexer_head_dim", 128),
            ("ngram_vocab_size_base", 10_000_000),
            ("vocab_size", 248_320),
        ] {
            assert_eq!(v.expected(k), Some(want), "{k}");
        }
        assert_eq!(v.expected("bogus"), None);
        assert_eq!(
            Qwen4Variant::FlashNextPreview.expected("num_experts"),
            Some(512)
        );
    }

    #[test]
    fn qwen4_a3b_config_is_recognised_as_a3b() {
        let cfg = parse(&a3b_json(&[]));
        assert!(cfg.layer_pattern_ok());
        assert_eq!(cfg.mismatches(Qwen4Variant::A3b35b), Vec::new());
        assert_eq!(cfg.variant(), Some(Qwen4Variant::A3b35b));
        assert!(cfg.check_variant(Qwen4Variant::A3b35b).is_ok());
        // Same keys, new values: it is still refused for inference by name.
        assert_eq!(cfg.unsupported_ops().len(), 6);
    }

    #[test]
    fn qwen4_preview_values_classify_as_preview_not_a3b() {
        let types: Vec<&str> = (0..48)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        let overrides: Vec<(&str, serde_json::Value)> = VARIANT_KEYS
            .iter()
            .zip(PREVIEW_VALUES)
            .map(|(k, x)| (*k, serde_json::json!(x)))
            .chain([("layer_types", serde_json::json!(types))])
            .collect();
        let cfg = parse(&a3b_json(&overrides));
        assert_eq!(cfg.variant(), Some(Qwen4Variant::FlashNextPreview));
        let err = cfg
            .check_variant(Qwen4Variant::A3b35b)
            .expect_err("preview is not A3B");
        assert!(err.starts_with(CONFIG_MISMATCH_ID), "{err}");
        assert!(err.contains("Qwen4-35B-A3B"), "{err}");
        assert!(
            err.contains("num_hidden_layers expected 40 found 48"),
            "{err}"
        );
        assert!(err.contains("num_experts expected 256 found 512"), "{err}");
        // The preview's 48-entry layer pattern is valid, so it is not a mismatch.
        assert!(!err.contains("layer_types"), "{err}");
        assert_eq!(cfg.mismatches(Qwen4Variant::A3b35b).len(), 10, "{err}");
    }

    #[test]
    fn qwen4_a3b_single_key_mutation_is_named() {
        for (k, bad) in [
            ("num_experts_per_tok", serde_json::json!(10)),
            ("hc_lowrank", serde_json::json!(320)),
            ("ngram_vocab_size_base", serde_json::json!(20_000_000)),
        ] {
            let cfg = parse(&a3b_json(&[(k, bad)]));
            let m = cfg.mismatches(Qwen4Variant::A3b35b);
            assert_eq!(m.len(), 1, "{k}: {m:?}");
            assert_eq!(m[0].key, k);
            assert_eq!(cfg.variant(), None, "{k}");
        }
    }

    #[test]
    fn qwen4_a3b_missing_key_reports_missing() {
        let mut v: serde_json::Value = serde_json::from_str(&a3b_json(&[])).expect("json");
        v.as_object_mut()
            .expect("obj")
            .remove("shared_expert_intermediate_size");
        let cfg = parse(&v.to_string());
        let err = cfg
            .check_variant(Qwen4Variant::A3b35b)
            .expect_err("missing");
        assert!(
            err.contains("shared_expert_intermediate_size expected 512 found missing"),
            "{err}"
        );
    }

    #[test]
    fn qwen4_a3b_mtp_layers_read_from_mtp_subobject() {
        let mut v: serde_json::Value = serde_json::from_str(&a3b_json(&[])).expect("json");
        v.as_object_mut()
            .expect("obj")
            .remove("mtp_num_hidden_layers");
        assert_eq!(parse(&v.to_string()).variant(), Some(Qwen4Variant::A3b35b));
        v.as_object_mut().expect("obj").remove("mtp");
        let cfg = parse(&v.to_string());
        let m = cfg.mismatches(Qwen4Variant::A3b35b);
        assert_eq!(m.len(), 1, "{m:?}");
        assert_eq!(m[0].key, "mtp_num_hidden_layers");
    }

    #[test]
    fn qwen4_a3b_shared_keys_are_checked() {
        let cases: [(&str, serde_json::Value, &str); 4] = [
            (
                "tie_word_embeddings",
                serde_json::json!(true),
                "tie_word_embeddings",
            ),
            ("ple_layer_ids", serde_json::json!([3]), "ple_layer_ids"),
            (
                "rope_parameters",
                serde_json::json!({"partial_rotary_factor": 0.5, "rope_theta": 10_000_000.0}),
                "rope_parameters.partial_rotary_factor",
            ),
            (
                "rope_parameters",
                serde_json::json!({"partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0}),
                "rope_parameters.rope_theta",
            ),
        ];
        for (k, bad, key) in cases {
            let cfg = parse(&a3b_json(&[(k, bad)]));
            let m = cfg.mismatches(Qwen4Variant::A3b35b);
            assert_eq!(m.len(), 1, "{key}: {m:?}");
            assert_eq!(m[0].key, key);
        }
        // Top-level partial_rotary_factor is the fallback when rope_parameters lacks it.
        let cfg = parse(&a3b_json(&[
            (
                "rope_parameters",
                serde_json::json!({"rope_theta": 10_000_000.0}),
            ),
            ("partial_rotary_factor", serde_json::json!(0.25)),
        ]));
        assert_eq!(cfg.variant(), Some(Qwen4Variant::A3b35b));
    }

    #[test]
    fn qwen4_layer_pattern_rejects_shifted_short_and_zero_interval() {
        let mut shifted: Vec<&str> = vec!["linear_attention"; 40];
        shifted[0] = "full_attention";
        let cfg = parse(&a3b_json(&[("layer_types", serde_json::json!(shifted))]));
        assert!(!cfg.layer_pattern_ok());
        let short = parse(&a3b_json(&[(
            "layer_types",
            serde_json::json!(vec!["linear_attention"; 39]),
        )]));
        assert!(!short.layer_pattern_ok());
        let err = short
            .check_variant(Qwen4Variant::A3b35b)
            .expect_err("short");
        assert!(
            err.contains("layer_types") && err.contains("39 entries"),
            "{err}"
        );
        let zero = parse(&a3b_json(&[(
            "full_attention_interval",
            serde_json::json!(0),
        )]));
        assert!(!zero.layer_pattern_ok());
        assert!(!Qwen4ExpConfig::default().layer_pattern_ok());
    }

    #[test]
    fn qwen4_context_refusal_bounds() {
        assert!(check_context(1).is_ok());
        assert!(check_context(2048).is_ok());
        assert!(check_context(MAX_CONTEXT).is_ok());
        assert_eq!(MAX_CONTEXT, 32_768);
        for bad in [0, MAX_CONTEXT + 1, 262_144] {
            let err = check_context(bad).expect_err("refused");
            assert!(err.starts_with(CTX_REFUSAL_ID), "{err}");
            assert!(err.contains(&bad.to_string()), "{err}");
            assert!(err.contains("refusal, not a fallback"), "{err}");
        }
    }
}
