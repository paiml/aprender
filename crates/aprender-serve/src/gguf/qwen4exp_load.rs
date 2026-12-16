//! GH-7334: GGUF loader surface for `general.architecture = "qwen4exp"`.
//!
//! The safetensors side of `qwen4_exp` lives in [`crate::qwen4_exp`]; this module
//! is the GGUF side and reuses its [`TensorFamily`]. Names, keys and shapes
//! follow llama.cpp b12557 `src/models/qwen4exp.cpp` (`load_arch_hparams`,
//! `load_arch_tensors`).
//!
//! What it does, all on the header (no tensor bytes are read):
//! - reads the `qwen4exp.*` hyperparameters, refusing a missing required key by
//!   name (no silent defaults: PMAT-3477);
//! - maps every GGUF tensor name to a [`TensorFamily`], by layer kind (Gated
//!   DeltaNet vs full attention), PLE layer and MTP layer, and lists the names
//!   it cannot map;
//! - checks the shape contract (LAYOUT-001): expected shapes are written in
//!   ggml order as in llama.cpp and compared, through [`row_major_shape`], with
//!   the row-major dims the parser stores in [`TensorInfo::dims`];
//! - validates a split (`gguf-split`) shard set and locates the n-gram engram
//!   `per_layer_token_embd.weight`;
//! - refuses the vision tower (mmproj / `clip`) and the MTP directory by name;
//! - lists tensors whose quant type has no CPU dequantizer here
//!   (UD-IQ1_S and UD-IQ2_XS: IQ1_S and IQ2_XS);
//! - verifies the header against the canonical Qwen4-35B-A3B profile and applies the
//!   32K context release gate ([`verify_qwen4_a3b_gguf`], QWEN4-001 #8079). Expected
//!   values come from [`crate::qwen4_exp::Qwen4Variant`], the one profile shared with the
//!   config.json check.
//!
//! It does not run a forward pass: the MTP head is #7333 and inference refusal
//! is #7331.
//!
//! Wired into a production load (PR #7356 round 3, lane 1 F4): only
//! [`load_qwen4exp_gguf`], which both dense GGUF loaders call through
//! [`dense_loader_refusal`] for a `qwen4exp` file and for an arch-less shard that holds
//! `blk.N.nextn.*` tensors ([`dense_loader_must_refuse`]). [`validate_split_set`],
//! [`refuse_non_text_file`], [`dequant_gaps`], [`unmapped_tensors`] and [`mtp_tensors`]
//! are library surface with tests only: no production split-GGUF loader exists, and no
//! `apr` path calls them yet, so an `MTP/` directory path or an mmproj file is refused
//! today only through the dense loaders' architecture and MTP checks.

use crate::error::{RealizarError, Result};
use crate::gguf::ggml_type_table;
use crate::gguf::types::{GGUFValue, TensorInfo, GGUF_TYPE_F32};
use crate::gguf::GGUFModel;
pub use crate::qwen4_exp::TensorFamily;
use crate::qwen4_exp::{ConfigMismatch, Qwen4Variant, CTX_REFUSAL_ID, PLE_LAYER_IDS};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// `general.architecture` of a qwen4exp GGUF.
pub const GGUF_ARCH: &str = "qwen4exp";

/// The engram (n-gram hash embedding) tensor.
pub const ENGRAM_TENSOR: &str = "per_layer_token_embd.weight";

const OP: &str = "load_qwen4exp_gguf";

fn refuse(reason: String) -> RealizarError {
    RealizarError::UnsupportedOperation {
        operation: OP.to_string(),
        reason,
    }
}

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

use super::qwen4_split_reader::metadata_u64;

/// The `Option` view of the shared [`metadata_u64`], for callers that only test whether a
/// value is an unsigned integer. It is the same parser, so the widths and refusals agree.
fn as_u64(v: &GGUFValue) -> Option<u64> {
    metadata_u64("", v).ok()
}

/// The largest scalar a `qwen4exp.*` header key may hold (PR #7356 round 3, lane 1 F1).
///
/// Every scalar key is a dimension, a count or a layer index, and the shape contract
/// multiplies at most three of them (`head_dim * n_head * 2`,
/// `(ngram - 1) * heads_per_ngram * ple_head_dim`), so with each factor at most 2^20 no
/// product or sum the loader forms can overflow `u64`, and `block_count` cannot ask for a
/// per-layer table larger than 2^20 entries. Published checkpoints are far below it
/// (`embedding_length` ~ 10^4, `block_count` ~ 10^2). A value above it is refused by
/// name, so a crafted header gets an error, never an overflow panic or an abort on a
/// huge allocation. `ple.eos_token_id` is a token id, not a dimension, and is exempt.
pub const MAX_HEADER_VALUE: u64 = 1 << 20;

struct Md<'a>(&'a HashMap<String, GGUFValue>);

impl Md<'_> {
    fn key(k: &str) -> String {
        format!("{GGUF_ARCH}.{k}")
    }

    fn opt_u64(&self, k: &str) -> Result<Option<u64>> {
        let v = self.opt_u64_unbounded(k)?;
        match v {
            Some(v) if v > MAX_HEADER_VALUE => Err(refuse(format!(
                "metadata key {} is {v}, above the {MAX_HEADER_VALUE} bound for a header value",
                Self::key(k)
            ))),
            v => Ok(v),
        }
    }

    fn opt_u64_unbounded(&self, k: &str) -> Result<Option<u64>> {
        let key = Self::key(k);
        match self.0.get(&key) {
            None => Ok(None),
            Some(v) => as_u64(v)
                .map(Some)
                .ok_or_else(|| refuse(format!("metadata key {key} is not an unsigned integer"))),
        }
    }

    fn req(&self, k: &str) -> Result<u64> {
        self.opt_u64(k)?
            .ok_or_else(|| refuse(format!("missing required metadata key {}", Self::key(k))))
    }

    fn nonzero(&self, k: &str) -> Result<u64> {
        let v = self.req(k)?;
        if v == 0 {
            return Err(refuse(format!(
                "metadata key {} must be non-zero",
                Self::key(k)
            )));
        }
        Ok(v)
    }

    /// An integer array, or a scalar read as a one-element array.
    fn u64s(&self, k: &str) -> Result<Option<Vec<u64>>> {
        let key = Self::key(k);
        match self.0.get(&key) {
            None => Ok(None),
            Some(GGUFValue::Array(xs)) => xs
                .iter()
                .map(|x| match x {
                    GGUFValue::Bool(b) => Some(u64::from(*b)),
                    other => as_u64(other),
                })
                .collect::<Option<Vec<_>>>()
                .map(Some)
                .ok_or_else(|| refuse(format!("metadata key {key} is not an integer array"))),
            Some(v) => as_u64(v)
                .map(|x| Some(vec![x]))
                .ok_or_else(|| refuse(format!("metadata key {key} is not an integer"))),
        }
    }

    /// `ple.layer_multipliers` are the n-gram hash multipliers, positive 64-bit integers
    /// (`qwen4_exp_embed::layer_multipliers`). A bool, float or string element, or a
    /// value <= 0, is refused (PR #7356 lane-1 finding 3). Oddness is not checked here.
    fn hash_multipliers(&self, k: &str) -> Result<()> {
        let key = Self::key(k);
        let ok = match self.0.get(&key) {
            Some(GGUFValue::Array(xs)) => xs
                .iter()
                .all(|x| !matches!(x, GGUFValue::Bool(_)) && as_u64(x).is_some_and(|v| v > 0)),
            _ => false,
        };
        if ok {
            Ok(())
        } else {
            Err(refuse(format!(
                "metadata key {key} must be an array of positive 64-bit integers"
            )))
        }
    }

    fn array_len(&self, k: &str) -> Option<usize> {
        match self.0.get(&Self::key(k)) {
            Some(GGUFValue::Array(xs)) => Some(xs.len()),
            Some(_) => Some(1),
            None => None,
        }
    }
}

/// The hyperparameters of a qwen4exp GGUF that the loader and shape contract use.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Qwen4ExpGgufMeta {
    /// `qwen4exp.block_count`: trunk layers plus MTP layers.
    pub block_count: u64,
    /// `qwen4exp.nextn_predict_layers` (0 when absent, as llama.cpp reads it).
    pub nextn_predict_layers: u64,
    /// Trunk layers: `block_count - nextn_predict_layers`.
    pub n_layer: u64,
    /// `qwen4exp.embedding_length`.
    pub n_embd: u64,
    /// Rows of `token_embd.weight`.
    pub n_vocab: u64,
    /// `qwen4exp.attention.head_count`.
    pub n_head: u64,
    /// `qwen4exp.attention.head_count_kv`.
    pub n_head_kv: u64,
    /// `qwen4exp.attention.key_length`.
    pub head_dim: u64,
    /// `qwen4exp.attention.value_length`.
    pub value_dim: u64,
    /// `qwen4exp.expert_count`.
    pub n_expert: u64,
    /// `qwen4exp.expert_feed_forward_length` (one value for every layer).
    pub n_ff_exp: u64,
    /// `qwen4exp.expert_shared_feed_forward_length`, else `feed_forward_length`.
    pub n_ff_shexp: u64,
    /// `qwen4exp.hyper_connection.count` (> 1).
    pub hc_count: u64,
    /// `qwen4exp.hyper_connection.low_rank`.
    pub hc_low_rank: u64,
    /// `qwen4exp.ssm.conv_kernel`.
    pub ssm_d_conv: u64,
    /// `qwen4exp.ssm.state_size`: head_k_dim = head_v_dim.
    pub ssm_d_state: u64,
    /// `qwen4exp.ssm.time_step_rank`: linear-attention value heads.
    pub ssm_dt_rank: u64,
    /// `qwen4exp.ssm.group_count`: linear-attention key heads.
    pub ssm_n_group: u64,
    /// `qwen4exp.attention.indexer.head_count`.
    pub indexer_n_head: u64,
    /// `qwen4exp.attention.indexer.key_length`.
    pub indexer_head_dim: u64,
    /// Per layer: Gated DeltaNet (`true`) or full attention (`false`).
    pub recurrent: Vec<bool>,
    /// `qwen4exp.ple.layers` (empty when the PLE group is absent).
    pub ple_layers: Vec<u64>,
    /// `(ple.ngram_size - 1) * ple.heads_per_ngram`.
    pub ple_n_heads: u64,
    /// `qwen4exp.embedding_length_per_layer_input`: engram row width.
    pub ple_head_dim: u64,
    /// `qwen4exp.ple.conv_kernel`.
    pub ple_conv_kernel: u64,
    /// `max(head_offset + head_vocab_size)`: fewest engram rows the gather needs.
    pub ple_min_rows: u64,
    /// `qwen4exp.expert_used_count`: routed experts per token (top-k).
    pub n_expert_used: u64,
    /// `qwen4exp.attention.indexer.top_k`: the sparse-attention token budget.
    pub indexer_top_k: u64,
    /// `qwen4exp.ple.ngram_size` (0 when the PLE group is absent).
    pub ple_ngram_size: u64,
    /// `qwen4exp.context_length`: the trained context, `None` when the header omits it.
    /// Not a dimension, so it is not held to [`MAX_HEADER_VALUE`].
    pub context_length: Option<u64>,
}

impl Qwen4ExpGgufMeta {
    /// Read the hyperparameters of a single-file qwen4exp GGUF.
    ///
    /// # Errors
    /// The file is not qwen4exp, or a required key is missing, zero or malformed;
    /// the error names the key.
    pub fn from_model(model: &GGUFModel) -> Result<Self> {
        let tensors: Vec<&TensorInfo> = model.tensors.iter().collect();
        Self::from_parts(&model.metadata, &tensors)
    }

    fn from_parts(md: &HashMap<String, GGUFValue>, tensors: &[&TensorInfo]) -> Result<Self> {
        let embd = tensors.iter().find(|t| t.name == "token_embd.weight");
        Self::from_metadata(md, embd.map(|t| t.dims.as_slice()))
    }

    pub(crate) fn from_metadata(
        md: &HashMap<String, GGUFValue>,
        token_embd_dims: Option<&[u64]>,
    ) -> Result<Self> {
        let arch = match md.get(crate::gguf::keys::GENERAL_ARCHITECTURE) {
            Some(GGUFValue::String(s)) => s.as_str(),
            _ => "",
        };
        if arch != GGUF_ARCH {
            return Err(refuse(format!(
                "general.architecture is {arch:?}, expected {GGUF_ARCH:?}"
            )));
        }
        let md = Md(md);
        let mut m = Self::default();
        m.read_trunk(&md)?;
        m.read_moe(&md)?;
        m.read_ssm_hc_indexer(&md)?;
        m.read_layer_kinds(&md)?;
        m.read_ple(&md)?;
        let embd_dims = token_embd_dims
            .ok_or_else(|| refuse("missing required tensor token_embd.weight".to_string()))?;
        // Row-major [n_vocab, n_embd]; a 0-row or non-2D embedding has no vocabulary
        // (PR #7356 lane-1 finding 4).
        m.n_vocab = match embd_dims {
            [v, _] if *v > 0 => *v,
            dims => {
                return Err(refuse(format!(
                    "tensor token_embd.weight has row-major shape {dims:?}; it needs \
                     [n_vocab > 0, n_embd]"
                )))
            },
        };
        Ok(m)
    }

    fn read_trunk(&mut self, md: &Md<'_>) -> Result<()> {
        self.block_count = md.nonzero("block_count")?;
        self.nextn_predict_layers = md.opt_u64("nextn_predict_layers")?.unwrap_or(0);
        if self.nextn_predict_layers >= self.block_count {
            return Err(refuse(format!(
                "{GGUF_ARCH}.nextn_predict_layers {} leaves no trunk layer of block_count {}",
                self.nextn_predict_layers, self.block_count
            )));
        }
        self.n_layer = self.block_count - self.nextn_predict_layers;
        self.n_embd = md.nonzero("embedding_length")?;
        self.n_head = md.nonzero("attention.head_count")?;
        self.n_head_kv = md.nonzero("attention.head_count_kv")?;
        self.head_dim = md.nonzero("attention.key_length")?;
        self.value_dim = md.nonzero("attention.value_length")?;
        self.context_length = md.opt_u64_unbounded("context_length")?;
        Ok(())
    }

    fn read_moe(&mut self, md: &Md<'_>) -> Result<()> {
        self.n_expert = md.nonzero("expert_count")?;
        self.n_expert_used = md.nonzero("expert_used_count")?;
        let key = "expert_feed_forward_length";
        let ff = md
            .u64s(key)?
            .ok_or_else(|| refuse(format!("missing required metadata key {}", Md::key(key))))?;
        self.n_ff_exp = match ff.as_slice() {
            [first, rest @ ..]
                if *first != 0 && *first <= MAX_HEADER_VALUE && rest.iter().all(|x| x == first) =>
            {
                *first
            },
            _ => {
                return Err(refuse(format!(
                    "{} must be one non-zero value (at most {MAX_HEADER_VALUE}) for every layer, got {ff:?}",
                    Md::key(key)
                )))
            },
        };
        self.n_ff_shexp = match md.opt_u64("expert_shared_feed_forward_length")? {
            Some(v) if v != 0 => v,
            _ => md.nonzero("feed_forward_length")?,
        };
        Ok(())
    }

    fn read_ssm_hc_indexer(&mut self, md: &Md<'_>) -> Result<()> {
        self.ssm_d_conv = md.nonzero("ssm.conv_kernel")?;
        md.nonzero("ssm.inner_size")?;
        self.ssm_d_state = md.nonzero("ssm.state_size")?;
        self.ssm_dt_rank = md.nonzero("ssm.time_step_rank")?;
        self.ssm_n_group = md.nonzero("ssm.group_count")?;
        self.hc_count = md.req("hyper_connection.count")?;
        if self.hc_count <= 1 {
            return Err(refuse(format!(
                "{} must be greater than one, got {}",
                Md::key("hyper_connection.count"),
                self.hc_count
            )));
        }
        self.hc_low_rank = md.nonzero("hyper_connection.low_rank")?;
        self.indexer_n_head = md.nonzero("attention.indexer.head_count")?;
        self.indexer_head_dim = md.nonzero("attention.indexer.key_length")?;
        self.indexer_top_k = md.nonzero("attention.indexer.top_k")?;
        Ok(())
    }

    /// `attention.recurrent_layers`, else `full_attention_interval` (4 when
    /// absent, as llama.cpp reads it): layer `i` is linear iff
    /// `i < n_layer && (i + 1) % interval != 0`.
    fn read_layer_kinds(&mut self, md: &Md<'_>) -> Result<()> {
        if let Some(flags) = md.u64s("attention.recurrent_layers")? {
            if flags.len() as u64 != self.block_count {
                return Err(refuse(format!(
                    "{} has {} entries, block_count is {}",
                    Md::key("attention.recurrent_layers"),
                    flags.len(),
                    self.block_count
                )));
            }
            self.recurrent = flags.iter().map(|f| *f != 0).collect();
            return Ok(());
        }
        let interval = md.opt_u64("full_attention_interval")?.unwrap_or(4);
        if interval == 0 {
            return Err(refuse(format!(
                "metadata key {} must be non-zero",
                Md::key("full_attention_interval")
            )));
        }
        self.recurrent = (0..self.block_count)
            .map(|i| i < self.n_layer && (i + 1) % interval != 0)
            .collect();
        Ok(())
    }

    /// The PLE group is optional; when `ple.layers` is present every key of it
    /// is required (llama.cpp `load_arch_hparams`).
    fn read_ple(&mut self, md: &Md<'_>) -> Result<()> {
        let Some(layers) = md.u64s("ple.layers")? else {
            return Ok(());
        };
        if layers.len() != 1 {
            return Err(refuse(format!(
                "{} lists {} layers, but only one PLE layer is supported",
                Md::key("ple.layers"),
                layers.len()
            )));
        }
        for &il in &layers {
            if !self.is_recurrent(il) {
                return Err(refuse(format!(
                    "PLE layer {il} is not a linear attention layer ({})",
                    Md::key("ple.layers")
                )));
            }
        }
        self.ple_layers = layers;
        let ngram = md.req("ple.ngram_size")?;
        if !(2..=16).contains(&ngram) {
            return Err(refuse(format!("PLE n-gram size {ngram} is out of range")));
        }
        self.ple_ngram_size = ngram;
        let per = md.nonzero("ple.heads_per_ngram")?;
        self.ple_conv_kernel = md.nonzero("ple.conv_kernel")?;
        md.opt_u64_unbounded("ple.eos_token_id")?.ok_or_else(|| {
            refuse(format!(
                "missing required metadata key {}",
                Md::key("ple.eos_token_id")
            ))
        })?;
        self.ple_head_dim = md.nonzero("embedding_length_per_layer_input")?;
        self.ple_n_heads = (ngram - 1) * per;
        if md.array_len("ple.layer_multipliers").unwrap_or(0) < ngram as usize {
            return Err(refuse(format!(
                "{} needs at least {ngram} entries",
                Md::key("ple.layer_multipliers")
            )));
        }
        md.hash_multipliers("ple.layer_multipliers")?;
        self.ple_min_rows = self.read_ple_heads(md)?;
        Ok(())
    }

    fn read_ple_heads(&self, md: &Md<'_>) -> Result<u64> {
        let heads = |k: &str| -> Result<Vec<u64>> {
            let xs = md.u64s(k)?.unwrap_or_default();
            if xs.len() as u64 != self.ple_n_heads {
                return Err(refuse(format!(
                    "{} has {} entries, PLE head count is {}",
                    Md::key(k),
                    xs.len(),
                    self.ple_n_heads
                )));
            }
            Ok(xs)
        };
        let offsets = heads("ple.head_offsets")?;
        let sizes = heads("ple.head_vocab_sizes")?;
        let mut rows = 0u64;
        for (h, (o, s)) in offsets.iter().zip(&sizes).enumerate() {
            let end = o
                .checked_add(*s)
                .filter(|e| *s != 0 && i32::try_from(*e).is_ok());
            let end = end.ok_or_else(|| {
                refuse(format!(
                    "PLE head {h} range does not fit the int32 row index"
                ))
            })?;
            rows = rows.max(end);
        }
        Ok(rows)
    }

    /// Layer `il` is a Gated DeltaNet (linear attention) layer.
    #[must_use]
    pub fn is_recurrent(&self, il: u64) -> bool {
        usize::try_from(il)
            .ok()
            .and_then(|i| self.recurrent.get(i))
            .copied()
            .unwrap_or(false)
    }

    /// Layer `il` is an MTP (nextn) layer: `n_layer <= il < block_count`.
    #[must_use]
    pub fn is_mtp(&self, il: u64) -> bool {
        il >= self.n_layer && il < self.block_count
    }

    fn is_ple(&self, il: u64) -> bool {
        self.ple_layers.contains(&il)
    }
}

fn fold_homoglyph(c: char) -> char {
    match c {
        '\u{0430}' | '\u{0410}' | '\u{03B1}' | '\u{0391}' => 'a',
        '\u{0435}' | '\u{0415}' | '\u{03B5}' | '\u{0395}' => 'e',
        '\u{043E}' | '\u{041E}' | '\u{03BF}' | '\u{039F}' => 'o',
        '\u{0440}' | '\u{0420}' | '\u{03C1}' | '\u{03A1}' => 'p',
        '\u{0441}' | '\u{0421}' => 'c',
        '\u{0445}' | '\u{0425}' | '\u{03C7}' | '\u{03A7}' => 'x',
        '\u{043C}' | '\u{041C}' | '\u{039C}' => 'm',
        '\u{0442}' | '\u{0422}' | '\u{03C4}' | '\u{03A4}' => 't',
        '\u{043D}' | '\u{041D}' | '\u{0397}' => 'h',
        '\u{043A}' | '\u{041A}' | '\u{03BA}' | '\u{039A}' => 'k',
        '\u{0432}' | '\u{0412}' | '\u{0392}' => 'b',
        '\u{0443}' | '\u{0423}' => 'y',
        other => other,
    }
}

/// Returns `true` for any Qwen4 GGUF or HF architecture identifier
/// (`qwen4exp`, `qwen4moe`, `qwen4_exp`, `qwen4_moe`, and `_text` variants),
/// folding Cyrillic/Greek homoglyphs and stripping whitespace, separators, and
/// invisible Unicode characters.
#[must_use]
pub fn is_qwen4_gguf_arch(arch: &str) -> bool {
    let alnum: String = arch
        .chars()
        .map(fold_homoglyph)
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    matches!(
        alnum.as_str(),
        "qwen4exp" | "qwen4exptext" | "qwen4moe" | "qwen4moetext" | "qwen4"
    ) || apr_format::qwen4_exp::is_qwen4_exp(Some(alnum.as_str()), &[])
}

/// The file's `general.architecture` is a Qwen4 architecture (`qwen4exp`, `qwen4moe`, `qwen4_moe`).
#[must_use]
pub fn is_qwen4exp_gguf(model: &GGUFModel) -> bool {
    model.architecture().is_some_and(is_qwen4_gguf_arch)
}

// ---------------------------------------------------------------------------
// Tensor-name mapping
// ---------------------------------------------------------------------------

const GLOBAL: [(&str, TensorFamily); 7] = [
    ("token_embd.weight", TensorFamily::Embedding),
    ("output.weight", TensorFamily::Embedding),
    ("output_hc_norm.weight", TensorFamily::HyperConnection),
    ("output_hc_down.weight", TensorFamily::HyperConnection),
    ("output_hc_up.weight", TensorFamily::HyperConnection),
    (ENGRAM_TENSOR, TensorFamily::NgramEmbedding),
    ("per_layer_token_embd.scale", TensorFamily::NgramEmbedding),
];

const HC: [&str; 10] = [
    "hc_attn_norm.weight",
    "hc_attn_up.weight",
    "hc_attn_down_inject.weight",
    "hc_attn_down.weight",
    "hc_attn_inject.weight",
    "hc_ffn_norm.weight",
    "hc_ffn_up.weight",
    "hc_ffn_down_inject.weight",
    "hc_ffn_down.weight",
    "hc_ffn_inject.weight",
];

const MOE: [&str; 9] = [
    "ffn_gate_inp.weight",
    "ffn_down_exps.weight",
    "ffn_gate_up_exps.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_gate_inp_shexp.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
];

const LINEAR: [&str; 11] = [
    "attn_qkv_gate.weight",
    "attn_qkv.weight",
    "attn_gate.weight",
    "ssm_conv1d.weight",
    "ssm_dt.bias",
    "ssm_a",
    "ssm_beta_alpha.weight",
    "ssm_beta.weight",
    "ssm_alpha.weight",
    "ssm_norm.weight",
    "ssm_out.weight",
];

const FULL: [&str; 11] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_qkv.weight",
    "attn_qkv.bias",
    "attn_q.bias",
    "attn_k.bias",
    "attn_v.bias",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
];

const INDEXER: [&str; 4] = [
    "indexer.q_proj.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.k_norm.weight",
];

const PLE: [&str; 6] = [
    "ple_key.weight",
    "ple_value.weight",
    "ple_norm_key.weight",
    "ple_norm_query.weight",
    "ple_norm_conv.weight",
    "ple_conv1d.weight",
];

const NEXTN: [&str; 6] = [
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.hc_head_norm.weight",
    "nextn.hc_head_down.weight",
    "nextn.hc_head_up.weight",
];

/// `blk.{il}.{rest}` → `(il, rest)`; `il` must be canonical decimal: all digits, no sign,
/// and no leading zero (`blk.04.x` is not layer 4).
fn split_block(name: &str) -> Option<(u64, &str)> {
    let tail = name.strip_prefix("blk.")?;
    let (idx, rest) = tail.split_once('.')?;
    let leading_zero = idx.len() > 1 && idx.starts_with('0');
    if idx.is_empty() || leading_zero || !idx.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((idx.parse().ok()?, rest))
}

/// The family of a per-block tensor `rest` of layer `il`, by layer kind.
fn block_family(rest: &str, il: u64, meta: &Qwen4ExpGgufMeta) -> Option<TensorFamily> {
    if HC.contains(&rest) {
        return Some(TensorFamily::HyperConnection);
    }
    if MOE.contains(&rest) {
        return Some(TensorFamily::Moe);
    }
    if meta.is_ple(il) && PLE.contains(&rest) {
        return Some(TensorFamily::PerLayerEmbedding);
    }
    if meta.is_recurrent(il) {
        return LINEAR
            .contains(&rest)
            .then_some(TensorFamily::LinearAttention);
    }
    if FULL.contains(&rest) {
        return Some(TensorFamily::FullAttention);
    }
    INDEXER.contains(&rest).then_some(TensorFamily::Indexer)
}

/// Map a qwen4exp GGUF tensor name to its family; `None` when the name is not
/// part of the architecture at that layer (wrong layer kind, out of range,
/// another arch's spelling, a vision tensor).
#[must_use]
pub fn map_gguf_tensor(name: &str, meta: &Qwen4ExpGgufMeta) -> Option<TensorFamily> {
    if let Some((_, fam)) = GLOBAL.iter().find(|(n, _)| *n == name) {
        return Some(*fam);
    }
    let (il, rest) = split_block(name)?;
    if il >= meta.block_count {
        return None;
    }
    if meta.is_mtp(il) {
        let ok = NEXTN.contains(&rest) || block_family(rest, il, meta).is_some();
        return ok.then_some(TensorFamily::Mtp);
    }
    block_family(rest, il, meta)
}

/// Names in `model` that [`map_gguf_tensor`] cannot map, in file order.
#[must_use]
pub fn unmapped_tensors(model: &GGUFModel, meta: &Qwen4ExpGgufMeta) -> Vec<String> {
    model
        .tensors
        .iter()
        .filter(|t| map_gguf_tensor(&t.name, meta).is_none())
        .map(|t| t.name.clone())
        .collect()
}

/// A `blk.N.nextn.*` name, at any layer: an MTP tensor whatever the metadata says.
fn is_nextn_name(name: &str) -> bool {
    split_block(name).is_some_and(|(_, rest)| rest.starts_with("nextn."))
}

/// The MTP tensors among `names`: every tensor of layers `n_layer..block_count`, plus every
/// `blk.N.nextn.*` tensor even when `nextn_predict_layers` is 0 or absent (PR #7356 lane-1
/// finding 2). The MTP head itself is #7333.
fn mtp_names<'a>(names: impl Iterator<Item = &'a str>, meta: &Qwen4ExpGgufMeta) -> Vec<String> {
    names
        .filter(|n| map_gguf_tensor(n, meta) == Some(TensorFamily::Mtp) || is_nextn_name(n))
        .map(str::to_string)
        .collect()
}

/// The MTP tensors of `model` (see [`mtp_names`]), in file order.
#[must_use]
pub fn mtp_tensors(model: &GGUFModel, meta: &Qwen4ExpGgufMeta) -> Vec<String> {
    mtp_names(model.tensors.iter().map(|t| t.name.as_str()), meta)
}

/// The header, or, when it does not parse (a lone shard, a broken header), the MTP refusal
/// for named `blk.N.nextn.*` tensors ahead of the metadata error. The load and the dry run
/// both read the header through here, so they fail the same way on the same file.
fn meta_or_nextn_refusal(
    names: &[&str],
    meta: Result<Qwen4ExpGgufMeta>,
) -> Result<Qwen4ExpGgufMeta> {
    meta.or_else(|e| {
        let nextn: Vec<&str> = names.iter().copied().filter(|n| is_nextn_name(n)).collect();
        crate::qwen4_exp::mtp_refusal(&nextn).map_err(refuse)?;
        Err(e)
    })
}

// ---------------------------------------------------------------------------
// Shape contract (LAYOUT-001)
// ---------------------------------------------------------------------------

/// ggml dims (`ne0` first, as on disk and in llama.cpp) → row-major shape.
#[must_use]
pub fn row_major_shape(ggml_dims: &[u64]) -> Vec<usize> {
    ggml_dims.iter().rev().map(|d| *d as usize).collect()
}

/// How one expected tensor is matched.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Need {
    /// Must be present with exactly this shape.
    Required,
    /// May be absent; when present the shape must match.
    Optional,
    /// Must be present; element count must match (llama.cpp `TENSOR_ALLOW_RESHAPE`).
    Reshape,
}

/// The shape contract's view of a tensor set.
///
/// With `sink = None` the first breach is returned as the refusal (the load path). With a
/// sink, every breach is recorded as a [`TensorDiagnostic`] and the walk carries on (the
/// dry run, [`dry_run_qwen4exp_gguf`]). Both modes run the same `check_*` functions, so the
/// contract has one definition.
struct Shapes<'a> {
    /// Every copy of a name, in file order. A load refuses duplicates before the walk; the
    /// dry run walks them all, so each copy is checked.
    by_name: HashMap<&'a str, Vec<&'a TensorInfo>>,
    sink: Option<RefCell<Vec<TensorDiagnostic>>>,
    /// Every present name the walk looked up. A mapped name outside it is never shape-checked
    /// (a merged form is present, or the contract has no shape for it); the dry run reports
    /// it as [`TensorIssue::Unchecked`] instead of leaving it out of the diagnostics.
    examined: RefCell<HashSet<&'a str>>,
}

impl<'a> Shapes<'a> {
    fn new(tensors: &[&'a TensorInfo], sink: Option<RefCell<Vec<TensorDiagnostic>>>) -> Self {
        let mut by_name: HashMap<&'a str, Vec<&'a TensorInfo>> = HashMap::new();
        for &t in tensors {
            by_name.entry(t.name.as_str()).or_default().push(t);
        }
        Self {
            by_name,
            sink,
            examined: RefCell::new(HashSet::new()),
        }
    }

    /// Every copy of `name`; marks it examined. Every `check_*` reads tensors through here.
    fn copies(&self, name: &str) -> &[&'a TensorInfo] {
        match self.by_name.get_key_value(name) {
            Some((key, copies)) => {
                self.examined.borrow_mut().insert(key);
                copies.as_slice()
            },
            None => &[],
        }
    }

    fn get(&self, name: &str) -> Option<&'a TensorInfo> {
        self.copies(name).first().copied()
    }

    /// Record `d` (dry run) or refuse with its message (load).
    fn emit(&self, d: TensorDiagnostic) -> Result<()> {
        match &self.sink {
            Some(sink) => {
                sink.borrow_mut().push(d);
                Ok(())
            },
            None => Err(refuse(d.message)),
        }
    }

    fn check(&self, name: &str, ggml: &[u64], need: Need) -> Result<()> {
        let copies = self.copies(name);
        if copies.is_empty() && need != Need::Optional {
            return self.emit(TensorDiagnostic::missing(name));
        }
        copies
            .iter()
            .try_for_each(|t| self.check_one(t, ggml, need))
    }

    fn check_one(&self, t: &TensorInfo, ggml: &[u64], need: Need) -> Result<()> {
        let name = t.name.as_str();
        let want = row_major_shape(ggml);
        let got: Vec<usize> = t.dims.iter().map(|d| *d as usize).collect();
        let ok = if need == Need::Reshape {
            // Checked: a crafted file's dims must not overflow the count (round 3, F1).
            let count = |d: &[usize]| d.iter().try_fold(1usize, |a, x| a.checked_mul(*x));
            count(&got).is_some() && count(&got) == count(&want)
        } else {
            got == want
        };
        if ok {
            return Ok(());
        }
        let message = format!(
            "tensor {name} has row-major shape {got:?}, the contract wants {want:?} (LAYOUT-001)"
        );
        self.emit(TensorDiagnostic {
            tensor: name.to_string(),
            kind: TensorIssue::ShapeMismatch,
            expected: Some(want),
            rows_are_minimum: false,
            found: Some(got),
            message,
        })
    }

    /// Either the merged `[a | b]` tensor, or both halves.
    fn merged(&self, merged: &str, a: &str, b: &str, n_in: u64, n_a: u64, n_b: u64) -> Result<()> {
        if self.get(merged).is_some() {
            return self.check(merged, &[n_in, n_a + n_b], Need::Required);
        }
        self.check(a, &[n_in, n_a], Need::Required)?;
        self.check(b, &[n_in, n_b], Need::Required)
    }
}

fn blk(il: u64, rest: &str) -> String {
    format!("blk.{il}.{rest}")
}

fn check_globals(s: &Shapes<'_>, m: &Qwen4ExpGgufMeta) -> Result<()> {
    let (e, hc, lr) = (m.n_embd, m.hc_count, m.hc_low_rank);
    s.check("token_embd.weight", &[e, m.n_vocab], Need::Required)?;
    s.check("output.weight", &[e, m.n_vocab], Need::Optional)?;
    s.check("output_hc_norm.weight", &[e, hc], Need::Reshape)?;
    s.check("output_hc_down.weight", &[hc * e, lr], Need::Required)?;
    s.check("output_hc_up.weight", &[lr, hc * e], Need::Required)?;
    if m.ple_n_heads == 0 {
        return Ok(());
    }
    check_engram(s, m)?;
    for scale in s.copies("per_layer_token_embd.scale") {
        if scale.qtype != GGUF_TYPE_F32 {
            s.emit(TensorDiagnostic::named(
                "per_layer_token_embd.scale",
                TensorIssue::WrongType,
                "per_layer_token_embd.scale must be F32".to_string(),
            ))?;
        }
    }
    Ok(())
}

/// The engram is row-major `[rows, ple_head_dim]`; rows may be padded above the head ranges.
fn check_engram(s: &Shapes<'_>, m: &Qwen4ExpGgufMeta) -> Result<()> {
    let copies = s.copies(ENGRAM_TENSOR);
    if copies.is_empty() {
        return s.emit(TensorDiagnostic::missing(ENGRAM_TENSOR));
    }
    copies.iter().try_for_each(|t| check_engram_one(s, m, t))
}

fn check_engram_one(s: &Shapes<'_>, m: &Qwen4ExpGgufMeta, t: &TensorInfo) -> Result<()> {
    let ok =
        matches!(t.dims.as_slice(), [rows, w] if *w == m.ple_head_dim && *rows >= m.ple_min_rows);
    if ok {
        return Ok(());
    }
    let message = format!(
        "tensor {ENGRAM_TENSOR} has row-major shape {:?}, the contract wants [>= {}, {}] (LAYOUT-001)",
        t.dims, m.ple_min_rows, m.ple_head_dim
    );
    s.emit(TensorDiagnostic {
        tensor: ENGRAM_TENSOR.to_string(),
        kind: TensorIssue::ShapeMismatch,
        expected: Some(row_major_shape(&[m.ple_head_dim, m.ple_min_rows])),
        rows_are_minimum: true,
        found: Some(t.dims.iter().map(|d| *d as usize).collect()),
        message,
    })
}

fn check_hc(s: &Shapes<'_>, il: u64, m: &Qwen4ExpGgufMeta) -> Result<()> {
    let (e, hc, lr) = (m.n_embd, m.hc_count, m.hc_low_rank);
    let hd = hc * e;
    for part in ["attn", "ffn"] {
        s.check(
            &blk(il, &format!("hc_{part}_norm.weight")),
            &[e, hc],
            Need::Reshape,
        )?;
        s.check(
            &blk(il, &format!("hc_{part}_up.weight")),
            &[lr, hd],
            Need::Required,
        )?;
        s.merged(
            &blk(il, &format!("hc_{part}_down_inject.weight")),
            &blk(il, &format!("hc_{part}_down.weight")),
            &blk(il, &format!("hc_{part}_inject.weight")),
            hd,
            lr,
            hc,
        )?;
    }
    Ok(())
}

fn check_full_attention(s: &Shapes<'_>, il: u64, m: &Qwen4ExpGgufMeta) -> Result<()> {
    let e = m.n_embd;
    let q = m.head_dim * m.n_head * 2; // [q | gate] per head
    let k = m.head_dim * m.n_head_kv;
    let v = m.value_dim * m.n_head_kv;
    if s.get(&blk(il, "attn_qkv.weight")).is_some() {
        s.check(&blk(il, "attn_qkv.weight"), &[e, q + k + v], Need::Required)?;
    } else {
        s.check(&blk(il, "attn_q.weight"), &[e, q], Need::Required)?;
        s.check(&blk(il, "attn_k.weight"), &[e, k], Need::Required)?;
        s.check(&blk(il, "attn_v.weight"), &[e, v], Need::Required)?;
    }
    s.check(
        &blk(il, "attn_output.weight"),
        // Each head emits value_dim values (attn_v is value_dim * n_head_kv wide).
        &[m.value_dim * m.n_head, e],
        Need::Required,
    )?;
    s.check(
        &blk(il, "attn_q_norm.weight"),
        &[m.head_dim],
        Need::Required,
    )?;
    s.check(
        &blk(il, "attn_k_norm.weight"),
        &[m.head_dim],
        Need::Required,
    )?;
    let idx = m.indexer_head_dim;
    s.check(
        &blk(il, "indexer.q_proj.weight"),
        &[e, m.indexer_n_head * idx],
        Need::Required,
    )?;
    s.check(&blk(il, "indexer.k_proj.weight"), &[e, idx], Need::Required)?;
    s.check(&blk(il, "indexer.q_norm.weight"), &[idx], Need::Required)?;
    s.check(&blk(il, "indexer.k_norm.weight"), &[idx], Need::Required)
}

fn check_linear_attention(s: &Shapes<'_>, il: u64, m: &Qwen4ExpGgufMeta) -> Result<()> {
    let e = m.n_embd;
    let key_dim = m.ssm_d_state * m.ssm_n_group;
    let value_dim = m.ssm_d_state * m.ssm_dt_rank;
    let conv_dim = key_dim * 2 + value_dim;
    s.merged(
        &blk(il, "attn_qkv_gate.weight"),
        &blk(il, "attn_qkv.weight"),
        &blk(il, "attn_gate.weight"),
        e,
        conv_dim,
        value_dim,
    )?;
    s.check(
        &blk(il, "ssm_conv1d.weight"),
        &[m.ssm_d_conv, conv_dim],
        Need::Required,
    )?;
    s.check(&blk(il, "ssm_dt.bias"), &[m.ssm_dt_rank], Need::Required)?;
    s.check(&blk(il, "ssm_a"), &[m.ssm_dt_rank], Need::Required)?;
    s.merged(
        &blk(il, "ssm_beta_alpha.weight"),
        &blk(il, "ssm_beta.weight"),
        &blk(il, "ssm_alpha.weight"),
        e,
        m.ssm_dt_rank,
        m.ssm_dt_rank,
    )?;
    s.check(
        &blk(il, "ssm_norm.weight"),
        &[m.ssm_d_state],
        Need::Required,
    )?;
    s.check(&blk(il, "ssm_out.weight"), &[value_dim, e], Need::Required)
}

fn check_ple(s: &Shapes<'_>, il: u64, m: &Qwen4ExpGgufMeta) -> Result<()> {
    let (e, hc) = (m.n_embd, m.hc_count);
    // The projections read the gathered engram rows: ple_n_heads rows of ple_head_dim each
    // (`build_inp_ple`, qwen4_exp_embed.rs `key_proj [C*H, embed_dim]`, `value_proj
    // [H, embed_dim]`). llama.cpp b12557 declares the input as n_embd (qwen4exp.cpp:292-293),
    // which only equals ple_embd on the published config; the width is ple_embd.
    let pe = m.ple_n_heads * m.ple_head_dim;
    s.check(&blk(il, "ple_key.weight"), &[pe, hc * e], Need::Required)?;
    s.check(&blk(il, "ple_value.weight"), &[pe, e], Need::Required)?;
    for n in [
        "ple_norm_key.weight",
        "ple_norm_query.weight",
        "ple_norm_conv.weight",
    ] {
        s.check(&blk(il, n), &[e, hc], Need::Reshape)?;
    }
    s.check(
        &blk(il, "ple_conv1d.weight"),
        &[m.ple_conv_kernel, hc * e],
        Need::Required,
    )
}

fn check_moe(s: &Shapes<'_>, il: u64, m: &Qwen4ExpGgufMeta) -> Result<()> {
    let (e, ff, x, sh) = (m.n_embd, m.n_ff_exp, m.n_expert, m.n_ff_shexp);
    s.check(&blk(il, "ffn_gate_inp.weight"), &[e, x], Need::Required)?;
    s.check(
        &blk(il, "ffn_down_exps.weight"),
        &[ff, e, x],
        Need::Required,
    )?;
    if s.get(&blk(il, "ffn_gate_up_exps.weight")).is_some() {
        s.check(
            &blk(il, "ffn_gate_up_exps.weight"),
            &[e, 2 * ff, x],
            Need::Required,
        )?;
    } else {
        s.check(
            &blk(il, "ffn_gate_exps.weight"),
            &[e, ff, x],
            Need::Required,
        )?;
        s.check(&blk(il, "ffn_up_exps.weight"), &[e, ff, x], Need::Required)?;
    }
    s.check(&blk(il, "ffn_gate_inp_shexp.weight"), &[e], Need::Required)?;
    s.check(&blk(il, "ffn_gate_shexp.weight"), &[e, sh], Need::Required)?;
    s.check(&blk(il, "ffn_up_shexp.weight"), &[e, sh], Need::Required)?;
    s.check(&blk(il, "ffn_down_shexp.weight"), &[sh, e], Need::Required)
}

fn check_nextn(s: &Shapes<'_>, il: u64, m: &Qwen4ExpGgufMeta) -> Result<()> {
    let (e, hc, lr) = (m.n_embd, m.hc_count, m.hc_low_rank);
    s.check(
        &blk(il, "nextn.eh_proj.weight"),
        &[2 * e, e],
        Need::Required,
    )?;
    s.check(&blk(il, "nextn.enorm.weight"), &[e], Need::Required)?;
    s.check(&blk(il, "nextn.hnorm.weight"), &[e, hc], Need::Reshape)?;
    s.check(
        &blk(il, "nextn.hc_head_norm.weight"),
        &[e, hc],
        Need::Reshape,
    )?;
    s.check(
        &blk(il, "nextn.hc_head_down.weight"),
        &[hc * e, lr],
        Need::Required,
    )?;
    s.check(
        &blk(il, "nextn.hc_head_up.weight"),
        &[lr, hc * e],
        Need::Required,
    )
}

fn check_block(s: &Shapes<'_>, il: u64, m: &Qwen4ExpGgufMeta) -> Result<()> {
    check_hc(s, il, m)?;
    if m.is_recurrent(il) {
        check_linear_attention(s, il, m)?;
    } else {
        check_full_attention(s, il, m)?;
    }
    if m.is_ple(il) {
        check_ple(s, il, m)?;
    }
    check_moe(s, il, m)?;
    if m.is_mtp(il) {
        check_nextn(s, il, m)?;
    }
    Ok(())
}

fn check_shapes_of(tensors: &[&TensorInfo], meta: &Qwen4ExpGgufMeta) -> Result<()> {
    let names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    if let Some(d) = duplicate_diagnostics(&names).into_iter().next() {
        return Err(refuse(d.message));
    }
    walk_contract(&Shapes::new(tensors, None), meta)
}

/// The whole LAYOUT-001 contract: globals, then every block in layer order.
fn walk_contract(s: &Shapes<'_>, meta: &Qwen4ExpGgufMeta) -> Result<()> {
    check_globals(s, meta)?;
    for il in 0..meta.block_count {
        check_block(s, il, meta)?;
    }
    Ok(())
}

/// Check every required tensor is present once, with its contract shape.
///
/// # Errors
/// A tensor name appears twice, a required tensor is missing, or a tensor's row-major
/// shape is not the one the ggml-order contract implies; the error names the tensor.
pub fn check_shapes(model: &GGUFModel, meta: &Qwen4ExpGgufMeta) -> Result<()> {
    let tensors: Vec<&TensorInfo> = model.tensors.iter().collect();
    check_shapes_of(&tensors, meta)
}

// ---------------------------------------------------------------------------
// Refusals: the vision tower (mmproj) and the MTP directory
// ---------------------------------------------------------------------------

fn is_vision_tensor(name: &str) -> bool {
    name.starts_with("v.") || name.starts_with("mm.")
}

/// Refuse a file that is not the text model: the mmproj vision tower (by file
/// name, a `clip` architecture, or any `v.*` / `mm.*` tensor) and anything
/// under an `MTP` directory.
///
/// # Errors
/// The file is the vision tower or the MTP directory; the error names which.
pub fn refuse_non_text_file(path: &Path, model: &GGUFModel) -> Result<()> {
    let file = path.file_name().and_then(|f| f.to_str()).unwrap_or("");
    if file.to_ascii_lowercase().contains("mmproj") || model.architecture() == Some("clip") {
        return Err(refuse(format!(
            "{} is the qwen4exp vision tower (mmproj); only the text model loads",
            path.display()
        )));
    }
    if let Some(t) = model.tensors.iter().find(|t| is_vision_tensor(&t.name)) {
        return Err(refuse(format!(
            "{} carries vision tower tensor {}; only the text model loads",
            path.display(),
            t.name
        )));
    }
    let in_mtp_dir = path
        .parent()
        .into_iter()
        .flat_map(Path::components)
        .any(|c| {
            c.as_os_str()
                .to_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("mtp"))
        });
    if in_mtp_dir {
        return Err(refuse(format!(
            "{}: {} is under the MTP directory; the MTP head is not loaded here (#7333)",
            crate::qwen4_exp::MTP_REFUSAL_ID,
            path.display()
        )));
    }
    Ok(())
}

/// The qwen4exp GGUF load entry (#7334, #7333, #8324): metadata, then the exact
/// `blk.N.nextn.<suffix>` allowlist, then the LAYOUT-001 shape contract. The dense loader
/// (`QuantizedGGUFTransformer::from_gguf`) calls it for every `qwen4exp` file before it reads
/// a config or a weight.
///
/// MTP tensors no longer refuse the load (R419): they are validated here and skipped by
/// [`plan_qwen4exp_load`]. Only turning MTP on refuses ([`Qwen4ExpLoadPlan::enable_mtp`]).
///
/// # Errors
/// A missing or malformed key (a broken header with `blk.N.nextn.*` tensors is refused
/// `QWEN4EXP-MTP-REFUSED` first), a `nextn.` tensor off the allowlist, a duplicated tensor
/// name, a tensor that breaks the shape contract, or a tensor name the layout does not map
/// (unmapped or extra, named).
pub fn load_qwen4exp_gguf(model: &GGUFModel) -> Result<Qwen4ExpGgufMeta> {
    let names: Vec<&str> = model.tensors.iter().map(|t| t.name.as_str()).collect();
    let meta = meta_or_nextn_refusal(&names, Qwen4ExpGgufMeta::from_model(model))?;
    let all: Vec<&TensorInfo> = model.tensors.iter().collect();
    check_nextn_allowlist(&all, &meta)?;
    check_shapes(model, &meta)?;
    refuse_unmapped(&all, &meta)?;
    Ok(meta)
}

/// The dense GGUF loaders must hand `model` to [`dense_loader_refusal`]: its architecture is
/// `qwen4exp`, or it has no `general.architecture` at all and carries `blk.N.nextn.*`
/// tensors. The second case is a non-first `gguf-split` shard opened on its own, which has
/// only the split keys (PR #7356 round 3, lane 1 F2); without it that shard fails on the
/// missing architecture and its MTP tensors are never named.
#[must_use]
pub fn dense_loader_must_refuse(model: &GGUFModel) -> bool {
    match model.architecture() {
        Some(arch) => is_qwen4_gguf_arch(arch),
        None => model.tensors.iter().any(|t| is_nextn_name(&t.name)),
    }
}

/// What the dense loader returns for a Qwen4 (`qwen4exp` / `qwen4moe` / `qwen4_moe`) file:
/// the [`load_qwen4exp_gguf`] refusal for `qwen4exp`, or the named Qwen4 refusal.
#[must_use]
pub fn dense_loader_refusal(model: &GGUFModel) -> RealizarError {
    if let Some(arch) = model.architecture() {
        if arch != GGUF_ARCH && is_qwen4_gguf_arch(arch) {
            return refuse(apr_format::qwen4_exp::refusal_reason(
                &apr_format::qwen4_exp::UNSUPPORTED_OP_NAMES,
            ));
        }
    }
    match load_qwen4exp_gguf(model) {
        Err(e) => e,
        Ok(_) => refuse(format!(
            "architecture '{GGUF_ARCH}' passed the load contract, but the dense GGUF forward \
             does not run it; unsupported ops: {}",
            apr_format::qwen4_exp::UNSUPPORTED_OP_NAMES.join(", ")
        )),
    }
}

// ---------------------------------------------------------------------------
// R419 (#8324): MTP tensors are validated and skipped; only enabling MTP refuses
// ---------------------------------------------------------------------------

/// Scope: this inspects only names containing `nextn.`. A tensor in an MTP layer without
/// that substring (for example `blk.4.attn_q.weight`) is not on this allowlist; it is
/// skipped because [`map_gguf_tensor`] maps it to `Mtp` (and [`refuse_unmapped`] refuses
/// any name the map cannot place), then checked for dtype, alignment and bounds.
///
/// Refuse every `nextn.` tensor that is not EXACTLY `blk.N.<one of NEXTN>` with `N` an MTP
/// layer (`n_layer..block_count`). There is no prefix wildcard: an unknown suffix, a layer
/// index that is not canonical decimal (a sign, a leading zero, empty), a trunk layer and a layer past `block_count` are each
/// refused by name. The dtype is checked too: `nextn.enorm.weight` is the one 1-D tensor of
/// the six and must be F32. The other five are 2-D (`hnorm` and `hc_head_norm` are
/// `[n_embd, hc_count]`) and a quantizer may legitimately retype them, so they only need a
/// type with a known byte layout. No real A3B file was read to confirm their stored types.
fn check_nextn_allowlist(tensors: &[&TensorInfo], meta: &Qwen4ExpGgufMeta) -> Result<()> {
    for t in tensors {
        let name = t.name.as_str();
        if !name.contains("nextn.") {
            continue;
        }
        let Some((il, rest)) = split_block(name) else {
            return Err(refuse(format!(
                "tensor {name} is not on the nextn allowlist: it is not blk.N.nextn.<suffix> \
                 with a canonical decimal layer index N"
            )));
        };
        if !NEXTN.contains(&rest) {
            return Err(refuse(format!(
                "tensor {name} is not on the nextn allowlist: unknown suffix {rest} \
                 (allowed: {})",
                NEXTN.join(", ")
            )));
        }
        if !meta.is_mtp(il) {
            return Err(refuse(format!(
                "tensor {name} is not on the nextn allowlist: layer {il} is not an MTP layer \
                 (MTP layers are {}..{})",
                meta.n_layer, meta.block_count
            )));
        }
        if rest == "nextn.enorm.weight" && t.qtype != GGUF_TYPE_F32 {
            return Err(refuse(format!(
                "tensor {name} has ggml type {}, the contract wants F32 (0)",
                t.qtype
            )));
        }
        super::ggml_type_table::byte_size(t.qtype, &t.dims)
            .map_err(|e| refuse(format!("tensor {name} has an unusable dtype: {e}")))?;
    }
    Ok(())
}

/// Refuse every tensor name [`map_gguf_tensor`] cannot map (an unknown or extra tensor),
/// by name, sorted. The single-file load and the split validator both run it.
fn refuse_unmapped(tensors: &[&TensorInfo], meta: &Qwen4ExpGgufMeta) -> Result<()> {
    let mut unmapped: Vec<&str> = tensors
        .iter()
        .map(|t| t.name.as_str())
        .filter(|n| map_gguf_tensor(n, meta).is_none())
        .collect();
    if unmapped.is_empty() {
        return Ok(());
    }
    unmapped.sort_unstable();
    Err(refuse(format!(
        "{} unmapped or extra tensor(s) outside the {GGUF_ARCH} layout: {}",
        unmapped.len(),
        unmapped.join(", ")
    )))
}

/// Where one tensor's bytes sit: the shard that owns it and its checked byte range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedTensor {
    /// Tensor name.
    pub name: String,
    /// `split.no` of the shard that holds it (0 for a single file).
    pub shard: usize,
    /// Absolute byte offset in that shard's file.
    pub offset: u64,
    /// Byte length.
    pub bytes: u64,
}

/// What a qwen4exp load reads and what it skips (R419, #8324).
///
/// Every tensor of the MTP layers (`n_layer..block_count`, which holds every allowlisted
/// `blk.N.nextn.*` tensor) is in `skipped_mtp`: validated like any other tensor (name,
/// shape, dtype, alignment, bounds, owning shard) and never read into the runtime state.
/// `loaded.len() + skipped_mtp.len() == tensor_count`, the count the headers declare.
#[derive(Debug, Clone)]
pub struct Qwen4ExpLoadPlan {
    /// The header.
    pub meta: Qwen4ExpGgufMeta,
    /// The tensors the runtime state is built from, in file order. No MTP tensor is here.
    pub loaded: Vec<PlannedTensor>,
    /// The MTP tensors, checked and skipped.
    pub skipped_mtp: Vec<PlannedTensor>,
    /// Tensors the GGUF headers declare, summed over the shards.
    pub tensor_count: usize,
}

impl Qwen4ExpLoadPlan {
    /// Turning the MTP head (speculative decoding) on. Always refused: the head is not
    /// implemented and its tensors were skipped, so there is nothing to run it from.
    ///
    /// # Errors
    /// Always, led by [`crate::qwen4_exp::MTP_REFUSAL_ID`] and naming the skipped tensors.
    pub fn enable_mtp(&self) -> Result<()> {
        let names: Vec<&str> = self.skipped_mtp.iter().map(|t| t.name.as_str()).collect();
        crate::qwen4_exp::mtp_refusal(&names).map_err(refuse)?;
        Err(refuse(format!(
            "{}: MTP cannot be enabled; this file carries no MTP tensors and the head is \
             not implemented",
            crate::qwen4_exp::MTP_REFUSAL_ID
        )))
    }
}

/// One tensor's checked placement in shard `shard` of length `file_len` bytes.
fn place_tensor(
    t: &TensorInfo,
    shard: usize,
    model: &GGUFModel,
    file_len: u64,
) -> Result<PlannedTensor> {
    let name = t.name.as_str();
    // The default applies only when the key is absent; a present but non-unsigned or invalid
    // value is refused, never replaced by 32.
    let align = GGUFModel::general_alignment_with_op(OP, &model.metadata)?;
    if t.offset % align != 0 {
        return Err(refuse(format!(
            "tensor {name} has data offset {} in shard {shard}, which is not aligned to \
             {align} bytes",
            t.offset
        )));
    }
    let bytes = super::ggml_type_table::byte_size(t.qtype, &t.dims)
        .map_err(|e| refuse(format!("tensor {name} has an unusable dtype: {e}")))?
        as u64;
    let range = (model.tensor_data_start as u64)
        .checked_add(t.offset)
        .and_then(|start| Some((start, start.checked_add(bytes)?)));
    match range {
        Some((start, end)) if end <= file_len => Ok(PlannedTensor {
            name: name.to_string(),
            shard,
            offset: start,
            bytes,
        }),
        _ => Err(refuse(format!(
            "tensor {name} is out of bounds: data offset {} plus {bytes} bytes runs past \
             the {file_len} bytes of shard {shard}",
            t.offset
        ))),
    }
}

/// Split the tensors of `parts` (shard, file length; in `split.no` order) into loaded and
/// skipped-MTP, checking every one of them, skipped or not, with [`place_tensor`].
fn plan_parts(meta: Qwen4ExpGgufMeta, parts: &[(&GGUFModel, u64)]) -> Result<Qwen4ExpLoadPlan> {
    let mut loaded = Vec::new();
    let mut skipped_mtp = Vec::new();
    let mut declared: u64 = 0;
    for (shard, (model, file_len)) in parts.iter().enumerate() {
        declared = declared.saturating_add(model.header.tensor_count);
        for t in &model.tensors {
            let placed = place_tensor(t, shard, model, *file_len)?;
            // Both callers have refused every unmapped name ([`refuse_unmapped`]), and
            // `map_gguf_tensor` answers `Mtp` for every mapped name in an MTP layer and never
            // outside one, so no MTP-layer tensor reaches `loaded`. Only the `nextn.` names
            // are checked against the exact allowlist; the rest of an MTP layer is skipped on
            // the strength of that trunk-name map alone.
            if map_gguf_tensor(&t.name, &meta) == Some(TensorFamily::Mtp) {
                skipped_mtp.push(placed);
            } else {
                loaded.push(placed);
            }
        }
    }
    let tensor_count = loaded.len() + skipped_mtp.len();
    if tensor_count as u64 != declared {
        return Err(refuse(format!(
            "the headers declare {declared} tensors but {} would be loaded and {} skipped",
            loaded.len(),
            skipped_mtp.len()
        )));
    }
    Ok(Qwen4ExpLoadPlan {
        meta,
        loaded,
        skipped_mtp,
        tensor_count,
    })
}

/// The load plan of a single-file qwen4exp GGUF of `file_len` bytes: [`load_qwen4exp_gguf`],
/// then every tensor placed and the MTP tensors skipped.
///
/// # Errors
/// Whatever [`load_qwen4exp_gguf`] refuses (a tensor name outside the layout among them), a `general.alignment` that is present but unreadable, a tensor whose
/// offset is misaligned or whose
/// bytes run past `file_len` (skipped MTP tensors included), or a header tensor count that
/// does not equal loaded + skipped.
pub fn plan_qwen4exp_load(model: &GGUFModel, file_len: u64) -> Result<Qwen4ExpLoadPlan> {
    let meta = load_qwen4exp_gguf(model)?;
    plan_parts(meta, &[(model, file_len)])
}

/// The load plan of a split qwen4exp GGUF; `file_lens[i]` is the byte length of `shards[i]`.
///
/// # Errors
/// Whatever [`validate_split_set`] refuses (a tensor owned by two shards among them), a
/// length list that does not match the shards, or any [`plan_qwen4exp_load`] placement
/// refusal.
pub fn plan_qwen4exp_split_load(
    shards: &[GGUFModel],
    file_lens: &[u64],
) -> Result<Qwen4ExpLoadPlan> {
    if shards.len() != file_lens.len() {
        return Err(refuse(format!(
            "{} shards were given with {} file lengths",
            shards.len(),
            file_lens.len()
        )));
    }
    let set = validate_split_set(shards)?;
    let mut parts: Vec<(u64, &GGUFModel, u64)> = Vec::with_capacity(shards.len());
    for (shard, len) in shards.iter().zip(file_lens) {
        parts.push((split_key(shard, "split.no")?, shard, *len));
    }
    parts.sort_by_key(|p| p.0);
    let parts: Vec<(&GGUFModel, u64)> = parts.into_iter().map(|p| (p.1, p.2)).collect();
    plan_parts(set.meta, &parts)
}

// ---------------------------------------------------------------------------
// QWEN4-001 (#8079): canonical Qwen4-35B-A3B profile and the 32K release gate
// ---------------------------------------------------------------------------

/// The [`Qwen4Variant`] profile keys a `qwen4exp.*` GGUF header carries, in report order.
///
/// Only the key NAMES live here; every expected value comes from
/// [`Qwen4Variant::expected`] (`qwen4_exp.rs`), the one source of truth shared with the
/// config.json check. Not compared, because a b12557 header has no key for them:
/// `indexer_compress_ratio`, `indexer_kv_heads` (pinned to 1 by the `indexer.k_proj`
/// shape contract) and `ngram_vocab_size_base`. `full_attention_interval` is checked
/// through the per-layer kinds ([`Qwen4ExpGgufMeta::profile_mismatches`]).
const GGUF_PROFILE_KEYS: [&str; 22] = [
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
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
    "indexer_head_dim",
    "indexer_n_heads",
    "hc_count",
    "hc_lowrank",
    "ngram_size",
    "mtp_num_hidden_layers",
];

/// 0-based GGUF `qwen4exp.ple.layers` derived from 1-based HF [`PLE_LAYER_IDS`].
///
/// `llama.cpp/conversion/qwen4exp.py` writes `ple_layers = [i - 1 for i in ple_layer_ids]`,
/// so HF `ple_layer_ids: [2]` becomes GGUF `qwen4exp.ple.layers: [1]` (`blk.1.ple_*`),
/// verified against real `unsloth/Qwen4-35B-A3B-GGUF` headers (#8079, #8080).
pub const GGUF_PLE_LAYERS: [u64; PLE_LAYER_IDS.len()] = {
    let mut out = [0u64; PLE_LAYER_IDS.len()];
    let mut i = 0;
    while i < PLE_LAYER_IDS.len() {
        assert!(PLE_LAYER_IDS[i] > 0, "HF ple_layer_ids are 1-based");
        out[i] = (PLE_LAYER_IDS[i] - 1) as u64;
        i += 1;
    }
    out
};

impl Qwen4ExpGgufMeta {
    /// The header value behind a trunk / Gated DeltaNet profile key.
    fn trunk_profile_value(&self, key: &str) -> Option<u64> {
        match key {
            "num_hidden_layers" => Some(self.n_layer),
            "hidden_size" => Some(self.n_embd),
            "num_attention_heads" => Some(self.n_head),
            "num_key_value_heads" => Some(self.n_head_kv),
            "head_dim" => Some(self.head_dim),
            "vocab_size" => Some(self.n_vocab),
            "linear_conv_kernel_dim" => Some(self.ssm_d_conv),
            // ssm.state_size is head_k_dim = head_v_dim.
            "linear_key_head_dim" | "linear_value_head_dim" => Some(self.ssm_d_state),
            "linear_num_key_heads" => Some(self.ssm_n_group),
            "linear_num_value_heads" => Some(self.ssm_dt_rank),
            "mtp_num_hidden_layers" => Some(self.nextn_predict_layers),
            _ => self.moe_profile_value(key),
        }
    }

    /// The header value behind a MoE / indexer / HC / PLE profile key.
    fn moe_profile_value(&self, key: &str) -> Option<u64> {
        match key {
            "num_experts" => Some(self.n_expert),
            "num_experts_per_tok" => Some(self.n_expert_used),
            "moe_intermediate_size" => Some(self.n_ff_exp),
            "shared_expert_intermediate_size" => Some(self.n_ff_shexp),
            "indexer_budget" => Some(self.indexer_top_k),
            "indexer_head_dim" => Some(self.indexer_head_dim),
            "indexer_n_heads" => Some(self.indexer_n_head),
            "hc_count" => Some(self.hc_count),
            "hc_lowrank" => Some(self.hc_low_rank),
            "ngram_size" => Some(self.ple_ngram_size),
            _ => None,
        }
    }

    /// Layer `i` is Gated DeltaNet iff `i < n_layer && (i + 1) % interval != 0`, for every
    /// one of `block_count` layers (the MTP layers are not recurrent).
    fn layer_kinds_match(&self, interval: u64) -> bool {
        interval != 0
            && self.recurrent.len() as u64 == self.block_count
            && self
                .recurrent
                .iter()
                .zip(0u64..)
                .all(|(r, i)| *r == (i < self.n_layer && (i + 1) % interval != 0))
    }

    fn shared_profile_mismatches(&self, variant: Qwen4Variant, out: &mut Vec<ConfigMismatch>) {
        if self.ple_layers != GGUF_PLE_LAYERS {
            out.push(ConfigMismatch {
                key: "ple_layer_ids",
                expected: format!(
                    "{GGUF_PLE_LAYERS:?} (0-based GGUF qwen4exp.ple.layers; HF ple_layer_ids={PLE_LAYER_IDS:?})"
                ),
                found: format!("{:?}", self.ple_layers),
            });
        }
        let interval = variant.expected("full_attention_interval").unwrap_or(0);
        if !self.layer_kinds_match(interval) {
            out.push(ConfigMismatch {
                key: "full_attention_interval",
                expected: format!("{interval} (linear x{} + full)", interval.saturating_sub(1)),
                found: format!(
                    "a different layer pattern over {} layers",
                    self.recurrent.len()
                ),
            });
        }
    }

    /// Every profile key whose GGUF header value differs from `variant`, in a fixed order.
    #[must_use]
    pub fn profile_mismatches(&self, variant: Qwen4Variant) -> Vec<ConfigMismatch> {
        let mut out: Vec<ConfigMismatch> = GGUF_PROFILE_KEYS
            .iter()
            .filter_map(|k| {
                let want = variant.expected(k)?;
                let got = self.trunk_profile_value(k);
                (got != Some(want)).then(|| ConfigMismatch {
                    key: k,
                    expected: want.to_string(),
                    found: got.map_or_else(|| "missing".to_string(), |g| g.to_string()),
                })
            })
            .collect();
        self.shared_profile_mismatches(variant, &mut out);
        out
    }

    /// The known variant this header matches on every profile key it carries, if any.
    #[must_use]
    pub fn variant(&self) -> Option<Qwen4Variant> {
        Qwen4Variant::ALL
            .into_iter()
            .find(|v| self.profile_mismatches(*v).is_empty())
    }

    /// Fail closed unless this header is exactly `variant`.
    ///
    /// # Errors
    /// A refusal led by [`crate::qwen4_exp::CONFIG_MISMATCH_ID`] naming every mismatched key
    /// with its expected and found value (the same text as the config.json check).
    pub fn check_variant(&self, variant: Qwen4Variant) -> Result<()> {
        crate::qwen4_exp::mismatch_report(variant, &self.profile_mismatches(variant))
            .map_err(refuse)
    }

    /// Fail closed unless this header is the canonical Qwen4-35B-A3B.
    ///
    /// # Errors
    /// See [`Self::check_variant`].
    pub fn check_canonical_a3b(&self) -> Result<()> {
        self.check_variant(Qwen4Variant::A3b35b)
    }

    /// The 32K context release gate on this header: `requested` must be in
    /// `1..=`[`crate::qwen4_exp::MAX_CONTEXT`] and must not exceed the trained
    /// `qwen4exp.context_length`, which must be present (no silent default).
    ///
    /// # Errors
    /// A refusal led by [`CTX_REFUSAL_ID`] naming the requested context and the bound it
    /// breaks.
    pub fn check_release_context(&self, requested: u64) -> Result<()> {
        check_release_ctx_bound(requested)?;
        let key = Md::key("context_length");
        let trained = self.context_length.ok_or_else(|| {
            refuse(format!(
                "{CTX_REFUSAL_ID}: metadata key {key} is missing, so requested context \
                 {requested} cannot be checked against the trained context"
            ))
        })?;
        if requested > trained {
            return Err(refuse(format!(
                "{CTX_REFUSAL_ID}: requested context {requested} exceeds the trained context \
                 {trained} ({key})"
            )));
        }
        Ok(())
    }
}

/// [`crate::qwen4_exp::check_context`] on a `u64` request (the one 32K bound).
fn check_release_ctx_bound(requested: u64) -> Result<()> {
    let req = usize::try_from(requested).unwrap_or(usize::MAX);
    crate::qwen4_exp::check_context(req).map_err(refuse)
}

/// QWEN4-001 (#8079) release gate for a canonical Qwen4-35B-A3B GGUF at `requested_ctx`.
///
/// Order: the 32K context bound first (before any header key is read or any weight is
/// allocated), then the metadata, the canonical profile, then the trained-context bound.
/// This is a header gate: it does not replace [`load_qwen4exp_gguf`], which still applies
/// the MTP refusal and the LAYOUT-001 shape contract to a real load.
///
/// # Errors
/// `QWEN4-CTX-REFUSED` for a context outside `1..=32768` or above the trained context;
/// a metadata refusal naming the key; `QWEN4-CONFIG-MISMATCH` for a non-canonical header.
pub fn verify_qwen4_a3b_gguf(model: &GGUFModel, requested_ctx: u64) -> Result<Qwen4ExpGgufMeta> {
    check_release_ctx_bound(requested_ctx)?;
    let meta = Qwen4ExpGgufMeta::from_model(model)?;
    meta.check_canonical_a3b()?;
    meta.check_release_context(requested_ctx)?;
    Ok(meta)
}

// ---------------------------------------------------------------------------
// QWEN4-001 (#8079): header + tensor-table dry run with structured diagnostics
// ---------------------------------------------------------------------------

/// What a [`TensorDiagnostic`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TensorIssue {
    /// A required tensor is absent.
    Missing,
    /// The row-major shape breaks the LAYOUT-001 contract.
    ShapeMismatch,
    /// The tensor has a ggml type the contract forbids for it.
    WrongType,
    /// The name is not part of the architecture at that layer.
    Unmapped,
    /// An MTP (nextn) tensor; a load refuses it (`QWEN4EXP-MTP-REFUSED`, #7333).
    Mtp,
    /// The name appears more than once in the tensor table.
    Duplicate,
    /// The name maps to a family, but no LAYOUT-001 check reads it: the merged form of a
    /// split pair is present too, or the contract has no shape for it (e.g. `attn_q.bias`).
    /// A load never looks it up and so accepts any shape for it.
    Unchecked,
}

/// One finding of [`dry_run_qwen4exp_gguf`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDiagnostic {
    /// The tensor name.
    pub tensor: String,
    /// What is wrong with it.
    pub kind: TensorIssue,
    /// The row-major shape the contract wants, when the finding is about a shape.
    pub expected: Option<Vec<usize>>,
    /// `expected[0]` is a lower bound, not an exact row count (the engram may be padded).
    pub rows_are_minimum: bool,
    /// The row-major shape in the file, when the finding is about a shape.
    pub found: Option<Vec<usize>>,
    /// The finding in words. For duplicate, shape, missing and type findings it is the text
    /// a load refuses with; a load words MTP differently and does not refuse unmapped or
    /// unchecked names.
    pub message: String,
}

impl TensorDiagnostic {
    fn named(tensor: &str, kind: TensorIssue, message: String) -> Self {
        Self {
            tensor: tensor.to_string(),
            kind,
            expected: None,
            rows_are_minimum: false,
            found: None,
            message,
        }
    }

    fn missing(tensor: &str) -> Self {
        Self::named(
            tensor,
            TensorIssue::Missing,
            format!("missing required tensor {tensor}"),
        )
    }
}

/// The kind of one qwen4exp block, as the header assigns it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    /// Gated DeltaNet (linear attention).
    GatedDeltaNet,
    /// Full (sparse, indexer-gated) attention.
    FullAttention,
    /// MTP (nextn) block: `n_layer <= il < block_count`.
    Mtp,
}

/// One block of the layer plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerPlan {
    /// Block index `il`.
    pub layer: u64,
    /// Its kind.
    pub kind: Qwen4LayerKind,
    /// It carries the PLE / engram projections.
    pub ple: bool,
}

/// The result of [`dry_run_qwen4exp_gguf`]: what a load would see, with every finding.
#[derive(Debug, Clone)]
pub struct Qwen4ExpDryRun {
    /// The header hyperparameters.
    pub meta: Qwen4ExpGgufMeta,
    /// Every block, in layer order.
    pub layers: Vec<LayerPlan>,
    /// Mapped tensors per family.
    pub family_counts: BTreeMap<TensorFamily, usize>,
    /// Tensor-table entries examined.
    pub tensors_checked: usize,
    /// Every finding: duplicates, MTP tensors, unmapped names, unchecked names, then the
    /// shape contract (globals, then blocks in layer order).
    pub diagnostics: Vec<TensorDiagnostic>,
}

impl Qwen4ExpDryRun {
    /// No finding: a load would pass the MTP refusal and the shape contract. The converse
    /// does not hold: [`TensorIssue::Unmapped`] and [`TensorIssue::Unchecked`] are dry-run
    /// findings a load ignores.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.diagnostics.is_empty()
    }

    /// The findings of one kind.
    pub fn of_kind(&self, kind: TensorIssue) -> impl Iterator<Item = &TensorDiagnostic> {
        self.diagnostics.iter().filter(move |d| d.kind == kind)
    }

    /// The layer plan entries of one kind.
    #[must_use]
    pub fn layers_of(&self, kind: Qwen4LayerKind) -> usize {
        self.layers.iter().filter(|l| l.kind == kind).count()
    }

    /// The header, or one refusal naming every finding.
    ///
    /// # Errors
    /// Any diagnostic: the refusal counts them and lists each message in order.
    pub fn into_result(self) -> Result<Qwen4ExpGgufMeta> {
        if self.is_clean() {
            return Ok(self.meta);
        }
        let all: Vec<&str> = self
            .diagnostics
            .iter()
            .map(|d| d.message.as_str())
            .collect();
        Err(refuse(format!(
            "{} tensor-table finding(s): {}",
            all.len(),
            all.join("; ")
        )))
    }
}

fn layer_plan(meta: &Qwen4ExpGgufMeta) -> Vec<LayerPlan> {
    (0..meta.block_count)
        .map(|il| {
            let kind = if meta.is_mtp(il) {
                Qwen4LayerKind::Mtp
            } else if meta.is_recurrent(il) {
                Qwen4LayerKind::GatedDeltaNet
            } else {
                Qwen4LayerKind::FullAttention
            };
            LayerPlan {
                layer: il,
                kind,
                ple: meta.is_ple(il),
            }
        })
        .collect()
}

/// One finding per extra copy of a name, in file order (the load refuses the first).
fn duplicate_diagnostics(names: &[&str]) -> Vec<TensorDiagnostic> {
    let mut seen = HashSet::new();
    names
        .iter()
        .filter(|n| !seen.insert(**n))
        .map(|n| {
            let msg = format!("tensor {n} appears more than once in the tensor table");
            TensorDiagnostic::named(n, TensorIssue::Duplicate, msg)
        })
        .collect()
}

/// Duplicates, MTP tensors and unmapped names, in file order per kind.
fn name_diagnostics(names: &[&str], meta: &Qwen4ExpGgufMeta) -> Vec<TensorDiagnostic> {
    let mut out = duplicate_diagnostics(names);
    out.extend(mtp_names(names.iter().copied(), meta).iter().map(|n| {
        let msg = format!(
            "{}: tensor {n} is an MTP tensor; the MTP head is not loaded here (#7333)",
            crate::qwen4_exp::MTP_REFUSAL_ID
        );
        TensorDiagnostic::named(n, TensorIssue::Mtp, msg)
    }));
    out.extend(
        names
            .iter()
            .filter(|n| map_gguf_tensor(n, meta).is_none() && !is_nextn_name(n))
            .map(|n| {
                let msg = format!("tensor {n} is not a {GGUF_ARCH} tensor at that layer");
                TensorDiagnostic::named(n, TensorIssue::Unmapped, msg)
            }),
    );
    out
}

/// Mapped names the contract walk never read, once per name in file order. MTP and unmapped
/// names are left out: they already have a name-level finding.
fn unchecked_diagnostics(
    names: &[&str],
    meta: &Qwen4ExpGgufMeta,
    examined: &HashSet<&str>,
) -> Vec<TensorDiagnostic> {
    let mut reported = HashSet::new();
    names
        .iter()
        .copied()
        .filter(|n| !examined.contains(n) && !is_nextn_name(n))
        .filter_map(|n| Some((n, map_gguf_tensor(n, meta)?)))
        .filter(|(_, fam)| *fam != TensorFamily::Mtp)
        .filter(|(n, _)| reported.insert(*n))
        .map(|(n, fam)| {
            let msg = format!(
                "tensor {n} maps to the {fam:?} family but no LAYOUT-001 check reads it (its \
                 merged form is present, or the contract has no shape for it); a load ignores it"
            );
            TensorDiagnostic::named(n, TensorIssue::Unchecked, msg)
        })
        .collect()
}

fn dry_run_of(tensors: &[&TensorInfo], meta: Qwen4ExpGgufMeta) -> Result<Qwen4ExpDryRun> {
    let names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    let mut family_counts = BTreeMap::new();
    for fam in names.iter().filter_map(|n| map_gguf_tensor(n, &meta)) {
        *family_counts.entry(fam).or_insert(0usize) += 1;
    }
    let s = Shapes::new(tensors, Some(RefCell::new(Vec::new())));
    // In sink mode every check records and returns Ok, so the walk covers every tensor.
    walk_contract(&s, &meta)?;
    let mut diagnostics = name_diagnostics(&names, &meta);
    diagnostics.extend(unchecked_diagnostics(&names, &meta, &s.examined.borrow()));
    diagnostics.extend(s.sink.map(RefCell::into_inner).unwrap_or_default());
    Ok(Qwen4ExpDryRun {
        layers: layer_plan(&meta),
        family_counts,
        tensors_checked: tensors.len(),
        diagnostics,
        meta,
    })
}

/// QWEN4-001 (#8079): validate a qwen4exp header and its whole tensor table without
/// reading or allocating a weight byte, and report EVERY finding instead of the first.
///
/// It runs the same LAYOUT-001 contract as [`load_qwen4exp_gguf`] (one definition, in
/// `check_*`), across GDN, full-attention / indexer, PLE + engram, HC, MoE and MTP blocks,
/// and adds the name-level findings (duplicates, MTP tensors, unmapped names). The MTP
/// refusal is not lifted: MTP tensors are reported as [`TensorIssue::Mtp`] and make the run
/// unclean, so [`Qwen4ExpDryRun::into_result`] refuses whenever a load would. It is also
/// stricter than a load in two ways: it refuses [`TensorIssue::Unmapped`] names and
/// [`TensorIssue::Unchecked`] names (mapped, but read by no shape check). A load never looks
/// either up and so accepts them. Every tensor-table entry therefore either passes a shape
/// check or carries a finding.
///
/// # Errors
/// Only a header that cannot be read (not qwen4exp, a missing or malformed key, no
/// `token_embd.weight`): without hyperparameters there is no contract to check. As in a load,
/// a file that carries `blk.N.nextn.*` tensors is refused with `QWEN4EXP-MTP-REFUSED` ahead of
/// the header error, so the two entry points return the same error on the same file.
pub fn dry_run_qwen4exp_gguf(model: &GGUFModel) -> Result<Qwen4ExpDryRun> {
    let names: Vec<&str> = model.tensors.iter().map(|t| t.name.as_str()).collect();
    let meta = meta_or_nextn_refusal(&names, Qwen4ExpGgufMeta::from_model(model))?;
    let tensors: Vec<&TensorInfo> = model.tensors.iter().collect();
    dry_run_of(&tensors, meta)
}

/// QWEN4-001 (#8079): validate a `gguf-split` shard set's header and full tensor table
/// without reading or allocating a weight byte, and report EVERY finding instead of the
/// first.
///
/// Orders shards by `split.no`, verifies `split.count` and `split.tensors.count`, then runs
/// the same header check and LAYOUT-001 dry run as [`dry_run_qwen4exp_gguf`] across all
/// shards combined (e.g., shard 0 trunk + MTP and shard 1 `per_layer_token_embd.weight` on
/// real `unsloth/Qwen4-35B-A3B-GGUF` releases). Cross-shard duplicates are reported as
/// [`TensorIssue::Duplicate`] rather than bailing on the first one; MTP tensors are reported
/// as [`TensorIssue::Mtp`] while every block's shape contract is still checked.
///
/// # Errors
/// Shard-set framing errors (empty slice, missing or repeated `split.no`, `split.count` or
/// `split.tensors.count` disagreement) or an unreadable shard-0 header (with `blk.N.nextn.*`
/// MTP refusal taking precedence over a broken header, matching [`dry_run_qwen4exp_gguf`]).
pub fn dry_run_qwen4exp_split_set(shards: &[GGUFModel]) -> Result<Qwen4ExpDryRun> {
    let ordered = order_shards(shards)?;
    // `order_shards(&[])` returns `Ok(vec![])`, so this guard is live and tested by `&[]`.
    let first = ordered
        .first()
        .ok_or_else(|| refuse("an empty shard set has no split.count".to_string()))?;
    let declared = split_key(first, "split.tensors.count")? as usize;
    for (idx, shard) in ordered.iter().enumerate().skip(1) {
        let other = split_key(shard, "split.tensors.count")? as usize;
        if other != declared {
            return Err(refuse(format!(
                "split.tensors.count disagrees: shard 0 declares {declared} but shard {idx} declares {other}"
            )));
        }
    }
    let all: Vec<&TensorInfo> = ordered.iter().flat_map(|s| s.tensors.iter()).collect();
    if all.len() != declared {
        return Err(refuse(format!(
            "split.tensors.count is {declared} but the shards hold {}",
            all.len()
        )));
    }
    let names: Vec<&str> = all.iter().map(|t| t.name.as_str()).collect();
    let meta = meta_or_nextn_refusal(&names, Qwen4ExpGgufMeta::from_parts(&first.metadata, &all))?;
    dry_run_of(&all, meta)
}

// ---------------------------------------------------------------------------
// Dequant coverage
// ---------------------------------------------------------------------------

/// A tensor whose quant type has no CPU dequantizer in this crate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DequantGap {
    /// The tensor name.
    pub tensor: String,
    /// The ggml type id.
    pub qtype: u32,
    /// The ggml type name (`IQ1_S`, `IQ2_XS`, …).
    pub type_name: &'static str,
}

/// Every tensor whose quant type [`GGUFModel::has_cpu_dequant`] rejects.
#[must_use]
pub fn dequant_gaps(model: &GGUFModel) -> Vec<DequantGap> {
    model
        .tensors
        .iter()
        .filter(|t| !GGUFModel::has_cpu_dequant(t.qtype))
        .map(|t| DequantGap {
            tensor: t.name.clone(),
            qtype: t.qtype,
            type_name: crate::gguf::ggml_type_table::name(t.qtype).unwrap_or("unknown"),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Split GGUF
// ---------------------------------------------------------------------------

/// A validated `gguf-split` shard set.
#[derive(Debug, Clone)]
pub struct SplitSet {
    /// Hyperparameters, read from shard `split.no = 0`.
    pub meta: Qwen4ExpGgufMeta,
    /// `split.no` of the shard holding [`ENGRAM_TENSOR`]; `None` when the set has no PLE
    /// (`qwen4exp.ple.layers` absent), which needs no engram (PR #7356 lane-1 finding 5).
    pub engram_shard: Option<usize>,
    /// The engram's tensor info, `None` exactly when `engram_shard` is.
    pub engram: Option<TensorInfo>,
    /// Tensors across every shard (= `split.tensors.count`).
    pub total_tensors: usize,
    /// Names across the set that do not map. Always empty: [`validate_split_set`] refuses
    /// such a name by name instead of returning it.
    pub unmapped: Vec<String>,
}

fn split_key(model: &GGUFModel, key: &str) -> Result<u64> {
    model
        .metadata
        .get(key)
        .and_then(as_u64)
        .ok_or_else(|| refuse(format!("shard is missing split key {key}")))
}

/// Order `shards` by `split.no`, checking `split.count` and the numbering.
fn order_shards(shards: &[GGUFModel]) -> Result<Vec<&GGUFModel>> {
    let mut ordered: Vec<Option<&GGUFModel>> = vec![None; shards.len()];
    for s in shards {
        let count = split_key(s, "split.count")?;
        if count != shards.len() as u64 {
            return Err(refuse(format!(
                "split.count is {count} but {} shards were given",
                shards.len()
            )));
        }
        let no = split_key(s, "split.no")? as usize;
        match ordered.get_mut(no) {
            Some(slot @ None) => *slot = Some(s),
            _ => return Err(refuse(format!("split.no {no} is out of range or repeated"))),
        }
    }
    Ok(ordered.into_iter().flatten().collect())
}

/// Validate a split qwen4exp GGUF and locate the engram.
///
/// The MTP blocks the header declares are accepted: their tensors are shape-checked like any
/// block's, so a missing or misshapen one is refused by name. The MTP head itself is still not
/// loaded (#7333): [`plan_qwen4exp_split_load`] skips its tensors, and only
/// [`Qwen4ExpLoadPlan::enable_mtp`] refuses.
///
/// # Errors
/// A shard is missing or repeated, `split.tensors.count` disagrees with the
/// tensors present, a tensor appears twice, a tensor name does not map to the layout (an
/// extra or unknown tensor, named), the set has PLE but no engram, a required tensor is
/// missing or misshapen, or the metadata fails (a broken header with `blk.N.nextn.*`
/// tensors is refused `QWEN4EXP-MTP-REFUSED` first).
pub fn validate_split_set(shards: &[GGUFModel]) -> Result<SplitSet> {
    let ordered = order_shards(shards)?;
    let first = ordered
        .first()
        .ok_or_else(|| refuse("an empty shard set has no split.count".to_string()))?;
    let declared = split_key(first, "split.tensors.count")? as usize;
    let mut seen = HashSet::new();
    let mut all: Vec<&TensorInfo> = Vec::new();
    let mut engram = None;
    for (no, shard) in ordered.iter().enumerate() {
        for t in &shard.tensors {
            if !seen.insert(t.name.as_str()) {
                return Err(refuse(format!(
                    "tensor {} appears in more than one shard",
                    t.name
                )));
            }
            if t.name == ENGRAM_TENSOR {
                engram = Some((no, t.clone()));
            }
            all.push(t);
        }
    }
    if all.len() != declared {
        return Err(refuse(format!(
            "split.tensors.count is {declared} but the shards hold {}",
            all.len()
        )));
    }
    let names: Vec<&str> = all.iter().map(|t| t.name.as_str()).collect();
    // The MTP blocks the header declares (`n_layer..block_count`) are accepted and their
    // shapes checked below; only a broken header still refuses MTP ahead of its error.
    let meta = meta_or_nextn_refusal(&names, Qwen4ExpGgufMeta::from_parts(&first.metadata, &all))?;
    if !meta.ple_layers.is_empty() && engram.is_none() {
        // Named for the split set; `check_globals` would also refuse, but only as a
        // generic missing tensor (round 3, lane 1 F3).
        return Err(refuse(format!(
            "the split set has PLE layers, but no shard holds {ENGRAM_TENSOR}"
        )));
    }
    let (engram_shard, engram) = engram.unzip();
    check_nextn_allowlist(&all, &meta)?;
    check_shapes_of(&all, &meta)?;
    refuse_unmapped(&all, &meta)?;
    let unmapped = Vec::new();
    Ok(SplitSet {
        meta,
        engram_shard,
        engram,
        total_tensors: all.len(),
        unmapped,
    })
}

// ---------------------------------------------------------------------------
// QWEN4-001 (#8079) P0-B: pure-code gates and the streaming engram slice
// ---------------------------------------------------------------------------

/// The largest context the MVP-1 build runs densely (R323a: dense QSA at `ctx <= 2048`).
/// 32K sparse QSA is MVP-2 (`MAX_CONTEXT` in `qwen4_exp`).
pub const MVP1_MAX_CONTEXT: usize = 2048;

/// Refuse a requested context outside `1..=`[`MVP1_MAX_CONTEXT`]. A context is never
/// silently truncated to the bound: an out-of-range request is a refusal.
///
/// # Errors
/// `QWEN4-CTX-REFUSED` naming the requested context and `MVP1_MAX_CONTEXT`.
pub fn check_mvp1_context(ctx: usize) -> Result<()> {
    if (1..=MVP1_MAX_CONTEXT).contains(&ctx) {
        return Ok(());
    }
    Err(refuse(format!(
        "{CTX_REFUSAL_ID}: requested context {ctx} is outside the MVP-1 range 1..={MVP1_MAX_CONTEXT} \
         (MVP1_MAX_CONTEXT = {MVP1_MAX_CONTEXT}); refusal, not a fallback"
    )))
}

/// Refuse a GGUF whose tensor table holds names outside the qwen4exp layout at its layer
/// kinds (unknown, extra or misplaced tensors). Names are listed sorted, so the refusal is
/// deterministic whatever the file order.
///
/// # Errors
/// The count and every offending tensor name, sorted.
pub fn verify_no_unmapped_tensors(model: &GGUFModel, meta: &Qwen4ExpGgufMeta) -> Result<()> {
    let mut names = unmapped_tensors(model, meta);
    if names.is_empty() {
        return Ok(());
    }
    names.sort();
    Err(refuse(format!(
        "{} unmapped or extra tensor(s) outside the {GGUF_ARCH} layout: {}",
        names.len(),
        names.join(", ")
    )))
}

/// Where the engram's quantized rows sit in the file, for a streamed (mmap) row read.
///
/// `file_offset` is `tensor_data_start + tensor.offset`; `byte_len` is the whole payload;
/// `vocab_rows` and `hidden_dim` are the row-major `[rows, width]` shape; `qtype` is the
/// ggml type id. Built by [`describe_engram_slice`] with checked arithmetic and no weight
/// byte read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramSliceDescriptor {
    /// Always [`ENGRAM_TENSOR`].
    pub tensor_name: String,
    /// Absolute byte offset of row 0 in the file.
    pub file_offset: u64,
    /// Bytes of the whole quantized tensor.
    pub byte_len: u64,
    /// Rows of the engram (row-major dim 0).
    pub vocab_rows: u64,
    /// Row width in elements (row-major dim 1).
    pub hidden_dim: u64,
    /// ggml type id of the payload.
    pub qtype: u32,
}

impl EngramSliceDescriptor {
    /// `(file_offset, row_bytes)` of row `row_index`: one quantized row, for a single-row read.
    ///
    /// # Errors
    /// `row_index >= vocab_rows`, `hidden_dim == 0`, inconsistent `byte_len != vocab_rows * row_bytes`,
    /// unsupported/misaligned `qtype`, or an offset that overflows `u64`.
    pub fn row_byte_range(&self, row_index: u64) -> Result<(u64, u64)> {
        if row_index >= self.vocab_rows {
            return Err(refuse(format!(
                "{ENGRAM_TENSOR}: row {row_index} is out of range for {} rows",
                self.vocab_rows
            )));
        }
        let row_bytes = row_bytes_of(self.qtype, self.hidden_dim)?;
        let expected_len = self
            .vocab_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| refuse(format!("{ENGRAM_TENSOR}: payload size overflows u64")))?;
        if self.byte_len != expected_len {
            return Err(refuse(format!(
                "{ENGRAM_TENSOR}: inconsistent byte_len {} (expected {} for {} rows x {} bytes)",
                self.byte_len, expected_len, self.vocab_rows, row_bytes
            )));
        }
        let offset = row_index
            .checked_mul(row_bytes)
            .and_then(|o| self.file_offset.checked_add(o))
            .ok_or_else(|| {
                refuse(format!(
                    "{ENGRAM_TENSOR}: byte offset of row {row_index} overflows u64"
                ))
            })?;
        Ok((offset, row_bytes))
    }
}

/// Bytes of one quantized row of `width` elements of ggml type `qtype`. The width must be
/// non-zero and a whole number of blocks, so a row is exactly its block count times the
/// block size. Divisibility is checked before calling `ggml_type_table::byte_size` so the
/// refusal path does not depend on `byte_size`'s own error text.
fn row_bytes_of(qtype: u32, width: u64) -> Result<u64> {
    if width == 0 {
        return Err(refuse(format!("{ENGRAM_TENSOR} has a zero-width row")));
    }
    if let Some(tr) = ggml_type_table::traits(qtype) {
        let blck = tr.blck_size as u64;
        if blck > 1 && !width.is_multiple_of(blck) {
            return Err(refuse(format!(
                "{ENGRAM_TENSOR}: row width {width} is not a whole number of {} blocks of {blck} elements",
                ggml_type_table::name(qtype).unwrap_or("unknown")
            )));
        }
    }
    let bytes = ggml_type_table::byte_size(qtype, &[1, width])
        .map_err(|e| refuse(format!("{ENGRAM_TENSOR}: {e}")))?;
    u64::try_from(bytes).map_err(|_| refuse(format!("{ENGRAM_TENSOR}: row size overflows u64")))
}

/// Describe the engram tensor for a streamed read: its absolute offset, payload size and
/// row geometry, from the header alone. `tensor_data_start` is the file offset where tensor
/// data begins.
///
/// # Errors
/// The engram tensor is missing, not 2-D (row-major `[rows, width]`), has zero width, has a
/// ggml type with no layout here (named), has a row width that is not a whole number of
/// blocks, or whose offset or size overflows `u64`.
pub fn describe_engram_slice(
    model: &GGUFModel,
    tensor_data_start: u64,
) -> Result<EngramSliceDescriptor> {
    let t = model
        .tensors
        .iter()
        .find(|t| t.name == ENGRAM_TENSOR)
        .ok_or_else(|| refuse(format!("missing required tensor {ENGRAM_TENSOR}")))?;
    let [rows, width] = t.dims.as_slice() else {
        return Err(refuse(format!(
            "{ENGRAM_TENSOR} has {} dims; the engram slice needs a 2-D row-major [rows, width]",
            t.dims.len()
        )));
    };
    let (rows, width) = (*rows, *width);
    if width == 0 {
        return Err(refuse(format!("{ENGRAM_TENSOR} has a zero-width row")));
    }
    let file_offset = tensor_data_start.checked_add(t.offset).ok_or_else(|| {
        refuse(format!(
            "{ENGRAM_TENSOR}: data start {tensor_data_start} + offset {} overflows u64",
            t.offset
        ))
    })?;
    let byte_len = row_bytes_of(t.qtype, width)?
        .checked_mul(rows)
        .ok_or_else(|| refuse(format!("{ENGRAM_TENSOR}: payload size overflows u64")))?;
    Ok(EngramSliceDescriptor {
        tensor_name: ENGRAM_TENSOR.to_string(),
        file_offset,
        byte_len,
        vocab_rows: rows,
        hidden_dim: width,
        qtype: t.qtype,
    })
}

#[cfg(test)]
#[path = "qwen4exp_load_tests.rs"]
pub(crate) mod tests;
