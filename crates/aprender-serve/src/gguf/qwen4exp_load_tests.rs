//! GH-7334: `gguf_qwen4exp_*` tests over a header-only GGUF built in-test.
//!
//! The fixture has a header, metadata and tensor infos and no tensor data, the
//! same as a real file's header with its weight bytes cut off. The names come
//! from llama.cpp b12557 `src/models/qwen4exp.cpp` (`load_arch_tensors`); they
//! are written out here by hand and are not generated from the code under test.

use super::*;
use crate::gguf::GGUFModel;

// ---------------------------------------------------------------------------
// Minimal GGUF v3 writer (header + KV + tensor infos, no data)
// ---------------------------------------------------------------------------

enum Kv {
    Str(&'static str),
    U32(u32),
    U64(u64),
    U16(u16),
    I32(i32),
    F32(f32),
    U32s(Vec<u32>),
    U64s(Vec<u64>),
    F32s(Vec<f32>),
    Bools(Vec<bool>),
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_kv(out: &mut Vec<u8>, key: &str, v: &Kv) {
    put_str(out, key);
    match v {
        Kv::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            put_str(out, s);
        },
        Kv::U32(x) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        },
        Kv::U64(x) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        },
        Kv::U16(x) => {
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        },
        Kv::I32(x) => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        },
        Kv::F32(x) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        },
        Kv::U32s(xs) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
            for x in xs {
                out.extend_from_slice(&x.to_le_bytes());
            }
        },
        Kv::U64s(xs) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
            for x in xs {
                out.extend_from_slice(&x.to_le_bytes());
            }
        },
        Kv::F32s(xs) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
            for x in xs {
                out.extend_from_slice(&x.to_le_bytes());
            }
        },
        Kv::Bools(xs) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&7u32.to_le_bytes());
            out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
            for x in xs {
                out.push(u8::from(*x));
            }
        },
    }
}

pub(crate) struct Fixture {
    kvs: Vec<(String, Kv)>,
    tensors: Vec<(String, Vec<u64>, u32)>,
}

impl Fixture {
    fn kv(&mut self, key: &str, v: Kv) {
        self.kvs.retain(|(k, _)| k != key);
        self.kvs.push((key.to_string(), v));
    }
    fn drop_kv(&mut self, key: &str) {
        self.kvs.retain(|(k, _)| k != key);
    }
    fn t(&mut self, name: &str, dims: &[u64], qtype: u32) {
        self.tensors.push((name.to_string(), dims.to_vec(), qtype));
    }
    fn retype(&mut self, name: &str, qtype: u32) {
        for t in &mut self.tensors {
            if t.0 == name {
                t.2 = qtype;
            }
        }
    }
    fn reshape(&mut self, name: &str, dims: &[u64]) {
        for t in &mut self.tensors {
            if t.0 == name {
                t.1 = dims.to_vec();
            }
        }
    }
    pub(crate) fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            put_kv(&mut out, k, v);
        }
        for (i, (name, dims, qtype)) in self.tensors.iter().enumerate() {
            put_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&qtype.to_le_bytes());
            out.extend_from_slice(&((i as u64) * 32).to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out
    }
    fn model(&self) -> GGUFModel {
        GGUFModel::from_bytes(&self.bytes()).expect("fixture parses")
    }
}

// Fixture shape: 4 trunk layers + 1 MTP layer; full_attention_interval 4, so
// layers 0..=2 are Gated DeltaNet, 3 is full attention, 4 is the MTP block.
const E: u64 = 8; // n_embd
const V: u64 = 16; // n_vocab
const HEADS: u64 = 2;
const KV_HEADS: u64 = 1;
const HEAD_DIM: u64 = 4;
/// `attention.value_length`; deliberately != HEAD_DIM so `attn_v`/`attn_output` widths
/// discriminate value_dim from head_dim (lane-1 finding 3, PR #7356).
const VAL_DIM: u64 = 2 * HEAD_DIM;
/// PLE embedding width = ple_n_heads * ple_head_dim = (ngram 3 - 1) * 2 per ngram * PLE_DIM;
/// deliberately != E (lane-1 finding 2, PR #7356).
const PLE_EMBD: u64 = 4 * PLE_DIM;
const N_EXPERT: u64 = 4;
const FF_EXP: u64 = 4;
const FF_SH: u64 = 4;
const HC: u64 = 2;
const HC_LR: u64 = 3;
const D_STATE: u64 = 4; // head_k_dim = head_v_dim
const N_GROUP: u64 = 2; // n_k_heads
const DT_RANK: u64 = 2; // n_v_heads
const D_CONV: u64 = 4;
const IDX_HEADS: u64 = 2;
const IDX_DIM: u64 = 4;
const PLE_DIM: u64 = 4; // embedding_length_per_layer_input
const PLE_ROWS: u64 = 40;
const F32: u32 = 0;
const Q2_K: u32 = 10;
const IQ2_XS: u32 = 17;
const IQ1_S: u32 = 19;
const IQ4_NL: u32 = 20;

fn hparams() -> Vec<(String, Kv)> {
    let p = |k: &str| format!("qwen4exp.{k}");
    vec![
        ("general.architecture".into(), Kv::Str("qwen4exp")),
        (p("block_count"), Kv::U32(5)),
        (p("nextn_predict_layers"), Kv::U32(1)),
        (p("context_length"), Kv::U32(4096)),
        (p("embedding_length"), Kv::U32(E as u32)),
        (p("attention.head_count"), Kv::U32(HEADS as u32)),
        (p("attention.head_count_kv"), Kv::U32(KV_HEADS as u32)),
        (p("attention.key_length"), Kv::U32(HEAD_DIM as u32)),
        (p("attention.value_length"), Kv::U32(VAL_DIM as u32)),
        (p("attention.layer_norm_rms_epsilon"), Kv::F32(1e-6)),
        (p("expert_count"), Kv::U32(N_EXPERT as u32)),
        (p("expert_used_count"), Kv::U32(2)),
        (p("expert_feed_forward_length"), Kv::U32(FF_EXP as u32)),
        (
            p("expert_shared_feed_forward_length"),
            Kv::U32(FF_SH as u32),
        ),
        (p("rope.freq_base"), Kv::F32(10_000_000.0)),
        (p("rope.dimension_count"), Kv::U32(HEAD_DIM as u32)),
        (p("ssm.conv_kernel"), Kv::U32(D_CONV as u32)),
        (p("ssm.inner_size"), Kv::U32((D_STATE * DT_RANK) as u32)),
        (p("ssm.state_size"), Kv::U32(D_STATE as u32)),
        (p("ssm.time_step_rank"), Kv::U32(DT_RANK as u32)),
        (p("ssm.group_count"), Kv::U32(N_GROUP as u32)),
        (p("hyper_connection.count"), Kv::U32(HC as u32)),
        (p("hyper_connection.low_rank"), Kv::U32(HC_LR as u32)),
        (p("attention.indexer.head_count"), Kv::U32(IDX_HEADS as u32)),
        (p("attention.indexer.key_length"), Kv::U32(IDX_DIM as u32)),
        (p("attention.indexer.top_k"), Kv::U32(16)),
        (p("full_attention_interval"), Kv::U32(4)),
        (p("ple.layers"), Kv::U32s(vec![1])),
        (p("ple.ngram_size"), Kv::U32(3)),
        (p("ple.heads_per_ngram"), Kv::U32(2)),
        (p("ple.conv_kernel"), Kv::U32(4)),
        (p("ple.eos_token_id"), Kv::U32(7)),
        (
            p("embedding_length_per_layer_input"),
            Kv::U32(PLE_DIM as u32),
        ),
        (p("ple.layer_multipliers"), Kv::U64s(vec![3, 5, 7])),
        (p("ple.head_offsets"), Kv::U64s(vec![0, 10, 20, 30])),
        (p("ple.head_vocab_sizes"), Kv::U64s(vec![10, 10, 10, 10])),
    ]
}

/// The tensors of one block `il` of a qwen4exp GGUF, written out from llama.cpp
/// `load_block` (the unmerged HC / recurrent spellings on odd layers so both
/// spellings are covered).
fn block(f: &mut Fixture, il: u64, recurrent: bool, ple: bool) {
    let n = |s: &str| format!("blk.{il}.{s}");
    let hc_dim = HC * E;
    f.t(&n("hc_attn_norm.weight"), &[E, HC], F32);
    f.t(&n("hc_attn_up.weight"), &[HC_LR, hc_dim], F32);
    f.t(&n("hc_ffn_norm.weight"), &[E, HC], F32);
    f.t(&n("hc_ffn_up.weight"), &[HC_LR, hc_dim], F32);
    if il % 2 == 0 {
        f.t(&n("hc_attn_down_inject.weight"), &[hc_dim, HC_LR + HC], F32);
        f.t(&n("hc_ffn_down_inject.weight"), &[hc_dim, HC_LR + HC], F32);
    } else {
        f.t(&n("hc_attn_down.weight"), &[hc_dim, HC_LR], F32);
        f.t(&n("hc_attn_inject.weight"), &[hc_dim, HC], F32);
        f.t(&n("hc_ffn_down.weight"), &[hc_dim, HC_LR], F32);
        f.t(&n("hc_ffn_inject.weight"), &[hc_dim, HC], F32);
    }
    if recurrent {
        let key_dim = D_STATE * N_GROUP;
        let value_dim = D_STATE * DT_RANK;
        let conv_dim = key_dim * 2 + value_dim;
        if il % 2 == 0 {
            f.t(&n("attn_qkv_gate.weight"), &[E, conv_dim + value_dim], Q2_K);
            f.t(&n("ssm_beta_alpha.weight"), &[E, 2 * DT_RANK], F32);
        } else {
            f.t(&n("attn_qkv.weight"), &[E, conv_dim], Q2_K);
            f.t(&n("attn_gate.weight"), &[E, value_dim], Q2_K);
            f.t(&n("ssm_beta.weight"), &[E, DT_RANK], F32);
            f.t(&n("ssm_alpha.weight"), &[E, DT_RANK], F32);
        }
        f.t(&n("ssm_conv1d.weight"), &[D_CONV, conv_dim], F32);
        f.t(&n("ssm_dt.bias"), &[DT_RANK], F32);
        f.t(&n("ssm_a"), &[DT_RANK], F32);
        f.t(&n("ssm_norm.weight"), &[D_STATE], F32);
        f.t(&n("ssm_out.weight"), &[value_dim, E], Q2_K);
    } else {
        f.t(&n("attn_q.weight"), &[E, HEAD_DIM * HEADS * 2], Q2_K);
        f.t(&n("attn_k.weight"), &[E, HEAD_DIM * KV_HEADS], Q2_K);
        f.t(&n("attn_v.weight"), &[E, VAL_DIM * KV_HEADS], Q2_K);
        f.t(&n("attn_output.weight"), &[VAL_DIM * HEADS, E], Q2_K);
        f.t(&n("attn_q_norm.weight"), &[HEAD_DIM], F32);
        f.t(&n("attn_k_norm.weight"), &[HEAD_DIM], F32);
        f.t(&n("indexer.q_proj.weight"), &[E, IDX_HEADS * IDX_DIM], Q2_K);
        f.t(&n("indexer.k_proj.weight"), &[E, IDX_DIM], Q2_K);
        f.t(&n("indexer.q_norm.weight"), &[IDX_DIM], F32);
        f.t(&n("indexer.k_norm.weight"), &[IDX_DIM], F32);
    }
    if ple {
        f.t(&n("ple_key.weight"), &[PLE_EMBD, hc_dim], F32);
        f.t(&n("ple_value.weight"), &[PLE_EMBD, E], F32);
        f.t(&n("ple_norm_key.weight"), &[E, HC], F32);
        f.t(&n("ple_norm_query.weight"), &[E, HC], F32);
        f.t(&n("ple_norm_conv.weight"), &[E, HC], F32);
        f.t(&n("ple_conv1d.weight"), &[4, hc_dim], F32);
    }
    f.t(&n("ffn_gate_inp.weight"), &[E, N_EXPERT], F32);
    f.t(&n("ffn_down_exps.weight"), &[FF_EXP, E, N_EXPERT], Q2_K);
    if il % 2 == 0 {
        f.t(
            &n("ffn_gate_up_exps.weight"),
            &[E, 2 * FF_EXP, N_EXPERT],
            Q2_K,
        );
    } else {
        f.t(&n("ffn_gate_exps.weight"), &[E, FF_EXP, N_EXPERT], Q2_K);
        f.t(&n("ffn_up_exps.weight"), &[E, FF_EXP, N_EXPERT], Q2_K);
    }
    f.t(&n("ffn_gate_inp_shexp.weight"), &[E], F32);
    f.t(&n("ffn_gate_shexp.weight"), &[E, FF_SH], Q2_K);
    f.t(&n("ffn_up_shexp.weight"), &[E, FF_SH], Q2_K);
    f.t(&n("ffn_down_shexp.weight"), &[FF_SH, E], Q2_K);
}

fn mtp(f: &mut Fixture, il: u64) {
    let n = |s: &str| format!("blk.{il}.{s}");
    let hc_dim = HC * E;
    f.t(&n("nextn.eh_proj.weight"), &[2 * E, E], Q2_K);
    f.t(&n("nextn.enorm.weight"), &[E], F32);
    f.t(&n("nextn.hnorm.weight"), &[E, HC], F32);
    f.t(&n("nextn.hc_head_norm.weight"), &[E, HC], F32);
    f.t(&n("nextn.hc_head_down.weight"), &[hc_dim, HC_LR], F32);
    f.t(&n("nextn.hc_head_up.weight"), &[HC_LR, hc_dim], F32);
}

/// A full single-file qwen4exp header: every global, 4 trunk blocks, 1 MTP block.
fn fixture() -> Fixture {
    let mut f = Fixture {
        kvs: hparams(),
        tensors: Vec::new(),
    };
    let hc_dim = HC * E;
    f.t("token_embd.weight", &[E, V], Q2_K);
    f.t("output.weight", &[E, V], Q2_K);
    f.t("output_hc_norm.weight", &[E, HC], F32);
    f.t("output_hc_down.weight", &[hc_dim, HC_LR], F32);
    f.t("output_hc_up.weight", &[HC_LR, hc_dim], F32);
    f.t("per_layer_token_embd.weight", &[PLE_DIM, PLE_ROWS], IQ4_NL);
    f.t("per_layer_token_embd.scale", &[1], F32);
    for il in 0..4 {
        block(&mut f, il, il != 3, il == 1);
    }
    block(&mut f, 4, false, false);
    mtp(&mut f, 4);
    f
}

fn meta_of(f: &Fixture) -> Qwen4ExpGgufMeta {
    Qwen4ExpGgufMeta::from_model(&f.model()).expect("fixture metadata reads")
}

fn err_text<T: std::fmt::Debug>(r: crate::error::Result<T>) -> String {
    format!("{}", r.expect_err("expected an error"))
}

// ---------------------------------------------------------------------------
// Architecture detection and metadata
// ---------------------------------------------------------------------------

#[test]
fn gguf_qwen4exp_arch_is_detected_from_general_architecture() {
    let f = fixture();
    assert!(is_qwen4exp_gguf(&f.model()));
    let mut other = fixture();
    other.kv("general.architecture", Kv::Str("qwen35"));
    assert!(!is_qwen4exp_gguf(&other.model()));
}

#[test]
fn gguf_qwen4_moe_and_qwen4moe_refuse_fail_closed_in_dense_loaders() {
    for arch in [
        "qwen4_moe",
        "qwen4moe",
        "QWEN4MOE",
        "qwen4_exp",
        "qwen4-moe",
        "qwen4moe ",
        "qwen4 moe",
        "qwen4\u{200b}moe",
        "qwen4mo\u{0435}",
        "qwen4\u{043c}oe",
        "qwe\u{03b7}4moe",
        "qwen4m\u{03bf}e",
    ] {
        let mut f = fixture();
        f.kv("general.architecture", Kv::Str(arch));
        let model = f.model();
        assert!(is_qwen4exp_gguf(&model), "{arch} must be detected as Qwen4");
        assert!(
            dense_loader_must_refuse(&model),
            "{arch} must be refused by dense GGUF loaders"
        );
        let msg = dense_loader_refusal(&model).to_string();
        assert!(msg.contains("refusal, not a fallback"), "{arch}: {msg}");
        assert!(msg.contains("sparse-attention indexer"), "{arch}: {msg}");
        let err = crate::gguf::QuantizedGGUFTransformer::from_gguf(&model, &[])
            .err()
            .expect("QuantizedGGUFTransformer must refuse qwen4_moe");
        assert!(err.to_string().contains("refusal, not a fallback"));
        let err_f32 = crate::gguf::GGUFTransformer::from_gguf(&model, &[])
            .err()
            .expect("GGUFTransformer must refuse qwen4_moe");
        assert!(err_f32.to_string().contains("refusal, not a fallback"));
    }
    for non_qwen4 in ["qwen3", "qwen3_moe", "qwen35"] {
        let mut f = fixture_without_mtp();
        f.kv("general.architecture", Kv::Str(non_qwen4));
        assert!(!dense_loader_must_refuse(&f.model()), "{non_qwen4}");
    }
}

#[test]
fn gguf_qwen4exp_metadata_reads_arch_prefixed_keys() {
    let m = meta_of(&fixture());
    assert_eq!(m.block_count, 5);
    assert_eq!(m.nextn_predict_layers, 1);
    assert_eq!(m.n_layer, 4, "n_layer = block_count - nextn_predict_layers");
    assert_eq!(m.n_embd, E);
    assert_eq!(m.n_vocab, V, "n_vocab is ne1 of token_embd.weight");
    assert_eq!(m.n_head, HEADS);
    assert_eq!(m.n_head_kv, KV_HEADS);
    assert_eq!(m.head_dim, HEAD_DIM);
    assert_eq!(m.n_expert, N_EXPERT);
    assert_eq!(m.n_ff_exp, FF_EXP);
    assert_eq!(m.n_ff_shexp, FF_SH);
    assert_eq!(m.hc_count, HC);
    assert_eq!(m.hc_low_rank, HC_LR);
    assert_eq!(m.ple_layers, vec![1]);
    assert_eq!(m.ple_n_heads, 4, "(ngram_size - 1) * heads_per_ngram");
    assert_eq!(m.ple_min_rows, 40, "max(offset + vocab_size)");
}

#[test]
fn gguf_qwen4exp_layer_kinds_follow_full_attention_interval() {
    let m = meta_of(&fixture());
    let kinds: Vec<bool> = (0..5).map(|i| m.is_recurrent(i)).collect();
    assert_eq!(
        kinds,
        vec![true, true, true, false, false],
        "MTP layer 4 is full attention"
    );
    assert!(m.is_mtp(4) && !m.is_mtp(3));
}

#[test]
fn gguf_qwen4exp_recurrent_layers_array_overrides_interval() {
    let mut f = fixture();
    f.kv(
        "qwen4exp.attention.recurrent_layers",
        Kv::Bools(vec![false, true, true, true, false]),
    );
    // The interval key stays: interval 4 derives [T, T, T, F, F], so only a reader that takes
    // the array can produce this vector (lane-1 finding 3, PR #7356: the old pattern equalled
    // the interval default, so deleting the array branch left the test green).
    let m = meta_of(&f);
    let kinds: Vec<bool> = (0..5).map(|i| m.is_recurrent(i)).collect();
    assert_eq!(kinds, vec![false, true, true, true, false]);
}

#[test]
fn gguf_qwen4exp_missing_required_key_is_named_not_defaulted() {
    for key in [
        "qwen4exp.block_count",
        "qwen4exp.embedding_length",
        "qwen4exp.hyper_connection.count",
        "qwen4exp.ssm.state_size",
        "qwen4exp.attention.indexer.head_count",
        "qwen4exp.embedding_length_per_layer_input",
    ] {
        let mut f = fixture();
        f.drop_kv(key);
        let msg = err_text(Qwen4ExpGgufMeta::from_model(&f.model()));
        assert!(
            msg.contains(key),
            "error for missing {key} must name it: {msg}"
        );
    }
}

#[test]
fn gguf_qwen4exp_hyper_connection_count_one_is_refused() {
    let mut f = fixture();
    f.kv("qwen4exp.hyper_connection.count", Kv::U32(1));
    let msg = err_text(Qwen4ExpGgufMeta::from_model(&f.model()));
    assert!(msg.contains("hyper_connection.count"), "{msg}");
}

#[test]
fn gguf_qwen4exp_ple_layer_must_be_a_linear_attention_layer() {
    let mut f = fixture();
    f.kv("qwen4exp.ple.layers", Kv::U32s(vec![3]));
    let msg = err_text(Qwen4ExpGgufMeta::from_model(&f.model()));
    assert!(msg.contains("PLE layer 3"), "{msg}");
}

#[test]
fn gguf_qwen4exp_ple_head_arrays_must_match_head_count() {
    let mut f = fixture();
    f.kv("qwen4exp.ple.head_offsets", Kv::U64s(vec![0, 10]));
    let msg = err_text(Qwen4ExpGgufMeta::from_model(&f.model()));
    assert!(msg.contains("ple.head_offsets"), "{msg}");
}

// ---------------------------------------------------------------------------
// Tensor-name mapping
// ---------------------------------------------------------------------------

#[test]
fn gguf_qwen4exp_every_fixture_tensor_is_mapped() {
    let f = fixture();
    let model = f.model();
    let m = meta_of(&f);
    let unmapped = unmapped_tensors(&model, &m);
    assert!(unmapped.is_empty(), "unmapped: {unmapped:?}");
    assert_eq!(model.tensors.len(), f.tensors.len());
}

#[test]
fn gguf_qwen4exp_tensor_families() {
    let m = meta_of(&fixture());
    let cases: &[(&str, Option<TensorFamily>)] = &[
        ("token_embd.weight", Some(TensorFamily::Embedding)),
        ("output.weight", Some(TensorFamily::Embedding)),
        ("output_hc_down.weight", Some(TensorFamily::HyperConnection)),
        (
            "per_layer_token_embd.weight",
            Some(TensorFamily::NgramEmbedding),
        ),
        (
            "per_layer_token_embd.scale",
            Some(TensorFamily::NgramEmbedding),
        ),
        (
            "blk.0.hc_attn_down_inject.weight",
            Some(TensorFamily::HyperConnection),
        ),
        (
            "blk.0.attn_qkv_gate.weight",
            Some(TensorFamily::LinearAttention),
        ),
        ("blk.1.attn_qkv.weight", Some(TensorFamily::LinearAttention)),
        ("blk.0.ssm_a", Some(TensorFamily::LinearAttention)),
        ("blk.0.ssm_dt.bias", Some(TensorFamily::LinearAttention)),
        ("blk.3.attn_q.weight", Some(TensorFamily::FullAttention)),
        ("blk.3.attn_qkv.weight", Some(TensorFamily::FullAttention)),
        ("blk.3.attn_q.bias", Some(TensorFamily::FullAttention)),
        ("blk.3.indexer.q_proj.weight", Some(TensorFamily::Indexer)),
        (
            "blk.1.ple_conv1d.weight",
            Some(TensorFamily::PerLayerEmbedding),
        ),
        ("blk.2.ffn_gate_up_exps.weight", Some(TensorFamily::Moe)),
        ("blk.2.ffn_gate_inp_shexp.weight", Some(TensorFamily::Moe)),
        ("blk.4.attn_q.weight", Some(TensorFamily::Mtp)),
        ("blk.4.nextn.eh_proj.weight", Some(TensorFamily::Mtp)),
        // Wrong layer kind: full-attention weights on a linear layer and
        // DeltaNet weights on a full layer are not part of the arch.
        ("blk.0.attn_q.weight", None),
        ("blk.3.ssm_a", None),
        ("blk.3.attn_gate.weight", None),
        // PLE tensors only on the declared PLE layer.
        ("blk.2.ple_key.weight", None),
        // nextn only on MTP layers.
        ("blk.3.nextn.enorm.weight", None),
        // Out of range, other archs' spellings, vision.
        ("blk.5.attn_q.weight", None),
        ("output_norm.weight", None),
        ("blk.0.attn_norm.weight", None),
        ("blk.0.ffn_gate_exps.bias", None),
        ("v.blk.0.attn_q.weight", None),
        ("mm.input_projection.weight", None),
        ("blk.x.attn_q.weight", None),
    ];
    for (name, want) in cases {
        assert_eq!(map_gguf_tensor(name, &m), *want, "{name}");
    }
}

#[test]
fn gguf_qwen4exp_unknown_tensor_is_reported_by_name() {
    let mut f = fixture();
    f.t("blk.0.attn_norm.weight", &[E], F32);
    let m = meta_of(&f);
    assert_eq!(
        unmapped_tensors(&f.model(), &m),
        vec!["blk.0.attn_norm.weight".to_string()]
    );
}

// ---------------------------------------------------------------------------
// LAYOUT-001: ggml dims (ne0 first) and the row-major shape
// ---------------------------------------------------------------------------

#[test]
fn gguf_qwen4exp_shape_contract_holds_on_fixture() {
    let f = fixture();
    let m = meta_of(&f);
    check_shapes(&f.model(), &m).expect("fixture shapes match the contract");
}

#[test]
fn gguf_qwen4exp_row_major_shape_reverses_ggml_dims() {
    // token_embd ggml {n_embd, n_vocab} is row-major [n_vocab, n_embd].
    assert_eq!(row_major_shape(&[E, V]), vec![V as usize, E as usize]);
    assert_eq!(
        row_major_shape(&[FF_EXP, E, N_EXPERT]),
        vec![N_EXPERT as usize, E as usize, FF_EXP as usize]
    );
    // The parsed TensorInfo already carries the row-major shape.
    let model = fixture().model();
    let embd = model
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .expect("embd");
    assert_eq!(embd.dims, vec![V, E]);
}

#[test]
fn gguf_qwen4exp_transposed_tensor_is_refused_by_name() {
    for (name, bad) in [
        ("token_embd.weight", vec![V, E]),
        // Each `bad` is the true transpose of the ggml shape (same element count, axes
        // swapped), so a check that compared element counts would pass it (PR #7356 lane-1
        // finding 8: attn_q was [E, HEAD_DIM*HEADS], which also dropped the `* 2`).
        ("blk.3.attn_q.weight", vec![HEAD_DIM * HEADS * 2, E]),
        ("blk.3.attn_output.weight", vec![E, VAL_DIM * HEADS]),
        // ssm_out is square in this fixture (E = 8 = D_STATE*DT_RANK): a transpose of a
        // square matrix is invisible to a shape contract, so it is not listed.
        ("blk.3.attn_k.weight", vec![HEAD_DIM * KV_HEADS, E]),
        ("blk.0.ffn_down_exps.weight", vec![E, FF_EXP, N_EXPERT]),
        ("blk.1.ffn_gate_inp.weight", vec![N_EXPERT, E]),
        (
            "blk.1.ssm_conv1d.weight",
            vec![(2 * D_STATE * N_GROUP) + D_STATE * DT_RANK, D_CONV],
        ),
        ("blk.0.hc_attn_up.weight", vec![HC * E, HC_LR]),
        ("per_layer_token_embd.weight", vec![PLE_ROWS, PLE_DIM]),
    ] {
        let mut f = fixture();
        let ggml = &f.tensors.iter().find(|t| t.0 == name).expect(name).1;
        assert_eq!(
            ggml.iter().product::<u64>(),
            bad.iter().product::<u64>(),
            "{name}: `bad` must keep the element count (a transpose, not a resize)"
        );
        f.reshape(name, &bad);
        let m = meta_of(&f);
        let msg = err_text(check_shapes(&f.model(), &m));
        assert!(msg.contains(name), "{name}: {msg}");
    }
}

#[test]
fn gguf_qwen4exp_attn_output_input_width_is_value_dim() {
    // Each head emits value_dim values, so attn_output reads value_dim * n_head (lane-1
    // finding 3, PR #7356). A head_dim-wide projection is refused by name.
    let mut f = fixture();
    assert_eq!(meta_of(&f).value_dim, VAL_DIM);
    f.reshape("blk.3.attn_output.weight", &[HEAD_DIM * HEADS, E]);
    let msg = err_text(check_shapes(&f.model(), &meta_of(&f)));
    assert!(msg.contains("blk.3.attn_output.weight"), "{msg}");
}

#[test]
fn gguf_qwen4exp_ple_projections_read_ple_embd_not_n_embd() {
    // ple_key / ple_value multiply the gathered engram (ple_n_heads * ple_head_dim wide),
    // not the hidden state (lane-1 finding 2, PR #7356). An n_embd-wide input is refused.
    for (name, out) in [
        ("blk.1.ple_key.weight", HC * E),
        ("blk.1.ple_value.weight", E),
    ] {
        let mut f = fixture();
        f.reshape(name, &[E, out]);
        let msg = err_text(check_shapes(&f.model(), &meta_of(&f)));
        assert!(msg.contains(name), "{name}: {msg}");
    }
}

#[test]
fn gguf_qwen4exp_missing_required_tensor_is_refused_by_name() {
    let mut f = fixture();
    f.tensors.retain(|t| t.0 != "blk.2.ssm_out.weight");
    let m = meta_of(&f);
    let msg = err_text(check_shapes(&f.model(), &m));
    assert!(msg.contains("blk.2.ssm_out.weight"), "{msg}");
}

#[test]
fn gguf_qwen4exp_engram_with_too_few_rows_is_refused() {
    let mut f = fixture();
    f.reshape("per_layer_token_embd.weight", &[PLE_DIM, 39]);
    let m = meta_of(&f);
    let msg = err_text(check_shapes(&f.model(), &m));
    assert!(msg.contains("per_layer_token_embd.weight"), "{msg}");
}

// ---------------------------------------------------------------------------
// Split GGUF: the engram in the last shard
// ---------------------------------------------------------------------------

fn split_kvs(f: &mut Fixture, no: u16, count: u16, total: i32) {
    f.kv("split.no", Kv::U16(no));
    f.kv("split.count", Kv::U16(count));
    f.kv("split.tensors.count", Kv::I32(total));
}

/// Two shards in llama.cpp `gguf-split` form: shard 0 carries the arch
/// metadata and every tensor but the engram; shard 1 carries only the split
/// keys and `per_layer_token_embd.weight` (IQ4_NL).
fn split_pair() -> (Fixture, Fixture) {
    split_of(fixture_without_mtp())
}

fn split_of(full: Fixture) -> (Fixture, Fixture) {
    let total = full.tensors.len() as i32;
    let mut first = Fixture {
        kvs: full.kvs,
        tensors: Vec::new(),
    };
    let mut last = Fixture {
        kvs: Vec::new(),
        tensors: Vec::new(),
    };
    for t in full.tensors {
        if t.0 == "per_layer_token_embd.weight" {
            last.tensors.push(t);
        } else {
            first.tensors.push(t);
        }
    }
    split_kvs(&mut first, 0, 2, total);
    split_kvs(&mut last, 1, 2, total);
    (first, last)
}

#[test]
fn gguf_qwen4exp_split_set_finds_engram_in_last_shard() {
    let (a, b) = split_pair();
    let shards = vec![a.model(), b.model()];
    let set = validate_split_set(&shards).expect("split set validates");
    assert_eq!(set.engram_shard, Some(1));
    assert_eq!(set.total_tensors, a.tensors.len() + b.tensors.len());
    let engram = set.engram.as_ref().expect("PLE set has an engram");
    assert_eq!(engram.qtype, IQ4_NL);
    // TensorInfo dims are row-major (the parser reverses ggml order).
    assert_eq!(engram.dims, vec![PLE_ROWS, PLE_DIM]);
    // The arch metadata is read from shard 0. Unmapped names are refused by
    // `validate_split_set` (pinned by `validate_split_set_refuses_an_extra_unknown_tensor_by_name`),
    // so there is no unmapped list to assert on here.
}

#[test]
fn gguf_qwen4exp_split_set_accepts_any_shard_order() {
    let (a, b) = split_pair();
    let shards = vec![b.model(), a.model()];
    let set = validate_split_set(&shards).expect("order-independent");
    assert_eq!(
        set.engram_shard,
        Some(1),
        "reported by split.no, not slice position"
    );
}

#[test]
fn gguf_qwen4exp_split_set_missing_shard_is_refused() {
    let (a, _) = split_pair();
    let msg = err_text(validate_split_set(&[a.model()]));
    assert!(msg.contains("split.count"), "{msg}");
}

#[test]
fn gguf_qwen4exp_split_set_tensor_count_mismatch_is_refused() {
    let (mut a, b) = split_pair();
    split_kvs(&mut a, 0, 2, 9999);
    let msg = err_text(validate_split_set(&[a.model(), b.model()]));
    assert!(msg.contains("split.tensors.count"), "{msg}");
}

#[test]
fn gguf_qwen4exp_split_set_without_engram_is_refused() {
    let (a, mut b) = split_pair();
    b.tensors.clear();
    b.t("blk.0.ssm_a.extra", &[1], F32);
    let msg = err_text(validate_split_set(&[a.model(), b.model()]));
    // The split-set check, not the generic missing-tensor one (round 3, lane 1 F3).
    assert!(
        msg.contains(
            "the split set has PLE layers, but no shard holds per_layer_token_embd.weight"
        ),
        "{msg}"
    );
}

#[test]
fn gguf_qwen4exp_split_set_duplicate_tensor_is_refused() {
    let (a, mut b) = split_pair();
    b.t("token_embd.weight", &[E, V], Q2_K);
    let total = (a.tensors.len() + b.tensors.len()) as i32;
    let mut a = a;
    split_kvs(&mut a, 0, 2, total);
    split_kvs(&mut b, 1, 2, total);
    let msg = err_text(validate_split_set(&[a.model(), b.model()]));
    assert!(msg.contains("token_embd.weight"), "{msg}");
}

// ---------------------------------------------------------------------------
// Refusals by name: the vision tower (mmproj) and the MTP head
// ---------------------------------------------------------------------------

fn mmproj() -> Fixture {
    let mut f = Fixture {
        kvs: vec![("general.architecture".into(), Kv::Str("clip"))],
        tensors: Vec::new(),
    };
    f.t("v.patch_embd.weight", &[16, 16, 3, 32], F32);
    f.t("v.blk.0.attn_q.weight", &[32, 32], F32);
    f.t("mm.input_projection.weight", &[32, E], F32);
    f
}

#[test]
fn gguf_qwen4exp_vision_mmproj_file_is_refused_by_name() {
    let model = mmproj().model();
    let msg = err_text(refuse_non_text_file(
        std::path::Path::new("Qwen3.8-Flash-Next-GGUF/mmproj-F16.gguf"),
        &model,
    ));
    assert!(msg.contains("vision tower"), "{msg}");
    assert!(msg.contains("mmproj"), "{msg}");
}

#[test]
fn gguf_qwen4exp_vision_tensors_are_refused_even_under_a_text_name() {
    let mut f = fixture();
    f.t("v.blk.0.attn_q.weight", &[32, 32], F32);
    let msg = err_text(refuse_non_text_file(
        std::path::Path::new("model-00001-of-00002.gguf"),
        &f.model(),
    ));
    assert!(msg.contains("vision tower"), "{msg}");
    assert!(msg.contains("v.blk.0.attn_q.weight"), "{msg}");
}

#[test]
fn gguf_qwen4exp_mtp_dir_is_refused_by_name() {
    let f = fixture();
    for p in [
        "Qwen3.8-Flash-Next-GGUF/MTP/model.gguf",
        "Qwen3.8-Flash-Next-GGUF/mtp/model.gguf",
    ] {
        let msg = err_text(refuse_non_text_file(std::path::Path::new(p), &f.model()));
        assert!(msg.contains("MTP"), "{p}: {msg}");
    }
}

#[test]
fn gguf_qwen4exp_text_file_passes_the_refusals() {
    let f = fixture();
    refuse_non_text_file(
        std::path::Path::new("Qwen3.8-Flash-Next-GGUF/UD-Q2_K_XL/model-00001-of-00002.gguf"),
        &f.model(),
    )
    .expect("text shard is not refused");
}

#[test]
fn gguf_qwen4exp_mtp_tensors_are_split_out_of_the_trunk() {
    let f = fixture();
    let m = meta_of(&f);
    let mtp = mtp_tensors(&f.model(), &m);
    assert!(!mtp.is_empty());
    assert!(mtp.iter().all(|n| n.starts_with("blk.4.")), "{mtp:?}");
    assert!(mtp.contains(&"blk.4.nextn.eh_proj.weight".to_string()));
}

/// The trunk without its MTP block: block_count 4, no nextn layers.
fn fixture_without_mtp() -> Fixture {
    let mut f = fixture();
    f.kv("qwen4exp.block_count", Kv::U32(4));
    f.kv("qwen4exp.nextn_predict_layers", Kv::U32(0));
    f.tensors.retain(|t| !t.0.starts_with("blk.4."));
    f
}

#[test]
fn qwen4_exp_mtp_absent_gguf_passes_the_load_contract() {
    let f = fixture_without_mtp();
    let model = f.model();
    let meta = load_qwen4exp_gguf(&model).expect("trunk-only file passes the contract");
    assert_eq!((meta.block_count, meta.n_layer), (4, 4));
    let err = match crate::gguf::QuantizedGGUFTransformer::from_gguf(&model, &[]) {
        Ok(_) => panic!("the dense forward does not run qwen4exp"),
        Err(e) => e.to_string(),
    };
    assert!(!err.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{err}");
    assert!(err.contains("dense GGUF forward does not run it"), "{err}");
}

// ---------------------------------------------------------------------------
// Dequant coverage: UD-IQ1_S / UD-IQ2_XS have no dequantizer here
// ---------------------------------------------------------------------------

#[test]
fn gguf_qwen4exp_q2k_and_iq4nl_mix_has_full_dequant_coverage() {
    let f = fixture();
    assert!(dequant_gaps(&f.model()).is_empty());
}

#[test]
fn gguf_qwen4exp_iq1s_and_iq2xs_are_reported_as_dequant_gaps() {
    let mut f = fixture();
    f.retype("blk.0.ffn_down_exps.weight", IQ1_S);
    f.retype("blk.1.ffn_gate_exps.weight", IQ2_XS);
    let gaps = dequant_gaps(&f.model());
    let names: Vec<(&str, &str)> = gaps
        .iter()
        .map(|g| (g.tensor.as_str(), g.type_name))
        .collect();
    assert_eq!(
        names,
        vec![
            ("blk.0.ffn_down_exps.weight", "IQ1_S"),
            ("blk.1.ffn_gate_exps.weight", "IQ2_XS")
        ]
    );
}

// ---------------------------------------------------------------------------
// PR #7356 round 2 (lane 1): MTP on every entry, metadata types, PLE-free split sets
// ---------------------------------------------------------------------------

#[test]
fn qwen4_exp_mtp_nextn_tensor_is_refused_when_nextn_predict_layers_is_zero_or_absent() {
    for drop_key in [false, true] {
        let mut f = fixture_without_mtp();
        if drop_key {
            f.drop_kv("qwen4exp.nextn_predict_layers");
        }
        f.t("blk.3.nextn.eh_proj.weight", &[2 * E, E], Q2_K);
        let model = f.model();
        let msg = err_text(load_qwen4exp_gguf(&model));
        assert!(
            msg.contains("layer 3 is not an MTP layer"),
            "{drop_key}: {msg}"
        );
        assert!(
            msg.contains("blk.3.nextn.eh_proj.weight"),
            "{drop_key}: {msg}"
        );
        let dense = match crate::gguf::QuantizedGGUFTransformer::from_gguf(&model, &[]) {
            Ok(_) => panic!("must not load"),
            Err(e) => e.to_string(),
        };
        assert!(dense.contains("layer 3 is not an MTP layer"), "{dense}");
    }
}

#[test]
fn qwen4_exp_mtp_shard_with_incomplete_metadata_is_refused_by_name() {
    // A qwen4exp file whose arch metadata is incomplete (here: no block_count); its nextn
    // tensors still name the refusal (the metadata error would hide them). The arch-less
    // shard a real gguf-split set has is the next test.
    let mut f = fixture();
    f.tensors.retain(|t| t.0.starts_with("blk.4.nextn."));
    f.drop_kv("qwen4exp.block_count");
    let msg = err_text(load_qwen4exp_gguf(&f.model()));
    assert!(msg.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{msg}");
    assert!(msg.contains("blk.4.nextn.eh_proj.weight"), "{msg}");
}

/// A non-first `gguf-split` shard as `split_of` builds it: the split keys only, no
/// `general.architecture`, and here the nextn tensors (PR #7356 round 3, lane 1 F2).
fn archless_nextn_shard() -> Fixture {
    let mut f = fixture();
    f.tensors.retain(|t| t.0.starts_with("blk.4.nextn."));
    f.kvs.clear();
    split_kvs(&mut f, 1, 2, 99);
    f
}

#[test]
fn qwen4_exp_mtp_lone_archless_shard_is_refused_by_name_on_every_entry() {
    let model = archless_nextn_shard().model();
    assert_eq!(model.architecture(), None, "the shard is arch-less");
    let quant = match crate::gguf::QuantizedGGUFTransformer::from_gguf(&model, &[]) {
        Ok(_) => panic!("must not load"),
        Err(e) => e.to_string(),
    };
    let f32 = match crate::gguf::GGUFTransformer::from_gguf(&model, &[]) {
        Ok(_) => panic!("must not load"),
        Err(e) => e.to_string(),
    };
    for msg in [err_text(load_qwen4exp_gguf(&model)), quant, f32] {
        assert!(msg.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{msg}");
        assert!(msg.contains("blk.4.nextn.eh_proj.weight"), "{msg}");
    }
}

#[test]
fn qwen4_exp_archless_shard_without_nextn_keeps_the_generic_path() {
    // Only nextn tensors route an arch-less file to the qwen4exp contract.
    let mut f = archless_nextn_shard();
    f.tensors.clear();
    f.t("per_layer_token_embd.weight", &[PLE_DIM, PLE_ROWS], IQ4_NL);
    assert!(!dense_loader_must_refuse(&f.model()));
    assert!(dense_loader_must_refuse(&fixture_without_mtp().model()));
}

// ---------------------------------------------------------------------------
// R419 (#8324): exact nextn allowlist, MTP tensors skipped, only MTP-enable refuses
// ---------------------------------------------------------------------------

/// A file length no fixture tensor reaches.
const ROOMY: u64 = 1 << 40;

/// The six allowlisted names of the fixture's one MTP layer, written out by hand.
const BLK4_NEXTN: [&str; 6] = [
    "blk.4.nextn.eh_proj.weight",
    "blk.4.nextn.enorm.weight",
    "blk.4.nextn.hnorm.weight",
    "blk.4.nextn.hc_head_norm.weight",
    "blk.4.nextn.hc_head_down.weight",
    "blk.4.nextn.hc_head_up.weight",
];

fn set_offset(model: &mut GGUFModel, name: &str, offset: u64) {
    let t = model
        .tensors
        .iter_mut()
        .find(|t| t.name == name)
        .expect("the tensor is in the fixture");
    t.offset = offset;
}

/// `split_of(fixture())` with the nextn tensors moved to shard 1.
fn split_with_nextn_in_last_shard() -> (Fixture, Fixture) {
    let (mut a, mut b) = split_of(fixture());
    let (nextn, rest): (Vec<_>, Vec<_>) =
        a.tensors.into_iter().partition(|t| t.0.contains("nextn."));
    a.tensors = rest;
    b.tensors.extend(nextn);
    (a, b)
}

#[test]
fn r419_exact_nextn_allowlist_is_accepted_by_the_split_validator_and_the_load() {
    let f = fixture();
    let model = f.model();
    let meta = load_qwen4exp_gguf(&model).expect("an MTP-bearing file passes the load contract");
    assert_eq!((meta.n_layer, meta.block_count), (4, 5));
    let nextn: Vec<&str> = f
        .tensors
        .iter()
        .map(|t| t.0.as_str())
        .filter(|n| n.contains("nextn."))
        .collect();
    assert_eq!(nextn, BLK4_NEXTN);
    for name in BLK4_NEXTN {
        assert_eq!(map_gguf_tensor(name, &meta), Some(TensorFamily::Mtp));
    }
    let (a, b) = split_of(fixture());
    let set = validate_split_set(&[a.model(), b.model()]).expect("the MTP set validates");
    assert_eq!(set.total_tensors, f.tensors.len());
    // `validate_split_set` refuses any unmapped name, so `set.unmapped` is empty by
    // construction here; that refusal is pinned by
    // `validate_split_set_refuses_an_extra_unknown_tensor_by_name`, not by an assert here.
    // The dense forward still does not run qwen4exp; it no longer blames MTP for that.
    let dense = match crate::gguf::QuantizedGGUFTransformer::from_gguf(&model, &[]) {
        Ok(_) => panic!("the dense forward does not run qwen4exp"),
        Err(e) => e.to_string(),
    };
    assert!(
        dense.contains("dense GGUF forward does not run it"),
        "{dense}"
    );
    assert!(!dense.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{dense}");
    // The refusal still names every op the dense forward lacks (PR #7356 round 4, F3).
    assert!(!apr_format::qwen4_exp::UNSUPPORTED_OP_NAMES.is_empty());
    for op in apr_format::qwen4_exp::UNSUPPORTED_OP_NAMES {
        assert!(dense.contains(op), "{op} missing: {dense}");
    }
}

#[test]
fn r419_planted_mtp_defects_are_refused_by_name() {
    type Plant = fn(&mut Fixture);
    let cases: [(&str, Plant, &[&str]); 11] = [
        (
            "unknown suffix",
            |f| f.t("blk.4.nextn.mystery.weight", &[E], F32),
            &["blk.4.nextn.mystery.weight", "unknown suffix"],
        ),
        (
            "allowlisted name used as a prefix",
            |f| f.t("blk.4.nextn.enorm.weight.extra", &[E], F32),
            &["blk.4.nextn.enorm.weight.extra", "unknown suffix"],
        ),
        (
            "bad shape",
            |f| f.reshape("blk.4.nextn.eh_proj.weight", &[E, E]),
            &["blk.4.nextn.eh_proj.weight", "LAYOUT-001"],
        ),
        (
            "bad dtype on the 1-D norm",
            |f| f.retype("blk.4.nextn.enorm.weight", Q2_K),
            &["blk.4.nextn.enorm.weight", "the contract wants F32"],
        ),
        (
            "dtype with no byte layout",
            |f| f.retype("blk.4.nextn.hc_head_up.weight", 9999),
            &["blk.4.nextn.hc_head_up.weight", "unusable dtype"],
        ),
        (
            "N is a trunk layer",
            |f| f.t("blk.0.nextn.enorm.weight", &[E], F32),
            &["blk.0.nextn.enorm.weight", "layer 0 is not an MTP layer"],
        ),
        (
            "N is past block_count",
            |f| f.t("blk.9.nextn.enorm.weight", &[E], F32),
            &["blk.9.nextn.enorm.weight", "layer 9 is not an MTP layer"],
        ),
        (
            "N is not a number",
            |f| f.t("blk.x4.nextn.enorm.weight", &[E], F32),
            &["blk.x4.nextn.enorm.weight", "decimal layer index"],
        ),
        (
            "N has a sign",
            |f| f.t("blk.+4.nextn.enorm.weight", &[E], F32),
            &["blk.+4.nextn.enorm.weight", "decimal layer index"],
        ),
        (
            "N has a leading zero",
            |f| f.t("blk.04.nextn.enorm.weight", &[E], F32),
            &["blk.04.nextn.enorm.weight", "decimal layer index"],
        ),
        (
            "N is empty",
            |f| f.t("blk..nextn.enorm.weight", &[E], F32),
            &["blk..nextn.enorm.weight", "decimal layer index"],
        ),
    ];
    for (label, plant, want) in cases {
        let mut f = fixture();
        plant(&mut f);
        let load = err_text(load_qwen4exp_gguf(&f.model()));
        let plan = err_text(plan_qwen4exp_load(&f.model(), ROOMY));
        let (a, b) = split_of(f);
        let split = err_text(validate_split_set(&[a.model(), b.model()]));
        for msg in [load, plan, split] {
            for w in want {
                assert!(msg.contains(w), "{label}: {w} missing from: {msg}");
            }
        }
    }
    // Out-of-bounds offset on a skipped tensor.
    let mut model = fixture().model();
    set_offset(&mut model, "blk.4.nextn.hc_head_down.weight", ROOMY);
    let msg = err_text(plan_qwen4exp_load(&model, ROOMY));
    assert!(msg.contains("blk.4.nextn.hc_head_down.weight"), "{msg}");
    assert!(msg.contains("out of bounds"), "{msg}");
    // Turning MTP on is the one refusal left, with or without MTP tensors in the file.
    let plan = plan_qwen4exp_load(&fixture().model(), ROOMY).expect("the file plans");
    let msg = err_text(plan.enable_mtp());
    assert!(msg.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{msg}");
    for name in BLK4_NEXTN {
        assert!(msg.contains(name), "{name} missing: {msg}");
    }
    let trunk = plan_qwen4exp_load(&fixture_without_mtp().model(), ROOMY).expect("trunk plans");
    let msg = err_text(trunk.enable_mtp());
    assert!(msg.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{msg}");
    assert!(msg.contains("carries no MTP tensors"), "{msg}");
}

#[test]
fn r419_loaded_plus_skipped_mtp_equals_tensor_count_and_no_nextn_weight_is_in_runtime_state() {
    let f = fixture();
    let model = f.model();
    let single = plan_qwen4exp_load(&model, ROOMY).expect("the single file plans");
    let (a, b) = split_of(fixture());
    let split = plan_qwen4exp_split_load(&[a.model(), b.model()], &[ROOMY, ROOMY])
        .expect("the split set plans");
    let mtp_layer: Vec<&str> = f
        .tensors
        .iter()
        .map(|t| t.0.as_str())
        .filter(|n| n.starts_with("blk.4."))
        .collect();
    // The MTP layer holds trunk-style tensors too (attention, MoE, hyper-connections), not
    // only the six nextn names; each maps to `Mtp` and each must be skipped.
    let trunk_style: Vec<&str> = mtp_layer
        .iter()
        .copied()
        .filter(|n| !n.contains("nextn"))
        .collect();
    assert!(
        trunk_style.contains(&"blk.4.ffn_gate_inp.weight"),
        "{trunk_style:?}"
    );
    assert_eq!(mtp_layer.len(), trunk_style.len() + BLK4_NEXTN.len());
    for name in &mtp_layer {
        assert_eq!(
            map_gguf_tensor(name, &single.meta),
            Some(TensorFamily::Mtp),
            "{name}"
        );
    }
    for plan in [&single, &split] {
        for name in &trunk_style {
            assert!(
                plan.skipped_mtp.iter().any(|t| t.name == *name),
                "{name} was not skipped"
            );
        }
        assert_eq!(plan.tensor_count, f.tensors.len());
        assert_eq!(plan.tensor_count as u64, model.header.tensor_count);
        assert_eq!(
            plan.loaded.len() + plan.skipped_mtp.len(),
            plan.tensor_count
        );
        let mut skipped: Vec<&str> = plan.skipped_mtp.iter().map(|t| t.name.as_str()).collect();
        let mut want = mtp_layer.clone();
        skipped.sort_unstable();
        want.sort_unstable();
        assert_eq!(skipped, want);
        for name in BLK4_NEXTN {
            assert!(skipped.contains(&name), "{name} was not skipped");
        }
        // Runtime state is built from `loaded` only: zero nextn weights, zero MTP-layer weights.
        let runtime: Vec<&str> = plan.loaded.iter().map(|t| t.name.as_str()).collect();
        assert!(!runtime.is_empty());
        assert_eq!(runtime.iter().filter(|n| n.contains("nextn")).count(), 0);
        assert_eq!(
            runtime.iter().filter(|n| n.starts_with("blk.4.")).count(),
            0
        );
        assert!(runtime.contains(&"token_embd.weight"));
        assert!(runtime.contains(&"blk.3.attn_q.weight"));
    }
    // A header that declares more tensors than it lists does not balance.
    let mut short = f.model();
    short.header.tensor_count += 1;
    let msg = err_text(plan_qwen4exp_load(&short, ROOMY));
    assert!(msg.contains("the headers declare"), "{msg}");
    // An unmapped name is refused by the single-file plan and the split plan alike, by
    // name: a trunk-layer extra, an MTP-layer extra, and a nextn near-miss without the dot.
    for extra in [
        "blk.0.mystery_proj.weight",
        "blk.4.mystery_proj.weight",
        "blk.4.nextn_junk.weight",
        "blk.4.nextnx",
    ] {
        let mut g = fixture();
        g.t(extra, &[E], F32);
        let load = err_text(load_qwen4exp_gguf(&g.model()));
        assert!(
            load.contains(extra) && load.contains("unmapped or extra"),
            "{extra}: {load}"
        );
        let one = err_text(plan_qwen4exp_load(&g.model(), ROOMY));
        let (a, b) = split_of(g);
        let two = err_text(plan_qwen4exp_split_load(
            &[a.model(), b.model()],
            &[ROOMY, ROOMY],
        ));
        for msg in [one, two] {
            assert!(msg.contains(extra), "{extra} not named: {msg}");
            assert!(msg.contains("unmapped or extra"), "{extra}: {msg}");
        }
    }
    // No MTP layer: nothing is skipped.
    let trunk = fixture_without_mtp();
    let plan = plan_qwen4exp_load(&trunk.model(), ROOMY).expect("trunk plans");
    assert_eq!(
        (plan.loaded.len(), plan.skipped_mtp.len()),
        (trunk.tensors.len(), 0)
    );
}

#[test]
fn r419_skipped_mtp_tensors_are_still_bounds_alignment_and_shard_ownership_checked() {
    let name = "blk.4.nextn.hc_head_up.weight";
    let far: u64 = 1 << 20;
    // Bounds: the exact end fits, one byte short does not.
    let mut model = fixture().model();
    set_offset(&mut model, name, far);
    let plan = plan_qwen4exp_load(&model, ROOMY).expect("a far, aligned offset plans");
    let placed = plan
        .skipped_mtp
        .iter()
        .find(|t| t.name == name)
        .expect("the tensor is skipped");
    assert_eq!(placed.offset, model.tensor_data_start as u64 + far);
    assert!(placed.bytes > 0);
    let end = placed.offset + placed.bytes;
    plan_qwen4exp_load(&model, end).expect("the exact end is in bounds");
    let msg = err_text(plan_qwen4exp_load(&model, end - 1));
    assert!(msg.contains(name) && msg.contains("out of bounds"), "{msg}");
    // An offset whose end overflows u64 is refused, not wrapped.
    set_offset(&mut model, name, u64::MAX - 31);
    let msg = err_text(plan_qwen4exp_load(&model, ROOMY));
    assert!(msg.contains(name) && msg.contains("out of bounds"), "{msg}");
    // Alignment.
    set_offset(&mut model, name, far + 1);
    let msg = err_text(plan_qwen4exp_load(&model, ROOMY));
    assert!(
        msg.contains(name) && msg.contains("not aligned to 32"),
        "{msg}"
    );
    // general.alignment: a readable value is used, an unreadable one is refused, not
    // replaced by the default 32.
    set_offset(&mut model, name, far + 16);
    let msg = err_text(plan_qwen4exp_load(&model, ROOMY));
    assert!(msg.contains("not aligned to 32"), "{msg}");
    model
        .metadata
        .insert("general.alignment".to_string(), GGUFValue::UInt32(64));
    let msg = err_text(plan_qwen4exp_load(&model, ROOMY));
    assert!(msg.contains("not aligned to 64"), "{msg}");
    model.metadata.insert(
        "general.alignment".to_string(),
        GGUFValue::String("32".to_string()),
    );
    let msg = err_text(plan_qwen4exp_load(&model, ROOMY));
    assert!(
        msg.contains("general.alignment is present but is not an unsigned integer"),
        "{msg}"
    );
    model.metadata.remove("general.alignment");
    set_offset(&mut model, name, far);
    plan_qwen4exp_load(&model, ROOMY).expect("absent key: the default 32 applies");
    // Shard ownership: a skipped tensor is placed in the shard that holds it, whatever
    // order the shards are given in, and is bounds-checked against THAT shard's length.
    let (a, b) = split_with_nextn_in_last_shard();
    let (m0, m1) = (a.model(), b.model());
    for (shards, lens) in [
        (vec![m0.clone(), m1.clone()], [ROOMY, ROOMY]),
        (vec![m1.clone(), m0.clone()], [ROOMY, ROOMY]),
    ] {
        let plan = plan_qwen4exp_split_load(&shards, &lens).expect("the set plans");
        for t in &plan.skipped_mtp {
            let want = usize::from(t.name.contains("nextn."));
            assert_eq!(t.shard, want, "{}", t.name);
        }
        assert_eq!(
            plan.skipped_mtp.iter().filter(|t| t.shard == 1).count(),
            BLK4_NEXTN.len()
        );
    }
    let msg = err_text(plan_qwen4exp_split_load(
        &[m0.clone(), m1.clone()],
        &[ROOMY, m1.tensor_data_start as u64],
    ));
    assert!(
        msg.contains("out of bounds") && msg.contains("shard 1"),
        "{msg}"
    );
    // Lengths pair with the shards by INPUT position: reversed input, unequal lengths. The
    // shard index in the message is the `split.no` order that `plan_qwen4exp_split_load`
    // sorts into, not the input position: m1 is shard 1 here whatever the input order.
    let short1 = m1.tensor_data_start as u64;
    let msg = err_text(plan_qwen4exp_split_load(
        &[m1.clone(), m0.clone()],
        &[short1, ROOMY],
    ));
    assert!(
        msg.contains("out of bounds") && msg.contains("shard 1"),
        "{msg}"
    );
    let msg = err_text(plan_qwen4exp_split_load(
        &[m1.clone(), m0.clone()],
        &[ROOMY, m0.tensor_data_start as u64],
    ));
    assert!(
        msg.contains("out of bounds") && msg.contains("shard 0"),
        "{msg}"
    );
    let msg = err_text(plan_qwen4exp_split_load(&[m0, m1], &[ROOMY]));
    assert!(
        msg.contains("2 shards were given with 1 file lengths"),
        "{msg}"
    );
    // A skipped tensor two shards both claim is refused by name.
    let (a, mut b) = split_of(fixture());
    b.t(name, &[HC_LR, HC * E], F32);
    let total = (a.tensors.len() + b.tensors.len()) as i32;
    let (mut a, mut b) = (a, b);
    split_kvs(&mut a, 0, 2, total);
    split_kvs(&mut b, 1, 2, total);
    let msg = err_text(plan_qwen4exp_split_load(
        &[a.model(), b.model()],
        &[ROOMY, ROOMY],
    ));
    assert!(
        msg.contains(name) && msg.contains("appears in more than one shard"),
        "{msg}"
    );
}

/// `place_tensor` refuses a `general.alignment` that is not a power of two, before it tests
/// any offset against it. The GGUF parser refuses such a header first, so this sets the value
/// on the parsed model, the same way the r419 test does.
#[test]
fn gguf_qwen4exp_alignment_must_be_a_power_of_two() {
    let mut model = fixture().model();
    for bad in [0u32, 1, 2, 4, 48] {
        model
            .metadata
            .insert("general.alignment".to_string(), GGUFValue::UInt32(bad));
        let msg = err_text(plan_qwen4exp_load(&model, ROOMY));
        assert!(
            msg.contains(&format!("general.alignment {bad} is not a power of two")),
            "{msg}"
        );
    }
    for signed in [
        GGUFValue::Int8(-32),
        GGUFValue::Int16(64),
        GGUFValue::Int32(32),
        GGUFValue::Int64(64),
    ] {
        model
            .metadata
            .insert("general.alignment".to_string(), signed);
        let msg = err_text(plan_qwen4exp_load(&model, ROOMY));
        assert!(
            msg.contains("general.alignment is present but is not an unsigned integer"),
            "{msg}"
        );
    }
}

#[test]
fn qwen4_exp_mtp_f32_gguf_transformer_refuses_qwen4exp() {
    let model = fixture().model();
    let f32_err = |m: &GGUFModel| match crate::gguf::GGUFTransformer::from_gguf(m, &[]) {
        Ok(_) => panic!("the f32 GGUF path must not load qwen4exp"),
        Err(e) => e.to_string(),
    };
    let msg = f32_err(&model);
    assert!(msg.contains("dense GGUF forward does not run it"), "{msg}");
    assert!(!msg.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{msg}");
    let msg = f32_err(&fixture_without_mtp().model());
    assert!(msg.contains("dense GGUF forward does not run it"), "{msg}");
}

#[test]
fn gguf_qwen4exp_mtp_dir_refusal_carries_the_stable_id() {
    let f = fixture();
    let msg = err_text(refuse_non_text_file(
        std::path::Path::new("Qwen3.8-Flash-Next-GGUF/MTP/model.gguf"),
        &f.model(),
    ));
    assert!(msg.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{msg}");
}

#[test]
fn gguf_qwen4exp_layer_multipliers_must_be_positive_integers() {
    for bad in [
        Kv::F32s(vec![1.0, 0.5, 0.25]),
        Kv::Bools(vec![true, true, true]),
        Kv::U64s(vec![3, 0, 7]),
    ] {
        let mut f = fixture();
        f.kv("qwen4exp.ple.layer_multipliers", bad);
        let msg = err_text(Qwen4ExpGgufMeta::from_model(&f.model()));
        assert!(msg.contains("ple.layer_multipliers"), "{msg}");
    }
}

#[test]
fn gguf_qwen4exp_zero_row_token_embd_is_refused() {
    let mut f = fixture();
    f.reshape("token_embd.weight", &[E, 0]);
    f.reshape("output.weight", &[E, 0]);
    let msg = err_text(Qwen4ExpGgufMeta::from_model(&f.model()));
    assert!(msg.contains("token_embd.weight"), "{msg}");
}

#[test]
fn gguf_qwen4exp_split_set_without_ple_needs_no_engram() {
    let mut full = fixture_without_mtp();
    full.kvs.retain(|(k, _)| !k.starts_with("qwen4exp.ple."));
    full.tensors
        .retain(|t| !t.0.contains("ple_") && !t.0.starts_with("per_layer_"));
    let single = full.model();
    let m = Qwen4ExpGgufMeta::from_model(&single).expect("PLE-free metadata reads");
    check_shapes(&single, &m).expect("PLE-free single file passes");
    // split_of moves only the engram to shard 1; with no PLE, move one trunk tensor there.
    let (mut a, mut b) = split_of(full);
    a.tensors.retain(|t| t.0 != "blk.0.ffn_down_shexp.weight");
    b.t("blk.0.ffn_down_shexp.weight", &[FF_SH, E], Q2_K);
    let total = (a.tensors.len() + b.tensors.len()) as i32;
    split_kvs(&mut a, 0, 2, total);
    split_kvs(&mut b, 1, 2, total);
    let set = validate_split_set(&[a.model(), b.model()]).expect("PLE-free split set validates");
    assert_eq!((set.engram_shard, set.engram.is_none()), (None, true));
}

// ---------------------------------------------------------------------------
// Crafted headers: every refusal is an error, never a panic or an abort
// (PR #7356 round 3, lane 1 F1)
// ---------------------------------------------------------------------------

/// Run the header entry points on `f`; `Err` if any of them panicked.
fn header_entries_do_not_panic(f: &Fixture) -> std::result::Result<(), String> {
    let bytes = f.bytes();
    let names: Vec<String> = f.tensors.iter().map(|t| t.0.clone()).collect();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // A header the parser refuses is a refusal too.
        let Ok(model) = GGUFModel::from_bytes(&bytes) else {
            return;
        };
        let _ = Qwen4ExpGgufMeta::from_model(&model);
        let _ = load_qwen4exp_gguf(&model);
        let _ = dense_loader_refusal(&model);
        if let Ok(meta) = Qwen4ExpGgufMeta::from_model(&model) {
            let _ = check_shapes(&model, &meta);
            let _ = unmapped_tensors(&model, &meta);
            let _ = mtp_tensors(&model, &meta);
        }
    }))
    .map_err(|p| {
        let what = p
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default();
        format!("panicked on tensors {}: {what}", names.len())
    })
}

#[test]
fn gguf_qwen4exp_huge_block_count_is_refused_not_allocated() {
    // The receipt's repro: block_count 1 << 50 with nextn 0.
    let mut f = fixture();
    f.kv("qwen4exp.block_count", Kv::U64(1 << 50));
    f.kv("qwen4exp.nextn_predict_layers", Kv::U32(0));
    let msg = err_text(Qwen4ExpGgufMeta::from_model(&f.model()));
    assert!(msg.contains("qwen4exp.block_count"), "{msg}");
    assert!(msg.contains("above the 1048576 bound"), "{msg}");
}

#[test]
fn gguf_qwen4exp_overflowing_ple_heads_is_refused_not_wrapped() {
    // The receipt's repro: heads_per_ngram 1 << 63 with ngram_size 3.
    let mut f = fixture();
    f.kv("qwen4exp.ple.heads_per_ngram", Kv::U64(1 << 63));
    let msg = err_text(Qwen4ExpGgufMeta::from_model(&f.model()));
    assert!(msg.contains("qwen4exp.ple.heads_per_ngram"), "{msg}");
}

/// `from_model`'s outcome as text: `ok`, or the error message.
fn meta_outcome(f: &Fixture) -> String {
    match Qwen4ExpGgufMeta::from_model(&f.model()) {
        Ok(_) => "ok".to_string(),
        Err(e) => e.to_string(),
    }
}

/// PR #7356 round 4, lane 1 F1: the bound is inclusive on keys the loader reads. Exactly
/// `MAX_HEADER_VALUE` may fail a later shape check, but never the bound; one past it is
/// refused by the bound.
#[test]
fn gguf_qwen4exp_header_bound_admits_the_largest_value() {
    let bound = format!("above the {MAX_HEADER_VALUE} bound");
    for key in ["qwen4exp.embedding_length", "qwen4exp.block_count"] {
        let mut f = fixture();
        f.kv(key, Kv::U64(MAX_HEADER_VALUE));
        let at = meta_outcome(&f);
        assert!(!at.contains(&bound), "{key} at the bound: {at}");
        f.kv(key, Kv::U64(MAX_HEADER_VALUE + 1));
        let past = meta_outcome(&f);
        assert!(
            past.contains(&bound) && past.contains(key),
            "{key} past the bound: {past}"
        );
    }
    let ff = "qwen4exp.expert_feed_forward_length";
    let mut f = fixture();
    f.kv(ff, Kv::U64(MAX_HEADER_VALUE));
    let at = meta_outcome(&f);
    assert!(
        !at.contains("must be one non-zero value"),
        "{ff} at the bound: {at}"
    );
    f.kv(ff, Kv::U64(MAX_HEADER_VALUE + 1));
    assert!(
        meta_outcome(&f).contains("must be one non-zero value"),
        "{ff} past the bound"
    );
    // An exempt key may exceed it.
    let mut f = fixture();
    f.kv("qwen4exp.ple.eos_token_id", Kv::U64(u64::MAX));
    meta_of(&f);
}

/// Header values that probe every bound: zero, one, the bound and one past it, and the
/// 32/64-bit edges.
const FUZZ_EXTREMES: [u64; 9] = [
    0,
    1,
    2,
    MAX_HEADER_VALUE,
    MAX_HEADER_VALUE + 1,
    u32::MAX as u64,
    1 << 50,
    1 << 63,
    u64::MAX,
];

/// The fixture's integer metadata keys.
fn fuzz_int_keys() -> Vec<String> {
    fixture()
        .kvs
        .iter()
        .filter(|(_, v)| matches!(v, Kv::U32(_) | Kv::U16(_) | Kv::I32(_) | Kv::U64(_)))
        .map(|(k, _)| k.clone())
        .collect()
}

/// Every integer key set to every extreme, one at a time.
fn fuzz_each_key(keys: &[String]) -> Vec<String> {
    let mut failures = Vec::new();
    for key in keys {
        for &x in &FUZZ_EXTREMES {
            let mut f = fixture();
            f.kv(key, Kv::U64(x));
            if let Err(e) = header_entries_do_not_panic(&f) {
                failures.push(format!("{key}={x}: {e}"));
            }
        }
    }
    failures
}

/// Every tensor's dims set to an extreme, one tensor at a time.
fn fuzz_each_tensor() -> Vec<String> {
    let mut failures = Vec::new();
    let n = fixture().tensors.len();
    for i in 0..n {
        for &x in &[0, u32::MAX as u64, 1 << 40, u64::MAX] {
            let mut f = fixture();
            f.tensors[i].1 = f.tensors[i].1.iter().map(|_| x).collect();
            if let Err(e) = header_entries_do_not_panic(&f) {
                failures.push(format!("{} dims={x}: {e}", f.tensors[i].0));
            }
        }
    }
    failures
}

/// xorshift64*: a deterministic stream with no dependency.
fn xorshift(seed: &mut u64) -> u64 {
    *seed ^= *seed >> 12;
    *seed ^= *seed << 25;
    *seed ^= *seed >> 27;
    seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// One seeded value: an extreme, a value near the bound, or any u64.
fn fuzz_value(seed: &mut u64) -> u64 {
    match xorshift(seed) % 3 {
        0 => FUZZ_EXTREMES[(xorshift(seed) % FUZZ_EXTREMES.len() as u64) as usize],
        1 => xorshift(seed) % (MAX_HEADER_VALUE + 2),
        _ => xorshift(seed),
    }
}

/// `rounds` seeded cases, each mutating one to four keys at once.
fn fuzz_random(keys: &[String], rounds: usize) -> Vec<String> {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut failures = Vec::new();
    for round in 0..rounds {
        let mut f = fixture();
        for _ in 0..=(xorshift(&mut seed) % 4) {
            let key = &keys[(xorshift(&mut seed) % keys.len() as u64) as usize];
            f.kv(key, Kv::U64(fuzz_value(&mut seed)));
        }
        if let Err(e) = header_entries_do_not_panic(&f) {
            failures.push(format!("round {round}: {e}"));
        }
    }
    failures
}

#[test]
fn gguf_qwen4exp_fuzzed_headers_never_panic() {
    // Fuzz-style: every integer key of the fixture, and every tensor's dims, set to each
    // extreme value; then 400 seeded random multi-key mutations. Each case must return
    // (Ok or Err) from every header entry point without a panic, an overflow or an abort.
    let keys = fuzz_int_keys();
    assert!(keys.len() > 20, "the fuzz covers the fixture's keys");
    let mut failures = fuzz_each_key(&keys);
    failures.extend(fuzz_each_tensor());
    failures.extend(fuzz_random(&keys, 400));
    assert!(
        failures.is_empty(),
        "{} panics: {:?}",
        failures.len(),
        &failures[..failures.len().min(8)]
    );
}

// ---------------------------------------------------------------------------
// QWEN4-001 (#8079): canonical Qwen4-35B-A3B profile and the 32K release gate
// ---------------------------------------------------------------------------

use crate::qwen4_exp::{Qwen4Variant, CONFIG_MISMATCH_ID, CTX_REFUSAL_ID, MAX_CONTEXT};

/// A header-only Qwen4-35B-A3B GGUF: QWEN4-001 rev 4 §2 values, verified against real
/// `unsloth/Qwen4-35B-A3B-GGUF` shards (#8080 oracle): 40 trunk layers + 1 MTP, 2048d,
/// 256 experts top-8, 0-based GGUF `qwen4exp.ple.layers = [1]` (from 1-based HF
/// `ple_layer_ids = [2]`), trained context 1_048_576. Only `token_embd.weight` is listed:
/// the profile gate reads the header only.
fn a3b_fixture() -> Fixture {
    let mut f = Fixture {
        kvs: hparams(),
        tensors: Vec::new(),
    };
    for (k, v) in a3b_overrides(41, 2048, 256, 8, 512, 32, 256) {
        f.kv(&format!("qwen4exp.{k}"), Kv::U32(v));
    }
    f.kv("qwen4exp.context_length", Kv::U32(1_048_576));
    f.kv("qwen4exp.ple.layers", Kv::U32s(vec![1]));
    f.t("token_embd.weight", &[2048, 248_320], Q2_K);
    f
}

/// The profile keys that differ between the two known variants, plus the shared ones.
fn a3b_overrides(
    blocks: u32,
    embd: u32,
    experts: u32,
    used: u32,
    ff: u32,
    v_heads: u32,
    low_rank: u32,
) -> Vec<(&'static str, u32)> {
    vec![
        ("block_count", blocks),
        ("nextn_predict_layers", 1),
        ("embedding_length", embd),
        ("attention.head_count", embd / 128),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("expert_count", experts),
        ("expert_used_count", used),
        ("expert_feed_forward_length", ff),
        ("expert_shared_feed_forward_length", ff),
        ("ssm.conv_kernel", 4),
        ("ssm.inner_size", 128 * v_heads),
        ("ssm.state_size", 128),
        ("ssm.time_step_rank", v_heads),
        ("ssm.group_count", 16),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", low_rank),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("full_attention_interval", 4),
        ("ple.ngram_size", 3),
    ]
}

#[test]
fn gguf_qwen4_a3b_canonical_header_is_accepted() {
    let f = a3b_fixture();
    let model = f.model();
    for ctx in [1, 4096, MAX_CONTEXT as u64] {
        let meta = verify_qwen4_a3b_gguf(&model, ctx).expect("canonical A3B passes");
        assert_eq!(meta.n_layer, 40);
        assert_eq!(meta.n_vocab, 248_320);
        assert_eq!(meta.n_expert_used, 8);
        assert_eq!(meta.indexer_top_k, 2048);
        assert_eq!(meta.ple_ngram_size, 3);
        assert_eq!(meta.ple_layers, vec![1]);
        assert_eq!(meta.context_length, Some(1_048_576));
    }
    let meta = meta_of(&f);
    assert_eq!(meta.profile_mismatches(Qwen4Variant::A3b35b), Vec::new());
    assert_eq!(meta.variant(), Some(Qwen4Variant::A3b35b));
    assert!(meta.check_canonical_a3b().is_ok());
    assert!(meta.is_recurrent(2) && !meta.is_recurrent(3) && !meta.is_recurrent(40));
}

#[test]
fn gguf_qwen4_a3b_over_32k_context_is_refused_by_name() {
    let model = a3b_fixture().model();
    for bad in [0, MAX_CONTEXT as u64 + 1, 65_536, 262_144, u64::MAX] {
        let msg = err_text(verify_qwen4_a3b_gguf(&model, bad));
        assert!(msg.contains(CTX_REFUSAL_ID), "{bad}: {msg}");
        assert!(msg.contains("refusal, not a fallback"), "{bad}: {msg}");
        let msg = err_text(meta_of(&a3b_fixture()).check_release_context(bad));
        assert!(msg.contains(CTX_REFUSAL_ID), "{bad}: {msg}");
    }
}

#[test]
fn gguf_qwen4_a3b_context_gate_runs_before_the_header_is_read() {
    // A non-qwen4exp header at 64K: the context refusal fires first, not the arch one.
    let mut f = a3b_fixture();
    f.kv("general.architecture", Kv::Str("qwen35"));
    let msg = err_text(verify_qwen4_a3b_gguf(&f.model(), 65_536));
    assert!(msg.contains(CTX_REFUSAL_ID), "{msg}");
    assert!(!msg.contains("general.architecture"), "{msg}");
    // Within 32K the same file is refused by architecture.
    let msg = err_text(verify_qwen4_a3b_gguf(&f.model(), 4096));
    assert!(msg.contains("general.architecture"), "{msg}");
}

#[test]
fn gguf_qwen4_a3b_context_above_trained_or_missing_is_refused() {
    let mut f = a3b_fixture();
    f.kv("qwen4exp.context_length", Kv::U32(16_384));
    let model = f.model();
    assert!(verify_qwen4_a3b_gguf(&model, 16_384).is_ok());
    let msg = err_text(verify_qwen4_a3b_gguf(&model, 16_385));
    assert!(msg.contains(CTX_REFUSAL_ID), "{msg}");
    assert!(msg.contains("trained context 16384"), "{msg}");

    f.drop_kv("qwen4exp.context_length");
    let msg = err_text(verify_qwen4_a3b_gguf(&f.model(), 4096));
    assert!(msg.contains(CTX_REFUSAL_ID), "{msg}");
    assert!(msg.contains("qwen4exp.context_length is missing"), "{msg}");
}

#[test]
fn gguf_qwen4_non_canonical_header_is_refused_naming_each_key() {
    // One key at a time, each mutation names exactly its profile key.
    let cases: [(&str, Kv, &str); 6] = [
        ("expert_used_count", Kv::U32(10), "num_experts_per_tok"),
        ("ssm.time_step_rank", Kv::U32(48), "linear_num_value_heads"),
        ("attention.indexer.top_k", Kv::U32(1024), "indexer_budget"),
        ("hyper_connection.low_rank", Kv::U32(320), "hc_lowrank"),
        ("ple.layers", Kv::U32s(vec![2]), "ple_layer_ids"),
        // Use 3 rather than 2: with 0-based `ple.layers = [1]`, interval=2 turns
        // layer 1 into full-attention and trips the PLE-must-be-linear guard in
        // `from_model` before reaching `profile_mismatches`.
        (
            "full_attention_interval",
            Kv::U32(3),
            "full_attention_interval",
        ),
    ];
    for (k, v, key) in cases {
        let mut f = a3b_fixture();
        f.kv(&format!("qwen4exp.{k}"), v);
        let meta = meta_of(&f);
        let m = meta.profile_mismatches(Qwen4Variant::A3b35b);
        assert_eq!(m.len(), 1, "{k}: {m:?}");
        assert_eq!(m[0].key, key, "{k}");
        if key == "ple_layer_ids" {
            assert!(
                m[0].expected.contains("0-based GGUF qwen4exp.ple.layers")
                    && m[0].expected.contains("HF ple_layer_ids=[2]"),
                "expected message should clarify both conventions: {}",
                m[0].expected
            );
        }
        assert_eq!(meta.variant(), None, "{k}");
        let msg = err_text(verify_qwen4_a3b_gguf(&f.model(), 4096));
        assert!(msg.contains(CONFIG_MISMATCH_ID), "{k}: {msg}");
        assert!(msg.contains(key), "{k}: {msg}");
    }
    // The tiny loader fixture is a qwen4exp file but not the 35B-A3B.
    let msg = err_text(meta_of(&fixture()).check_canonical_a3b());
    assert!(msg.contains(CONFIG_MISMATCH_ID), "{msg}");
    assert!(msg.contains("Qwen4-35B-A3B"), "{msg}");
    assert!(msg.contains("hidden_size expected 2048 found 8"), "{msg}");
}

#[test]
fn gguf_qwen4_preview_header_classifies_as_preview_not_a3b() {
    let mut f = a3b_fixture();
    for (k, v) in a3b_overrides(49, 3072, 512, 10, 640, 48, 320) {
        f.kv(&format!("qwen4exp.{k}"), Kv::U32(v));
    }
    // The preview is 2560d with 24 heads; a3b_overrides derives heads from embd / 128.
    f.kv("qwen4exp.embedding_length", Kv::U32(2560));
    f.kv("qwen4exp.attention.head_count", Kv::U32(24));
    f.reshape("token_embd.weight", &[2560, 248_320]);
    let meta = meta_of(&f);
    assert_eq!(meta.variant(), Some(Qwen4Variant::FlashNextPreview));
    let msg = err_text(verify_qwen4_a3b_gguf(&f.model(), 4096));
    assert!(msg.contains(CONFIG_MISMATCH_ID), "{msg}");
    assert!(
        msg.contains("num_hidden_layers expected 40 found 48"),
        "{msg}"
    );
    assert!(msg.contains("num_experts expected 256 found 512"), "{msg}");
    assert!(!msg.contains("full_attention_interval"), "{msg}");
}

// ---------------------------------------------------------------------------
// QWEN4-001 (#8079): header + tensor-table dry run with structured diagnostics
// ---------------------------------------------------------------------------

fn dry(f: &Fixture) -> Qwen4ExpDryRun {
    dry_run_qwen4exp_gguf(&f.model()).expect("dry run reads the header")
}

fn kinds_of(r: &Qwen4ExpDryRun) -> Vec<(String, TensorIssue)> {
    r.diagnostics
        .iter()
        .map(|d| (d.tensor.clone(), d.kind))
        .collect()
}

#[test]
fn qwen4_dry_run_trunk_only_header_is_clean_without_tensor_data() {
    // The dry run takes the parsed header and tensor table only, never the file bytes; the
    // fixture carries no tensor bytes at all.
    let f = fixture_without_mtp();
    let r = dry(&f);
    assert!(r.is_clean(), "{:?}", r.diagnostics);
    assert_eq!(r.tensors_checked, f.tensors.len());
    assert_eq!(
        r.family_counts.values().sum::<usize>(),
        f.tensors.len(),
        "every tensor of a clean trunk maps to a family"
    );
    let meta = load_qwen4exp_gguf(&f.model()).expect("load contract passes");
    assert_eq!(r.clone().into_result().expect("clean run"), meta);
}

#[test]
fn qwen4_dry_run_layer_plan_names_gdn_full_ple_and_mtp_blocks() {
    let plan = dry(&fixture()).layers;
    let got: Vec<(u64, Qwen4LayerKind, bool)> =
        plan.iter().map(|l| (l.layer, l.kind, l.ple)).collect();
    assert_eq!(
        got,
        vec![
            (0, Qwen4LayerKind::GatedDeltaNet, false),
            (1, Qwen4LayerKind::GatedDeltaNet, true),
            (2, Qwen4LayerKind::GatedDeltaNet, false),
            (3, Qwen4LayerKind::FullAttention, false),
            (4, Qwen4LayerKind::Mtp, false),
        ]
    );
    let r = dry(&fixture());
    assert_eq!(r.layers_of(Qwen4LayerKind::GatedDeltaNet), 3);
    assert_eq!(r.layers_of(Qwen4LayerKind::FullAttention), 1);
    assert_eq!(r.layers_of(Qwen4LayerKind::Mtp), 1);
}

#[test]
fn qwen4_dry_run_family_counts_cover_every_family_of_the_trunk() {
    let c = dry(&fixture_without_mtp()).family_counts;
    assert_eq!(c.get(&TensorFamily::Embedding), Some(&2));
    assert_eq!(c.get(&TensorFamily::NgramEmbedding), Some(&2));
    assert_eq!(c.get(&TensorFamily::PerLayerEmbedding), Some(&6));
    assert_eq!(c.get(&TensorFamily::Indexer), Some(&4));
    // Layer 3, unmerged q/k/v: q, k, v, output, q_norm, k_norm.
    assert_eq!(c.get(&TensorFamily::FullAttention), Some(&6));
    // 4 blocks x (router, down, shared gate-inp/gate/up/down) + gate_up (even) or gate+up (odd).
    assert_eq!(c.get(&TensorFamily::Moe), Some(&(4 * 6 + 1 + 2 + 1 + 2)));
    assert_eq!(c.get(&TensorFamily::Mtp), None);
    assert_eq!(c.get(&TensorFamily::Vision), None);
}

#[test]
fn qwen4_dry_run_collects_every_finding_across_layer_kinds() {
    // One required tensor gone from each layer family: a fail-fast check names only the
    // first, the dry run names all six, in contract order.
    let gone = [
        "blk.0.hc_attn_up.weight",     // HC
        "blk.1.attn_gate.weight",      // GDN (unmerged half)
        "blk.1.ple_conv1d.weight",     // PLE
        "blk.2.ffn_gate_inp.weight",   // MoE
        "blk.3.attn_k_norm.weight",    // full attention
        "blk.3.indexer.k_proj.weight", // indexer
    ];
    let mut f = fixture_without_mtp();
    f.tensors.retain(|t| !gone.contains(&t.0.as_str()));
    let r = dry(&f);
    let want: Vec<(String, TensorIssue)> = gone
        .iter()
        .map(|n| ((*n).to_string(), TensorIssue::Missing))
        .collect();
    assert_eq!(kinds_of(&r), want);
    // One contract definition: the load refuses with exactly the first finding's text.
    let load = err_text(load_qwen4exp_gguf(&f.model()));
    assert_eq!(load, refuse(r.diagnostics[0].message.clone()).to_string());
    let all = err_text(r.into_result());
    assert!(all.contains("6 tensor-table finding(s)"), "{all}");
    for n in gone {
        assert!(all.contains(n), "{n} missing from: {all}");
    }
}

#[test]
fn qwen4_dry_run_shape_mismatch_reports_row_major_expected_and_found() {
    let mut f = fixture_without_mtp();
    // ggml [16, E] is the transpose of the contract's ggml [E, 16].
    f.reshape("blk.3.attn_q.weight", &[HEAD_DIM * HEADS * 2, E]);
    f.reshape("per_layer_token_embd.weight", &[PLE_DIM, 39]);
    let r = dry(&f);
    assert_eq!(
        kinds_of(&r),
        vec![
            (ENGRAM_TENSOR.to_string(), TensorIssue::ShapeMismatch),
            (
                "blk.3.attn_q.weight".to_string(),
                TensorIssue::ShapeMismatch
            ),
        ]
    );
    let q = &r.diagnostics[1];
    let q_out = (HEAD_DIM * HEADS * 2) as usize;
    assert_eq!(q.expected, Some(vec![q_out, E as usize]));
    assert_eq!(q.found, Some(vec![E as usize, q_out]));
    assert!(q.message.contains("LAYOUT-001"), "{}", q.message);
    let engram = &r.diagnostics[0];
    assert_eq!(engram.found, Some(vec![39, PLE_DIM as usize]));
    assert_eq!(
        engram.expected,
        Some(vec![PLE_ROWS as usize, PLE_DIM as usize])
    );
    assert!(engram.rows_are_minimum);
    assert!(!q.rows_are_minimum);
}

#[test]
fn qwen4_dry_run_checks_every_copy_of_a_duplicated_name() {
    // The bad copy comes first (router) and after a good one (engram, scale type). The router
    // is used because no header value is derived from it, unlike `token_embd.weight`.
    const ROUTER: &str = "blk.0.ffn_gate_inp.weight";
    let mut f = fixture_without_mtp();
    f.reshape(ROUTER, &[E, N_EXPERT + 1]);
    f.t(ROUTER, &[E, N_EXPERT], F32);
    f.t(ENGRAM_TENSOR, &[PLE_DIM, 39], F32);
    f.t("per_layer_token_embd.scale", &[1], Q2_K);
    let r = dry(&f);
    let of = |kind| -> Vec<&str> { r.of_kind(kind).map(|d| d.tensor.as_str()).collect() };
    assert_eq!(
        of(TensorIssue::Duplicate),
        vec![ROUTER, ENGRAM_TENSOR, "per_layer_token_embd.scale"]
    );
    // Walk order: globals before blocks.
    assert_eq!(
        of(TensorIssue::ShapeMismatch),
        vec![ENGRAM_TENSOR, ROUTER],
        "{:?}",
        r.diagnostics
    );
    assert_eq!(
        of(TensorIssue::WrongType),
        vec!["per_layer_token_embd.scale"]
    );
}

#[test]
fn qwen4_load_and_dry_run_agree_on_a_duplicated_name() {
    let mut f = fixture_without_mtp();
    f.t("token_embd.weight", &[E, V], Q2_K);
    let r = dry(&f);
    assert_eq!(
        kinds_of(&r),
        vec![("token_embd.weight".to_string(), TensorIssue::Duplicate)]
    );
    let load = err_text(load_qwen4exp_gguf(&f.model()));
    assert_eq!(load, refuse(r.diagnostics[0].message.clone()).to_string());
}

#[test]
fn qwen4_load_and_dry_run_both_refuse_an_unmapped_name() {
    let mut f = fixture_without_mtp();
    f.t("blk.9.ffn_gate_inp.weight", &[E, N_EXPERT], F32);
    let load = err_text(load_qwen4exp_gguf(&f.model()));
    assert!(
        load.contains("blk.9.ffn_gate_inp.weight") && load.contains("unmapped or extra"),
        "{load}"
    );
    let r = dry(&f);
    assert_eq!(
        kinds_of(&r),
        vec![(
            "blk.9.ffn_gate_inp.weight".to_string(),
            TensorIssue::Unmapped
        )]
    );
    assert!(r.into_result().is_err());
}

#[test]
fn qwen4_dry_run_keeps_the_mtp_refusal() {
    let f = fixture();
    let r = dry(&f);
    assert!(!r.is_clean());
    let mtp: Vec<&str> = r
        .of_kind(TensorIssue::Mtp)
        .map(|d| d.tensor.as_str())
        .collect();
    assert_eq!(mtp, mtp_tensors(&f.model(), &meta_of(&f)));
    assert!(mtp.contains(&"blk.4.nextn.eh_proj.weight"));
    assert!(mtp.iter().all(|n| n.starts_with("blk.4.")), "{mtp:?}");
    // The MTP block's own shape contract still passes: the only findings are MTP ones.
    assert_eq!(r.diagnostics.len(), mtp.len(), "{:?}", r.diagnostics);
    let msg = err_text(r.into_result());
    assert!(msg.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{msg}");
    // R419: the load no longer refuses MTP tensors; it validates and skips them.
    load_qwen4exp_gguf(&f.model()).expect("the load contract passes");
}

#[test]
fn qwen4_dry_run_stray_nextn_tensor_is_mtp_not_unmapped() {
    let mut f = fixture_without_mtp();
    f.t("blk.3.nextn.eh_proj.weight", &[2 * E, E], Q2_K);
    let r = dry(&f);
    assert_eq!(
        kinds_of(&r),
        vec![("blk.3.nextn.eh_proj.weight".to_string(), TensorIssue::Mtp)]
    );
}

#[test]
fn qwen4_dry_run_reports_unmapped_duplicate_and_wrong_type() {
    let mut f = fixture_without_mtp();
    f.t("blk.0.attn_q.weight", &[E, 16], Q2_K); // full-attention name on a GDN layer
    f.t("blk.9.ffn_gate_inp.weight", &[E, N_EXPERT], F32); // beyond block_count
    f.t("token_embd.weight", &[E, V], Q2_K); // second copy
    f.retype("per_layer_token_embd.scale", Q2_K);
    let r = dry(&f);
    assert_eq!(
        kinds_of(&r),
        vec![
            ("token_embd.weight".to_string(), TensorIssue::Duplicate),
            ("blk.0.attn_q.weight".to_string(), TensorIssue::Unmapped),
            (
                "blk.9.ffn_gate_inp.weight".to_string(),
                TensorIssue::Unmapped
            ),
            (
                "per_layer_token_embd.scale".to_string(),
                TensorIssue::WrongType
            ),
        ]
    );
    assert_eq!(r.of_kind(TensorIssue::Unmapped).count(), 2);
    assert_eq!(r.tensors_checked, f.tensors.len());
}

#[test]
fn qwen4_dry_run_missing_merged_and_unmerged_halves_are_named() {
    // Layer 0 uses the merged spellings; with the merged tensor gone, both halves are
    // required and both are reported.
    let mut f = fixture_without_mtp();
    f.tensors.retain(|t| t.0 != "blk.0.attn_qkv_gate.weight");
    let r = dry(&f);
    assert_eq!(
        kinds_of(&r),
        vec![
            ("blk.0.attn_qkv.weight".to_string(), TensorIssue::Missing),
            ("blk.0.attn_gate.weight".to_string(), TensorIssue::Missing),
        ]
    );
    assert!(r
        .diagnostics
        .iter()
        .all(|d| d.expected.is_none() && d.found.is_none()));
}

#[test]
fn qwen4_dry_run_unreadable_header_is_an_error_naming_the_key() {
    let mut f = fixture_without_mtp();
    f.drop_kv("qwen4exp.ssm.state_size");
    let msg = err_text(dry_run_qwen4exp_gguf(&f.model()));
    assert!(msg.contains("qwen4exp.ssm.state_size"), "{msg}");
    let mut g = fixture_without_mtp();
    g.kv("general.architecture", Kv::Str("qwen35"));
    let msg = err_text(dry_run_qwen4exp_gguf(&g.model()));
    assert!(msg.contains("qwen4exp"), "{msg}");
}

#[test]
fn qwen4_dry_run_ple_free_header_needs_no_engram() {
    let mut f = fixture_without_mtp();
    for k in [
        "qwen4exp.ple.layers",
        "qwen4exp.ple.ngram_size",
        "qwen4exp.ple.heads_per_ngram",
        "qwen4exp.ple.conv_kernel",
        "qwen4exp.ple.eos_token_id",
        "qwen4exp.ple.layer_multipliers",
        "qwen4exp.ple.head_offsets",
        "qwen4exp.ple.head_vocab_sizes",
    ] {
        f.drop_kv(k);
    }
    f.tensors
        .retain(|t| !t.0.starts_with("per_layer_token_embd") && !t.0.starts_with("blk.1.ple_"));
    let r = dry(&f);
    assert!(r.is_clean(), "{:?}", r.diagnostics);
    assert!(r.layers.iter().all(|l| !l.ple));
    assert_eq!(r.family_counts.get(&TensorFamily::PerLayerEmbedding), None);
}

#[test]
fn qwen4_dry_run_ple_header_without_engram_reports_it_missing() {
    // The PLE group is in the header, so `check_engram` must find the engram; with it gone
    // the dry run records one Missing finding and the load refuses with the same text.
    let mut f = fixture_without_mtp();
    f.tensors.retain(|t| t.0 != ENGRAM_TENSOR);
    let r = dry(&f);
    assert_eq!(
        kinds_of(&r),
        vec![(ENGRAM_TENSOR.to_string(), TensorIssue::Missing)]
    );
    let d = &r.diagnostics[0];
    assert!(d.expected.is_none() && d.found.is_none(), "{d:?}");
    assert_eq!(
        d.message,
        format!("missing required tensor {ENGRAM_TENSOR}")
    );
    let load = err_text(load_qwen4exp_gguf(&f.model()));
    assert_eq!(load, refuse(d.message.clone()).to_string());
}

#[test]
fn qwen4_dry_run_without_token_embd_is_an_error_not_a_finding() {
    // `n_vocab` comes from `token_embd.weight`, so without it there is no header to check
    // against: the dry run errors (as documented) instead of returning a Missing finding.
    let mut f = fixture_without_mtp();
    f.tensors.retain(|t| t.0 != "token_embd.weight");
    let msg = err_text(dry_run_qwen4exp_gguf(&f.model()));
    assert!(
        msg.contains("missing required tensor token_embd.weight"),
        "{msg}"
    );
    let load = err_text(load_qwen4exp_gguf(&f.model()));
    assert_eq!(load, msg);
}

#[test]
fn qwen4_dry_run_and_load_refuse_mtp_ahead_of_a_broken_header() {
    // An MTP-bearing file whose header does not parse: the load refuses by MTP name first
    // (`meta_or_nextn_refusal`), so the dry run must too, not return the raw key error.
    let mut f = fixture();
    f.drop_kv("qwen4exp.ssm.state_size");
    let load = err_text(load_qwen4exp_gguf(&f.model()));
    let dry = err_text(dry_run_qwen4exp_gguf(&f.model()));
    assert!(dry.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{dry}");
    assert!(!dry.contains("qwen4exp.ssm.state_size"), "{dry}");
    assert_eq!(dry, load);
    // A lone non-first gguf-split shard: no architecture key, only nextn tensors named.
    let mut g = fixture();
    g.drop_kv("general.architecture");
    let load = err_text(load_qwen4exp_gguf(&g.model()));
    let dry = err_text(dry_run_qwen4exp_gguf(&g.model()));
    assert!(dry.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{dry}");
    assert_eq!(dry, load);
}

#[test]
fn qwen4_dry_run_nextn_tensor_beyond_block_count_is_mtp() {
    // `mtp_names` keeps every `blk.N.nextn.*` name at any N, so the Unmapped filter's
    // `!is_nextn_name` exclusion never drops a tensor without a finding.
    let mut f = fixture_without_mtp();
    f.t("blk.9.nextn.eh_proj.weight", &[2 * E, E], Q2_K);
    let r = dry(&f);
    assert_eq!(
        kinds_of(&r),
        vec![("blk.9.nextn.eh_proj.weight".to_string(), TensorIssue::Mtp)]
    );
    let load = err_text(load_qwen4exp_gguf(&f.model()));
    assert!(load.contains("layer 9 is not an MTP layer"), "{load}");
}

#[test]
fn qwen4_dry_run_reports_a_split_half_shadowed_by_its_merged_form() {
    // Layer 0 carries the merged `ffn_gate_up_exps`; a stray `ffn_gate_exps` beside it is
    // never read by the shape walk, whatever its shape. A load accepts it; the dry run must
    // not drop it from the diagnostics.
    let mut f = fixture_without_mtp();
    f.t("blk.0.ffn_gate_exps.weight", &[7, 7, 7], Q2_K);
    f.t("blk.0.attn_qkv.weight", &[3, 3], Q2_K); // GDN half beside attn_qkv_gate
    load_qwen4exp_gguf(&f.model()).expect("a load never looks the halves up");
    let r = dry(&f);
    assert_eq!(
        kinds_of(&r),
        vec![
            (
                "blk.0.ffn_gate_exps.weight".to_string(),
                TensorIssue::Unchecked
            ),
            ("blk.0.attn_qkv.weight".to_string(), TensorIssue::Unchecked),
        ]
    );
    assert!(r.into_result().is_err());
}

#[test]
fn qwen4_dry_run_reports_a_mapped_tensor_the_contract_has_no_shape_for() {
    // `attn_q.bias` maps to FullAttention, but no check reads it; reported once even when
    // the name is duplicated (the duplicate gets its own finding).
    let mut f = fixture_without_mtp();
    f.t("blk.3.attn_q.bias", &[1], F32);
    f.t("blk.3.attn_q.bias", &[2], F32);
    let r = dry(&f);
    assert_eq!(
        kinds_of(&r),
        vec![
            ("blk.3.attn_q.bias".to_string(), TensorIssue::Duplicate),
            ("blk.3.attn_q.bias".to_string(), TensorIssue::Unchecked),
        ]
    );
}

#[test]
fn qwen4_dry_run_ple_free_header_reports_a_leftover_engram() {
    // With no PLE group the walk never reads the engram, which still maps (a global name).
    let mut f = fixture_without_mtp();
    for k in [
        "qwen4exp.ple.layers",
        "qwen4exp.ple.ngram_size",
        "qwen4exp.ple.heads_per_ngram",
        "qwen4exp.ple.conv_kernel",
        "qwen4exp.ple.eos_token_id",
        "qwen4exp.ple.layer_multipliers",
        "qwen4exp.ple.head_offsets",
        "qwen4exp.ple.head_vocab_sizes",
    ] {
        f.drop_kv(k);
    }
    f.tensors.retain(|t| !t.0.starts_with("blk.1.ple_"));
    load_qwen4exp_gguf(&f.model()).expect("a load never looks the engram up without PLE");
    let mut got = kinds_of(&dry(&f));
    got.sort();
    assert_eq!(
        got,
        vec![
            (
                "per_layer_token_embd.scale".to_string(),
                TensorIssue::Unchecked
            ),
            (ENGRAM_TENSOR.to_string(), TensorIssue::Unchecked),
        ]
    );
}

// ---------------------------------------------------------------------------
// QWEN4-001 (#8079 / #8080): real Qwen4-35B-A3B 2-shard oracle & split dry run
// ---------------------------------------------------------------------------

const Q8_0: u32 = 8;
const F16: u32 = 1;
const BF16: u32 = 30;

/// Synthetic in-memory 2-shard fixture matching the 912-tensor layout observed on
/// `unsloth/Qwen4-35B-A3B-GGUF` shards (911 tensors in shard 0 including 30 `blk.40.*`
/// MTP tensors, 1 engram tensor in shard 1); no on-disk GGUF file is read by unit tests.
/// With `include_mtp = false`, `blk.40.*` is omitted (882 trunk tensors).
pub(crate) fn synthetic_a3b_two_shard_layout(include_mtp: bool) -> (Fixture, Fixture) {
    let n_blocks: u32 = if include_mtp { 41 } else { 40 };
    let mut recurrent = Vec::with_capacity(n_blocks as usize);
    for il in 0..n_blocks {
        recurrent.push(il < 40 && (il + 1) % 4 != 0);
    }
    let mut shard0 = a3b_fixture();
    shard0.tensors.clear();
    shard0.kv("qwen4exp.block_count", Kv::U32(n_blocks));
    shard0.kv(
        "qwen4exp.nextn_predict_layers",
        Kv::U32(u32::from(include_mtp)),
    );
    shard0.kv("qwen4exp.attention.recurrent_layers", Kv::Bools(recurrent));
    shard0.kv("qwen4exp.ple.heads_per_ngram", Kv::U32(8));
    shard0.kv("qwen4exp.ple.conv_kernel", Kv::U32(4));
    shard0.kv("qwen4exp.ple.eos_token_id", Kv::U32(248_044));
    shard0.kv("qwen4exp.embedding_length_per_layer_input", Kv::U32(128));
    shard0.kv(
        "qwen4exp.ple.layer_multipliers",
        Kv::U64s(vec![
            23_703_573_157_769,
            20_109_073_645_365,
            8_052_911_324_071,
        ]),
    );
    shard0.kv(
        "qwen4exp.ple.head_offsets",
        Kv::U64s(vec![
            0,
            10_000_019,
            20_000_098,
            30_000_201,
            40_000_322,
            50_000_461,
            60_000_602,
            70_000_771,
            80_000_960,
            90_001_183,
            100_001_412,
            110_001_659,
            120_001_912,
            130_002_173,
            140_002_444,
            150_002_747,
        ]),
    );
    shard0.kv(
        "qwen4exp.ple.head_vocab_sizes",
        Kv::U64s(vec![
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
            10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
            10_000_303, 10_000_339,
        ]),
    );

    // Shard 0 globals (5 tensors; Q8_0 has no per_layer_token_embd.scale).
    shard0.t("output.weight", &[2048, 248_320], Q8_0);
    shard0.t("output_hc_down.weight", &[8192, 256], Q8_0);
    shard0.t("output_hc_norm.weight", &[8192], F32);
    shard0.t("output_hc_up.weight", &[256, 8192], Q8_0);
    shard0.t("token_embd.weight", &[2048, 248_320], Q8_0);

    for il in 0..u64::from(n_blocks) {
        let n = |s: &str| format!("blk.{il}.{s}");
        // HC (6 tensors)
        shard0.t(&n("hc_attn_down_inject.weight"), &[8192, 260], Q8_0);
        shard0.t(&n("hc_attn_norm.weight"), &[8192], F32);
        shard0.t(&n("hc_attn_up.weight"), &[256, 8192], Q8_0);
        shard0.t(&n("hc_ffn_down_inject.weight"), &[8192, 260], Q8_0);
        shard0.t(&n("hc_ffn_norm.weight"), &[8192], F32);
        shard0.t(&n("hc_ffn_up.weight"), &[256, 8192], Q8_0);
        // MoE (8 tensors, unmerged gate/up)
        shard0.t(&n("ffn_down_exps.weight"), &[512, 2048, 256], Q8_0);
        shard0.t(&n("ffn_down_shexp.weight"), &[512, 2048], Q8_0);
        shard0.t(&n("ffn_gate_exps.weight"), &[2048, 512, 256], Q8_0);
        shard0.t(&n("ffn_gate_inp.weight"), &[2048, 256], F32);
        shard0.t(&n("ffn_gate_inp_shexp.weight"), &[2048], F32);
        shard0.t(&n("ffn_gate_shexp.weight"), &[2048, 512], Q8_0);
        shard0.t(&n("ffn_up_exps.weight"), &[2048, 512, 256], Q8_0);
        shard0.t(&n("ffn_up_shexp.weight"), &[2048, 512], Q8_0);

        if il < 40 && (il + 1) % 4 != 0 {
            // GDN (7 tensors)
            shard0.t(&n("attn_qkv_gate.weight"), &[2048, 12_288], Q8_0);
            shard0.t(&n("ssm_a"), &[32], F32);
            shard0.t(&n("ssm_beta_alpha.weight"), &[2048, 64], Q8_0);
            shard0.t(&n("ssm_conv1d.weight"), &[4, 8192], F32);
            shard0.t(&n("ssm_dt.bias"), &[32], F32);
            shard0.t(&n("ssm_norm.weight"), &[128], F32);
            shard0.t(&n("ssm_out.weight"), &[4096, 2048], Q8_0);
        } else {
            // Full attention (6 tensors) + Indexer (4 tensors)
            shard0.t(&n("attn_k.weight"), &[2048, 512], Q8_0);
            shard0.t(&n("attn_k_norm.weight"), &[256], F32);
            shard0.t(&n("attn_output.weight"), &[4096, 2048], Q8_0);
            shard0.t(&n("attn_q.weight"), &[2048, 8192], Q8_0);
            shard0.t(&n("attn_q_norm.weight"), &[256], F32);
            shard0.t(&n("attn_v.weight"), &[2048, 512], Q8_0);
            shard0.t(&n("indexer.k_norm.weight"), &[128], F32);
            shard0.t(&n("indexer.k_proj.weight"), &[2048, 128], BF16);
            shard0.t(&n("indexer.q_norm.weight"), &[128], F32);
            shard0.t(&n("indexer.q_proj.weight"), &[2048, 512], BF16);
        }
        if il == 1 {
            // PLE on 0-based blk.1 (6 tensors)
            shard0.t(&n("ple_conv1d.weight"), &[4, 8192], F16);
            shard0.t(&n("ple_key.weight"), &[2048, 8192], Q8_0);
            shard0.t(&n("ple_norm_conv.weight"), &[8192], F32);
            shard0.t(&n("ple_norm_key.weight"), &[8192], F32);
            shard0.t(&n("ple_norm_query.weight"), &[8192], F32);
            shard0.t(&n("ple_value.weight"), &[2048, 2048], Q8_0);
        }
        if il == 40 {
            // MTP nextn (6 tensors)
            shard0.t(&n("nextn.eh_proj.weight"), &[4096, 2048], Q8_0);
            shard0.t(&n("nextn.enorm.weight"), &[2048], F32);
            shard0.t(&n("nextn.hc_head_down.weight"), &[8192, 256], Q8_0);
            shard0.t(&n("nextn.hc_head_norm.weight"), &[8192], F32);
            shard0.t(&n("nextn.hc_head_up.weight"), &[256, 8192], Q8_0);
            shard0.t(&n("nextn.hnorm.weight"), &[8192], F32);
        }
    }

    let mut shard1 = Fixture {
        kvs: Vec::new(),
        tensors: Vec::new(),
    };
    shard1.t(ENGRAM_TENSOR, &[128, 160_003_584], Q8_0);

    let total = (shard0.tensors.len() + shard1.tensors.len()) as i32;
    split_kvs(&mut shard0, 0, 2, total);
    split_kvs(&mut shard1, 1, 2, total);
    (shard0, shard1)
}

#[test]
fn gguf_qwen4_a3b_synthetic_2shard_split_set_matches_contract() {
    let (s0, s1) = synthetic_a3b_two_shard_layout(true);
    let m0 = s0.model();
    let m1 = s1.model();

    // Shard-0 profile gate accepts the real 0-based `ple.layers = [1]` at 32K context.
    let meta = verify_qwen4_a3b_gguf(&m0, MAX_CONTEXT as u64).expect("real A3B header passes");
    assert_eq!(meta.variant(), Some(Qwen4Variant::A3b35b));
    assert_eq!(meta.ple_layers, vec![1]);
    assert_eq!(meta.ple_n_heads, 16);
    assert_eq!(meta.ple_min_rows, 160_003_086);
    assert_eq!(meta.context_length, Some(1_048_576));

    // Full 912-tensor split-set dry run: only the 30 blk.40.* MTP tensors are flagged.
    let run = dry_run_qwen4exp_split_set(&[m0.clone(), m1.clone()]).expect("split dry run");
    assert_eq!(run.tensors_checked, 912);
    assert_eq!(run.layers_of(Qwen4LayerKind::GatedDeltaNet), 30);
    assert_eq!(run.layers_of(Qwen4LayerKind::FullAttention), 10);
    assert_eq!(run.layers_of(Qwen4LayerKind::Mtp), 1);
    let ple_layers: Vec<u64> = run
        .layers
        .iter()
        .filter(|l| l.ple)
        .map(|l| l.layer)
        .collect();
    assert_eq!(ple_layers, vec![1]);
    assert_eq!(run.of_kind(TensorIssue::Mtp).count(), 30);
    assert_eq!(
        run.diagnostics.len(),
        30,
        "unexpected non-MTP diagnostics: {:?}",
        run.diagnostics
            .iter()
            .filter(|d| d.kind != TensorIssue::Mtp)
            .collect::<Vec<_>>()
    );
    // Order-independent across shards.
    let rev = dry_run_qwen4exp_split_set(&[m1, m0]).expect("reversed shard order");
    assert_eq!(rev.tensors_checked, 912);
    assert_eq!(rev.diagnostics, run.diagnostics);

    // Trunk-only (882 tensors across 2 shards): completely clean on both dry run & split set.
    let (t0, t1) = synthetic_a3b_two_shard_layout(false);
    let tm0 = t0.model();
    let tm1 = t1.model();
    let clean = dry_run_qwen4exp_split_set(&[tm0.clone(), tm1.clone()]).expect("trunk dry run");
    assert!(clean.is_clean(), "{:?}", clean.diagnostics);
    assert_eq!(clean.tensors_checked, 882);
    let set = validate_split_set(&[tm0, tm1]).expect("trunk split set validates");
    assert_eq!(set.engram_shard, Some(1));
    assert_eq!(set.total_tensors, 882);
    assert!(set.unmapped.is_empty(), "{:?}", set.unmapped);
}

#[test]
fn qwen4_dry_run_split_set_reports_cross_shard_duplicates_and_missing_engram() {
    let (mut a, mut b) = split_pair();
    b.t("token_embd.weight", &[E, V], Q2_K);
    b.tensors.retain(|t| t.0 != ENGRAM_TENSOR);
    let total = (a.tensors.len() + b.tensors.len()) as i32;
    split_kvs(&mut a, 0, 2, total);
    split_kvs(&mut b, 1, 2, total);
    let r = dry_run_qwen4exp_split_set(&[a.model(), b.model()]).expect("dry run succeeds");
    assert_eq!(
        kinds_of(&r),
        vec![
            ("token_embd.weight".to_string(), TensorIssue::Duplicate),
            (ENGRAM_TENSOR.to_string(), TensorIssue::Missing),
        ]
    );
}

#[test]
fn qwen4_dry_run_split_set_refuses_framing_errors_and_keeps_mtp_precedence() {
    assert!(err_text(dry_run_qwen4exp_split_set(&[])).contains("split.count"));
    // Repeated `split.no` is refused by `order_shards`.
    let (a, mut b) = split_pair();
    let total = (a.tensors.len() + b.tensors.len()) as i32;
    split_kvs(&mut b, 0, 2, total);
    assert!(err_text(dry_run_qwen4exp_split_set(&[a.model(), b.model()])).contains("split.no"));
    // Both shards agree on a wrong `split.tensors.count` -> total-count check fires.
    let (mut a, mut b) = split_pair();
    split_kvs(&mut a, 0, 2, 9999);
    split_kvs(&mut b, 1, 2, 9999);
    let msg = err_text(dry_run_qwen4exp_split_set(&[a.model(), b.model()]));
    assert!(
        msg.contains("split.tensors.count is 9999") && msg.contains("but the shards hold"),
        "{msg}"
    );
    // Disagreement on a later shard (shard 1) is refused before the total-count check.
    let (a, mut b) = split_pair();
    split_kvs(&mut b, 1, 2, 9999);
    let msg = err_text(dry_run_qwen4exp_split_set(&[a.model(), b.model()]));
    assert!(
        msg.contains("split.tensors.count disagrees") && msg.contains("shard 1"),
        "{msg}"
    );
    // Broken shard-0 header with MTP tensors still reports QWEN4EXP-MTP-REFUSED first.
    let (mut m0, m1) = split_of(fixture());
    m0.drop_kv("qwen4exp.ssm.state_size");
    let msg = err_text(dry_run_qwen4exp_split_set(&[m0.model(), m1.model()]));
    assert!(msg.contains(crate::qwen4_exp::MTP_REFUSAL_ID), "{msg}");
    assert!(!msg.contains("qwen4exp.ssm.state_size"), "{msg}");
}

#[test]
fn validate_split_set_accepts_the_a3b_mtp_tensors_the_profile_requires() {
    // The A3B profile's own MTP count sets the MTP blocks, which start at `n_layer`;
    // `NEXTN` is the profile's MTP tensor list for those blocks.
    let mtp_layers = Qwen4Variant::A3b35b
        .expected("mtp_num_hidden_layers")
        .expect("the A3B profile carries mtp_num_hidden_layers");
    let n_layer = meta_of(&fixture()).n_layer;
    let (s0, s1) = split_of(fixture());
    let (m0, m1) = (s0.model(), s1.model());
    for il in n_layer..n_layer + mtp_layers {
        for rest in NEXTN {
            let name = format!("blk.{il}.{rest}");
            assert!(
                m0.tensors
                    .iter()
                    .chain(m1.tensors.iter())
                    .any(|t| t.name == name),
                "fixture lacks the required MTP tensor {name}"
            );
        }
    }
    let set = validate_split_set(&[m0, m1]).expect("the A3B-required MTP set validates");
    assert_eq!(set.total_tensors, s0.tensors.len() + s1.tensors.len());
}

#[test]
fn validate_split_set_refuses_an_extra_unknown_tensor_by_name() {
    let mut f = fixture();
    f.t("blk.0.mystery_proj.weight", &[E, E], F32);
    let (s0, s1) = split_of(f);
    let msg = err_text(validate_split_set(&[s0.model(), s1.model()]));
    assert!(msg.contains("blk.0.mystery_proj.weight"), "{msg}");
    assert!(msg.contains("unmapped or extra tensor"), "{msg}");
}

#[test]
fn validate_split_set_refuses_a_missing_required_mtp_tensor_by_name() {
    let mut f = fixture();
    f.tensors.retain(|t| t.0 != "blk.4.nextn.eh_proj.weight");
    let (s0, s1) = split_of(f);
    let msg = err_text(validate_split_set(&[s0.model(), s1.model()]));
    assert!(msg.contains("blk.4.nextn.eh_proj.weight"), "{msg}");
}

// ---------------------------------------------------------------------------
// QWEN4-001 (#8079) P0-B: MVP-1 context gate, unmapped refusal, engram slice
// ---------------------------------------------------------------------------

#[test]
fn mvp1_context_gate_accepts_one_through_2048() {
    for ctx in [1usize, 512, MVP1_MAX_CONTEXT] {
        assert!(check_mvp1_context(ctx).is_ok(), "ctx {ctx} must pass");
    }
}

#[test]
fn mvp1_context_gate_refuses_zero_and_above_2048_by_name() {
    for ctx in [0usize, 2049, 32768] {
        let msg = err_text(check_mvp1_context(ctx));
        assert!(msg.contains(&format!("requested context {ctx}")), "{msg}");
        assert!(msg.contains("MVP1_MAX_CONTEXT"), "{msg}");
        assert!(msg.contains("2048"), "{msg}");
        assert!(msg.contains("refusal, not a fallback"), "{msg}");
    }
}

#[test]
fn unmapped_refusal_passes_on_clean_canonical_tensor_map() {
    let f = fixture();
    assert!(verify_no_unmapped_tensors(&f.model(), &meta_of(&f)).is_ok());
}

#[test]
fn unmapped_refusal_names_every_injected_extra_tensor_sorted() {
    let mut f = fixture();
    // File order deliberately reversed from sorted order.
    f.t("extra.foo.weight", &[E, E], F32);
    f.t("blk.0.mystery_proj.weight", &[E, E], F32);
    let model = f.model();
    let msg = err_text(verify_no_unmapped_tensors(&model, &meta_of(&f)));
    assert!(msg.contains("2 unmapped or extra tensor(s)"), "{msg}");
    let mystery = msg.find("blk.0.mystery_proj.weight").expect("named");
    let extra = msg.find("extra.foo.weight").expect("named");
    assert!(mystery < extra, "sorted order: {msg}");
}

/// A model whose only interesting tensor is the engram, at data offset 32 (second tensor).
fn engram_model(dims: &[u64], qtype: u32) -> GGUFModel {
    let mut f = Fixture {
        kvs: Vec::new(),
        tensors: Vec::new(),
    };
    f.t("pad.weight", &[1], F32);
    f.t(ENGRAM_TENSOR, dims, qtype);
    f.model()
}

#[test]
fn engram_slice_f32_geometry_is_exact() {
    // ggml [2048, 3] = row-major [3, 2048] F32: 8192 bytes per row, 24576 total.
    let m = engram_model(&[2048, 3], F32);
    let d = describe_engram_slice(&m, 1000).expect("describes");
    assert_eq!(d.tensor_name, ENGRAM_TENSOR);
    assert_eq!(d.file_offset, 1000 + 32);
    assert_eq!(d.byte_len, 3 * 8192);
    assert_eq!((d.vocab_rows, d.hidden_dim, d.qtype), (3, 2048, F32));
    assert_eq!(row_byte_range_of(&d, 0), (1032, 8192));
    assert_eq!(row_byte_range_of(&d, 2), (1032 + 2 * 8192, 8192));
}

#[test]
fn engram_slice_q8_0_is_34_bytes_per_32_elements_at_2048_width() {
    // 2048 / 32 = 64 blocks x 34 bytes = 2176 bytes per row.
    let m = engram_model(&[2048, 4], 8);
    let d = describe_engram_slice(&m, 0).expect("describes");
    assert_eq!(d.byte_len, 4 * 2176);
    assert_eq!(row_byte_range_of(&d, 3), (32 + 3 * 2176, 2176));
    // Narrow case: one 32-element block is exactly 34 bytes.
    let narrow = describe_engram_slice(&engram_model(&[32, 5], 8), 0).expect("describes");
    assert_eq!(row_byte_range_of(&narrow, 4), (32 + 4 * 34, 34));
}

#[test]
fn engram_slice_q4_k_is_144_bytes_per_256_elements_at_2048_width() {
    // 2048 / 256 = 8 blocks x 144 bytes = 1152 bytes per row.
    let m = engram_model(&[2048, 2], 12);
    let d = describe_engram_slice(&m, 500).expect("describes");
    assert_eq!(d.byte_len, 2 * 1152);
    assert_eq!(row_byte_range_of(&d, 1), (532 + 1152, 1152));
    let one_block = describe_engram_slice(&engram_model(&[256, 1], 12), 0).expect("describes");
    assert_eq!(row_byte_range_of(&one_block, 0), (32, 144));
}

/// `row_byte_range` on a descriptor the test has already proved valid.
fn row_byte_range_of(d: &EngramSliceDescriptor, row: u64) -> (u64, u64) {
    d.row_byte_range(row).expect("row in range")
}

#[test]
fn engram_slice_refuses_missing_tensor() {
    let mut f = Fixture {
        kvs: Vec::new(),
        tensors: Vec::new(),
    };
    f.t("pad.weight", &[1], F32);
    let msg = err_text(describe_engram_slice(&f.model(), 0));
    assert!(msg.contains("missing required tensor"), "{msg}");
    assert!(msg.contains(ENGRAM_TENSOR), "{msg}");
}

#[test]
fn engram_slice_refuses_non_2d_shape() {
    let msg = err_text(describe_engram_slice(&engram_model(&[8], F32), 0));
    assert!(msg.contains("2-D"), "{msg}");
}

#[test]
fn engram_slice_refuses_out_of_bounds_row() {
    let d = describe_engram_slice(&engram_model(&[2048, 3], F32), 0).expect("describes");
    let msg = err_text(d.row_byte_range(3));
    assert!(msg.contains("row 3 is out of range for 3 rows"), "{msg}");
}

#[test]
fn engram_slice_refuses_non_divisible_block_width() {
    // Q8_0 blocks are 32 wide; a 40-wide row is not whole blocks.
    let msg = err_text(describe_engram_slice(&engram_model(&[40, 2], 8), 0));
    assert!(
        msg.contains("not a whole number of Q8_0 blocks of 32"),
        "{msg}"
    );
    // Q4_K blocks are 256 wide; 2048 is whole, 2000 is not.
    let msg = err_text(describe_engram_slice(&engram_model(&[2000, 2], 12), 0));
    assert!(msg.contains("Q4_K blocks of 256"), "{msg}");
}

#[test]
fn engram_slice_refuses_unsupported_qtype_by_name() {
    // Q4_2 (4) is named by ggml but removed, so this build carries no size for it.
    let msg = err_text(describe_engram_slice(&engram_model(&[256, 2], 4), 0));
    assert!(
        msg.contains("Unsupported quantization type: 4 (Q4_2"),
        "{msg}"
    );
    assert!(msg.contains(ENGRAM_TENSOR), "{msg}");
}

#[test]
fn engram_slice_refuses_u64_max_offset_overflow() {
    // The engram sits at data offset 32, so `u64::MAX + 32` overflows.
    let msg = err_text(describe_engram_slice(
        &engram_model(&[2048, 2], F32),
        u64::MAX,
    ));
    assert!(msg.contains("overflows u64"), "{msg}");
}

#[test]
fn engram_slice_refuses_zero_width_and_handles_zero_rows() {
    // ggml [0, 3] parses to row-major [3, 0] (zero-width row) -> refused.
    let msg = err_text(describe_engram_slice(&engram_model(&[0, 3], F32), 0));
    assert!(msg.contains("zero-width row"), "{msg}");
    // ggml [32, 0] parses to row-major [0, 32] (0 rows, valid width): empty slice, row 0 OOB.
    let empty = describe_engram_slice(&engram_model(&[32, 0], 8), 0).expect("zero rows allowed");
    assert_eq!(
        (empty.vocab_rows, empty.hidden_dim, empty.byte_len),
        (0, 32, 0)
    );
    let oob = err_text(empty.row_byte_range(0));
    assert!(oob.contains("out of range for 0 rows"), "{oob}");
}

#[test]
fn engram_slice_refuses_payload_size_row_offset_overflow_and_inconsistent_byte_len() {
    // `rows * row_bytes` overflow in `describe_engram_slice`: ggml [2048, u64::MAX] -> rows=u64::MAX.
    let msg = err_text(describe_engram_slice(
        &engram_model(&[2048, u64::MAX], F32),
        0,
    ));
    assert!(msg.contains("payload size overflows u64"), "{msg}");

    // Hand-built descriptor whose `file_offset + row_index * row_bytes` overflows u64.
    let near_max = EngramSliceDescriptor {
        tensor_name: ENGRAM_TENSOR.to_string(),
        file_offset: u64::MAX - 4,
        byte_len: 32,
        vocab_rows: 2,
        hidden_dim: 4,
        qtype: F32,
    };
    let msg = err_text(near_max.row_byte_range(1));
    assert!(msg.contains("byte offset of row 1 overflows u64"), "{msg}");

    // Hand-built descriptor with inconsistent `byte_len != vocab_rows * row_bytes`.
    let bad_len = EngramSliceDescriptor {
        tensor_name: ENGRAM_TENSOR.to_string(),
        file_offset: 64,
        byte_len: 999,
        vocab_rows: 2,
        hidden_dim: 4,
        qtype: F32,
    };
    let msg = err_text(bad_len.row_byte_range(0));
    assert!(msg.contains("inconsistent byte_len 999"), "{msg}");

    // Hand-built descriptor whose `vocab_rows * row_bytes` overflows in `row_byte_range`.
    let huge_rows = EngramSliceDescriptor {
        tensor_name: ENGRAM_TENSOR.to_string(),
        file_offset: 0,
        byte_len: u64::MAX,
        vocab_rows: u64::MAX,
        hidden_dim: 4,
        qtype: F32,
    };
    let msg = err_text(huge_rows.row_byte_range(1));
    assert!(msg.contains("payload size overflows u64"), "{msg}");
}

#[test]
fn engram_slice_confirms_row_major_dims_order_and_fails_if_swapped() {
    // GGUFModel::from_bytes reverses on-disk ggml [ne0, ne1] into row-major [rows, width].
    // ggml [32, 2] -> TensorInfo.dims == [2, 32] -> 2 rows x width 32 (valid Q8_0 block).
    let valid = engram_model(&[32, 2], 8);
    assert_eq!(valid.tensors[1].dims, vec![2, 32]);
    let desc = describe_engram_slice(&valid, 0).expect("row-major [2, 32] Q8_0 is valid");
    assert_eq!(
        (desc.vocab_rows, desc.hidden_dim, desc.byte_len),
        (2, 32, 68)
    );

    // Swapping the dims to ggml [2, 32] -> TensorInfo.dims == [32, 2] -> width 2 fails Q8_0.
    let swapped = engram_model(&[2, 32], 8);
    assert_eq!(swapped.tensors[1].dims, vec![32, 2]);
    let msg = err_text(describe_engram_slice(&swapped, 0));
    assert!(
        msg.contains("row width 2 is not a whole number of Q8_0 blocks of 32"),
        "{msg}"
    );
}
