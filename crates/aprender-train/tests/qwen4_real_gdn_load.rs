//! G9 S2 (#8892): tests for `load_gdn_layer` on a synthetic split GGUF set.
#![cfg(feature = "realizar")]

use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
use entrenar::transformer::qwen4_real_gdn_load::load_gdn_layer;
use realizar::gguf::qwen4_split_reader::Qwen4SplitReader;
use std::fs::File;

const H: usize = 8;
const HC: usize = 2;
const LR: usize = 4;
const NK: usize = 2;
const NV: usize = 4;
const HK: usize = 4;
const HV: usize = 4;
const CONV_K: usize = 3;
const NE: usize = 2;
const FF: usize = 4;

fn f32_tensor(name: &str, mut shape: Vec<u64>, val: f32) -> GgufTensor {
    let n: usize = shape.iter().map(|&d| d as usize).product();
    shape.reverse();
    let data = vec![val; n].iter().flat_map(|v| v.to_le_bytes()).collect();
    GgufTensor { name: name.to_string(), shape, dtype: GgmlType::F32, data }
}

fn f32_values_tensor(name: &str, mut shape: Vec<u64>, values: Vec<f32>) -> GgufTensor {
    shape.reverse();
    let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    GgufTensor { name: name.to_string(), shape, dtype: GgmlType::F32, data }
}

fn base_metadata(split_no: u32, total_tensors: u32) -> Vec<(String, GgufValue)> {
    vec![
        ("split.no".into(), GgufValue::Uint32(split_no)),
        ("split.count".into(), GgufValue::Uint32(2)),
        ("split.tensors.count".into(), GgufValue::Uint32(total_tensors)),
        ("general.architecture".into(), GgufValue::String("qwen4exp".into())),
        ("qwen4exp.block_count".into(), GgufValue::Uint32(2)),
        ("qwen4exp.embedding_length".into(), GgufValue::Uint32(H as u32)),
        ("qwen4exp.attention.head_count".into(), GgufValue::Uint32(2)),
        ("qwen4exp.attention.head_count_kv".into(), GgufValue::Uint32(1)),
        ("qwen4exp.attention.key_length".into(), GgufValue::Uint32(4)),
        ("qwen4exp.attention.value_length".into(), GgufValue::Uint32(4)),
        ("qwen4exp.attention.layer_norm_rms_epsilon".into(), GgufValue::Float32(1e-6)),
        ("qwen4exp.rope.freq_base".into(), GgufValue::Float32(1e6)),
        ("qwen4exp.rope.dimension_count".into(), GgufValue::Uint32(4)),
        ("qwen4exp.expert_count".into(), GgufValue::Uint32(NE as u32)),
        ("qwen4exp.expert_used_count".into(), GgufValue::Uint32(1)),
        ("qwen4exp.expert_feed_forward_length".into(), GgufValue::Uint32(FF as u32)),
        ("qwen4exp.expert_shared_feed_forward_length".into(), GgufValue::Uint32(FF as u32)),
        ("qwen4exp.ssm.conv_kernel".into(), GgufValue::Uint32(CONV_K as u32)),
        ("qwen4exp.ssm.inner_size".into(), GgufValue::Uint32((NV * HV) as u32)),
        ("qwen4exp.ssm.state_size".into(), GgufValue::Uint32(HK as u32)),
        ("qwen4exp.ssm.time_step_rank".into(), GgufValue::Uint32(NV as u32)),
        ("qwen4exp.ssm.group_count".into(), GgufValue::Uint32(NK as u32)),
        ("qwen4exp.hyper_connection.count".into(), GgufValue::Uint32(HC as u32)),
        ("qwen4exp.hyper_connection.low_rank".into(), GgufValue::Uint32(LR as u32)),
        ("qwen4exp.attention.indexer.head_count".into(), GgufValue::Uint32(2)),
        ("qwen4exp.attention.indexer.key_length".into(), GgufValue::Uint32(4)),
        ("qwen4exp.attention.indexer.top_k".into(), GgufValue::Uint32(4)),
    ]
}

fn gdn_layer_tensors(il: usize) -> Vec<GgufTensor> {
    let v_rows = NV * HV;
    let qkv_rows = 2 * NK * HK + v_rows;
    let t = |s: &str| format!("blk.{il}.{s}");
    let mut beta_alpha = vec![1.25f32; NV * H];
    beta_alpha.extend(vec![-2.5f32; NV * H]);
    vec![
        f32_tensor("token_embd.weight", vec![16, H as u64], 0.0),
        f32_tensor(&t("hc_attn_norm.weight"), vec![(HC * H) as u64], 1.0),
        f32_tensor(&t("hc_attn_down_inject.weight"), vec![(LR + HC) as u64, (HC * H) as u64], 0.5),
        f32_tensor(&t("hc_attn_up.weight"), vec![(HC * H) as u64, LR as u64], 0.25),
        f32_tensor(&t("hc_ffn_norm.weight"), vec![(HC * H) as u64], 1.0),
        f32_tensor(&t("hc_ffn_down_inject.weight"), vec![(LR + HC) as u64, (HC * H) as u64], 0.5),
        f32_tensor(&t("hc_ffn_up.weight"), vec![(HC * H) as u64, LR as u64], 0.25),
        f32_tensor(&t("attn_qkv_gate.weight"), vec![(qkv_rows + v_rows) as u64, H as u64], 0.1),
        f32_tensor(&t("ssm_conv1d.weight"), vec![qkv_rows as u64, CONV_K as u64], 0.2),
        f32_tensor(&t("ssm_dt.bias"), vec![NV as u64], 0.3),
        f32_tensor(&t("ssm_a"), vec![NV as u64], -0.4),
        f32_tensor(&t("ssm_norm.weight"), vec![HV as u64], 1.0),
        f32_values_tensor(&t("ssm_beta_alpha.weight"), vec![(2 * NV) as u64, H as u64], beta_alpha),
        f32_tensor(&t("ssm_out.weight"), vec![H as u64, v_rows as u64], 0.6),
        f32_tensor(&t("ffn_gate_inp.weight"), vec![NE as u64, H as u64], 0.7),
        f32_tensor(&t("ffn_gate_exps.weight"), vec![NE as u64, FF as u64, H as u64], 0.8),
        f32_tensor(&t("ffn_up_exps.weight"), vec![NE as u64, FF as u64, H as u64], 0.9),
        f32_tensor(&t("ffn_down_exps.weight"), vec![NE as u64, H as u64, FF as u64], 1.1),
        f32_tensor(&t("ffn_gate_shexp.weight"), vec![FF as u64, H as u64], 1.2),
        f32_tensor(&t("ffn_up_shexp.weight"), vec![FF as u64, H as u64], 1.3),
        f32_tensor(&t("ffn_down_shexp.weight"), vec![H as u64, FF as u64], 1.4),
        f32_tensor(&t("ffn_gate_inp_shexp.weight"), vec![H as u64], 1.5),
    ]
}

fn open_split(
    dir: &tempfile::TempDir,
    shard0: &[GgufTensor],
    shard1: &[GgufTensor],
) -> Qwen4SplitReader {
    let total = (shard0.len() + shard1.len()) as u32;
    let paths = [dir.path().join("s-00001.gguf"), dir.path().join("s-00002.gguf")];
    for (i, (p, ts)) in paths.iter().zip([shard0, shard1]).enumerate() {
        let mut f = File::create(p).expect("create shard");
        export_tensors_to_gguf(&mut f, ts, &base_metadata(i as u32, total)).expect("export shard");
    }
    Qwen4SplitReader::open(&paths).expect("open split")
}

#[test]
fn load_gdn_layer_loads_all_tensors_and_distinguishes_beta_alpha() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ts = gdn_layer_tensors(0);
    let mid = ts.len() / 2;
    let reader = open_split(&dir, &ts[..mid], &ts[mid..]);
    let layer = load_gdn_layer(&reader, 0).expect("load_gdn_layer");

    let v_rows = NV * HV;
    let qkv_rows = 2 * NK * HK + v_rows;
    assert_eq!(layer.hc_attn_norm.len(), HC * H);
    assert_eq!(layer.hc_attn_down.len(), LR * HC * H);
    assert_eq!(layer.hc_attn_inject.len(), HC * HC * H);
    assert_eq!(layer.hc_attn_up.len(), HC * H * LR);
    assert_eq!(layer.w0.len(), qkv_rows * H);
    assert_eq!(layer.w1.len(), v_rows * H);
    assert_eq!(layer.ssm_conv1d.len(), qkv_rows * CONV_K);
    assert_eq!(layer.ssm_dt_bias.len(), NV);
    assert_eq!(layer.ssm_a.len(), NV);
    assert_eq!(layer.ssm_norm.len(), HV);
    assert_eq!(layer.w3, vec![1.25f32; NV * H]);
    assert_eq!(layer.w2, vec![-2.5f32; NV * H]);
    assert_eq!(layer.w4.len(), H * v_rows);
    assert_eq!(layer.ffn_gate_exps.dims, vec![NE as u64, FF as u64, H as u64]);
    assert_eq!(layer.ffn_gate_shexp.len(), FF * H);
    assert_eq!(layer.ffn_gate_inp_shexp.len(), H);
}

#[test]
fn load_gdn_layer_refuses_wrong_ssm_norm_length() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut ts = gdn_layer_tensors(0);
    for t in &mut ts {
        if t.name == "blk.0.ssm_norm.weight" {
            *t = f32_tensor("blk.0.ssm_norm.weight", vec![(HV + 1) as u64], 1.0);
        }
    }
    let reader = open_split(&dir, &ts, &[]);
    let err = load_gdn_layer(&reader, 0).expect_err("wrong ssm_norm length");
    assert!(err.to_string().contains("blk.0.ssm_norm.weight"), "{err}");
}

#[test]
fn load_gdn_layer_refuses_ple_layer_by_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut ts = gdn_layer_tensors(0);
    ts.push(f32_tensor("blk.0.ple_embed.weight", vec![H as u64], 1.0));
    let reader = open_split(&dir, &ts, &[]);
    let err = load_gdn_layer(&reader, 0).expect_err("PLE layer");
    let msg = err.to_string();
    assert!(msg.contains("PLE") && msg.contains("blk.0.ple_embed.weight"), "{msg}");
}

#[test]
fn load_gdn_layer_refuses_qsa_layer_by_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut ts = gdn_layer_tensors(0);
    ts.push(f32_tensor("blk.0.attn_q_norm.weight", vec![4], 1.0));
    let reader = open_split(&dir, &ts, &[]);
    let err = load_gdn_layer(&reader, 0).expect_err("QSA layer");
    let msg = err.to_string();
    assert!(msg.contains("QSA") && msg.contains("blk.0.attn_q_norm.weight"), "{msg}");
}

#[test]
fn load_gdn_layer_refuses_missing_ssm_a_by_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ts: Vec<_> = gdn_layer_tensors(0).into_iter().filter(|t| t.name != "blk.0.ssm_a").collect();
    let reader = open_split(&dir, &ts, &[]);
    let err = load_gdn_layer(&reader, 0).expect_err("missing ssm_a");
    assert!(err.to_string().contains("blk.0.ssm_a"), "{err}");
}
