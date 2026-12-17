use super::*;
use crate::gguf::test_factory::GGUFBuilder;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("q4m_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&dir).expect("create tempdir");
        Self(dir)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn add_gdn_layer(mut b: GGUFBuilder, layer: usize, omit: Option<&str>) -> GGUFBuilder {
    let f32s = vec![1.25f32; 8];
    let bf16 = vec![0x3Cu8; 32];
    let q8: Vec<u8> = (0..544).map(|i| (i ^ 0xA5) as u8).collect();
    let q4k: Vec<u8> = (0usize..288).map(|i| (i.wrapping_mul(3)) as u8).collect();
    for &(suf, qt) in &[
        ("attn_qkv_gate.weight", 12u32),
        ("ssm_beta_alpha.weight", 8),
        ("ssm_dt.bias", 0),
        ("ssm_a", 0),
        ("ssm_conv1d.weight", 30),
        ("ssm_norm.weight", 0),
        ("ssm_out.weight", 8),
    ] {
        if omit == Some(suf) {
            continue;
        }
        let name = format!("blk.{layer}.{suf}");
        b = match qt {
            0 => b.add_f32_tensor(&name, &[8], &f32s),
            30 => b.add_bf16_tensor(&name, &[2, 8], &bf16),
            8 => b.add_q8_0_tensor(&name, &[16, 32], &q8),
            _ => b.add_q4_k_tensor(&name, &[2, 256], &q4k),
        };
    }
    b
}

fn add_qsa_layer(mut b: GGUFBuilder, layer: usize, omit: Option<&str>) -> GGUFBuilder {
    let f32s = vec![0.75f32; 8];
    let f16 = vec![0x3Cu8; 32];
    let q8: Vec<u8> = (0..544).map(|i| (i ^ 0x33) as u8).collect();
    let q4k: Vec<u8> = (0..288).map(|i| i as u8).collect();
    for &(suf, qt) in &[
        ("attn_q.weight", 12u32),
        ("attn_k.weight", 8),
        ("attn_v.weight", 8),
        ("attn_output.weight", 12),
        ("attn_q_norm.weight", 0),
        ("attn_k_norm.weight", 0),
        ("indexer.q_proj.weight", 1),
        ("indexer.k_proj.weight", 1),
        ("indexer.q_norm.weight", 0),
        ("indexer.k_norm.weight", 0),
    ] {
        if omit == Some(suf) {
            continue;
        }
        let name = format!("blk.{layer}.{suf}");
        b = match qt {
            0 => b.add_f32_tensor(&name, &[8], &f32s),
            1 => b.add_f16_tensor(&name, &[4, 4], &f16),
            8 => b.add_q8_0_tensor(&name, &[16, 32], &q8),
            _ => b.add_q4_k_tensor(&name, &[2, 256], &q4k),
        };
    }
    b
}

fn open_single_shard(
    dir: &TempDirGuard,
    fname: &str,
    b: GGUFBuilder,
    tensor_count: u32,
) -> Qwen4SplitReader {
    let p = dir.0.join(fname);
    let g = b
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", tensor_count);
    fs::write(&p, g.build()).expect("write gguf");
    Qwen4SplitReader::open(&[p]).expect("open split reader")
}

#[test]
fn p2_1_plan_gdn_and_qsa_suffixes_match_exact_dtypes_and_bytes() {
    let dir = TempDirGuard::new("plan_ok");
    let b = add_qsa_layer(add_gdn_layer(GGUFBuilder::new(), 0, None), 1, None);
    let r = open_single_shard(&dir, "layers.gguf", b, 17);

    let gdn = plan_mixer_layer_upload(&r, 0, true).expect("gdn plan");
    assert_eq!(gdn.len(), QWEN4_GDN_SUFFIXES.len());
    let gdn_names: Vec<&str> = gdn.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(gdn_names, QWEN4_GDN_SUFFIXES);
    assert_eq!(gdn[0].1, Qwen4WeightDtype::Q4K);
    assert_eq!(gdn[0].3, 288);
    assert_eq!(gdn[2].1, Qwen4WeightDtype::F32);
    assert_eq!(gdn[4].1, Qwen4WeightDtype::BF16);

    let qsa = plan_mixer_layer_upload(&r, 1, false).expect("qsa plan");
    assert_eq!(qsa.len(), QWEN4_QSA_SUFFIXES.len());
    let qsa_names: Vec<&str> = qsa.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(qsa_names, QWEN4_QSA_SUFFIXES);
    assert_eq!(qsa[0].1, Qwen4WeightDtype::Q4K);
    assert_eq!(qsa[6].1, Qwen4WeightDtype::F16);
    assert_eq!(qsa[9].1, Qwen4WeightDtype::F32);
}

#[test]
fn p2_1_refuses_missing_tensor_and_out_of_range_layer() {
    let dir = TempDirGuard::new("missing");
    let b_gdn = add_gdn_layer(GGUFBuilder::new(), 0, Some("ssm_out.weight"));
    let r_gdn = open_single_shard(&dir, "gdn_miss.gguf", b_gdn, 6);
    let err = plan_mixer_layer_upload(&r_gdn, 0, true).expect_err("missing ssm_out.weight");
    assert!(
        err.to_string().contains("blk.0.ssm_out.weight"),
        "unexpected error: {err}"
    );

    let b_qsa = add_qsa_layer(GGUFBuilder::new(), 1, Some("indexer.k_norm.weight"));
    let r_qsa = open_single_shard(&dir, "qsa_miss.gguf", b_qsa, 9);
    let err2 = plan_mixer_layer_upload(&r_qsa, 1, false).expect_err("missing indexer.k_norm");
    assert!(
        err2.to_string().contains("blk.1.indexer.k_norm.weight"),
        "unexpected error: {err2}"
    );

    assert!(plan_mixer_layer_upload(&r_gdn, 99, true).is_err());
    assert!(plan_mixer_layer_upload(&r_qsa, 99, false).is_err());
}

#[test]
fn p2_1_refuses_unsupported_qtype_in_mixer_layer() {
    let dir = TempDirGuard::new("bad_qt");
    let b = add_gdn_layer(GGUFBuilder::new(), 0, Some("ssm_out.weight")).add_q2_k_tensor(
        "blk.0.ssm_out.weight",
        &[256],
        &vec![0u8; 84],
    );
    let r = open_single_shard(&dir, "bad_q2k.gguf", b, 7);
    let err = plan_mixer_layer_upload(&r, 0, true).expect_err("q2_k must be refused");
    assert!(
        err.to_string().contains("unsupported qtype 10"),
        "unexpected error: {err}"
    );
}

#[test]
fn p2_1_uploads_gdn_and_qsa_layers_to_cuda_and_roundtrips() {
    let mut exec = crate::cuda_executor_or_skip!(0);
    let dir = TempDirGuard::new("cuda_rt");
    let b = add_qsa_layer(add_gdn_layer(GGUFBuilder::new(), 0, None), 1, None);
    let r = open_single_shard(&dir, "cuda_layers.gguf", b, 17);

    let gdn = exec
        .upload_qwen4_mixer_layer(&r, 0, true)
        .expect("upload gdn");
    let Qwen4MixerDeviceWeights::Gdn(gdn_map) = gdn else {
        panic!("expected Gdn variant");
    };
    assert_eq!(gdn_map.len(), QWEN4_GDN_SUFFIXES.len());
    let mut got = vec![0u8; 544];
    gdn_map["ssm_out.weight"]
        .buf
        .copy_to_host(&mut got)
        .expect("d2h gdn");
    let want: Vec<u8> = (0..544).map(|i| (i ^ 0xA5) as u8).collect();
    assert_eq!(got, want);

    let qsa = exec
        .upload_qwen4_mixer_layer(&r, 1, false)
        .expect("upload qsa");
    let Qwen4MixerDeviceWeights::Qsa(qsa_map) = qsa else {
        panic!("expected Qsa variant");
    };
    assert_eq!(qsa_map.len(), QWEN4_QSA_SUFFIXES.len());
    assert!(exec.upload_qwen4_mixer_layer(&r, 99, true).is_err());
}
