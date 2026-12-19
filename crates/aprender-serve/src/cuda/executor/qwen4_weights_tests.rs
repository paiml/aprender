use super::*;
use crate::gguf::test_factory::GGUFBuilder;
use std::fs;

struct Rm(std::path::PathBuf);
impl Drop for Rm {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn validates_all_nine_qwen4_dtypes_and_refuses_bad_specs() {
    use Qwen4WeightDtype::*;
    let c = |q, d: &[u64], l, w| assert_eq!(validate_tensor_spec("t", q, d, l).ok(), w);
    // Refusals: unsupported qtype, overflow, zero dim, unaligned ne0, wrong byte_len
    c(10, &[256], 84, None);
    c(19, &[256], 50, None);
    c(99, &[256], 256, None);
    c(0, &[], 0, None);
    c(0, &[u64::MAX, 4], 16, None);
    c(0, &[0, 4], 0, None);
    c(8, &[33], 34, None);
    c(13, &[255], 176, None);
    c(23, &[256], 135, None);
    c(8, &[64], 67, None);
    // Accepted: all 9 native Qwen4 dtypes
    c(0, &[4], 16, Some((F32, 16)));
    c(1, &[4, 8], 64, Some((F16, 64)));
    c(8, &[2, 32], 68, Some((Q8_0, 68)));
    c(12, &[2, 256], 288, Some((Q4K, 288)));
    c(13, &[2, 256], 352, Some((Q5K, 352)));
    c(14, &[2, 256], 420, Some((Q6K, 420)));
    c(20, &[2, 32], 36, Some((IQ4NL, 36)));
    c(23, &[2, 256], 272, Some((IQ4XS, 272)));
    c(30, &[4, 8], 64, Some((BF16, 64)));
}

#[test]
fn uploads_hc_moe_layer_from_two_shard_synthetic_gguf_and_roundtrips() {
    let mut exec = crate::cuda_executor_or_skip!(0);
    let dir = Rm(std::env::temp_dir().join(format!("q4w_hc_{}", std::process::id())));
    fs::create_dir_all(&dir.0).expect("mkdir");
    let (f32s, h16) = (vec![1.5f32; 8], vec![0x3Cu8; 32]);
    let q8: Vec<u8> = (0..544).map(|i| (i ^ 0x5A) as u8).collect();
    let q4k: Vec<u8> = (0..288).map(|i| i as u8).collect();
    let wr = |n: u32, b: GGUFBuilder| {
        let p = dir.0.join(format!("s{n}.gguf"));
        let g = b.add_u32("split.no", n).add_u32("split.count", 2);
        fs::write(&p, g.add_u32("split.tensors.count", 15).build()).unwrap();
        p
    };
    let mut b0 = GGUFBuilder::new();
    for spec in "hc_attn_norm:0 hc_ffn_norm:0 ffn_gate_inp:0 ffn_gate_inp_shexp:0 hc_attn_up:30 hc_ffn_up:30 ffn_down_shexp:30 hc_attn_down_inject:1 hc_ffn_down_inject:1 ffn_gate_exps:8 ffn_down_exps:8 ffn_up_shexp:8 ffn_up_exps:12 ffn_gate_shexp:12".split_whitespace() {
        let (s, q) = spec.split_once(':').unwrap();
        let n = format!("blk.0.{s}.weight");
        b0 = match q {
            "0" => b0.add_f32_tensor(&n, &[8], &f32s),
            "30" => b0.add_bf16_tensor(&n, &[2, 8], &h16),
            "1" => b0.add_f16_tensor(&n, &[4, 4], &h16),
            "8" => b0.add_q8_0_tensor(&n, &[16, 32], &q8),
            _ => b0.add_q4_k_tensor(&n, &[2, 256], &q4k),
        };
    }
    let b1 = GGUFBuilder::new().add_q8_0_tensor("per_layer_token_embd.weight", &[16, 32], &q8);
    let r = Qwen4SplitReader::open(&[wr(0, b0), wr(1, b1)]).expect("open");
    assert!(upload_qwen4_hc_moe_layer(&mut exec, &r, 99).is_err());
    let w = upload_qwen4_hc_moe_layer(&mut exec, &r, 0).expect("upload");
    let c = upload_chunked(&exec, &r, "blk.0.ffn_gate_shexp.weight", 64).expect("chunked");
    let t8 = &w.tensors["ffn_down_exps.weight"];
    use Qwen4WeightDtype::*;
    assert_eq!((w.tensors.len(), t8.dtype, c.dtype), (14, Q8_0, Q4K));
    assert_eq!(t8.dims, [16, 32]);
    for (buf, want) in [(&t8.buf, &q8), (&c.buf, &q4k)] {
        let mut got = vec![0u8; want.len()];
        buf.copy_to_host(&mut got).expect("d2h");
        assert_eq!(&got, want);
    }
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend((s.len() as u64).to_le_bytes());
    buf.extend(s.as_bytes());
}

fn block_bytes(qtype: u32, row_major: &[u64]) -> u64 {
    let (blk, bsz): (u64, u64) = match qtype {
        0 => (1, 4),
        1 | 30 => (1, 2),
        8 => (32, 34),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        20 => (32, 18),
        23 => (256, 136),
        _ => unreachable!(),
    };
    let ne0 = *row_major.last().unwrap();
    row_major[..row_major.len() - 1].iter().product::<u64>() * (ne0 / blk) * bsz
}

fn build_3block_kv(n_tensors: u32) -> (Vec<u8>, u64) {
    let (mut kv, mut n_kv) = (Vec::new(), 0u64);
    push_str(&mut kv, "general.architecture");
    kv.extend(8u32.to_le_bytes());
    push_str(&mut kv, "qwen4exp");
    n_kv += 1;
    for (k, v) in [
        ("split.no", 0u32),
        ("split.count", 1),
        ("split.tensors.count", n_tensors),
        ("qwen4exp.block_count", 3),
        ("qwen4exp.nextn_predict_layers", 1),
        ("qwen4exp.embedding_length", 256),
        ("qwen4exp.attention.head_count", 4),
        ("qwen4exp.attention.head_count_kv", 1),
        ("qwen4exp.attention.key_length", 64),
        ("qwen4exp.attention.value_length", 64),
        ("qwen4exp.expert_count", 2),
        ("qwen4exp.expert_used_count", 1),
        ("qwen4exp.expert_feed_forward_length", 64),
        ("qwen4exp.expert_shared_feed_forward_length", 64),
        ("qwen4exp.ssm.conv_kernel", 4),
        ("qwen4exp.ssm.inner_size", 64),
        ("qwen4exp.ssm.state_size", 16),
        ("qwen4exp.ssm.time_step_rank", 4),
        ("qwen4exp.ssm.group_count", 2),
        ("qwen4exp.hyper_connection.count", 2),
        ("qwen4exp.hyper_connection.low_rank", 4),
        ("qwen4exp.attention.indexer.head_count", 2),
        ("qwen4exp.attention.indexer.key_length", 16),
        ("qwen4exp.attention.indexer.top_k", 8),
        ("qwen4exp.embedding_length_per_layer_input", 4),
        ("qwen4exp.ple.ngram_size", 3),
        ("qwen4exp.ple.heads_per_ngram", 2),
        ("qwen4exp.ple.conv_kernel", 2),
        ("qwen4exp.ple.eos_token_id", 7),
    ] {
        push_str(&mut kv, k);
        kv.extend(4u32.to_le_bytes());
        kv.extend(v.to_le_bytes());
        n_kv += 1;
    }
    for (k, vals) in [
        ("qwen4exp.attention.recurrent_layers", &[1u32, 0, 0][..]),
        ("qwen4exp.ple.layers", &[0u32][..]),
    ] {
        push_str(&mut kv, k);
        kv.extend([9u32, 4].into_iter().flat_map(u32::to_le_bytes));
        kv.extend((vals.len() as u64).to_le_bytes());
        kv.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
        n_kv += 1;
    }
    for (k, vals) in [
        ("qwen4exp.ple.layer_multipliers", &[101u64, 211, 307][..]),
        ("qwen4exp.ple.head_vocab_sizes", &[9u64, 9, 9, 9][..]),
        ("qwen4exp.ple.head_offsets", &[0u64, 9, 18, 27][..]),
    ] {
        push_str(&mut kv, k);
        kv.extend([9u32, 10].into_iter().flat_map(u32::to_le_bytes));
        kv.extend((vals.len() as u64).to_le_bytes());
        kv.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
        n_kv += 1;
    }
    (kv, n_kv)
}

fn serialize_gguf(path: &std::path::Path, tensors: &[(String, Vec<u64>, u32, Vec<u8>)]) {
    let (kv, n_kv) = build_3block_kv(tensors.len() as u32);
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend(n_kv.to_le_bytes());
    out.extend_from_slice(&kv);
    let mut off = 0u64;
    for (name, dims, qt, data) in tensors {
        push_str(&mut out, name);
        out.extend((dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend(d.to_le_bytes());
        }
        out.extend(qt.to_le_bytes());
        out.extend(off.to_le_bytes());
        off += ((data.len() as u64) + 31) & !31;
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for (_, _, _, data) in tensors {
        out.extend_from_slice(data);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }
    fs::write(path, out).expect("write 3block gguf");
}

fn write_mixed_dtype_3block_gguf(path: &std::path::Path, omit_nextn_eh: bool) {
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut add = |name: &str, row_major: &[u64], qtype: u32, seed: u8| {
        if omit_nextn_eh && name == "blk.2.nextn.eh_proj.weight" {
            return;
        }
        let (_, nbytes) =
            validate_tensor_spec(name, qtype, row_major, block_bytes(qtype, row_major)).unwrap();
        let data: Vec<u8> = (0..nbytes)
            .map(|i| ((i as u8).wrapping_mul(7)).wrapping_add(seed))
            .collect();
        let ggml_dims: Vec<u64> = row_major.iter().rev().copied().collect();
        tensors.push((name.to_string(), ggml_dims, qtype, data));
    };

    // Globals with Q5_K, Q8_0, F32, BF16
    add("token_embd.weight", &[8, 256], 13, 1);
    add("output.weight", &[8, 256], 8, 2);
    add("output_hc_norm.weight", &[16], 0, 3);
    add("output_hc_down.weight", &[4, 32], 8, 4);
    add("output_hc_up.weight", &[4, 32], 30, 5);

    for il in 0..3usize {
        let s = (il as u8 + 1) * 10;
        for (suf, qt, dims) in [
            ("hc_attn_norm.weight", 0u32, &[16u64][..]),
            ("hc_attn_down_inject.weight", 8, &[2, 32]),
            ("hc_attn_up.weight", 13, &[1, 256]),
            ("hc_ffn_norm.weight", 0, &[16]),
            ("hc_ffn_down_inject.weight", 8, &[2, 32]),
            ("hc_ffn_up.weight", 14, &[1, 256]),
            ("ffn_gate_inp.weight", 0, &[4, 8]),
            ("ffn_gate_exps.weight", 23, &[2, 1, 256]),
            ("ffn_up_exps.weight", 23, &[2, 1, 256]),
            ("ffn_down_exps.weight", 13, &[2, 1, 256]),
            ("ffn_gate_shexp.weight", 12, &[1, 256]),
            ("ffn_up_shexp.weight", 8, &[1, 32]),
            ("ffn_down_shexp.weight", 14, &[1, 256]),
            ("ffn_gate_inp_shexp.weight", 0, &[8]),
        ] {
            add(&format!("blk.{il}.{suf}"), dims, qt, s);
        }
        if il == 0 {
            for (suf, qt, dims) in [
                ("attn_qkv_gate.weight", 8u32, &[2u64, 32][..]),
                ("ssm_beta_alpha.weight", 8, &[2, 32]),
                ("ssm_dt.bias", 0, &[4]),
                ("ssm_a", 0, &[4]),
                ("ssm_conv1d.weight", 0, &[4, 4]),
                ("ssm_norm.weight", 0, &[4]),
                ("ssm_out.weight", 8, &[2, 32]),
                ("ple_key.weight", 30, &[4, 8]),
                ("ple_value.weight", 30, &[4, 8]),
                ("ple_norm_key.weight", 0, &[8]),
                ("ple_norm_query.weight", 0, &[8]),
                ("ple_norm_conv.weight", 0, &[8]),
                ("ple_conv1d.weight", 1, &[4, 8]),
            ] {
                add(&format!("blk.0.{suf}"), dims, qt, s + 1);
            }
        } else {
            for (suf, qt, dims) in [
                ("attn_q.weight", 13u32, &[1u64, 256][..]),
                ("attn_k.weight", 8, &[1, 32]),
                ("attn_v.weight", 8, &[1, 32]),
                ("attn_output.weight", 13, &[1, 256]),
                ("attn_q_norm.weight", 0, &[4]),
                ("attn_k_norm.weight", 0, &[4]),
                ("indexer.q_proj.weight", 30, &[4, 8]),
                ("indexer.k_proj.weight", 30, &[4, 8]),
                ("indexer.q_norm.weight", 0, &[4]),
                ("indexer.k_norm.weight", 0, &[4]),
            ] {
                add(&format!("blk.{il}.{suf}"), dims, qt, s + 2);
            }
        }
    }
    for (suf, qt, dims) in [
        ("nextn.enorm.weight", 0u32, &[8u64][..]),
        ("nextn.hnorm.weight", 0, &[16]),
        ("nextn.eh_proj.weight", 13, &[2, 256]),
        ("nextn.hc_head_norm.weight", 0, &[16]),
        ("nextn.hc_head_down.weight", 13, &[1, 256]),
        ("nextn.hc_head_up.weight", 13, &[1, 256]),
    ] {
        add(&format!("blk.2.{suf}"), dims, qt, 77);
    }

    serialize_gguf(path, &tensors);
}

#[test]
fn uploads_full_3block_qwen4_model_with_mixed_dtypes_and_mtp_roundtrip() {
    let mut exec = crate::cuda_executor_or_skip!(0);
    let dir = Rm(std::env::temp_dir().join(format!("q4w_model_{}", std::process::id())));
    fs::create_dir_all(&dir.0).expect("mkdir");
    let full_path = dir.0.join("full.gguf");
    let bad_path = dir.0.join("missing_nextn.gguf");
    write_mixed_dtype_3block_gguf(&full_path, false);
    write_mixed_dtype_3block_gguf(&bad_path, true);

    let r = Qwen4SplitReader::open(&[&full_path]).expect("open full");
    let with_mtp = upload_qwen4_model(&mut exec, &r, true).expect("upload with mtp");
    assert_eq!(with_mtp.blocks.len(), 2);
    assert_eq!(with_mtp.blocks[0].kind, Qwen4BlockKind::Gdn);
    assert_eq!(with_mtp.blocks[1].kind, Qwen4BlockKind::Qsa);
    assert!(with_mtp.blocks[0].tensors.contains_key("ple_conv1d.weight"));
    let mtp = with_mtp.mtp_block.as_ref().expect("mtp block uploaded");
    assert_eq!((mtp.layer, mtp.kind), (2, Qwen4BlockKind::Mtp));
    assert_eq!(
        mtp.tensors["nextn.eh_proj.weight"].dtype,
        Qwen4WeightDtype::Q5K
    );
    assert_eq!(
        with_mtp.blocks[0].tensors["ffn_gate_exps.weight"].dtype,
        Qwen4WeightDtype::IQ4XS
    );
    assert_eq!(
        with_mtp.blocks[0].tensors["hc_ffn_up.weight"].dtype,
        Qwen4WeightDtype::Q6K
    );

    // Byte-exact D2H roundtrip on Q5_K MTP tensor and IQ4_XS MoE tensor
    for (dev_t, name) in [
        (
            &mtp.tensors["nextn.eh_proj.weight"],
            "blk.2.nextn.eh_proj.weight",
        ),
        (
            &with_mtp.blocks[0].tensors["ffn_gate_exps.weight"],
            "blk.0.ffn_gate_exps.weight",
        ),
    ] {
        let want = r.read_tensor_bytes(name).expect("read");
        let mut got = vec![0u8; want.len()];
        dev_t.buf.copy_to_host(&mut got).expect("d2h");
        assert_eq!(got, want, "D2H mismatch on {name}");
    }

    let no_mtp = upload_qwen4_model(&mut exec, &r, false).expect("upload without mtp");
    assert!(no_mtp.mtp_block.is_none());
    assert!(with_mtp.total_device_bytes > no_mtp.total_device_bytes);

    let r_bad = Qwen4SplitReader::open(&[&bad_path]).expect("open bad");
    let err = upload_qwen4_model(&mut exec, &r_bad, true)
        .err()
        .expect("must fail closed");
    assert!(
        err.to_string().contains("blk.2.nextn.eh_proj.weight"),
        "got: {err}"
    );
}

#[test]
fn upload_chunked_allocates_device_buffer_and_roundtrips_multi_chunk() {
    let exec = crate::cuda_executor_or_skip!(0);
    let dir = Rm(std::env::temp_dir().join(format!("q4w_dev_{}", std::process::id())));
    fs::create_dir_all(&dir.0).expect("mkdir");
    let path = dir.0.join("s0.gguf");
    let data: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 4.0).collect();
    let raw = GGUFBuilder::new()
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", 1)
        .add_f32_tensor("token_embd.weight", &[8, 8], &data)
        .build();
    fs::write(&path, raw).expect("write");
    let r = Qwen4SplitReader::open(&[&path]).expect("open");
    // Step = 64 bytes forces 4 chunked H2D copies into the cuMemAlloc device buffer.
    let dev = upload_chunked(&exec, &r, "token_embd.weight", 64).expect("upload_chunked");
    assert_ne!(dev.buf.as_ptr(), 0);
    assert_eq!(dev.buf.len(), 256);
    let want = r.read_tensor_bytes("token_embd.weight").expect("read");
    let mut got = vec![0u8; want.len()];
    dev.buf.copy_to_host(&mut got).expect("d2h");
    assert_eq!(got, want);
}
