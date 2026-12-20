use super::*;
use std::path::PathBuf;

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend((s.len() as u64).to_le_bytes());
    buf.extend(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    push_str(buf, k);
    buf.extend(8u32.to_le_bytes()); // GGUF_TYPE_STRING
    push_str(buf, v);
}

fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    push_str(buf, k);
    buf.extend(4u32.to_le_bytes()); // GGUF_TYPE_UINT32
    buf.extend(v.to_le_bytes());
}

fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    push_str(buf, k);
    buf.extend(6u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
    buf.extend(v.to_le_bytes());
}

fn push_kv_u32_arr(buf: &mut Vec<u8>, k: &str, vals: &[u32]) {
    push_str(buf, k);
    buf.extend(9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
    buf.extend(4u32.to_le_bytes()); // elem = UINT32
    buf.extend((vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend(v.to_le_bytes());
    }
}

fn push_kv_u64_arr(buf: &mut Vec<u8>, k: &str, vals: &[u64]) {
    push_str(buf, k);
    buf.extend([9u32, 10].into_iter().flat_map(u32::to_le_bytes)); // ARRAY of UINT64
    buf.extend((vals.len() as u64).to_le_bytes());
    buf.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
}

fn f32_bytes(len: usize, seed: usize, scale: f32, bias: f32) -> Vec<u8> {
    (0..len)
        .flat_map(|i| {
            let v = (((i * 13 + seed * 7 + 3) % 17) as f32 - 8.0) * scale + bias;
            v.to_le_bytes()
        })
        .collect()
}

/// Writes a minimal valid 2-layer hybrid (layer 0 GDN + layer 1 QSA) `qwen4exp` GGUF file.
fn write_tiny_qwen4_gguf(path: &Path, with_ple: bool) {
    let (vocab, h, hc, lr) = (16usize, 8usize, 2usize, 4usize);
    let (nh, nkv, hd, idh, inh) = (2usize, 1usize, 4usize, 4usize, 2usize);
    let (nk, nv, dk, dv, ck) = (1usize, 2usize, 4usize, 4usize, 3usize);
    let (n_exp, ff) = (2usize, 4usize);
    let ch = hc * h;
    let gdn_qkv = 2 * nk * dk + nv * dv;
    let gdn_qkvz = gdn_qkv + nv * dv;

    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut add = |name: &str, row_major: &[usize], seed: usize, scale: f32, bias: f32| {
        let count: usize = row_major.iter().product();
        // GGUF stores dims in ggml order (innermost first), reversed by parser to row-major.
        let ggml_dims: Vec<u64> = row_major.iter().rev().map(|&d| d as u64).collect();
        tensors.push((
            name.to_string(),
            ggml_dims,
            f32_bytes(count, seed, scale, bias),
        ));
    };

    // Global tensors
    add("token_embd.weight", &[vocab, h], 1, 0.05, 0.0);
    add("output_hc_norm.weight", &[ch], 2, 0.01, 1.0);
    add("output_hc_down.weight", &[lr, ch], 3, 0.05, 0.0);
    add("output_hc_up.weight", &[ch, lr], 4, 0.05, 0.0);
    add("output.weight", &[vocab, h], 5, 0.05, 0.0);

    for il in 0..2usize {
        let base = (il + 1) * 100;
        for kind in ["hc_attn", "hc_ffn"] {
            add(
                &format!("blk.{il}.{kind}_norm.weight"),
                &[ch],
                base + 1,
                0.01,
                1.0,
            );
            add(
                &format!("blk.{il}.{kind}_down_inject.weight"),
                &[lr + hc, ch],
                base + 2,
                0.04,
                0.0,
            );
            add(
                &format!("blk.{il}.{kind}_up.weight"),
                &[ch, lr],
                base + 3,
                0.04,
                0.0,
            );
        }
        if il == 0 {
            // GDN layer
            add(
                "blk.0.attn_qkv_gate.weight",
                &[gdn_qkvz, h],
                base + 10,
                0.04,
                0.0,
            );
            add(
                "blk.0.ssm_beta_alpha.weight",
                &[2 * nv, h],
                base + 11,
                0.04,
                0.0,
            );
            add("blk.0.ssm_dt.bias", &[nv], base + 12, 0.01, 0.1);
            add("blk.0.ssm_a", &[nv], base + 13, 0.01, -0.5);
            add(
                "blk.0.ssm_conv1d.weight",
                &[gdn_qkv, ck],
                base + 14,
                0.04,
                0.0,
            );
            add("blk.0.ssm_norm.weight", &[dv], base + 15, 0.01, 1.0);
            add("blk.0.ssm_out.weight", &[h, nv * dv], base + 16, 0.04, 0.0);
        } else {
            // QSA layer
            add(
                "blk.1.attn_q.weight",
                &[2 * nh * hd, h],
                base + 20,
                0.04,
                0.0,
            );
            add("blk.1.attn_k.weight", &[nkv * hd, h], base + 21, 0.04, 0.0);
            add("blk.1.attn_v.weight", &[nkv * hd, h], base + 22, 0.04, 0.0);
            add(
                "blk.1.attn_output.weight",
                &[h, nh * hd],
                base + 23,
                0.04,
                0.0,
            );
            add(
                "blk.1.indexer.q_proj.weight",
                &[inh * idh, h],
                base + 24,
                0.04,
                0.0,
            );
            add(
                "blk.1.indexer.k_proj.weight",
                &[idh, h],
                base + 25,
                0.04,
                0.0,
            );
            add("blk.1.attn_q_norm.weight", &[hd], base + 26, 0.01, 1.0);
            add("blk.1.attn_k_norm.weight", &[hd], base + 27, 0.01, 1.0);
            add("blk.1.indexer.q_norm.weight", &[idh], base + 28, 0.01, 1.0);
            add("blk.1.indexer.k_norm.weight", &[idh], base + 29, 0.01, 1.0);
        }
        // MoE
        add(
            &format!("blk.{il}.ffn_gate_inp.weight"),
            &[n_exp, h],
            base + 30,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_exps.weight"),
            &[n_exp, ff, h],
            base + 31,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_up_exps.weight"),
            &[n_exp, ff, h],
            base + 32,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_down_exps.weight"),
            &[n_exp, h, ff],
            base + 33,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            &[ff, h],
            base + 34,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_up_shexp.weight"),
            &[ff, h],
            base + 35,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_down_shexp.weight"),
            &[h, ff],
            base + 36,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[1, h],
            base + 37,
            0.04,
            0.0,
        );
    }

    if with_ple {
        add("per_layer_token_embd.weight", &[36, 4], 901, 0.05, 0.0);
        add("blk.0.ple_key.weight", &[ch, 16], 902, 0.04, 0.0);
        add("blk.0.ple_value.weight", &[h, 16], 903, 0.04, 0.0);
        add("blk.0.ple_norm_key.weight", &[ch], 904, 0.01, 1.0);
        add("blk.0.ple_norm_query.weight", &[ch], 905, 0.01, 1.0);
        add("blk.0.ple_norm_conv.weight", &[ch], 906, 0.01, 1.0);
        add("blk.0.ple_conv1d.weight", &[ch, 2], 907, 0.04, 0.0);
    }

    let u32_kvs: &[(&str, u32)] = &[
        ("qwen4exp.block_count", 2),
        ("qwen4exp.embedding_length", h as u32),
        ("qwen4exp.attention.head_count", nh as u32),
        ("qwen4exp.attention.head_count_kv", nkv as u32),
        ("qwen4exp.attention.key_length", hd as u32),
        ("qwen4exp.attention.value_length", hd as u32),
        ("qwen4exp.rope.dimension_count", 4),
        ("qwen4exp.expert_count", n_exp as u32),
        ("qwen4exp.expert_used_count", 1),
        ("qwen4exp.expert_feed_forward_length", ff as u32),
        ("qwen4exp.expert_shared_feed_forward_length", ff as u32),
        ("qwen4exp.ssm.conv_kernel", ck as u32),
        ("qwen4exp.ssm.inner_size", (nv * dv) as u32),
        ("qwen4exp.ssm.state_size", dk as u32),
        ("qwen4exp.ssm.time_step_rank", nv as u32),
        ("qwen4exp.ssm.group_count", nk as u32),
        ("qwen4exp.hyper_connection.count", hc as u32),
        ("qwen4exp.hyper_connection.low_rank", lr as u32),
        ("qwen4exp.attention.indexer.head_count", inh as u32),
        ("qwen4exp.attention.indexer.key_length", idh as u32),
        ("qwen4exp.attention.indexer.top_k", 4),
        ("qwen4exp.full_attention_interval", 2),
    ];
    let kv_count = 1 + 2 + 1 + 3 + u32_kvs.len() + if with_ple { 9 } else { 0 };

    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kv_count as u64).to_le_bytes());
    push_kv_str(&mut b, "general.architecture", "qwen4exp");
    push_kv_u32(&mut b, "split.no", 0);
    push_kv_u32(&mut b, "split.count", 1);
    push_kv_u32(&mut b, "split.tensors.count", tensors.len() as u32);
    push_kv_f32(&mut b, "qwen4exp.rope.freq_base", 1_000_000.0);
    push_kv_f32(&mut b, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_u32_arr(&mut b, "qwen4exp.attention.compress_ratios", &[0, 2]);
    for &(k, v) in u32_kvs {
        push_kv_u32(&mut b, k, v);
    }
    if with_ple {
        // Real Qwen4-35B-A3B GGUFs omit `qwen4exp.ple.seed` and supply explicit hash arrays.
        for (k, v) in [
            ("ngram_size", 3),
            ("heads_per_ngram", 2),
            ("conv_kernel", 2),
            ("eos_token_id", 0),
        ] {
            push_kv_u32(&mut b, &format!("qwen4exp.ple.{k}"), v);
        }
        push_kv_u32(&mut b, "qwen4exp.embedding_length_per_layer_input", 4);
        push_kv_u32_arr(&mut b, "qwen4exp.ple.layers", &[0]);
        push_kv_u64_arr(
            &mut b,
            "qwen4exp.ple.layer_multipliers",
            &[10007, 20011, 30013],
        );
        push_kv_u64_arr(&mut b, "qwen4exp.ple.head_vocab_sizes", &[5, 7, 11, 13]);
        push_kv_u64_arr(&mut b, "qwen4exp.ple.head_offsets", &[0, 5, 12, 23]);
    }

    let (mut off, mut offs) = (0usize, Vec::with_capacity(tensors.len()));
    for (name, dims, data) in &tensors {
        off = off.div_ceil(32) * 32;
        offs.push(off);
        push_str(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for &d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(GGUF_TYPE_F32.to_le_bytes());
        b.extend((off as u64).to_le_bytes());
        off += data.len();
    }
    let data_start = b.len().div_ceil(32) * 32;
    for ((_, _, data), o) in tensors.iter().zip(offs) {
        b.resize(data_start + o, 0);
        b.extend(data);
    }
    std::fs::write(path, b).expect("write tiny qwen4 gguf");
}

fn fixture_path(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qwen4-cpu-runner-{}-{tag}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let p = dir.join("tiny-qwen4.gguf");
    write_tiny_qwen4_gguf(&p, false);
    p
}

#[test]
fn open_forward_reset_and_greedy_generate() {
    let p = fixture_path("e2e");
    let mut runner = Qwen4CpuRunner::open(&p, 16).expect("open tiny qwen4 gguf");
    assert_eq!(runner.config().meta.n_layer, 2);
    assert_eq!(runner.config().meta.n_vocab, 16);
    assert!(runner.reader().tensor_count() > 20);

    let l0 = runner.forward_token(0).expect("forward token 0");
    assert_eq!(l0.len(), 16);
    assert!(l0.iter().all(|v| v.is_finite()));

    let l1 = runner.forward_token(3).expect("forward token 3");
    assert_eq!(l1.len(), 16);
    assert_ne!(l0, l1, "second token must produce distinct logits");

    // Reset must restore bit-identical cold-state output.
    runner.reset();
    let l0_after = runner
        .forward_token(0)
        .expect("forward token 0 after reset");
    assert_eq!(l0, l0_after, "reset must reproduce exact cold logits");

    // Greedy generation.
    runner.reset();
    let gen = runner
        .generate_greedy(&[0, 1], 3, None)
        .expect("greedy generate 3 tokens");
    assert_eq!(gen.len(), 3);
    assert!(gen.iter().all(|&t| t < 16));

    // EOS stops early on first generated token.
    runner.reset();
    let eos = gen[0];
    let gen_eos = runner
        .generate_greedy(&[0, 1], 4, Some(eos))
        .expect("greedy generate with eos");
    assert_eq!(gen_eos, vec![eos]);

    let _ = std::fs::remove_dir_all(p.parent().expect("fixture dir"));
}

#[test]
fn refuses_missing_file_invalid_token_empty_prompt_and_ctx_overflow() {
    let missing = std::env::temp_dir().join("does-not-exist-qwen4-runner.gguf");
    assert!(Qwen4CpuRunner::open(&missing, 8).is_err());

    let p = fixture_path("err");
    let mut runner = Qwen4CpuRunner::open(&p, 1).expect("open with max_ctx=1");

    // Empty prompt refused.
    let e_empty = runner
        .generate_greedy(&[], 2, None)
        .expect_err("empty prompt must fail");
    assert!(e_empty.contains("empty"));

    // Out-of-range token_id refused before advancing position.
    let e_tok = runner.forward_token(16).expect_err("oob token must fail");
    assert!(e_tok.contains("out of range"));

    // First valid token succeeds; second hits max_ctx=1 limit.
    let _ = runner.forward_token(0).expect("token at pos 0");
    let e_ctx = runner
        .forward_token(1)
        .expect_err("pos 1 must exceed max_ctx=1");
    assert!(e_ctx.contains("context limit"));

    let _ = std::fs::remove_dir_all(p.parent().expect("fixture dir"));
}

#[test]
fn generate_greedy_resets_between_back_to_back_calls() {
    let p = fixture_path("back-to-back");
    let mut runner = Qwen4CpuRunner::open(&p, 16).expect("open tiny qwen4 gguf");
    let first = runner
        .generate_greedy(&[0, 1], 3, None)
        .expect("first generate_greedy");
    let second = runner
        .generate_greedy(&[0, 1], 3, None)
        .expect("second generate_greedy without manual reset");
    assert_eq!(
        first, second,
        "back-to-back generate_greedy calls must reset KV/recurrent state"
    );
    let _ = std::fs::remove_dir_all(p.parent().expect("fixture dir"));
}

#[test]
fn qexperts_overflow_fails_closed() {
    let err = QExperts::new(
        "blk.0.ffn_gate_exps.weight",
        GGUF_TYPE_F32,
        &[u64::MAX, 2, 4],
        &[],
    )
    .expect_err("u64::MAX * 2 must fail closed on overflow");
    assert!(err.contains("overflow"), "{err}");
}

#[cfg(unix)]
#[test]
fn shard_discovery_refuses_symlink_shard_and_dir() {
    use crate::gguf::shard_discovery::discover_gguf_shards;
    let base = std::env::temp_dir().join(format!("qwen4-shard-sym-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let real_dir = base.join("real");
    std::fs::create_dir_all(&real_dir).expect("mkdir real");
    let s1 = real_dir.join("m-00001-of-00002.gguf");
    let target = base.join("outside.gguf");
    std::fs::write(&s1, b"GGUF").expect("write s1");
    std::fs::write(&target, b"GGUF").expect("write target");
    std::os::unix::fs::symlink(&target, real_dir.join("m-00002-of-00002.gguf"))
        .expect("symlink shard 2");

    let err_shard = discover_gguf_shards(&s1).expect_err("symlink sibling shard must be refused");
    assert!(err_shard.to_string().contains("symlink"), "{err_shard}");

    let link_dir = base.join("link_dir");
    std::os::unix::fs::symlink(&real_dir, &link_dir).expect("symlink dir");
    let err_dir = discover_gguf_shards(&link_dir.join("m-00001-of-00002.gguf"))
        .expect_err("symlink shard directory must be refused");
    assert!(err_dir.to_string().contains("symlink"), "{err_dir}");

    // Single-file `.gguf` symlinks (e.g. HF cache snapshots) remain supported.
    let single_link = base.join("snapshot-model.gguf");
    std::os::unix::fs::symlink(&target, &single_link).expect("symlink single gguf");
    assert_eq!(
        discover_gguf_shards(&single_link).expect("single-file symlink must pass"),
        vec![single_link]
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
#[rustfmt::skip]
fn ple_loads_without_seed_using_gguf_hash_tables() {
    use crate::qwen4_exp_embed::{ngram_ids_with_tables, PleHashTables};
    let dir = std::env::temp_dir().join(format!("qwen4-cpu-runner-{}-ple", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let p = dir.join("tiny-qwen4-ple.gguf");
    write_tiny_qwen4_gguf(&p, true);
    let mut runner = Qwen4CpuRunner::open(&p, 16).expect("PLE GGUF without ple.seed must load");
    let l0 = runner.forward_token(3).expect("forward token 3");
    let l1 = runner.forward_token(5).expect("forward token 5");
    assert!(l0.iter().all(|v| v.is_finite()) && l0 != l1);
    runner.reset();
    assert_eq!(runner.forward_token(3).expect("after reset"), l0);
    // Exact llama.cpp@0a59041a37 formula: mixed = xor_{j<n} (ctx[j] * mult[j]); mixed % size + off
    let t = PleHashTables { multipliers: vec![10007, 20011, 30013], heads: vec![(5, 0), (7, 5), (11, 12), (13, 23)] };
    let cfg = &runner.ple.as_ref().unwrap().0;
    let got = ngram_ids_with_tables(cfg, &[3, 5, 7], None, &t).unwrap();
    let (m0, m1) = (3u64 * 10007, (5 * 10007) ^ (3 * 20011));
    let (m2a, m2b) = ((7u64 * 10007) ^ (5 * 20011), (7 * 10007) ^ (5 * 20011) ^ (3 * 30013));
    let h = |a: u64, b: u64| [(a % 5), (a % 7 + 5), (b % 11 + 12), (b % 13 + 23)].map(|v| v as i64);
    assert_eq!(got, [h(m0, m0), h(m1, m1), h(m2a, m2b)].concat());
    // Loader-level checks: (1) seeded-only GGUF metadata (no hash arrays) succeeds,
    // (2) longer head_offsets or layer_multipliers fails closed with length mismatch.
    let mut seeded_md = runner.reader().metadata().clone();
    for k in ["qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_vocab_sizes", "qwen4exp.ple.head_offsets"] { seeded_md.remove(k); }
    seeded_md.insert("qwen4exp.ple.seed".into(), GGUFValue::UInt64(42));
    seeded_md.insert("qwen4exp.ple.ngram_vocab_size_base".into(), GGUFValue::UInt64(5));
    assert_eq!(init_ple_from_md(&seeded_md, runner.config(), runner.hc).expect("seeded PLE loads").unwrap().0.seed, 42);
    let mut seeded_hv = runner.reader().metadata().clone();
    for k in ["qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets"] { seeded_hv.remove(k); }
    seeded_hv.insert("qwen4exp.ple.seed".into(), GGUFValue::UInt64(42));
    assert_eq!(init_ple_from_md(&seeded_hv, runner.config(), runner.hc).expect("seeded via head_vocab_sizes[0]").unwrap().0.ngram_vocab_size_base, 5);
    let mut bad_off = runner.reader().metadata().clone();
    bad_off.insert("qwen4exp.ple.head_offsets".into(), GGUFValue::Array(vec![GGUFValue::UInt64(0); 5]));
    assert!(init_ple_from_md(&bad_off, runner.config(), runner.hc).unwrap_err().contains("head_offsets len"));
    let mut bad_mul = runner.reader().metadata().clone();
    bad_mul.insert("qwen4exp.ple.layer_multipliers".into(), GGUFValue::Array(vec![GGUFValue::UInt64(1); 4]));
    assert!(init_ple_from_md(&bad_mul, runner.config(), runner.hc).unwrap_err().contains("!= 3"));
    // FUJ-03 (#9099): omitting both layer_multipliers and qwen4exp.ple.seed defaults to seed=0 instead of crashing.
    let mut no_seed_md = runner.reader().metadata().clone();
    for k in ["qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets", "qwen4exp.ple.seed"] { no_seed_md.remove(k); }
    assert_eq!(init_ple_from_md(&no_seed_md, runner.config(), runner.hc).expect("missing ple.seed defaults to 0").unwrap().0.seed, 0);
    // Corrupt non-u64 qwen4exp.ple.seed still fails closed.
    no_seed_md.insert("qwen4exp.ple.seed".into(), GGUFValue::String("bad".into()));
    assert!(init_ple_from_md(&no_seed_md, runner.config(), runner.hc).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gdn_and_moe_step_dispatch_helpers_match_cpu_and_fail_closed() {
    use crate::gguf::forward_qwen35::{delta_rule_recurrence_gqa, softplus};
    let dir = std::env::temp_dir().join(format!("q4_step_dispatch_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("tiny.gguf");
    write_tiny_qwen4_gguf(&path, false);

    let mut cpu = Qwen4CpuRunner::open(&path, 8).expect("open cpu");
    let mut mock = Qwen4CpuRunner::open(&path, 8).expect("open mock");
    let x = vec![0.15f32; 8];

    // 1. GDN dispatch helper matches CPU qmat_gdn_step when step_fn runs the exact recurrence.
    let cpu_gdn = cpu.run_attn(0, &x).expect("cpu gdn");
    let d = mock.config().layer.gdn;
    let dt_b = mock.f32s("blk.0.ssm_dt.bias").expect("dt");
    let ssm_a = mock.f32s("blk.0.ssm_a").expect("a");
    let mut called = 0usize;
    let mock_gdn = mock
        .run_gdn_with_step(0, &x, |s, q, k, v, al, br| {
            called += 1;
            assert_eq!(
                (q.len(), k.len(), v.len(), al.len(), br.len()),
                (4, 4, 8, 2, 2)
            );
            let beta: Vec<f32> = br.iter().map(|&b| sigmoid(b)).collect();
            let dec: Vec<f32> = (0..d.num_v_heads)
                .map(|i| softplus(al[i] + dt_b[i]) * ssm_a[i])
                .collect();
            let mut o = vec![0.0f32; 8];
            let g = es(s.state.gdn_mut(0))?;
            delta_rule_recurrence_gqa(
                q,
                k,
                v,
                &beta,
                &dec,
                &mut g.recurrent,
                &mut o,
                d.num_k_heads,
                d.head_k_dim,
                d.num_v_heads,
                d.head_v_dim,
            );
            Ok(o)
        })
        .expect("mock gdn");
    assert_eq!(called, 1);
    let max_err = cpu_gdn
        .iter()
        .zip(&mock_gdn)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-5, "gdn dispatch max_err={max_err}");

    // GDN error leaves conv_ring unmodified.
    let conv_before = mock.state.gdn_mut(0).expect("gdn").conv_ring.clone();
    let err = mock
        .run_gdn_with_step(0, &x, |_, _, _, _, _, _| Err("boom".into()))
        .expect_err("gdn step error must propagate");
    assert_eq!(err, "boom");
    assert_eq!(mock.state.gdn_mut(0).expect("gdn").conv_ring, conv_before);

    // 2. MoE dispatch helper computes exact argmax routed id, shared hidden, and sigmoid gate, and fails closed.
    let router_m = mock.rl(0, "ffn_gate_inp.weight ffn_gate_shexp.weight ffn_up_shexp.weight ffn_gate_inp_shexp.weight").expect("moe weights");
    let r_logits = qm(&router_m[0]).expect("r").matvec(&x).expect("rmv");
    let exp_id = r_logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .expect("non-empty router");
    let exp_sh_g = qm(&router_m[1]).expect("sg").matvec(&x).expect("sgmv");
    let exp_sh_u = qm(&router_m[2]).expect("su").matvec(&x).expect("sumv");
    let exp_sh_h: Vec<f32> = exp_sh_g
        .into_iter()
        .zip(exp_sh_u)
        .map(|(a, b)| silu(a) * b)
        .collect();
    let exp_sg = sigmoid(qm(&router_m[3]).expect("sgi").matvec(&x).expect("sgimv")[0]);
    let mut moe_called = 0usize;
    let moe_out = mock
        .run_moe_with_step(0, &x, |_, ids, wts, sh_h, sg| {
            moe_called += 1;
            assert_eq!(ids, &[exp_id], "routed id must match router argmax");
            assert_eq!(wts.len(), 1);
            assert_eq!(
                sh_h,
                exp_sh_h.as_slice(),
                "shared hidden must match silu(gate)*up"
            );
            assert!(
                (sg - exp_sg).abs() < 1e-6,
                "shared gate mismatch: {sg} vs {exp_sg}"
            );
            Ok(x.iter()
                .enumerate()
                .map(|(i, &v)| v * sg + sh_h[i % sh_h.len()])
                .collect())
        })
        .expect("mock moe");
    assert_eq!(moe_called, 1);
    let exp_out: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| v * exp_sg + exp_sh_h[i % exp_sh_h.len()])
        .collect();
    assert_eq!(moe_out, exp_out);

    let moe_err = mock
        .run_moe_with_step(0, &x, |_, _, _, _, _| Err("moe boom".into()))
        .expect_err("moe step error must propagate");
    assert_eq!(moe_err, "moe boom");
    let nan_err = mock
        .run_moe_with_step(0, &x, |_, _, _, _, _| Ok(vec![f32::NAN; 8]))
        .expect_err("non-finite moe output must fail closed");
    assert!(nan_err.contains("non-finite"), "{nan_err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn forward_token_and_generate_greedy_dispatch_through_live_runner_accel_path() {
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct Counts {
        gdn: usize,
        qsa: usize,
        moe: usize,
        resets: usize,
    }
    struct MockAccel {
        moe_ok: bool,
        fail_reset: bool,
        counts: Rc<RefCell<Counts>>,
    }
    impl Qwen4LayerAccel for MockAccel {
        fn supports_moe_gpu(&self, _il: usize) -> bool {
            self.moe_ok
        }
        fn step_gdn_state_gpu(
            &mut self,
            il: usize,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            al: &[f32],
            br: &[f32],
        ) -> OpResult<Vec<f32>> {
            assert_eq!(il, 0);
            assert_eq!(
                (q.len(), k.len(), v.len(), al.len(), br.len()),
                (4, 4, 8, 2, 2)
            );
            self.counts.borrow_mut().gdn += 1;
            Ok(vec![0.1f32; v.len()])
        }
        fn step_qsa_gpu(
            &mut self,
            il: usize,
            _pos: u32,
            q: &[f32],
            _k: &[f32],
            _v: &[f32],
            g: &[f32],
        ) -> OpResult<Vec<f32>> {
            assert_eq!(il, 1);
            assert_eq!(q.len(), g.len());
            self.counts.borrow_mut().qsa += 1;
            Ok(vec![0.1f32; q.len()])
        }
        fn step_moe_gpu(
            &mut self,
            _il: usize,
            x: &[f32],
            ids: &[u32],
            wts: &[f32],
            _sh_h: &[f32],
            sg: f32,
        ) -> OpResult<Vec<f32>> {
            assert_eq!(ids.len(), 1);
            assert_eq!(wts.len(), 1);
            assert!(sg > 0.0 && sg < 1.0);
            self.counts.borrow_mut().moe += 1;
            Ok(vec![0.05f32; x.len()])
        }
        fn reset_gpu(&mut self) -> OpResult<()> {
            self.counts.borrow_mut().resets += 1;
            if self.fail_reset {
                Err("cuda reset boom".into())
            } else {
                Ok(())
            }
        }
    }

    let dir = std::env::temp_dir().join(format!("q4_live_accel_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("tiny.gguf");
    write_tiny_qwen4_gguf(&path, false);

    // 1. supports_moe_gpu == true: forward_token hits GDN (layer 0), QSA (layer 1), and MoE (both layers).
    let counts = Rc::new(RefCell::new(Counts::default()));
    let mut runner = Qwen4CpuRunner::open(&path, 8).expect("open");
    runner.gpu = Some(Box::new(MockAccel {
        moe_ok: true,
        fail_reset: false,
        counts: Rc::clone(&counts),
    }));
    let logits = runner.forward_token(1).expect("forward_token with accel");
    assert_eq!(logits.len(), 16);
    {
        let c = counts.borrow();
        assert_eq!((c.gdn, c.qsa, c.moe), (1, 1, 2));
    }

    // 2. generate_greedy calls reset_checked() -> reset_gpu() and dispatches every prompt + decode token.
    let gen = runner
        .generate_greedy(&[1, 2], 1, None)
        .expect("generate_greedy");
    assert_eq!(gen.len(), 1);
    {
        let c = counts.borrow();
        assert_eq!(c.resets, 1);
        assert_eq!((c.gdn, c.qsa, c.moe), (3, 3, 6));
    }

    // 3. supports_moe_gpu == false: GDN + QSA hit accel, MoE falls back to CPU (moe count stays 0, logits differ).
    let counts_no_moe = Rc::new(RefCell::new(Counts::default()));
    runner.gpu = Some(Box::new(MockAccel {
        moe_ok: false,
        fail_reset: false,
        counts: Rc::clone(&counts_no_moe),
    }));
    runner.reset_checked().expect("reset");
    let logits_no_moe = runner
        .forward_token(1)
        .expect("forward_token without moe gpu");
    assert_ne!(
        logits_no_moe, logits,
        "CPU MoE fallback must differ from GPU MockAccel MoE"
    );
    {
        let c = counts_no_moe.borrow();
        assert_eq!((c.gdn, c.qsa, c.moe, c.resets), (1, 1, 0, 1));
    }

    // 4. generate_greedy propagates CUDA reset_gpu() errors (never silently swallowed).
    runner.gpu = Some(Box::new(MockAccel {
        moe_ok: true,
        fail_reset: true,
        counts: Rc::new(RefCell::new(Counts::default())),
    }));
    let err = runner
        .generate_greedy(&[1], 1, None)
        .expect_err("generate_greedy must propagate reset_gpu error");
    assert_eq!(err, "cuda reset boom");
    let _ = std::fs::remove_dir_all(&dir);
}
