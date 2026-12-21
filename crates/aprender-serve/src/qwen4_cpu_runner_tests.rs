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
    write_tiny_qwen4_gguf_extra(path, with_ple, &[]);
}

fn write_tiny_qwen4_gguf_extra(path: &Path, with_ple: bool, extra: &[(&str, Vec<u64>, Vec<u8>)]) {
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
    for (name, dims, data) in extra {
        tensors.push(((*name).to_string(), dims.clone(), data.clone()));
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
    let gdn_nan = mock
        .run_gdn_with_step(0, &x, |_, _, _, _, _, _| Ok(vec![f32::NAN; 8]))
        .expect_err("non-finite gdn output must fail closed");
    assert!(gdn_nan.contains("non-finite"), "{gdn_nan}");
    assert_eq!(mock.state.gdn_mut(0).expect("gdn").conv_ring, conv_before);
    // Projection-length guard pins: test qkvz.len() != rows+vr AND ba.len() != 2*nv independently.
    mock.cfg.layer.gdn.num_k_heads += 1;
    let bad_qkvz = mock
        .run_gdn_with_step(0, &x, |_, _, _, _, _, _| Ok(vec![0.0f32; 12]))
        .expect_err("mismatched qkvz length must fail closed");
    assert_eq!(bad_qkvz, "GDN projection length mismatch");
    mock.cfg.layer.gdn.num_k_heads -= 1;
    // Keep nv*dv constant (4*4 == 2*8 == 16) so qkvz.len() == rows+vr holds while ba.len() != 2*nv.
    let (orig_nv, orig_dv) = (
        mock.cfg.layer.gdn.num_v_heads,
        mock.cfg.layer.gdn.head_v_dim,
    );
    mock.cfg.layer.gdn.num_v_heads = orig_nv / 2;
    mock.cfg.layer.gdn.head_v_dim = orig_dv * 2;
    let bad_ba = mock
        .run_gdn_with_step(0, &x, |_, _, _, _, _, _| Ok(vec![0.0f32; 12]))
        .expect_err("mismatched ba length must fail closed");
    assert_eq!(bad_ba, "GDN projection length mismatch");
    mock.cfg.layer.gdn.num_v_heads = orig_nv;
    mock.cfg.layer.gdn.head_v_dim = orig_dv;

    // 2. MoE dispatch helper computes exact argmax routed id, shared hidden, and sigmoid gate.
    let router_m = mock
        .rl(
            0,
            "ffn_gate_inp.weight ffn_gate_shexp.weight ffn_up_shexp.weight ffn_gate_inp_shexp.weight",
        )
        .expect("moe weights");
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
            assert_eq!(sh_h, exp_sh_h.as_slice());
            assert!((sg - exp_sg).abs() < 1e-6);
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
    // Exact router tie (x = 0 -> logits = [0.0, 0.0]) must pick LowestIndex (0, not 1).
    let mut tie_ids = Vec::new();
    mock.run_moe_with_step(0, &vec![0.0f32; 8], |_, ids, _, _, _| {
        tie_ids = ids.to_vec();
        Ok(vec![0.0f32; 8])
    })
    .expect("tied router must succeed");
    assert_eq!(tie_ids, vec![0], "exact tie must pick LowestIndex (0)");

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

#[derive(Default)]
struct AccelTrace {
    gdn_layers: Vec<usize>,
    qsa_pos: Vec<(usize, u32)>,
    moe_layers: Vec<usize>,
    lm_head_calls: usize,
    resets: usize,
    last_qsa_k: Vec<f32>,
    last_qsa_v: Vec<f32>,
    q8_matvec_calls: Vec<(Option<usize>, String)>,
    multi_q8_batches: Vec<(usize, Vec<String>)>,
}

struct MockAccel {
    zero_out: bool,
    fail_reset: bool,
    fail_gdn: bool,
    fail_qsa: bool,
    nan_qsa: bool,
    fail_lm_head: bool,
    nan_lm_head: bool,
    fail_q8_key: Option<String>,
    q8_out_lens: std::collections::HashMap<String, usize>,
    trace: std::sync::Arc<std::sync::Mutex<AccelTrace>>,
}

impl MockAccel {
    fn ok(trace: std::sync::Arc<std::sync::Mutex<AccelTrace>>) -> Box<Self> {
        Box::new(Self {
            zero_out: false,
            fail_reset: false,
            fail_gdn: false,
            fail_qsa: false,
            nan_qsa: false,
            fail_lm_head: false,
            nan_lm_head: false,
            fail_q8_key: None,
            q8_out_lens: std::collections::HashMap::new(),
            trace,
        })
    }
}

impl Qwen4LayerAccel for MockAccel {
    fn step_gdn_state_gpu(
        &mut self,
        il: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        al: &[f32],
        br: &[f32],
    ) -> OpResult<Vec<f32>> {
        self.trace.lock().unwrap().gdn_layers.push(il);
        if self.fail_gdn {
            return Err("gdn boom".into());
        }
        if self.zero_out {
            return Ok(vec![0.0f32; v.len()]);
        }
        assert_eq!(al.len(), br.len());
        assert_ne!(al, br, "alpha and beta_raw must be distinct projections");
        Ok(v.iter()
            .enumerate()
            .map(|(i, &vi)| {
                vi + 0.5 * q[i % q.len()] - 1.5 * k[i % k.len()] + 0.25 * al[i % al.len()]
                    - 0.75 * br[i % br.len()]
            })
            .collect())
    }
    fn step_qsa_gpu(
        &mut self,
        il: usize,
        pos: u32,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
    ) -> OpResult<Vec<f32>> {
        {
            let mut tr = self.trace.lock().unwrap();
            tr.qsa_pos.push((il, pos));
            tr.last_qsa_k = k.to_vec();
            tr.last_qsa_v = v.to_vec();
        }
        if self.fail_qsa {
            return Err("qsa boom".into());
        }
        if self.nan_qsa {
            return Ok(vec![f32::NAN; q.len()]);
        }
        if self.zero_out {
            return Ok(vec![0.0f32; q.len()]);
        }
        assert_eq!(k.len(), v.len());
        assert_ne!(k, v, "k_raw and v_raw must be distinct projections");
        let scale = 1.0 + pos as f32 * 0.25;
        Ok(q.iter()
            .zip(g)
            .enumerate()
            .map(|(i, (&qi, &gi))| {
                qi * scale + 0.5 * gi + 0.3 * k[i % k.len()] - 0.7 * v[i % v.len()]
            })
            .collect())
    }
    fn step_moe_gpu(
        &mut self,
        il: usize,
        x: &[f32],
        ids: &[u32],
        wts: &[f32],
        sh_h: &[f32],
        sg: f32,
    ) -> OpResult<Vec<f32>> {
        self.trace.lock().unwrap().moe_layers.push(il);
        assert!(!ids.is_empty() && ids.len() == wts.len());
        if self.zero_out {
            return Ok(vec![0.0f32; x.len()]);
        }
        let route_scale = wts[0] * (ids[0] as f32 + 1.0);
        Ok(x.iter()
            .enumerate()
            .map(|(i, &xi)| xi * sg * route_scale + sh_h[i % sh_h.len()])
            .collect())
    }
    fn lm_head_gpu(&mut self, x: &[f32]) -> OpResult<Vec<f32>> {
        self.trace.lock().unwrap().lm_head_calls += 1;
        if self.fail_lm_head {
            return Err("lm_head boom".into());
        }
        if self.nan_lm_head {
            return Ok(vec![f32::NAN; 16]);
        }
        Ok((0..16usize)
            .map(|v| {
                x.iter()
                    .enumerate()
                    .map(|(j, &xj)| xj * ((v + 1) as f32 * 0.1 + (j % 4) as f32 * 0.05))
                    .sum()
            })
            .collect())
    }
    fn matvec_q8_gpu(&mut self, layer: Option<usize>, key: &str, x: &[f32]) -> OpResult<Vec<f32>> {
        self.trace
            .lock()
            .unwrap()
            .q8_matvec_calls
            .push((layer, key.to_string()));
        if self.fail_q8_key.as_deref() == Some(key) {
            return Err(format!("q8 matvec boom: {key}"));
        }
        let n = *self
            .q8_out_lens
            .get(key)
            .ok_or_else(|| format!("unexpected q8 key {key}"))?;
        let kh = key
            .bytes()
            .fold(1usize, |h, b| h.wrapping_mul(31).wrapping_add(b as usize));
        let ks = (kh % 17 + 1) as f32 * 0.01;
        Ok((0..n)
            .map(|r| {
                x.iter()
                    .enumerate()
                    .map(|(j, &xj)| xj * (((r % 7 + 1) as f32 + ks) * 0.03 + (j % 5) as f32 * 0.01))
                    .sum()
            })
            .collect())
    }
    fn matvec_q8_multi_gpu(
        &mut self,
        il: usize,
        keys: &[&str],
        x: &[f32],
    ) -> OpResult<Vec<Vec<f32>>> {
        self.trace
            .lock()
            .unwrap()
            .multi_q8_batches
            .push((il, keys.iter().map(|s| (*s).to_string()).collect()));
        keys.iter()
            .map(|&k| self.matvec_q8_gpu(Some(il), k, x))
            .collect()
    }
    fn reset_gpu(&mut self) -> OpResult<()> {
        self.trace.lock().unwrap().resets += 1;
        if self.fail_reset {
            Err("cuda reset boom".into())
        } else {
            Ok(())
        }
    }
}

fn write_tiny_q8_qwen4_gguf(path: &std::path::Path, bf16_lm_head: bool) {
    use crate::gguf::test_factory::GGUFBuilder;
    let (vocab, h, hc, lr, nh, nkv, hd, idh, inh, nk, nv, dk, dv, ck, nx, tk, nf) =
        (16usize, 32, 2, 8, 4, 2, 8, 8, 2, 2, 8, 8, 8, 4, 2, 1, 32);
    let ch = hc * h;
    let qkv_rows = 2 * nk * dk + nv * dv;
    let fv = |n: usize, s: usize, sc: f32, bias: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + s * 7 + 3) % 17) as f32 - 8.0) * sc + bias)
            .collect()
    };
    let q8_mat = |rows: usize, cols: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity((rows * cols / 32) * 34);
        for b in 0..(rows * cols / 32) {
            out.extend_from_slice(&0x2800u16.to_le_bytes());
            for i in 0..32 {
                out.push((((b + i) % 7) as i8 - 3) as u8);
            }
        }
        out
    };
    let mut gb = GGUFBuilder::new()
        .add_string("general.architecture", "qwen4exp")
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", 50)
        .add_u32("qwen4exp.block_count", 2)
        .add_u32("qwen4exp.embedding_length", h as u32)
        .add_u32("qwen4exp.feed_forward_length", nf as u32)
        .add_u32("qwen4exp.vocab_size", vocab as u32)
        .add_u32("qwen4exp.context_length", 16)
        .add_u32("qwen4exp.hyper_connection.count", hc as u32)
        .add_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
        .add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
        .add_u32("qwen4exp.attention.head_count", nh as u32)
        .add_u32("qwen4exp.attention.head_count_kv", nkv as u32)
        .add_u32("qwen4exp.attention.key_length", hd as u32)
        .add_u32("qwen4exp.attention.value_length", hd as u32)
        .add_u32("qwen4exp.rope.dimension_count", 4)
        .add_f32("qwen4exp.rope.freq_base", 10000.0)
        .add_u32("qwen4exp.attention.indexer.head_count", inh as u32)
        .add_u32("qwen4exp.attention.indexer.key_length", idh as u32)
        .add_u32("qwen4exp.attention.indexer.top_k", 8)
        .add_u32("qwen4exp.ssm.conv_kernel", ck as u32)
        .add_u32("qwen4exp.ssm.state_size", dk as u32)
        .add_u32("qwen4exp.ssm.group_count", nk as u32)
        .add_u32("qwen4exp.ssm.time_step_rank", nv as u32)
        .add_u32("qwen4exp.ssm.inner_size", (nv * dv) as u32)
        .add_u32("qwen4exp.expert_count", nx as u32)
        .add_u32("qwen4exp.expert_used_count", tk as u32)
        .add_u32("qwen4exp.expert_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.expert_shared_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.full_attention_interval", 2)
        .add_u32("qwen4exp.embedding_length_per_layer_input", 0)
        .add_u32("qwen4exp.ple.head_count", 0)
        .add_u32("qwen4exp.ple.ngram_size", 2)
        .add_u32("qwen4exp.ple.conv_kernel", 2)
        .add_f32_tensor(
            "token_embd.weight",
            &[vocab as u64, h as u64],
            &fv(vocab * h, 1, 0.05, 0.0),
        )
        .add_f32_tensor("output_hc_norm.weight", &[ch as u64], &fv(ch, 2, 0.01, 1.0))
        .add_f32_tensor(
            "output_hc_down.weight",
            &[lr as u64, ch as u64],
            &fv(lr * ch, 3, 0.03, 0.0),
        )
        .add_f32_tensor(
            "output_hc_up.weight",
            &[ch as u64, lr as u64],
            &fv(ch * lr, 4, 0.03, 0.0),
        );
    gb = if bf16_lm_head {
        let bf16_bytes: Vec<u8> = fv(vocab * h, 5, 0.05, 0.0)
            .into_iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        gb.add_bf16_tensor("output.weight", &[vocab as u64, h as u64], &bf16_bytes)
    } else {
        gb.add_f32_tensor(
            "output.weight",
            &[vocab as u64, h as u64],
            &fv(vocab * h, 5, 0.05, 0.0),
        )
    };
    for il in 0..2usize {
        let p = |s: &str| format!("blk.{il}.{s}");
        gb = gb
            .add_f32_tensor(
                &p("hc_attn_norm.weight"),
                &[ch as u64],
                &fv(ch, il + 10, 0.01, 1.0),
            )
            .add_f32_tensor(
                &p("hc_ffn_norm.weight"),
                &[ch as u64],
                &fv(ch, il + 11, 0.01, 1.0),
            )
            .add_f32_tensor(
                &p("hc_attn_down_inject.weight"),
                &[(lr + hc) as u64, ch as u64],
                &fv((lr + hc) * ch, il + 12, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("hc_ffn_down_inject.weight"),
                &[(lr + hc) as u64, ch as u64],
                &fv((lr + hc) * ch, il + 13, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("hc_attn_up.weight"),
                &[ch as u64, lr as u64],
                &fv(ch * lr, il + 14, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("hc_ffn_up.weight"),
                &[ch as u64, lr as u64],
                &fv(ch * lr, il + 15, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_gate_inp.weight"),
                &[nx as u64, h as u64],
                &fv(nx * h, il + 16, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_gate_inp_shexp.weight"),
                &[1, h as u64],
                &fv(h, il + 17, 0.03, 0.0),
            )
            .add_q8_0_tensor(
                &p("ffn_gate_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &q8_mat(nx * nf, h),
            )
            .add_q8_0_tensor(
                &p("ffn_up_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &q8_mat(nx * nf, h),
            )
            .add_q8_0_tensor(
                &p("ffn_down_exps.weight"),
                &[nx as u64, h as u64, nf as u64],
                &q8_mat(nx * h, nf),
            )
            .add_f32_tensor(
                &p("ffn_gate_shexp.weight"),
                &[nf as u64, h as u64],
                &fv(nf * h, il + 21, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_up_shexp.weight"),
                &[nf as u64, h as u64],
                &fv(nf * h, il + 22, 0.03, 0.0),
            )
            .add_q8_0_tensor(
                &p("ffn_down_shexp.weight"),
                &[h as u64, nf as u64],
                &q8_mat(h, nf),
            );
        if il == 0 {
            gb = gb
                .add_f32_tensor(
                    &p("attn_qkv_gate.weight"),
                    &[(qkv_rows + nv * dv) as u64, h as u64],
                    &fv((qkv_rows + nv * dv) * h, 30, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("ssm_beta_alpha.weight"),
                    &[(2 * nv) as u64, h as u64],
                    &fv(2 * nv * h, 31, 0.03, 0.0),
                )
                .add_f32_tensor(&p("ssm_dt.bias"), &[nv as u64], &fv(nv, 32, 0.05, 0.0))
                .add_f32_tensor(&p("ssm_a"), &[nv as u64], &fv(nv, 33, 0.02, -0.5))
                .add_f32_tensor(
                    &p("ssm_conv1d.weight"),
                    &[qkv_rows as u64, ck as u64],
                    &fv(qkv_rows * ck, 34, 0.05, 0.0),
                )
                .add_f32_tensor(&p("ssm_norm.weight"), &[dv as u64], &fv(dv, 35, 0.01, 1.0))
                .add_f32_tensor(
                    &p("ssm_out.weight"),
                    &[h as u64, (nv * dv) as u64],
                    &fv(h * nv * dv, 36, 0.03, 0.0),
                );
        } else {
            gb = gb
                .add_f32_tensor(
                    &p("attn_q.weight"),
                    &[(2 * nh * hd) as u64, h as u64],
                    &fv(2 * nh * hd * h, 40, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_k.weight"),
                    &[(nkv * hd) as u64, h as u64],
                    &fv(nkv * hd * h, 41, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_v.weight"),
                    &[(nkv * hd) as u64, h as u64],
                    &fv(nkv * hd * h, 42, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_output.weight"),
                    &[h as u64, (nh * hd) as u64],
                    &fv(h * nh * hd, 43, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_q_norm.weight"),
                    &[hd as u64],
                    &fv(hd, 44, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("attn_k_norm.weight"),
                    &[hd as u64],
                    &fv(hd, 45, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("indexer.q_proj.weight"),
                    &[(inh * idh) as u64, h as u64],
                    &fv(inh * idh * h, 46, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("indexer.k_proj.weight"),
                    &[idh as u64, h as u64],
                    &fv(idh * h, 47, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("indexer.q_norm.weight"),
                    &[idh as u64],
                    &fv(idh, 48, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("indexer.k_norm.weight"),
                    &[idh as u64],
                    &fv(idh, 49, 0.01, 1.0),
                );
        }
    }
    std::fs::write(path, gb.build()).expect("write q8");
}

#[test]
fn forward_token_and_generate_greedy_dispatch_through_live_runner_accel_path() {
    use std::sync::{Arc, Mutex};
    let dir = std::env::temp_dir().join(format!("q4_live_accel_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    // 1. F32 tiny GGUF: supports_moe_gpu_for_reader == false -> GDN & QSA hit accel, MoE stays on CPU.
    fn assert_send<T: Send + ?Sized>() {}
    assert_send::<Qwen4CpuRunner>();
    assert_send::<dyn Qwen4LayerAccel>();
    let f32_path = dir.join("tiny_f32.gguf");
    write_tiny_qwen4_gguf(&f32_path, false);
    let tr_f32 = Arc::new(Mutex::new(AccelTrace::default()));
    let mut r_f32 = Qwen4CpuRunner::open(&f32_path, 8).expect("open f32");
    let conv_init = r_f32.state.gdn_mut(0).expect("gdn").conv_ring.clone();
    r_f32.gpu = Some(MockAccel::ok(Arc::clone(&tr_f32)));
    let l_acc = r_f32.forward_token(1).expect("f32 accel forward");
    let conv_after_1 = r_f32.state.gdn_mut(0).expect("gdn").conv_ring.clone();
    assert_ne!(
        conv_after_1, conv_init,
        "successful GDN accel step must persist updated conv_ring"
    );
    for (i, (&got, want)) in l_acc[..4]
        .iter()
        .zip([-0.14181785_f32, -0.17477797, -0.19013971, -0.2230998])
        .enumerate()
    {
        assert!(
            (got - want).abs() < 1e-5,
            "f32 accel logit[{i}]: got {got}, expected {want}"
        );
    }
    assert_ne!(l_acc, r_f32.forward_token(2).expect("f32 accel pos=1"));
    assert_ne!(
        r_f32.state.gdn_mut(0).expect("gdn").conv_ring,
        conv_after_1,
        "second GDN accel step must advance conv_ring again"
    );
    r_f32.reset();
    {
        let t = tr_f32.lock().unwrap();
        assert_eq!(t.gdn_layers, vec![0, 0]);
        assert_eq!(t.qsa_pos, vec![(1, 0), (1, 1)]);
        assert_eq!(t.resets, 1, "reset() must invoke reset_gpu()");
        assert!(t.moe_layers.is_empty(), "F32 MoE must fall back to CPU");
        assert_eq!(t.lm_head_calls, 0, "F32 output.weight must stay on CPU");
        assert_ne!(t.last_qsa_k, t.last_qsa_v);
    }
    let mut r_zero = Qwen4CpuRunner::open(&f32_path, 8).expect("open zero");
    let mut z = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    z.zero_out = true;
    r_zero.gpu = Some(z);
    assert_ne!(r_zero.forward_token(1).expect("zero"), l_acc);

    // 2. Q8_0 MoE GGUF: supports_moe_gpu_for_reader == true -> GDN, QSA, AND MoE hit accel.
    let q8_path = dir.join("tiny_q8.gguf");
    write_tiny_q8_qwen4_gguf(&q8_path, false);
    let tr_q8 = Arc::new(Mutex::new(AccelTrace::default()));
    let mut r_q8 = Qwen4CpuRunner::open(&q8_path, 8).expect("open q8");
    r_q8.gpu = Some(MockAccel::ok(Arc::clone(&tr_q8)));
    let l_q8 = r_q8.forward_token(1).expect("q8 forward");
    assert_eq!(
        r_q8.generate_greedy(&[1, 2], 2, None)
            .expect("q8 greedy")
            .len(),
        2
    );
    {
        let t = tr_q8.lock().unwrap();
        assert_eq!(t.resets, 1);
        assert_eq!(t.gdn_layers, vec![0, 0, 0, 0]);
        assert_eq!(t.qsa_pos, vec![(1, 0), (1, 0), (1, 1), (1, 2)]);
        assert_eq!(t.moe_layers, vec![0, 1, 0, 1, 0, 1, 0, 1]);
    }
    for (i, (&got, want)) in l_q8[..4]
        .iter()
        .zip([1.3554521_f32, -0.13423482, 2.6077638, -0.3475828])
        .enumerate()
    {
        assert!(
            (got - want).abs() < 1e-5,
            "q8 accel logit[{i}]: got {got}, expected {want}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn runner_accel_errors_roll_back_conv_ring_and_propagate_reset() {
    use std::sync::{Arc, Mutex};
    let dir = std::env::temp_dir().join(format!("q4_accel_err_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let f32_path = dir.join("tiny_f32.gguf");
    write_tiny_qwen4_gguf(&f32_path, false);

    let mut r_err = Qwen4CpuRunner::open(&f32_path, 8).expect("open err");
    let conv_init = r_err.state.gdn_mut(0).expect("gdn").conv_ring.clone();

    // Layer-1 QSA error AFTER layer-0 GDN mutated conv_ring rolls back conv_ring
    // and latches device-dirty fail-closed until reset().
    let mut a = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    a.fail_qsa = true;
    r_err.gpu = Some(a);
    assert_eq!(r_err.forward_token(1).unwrap_err(), "qsa boom");
    assert_eq!(r_err.position(), 0);
    assert_eq!(r_err.state.gdn_mut(0).expect("gdn").conv_ring, conv_init);
    assert!(r_err
        .forward_token(1)
        .unwrap_err()
        .contains("device state dirty; call reset"));
    r_err.reset();

    // Non-finite QSA output fails closed via ensure_finite("attn_output") and rolls back.
    let mut a = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    a.nan_qsa = true;
    r_err.gpu = Some(a);
    assert!(r_err.forward_token(1).unwrap_err().contains("non-finite"));
    assert_eq!(r_err.state.gdn_mut(0).expect("gdn").conv_ring, conv_init);
    r_err.reset();

    // GDN error, reset() error-logging branch, and generate_greedy reset_gpu() error.
    let mut a = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    a.fail_gdn = true;
    r_err.gpu = Some(a);
    assert_eq!(r_err.forward_token(1).unwrap_err(), "gdn boom");
    r_err.reset();

    let tr_rst = Arc::new(Mutex::new(AccelTrace::default()));
    let mut a = MockAccel::ok(Arc::clone(&tr_rst));
    a.fail_reset = true;
    r_err.gpu = Some(a);
    r_err.reset();
    assert_eq!(tr_rst.lock().unwrap().resets, 1);
    assert_eq!(
        r_err.forward_token(1).unwrap_err(),
        "prior GPU reset failed: cuda reset boom"
    );
    // A failed reset_checked() must NOT clear last_gpu_reset_error; forward_token stays fail-closed.
    assert_eq!(r_err.reset_checked().unwrap_err(), "cuda reset boom");
    assert_eq!(
        r_err.forward_token(1).unwrap_err(),
        "prior GPU reset failed: cuda reset boom"
    );
    assert_eq!(
        r_err.generate_greedy(&[1], 1, None).unwrap_err(),
        "cuda reset boom"
    );
    // Error-then-success reset() clears last_gpu_reset_error so forward_token succeeds again.
    r_err.gpu = Some(MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default()))));
    r_err.reset();
    r_err
        .forward_token(1)
        .expect("clean reset() must clear prior GPU reset error");
    // Error-then-success reset_checked() also clears last_gpu_reset_error.
    let mut a2 = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    a2.fail_reset = true;
    r_err.gpu = Some(a2);
    r_err.reset();
    assert!(r_err.forward_token(1).is_err());
    r_err.gpu = Some(MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default()))));
    r_err.reset_checked().expect("clean reset_checked");
    r_err
        .forward_token(1)
        .expect("clean reset_checked() must clear prior GPU reset error");
    // Clean runner (never called reset()): failing reset_checked() alone must record the error
    // so forward_token() fails closed (kills deleting last_gpu_reset_error = Some(e) in reset_checked).
    let mut r_fresh = Qwen4CpuRunner::open(&f32_path, 8).expect("open fresh");
    let mut a3 = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    a3.fail_reset = true;
    r_fresh.gpu = Some(a3);
    assert_eq!(r_fresh.reset_checked().unwrap_err(), "cuda reset boom");
    assert_eq!(
        r_fresh.forward_token(1).unwrap_err(),
        "prior GPU reset failed: cuda reset boom"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bf16_lm_head_dispatches_to_accel_and_fails_closed_on_error_or_nan() {
    use std::sync::{Arc, Mutex};
    let dir = std::env::temp_dir().join(format!("q4_bf16_lm_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("tiny_bf16_lm.gguf");
    write_tiny_q8_qwen4_gguf(&path, true);

    let mut r_cpu = Qwen4CpuRunner::open(&path, 8).expect("open cpu");
    let cpu_logits = r_cpu.forward_token(1).expect("cpu forward");

    let tr = Arc::new(Mutex::new(AccelTrace::default()));
    let mut r_gpu = Qwen4CpuRunner::open(&path, 8).expect("open gpu");
    r_gpu.gpu = Some(MockAccel::ok(Arc::clone(&tr)));
    let (gpu_logits, streams) = r_gpu
        .forward_token_with_streams(1)
        .expect("bf16 lm_head accel forward");
    assert_eq!(tr.lock().unwrap().lm_head_calls, 1);
    assert_ne!(gpu_logits, cpu_logits);
    // Verify gpu_logits exactly equals MockAccel's formula applied to hidden_for_logits(&streams).
    let hid = r_gpu
        .hidden_for_logits(&streams, "output_hc")
        .expect("hidden_for_logits");
    let expected: Vec<f32> = (0..16usize)
        .map(|v| {
            hid.iter()
                .enumerate()
                .map(|(j, &xj)| xj * ((v + 1) as f32 * 0.1 + (j % 4) as f32 * 0.05))
                .sum()
        })
        .collect();
    for (i, (&got, &want)) in gpu_logits.iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "bf16 lm_head logit[{i}]: got {got}, want {want}"
        );
    }

    // Error and NaN from lm_head_gpu must fail closed AND roll back the entire snapshot state.
    let mut r_err = Qwen4CpuRunner::open(&path, 8).expect("open err");
    let snap_init = format!("{:?}", r_err.snapshot_state());
    let mut a_err = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    a_err.fail_lm_head = true;
    r_err.gpu = Some(a_err);
    assert_eq!(r_err.forward_token(1).unwrap_err(), "lm_head boom");
    assert_eq!(r_err.position(), 0);
    assert_eq!(format!("{:?}", r_err.snapshot_state()), snap_init);
    r_err.reset();

    let mut a_nan = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    a_nan.nan_lm_head = true;
    r_err.gpu = Some(a_nan);
    assert!(r_err.forward_token(1).unwrap_err().contains("non-finite"));
    assert_eq!(r_err.position(), 0);
    assert_eq!(format!("{:?}", r_err.snapshot_state()), snap_init);

    // PLE-enabled model: layer-0 PLE + GDN mutate both state and self.ple before layer-1 QSA fails;
    // full snapshot_state() (including self.ple) must be restored (kills dropping `self.ple = s.1`).
    let ple_path = dir.join("tiny_ple.gguf");
    write_tiny_qwen4_gguf(&ple_path, true);
    let mut r_ple = Qwen4CpuRunner::open(&ple_path, 8).expect("open ple");
    assert!(r_ple.ple.is_some());
    let ple_snap_init = format!("{:?}", r_ple.snapshot_state());
    let mut a_qsa = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    a_qsa.fail_qsa = true;
    r_ple.gpu = Some(a_qsa);
    assert_eq!(r_ple.forward_token(1).unwrap_err(), "qsa boom");
    assert_eq!(format!("{:?}", r_ple.snapshot_state()), ple_snap_init);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn f32s_caches_small_decoded_norms_across_calls_and_enforces_size_cap() {
    assert_eq!(F32_CACHE_MAX_ELEMS, 65_536);
    assert!(should_cache_f32_len(0));
    assert!(should_cache_f32_len(65_536));
    assert!(!should_cache_f32_len(65_537));

    let dir = std::env::temp_dir().join(format!("qwen4-f32-cache-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("m.gguf");
    let oversized_bytes: Vec<u8> = vec![0u8; 65_537 * 4];
    let nan_bytes: Vec<u8> = [0.0f32, f32::NAN, 1.0, 2.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    write_tiny_qwen4_gguf_extra(
        &path,
        false,
        &[
            ("oversized.weight", vec![65_537], oversized_bytes),
            ("nan.weight", vec![4], nan_bytes),
        ],
    );
    let r = Qwen4CpuRunner::open(&path, 8).expect("open fixture");

    // First call decodes and caches output_hc_norm.weight.
    let first = r.f32s("output_hc_norm.weight").expect("first f32s read");
    assert!(!first.is_empty());

    // Oversized (65_537 > 65_536) succeeds but MUST NOT be cached (kills removing cap guard).
    let big = r.f32s("oversized.weight").expect("oversized f32s ok");
    assert_eq!(big.len(), 65_537);
    assert!(!r.f32_cache.lock().unwrap().contains_key("oversized.weight"));

    // Non-finite (NaN) tensor MUST return Err and MUST NOT be cached (kills insert-before-check).
    assert!(r.f32s("nan.weight").is_err());
    assert!(!r.f32_cache.lock().unwrap().contains_key("nan.weight"));

    // Missing tensor error must not populate the cache.
    assert!(r.f32s("no_such_tensor.weight").is_err());
    assert!(!r
        .f32_cache
        .lock()
        .unwrap()
        .contains_key("no_such_tensor.weight"));

    // Truncate backing GGUF file in-place: second call MUST hit in-memory f32_cache (not disk/FD).
    std::fs::write(&path, b"").expect("truncate backing gguf");
    let second = r
        .f32s("output_hc_norm.weight")
        .expect("cached f32s hit after file truncation");
    assert_eq!(second, first);
    // Oversized & uncached tensors still read from the truncated file and fail.
    assert!(r.f32s("oversized.weight").is_err());
    assert!(r.f32s("blk.0.ssm_norm.weight").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ple_conv1d_cached_reuses_decoded_weights_refuses_mismatch_and_skips_missing() {
    let dir = std::env::temp_dir().join(format!("qwen4-ple-conv-cache-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("m_ple.gguf");
    let oversized_bytes: Vec<u8> = vec![1.0_f32; 65_537]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let nan_bytes: Vec<u8> = [f32::NAN; 8]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    write_tiny_qwen4_gguf_extra(
        &path,
        true,
        &[
            ("blk.1.ple_conv1d.weight", vec![1, 65_537], oversized_bytes),
            ("blk.2.ple_conv1d.weight", vec![2, 4], nan_bytes),
        ],
    );
    let r = Qwen4CpuRunner::open(&path, 8).expect("open PLE fixture");
    let (ch, k) = (
        r.hc.count * r.hc.hidden,
        r.cfg.meta.ple_conv_kernel as usize,
    );
    assert_ne!(ch, k, "fixture must distinguish ch and k");
    let key0 = format!("blk.0.ple_conv1d.weight:{ch}x{k}");

    // First decode populates f32_cache["blk.0.ple_conv1d.weight:{ch}x{k}"].
    let first = r
        .ple_conv1d_cached(0, ch, k)
        .expect("first ple_conv1d decode");
    assert_eq!(first.len(), ch * k);
    assert!(r.f32_cache.lock().unwrap().contains_key(&key0));

    // Oversized (65_537 > 65_536) succeeds but MUST NOT be cached (kills removing cap guard).
    let big = r
        .ple_conv1d_cached(1, 65_537, 1)
        .expect("oversized ple_conv1d ok");
    assert_eq!(big.len(), 65_537);
    assert!(!r
        .f32_cache
        .lock()
        .unwrap()
        .contains_key("blk.1.ple_conv1d.weight:65537x1"));

    // Non-finite (NaN) tensor MUST return Err (from ensure_finite, not dims) and MUST NOT be cached.
    let nan_err = r
        .ple_conv1d_cached(2, 4, 2)
        .expect_err("NaN ple_conv1d refused");
    assert!(
        nan_err.contains("non-finite"),
        "expected non-finite err, got: {nan_err}"
    );
    assert!(!r
        .f32_cache
        .lock()
        .unwrap()
        .contains_key("blk.2.ple_conv1d.weight:4x2"));

    // Missing layer returns Err and never populates the cache.
    assert!(r.ple_conv1d_cached(99, ch, k).is_err());
    assert!(!r
        .f32_cache
        .lock()
        .unwrap()
        .contains_key(&format!("blk.99.ple_conv1d.weight:{ch}x{k}")));

    // Wrong shape (k + 1) and swapped (k, ch) MUST NOT hit cache; fail closed.
    assert!(r.ple_conv1d_cached(0, ch, k + 1).is_err());
    assert!(r.ple_conv1d_cached(0, k, ch).is_err());

    // Truncate backing GGUF in-place: second valid call MUST hit in-memory cache.
    std::fs::write(&path, b"").expect("truncate PLE gguf");
    let second = r
        .ple_conv1d_cached(0, ch, k)
        .expect("cached ple_conv1d hit after file truncation");
    assert_eq!(second, first);
    assert!(r.ple_conv1d_cached(1, 65_537, 1).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn q8_dense_projections_and_lm_head_dispatch_to_accel_and_fail_closed() {
    use crate::gguf::test_factory::GGUFBuilder;
    use std::sync::{Arc, Mutex};
    let dir = std::env::temp_dir().join(format!("q4_q8_dense_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("tiny_q8_dense.gguf");
    let (vocab, h, hc, lr, nh, nkv, hd, idh, inh, nk, nv, dk, dv, ck, nx, tk, nf) =
        (16usize, 32, 2, 8, 4, 2, 8, 8, 2, 2, 8, 8, 8, 4, 2, 1, 32);
    let ch = hc * h;
    let qkv_rows = 2 * nk * dk + nv * dv;
    let fv = |n: usize, s: usize, sc: f32, bias: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + s * 7 + 3) % 17) as f32 - 8.0) * sc + bias)
            .collect()
    };
    let q8_mat = |rows: usize, cols: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity((rows * cols / 32) * 34);
        for b in 0..(rows * cols / 32) {
            out.extend_from_slice(&0x2800u16.to_le_bytes());
            for i in 0..32 {
                out.push((((b + i) % 7) as i8 - 3) as u8);
            }
        }
        out
    };
    let mut gb = GGUFBuilder::new()
        .add_string("general.architecture", "qwen4exp")
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", 50)
        .add_u32("qwen4exp.block_count", 2)
        .add_u32("qwen4exp.embedding_length", h as u32)
        .add_u32("qwen4exp.feed_forward_length", nf as u32)
        .add_u32("qwen4exp.vocab_size", vocab as u32)
        .add_u32("qwen4exp.context_length", 16)
        .add_u32("qwen4exp.hyper_connection.count", hc as u32)
        .add_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
        .add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
        .add_u32("qwen4exp.attention.head_count", nh as u32)
        .add_u32("qwen4exp.attention.head_count_kv", nkv as u32)
        .add_u32("qwen4exp.attention.key_length", hd as u32)
        .add_u32("qwen4exp.attention.value_length", hd as u32)
        .add_u32("qwen4exp.rope.dimension_count", 4)
        .add_f32("qwen4exp.rope.freq_base", 10000.0)
        .add_u32("qwen4exp.attention.indexer.head_count", inh as u32)
        .add_u32("qwen4exp.attention.indexer.key_length", idh as u32)
        .add_u32("qwen4exp.attention.indexer.top_k", 8)
        .add_u32("qwen4exp.ssm.conv_kernel", ck as u32)
        .add_u32("qwen4exp.ssm.state_size", dk as u32)
        .add_u32("qwen4exp.ssm.group_count", nk as u32)
        .add_u32("qwen4exp.ssm.time_step_rank", nv as u32)
        .add_u32("qwen4exp.ssm.inner_size", (nv * dv) as u32)
        .add_u32("qwen4exp.expert_count", nx as u32)
        .add_u32("qwen4exp.expert_used_count", tk as u32)
        .add_u32("qwen4exp.expert_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.expert_shared_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.full_attention_interval", 2)
        .add_u32("qwen4exp.embedding_length_per_layer_input", 0)
        .add_u32("qwen4exp.ple.head_count", 0)
        .add_u32("qwen4exp.ple.ngram_size", 2)
        .add_u32("qwen4exp.ple.conv_kernel", 2)
        .add_f32_tensor(
            "token_embd.weight",
            &[vocab as u64, h as u64],
            &fv(vocab * h, 1, 0.05, 0.0),
        )
        .add_f32_tensor("output_hc_norm.weight", &[ch as u64], &fv(ch, 2, 0.01, 1.0))
        .add_f32_tensor(
            "output_hc_down.weight",
            &[lr as u64, ch as u64],
            &fv(lr * ch, 3, 0.03, 0.0),
        )
        .add_f32_tensor(
            "output_hc_up.weight",
            &[ch as u64, lr as u64],
            &fv(ch * lr, 4, 0.03, 0.0),
        )
        .add_q8_0_tensor(
            "output.weight",
            &[vocab as u64, h as u64],
            &q8_mat(vocab, h),
        );
    for il in 0..2usize {
        let p = |s: &str| format!("blk.{il}.{s}");
        gb = gb
            .add_f32_tensor(
                &p("hc_attn_norm.weight"),
                &[ch as u64],
                &fv(ch, il + 10, 0.01, 1.0),
            )
            .add_f32_tensor(
                &p("hc_ffn_norm.weight"),
                &[ch as u64],
                &fv(ch, il + 11, 0.01, 1.0),
            )
            .add_f32_tensor(
                &p("hc_attn_down_inject.weight"),
                &[(lr + hc) as u64, ch as u64],
                &fv((lr + hc) * ch, il + 12, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("hc_ffn_down_inject.weight"),
                &[(lr + hc) as u64, ch as u64],
                &fv((lr + hc) * ch, il + 13, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("hc_attn_up.weight"),
                &[ch as u64, lr as u64],
                &fv(ch * lr, il + 14, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("hc_ffn_up.weight"),
                &[ch as u64, lr as u64],
                &fv(ch * lr, il + 15, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_gate_inp.weight"),
                &[nx as u64, h as u64],
                &fv(nx * h, il + 16, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_gate_inp_shexp.weight"),
                &[1, h as u64],
                &fv(h, il + 17, 0.03, 0.0),
            )
            .add_q8_0_tensor(
                &p("ffn_gate_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &q8_mat(nx * nf, h),
            )
            .add_q8_0_tensor(
                &p("ffn_up_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &q8_mat(nx * nf, h),
            )
            .add_q8_0_tensor(
                &p("ffn_down_exps.weight"),
                &[nx as u64, h as u64, nf as u64],
                &q8_mat(nx * h, nf),
            )
            .add_f32_tensor(
                &p("ffn_gate_shexp.weight"),
                &[nf as u64, h as u64],
                &fv(nf * h, il + 21, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_up_shexp.weight"),
                &[nf as u64, h as u64],
                &fv(nf * h, il + 22, 0.03, 0.0),
            )
            .add_q8_0_tensor(
                &p("ffn_down_shexp.weight"),
                &[h as u64, nf as u64],
                &q8_mat(h, nf),
            );
        if il == 0 {
            gb = gb
                .add_q8_0_tensor(
                    &p("attn_qkv_gate.weight"),
                    &[(qkv_rows + nv * dv) as u64, h as u64],
                    &q8_mat(qkv_rows + nv * dv, h),
                )
                .add_q8_0_tensor(
                    &p("ssm_beta_alpha.weight"),
                    &[(2 * nv) as u64, h as u64],
                    &q8_mat(2 * nv, h),
                )
                .add_f32_tensor(&p("ssm_dt.bias"), &[nv as u64], &fv(nv, 32, 0.05, 0.0))
                .add_f32_tensor(&p("ssm_a"), &[nv as u64], &fv(nv, 33, 0.02, -0.5))
                .add_f32_tensor(
                    &p("ssm_conv1d.weight"),
                    &[qkv_rows as u64, ck as u64],
                    &fv(qkv_rows * ck, 34, 0.05, 0.0),
                )
                .add_f32_tensor(&p("ssm_norm.weight"), &[dv as u64], &fv(dv, 35, 0.01, 1.0))
                .add_q8_0_tensor(
                    &p("ssm_out.weight"),
                    &[h as u64, (nv * dv) as u64],
                    &q8_mat(h, nv * dv),
                );
        } else {
            gb = gb
                .add_q8_0_tensor(
                    &p("attn_q.weight"),
                    &[(2 * nh * hd) as u64, h as u64],
                    &q8_mat(2 * nh * hd, h),
                )
                .add_q8_0_tensor(
                    &p("attn_k.weight"),
                    &[(nkv * hd) as u64, h as u64],
                    &q8_mat(nkv * hd, h),
                )
                .add_q8_0_tensor(
                    &p("attn_v.weight"),
                    &[(nkv * hd) as u64, h as u64],
                    &q8_mat(nkv * hd, h),
                )
                .add_q8_0_tensor(
                    &p("attn_output.weight"),
                    &[h as u64, (nh * hd) as u64],
                    &q8_mat(h, nh * hd),
                )
                .add_f32_tensor(
                    &p("attn_q_norm.weight"),
                    &[hd as u64],
                    &fv(hd, 44, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("attn_k_norm.weight"),
                    &[hd as u64],
                    &fv(hd, 45, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("indexer.q_proj.weight"),
                    &[(inh * idh) as u64, h as u64],
                    &fv(inh * idh * h, 46, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("indexer.k_proj.weight"),
                    &[idh as u64, h as u64],
                    &fv(idh * h, 47, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("indexer.q_norm.weight"),
                    &[idh as u64],
                    &fv(idh, 48, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("indexer.k_norm.weight"),
                    &[idh as u64],
                    &fv(idh, 49, 0.01, 1.0),
                );
        }
    }
    std::fs::write(&path, gb.build()).expect("write q8 dense");

    let mut lens = std::collections::HashMap::new();
    lens.insert("attn_qkv_gate.weight".to_string(), qkv_rows + nv * dv);
    lens.insert("ssm_beta_alpha.weight".to_string(), 2 * nv);
    lens.insert("ssm_out.weight".to_string(), h);
    lens.insert("attn_q.weight".to_string(), 2 * nh * hd);
    lens.insert("attn_k.weight".to_string(), nkv * hd);
    lens.insert("attn_v.weight".to_string(), nkv * hd);
    lens.insert("attn_output.weight".to_string(), h);
    lens.insert("output.weight".to_string(), vocab);

    let mut r_cpu = Qwen4CpuRunner::open(&path, 8).expect("open cpu");
    let cpu_logits = r_cpu.forward_token(1).expect("cpu forward");

    let tr = Arc::new(Mutex::new(AccelTrace::default()));
    let mut r_gpu = Qwen4CpuRunner::open(&path, 8).expect("open gpu");
    let mut mock = MockAccel::ok(Arc::clone(&tr));
    mock.q8_out_lens = lens.clone();
    r_gpu.gpu = Some(mock);
    let (gpu_logits, streams) = r_gpu.forward_token_with_streams(1).expect("q8 gpu forward");
    assert_ne!(gpu_logits, cpu_logits);
    assert_eq!(
        tr.lock().unwrap().multi_q8_batches,
        vec![
            (
                0,
                vec![
                    "attn_qkv_gate.weight".to_string(),
                    "ssm_beta_alpha.weight".to_string(),
                ],
            ),
            (
                1,
                vec![
                    "attn_q.weight".to_string(),
                    "attn_k.weight".to_string(),
                    "attn_v.weight".to_string(),
                ],
            ),
        ],
        "GDN pair and QSA triple must batch via matvec_q8_multi_gpu"
    );
    {
        let t = tr.lock().unwrap();
        assert_ne!(
            t.last_qsa_k, t.last_qsa_v,
            "QSA k and v must stay distinct in pop order"
        );
        // Pin direction of k vs v from MockAccel's key-hash formula (kills swapping k_raw/v_raw in ps.pop()).
        let key_ks = |k: &str| {
            let kh = k
                .bytes()
                .fold(1usize, |h, b| h.wrapping_mul(31).wrapping_add(b as usize));
            (kh % 17 + 1) as f32 * 0.01
        };
        let (ks_k, ks_v) = (key_ks("attn_k.weight"), key_ks("attn_v.weight"));
        assert_ne!(ks_k, ks_v);
        assert_eq!(
            t.last_qsa_k[0].abs() > t.last_qsa_v[0].abs(),
            ks_k > ks_v,
            "QSA k/v pop order reversed: k[0]={} v[0]={} ks_k={} ks_v={}",
            t.last_qsa_k[0],
            t.last_qsa_v[0],
            ks_k,
            ks_v
        );
    }
    // Pin exact MockAccel output formula on hidden_for_logits(&streams) (kills output-discard mutants).
    let hid = r_gpu
        .hidden_for_logits(&streams, "output_hc")
        .expect("hidden_for_logits");
    let kh = "output.weight"
        .bytes()
        .fold(1usize, |h, b| h.wrapping_mul(31).wrapping_add(b as usize));
    let ks = (kh % 17 + 1) as f32 * 0.01;
    let expected: Vec<f32> = (0..vocab)
        .map(|r| {
            hid.iter()
                .enumerate()
                .map(|(j, &xj)| xj * (((r % 7 + 1) as f32 + ks) * 0.03 + (j % 5) as f32 * 0.01))
                .sum()
        })
        .collect();
    for (i, (&got, &want)) in gpu_logits.iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "q8 output.weight logit[{i}]: got {got}, want {want}"
        );
    }
    assert_eq!(
        tr.lock().unwrap().q8_matvec_calls,
        vec![
            (Some(0), "attn_qkv_gate.weight".to_string()),
            (Some(0), "ssm_beta_alpha.weight".to_string()),
            (Some(0), "ssm_out.weight".to_string()),
            (Some(1), "attn_q.weight".to_string()),
            (Some(1), "attn_k.weight".to_string()),
            (Some(1), "attn_v.weight".to_string()),
            (Some(1), "attn_output.weight".to_string()),
            (None, "output.weight".to_string()),
        ]
    );
    assert_eq!(tr.lock().unwrap().lm_head_calls, 0);
    // 4-key and mixed Q8+F32 batches must fall back (never call matvec_q8_multi_gpu).
    tr.lock().unwrap().multi_q8_batches.clear();
    let x_probe = vec![0.25_f32; h];
    let quad_keys = [
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
    ];
    let quad = r_gpu
        .matvec_gpu_or_cpu_multi(1, &quad_keys, &x_probe)
        .expect("4-key fallback");
    assert_eq!(quad.len(), 4);
    for (i, &k) in quad_keys.iter().enumerate() {
        assert_eq!(
            quad[i],
            r_gpu
                .matvec_gpu_or_cpu(Some(1), k, &x_probe)
                .expect("single"),
            "4-key fallback output[{i}] ({k}) must match per-key call"
        );
    }
    assert!(tr.lock().unwrap().multi_q8_batches.is_empty());
    let mixed = r_gpu
        .matvec_gpu_or_cpu_multi(
            0,
            &["attn_qkv_gate.weight", "ffn_gate_inp.weight"],
            &x_probe,
        )
        .expect("mixed Q8+F32 fallback");
    assert_eq!(mixed.len(), 2);
    assert_eq!(mixed[0].len(), qkv_rows + nv * dv);
    assert_eq!(mixed[1].len(), nx);
    assert!(tr.lock().unwrap().multi_q8_batches.is_empty());
    // Empty keys and missing key must bypass matvec_q8_multi_gpu (kills deleting `!keys.is_empty()` and `is_some_and` -> `is_none_or`).
    let empty_res = r_gpu
        .matvec_gpu_or_cpu_multi(1, &[], &x_probe)
        .expect("empty keys fallback");
    assert!(empty_res.is_empty());
    assert!(tr.lock().unwrap().multi_q8_batches.is_empty());
    let miss_err = r_gpu
        .matvec_gpu_or_cpu_multi(1, &["nonexistent.weight"], &x_probe)
        .expect_err("missing key must fail via CPU path");
    assert!(miss_err.contains("missing tensor"), "{miss_err}");
    assert!(tr.lock().unwrap().multi_q8_batches.is_empty());
    // Mismatched x.len() (h + 1) and non-32-multiple length (33) must bypass matvec_q8_multi_gpu
    // and return the exact per-key fallback error (kills `k == x_len` and `k % 32 == 0` -> `true`).
    for bad_len in [h + 1, 33] {
        let bad_x = vec![0.25_f32; bad_len];
        let want_err = r_gpu
            .matvec_gpu_or_cpu(Some(1), "attn_q.weight", &bad_x)
            .expect_err("single bad x must fail");
        let got_err = r_gpu
            .matvec_gpu_or_cpu_multi(1, &["attn_q.weight"], &bad_x)
            .expect_err("multi bad x must fail via fallback");
        assert_eq!(got_err, want_err);
        assert!(tr.lock().unwrap().multi_q8_batches.is_empty());
    }
    // CPU-only runner (gpu: None) must fall back cleanly on Q8_0 multi call (kills `self.gpu.is_some()` -> `true`).
    let cpu_multi = r_cpu
        .matvec_gpu_or_cpu_multi(1, &["attn_q.weight", "attn_k.weight"], &x_probe)
        .expect("cpu-only multi fallback");
    assert_eq!(cpu_multi.len(), 2);
    assert_eq!(
        cpu_multi[0],
        r_cpu
            .matvec_gpu_or_cpu(Some(1), "attn_q.weight", &x_probe)
            .expect("cpu q")
    );
    assert_eq!(
        cpu_multi[1],
        r_cpu
            .matvec_gpu_or_cpu(Some(1), "attn_k.weight", &x_probe)
            .expect("cpu k")
    );

    // Fail-closed on ssm_out.weight (after layer-0 GPU GDN step) and output.weight:
    // CPU state rolls back, device-dirty latch blocks retry until reset(), and post-reset
    // forward_token(1) matches a fresh runner bit-for-bit.
    for fail_key in ["ssm_out.weight", "output.weight"] {
        let mut r_err = Qwen4CpuRunner::open(&path, 8).expect("open err");
        let snap_init = format!("{:?}", r_err.snapshot_state());
        let mut m_err = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
        m_err.q8_out_lens = lens.clone();
        m_err.fail_q8_key = Some(fail_key.to_string());
        r_err.gpu = Some(m_err);
        assert_eq!(
            r_err.forward_token(1).unwrap_err(),
            format!("q8 matvec boom: {fail_key}")
        );
        assert_eq!(r_err.position(), 0);
        assert_eq!(format!("{:?}", r_err.snapshot_state()), snap_init);
        assert!(
            r_err
                .forward_token(1)
                .unwrap_err()
                .contains("device state dirty; call reset"),
            "{fail_key}: retry before reset must fail closed"
        );
        let mut m_ok = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
        m_ok.q8_out_lens = lens.clone();
        r_err.gpu = Some(m_ok);
        r_err.reset();
        assert_eq!(
            r_err.forward_token(1).expect("post-reset forward"),
            gpu_logits,
            "{fail_key}: post-reset logits must match fresh runner bit-for-bit"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn raw_caches_small_tensors_enforces_byte_and_entry_caps_and_skips_missing() {
    // Exact literal boundary pins for should_cache_raw(byte_len, current_entries, current_bytes).
    const TWO_MIB: usize = 2_097_152;
    const CAP_128_MIB: usize = 128 * 1024 * 1024;
    assert!(should_cache_raw(TWO_MIB, 0, 0));
    assert!(!should_cache_raw(TWO_MIB + 1, 0, 0));
    assert!(should_cache_raw(TWO_MIB, 511, 0));
    assert!(!should_cache_raw(TWO_MIB, 512, 0));
    assert!(should_cache_raw(TWO_MIB, 0, CAP_128_MIB - TWO_MIB));
    assert!(!should_cache_raw(TWO_MIB, 0, CAP_128_MIB - TWO_MIB + 1));
    assert!(!should_cache_raw(1, 0, usize::MAX));

    let dir = std::env::temp_dir().join(format!("qwen4-raw-cache-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("m_raw.gguf");
    let oversized_bytes: Vec<u8> = vec![1.0_f32; 524_289]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(oversized_bytes.len(), TWO_MIB + 4);
    let eq_a: Vec<u8> = vec![2.0_f32; 4]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let eq_b: Vec<u8> = vec![3.0_f32; 4]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    write_tiny_qwen4_gguf_extra(
        &path,
        false,
        &[
            ("oversized_raw.weight", vec![524_289], oversized_bytes),
            ("eq_a.weight", vec![4], eq_a.clone()),
            ("eq_b.weight", vec![4], eq_b.clone()),
        ],
    );
    let r = Qwen4CpuRunner::open(&path, 8).expect("open raw cache fixture");

    // First small raw read populates raw_cache, matches disk bytes, and tracks exact total_bytes.
    let first = r
        .raw("blk.0.hc_attn_down_inject.weight")
        .expect("first small raw read");
    assert_eq!(
        first.3.as_ref(),
        r.reader
            .read_tensor_bytes("blk.0.hc_attn_down_inject.weight")
            .unwrap()
            .as_slice()
    );
    {
        let guard = r.raw_cache.lock().unwrap();
        assert!(guard.1.contains_key("blk.0.hc_attn_down_inject.weight"));
        assert_eq!(guard.0, first.3.len());
    }

    // Equal-size tensors with distinct bytes must return their own exact bytes (kills key-collision/wrong-tensor miss).
    let raw_a = r.raw("eq_a.weight").expect("read eq_a");
    let raw_b = r.raw("eq_b.weight").expect("read eq_b");
    assert_eq!(raw_a.3.as_ref(), eq_a.as_slice());
    assert_eq!(raw_b.3.as_ref(), eq_b.as_slice());
    assert_ne!(raw_a.3.as_ref(), raw_b.3.as_ref());

    // Oversized (2 MiB + 4 > 2 MiB) succeeds but MUST NOT be cached.
    let big = r
        .raw("oversized_raw.weight")
        .expect("oversized raw read ok");
    assert_eq!(big.3.len(), TWO_MIB + 4);
    assert!(!r
        .raw_cache
        .lock()
        .unwrap()
        .1
        .contains_key("oversized_raw.weight"));

    // Missing tensor returns Err and never populates raw_cache.
    let miss_err = r
        .raw("no_such_raw.weight")
        .expect_err("missing raw tensor refused");
    assert!(miss_err.contains("missing tensor"), "{miss_err}");
    assert!(!r
        .raw_cache
        .lock()
        .unwrap()
        .1
        .contains_key("no_such_raw.weight"));

    // Total-byte-cap enforcement: bumping total_bytes to 128 MiB blocks caching new tensors.
    let saved_total = {
        let mut guard = r.raw_cache.lock().unwrap();
        let prev = guard.0;
        guard.0 = CAP_128_MIB;
        prev
    };
    let at_byte_cap = r
        .raw("blk.0.hc_attn_up.weight")
        .expect("read at total-byte cap ok");
    assert_eq!(
        at_byte_cap.3.as_ref(),
        r.reader
            .read_tensor_bytes("blk.0.hc_attn_up.weight")
            .unwrap()
            .as_slice()
    );
    assert!(!r
        .raw_cache
        .lock()
        .unwrap()
        .1
        .contains_key("blk.0.hc_attn_up.weight"));
    r.raw_cache.lock().unwrap().0 = saved_total;

    // Fill raw_cache to the 512-entry cap: a new valid small tensor succeeds but is NOT cached.
    {
        let mut guard = r.raw_cache.lock().unwrap();
        let mut idx = 0usize;
        while guard.1.len() < 512 {
            guard.1.insert(
                format!("dummy_{idx}"),
                (String::new(), 0, vec![], std::sync::Arc::from(&[][..])),
            );
            idx += 1;
        }
        assert_eq!(guard.1.len(), 512);
    }
    let at_cap = r
        .raw("blk.0.hc_ffn_down_inject.weight")
        .expect("small raw read at 512-entry cap ok");
    assert_eq!(
        at_cap.3.as_ref(),
        r.reader
            .read_tensor_bytes("blk.0.hc_ffn_down_inject.weight")
            .unwrap()
            .as_slice()
    );
    assert_eq!(r.raw_cache.lock().unwrap().1.len(), 512);
    assert!(!r
        .raw_cache
        .lock()
        .unwrap()
        .1
        .contains_key("blk.0.hc_ffn_down_inject.weight"));

    // Truncate backing GGUF in-place: cached entry hits zero-copy (Arc::ptr_eq); uncached entries fail.
    std::fs::write(&path, b"").expect("truncate raw cache gguf");
    let second = r
        .raw("blk.0.hc_attn_down_inject.weight")
        .expect("cached raw hit after file truncation");
    assert_eq!(second, first);
    assert!(
        std::sync::Arc::ptr_eq(&first.3, &second.3),
        "cache hit must share Arc<[u8]> without copying"
    );
    assert!(r.raw("oversized_raw.weight").is_err());
    assert!(r.raw("blk.0.hc_ffn_down_inject.weight").is_err());

    // Poisoned raw_cache mutex must return Err("raw cache poisoned"), never panic.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = r.raw_cache.lock().unwrap();
        panic!("intentional poison");
    }));
    let poison_err = r
        .raw("blk.0.hc_attn_down_inject.weight")
        .expect_err("poisoned raw_cache must return Err");
    assert_eq!(poison_err, "raw cache poisoned");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn q8_hc_shexp_and_ple_projections_dispatch_to_accel_and_fail_closed() {
    use crate::gguf::test_factory::GGUFBuilder;
    use std::sync::{Arc, Mutex};
    let dir = std::env::temp_dir().join(format!("q4_q8_hc_ple_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("tiny_q8_hc_ple.gguf");
    let (vocab, h, hc, lr, nh, nkv, hd, idh, inh, nk, nv, dk, dv, ck, nx, tk, nf) =
        (16usize, 32, 4, 32, 4, 2, 8, 8, 2, 2, 8, 8, 8, 4, 2, 1, 32);
    let ch = hc * h;
    let qkv_rows = 2 * nk * dk + nv * dv;
    let (ple_e, ple_heads, ple_k, ple_rows) = (32usize, 4usize, 2usize, 36usize);
    let fv = |n: usize, s: usize, sc: f32, bias: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + s * 7 + 3) % 17) as f32 - 8.0) * sc + bias)
            .collect()
    };
    let q8_mat = |rows: usize, cols: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity((rows * cols / 32) * 34);
        for b in 0..(rows * cols / 32) {
            out.extend_from_slice(&0x2800u16.to_le_bytes());
            for i in 0..32 {
                out.push((((b + i) % 7) as i8 - 3) as u8);
            }
        }
        out
    };
    let mut gb = GGUFBuilder::new()
        .add_string("general.architecture", "qwen4exp")
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", 57)
        .add_u32("qwen4exp.block_count", 2)
        .add_u32("qwen4exp.embedding_length", h as u32)
        .add_u32("qwen4exp.feed_forward_length", nf as u32)
        .add_u32("qwen4exp.vocab_size", vocab as u32)
        .add_u32("qwen4exp.context_length", 16)
        .add_u32("qwen4exp.hyper_connection.count", hc as u32)
        .add_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
        .add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
        .add_u32("qwen4exp.attention.head_count", nh as u32)
        .add_u32("qwen4exp.attention.head_count_kv", nkv as u32)
        .add_u32("qwen4exp.attention.key_length", hd as u32)
        .add_u32("qwen4exp.attention.value_length", hd as u32)
        .add_u32("qwen4exp.rope.dimension_count", 4)
        .add_f32("qwen4exp.rope.freq_base", 10000.0)
        .add_u32("qwen4exp.attention.indexer.head_count", inh as u32)
        .add_u32("qwen4exp.attention.indexer.key_length", idh as u32)
        .add_u32("qwen4exp.attention.indexer.top_k", 8)
        .add_u32("qwen4exp.ssm.conv_kernel", ck as u32)
        .add_u32("qwen4exp.ssm.state_size", dk as u32)
        .add_u32("qwen4exp.ssm.group_count", nk as u32)
        .add_u32("qwen4exp.ssm.time_step_rank", nv as u32)
        .add_u32("qwen4exp.ssm.inner_size", (nv * dv) as u32)
        .add_u32("qwen4exp.expert_count", nx as u32)
        .add_u32("qwen4exp.expert_used_count", tk as u32)
        .add_u32("qwen4exp.expert_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.expert_shared_feed_forward_length", nf as u32)
        .add_u32("qwen4exp.full_attention_interval", 2)
        .add_u32(
            "qwen4exp.embedding_length_per_layer_input",
            (ple_e / ple_heads) as u32,
        )
        .add_u32("qwen4exp.ple.ngram_size", 3)
        .add_u32("qwen4exp.ple.heads_per_ngram", 2)
        .add_u32("qwen4exp.ple.conv_kernel", ple_k as u32)
        .add_u32("qwen4exp.ple.eos_token_id", 0)
        .add_i32_array("qwen4exp.ple.layers", &[0])
        .add_i32_array("qwen4exp.ple.layer_multipliers", &[10007, 20011, 30013])
        .add_i32_array("qwen4exp.ple.head_vocab_sizes", &[5, 7, 11, 13])
        .add_i32_array("qwen4exp.ple.head_offsets", &[0, 5, 12, 23])
        .add_f32_tensor(
            "token_embd.weight",
            &[vocab as u64, h as u64],
            &fv(vocab * h, 1, 0.05, 0.0),
        )
        .add_f32_tensor(
            "per_layer_token_embd.weight",
            &[ple_rows as u64, (ple_e / ple_heads) as u64],
            &fv(ple_rows * (ple_e / ple_heads), 9, 0.04, 0.0),
        )
        .add_f32_tensor("output_hc_norm.weight", &[ch as u64], &fv(ch, 2, 0.01, 1.0))
        .add_q8_0_tensor(
            "output_hc_down.weight",
            &[lr as u64, ch as u64],
            &q8_mat(lr, ch),
        )
        .add_q8_0_tensor(
            "output_hc_up.weight",
            &[ch as u64, lr as u64],
            &q8_mat(ch, lr),
        )
        .add_q8_0_tensor(
            "output.weight",
            &[vocab as u64, h as u64],
            &q8_mat(vocab, h),
        );
    for il in 0..2usize {
        let p = |s: &str| format!("blk.{il}.{s}");
        gb = gb
            .add_f32_tensor(
                &p("hc_attn_norm.weight"),
                &[ch as u64],
                &fv(ch, il + 10, 0.01, 1.0),
            )
            .add_f32_tensor(
                &p("hc_ffn_norm.weight"),
                &[ch as u64],
                &fv(ch, il + 11, 0.01, 1.0),
            )
            .add_q8_0_tensor(
                &p("hc_attn_down_inject.weight"),
                &[(lr + hc) as u64, ch as u64],
                &q8_mat(lr + hc, ch),
            )
            .add_q8_0_tensor(
                &p("hc_ffn_down_inject.weight"),
                &[(lr + hc) as u64, ch as u64],
                &q8_mat(lr + hc, ch),
            )
            .add_q8_0_tensor(
                &p("hc_attn_up.weight"),
                &[ch as u64, lr as u64],
                &q8_mat(ch, lr),
            )
            .add_q8_0_tensor(
                &p("hc_ffn_up.weight"),
                &[ch as u64, lr as u64],
                &q8_mat(ch, lr),
            )
            .add_f32_tensor(
                &p("ffn_gate_inp.weight"),
                &[nx as u64, h as u64],
                &fv(nx * h, il + 16, 0.03, 0.0),
            )
            .add_f32_tensor(
                &p("ffn_gate_inp_shexp.weight"),
                &[1, h as u64],
                &fv(h, il + 17, 0.03, 0.0),
            )
            .add_q8_0_tensor(
                &p("ffn_gate_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &q8_mat(nx * nf, h),
            )
            .add_q8_0_tensor(
                &p("ffn_up_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &q8_mat(nx * nf, h),
            )
            .add_q8_0_tensor(
                &p("ffn_down_exps.weight"),
                &[nx as u64, h as u64, nf as u64],
                &q8_mat(nx * h, nf),
            )
            .add_q8_0_tensor(
                &p("ffn_gate_shexp.weight"),
                &[nf as u64, h as u64],
                &q8_mat(nf, h),
            )
            .add_q8_0_tensor(
                &p("ffn_up_shexp.weight"),
                &[nf as u64, h as u64],
                &q8_mat(nf, h),
            )
            .add_q8_0_tensor(
                &p("ffn_down_shexp.weight"),
                &[h as u64, nf as u64],
                &q8_mat(h, nf),
            );
        if il == 0 {
            gb = gb
                .add_q8_0_tensor(
                    &p("ple_key.weight"),
                    &[ch as u64, ple_e as u64],
                    &q8_mat(ch, ple_e),
                )
                .add_q8_0_tensor(
                    &p("ple_value.weight"),
                    &[h as u64, ple_e as u64],
                    &q8_mat(h, ple_e),
                )
                .add_f32_tensor(
                    &p("ple_norm_key.weight"),
                    &[ch as u64],
                    &fv(ch, 50, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("ple_norm_query.weight"),
                    &[ch as u64],
                    &fv(ch, 51, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("ple_norm_conv.weight"),
                    &[ch as u64],
                    &fv(ch, 52, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("ple_conv1d.weight"),
                    &[ch as u64, ple_k as u64],
                    &fv(ch * ple_k, 53, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_qkv_gate.weight"),
                    &[(qkv_rows + nv * dv) as u64, h as u64],
                    &fv((qkv_rows + nv * dv) * h, 30, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("ssm_beta_alpha.weight"),
                    &[(2 * nv) as u64, h as u64],
                    &fv(2 * nv * h, 31, 0.03, 0.0),
                )
                .add_f32_tensor(&p("ssm_dt.bias"), &[nv as u64], &fv(nv, 32, 0.05, 0.0))
                .add_f32_tensor(&p("ssm_a"), &[nv as u64], &fv(nv, 33, 0.02, -0.5))
                .add_f32_tensor(
                    &p("ssm_conv1d.weight"),
                    &[qkv_rows as u64, ck as u64],
                    &fv(qkv_rows * ck, 34, 0.05, 0.0),
                )
                .add_f32_tensor(&p("ssm_norm.weight"), &[dv as u64], &fv(dv, 35, 0.01, 1.0))
                .add_f32_tensor(
                    &p("ssm_out.weight"),
                    &[h as u64, (nv * dv) as u64],
                    &fv(h * nv * dv, 36, 0.03, 0.0),
                );
        } else {
            gb = gb
                .add_f32_tensor(
                    &p("attn_q.weight"),
                    &[(2 * nh * hd) as u64, h as u64],
                    &fv(2 * nh * hd * h, 40, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_k.weight"),
                    &[(nkv * hd) as u64, h as u64],
                    &fv(nkv * hd * h, 41, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_v.weight"),
                    &[(nkv * hd) as u64, h as u64],
                    &fv(nkv * hd * h, 42, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_output.weight"),
                    &[h as u64, (nh * hd) as u64],
                    &fv(h * nh * hd, 43, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("attn_q_norm.weight"),
                    &[hd as u64],
                    &fv(hd, 44, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("attn_k_norm.weight"),
                    &[hd as u64],
                    &fv(hd, 45, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("indexer.q_proj.weight"),
                    &[(inh * idh) as u64, h as u64],
                    &fv(inh * idh * h, 46, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("indexer.k_proj.weight"),
                    &[idh as u64, h as u64],
                    &fv(idh * h, 47, 0.03, 0.0),
                )
                .add_f32_tensor(
                    &p("indexer.q_norm.weight"),
                    &[idh as u64],
                    &fv(idh, 48, 0.01, 1.0),
                )
                .add_f32_tensor(
                    &p("indexer.k_norm.weight"),
                    &[idh as u64],
                    &fv(idh, 49, 0.01, 1.0),
                );
        }
    }
    std::fs::write(&path, gb.build()).expect("write q8 hc ple");

    let lens = std::collections::HashMap::from([
        ("ple_key.weight".to_string(), ch),
        ("ple_value.weight".to_string(), h),
        ("hc_attn_down_inject.weight".to_string(), lr + hc),
        ("hc_attn_up.weight".to_string(), ch),
        ("hc_ffn_down_inject.weight".to_string(), lr + hc),
        ("hc_ffn_up.weight".to_string(), ch),
        ("ffn_gate_shexp.weight".to_string(), nf),
        ("ffn_up_shexp.weight".to_string(), nf),
        ("output_hc_down.weight".to_string(), lr),
        ("output_hc_up.weight".to_string(), ch),
        ("output.weight".to_string(), vocab),
    ]);

    let tr = Arc::new(Mutex::new(AccelTrace::default()));
    let mut r_gpu = Qwen4CpuRunner::open(&path, 8).expect("open gpu");
    let mut mock = MockAccel::ok(Arc::clone(&tr));
    mock.q8_out_lens = lens.clone();
    r_gpu.gpu = Some(mock);
    // Pin MoE shared-expert pop order (`sh_g` vs `sh_u`) inside live `run_moe_with_step`:
    // swapping `(sh_u, sh_g)` changes `silu(sh_g) * sh_u` because `sh_g != sh_u` and `silu` is asymmetric.
    let x_sh = vec![0.3_f32; h];
    let sh_h_live = r_gpu
        .run_moe_with_step(0, &x_sh, |_, _, _, sh_h, _| Ok(sh_h.to_vec()))
        .expect("run_moe_with_step sh_h");
    let sh_g_direct = r_gpu
        .matvec_gpu_or_cpu(Some(0), "ffn_gate_shexp.weight", &x_sh)
        .expect("sh_g direct");
    let sh_u_direct = r_gpu
        .matvec_gpu_or_cpu(Some(0), "ffn_up_shexp.weight", &x_sh)
        .expect("sh_u direct");
    assert_ne!(sh_g_direct, sh_u_direct);
    let silu_f = |v: f32| v / (1.0 + (-v).exp());
    let want_sh_h: Vec<f32> = sh_g_direct
        .iter()
        .zip(&sh_u_direct)
        .map(|(&a, &b)| silu_f(a) * b)
        .collect();
    let swapped_sh_h: Vec<f32> = sh_u_direct
        .iter()
        .zip(&sh_g_direct)
        .map(|(&a, &b)| silu_f(a) * b)
        .collect();
    assert_eq!(
        sh_h_live, want_sh_h,
        "run_moe_with_step sh_g/sh_u pop order reversed"
    );
    assert_ne!(want_sh_h, swapped_sh_h);
    // Reset trace before asserting forward_token's exact q8_matvec_calls and multi_q8_batches.
    tr.lock().unwrap().q8_matvec_calls.clear();
    tr.lock().unwrap().multi_q8_batches.clear();
    r_gpu.reset();
    let gpu_logits = r_gpu.forward_token(1).expect("forward");
    assert_eq!(
        tr.lock().unwrap().q8_matvec_calls,
        vec![
            (Some(0), "ple_key.weight".to_string()),
            (Some(0), "ple_value.weight".to_string()),
            (Some(0), "hc_attn_down_inject.weight".to_string()),
            (Some(0), "hc_attn_up.weight".to_string()),
            (Some(0), "hc_ffn_down_inject.weight".to_string()),
            (Some(0), "hc_ffn_up.weight".to_string()),
            (Some(0), "ffn_gate_shexp.weight".to_string()),
            (Some(0), "ffn_up_shexp.weight".to_string()),
            (Some(1), "hc_attn_down_inject.weight".to_string()),
            (Some(1), "hc_attn_up.weight".to_string()),
            (Some(1), "hc_ffn_down_inject.weight".to_string()),
            (Some(1), "hc_ffn_up.weight".to_string()),
            (Some(1), "ffn_gate_shexp.weight".to_string()),
            (Some(1), "ffn_up_shexp.weight".to_string()),
            (None, "output_hc_down.weight".to_string()),
            (None, "output_hc_up.weight".to_string()),
            (None, "output.weight".to_string()),
        ]
    );
    assert_eq!(
        tr.lock().unwrap().multi_q8_batches,
        vec![
            (
                0,
                vec![
                    "ffn_gate_shexp.weight".to_string(),
                    "ffn_up_shexp.weight".to_string(),
                ],
            ),
            (
                1,
                vec![
                    "ffn_gate_shexp.weight".to_string(),
                    "ffn_up_shexp.weight".to_string(),
                ],
            ),
        ],
        "MoE shared expert pairs must batch via matvec_q8_multi_gpu"
    );

    // Error on ple_key, hc_attn_down_inject, ffn_gate_shexp, output_hc_down must preserve
    // self.ple + self.gpu, roll back CPU state, latch device-dirty, and recover on reset().
    for fail_key in [
        "ple_key.weight",
        "hc_attn_down_inject.weight",
        "ffn_gate_shexp.weight",
        "output_hc_down.weight",
    ] {
        let mut r_err = Qwen4CpuRunner::open(&path, 8).expect("open err");
        let snap_init = format!("{:?}", r_err.snapshot_state());
        let mut m_err = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
        m_err.q8_out_lens = lens.clone();
        m_err.fail_q8_key = Some(fail_key.to_string());
        r_err.gpu = Some(m_err);
        assert_eq!(
            r_err.forward_token(1).unwrap_err(),
            format!("q8 matvec boom: {fail_key}")
        );
        assert!(r_err.ple.is_some(), "{fail_key}: self.ple must be restored");
        assert!(r_err.gpu.is_some(), "{fail_key}: self.gpu must be restored");
        assert_eq!(format!("{:?}", r_err.snapshot_state()), snap_init);
        assert!(r_err
            .forward_token(1)
            .unwrap_err()
            .contains("device state dirty; call reset"));
        let mut m_ok = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
        m_ok.q8_out_lens = lens.clone();
        r_err.gpu = Some(m_ok);
        r_err.reset();
        assert_eq!(
            r_err.forward_token(1).expect("post-reset"),
            gpu_logits,
            "{fail_key}: post-reset logits must match fresh runner bit-for-bit"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ple_ram_preload_budget_parser_resident_gather_and_init_ple_boundaries() {
    use crate::gguf::qwen4exp_load::ENGRAM_TENSOR;
    use crate::qwen4_ple_gguf::{
        gather_ple_row, gather_ple_row_with, host_available_ram_bytes_from,
        parse_mem_available_bytes, should_preload_ple_table, PleGgufState,
        PLE_PRELOAD_HEADROOM_BYTES,
    };

    assert_eq!(PLE_PRELOAD_HEADROOM_BYTES, 8 * 1024 * 1024 * 1024);
    assert!(!should_preload_ple_table(0, u64::MAX));
    assert!(!should_preload_ple_table(1, PLE_PRELOAD_HEADROOM_BYTES));
    assert!(should_preload_ple_table(1, PLE_PRELOAD_HEADROOM_BYTES + 1));
    assert!(!should_preload_ple_table(u64::MAX, u64::MAX));
    assert!(should_preload_ple_table(
        u64::MAX - PLE_PRELOAD_HEADROOM_BYTES,
        u64::MAX
    ));

    assert_eq!(
        parse_mem_available_bytes("MemTotal: 1000 kB\nMemAvailable:   2048 kB\nMemFree: 512 kB\n"),
        Some(2048 * 1024)
    );
    assert_eq!(parse_mem_available_bytes("MemTotal: 1000 kB\n"), None);
    assert_eq!(parse_mem_available_bytes("MemAvailable: nope kB\n"), None);
    assert_eq!(
        parse_mem_available_bytes("MemAvailable: 18446744073709551615 kB\n"),
        None
    );
    assert_eq!(
        parse_mem_available_bytes("MemAvailable: 18014398509481983 kB\n"),
        Some(18_014_398_509_481_983 * 1024)
    );

    let dir = std::env::temp_dir().join(format!("qwen4-ple-preload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let ple_path = dir.join("tiny_ple.gguf");
    let no_ple_path = dir.join("tiny_no_ple.gguf");
    write_tiny_qwen4_gguf(&ple_path, true);
    write_tiny_qwen4_gguf(&no_ple_path, false);

    let reader = Qwen4SplitReader::open_from_shard(&ple_path).expect("open ple reader");
    let cfg = Qwen4CpuModelConfig::from_reader_with_ctx_limit(
        &reader,
        8,
        crate::qwen4_p1_state::MVP1_STATE_MAX_CTX,
    )
    .expect("cfg");
    let hc = HcShape {
        hidden: cfg.layer.attn.indexer.hidden,
        count: cfg.layer.hc_count,
        lowrank: cfg.layer.hc_lowrank,
        eps: cfg.layer.attn.indexer.eps,
    };
    let loc = reader.locate(ENGRAM_TENSOR).expect("engram tensor");
    let table_len = loc.byte_len;
    let total_rows = loc.dims[0];
    assert!(table_len > 0 && total_rows > 1);

    // Hermetic meminfo-file injection through init_ple_from_meminfo (runs on every OS):
    // missing path -> no preload; below-budget meminfo -> no preload; at-budget meminfo -> preloaded.
    let missing_mi = dir.join("no_meminfo");
    assert_eq!(host_available_ram_bytes_from(&missing_mi), None);
    let (_, st_mi_none) = init_ple_from_meminfo(&reader, &cfg, hc, &missing_mi)
        .expect("init_ple missing meminfo")
        .expect("ple present");
    assert!(!st_mi_none.has_resident_table());

    let low_kb = (table_len + PLE_PRELOAD_HEADROOM_BYTES - 1) / 1024;
    let low_mi = dir.join("meminfo_low");
    std::fs::write(&low_mi, format!("MemAvailable: {low_kb} kB\n")).expect("write low meminfo");
    assert_eq!(host_available_ram_bytes_from(&low_mi), Some(low_kb * 1024));
    let (_, st_mi_low) = init_ple_from_meminfo(&reader, &cfg, hc, &low_mi)
        .expect("init_ple low meminfo")
        .expect("ple present");
    assert!(!st_mi_low.has_resident_table());

    let fit_kb = (table_len + PLE_PRELOAD_HEADROOM_BYTES).div_ceil(1024);
    let fit_mi = dir.join("meminfo_fit");
    std::fs::write(&fit_mi, format!("MemAvailable: {fit_kb} kB\n")).expect("write fit meminfo");
    assert_eq!(host_available_ram_bytes_from(&fit_mi), Some(fit_kb * 1024));
    let (ng, st_mi_fit) = init_ple_from_meminfo(&reader, &cfg, hc, &fit_mi)
        .expect("init_ple fit meminfo")
        .expect("ple present");
    assert!(st_mi_fit.has_resident_table());

    // Exact byte-level budget boundaries via init_ple_with_budget:
    let (_, st_none) = init_ple_with_budget(&reader, &cfg, hc, None)
        .expect("init_ple None")
        .expect("ple present");
    assert!(!st_none.has_resident_table());
    let (_, st_low) = init_ple_with_budget(
        &reader,
        &cfg,
        hc,
        Some(table_len + PLE_PRELOAD_HEADROOM_BYTES - 1),
    )
    .expect("init_ple low budget")
    .expect("ple present");
    assert!(!st_low.has_resident_table());
    let (_, st_fit) = init_ple_with_budget(
        &reader,
        &cfg,
        hc,
        Some(table_len + PLE_PRELOAD_HEADROOM_BYTES),
    )
    .expect("init_ple exact budget")
    .expect("ple present");
    assert!(st_fit.has_resident_table());

    // Graceful fallback when preload I/O fails (e.g., truncated shard): init_ple_with_budget
    // must still succeed with table_bytes == None and record the non-fatal preload error.
    let io_err_path = dir.join("tiny_ple_io_err.gguf");
    std::fs::copy(&ple_path, &io_err_path).expect("copy io_err");
    let r_io_err = Qwen4SplitReader::open_from_shard(&io_err_path).expect("open io_err");
    std::fs::write(&io_err_path, b"").expect("truncate io_err");
    let (_, mut st_fallback) = init_ple_with_budget(&r_io_err, &cfg, hc, Some(u64::MAX))
        .expect("preload I/O failure must fall back to lazy pread instead of failing open")
        .expect("ple present");
    assert!(!st_fallback.has_resident_table());
    assert!(
        st_fallback
            .last_preload_error()
            .is_some_and(|e| !e.is_empty()),
        "init_ple_with_budget must surface preload I/O failure via last_preload_error"
    );
    assert_eq!(
        st_fallback.preload_table_with_budget(&reader, u64::MAX),
        Ok(true)
    );
    assert_eq!(st_fallback.last_preload_error(), None);

    let k = cfg.meta.ple_conv_kernel as usize;
    let mut st = PleGgufState::new(&ng, hc.count, hc.hidden, k, hc.eps).expect("fresh ple");
    assert!(!st.has_resident_table());
    assert_eq!(
        st.preload_table_with_budget(&reader, table_len + PLE_PRELOAD_HEADROOM_BYTES - 1),
        Ok(false)
    );
    assert!(!st.has_resident_table());
    assert_eq!(
        st.preload_table_with_budget(&reader, table_len + PLE_PRELOAD_HEADROOM_BYTES),
        Ok(true)
    );
    assert!(st.has_resident_table());
    st.reset();
    assert!(
        st.has_resident_table(),
        "reset() must preserve immutable preloaded PLE table"
    );

    let r_no_ple = Qwen4SplitReader::open_from_shard(&no_ple_path).expect("open no-ple");
    let mut st_no_ple =
        PleGgufState::new(&ng, hc.count, hc.hidden, k, hc.eps).expect("fresh no-ple");
    assert_eq!(
        st_no_ple.preload_table_with_budget(&r_no_ple, u64::MAX),
        Ok(false)
    );
    assert!(!st_no_ple.has_resident_table());

    let row1_disk = gather_ple_row(&reader, ENGRAM_TENSOR, 1).expect("disk row 1");
    let raw_table = reader
        .read_tensor_bytes(ENGRAM_TENSOR)
        .expect("read table bytes");
    let row1_ram =
        gather_ple_row_with(&reader, ENGRAM_TENSOR, 1, Some(&raw_table)).expect("ram row");
    assert_eq!(row1_ram, row1_disk);
    // Exact final row (end == buf.len()) kills `end <= buf.len()` -> `end < buf.len()` mutant;
    // row == total_rows and row == -1 kill `row >= rows` -> `row > rows` and negative-row mutants.
    let last_row = (total_rows - 1) as i64;
    let last_disk = gather_ple_row(&reader, ENGRAM_TENSOR, last_row).expect("disk last");
    let last_ram = gather_ple_row_with(&reader, ENGRAM_TENSOR, last_row, Some(&raw_table))
        .expect("ram last row must succeed when end == buf.len()");
    assert_eq!(last_ram, last_disk);
    assert!(
        gather_ple_row_with(&reader, ENGRAM_TENSOR, total_rows as i64, Some(&raw_table)).is_err()
    );
    assert!(gather_ple_row_with(&reader, ENGRAM_TENSOR, -1, Some(&raw_table)).is_err());
    assert_eq!(
        gather_ple_row_with(&reader, ENGRAM_TENSOR, 0, Some(&[0u8; 1])).unwrap_err(),
        "PLE resident slice out of bounds"
    );

    // Truncating the GGUF file on disk proves resident gather_ple_row_with AND
    // PleGgufState::step_with (gather_rows_cached -> self.table_bytes.as_deref()) never read disk.
    let trunc_path = dir.join("tiny_ple_trunc.gguf");
    std::fs::copy(&ple_path, &trunc_path).expect("copy");
    let r_trunc = Qwen4SplitReader::open_from_shard(&trunc_path).expect("open trunc");
    let mut st_trunc = PleGgufState::new(&ng, hc.count, hc.hidden, k, hc.eps).expect("st trunc");
    assert_eq!(
        st_trunc.preload_table_with_budget(&r_trunc, u64::MAX),
        Ok(true)
    );
    std::fs::write(&trunc_path, b"").expect("truncate");
    assert!(gather_ple_row(&r_trunc, ENGRAM_TENSOR, 1).is_err());
    assert_eq!(
        gather_ple_row_with(&r_trunc, ENGRAM_TENSOR, 1, Some(&raw_table))
            .expect("resident must succeed after disk truncation"),
        row1_disk
    );
    let ch = hc.count * hc.hidden;
    let ones = vec![1.0f32; ch];
    let cw = vec![0.1f32; ch * k];
    let hid = vec![0.25f32; ch];
    let ed = ng.embed_dim;
    let step_out = st_trunc
        .step_with(
            &r_trunc,
            &ng,
            (hc.count, hc.hidden, k),
            hc.eps,
            [&ones, &ones, &ones],
            &cw,
            [(ch, ed), (hc.hidden, ed)],
            &hid,
            &[1],
            |v| Ok(vec![v.iter().sum::<f32>() * 0.01; ch]),
            |v| Ok(vec![v.iter().sum::<f32>() * 0.01; hc.hidden]),
        )
        .expect("step_with must use preloaded table_bytes after disk truncation");
    assert_eq!(step_out.len(), ch);
    assert!(step_out.iter().all(|v| v.is_finite()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn init_ple_open_respects_meminfo_env_and_logs_preload_fallback() {
    use crate::gguf::qwen4exp_load::ENGRAM_TENSOR;
    use crate::qwen4_ple_gguf::PLE_PRELOAD_HEADROOM_BYTES;

    if let Ok(mode) = std::env::var("APR_PLE_SUBPROC_MODE") {
        let gguf = std::path::PathBuf::from(std::env::var("APR_PLE_SUBPROC_GGUF").expect("gguf"));
        match mode.as_str() {
            "low" => {
                let r = Qwen4CpuRunner::open(&gguf, 8).expect("open low");
                assert!(!r.ple.as_ref().expect("ple").1.has_resident_table());
                assert_eq!(r.ple_preload_error(), None);
            },
            "fit" => {
                let r = Qwen4CpuRunner::open(&gguf, 8).expect("open fit");
                assert!(r.ple.as_ref().expect("ple").1.has_resident_table());
                assert_eq!(r.ple_preload_error(), None);
            },
            "io_err" => {
                let r = Qwen4CpuRunner::open(&gguf, 8).expect("open base");
                let hc = r.hc_shape();
                let cfg = r.config().clone();
                let trunc = gguf.with_file_name("trunc_subproc.gguf");
                std::fs::copy(&gguf, &trunc).expect("copy");
                let reader = Qwen4SplitReader::open_from_shard(&trunc).expect("open trunc");
                std::fs::write(&trunc, b"").expect("truncate");
                let (_, st) = init_ple_with_budget(&reader, &cfg, hc, Some(u64::MAX))
                    .expect("fallback must not fail open")
                    .expect("ple present");
                assert!(!st.has_resident_table());
                assert!(st.last_preload_error().is_some_and(|e| !e.is_empty()));
            },
            "default_path" => {
                assert_eq!(ple_meminfo_path(), Path::new("/proc/meminfo"));
            },
            other => panic!("unexpected mode {other}"),
        }
        return;
    }

    let dir = std::env::temp_dir().join(format!("qwen4-ple-subproc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let ple_path = dir.join("tiny_ple.gguf");
    write_tiny_qwen4_gguf(&ple_path, true);
    let table_len = Qwen4SplitReader::open_from_shard(&ple_path)
        .expect("open")
        .locate(ENGRAM_TENSOR)
        .expect("engram")
        .byte_len;
    let low_mi = dir.join("meminfo_low");
    let fit_mi = dir.join("meminfo_fit");
    let low_kb = (table_len + PLE_PRELOAD_HEADROOM_BYTES - 1) / 1024;
    let fit_kb = (table_len + PLE_PRELOAD_HEADROOM_BYTES).div_ceil(1024);
    std::fs::write(&low_mi, format!("MemAvailable: {low_kb} kB\n")).expect("write low");
    std::fs::write(&fit_mi, format!("MemAvailable: {fit_kb} kB\n")).expect("write fit");

    let exe = std::env::current_exe().expect("current_exe");
    let out_def = std::process::Command::new(&exe)
        .args([
            "--exact",
            "qwen4_cpu_runner::tests::init_ple_open_respects_meminfo_env_and_logs_preload_fallback",
            "--nocapture",
        ])
        .env("APR_PLE_SUBPROC_MODE", "default_path")
        .env("APR_PLE_SUBPROC_GGUF", &ple_path)
        .env_remove("APR_PLE_MEMINFO_PATH")
        .output()
        .expect("spawn default_path child");
    let stdout_def = String::from_utf8_lossy(&out_def.stdout);
    assert!(
        out_def.status.success()
            && stdout_def.contains("running 1 test")
            && stdout_def.contains("1 passed"),
        "default_path failed: status={:?}\nstdout={stdout_def}",
        out_def.status
    );
    for (mode, mi) in [("low", &low_mi), ("fit", &fit_mi), ("io_err", &low_mi)] {
        let out = std::process::Command::new(&exe)
            .args([
                "--exact",
                "qwen4_cpu_runner::tests::init_ple_open_respects_meminfo_env_and_logs_preload_fallback",
                "--nocapture",
            ])
            .env("APR_PLE_SUBPROC_MODE", mode)
            .env("APR_PLE_SUBPROC_GGUF", &ple_path)
            .env("APR_PLE_MEMINFO_PATH", mi)
            .output()
            .expect("spawn child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success()
                && stdout.contains("running 1 test")
                && stdout.contains("1 passed"),
            "mode={mode} failed: status={:?}\nstdout={stdout}\nstderr={stderr}",
            out.status
        );
        if mode == "io_err" {
            assert!(
                stderr.contains("[apr] PLE RAM preload skipped (using lazy pread):"),
                "expected preload fallback log on stderr, got: {stderr}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
