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
    fail_moe: bool,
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
            fail_moe: false,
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
        if self.fail_moe {
            return Err("moe boom".into());
        }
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
    // F32 fixture with GPU attached: all matvecs + MoE + logits fall back to CPU -> (0, 40) across 2 tokens.
    let (f32_g, f32_c) = r_f32.gpu_op_counts();
    assert_eq!(f32_g, 0, "F32 fixture must record 0 Q8/BF16/MoE GPU ops");
    assert_eq!(
        f32_c, 40,
        "F32 fixture must record exact CPU fallback ops (20/tok * 2)"
    );
    assert!(!r_f32.gpu_fully_engaged());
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

    // BF16 output.weight (+1) + 2 Q8_0 MoE steps (+2) hit GPU while 21 F32 ops fall back to CPU.
    assert_eq!(
        r_gpu.gpu_op_counts(),
        (3, 21),
        "BF16 lm_head_gpu + Q8_0 MoE must record 3 gpu_ops alongside 21 F32 CPU fallback ops"
    );
    assert!(!r_gpu.gpu_fully_engaged());

    // Error and NaN from lm_head_gpu must fail closed AND roll back the entire snapshot state.
    let mut r_err = Qwen4CpuRunner::open(&path, 8).expect("open err");
    let snap_init = format!("{:?}", r_err.snapshot_state());
    let mut a_err = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    a_err.fail_lm_head = true;
    r_err.gpu = Some(a_err);
    assert_eq!(r_err.forward_token(1).unwrap_err(), "lm_head boom");
    assert_eq!(
        r_err.gpu_op_counts(),
        (2, 21),
        "failed lm_head_gpu must not increment gpu_ops beyond the 2 MoE ops"
    );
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
    let bf16_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        fv(rows * cols, seed, 0.03, 0.0)
            .into_iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    };
    let write_hc_ple_gguf = |out_path: &std::path::Path, mode: u8| {
        let bf16_dense = mode == 1;
        let f16_fb = mode == 2;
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
            .add_f32_tensor("output_hc_norm.weight", &[ch as u64], &fv(ch, 2, 0.01, 1.0));
        gb = if f16_fb {
            gb.add_f16_tensor(
                "output_hc_down.weight",
                &[lr as u64, ch as u64],
                &vec![0u8; lr * ch * 2],
            )
            .add_q8_0_tensor(
                "output_hc_up.weight",
                &[ch as u64, lr as u64],
                &q8_mat(ch, lr),
            )
        } else if bf16_dense {
            gb.add_bf16_tensor(
                "output_hc_down.weight",
                &[lr as u64, ch as u64],
                &bf16_mat(lr, ch, 3),
            )
            .add_bf16_tensor(
                "output_hc_up.weight",
                &[ch as u64, lr as u64],
                &bf16_mat(ch, lr, 4),
            )
        } else {
            gb.add_q8_0_tensor(
                "output_hc_down.weight",
                &[lr as u64, ch as u64],
                &q8_mat(lr, ch),
            )
            .add_q8_0_tensor(
                "output_hc_up.weight",
                &[ch as u64, lr as u64],
                &q8_mat(ch, lr),
            )
        }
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
                );
            gb = if f16_fb {
                gb.add_f16_tensor(
                    &p("ffn_gate_inp_shexp.weight"),
                    &[1, h as u64],
                    &vec![0u8; h * 2],
                )
            } else {
                gb.add_f32_tensor(
                    &p("ffn_gate_inp_shexp.weight"),
                    &[1, h as u64],
                    &fv(h, il + 17, 0.03, 0.0),
                )
            };
            gb = if f16_fb && il == 1 {
                gb.add_f16_tensor(
                    &p("ffn_gate_exps.weight"),
                    &[nx as u64, nf as u64, h as u64],
                    &vec![0u8; nx * nf * h * 2],
                )
            } else {
                gb.add_q8_0_tensor(
                    &p("ffn_gate_exps.weight"),
                    &[nx as u64, nf as u64, h as u64],
                    &q8_mat(nx * nf, h),
                )
            }
            .add_q8_0_tensor(
                &p("ffn_up_exps.weight"),
                &[nx as u64, nf as u64, h as u64],
                &q8_mat(nx * nf, h),
            );
            gb = if bf16_dense {
                gb.add_f32_tensor(
                    &p("ffn_down_exps.weight"),
                    &[nx as u64, h as u64, nf as u64],
                    &fv(nx * h * nf, il + 18, 0.03, 0.0),
                )
            } else {
                gb.add_q8_0_tensor(
                    &p("ffn_down_exps.weight"),
                    &[nx as u64, h as u64, nf as u64],
                    &q8_mat(nx * h, nf),
                )
            }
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
                gb = if f16_fb {
                    gb.add_f16_tensor(
                        &p("ple_key.weight"),
                        &[ch as u64, ple_e as u64],
                        &vec![0u8; ch * ple_e * 2],
                    )
                    .add_q8_0_tensor(
                        &p("ple_value.weight"),
                        &[h as u64, ple_e as u64],
                        &q8_mat(h, ple_e),
                    )
                } else if bf16_dense {
                    gb.add_bf16_tensor(
                        &p("ple_key.weight"),
                        &[ch as u64, ple_e as u64],
                        &bf16_mat(ch, ple_e, 5),
                    )
                    .add_bf16_tensor(
                        &p("ple_value.weight"),
                        &[h as u64, ple_e as u64],
                        &bf16_mat(h, ple_e, 6),
                    )
                } else {
                    gb.add_q8_0_tensor(
                        &p("ple_key.weight"),
                        &[ch as u64, ple_e as u64],
                        &q8_mat(ch, ple_e),
                    )
                    .add_q8_0_tensor(
                        &p("ple_value.weight"),
                        &[h as u64, ple_e as u64],
                        &q8_mat(h, ple_e),
                    )
                }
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
        std::fs::write(out_path, gb.build()).expect("write hc ple");
    };
    write_hc_ple_gguf(&path, 0);

    // Pin BF16 (qtype=30) dense GPU dispatch across run_ple, matvec_gpu_or_cpu, and logits_with_hc_gpu
    // (kills reverting supports_dense_gpu_matvec_spec -> supports_q8_matvec_spec at all 3 sites).
    let bf16_path = dir.join("tiny_bf16_hc_ple.gguf");
    write_hc_ple_gguf(&bf16_path, 1);
    let mut r_bf16 = Qwen4CpuRunner::open(&bf16_path, 8).expect("open bf16 hc ple");
    let tr_bf16 = Arc::new(Mutex::new(AccelTrace::default()));
    let mut m_bf16 = MockAccel::ok(Arc::clone(&tr_bf16));
    m_bf16.q8_out_lens = std::collections::HashMap::from([
        ("ple_key.weight".to_string(), ch),
        ("ple_value.weight".to_string(), h),
        ("output_hc_down.weight".to_string(), lr),
        ("output_hc_up.weight".to_string(), ch),
        ("output.weight".to_string(), vocab),
    ]);
    r_bf16.gpu = Some(m_bf16);
    let _ = r_bf16.run_ple(0, 1, &vec![0.1; ch]).expect("bf16 run_ple");
    assert_eq!(
        r_bf16.gpu_op_counts(),
        (2, 0),
        "BF16 PLE must dispatch to GPU"
    );
    assert_eq!(r_bf16.first_cpu_fallback(), None);
    let _ = r_bf16
        .matvec_gpu_or_cpu(Some(0), "ple_key.weight", &vec![0.1; ple_e])
        .expect("bf16 matvec_gpu_or_cpu");
    assert_eq!(
        r_bf16.gpu_op_counts(),
        (3, 0),
        "BF16 matvec_gpu_or_cpu must dispatch to GPU"
    );
    let _ = r_bf16
        .logits_with_hc_gpu(&vec![0.1; ch], "output_hc")
        .expect("bf16 logits_with_hc_gpu");
    assert_eq!(
        r_bf16.gpu_op_counts(),
        (6, 0),
        "BF16 logits_with_hc_gpu must dispatch to GPU"
    );
    assert_eq!(r_bf16.first_cpu_fallback(), None);
    assert!(r_bf16.gpu_fully_engaged());
    let bf16_calls = &tr_bf16.lock().expect("trace").q8_matvec_calls;
    assert_eq!(
        *bf16_calls,
        vec![
            (Some(0), "ple_key.weight".to_string()),
            (Some(0), "ple_value.weight".to_string()),
            (Some(0), "ple_key.weight".to_string()),
            (None, "output_hc_down.weight".to_string()),
            (None, "output_hc_up.weight".to_string()),
            (None, "output.weight".to_string()),
        ]
    );
    // Pin run_moe non-F32 expert qtype fallback recording (ffn_gate_exps is Q8_0=8, ffn_down_exps is F32
    // so supports_moe_gpu_for_reader returns false -> CPU fallback records exact qtype=8, killing m[1].1 -> 0).
    let _ = r_bf16
        .run_moe(0, &vec![0.1; h])
        .expect("run_moe q8_0 gate fallback");
    assert_eq!(
        r_bf16.first_cpu_fallback(),
        Some(("blk.0.ffn_gate_exps.weight", crate::gguf::GGUF_TYPE_Q8_0)),
        "run_moe fallback must record exact non-F32 ffn_gate_exps qtype (Q8_0=8)"
    );

    // Pin non-F32 (F16, qtype=1) fallback qtype + tensor name across ALL 4 remaining sites:
    // matvec_gpu_or_cpu (:458), run_ple (:441), logits_with_hc_gpu (:582), run_moe_with_step shared gate (:611).
    let f16_fb_path = dir.join("tiny_f16_fb_hc_ple.gguf");
    write_hc_ple_gguf(&f16_fb_path, 2);
    let mut r_f16_fb = Qwen4CpuRunner::open(&f16_fb_path, 8).expect("open f16 fb");
    let mut m_f16_fb = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
    m_f16_fb.q8_out_lens = std::collections::HashMap::from([
        ("ple_value.weight".to_string(), h),
        ("output_hc_up.weight".to_string(), ch),
        ("output.weight".to_string(), vocab),
        ("ffn_gate_shexp.weight".to_string(), nf),
        ("ffn_up_shexp.weight".to_string(), nf),
    ]);
    r_f16_fb.gpu = Some(m_f16_fb);
    let _ = r_f16_fb
        .matvec_gpu_or_cpu(Some(0), "ple_key.weight", &vec![0.1; ple_e])
        .expect("f16 matvec_gpu_or_cpu fallback");
    assert_eq!(
        r_f16_fb.first_cpu_fallback(),
        Some(("blk.0.ple_key.weight", crate::gguf::GGUF_TYPE_F16)),
        "matvec_gpu_or_cpu fallback must record exact non-zero qtype (F16=1)"
    );
    r_f16_fb.reset();
    let _ = r_f16_fb
        .run_ple(0, 1, &vec![0.1; ch])
        .expect("f16 run_ple fallback");
    assert_eq!(
        r_f16_fb.first_cpu_fallback(),
        Some(("blk.0.ple_key.weight", crate::gguf::GGUF_TYPE_F16)),
        "run_ple fallback must record exact non-zero qtype (F16=1)"
    );
    r_f16_fb.reset();
    let _ = r_f16_fb
        .logits_with_hc_gpu(&vec![0.1; ch], "output_hc")
        .expect("f16 logits_with_hc_gpu fallback");
    assert_eq!(
        r_f16_fb.first_cpu_fallback(),
        Some(("output_hc_down.weight", crate::gguf::GGUF_TYPE_F16)),
        "logits_with_hc_gpu fallback must record exact non-zero qtype (F16=1)"
    );
    r_f16_fb.reset();
    let _ = r_f16_fb
        .run_moe_with_step(0, &vec![0.1; h], |_, _, _, _, _| Ok(vec![0.0; h]))
        .expect("f16 shared-gate fallback");
    assert_eq!(
        r_f16_fb.first_cpu_fallback(),
        Some(("blk.0.ffn_gate_inp_shexp.weight", crate::gguf::GGUF_TYPE_F16)),
        "run_moe_with_step shared-gate fallback must record exact name + F16 qtype when router is F32"
    );
    // (S1 + S2) Pin layer il=1 formatting (kills blk.{il}. -> blk.0. at :611/:628) AND
    // distinct ffn_gate_exps=F16(1) vs ffn_up_exps=Q8_0(8) (kills m[1].1 -> m[2].1 at :628).
    r_f16_fb.reset();
    let _ = r_f16_fb
        .run_moe_with_step(1, &vec![0.1; h], |_, _, _, _, _| Ok(vec![0.0; h]))
        .expect("f16 shared-gate fallback layer 1");
    assert_eq!(
        r_f16_fb.first_cpu_fallback(),
        Some((
            "blk.1.ffn_gate_inp_shexp.weight",
            crate::gguf::GGUF_TYPE_F16
        )),
        "run_moe_with_step layer 1 must format blk.1.ffn_gate_inp_shexp.weight"
    );
    r_f16_fb.reset();
    let _ = r_f16_fb
        .run_moe(1, &vec![0.1; h])
        .expect("f16 gate_exps fallback layer 1");
    assert_eq!(
        r_f16_fb.first_cpu_fallback(),
        Some(("blk.1.ffn_gate_exps.weight", crate::gguf::GGUF_TYPE_F16)),
        "run_moe layer 1 must format blk.1.ffn_gate_exps.weight with F16=1 (distinct from up_exps Q8_0=8)"
    );
    // Pin CPU-only (gpu == None) guard across ALL 5 sites: none may record first_cpu_fallback
    // (kills removing `if gpu.is_some()` guard at run_ple :430, matvec_gpu_or_cpu :458,
    // logits_with_hc_gpu :581, run_moe_with_step :606/:611, and run_moe :628).
    r_f16_fb.gpu = None;
    r_f16_fb.reset();
    let _ = r_f16_fb
        .matvec_gpu_or_cpu(Some(0), "ple_key.weight", &vec![0.1; ple_e])
        .expect("cpu-only f16 matvec_gpu_or_cpu");
    assert_eq!(r_f16_fb.first_cpu_fallback(), None);
    let _ = r_f16_fb
        .run_ple(0, 1, &vec![0.1; ch])
        .expect("cpu-only f16 run_ple");
    assert_eq!(r_f16_fb.first_cpu_fallback(), None);
    let _ = r_f16_fb
        .logits_with_hc_gpu(&vec![0.1; ch], "output_hc")
        .expect("cpu-only f16 logits_with_hc_gpu");
    assert_eq!(r_f16_fb.first_cpu_fallback(), None);
    let _ = r_f16_fb
        .run_moe_with_step(0, &vec![0.1; h], |_, _, _, _, _| Ok(vec![0.0; h]))
        .expect("cpu-only f16 run_moe_with_step");
    assert_eq!(r_f16_fb.first_cpu_fallback(), None);
    let _ = r_f16_fb
        .run_moe(0, &vec![0.1; h])
        .expect("cpu-only f16 run_moe");
    assert_eq!(r_f16_fb.first_cpu_fallback(), None);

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
    // Mixed Q8_0 + F32 fixture: GPU ran 19 ops (17 Q8_0 matvecs + 2 MoE steps) while F32 attn
    // weights fell back to CPU (7 ops: 3 GDN + 4 QSA) -> gpu_fully_engaged() MUST be false!
    assert_eq!(r_gpu.gpu_op_counts(), (19, 7));
    assert!(
        !r_gpu.gpu_fully_engaged(),
        "mixed GPU/CPU fallback must report gpu_fully_engaged() == false"
    );
    // reset() and reset_checked() must both zero op counters.
    r_gpu.reset();
    assert_eq!(r_gpu.gpu_op_counts(), (0, 0));
    assert!(!r_gpu.gpu_fully_engaged());
    // Pure GPU op sequence on Q8_0 tensors -> gpu_ops > 0, cpu_fallback_ops == 0 -> true!
    let _ = r_gpu
        .matvec_gpu_or_cpu(Some(0), "hc_attn_down_inject.weight", &vec![0.1; ch])
        .expect("q8 single");
    assert_eq!(r_gpu.gpu_op_counts(), (1, 0));
    assert!(r_gpu.gpu_fully_engaged());
    let _ = r_gpu
        .matvec_gpu_or_cpu_multi(0, &["ffn_gate_shexp.weight", "ffn_up_shexp.weight"], &x_sh)
        .expect("q8 multi");
    assert_eq!(r_gpu.gpu_op_counts(), (3, 0));
    assert!(r_gpu.gpu_fully_engaged());
    let _ = r_gpu.run_moe(0, &x_sh).expect("moe gpu");
    // run_moe: +2 (multi shared) + 1 (step_moe_gpu) = +3 gpu_ops, 0 fallback.
    assert_eq!(r_gpu.gpu_op_counts(), (6, 0));
    assert!(r_gpu.gpu_fully_engaged());
    let _ = r_gpu.run_ple(0, 1, &vec![0.1; ch]).expect("ple gpu");
    assert_eq!(r_gpu.gpu_op_counts(), (8, 0));
    assert!(r_gpu.gpu_fully_engaged());
    let _ = r_gpu
        .logits_with_hc_gpu(&vec![0.1; ch], "output_hc")
        .expect("logits gpu");
    assert_eq!(r_gpu.gpu_op_counts(), (11, 0));
    assert!(r_gpu.gpu_fully_engaged());
    // One F32 fallback immediately flips gpu_fully_engaged() to false.
    let _ = r_gpu
        .matvec_gpu_or_cpu(Some(0), "ssm_beta_alpha.weight", &x_sh)
        .expect("f32 fallback");
    assert_eq!(r_gpu.gpu_op_counts(), (11, 1));
    assert!(!r_gpu.gpu_fully_engaged());
    r_gpu.reset_checked().expect("reset_checked");
    assert_eq!(r_gpu.gpu_op_counts(), (0, 0));
    // CPU-only runner (gpu: None) never increments either counter.
    let mut r_cpu = Qwen4CpuRunner::open(&path, 8).expect("open cpu");
    let _ = r_cpu.forward_token(1).expect("cpu forward");
    assert_eq!(r_cpu.gpu_op_counts(), (0, 0));
    assert!(!r_cpu.gpu_fully_engaged());
    // F32 router/shared-gate guard in run_moe_with_step: non-F32 (Q8_0) router or shared-gate
    // counts as cpu_fallback_ops += 1 when GPU is attached, and 0 when CPU-only.
    {
        let mut r_q8_gate = Qwen4CpuRunner::open(&path, 8).expect("open q8 gate");
        let mut m_g = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
        m_g.q8_out_lens = lens.clone();
        r_q8_gate.gpu = Some(m_g);
        let q8_router: Raw = (
            "blk.0.ffn_gate_inp.weight".into(),
            crate::gguf::GGUF_TYPE_Q8_0,
            vec![nx as u64, h as u64],
            Arc::from(q8_mat(nx, h)),
        );
        r_q8_gate
            .raw_cache
            .lock()
            .unwrap()
            .1
            .insert("blk.0.ffn_gate_inp.weight".to_string(), q8_router);
        let _ = r_q8_gate.run_moe(0, &x_sh).expect("q8 router moe");
        assert_eq!(
            r_q8_gate.gpu_op_counts(),
            (3, 1),
            "non-F32 ffn_gate_inp.weight must increment cpu_fallback_ops by 1"
        );
        assert!(!r_q8_gate.gpu_fully_engaged());
        let q8_sg: Raw = (
            "blk.0.ffn_gate_inp_shexp.weight".into(),
            crate::gguf::GGUF_TYPE_Q8_0,
            vec![1, h as u64],
            Arc::from(q8_mat(1, h)),
        );
        r_q8_gate
            .raw_cache
            .lock()
            .unwrap()
            .1
            .insert("blk.0.ffn_gate_inp_shexp.weight".to_string(), q8_sg);
        r_q8_gate.reset();
        let _ = r_q8_gate.run_moe(0, &x_sh).expect("q8 router+sg moe");
        assert_eq!(
            r_q8_gate.gpu_op_counts(),
            (3, 2),
            "non-F32 router + shared-gate must increment cpu_fallback_ops by 2"
        );
        assert_eq!(
            r_q8_gate.first_cpu_fallback(),
            Some(("blk.0.ffn_gate_inp.weight", 8)),
            "first_cpu_fallback must record the FIRST offending tensor and not overwrite"
        );
        // (S1) Pin layer il=1 router formatting (kills blk.{il}. -> blk.0. at :606).
        let q8_router1: Raw = (
            "blk.1.ffn_gate_inp.weight".into(),
            crate::gguf::GGUF_TYPE_Q8_0,
            vec![nx as u64, h as u64],
            Arc::from(q8_mat(nx, h)),
        );
        r_q8_gate
            .raw_cache
            .lock()
            .unwrap()
            .1
            .insert("blk.1.ffn_gate_inp.weight".to_string(), q8_router1);
        r_q8_gate.reset();
        let _ = r_q8_gate
            .run_moe_with_step(1, &x_sh, |_, _, _, _, _| Ok(vec![0.0; h]))
            .expect("q8 router layer 1");
        assert_eq!(
            r_q8_gate.first_cpu_fallback(),
            Some(("blk.1.ffn_gate_inp.weight", 8)),
            "run_moe_with_step layer 1 must format blk.1.ffn_gate_inp.weight"
        );
        // Pin run_ple CPU fallback branch (c_ops += 1) with GPU attached on F32 ple_key/ple_value.
        let ple_path = dir.join("tiny_ple_f32_fallback.gguf");
        write_tiny_qwen4_gguf(&ple_path, true);
        let mut r_ple_fb = Qwen4CpuRunner::open(&ple_path, 8).expect("open ple f32");
        r_ple_fb.gpu = Some(MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default()))));
        let ch_fb = r_ple_fb.hc.count * r_ple_fb.hc.hidden;
        let _ = r_ple_fb
            .run_ple(0, 1, &vec![0.1; ch_fb])
            .expect("ple f32 fallback");
        assert_eq!(
            r_ple_fb.gpu_op_counts(),
            (0, 2),
            "F32 ple_key + ple_value with GPU attached must record (0, 2)"
        );
        assert_eq!(
            r_ple_fb.first_cpu_fallback(),
            Some(("blk.0.ple_key.weight", crate::gguf::GGUF_TYPE_F32)),
            "run_ple fallback must record first offending PLE tensor + qtype"
        );
        assert!(!r_ple_fb.gpu_fully_engaged());
        r_ple_fb
            .reset_checked()
            .expect("reset_checked clears fallback");
        assert_eq!(r_ple_fb.first_cpu_fallback(), None);
        // Pin run_ple error commit guard (if res.is_ok()): fail on 2nd mv (ple_value) AFTER ple_key succeeds!
        let mut r_ple_err2 = Qwen4CpuRunner::open(&path, 8).expect("open ple err2");
        let mut m_e2 = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
        m_e2.q8_out_lens = lens.clone();
        m_e2.fail_q8_key = Some("ple_value.weight".to_string());
        r_ple_err2.gpu = Some(m_e2);
        assert!(r_ple_err2.run_ple(0, 1, &vec![0.1; ch]).is_err());
        assert_eq!(
            r_ple_err2.gpu_op_counts(),
            (0, 0),
            "ple_value failure after ple_key success must not commit g_ops"
        );
        assert_eq!(
            r_ple_err2.first_cpu_fallback(),
            None,
            "run_ple error must not commit first_cpu_fallback"
        );
        r_q8_gate.gpu = None;
        r_q8_gate.reset();
        assert_eq!(r_q8_gate.first_cpu_fallback(), None);
        // Pin first_cpu_fallback on matvec_gpu_or_cpu (F32 fallback), logits_with_hc_gpu, and run_moe.
        let _ = r_ple_fb
            .matvec_gpu_or_cpu(Some(0), "ple_key.weight", &vec![0.1; ch_fb])
            .expect("matvec_gpu_or_cpu f32 fallback");
        assert_eq!(
            r_ple_fb.first_cpu_fallback(),
            Some(("blk.0.ple_key.weight", crate::gguf::GGUF_TYPE_F32))
        );
        // (S3) Subsequent run_ple and logits_with_hc_gpu calls must NOT clobber earlier first_cpu_fallback.
        let _ = r_ple_fb
            .logits_with_hc_gpu(&vec![0.1; ch_fb], "output_hc")
            .expect("logits_with_hc_gpu keeps earlier fallback");
        assert_eq!(
            r_ple_fb.first_cpu_fallback(),
            Some(("blk.0.ple_key.weight", crate::gguf::GGUF_TYPE_F32)),
            "logits_with_hc_gpu must not clobber earlier first_cpu_fallback"
        );
        let _ = r_ple_fb
            .run_ple(0, 1, &vec![0.1; ch_fb])
            .expect("run_ple keeps earlier fallback");
        assert_eq!(
            r_ple_fb.first_cpu_fallback(),
            Some(("blk.0.ple_key.weight", crate::gguf::GGUF_TYPE_F32)),
            "run_ple must not clobber earlier first_cpu_fallback"
        );
        // (S3) Even when run_ple/logits succeed with 0 new fallbacks (first_fb == None), earlier fallback stays intact.
        let mut r_keep = Qwen4CpuRunner::open(&path, 8).expect("open keep");
        let mut m_keep = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
        m_keep.q8_out_lens = lens.clone();
        r_keep.gpu = Some(m_keep);
        r_keep.note_cpu_fallback("earlier.tensor", 12);
        let _ = r_keep
            .run_ple(0, 1, &vec![0.1; ch])
            .expect("gpu-only run_ple");
        assert_eq!(
            r_keep.first_cpu_fallback(),
            Some(("earlier.tensor", 12)),
            "GPU-only run_ple (first_fb=None) must not clobber earlier first_cpu_fallback"
        );
        let _ = r_keep
            .logits_with_hc_gpu(&vec![0.1; ch], "output_hc")
            .expect("gpu-only logits_with_hc_gpu");
        assert_eq!(
            r_keep.first_cpu_fallback(),
            Some(("earlier.tensor", 12)),
            "GPU-only logits_with_hc_gpu (first_fb=None) must not clobber earlier first_cpu_fallback"
        );
        r_ple_fb.reset();
        let _ = r_ple_fb
            .logits_with_hc_gpu(&vec![0.1; ch_fb], "output_hc")
            .expect("logits_with_hc_gpu f32 fallback");
        assert_eq!(
            r_ple_fb.first_cpu_fallback(),
            Some(("output_hc_down.weight", crate::gguf::GGUF_TYPE_F32))
        );
        r_ple_fb.reset();
        let _ = r_ple_fb
            .run_moe(0, &vec![0.1; r_ple_fb.hc.hidden])
            .expect("run_moe f32 fallback");
        assert_eq!(
            r_ple_fb.first_cpu_fallback(),
            Some(("blk.0.ffn_gate_exps.weight", crate::gguf::GGUF_TYPE_F32))
        );
        // (S2) CPU-only runner (gpu == None) must NOT record first_cpu_fallback in matvec_gpu_or_cpu.
        r_ple_fb.gpu = None;
        r_ple_fb.reset();
        let _ = r_ple_fb
            .matvec_gpu_or_cpu(Some(0), "ple_key.weight", &vec![0.1; ch_fb])
            .expect("cpu-only matvec_gpu_or_cpu");
        assert_eq!(
            r_ple_fb.first_cpu_fallback(),
            None,
            "CPU-only matvec_gpu_or_cpu must not record first_cpu_fallback"
        );
        let _ = r_q8_gate
            .run_moe_with_step(0, &x_sh, |_, _, _, _, _| Ok(vec![0.0; h]))
            .expect("cpu-only q8 router+sg");
        assert_eq!(r_q8_gate.gpu_op_counts(), (0, 0));
        assert_eq!(r_q8_gate.first_cpu_fallback(), None);

        // Pin (5) matvec_gpu_or_cpu CPU-branch ? error does not increment cpu_fallback_ops.
        let mut r_cpu_err = Qwen4CpuRunner::open(&path, 8).expect("open cpu err");
        r_cpu_err.gpu = Some(MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default()))));
        assert!(r_cpu_err
            .matvec_gpu_or_cpu(Some(0), "ssm_beta_alpha.weight", &[0.0])
            .is_err());
        assert_eq!(
            r_cpu_err.gpu_op_counts(),
            (0, 0),
            "CPU matvec error with GPU attached must not increment cpu_fallback_ops"
        );

        // Pin (6) logits_with_hc_gpu CPU-branch ? error does not increment c_ops.
        let mut r_log_cpu = Qwen4CpuRunner::open(&ple_path, 8).expect("open log cpu err");
        r_log_cpu.gpu = Some(MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default()))));
        let bad_hc: Raw = (
            "output_hc_down.weight".into(),
            crate::gguf::GGUF_TYPE_F32,
            vec![1, 1],
            Arc::from(0.0f32.to_le_bytes().to_vec()),
        );
        r_log_cpu
            .raw_cache
            .lock()
            .unwrap()
            .1
            .insert("output_hc_down.weight".to_string(), bad_hc);
        assert!(r_log_cpu
            .logits_with_hc_gpu(&vec![0.1; ch_fb], "output_hc")
            .is_err());
        assert_eq!(
            r_log_cpu.gpu_op_counts(),
            (0, 0),
            "logits CPU closure error must not increment cpu_fallback_ops"
        );

        // Pin (7) logits_with_hc_gpu 2nd closure mv (output_hc_up) error after 1st succeeds
        // must not commit g_ops/c_ops before hid_res?.
        let mut r_log_up = Qwen4CpuRunner::open(&path, 8).expect("open log up err");
        let mut m_up = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
        m_up.q8_out_lens = lens.clone();
        m_up.fail_q8_key = Some("output_hc_up.weight".to_string());
        r_log_up.gpu = Some(m_up);
        assert!(r_log_up
            .logits_with_hc_gpu(&vec![0.1; ch], "output_hc")
            .is_err());
        assert_eq!(
            r_log_up.gpu_op_counts(),
            (0, 0),
            "output_hc_up failure after output_hc_down success must not commit g_ops"
        );

        // Pin (8) run_moe GPU-branch ? error (fail_moe) must not increment gpu_ops for run_moe.
        let mut r_moe_err = Qwen4CpuRunner::open(&path, 8).expect("open moe err");
        let mut m_moe = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
        m_moe.q8_out_lens = lens.clone();
        m_moe.fail_moe = true;
        r_moe_err.gpu = Some(m_moe);
        assert_eq!(r_moe_err.run_moe(0, &x_sh).unwrap_err(), "moe boom");
        assert_eq!(
            r_moe_err.gpu_op_counts(),
            (2, 0),
            "run_moe error must only count the 2 succeeded shared-expert matvecs, not run_moe"
        );

        // Pin (S5) run_ple with gpu == None must not increment cpu_fallback_ops.
        let mut r_ple_cpu_only = Qwen4CpuRunner::open(&ple_path, 8).expect("open ple cpu only");
        let _ = r_ple_cpu_only
            .run_ple(0, 1, &vec![0.1; ch_fb])
            .expect("ple cpu only");
        assert_eq!(
            r_ple_cpu_only.gpu_op_counts(),
            (0, 0),
            "run_ple with gpu=None must keep gpu_op_counts at (0, 0)"
        );

        // Pin (S6) run_moe_with_step router & shared-gate ? errors must not increment cpu_fallback_ops.
        let mut r_moe_s6 = Qwen4CpuRunner::open(&path, 8).expect("open moe s6");
        let mut m_s6 = MockAccel::ok(Arc::new(Mutex::new(AccelTrace::default())));
        m_s6.q8_out_lens = lens.clone();
        r_moe_s6.gpu = Some(m_s6);
        let q8_router_s6: Raw = (
            "blk.0.ffn_gate_inp.weight".into(),
            crate::gguf::GGUF_TYPE_Q8_0,
            vec![nx as u64, h as u64],
            Arc::from(q8_mat(nx, h)),
        );
        r_moe_s6
            .raw_cache
            .lock()
            .unwrap()
            .1
            .insert("blk.0.ffn_gate_inp.weight".to_string(), q8_router_s6);
        assert!(r_moe_s6.run_moe(0, &[0.0]).is_err());
        assert_eq!(
            r_moe_s6.gpu_op_counts(),
            (0, 0),
            "router matvec error must not increment cpu_fallback_ops"
        );
        let bad_q8_sg: Raw = (
            "blk.0.ffn_gate_inp_shexp.weight".into(),
            crate::gguf::GGUF_TYPE_Q8_0,
            vec![1, 64],
            Arc::from(q8_mat(1, 64)),
        );
        r_moe_s6
            .raw_cache
            .lock()
            .unwrap()
            .1
            .insert("blk.0.ffn_gate_inp_shexp.weight".to_string(), bad_q8_sg);
        assert!(r_moe_s6.run_moe(0, &x_sh).is_err());
        assert_eq!(
            r_moe_s6.gpu_op_counts(),
            (0, 1),
            "shared-gate matvec error after Q8 router must leave cpu_fallback_ops at 1 (not 2)"
        );
    }
    // Truth-table pins for qwen4_gpu_fully_engaged (kills boundary & conjunct mutants).
    assert!(!qwen4_gpu_fully_engaged(false, 0, 0));
    assert!(!qwen4_gpu_fully_engaged(false, 5, 0));
    assert!(!qwen4_gpu_fully_engaged(true, 0, 0));
    assert!(qwen4_gpu_fully_engaged(true, 1, 0));
    assert!(!qwen4_gpu_fully_engaged(true, 5, 1));
    assert!(!qwen4_gpu_fully_engaged(true, 0, 1));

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
        let want_err_counts = match fail_key {
            "ple_key.weight" => (0, 0),
            "hc_attn_down_inject.weight" => (2, 0),
            "ffn_gate_shexp.weight" => (6, 3),
            "output_hc_down.weight" => (16, 7),
            _ => unreachable!(),
        };
        assert_eq!(
            r_err.gpu_op_counts(),
            want_err_counts,
            "{fail_key}: failed op must not increment op counters"
        );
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
fn init_ple_with_avail_ram_preloads_at_exact_threshold_and_preserves_across_reset() {
    use crate::gguf::qwen4exp_load::ENGRAM_TENSOR;
    use crate::qwen4_ple_gguf::{
        gather_ple_row, gather_ple_row_with, host_available_ram_bytes_from,
        parse_meminfo_available_bytes, should_preload_ple_table, PLE_RESIDENT_HEADROOM_BYTES,
        PROC_MEMINFO_PATH,
    };

    // Pin literal constants (kills changing 8 GiB headroom or /proc/meminfo path).
    assert_eq!(PROC_MEMINFO_PATH, "/proc/meminfo");
    assert_eq!(PLE_RESIDENT_HEADROOM_BYTES, 8 * 1024 * 1024 * 1024);

    // 1. parse_meminfo_available_bytes: valid, missing, non-numeric, wrong unit, overflow.
    assert_eq!(
        parse_meminfo_available_bytes("MemTotal: 1000 kB\nMemAvailable: 2048 kB\n")
            .expect("valid meminfo"),
        2048 * 1024
    );
    assert_eq!(
        parse_meminfo_available_bytes("MemAvailable: 1 kB\nMemAvailable: 2 kB\n")
            .expect("first match"),
        1024
    );
    assert_eq!(
        parse_meminfo_available_bytes("MemAvailable 2048 kB\n").unwrap_err(),
        "MemAvailable not found in meminfo"
    );
    assert_eq!(
        parse_meminfo_available_bytes(" MemAvailable: 2048 kB\n").unwrap_err(),
        "MemAvailable not found in meminfo"
    );
    assert_eq!(
        parse_meminfo_available_bytes("MemTotal: 1000 kB\n").unwrap_err(),
        "MemAvailable not found in meminfo"
    );
    assert_eq!(
        parse_meminfo_available_bytes("MemAvailable:\n").unwrap_err(),
        "MemAvailable missing value"
    );
    assert_eq!(
        parse_meminfo_available_bytes("MemAvailable: abc kB\n").unwrap_err(),
        "MemAvailable non-numeric"
    );
    assert_eq!(
        parse_meminfo_available_bytes("MemAvailable: 2048 MB\n").unwrap_err(),
        "MemAvailable expected kB unit"
    );
    assert_eq!(
        parse_meminfo_available_bytes("MemAvailable: 18446744073709551615 kB\n").unwrap_err(),
        "MemAvailable bytes overflow"
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();

    // 2. host_available_ram_bytes_from: isolated tempdir file + exact missing-file error format.
    let mf_small = dir.join("meminfo_small");
    std::fs::write(&mf_small, "MemAvailable: 1024 kB\n").expect("write small meminfo");
    assert_eq!(
        host_available_ram_bytes_from(&mf_small).expect("read meminfo"),
        1024 * 1024
    );
    let missing_path = dir.join("missing");
    let expected_io = std::fs::read_to_string(&missing_path).unwrap_err();
    assert_eq!(
        host_available_ram_bytes_from(&missing_path).unwrap_err(),
        format!("{}: {expected_io}", missing_path.display())
    );

    // 3. should_preload_ple_table exact boundaries (0, 1, None, need - 1, need, overflow).
    let tbl = 1024u64;
    let need_tbl = tbl + 8 * 1024 * 1024 * 1024;
    assert!(!should_preload_ple_table(0, Some(need_tbl)));
    assert!(should_preload_ple_table(
        1,
        Some(1 + PLE_RESIDENT_HEADROOM_BYTES)
    ));
    assert!(!should_preload_ple_table(tbl, None));
    assert!(!should_preload_ple_table(tbl, Some(need_tbl - 1)));
    assert!(should_preload_ple_table(tbl, Some(need_tbl)));
    assert!(!should_preload_ple_table(u64::MAX, Some(u64::MAX)));

    // 4. gather_ple_row_with exact parity across ALL rows (0, interior, rows-1) + bounds.
    let gguf = dir.join("ple_res.gguf");
    let rows = 4u64;
    let width = 8usize;
    let data: Vec<f32> = (0..(rows as usize * width))
        .map(|i| (i as f32 + 1.0) * 0.25)
        .collect();
    let bytes = crate::gguf::format_factory::GGUFBuilder::new()
        .add_u32("split.no", 0)
        .add_u32("split.count", 1)
        .add_u32("split.tensors.count", 1)
        .add_f32_tensor(ENGRAM_TENSOR, &[rows, width as u64], &data)
        .build();
    std::fs::write(&gguf, bytes).expect("write gguf");
    let r_rows = Qwen4SplitReader::open_from_shard(&gguf).expect("open");
    let raw = r_rows.read_tensor_bytes(ENGRAM_TENSOR).expect("read raw");
    for row in 0..rows as i64 {
        let disk = gather_ple_row(&r_rows, ENGRAM_TENSOR, row).expect("disk row");
        let res = gather_ple_row_with(&r_rows, ENGRAM_TENSOR, row, Some(&raw)).expect("res row");
        assert_eq!(res, disk, "resident row {row} must match disk bit-for-bit");
    }
    assert!(gather_ple_row_with(&r_rows, ENGRAM_TENSOR, rows as i64, Some(&raw)).is_err());
    assert!(gather_ple_row_with(&r_rows, ENGRAM_TENSOR, -1, Some(&raw)).is_err());
    assert_eq!(
        gather_ple_row_with(
            &r_rows,
            ENGRAM_TENSOR,
            (rows - 1) as i64,
            Some(&raw[..raw.len() - 1])
        )
        .unwrap_err(),
        format!(
            "{ENGRAM_TENSOR}: resident buffer too short ({} < {})",
            raw.len() - 1,
            raw.len()
        )
    );

    // 5. init_ple_with_avail_ram + init_ple_from_meminfo_path + missing-ENGRAM preload_resident_if_fits.
    let path = dir.join("tiny_ple.gguf");
    write_tiny_qwen4_gguf(&path, true);
    let r = Qwen4SplitReader::open_from_shard(&path).expect("open");
    let cfg = Qwen4CpuModelConfig::from_reader_with_ctx_limit(&r, 8, 2048).expect("cfg");
    let l = &cfg.layer;
    let hc = HcShape {
        hidden: l.attn.indexer.hidden,
        count: l.hc_count,
        lowrank: l.hc_lowrank,
        eps: l.attn.indexer.eps,
    };
    let table_len = r.locate(ENGRAM_TENSOR).expect("ple table").byte_len;
    let need = table_len + 8 * 1024 * 1024 * 1024;

    let (_, st_no) = init_ple_with_avail_ram(&r, &cfg, hc, Some(need - 1))
        .expect("below threshold")
        .expect("ple present");
    assert!(!st_no.has_resident_table());

    let (_, mut st_direct) = init_ple_with_avail_ram(&r, &cfg, hc, None)
        .expect("init direct")
        .expect("ple present");
    assert_eq!(
        st_direct.preload_resident_if_fits(&r, Some(need - 1)),
        Ok(false),
        "preload_resident_if_fits must return Ok(false) below RAM threshold"
    );
    assert!(!st_direct.has_resident_table());
    assert!(
        st_direct
            .preload_resident_if_fits(&r, Some(need))
            .expect("preload ok"),
        "preload_resident_if_fits must return Ok(true) on successful preload"
    );
    assert!(st_direct.has_resident_table());

    let (_, mut st_yes) = init_ple_with_avail_ram(&r, &cfg, hc, Some(need))
        .expect("at threshold")
        .expect("ple present");
    assert!(st_yes.has_resident_table());
    st_yes.reset();
    assert!(
        st_yes.has_resident_table(),
        "reset() must preserve preloaded resident PLE table"
    );

    // Production path wiring via init_ple_from_meminfo_path: sufficient, insufficient, missing file.
    let mf_big = dir.join("meminfo_big");
    let big_kb = (need / 1024) + 1024;
    std::fs::write(&mf_big, format!("MemAvailable: {big_kb} kB\n")).expect("write big meminfo");
    let mut path_warns: Vec<String> = Vec::new();
    let (_, st_path_yes) =
        init_ple_from_meminfo_path(&r, &cfg, hc, &mf_big, |m| path_warns.push(m.to_string()))
            .expect("path big")
            .expect("ple present");
    assert!(st_path_yes.has_resident_table());
    assert!(path_warns.is_empty());
    let (_, st_path_no) =
        init_ple_from_meminfo_path(&r, &cfg, hc, &mf_small, |m| path_warns.push(m.to_string()))
            .expect("path small")
            .expect("ple present");
    assert!(!st_path_no.has_resident_table());
    assert!(path_warns.is_empty());
    let no_mf = dir.join("no_meminfo");
    let expected_no_mf_err = host_available_ram_bytes_from(&no_mf).unwrap_err();
    let expected_no_mf_warn = format!(
        "[apr] PLE resident preload skipped ({}): {expected_no_mf_err}",
        no_mf.display()
    );
    let (_, st_path_missing) =
        init_ple_from_meminfo_path(&r, &cfg, hc, &no_mf, |m| path_warns.push(m.to_string()))
            .expect("path missing")
            .expect("ple present");
    assert!(!st_path_missing.has_resident_table());
    assert_eq!(path_warns, vec![expected_no_mf_warn.clone()]);

    // Absent ENGRAM_TENSOR must return Ok(false) and leave resident_table unset.
    let no_ple_path = dir.join("tiny_no_ple.gguf");
    write_tiny_qwen4_gguf(&no_ple_path, false);
    let r_no_ple = Qwen4SplitReader::open_from_shard(&no_ple_path).expect("open no ple");
    let (_, mut st_absent) = init_ple_with_avail_ram(&r, &cfg, hc, None)
        .expect("init without preload")
        .expect("ple present");
    assert!(!st_absent
        .preload_resident_if_fits(&r_no_ple, Some(u64::MAX))
        .expect("absent engram ok(false)"));
    assert!(!st_absent.has_resident_table());

    // Truncated backing file on disk must fail closed (Err) instead of returning Ok(false).
    let trunc_path = dir.join("tiny_ple_trunc.gguf");
    write_tiny_qwen4_gguf(&trunc_path, true);
    let r_trunc = Qwen4SplitReader::open_from_shard(&trunc_path).expect("open trunc");
    std::fs::OpenOptions::new()
        .write(true)
        .open(&trunc_path)
        .expect("open write")
        .set_len(0)
        .expect("truncate");
    let (_, mut st_trunc) = init_ple_with_avail_ram(&r_trunc, &cfg, hc, None)
        .expect("init trunc")
        .expect("ple present");
    let expected_trunc_err = r_trunc
        .read_tensor_bytes(ENGRAM_TENSOR)
        .unwrap_err()
        .to_string();
    assert_eq!(
        st_trunc
            .preload_resident_if_fits(&r_trunc, Some(need))
            .unwrap_err(),
        expected_trunc_err,
        "truncated PLE tensor file must propagate exact read_tensor_bytes error"
    );
    assert!(!st_trunc.has_resident_table());
    assert_eq!(
        init_ple_with_avail_ram(&r_trunc, &cfg, hc, Some(need)).unwrap_err(),
        expected_trunc_err,
        "init_ple_with_avail_ram must propagate preload_resident_if_fits Err on truncated file"
    );

    // 6. Runner-level open_with_ctx_limit_and_meminfo observable + open_with_ctx_limit wiring pin.
    let mut runner_warns: Vec<String> = Vec::new();
    let runner_big =
        Qwen4CpuRunner::open_with_ctx_limit_and_meminfo(&path, 8, 2048, &mf_big, |m| {
            runner_warns.push(m.to_string())
        })
        .expect("open runner big");
    assert!(runner_big.ple_table_is_resident());
    assert!(runner_warns.is_empty());
    let runner_small =
        Qwen4CpuRunner::open_with_ctx_limit_and_meminfo(&path, 8, 2048, &mf_small, |m| {
            runner_warns.push(m.to_string())
        })
        .expect("open runner small");
    assert!(!runner_small.ple_table_is_resident());
    assert!(runner_warns.is_empty());
    let runner_missing =
        Qwen4CpuRunner::open_with_ctx_limit_and_meminfo(&path, 8, 2048, &no_mf, |m| {
            runner_warns.push(m.to_string())
        })
        .expect("open runner missing");
    assert!(!runner_missing.ple_table_is_resident());
    assert_eq!(runner_warns, vec![expected_no_mf_warn]);
    runner_warns.clear();
    let mf_bad = dir.join("meminfo_bad");
    std::fs::write(&mf_bad, "MemAvailable:\n").expect("write bad meminfo");
    let runner_bad =
        Qwen4CpuRunner::open_with_ctx_limit_and_meminfo(&path, 8, 2048, &mf_bad, |m| {
            runner_warns.push(m.to_string())
        })
        .expect("malformed meminfo must fall open to disk path");
    assert!(!runner_bad.ple_table_is_resident());
    assert_eq!(
        runner_warns,
        vec![format!(
            "[apr] PLE resident preload skipped ({}): MemAvailable missing value",
            mf_bad.display()
        )]
    );
    runner_warns.clear();
    let runner_no_ple =
        Qwen4CpuRunner::open_with_ctx_limit_and_meminfo(&no_ple_path, 8, 2048, &mf_big, |m| {
            runner_warns.push(m.to_string())
        })
        .expect("open runner without PLE");
    assert!(
        !runner_no_ple.ple_table_is_resident(),
        "runner without PLE tensor must report ple_table_is_resident() == false"
    );
    assert!(runner_warns.is_empty());
    let runner_src = include_str!("qwen4_cpu_runner.rs");
    let open_idx = runner_src
        .find("pub fn open_with_ctx_limit(")
        .expect("open_with_ctx_limit fn");
    let open_body = &runner_src[open_idx..open_idx + 360];
    assert!(
        open_body.contains("Path::new(crate::qwen4_ple_gguf::PROC_MEMINFO_PATH)"),
        "open_with_ctx_limit must pass PROC_MEMINFO_PATH to open_with_ctx_limit_and_meminfo"
    );
    assert!(
        open_body.contains("|msg| eprintln!(\"{msg}\")"),
        "open_with_ctx_limit must wire stderr warning sink to open_with_ctx_limit_and_meminfo"
    );

    // 7. Resident gather_rows_cached pin: after removing the backing file, resident step_with
    //    must still succeed bit-identically while disk-backed step_with fails.
    let del_path = dir.join("tiny_ple_del.gguf");
    write_tiny_qwen4_gguf(&del_path, true);
    let r_del = Qwen4SplitReader::open_from_shard(&del_path).expect("open del");
    let (ng_del, mut st_del_res) = init_ple_with_avail_ram(&r_del, &cfg, hc, Some(need))
        .expect("init del res")
        .expect("ple present");
    let (_, mut st_del_disk) = init_ple_with_avail_ram(&r_del, &cfg, hc, None)
        .expect("init del disk")
        .expect("ple present");
    let ple_shape = (hc.count, hc.hidden, cfg.meta.ple_conv_kernel as usize);
    let ch = hc.count * hc.hidden;
    let ones_ch = vec![1.0f32; ch];
    let conv_w = vec![0.1f32; cfg.meta.ple_conv_kernel as usize * ch];
    let hid = vec![0.5f32; ch];
    let ref_out = st_del_disk
        .step_with(
            &r_del,
            &ng_del,
            ple_shape,
            hc.eps,
            [&ones_ch, &ones_ch, &ones_ch],
            &conv_w,
            [(ch, ng_del.embed_dim), (hc.hidden, ng_del.embed_dim)],
            &hid,
            &[1],
            |tok| Ok(vec![tok.iter().sum::<f32>(); ch]),
            |tok| Ok(vec![tok.iter().sum::<f32>(); hc.hidden]),
        )
        .expect("disk step before delete");
    st_del_disk.reset();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&del_path)
        .expect("open del for truncate")
        .set_len(0)
        .expect("truncate backing file");
    let res_out = st_del_res
        .step_with(
            &r_del,
            &ng_del,
            ple_shape,
            hc.eps,
            [&ones_ch, &ones_ch, &ones_ch],
            &conv_w,
            [(ch, ng_del.embed_dim), (hc.hidden, ng_del.embed_dim)],
            &hid,
            &[1],
            |tok| Ok(vec![tok.iter().sum::<f32>(); ch]),
            |tok| Ok(vec![tok.iter().sum::<f32>(); hc.hidden]),
        )
        .expect("resident step must succeed after backing file removal");
    assert_eq!(
        res_out, ref_out,
        "resident gather must match disk bit-for-bit"
    );
    assert!(
        st_del_disk
            .step_with(
                &r_del,
                &ng_del,
                ple_shape,
                hc.eps,
                [&ones_ch, &ones_ch, &ones_ch],
                &conv_w,
                [(ch, ng_del.embed_dim), (hc.hidden, ng_del.embed_dim)],
                &hid,
                &[1],
                |tok| Ok(vec![tok.iter().sum::<f32>(); ch]),
                |tok| Ok(vec![tok.iter().sum::<f32>(); hc.hidden]),
            )
            .is_err(),
        "disk-backed step must fail after backing file removal"
    );
}

#[test]
fn gpu_lite_snapshot_skips_gdn_recurrent_restores_cpu_fields_and_fails_closed() {
    use crate::qwen4_p1_state::{LayerStateKind, Qwen4RequestState, Qwen4StateShape, StateError};

    let shape = Qwen4StateShape {
        layer_kinds: vec![LayerStateKind::Gdn, LayerStateKind::Qsa],
        max_ctx: 8,
        gdn_num_v_heads: 2,
        gdn_key_dim: 2,
        gdn_val_dim: 2,
        gdn_conv_dim: 4,
        gdn_conv_kernel: 2,
        qsa_num_kv_heads: 1,
        qsa_head_dim: 2,
        hc_streams: 2,
        hidden_dim: 4,
        ngram_config: None,
        ple_conv_kernel: 2,
        ple_conv_dilation: 1,
        ple_dim: 4,
    };
    let mut st = Qwen4RequestState::new(shape.clone()).expect("state");
    st.gdn_mut(0).expect("gdn0").conv_ring.fill(1.5);
    st.gdn_mut(0).expect("gdn0").recurrent.fill(2.5);
    st.hc_residual_mut().fill(3.5);
    st.advance_token(0).expect("pos=1");

    let snap = st.snapshot_lite();
    // Mutate position, conv_ring, hc_residual, AND gdn.recurrent.
    st.advance_token(1).expect("pos=2");
    st.gdn_mut(0).expect("gdn0").conv_ring.fill(9.0);
    st.gdn_mut(0).expect("gdn0").recurrent.fill(7.0);
    st.hc_residual_mut().fill(8.0);

    st.restore_lite(snap.clone()).expect("restore lite ok");
    assert_eq!(st.position(), 1);
    assert!(st
        .gdn_mut(0)
        .expect("gdn0")
        .conv_ring
        .iter()
        .all(|&v| v == 1.5));
    assert!(st.hc_residual().iter().all(|&v| v == 3.5));
    // Prove gdn.recurrent was NOT cloned or overwritten by lite snapshot/restore.
    assert!(st
        .gdn_mut(0)
        .expect("gdn0")
        .recurrent
        .iter()
        .all(|&v| v == 7.0));

    // Fail-closed error arms on mismatched shapes — verify atomic no-partial-mutation
    // (position and hc_residual must stay unchanged after every Err).
    // 1. hc_residual length mismatch.
    let mut st_bad_hc = Qwen4RequestState::new(Qwen4StateShape {
        hidden_dim: 8,
        ..shape.clone()
    })
    .expect("bad hc");
    st_bad_hc.hc_residual_mut().fill(5.5);
    assert_eq!(
        st_bad_hc.restore_lite(snap.clone()),
        Err(StateError::LengthMismatch {
            expected: 16,
            actual: 8,
        })
    );
    assert_eq!(st_bad_hc.position(), 0);
    assert!(st_bad_hc.hc_residual().iter().all(|&v| v == 5.5));
    // 2. conv_ring length mismatch on GDN layer 0.
    let mut st_bad_conv = Qwen4RequestState::new(Qwen4StateShape {
        gdn_conv_dim: 8,
        ..shape.clone()
    })
    .expect("bad conv");
    st_bad_conv.hc_residual_mut().fill(5.5);
    assert_eq!(
        st_bad_conv.restore_lite(snap.clone()),
        Err(StateError::LengthMismatch {
            expected: 8,
            actual: 4,
        })
    );
    assert_eq!(st_bad_conv.position(), 0);
    assert!(st_bad_conv.hc_residual().iter().all(|&v| v == 5.5));
    // 3. Layer kind mismatch (layer 0 is Qsa instead of Gdn).
    let mut st_bad_kind = Qwen4RequestState::new(Qwen4StateShape {
        layer_kinds: vec![LayerStateKind::Qsa, LayerStateKind::Gdn],
        ..shape.clone()
    })
    .expect("bad kind");
    st_bad_kind.hc_residual_mut().fill(5.5);
    assert_eq!(
        st_bad_kind.restore_lite(snap.clone()),
        Err(StateError::LayerKindMismatch {
            layer: 0,
            expected: "gdn",
        })
    );
    assert_eq!(st_bad_kind.position(), 0);
    assert!(st_bad_kind.hc_residual().iter().all(|&v| v == 5.5));
    // 3b. Atomic conv_ring no-partial-mutation: [Gdn, Gdn] snap into [Gdn, Qsa] target must
    //     fail at layer 1 AND leave layer 0 conv_ring untouched at 9.0.
    let mut st_two_gdn = Qwen4RequestState::new(Qwen4StateShape {
        layer_kinds: vec![LayerStateKind::Gdn, LayerStateKind::Gdn],
        ..shape.clone()
    })
    .expect("two gdn");
    st_two_gdn.gdn_mut(0).expect("gdn0").conv_ring.fill(1.5);
    st_two_gdn.gdn_mut(1).expect("gdn1").conv_ring.fill(1.5);
    let snap_two_gdn = st_two_gdn.snapshot_lite();
    let mut st_gdn_qsa = Qwen4RequestState::new(shape.clone()).expect("gdn qsa");
    st_gdn_qsa.gdn_mut(0).expect("gdn0").conv_ring.fill(9.0);
    assert_eq!(
        st_gdn_qsa.restore_lite(snap_two_gdn),
        Err(StateError::LayerKindMismatch {
            layer: 1,
            expected: "gdn",
        })
    );
    assert!(
        st_gdn_qsa
            .gdn_mut(0)
            .expect("gdn0")
            .conv_ring
            .iter()
            .all(|&v| v == 9.0),
        "layer 0 conv_ring must remain 9.0 when layer 1 validation fails"
    );
    // 4. Successful restore with GDN at layer 1 ([Qsa, Gdn]) kills get_mut(i) -> get_mut(0),
    //    plus layer-index-out-of-bounds Err with atomic no-partial-mutation check.
    let mut st_two = Qwen4RequestState::new(Qwen4StateShape {
        layer_kinds: vec![LayerStateKind::Qsa, LayerStateKind::Gdn],
        ..shape.clone()
    })
    .expect("two layers");
    st_two.gdn_mut(1).expect("gdn1").conv_ring.fill(4.25);
    st_two.gdn_mut(1).expect("gdn1").recurrent.fill(2.25);
    st_two.hc_residual_mut().fill(4.5);
    st_two.advance_token(0).expect("pos=1");
    let snap_layer1 = st_two.snapshot_lite();
    st_two.gdn_mut(1).expect("gdn1").conv_ring.fill(9.75);
    st_two.gdn_mut(1).expect("gdn1").recurrent.fill(6.25);
    st_two.hc_residual_mut().fill(8.5);
    st_two.advance_token(1).expect("pos=2");
    st_two
        .restore_lite(snap_layer1.clone())
        .expect("restore layer 1 ok");
    assert_eq!(st_two.position(), 1);
    assert!(st_two
        .gdn_mut(1)
        .expect("gdn1")
        .conv_ring
        .iter()
        .all(|&v| v == 4.25));
    assert!(st_two
        .gdn_mut(1)
        .expect("gdn1")
        .recurrent
        .iter()
        .all(|&v| v == 6.25));
    assert!(st_two.hc_residual().iter().all(|&v| v == 4.5));

    let st_three = Qwen4RequestState::new(Qwen4StateShape {
        layer_kinds: vec![
            LayerStateKind::Qsa,
            LayerStateKind::Qsa,
            LayerStateKind::Gdn,
        ],
        ..shape.clone()
    })
    .expect("three layers");
    let snap_layer2 = st_three.snapshot_lite();
    let mut st_one = Qwen4RequestState::new(Qwen4StateShape {
        layer_kinds: vec![LayerStateKind::Gdn],
        ..shape.clone()
    })
    .expect("one layer");
    st_one.hc_residual_mut().fill(5.5);
    assert_eq!(
        st_one.restore_lite(snap_layer1),
        Err(StateError::LayerIndexOutOfBounds {
            layer: 1,
            num_layers: 1,
        })
    );
    assert_eq!(
        st_one.restore_lite(snap_layer2),
        Err(StateError::LayerIndexOutOfBounds {
            layer: 2,
            num_layers: 1,
        })
    );
    assert_eq!(st_one.position(), 0);
    assert!(st_one.hc_residual().iter().all(|&v| v == 5.5));
    // 4b. [Gdn, Gdn, Gdn] snap (3 rings) into [Gdn, Gdn] target (2 layers) kills
    //     num_layers: self.layers.len() -> snap.gdn_conv_rings.len() (would yield 3).
    let st_three_gdn = Qwen4RequestState::new(Qwen4StateShape {
        layer_kinds: vec![
            LayerStateKind::Gdn,
            LayerStateKind::Gdn,
            LayerStateKind::Gdn,
        ],
        ..shape.clone()
    })
    .expect("three gdn");
    assert_eq!(
        st_two_gdn.restore_lite(st_three_gdn.snapshot_lite()),
        Err(StateError::LayerIndexOutOfBounds {
            layer: 2,
            num_layers: 2,
        })
    );
    // 4c. Both hc_residual and conv_ring mismatched -> hc check_len runs first (16 vs 8).
    let mut st_bad_both = Qwen4RequestState::new(Qwen4StateShape {
        hidden_dim: 8,
        gdn_conv_dim: 8,
        ..shape.clone()
    })
    .expect("bad both");
    assert_eq!(
        st_bad_both.restore_lite(snap.clone()),
        Err(StateError::LengthMismatch {
            expected: 16,
            actual: 8,
        })
    );
    // 4d. Full restore / max_abs_diff check_compatible pins: hc hidden_dim-only diff + layer count diff.
    assert_eq!(
        st_bad_hc.max_abs_diff(&st),
        Err(StateError::InvalidConfig("hc shape differs"))
    );
    assert_eq!(
        st_bad_hc.restore(&st.snapshot()),
        Err(StateError::InvalidConfig("hc shape differs"))
    );
    assert_eq!(
        st_two.restore(&st_three.snapshot()),
        Err(StateError::LengthMismatch {
            expected: 2,
            actual: 3,
        })
    );

    // Runner-level Full vs Lite dispatch + PLE rollback on BOTH CPU (Full) and GPU (Lite) modes.
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("tiny_lite.gguf");
    write_tiny_qwen4_gguf(&path, true);
    let mut r = Qwen4CpuRunner::open(&path, 8).expect("open");
    assert!(!r.last_step_used_lite_snapshot);
    assert!(matches!(
        r.snapshot_state_for_step(),
        RunnerSnapshot::Full(_, _)
    ));
    // CPU-mode (gpu == None) Full snapshot/restore must restore self.ple (kills deleting `self.ple = ple`).
    let ple_before_cpu = format!("{:?}", r.ple);
    let snap_full = r.snapshot_state_for_step();
    let _ = r.forward_token(0).expect("cpu fwd ok");
    assert_eq!(r.position(), 1);
    assert_ne!(
        format!("{:?}", r.ple),
        ple_before_cpu,
        "forward_token must mutate self.ple so Full restore is observable"
    );
    r.restore_state_for_step(snap_full)
        .expect("restore full runner");
    assert!(!r.last_step_used_lite_snapshot);
    assert_eq!(r.position(), 0);
    assert_eq!(
        format!("{:?}", r.ple),
        ple_before_cpu,
        "Full restore must restore self.ple on CPU mode"
    );

    // Trigger real forward_token_with_streams error in GPU mode -> restore_state_for_step
    // must consume RunnerSnapshot::Lite (kills replacing snapshot_state_for_step() with Full).
    let mut m_fail = MockAccel::ok(std::sync::Arc::new(std::sync::Mutex::new(
        AccelTrace::default(),
    )));
    m_fail.fail_qsa = true;
    r.gpu = Some(m_fail);
    assert!(r.forward_token(0).is_err());
    assert!(
        r.last_step_used_lite_snapshot,
        "GPU-mode forward_token_with_streams rollback must consume RunnerSnapshot::Lite"
    );
    r.gpu = None;
    r.reset();

    // Trigger real forward_token_with_streams error in CPU mode -> restore_state_for_step
    // must consume RunnerSnapshot::Full (kills replacing snapshot_state_for_step() with Lite).
    let mut r_cpu_err = Qwen4CpuRunner::open(&path, 8).expect("open cpu err");
    r_cpu_err.last_step_used_lite_snapshot = true;
    r_cpu_err.raw_cache.lock().unwrap().1.insert(
        "output_hc_down.weight".to_string(),
        (
            "output_hc_down.weight".into(),
            crate::gguf::GGUF_TYPE_F32,
            vec![1, 1],
            std::sync::Arc::from(0.0f32.to_le_bytes().to_vec()),
        ),
    );
    assert!(r_cpu_err.forward_token(0).is_err());
    assert!(
        !r_cpu_err.last_step_used_lite_snapshot,
        "CPU-mode forward_token_with_streams rollback must consume RunnerSnapshot::Full"
    );

    let trace = std::sync::Arc::new(std::sync::Mutex::new(AccelTrace::default()));
    r.gpu = Some(MockAccel::ok(trace));
    assert!(matches!(
        r.snapshot_state_for_step(),
        RunnerSnapshot::Lite(_, _)
    ));
    let snap_lite = r.snapshot_state_for_step();
    let snap_lite_dbg = format!("{snap_lite:?}");
    let _ = r.forward_token(0).expect("fwd ok");
    assert_eq!(r.position(), 1);
    r.restore_state_for_step(snap_lite)
        .expect("restore lite runner");
    assert!(r.last_step_used_lite_snapshot);
    assert_eq!(r.position(), 0);
    assert_eq!(format!("{:?}", r.snapshot_state_for_step()), snap_lite_dbg);

    // Pin ? error propagation AND atomic no-mutation of self.ple in restore_state_for_step.
    assert!(r.ple.is_some());
    assert!(
        r.restore_state_for_step(RunnerSnapshot::Full(Box::new(st_bad_hc.step_marks()), None))
            .is_err(),
        "restore_state_for_step(Full) must propagate state.restore() Err"
    );
    assert!(
        r.ple.is_some(),
        "restore_state_for_step(Full) Err must leave self.ple unchanged"
    );
    assert!(
        r.restore_state_for_step(RunnerSnapshot::Lite(st_bad_hc.snapshot_lite(), None))
            .is_err(),
        "restore_state_for_step(Lite) must propagate state.restore_lite() Err"
    );
    assert!(
        r.ple.is_some(),
        "restore_state_for_step(Lite) Err must leave self.ple unchanged"
    );
}

/// A CPU step that fails after its layers ran leaves no trace: the state is the one before the
/// step, and the tokens after it get the logits of a runner that never failed.
#[test]
fn failed_cpu_step_after_a_prefix_is_undone() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("tiny_undo.gguf");
    write_tiny_qwen4_gguf(&path, true);
    let mut clean = Qwen4CpuRunner::open(&path, 8).expect("open");
    let mut r = Qwen4CpuRunner::open(&path, 8).expect("open");
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    for token in [1, 0, 1, 1] {
        let before = format!("{:?}", r.snapshot_state());
        let bad = (
            "output_hc_down.weight".into(),
            crate::gguf::GGUF_TYPE_F32,
            vec![1, 1],
            std::sync::Arc::from(0.0f32.to_le_bytes().to_vec()),
        );
        let key = "output_hc_down.weight".to_string();
        let good = r.raw_cache.lock().unwrap().1.insert(key.clone(), bad);
        assert!(r.forward_token(token).is_err());
        assert_eq!(format!("{:?}", r.snapshot_state()), before);
        match good {
            Some(good) => r.raw_cache.lock().unwrap().1.insert(key, good),
            None => r.raw_cache.lock().unwrap().1.remove(&key),
        };
        assert_eq!(
            bits(r.forward_token(token).expect("retry")),
            bits(clean.forward_token(token).expect("clean"))
        );
    }
}

/// Routed experts read one at a time give the MoE output of the whole stacked tensors, bit for
/// bit, and refuse the same inputs with the same text.
#[test]
fn on_demand_experts_match_the_whole_expert_tensors() {
    const KEYS: [&str; 3] = [
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    ];
    let p = fixture_path("ondemand-experts");
    // 9 experts of 4 rows x 16_384 columns of f32 is over the 2 MiB cache limit.
    let big_len = 9 * 4 * 16_384;
    let extra = [
        (
            "blk.0.big_exps.weight",
            vec![16_384, 4, 9],
            f32_bytes(big_len, 77, 0.03, 0.0),
        ),
        (
            "blk.0.flat_exps.weight",
            vec![8, 8],
            f32_bytes(64, 78, 0.03, 0.0),
        ),
    ];
    write_tiny_qwen4_gguf_extra(&p, false, &extra);
    let mut r = Qwen4CpuRunner::open(&p, 8).expect("open");

    // The step, against the one that held all three stacked tensors.
    let whole_moe = |r: &Qwen4CpuRunner, il: usize, x: &[f32]| -> OpResult<Vec<f32>> {
        let m = r.rl(il, "ffn_gate_inp.weight ffn_gate_exps.weight ffn_up_exps.weight ffn_down_exps.weight ffn_gate_shexp.weight ffn_up_shexp.weight ffn_down_shexp.weight ffn_gate_inp_shexp.weight")?;
        let w = MoeQWeights {
            router: qm(&m[0])?,
            experts: [qe(&m[1])?, qe(&m[2])?, qe(&m[3])?],
            shared: [qm(&m[4])?, qm(&m[5])?, qm(&m[6])?],
            shared_gate: qm(&m[7])?,
        };
        qmat_moe(&r.cfg.layer, &w, x)
    };
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    for top_k in [1, 2] {
        r.cfg.layer.top_k = top_k;
        for il in 0..2 {
            for seed in 0..40usize {
                let x: Vec<f32> = (0..8)
                    .map(|i| ((i * 7 + seed * 5) % 19) as f32 * 0.11 - 1.0)
                    .collect();
                let want = bits(whole_moe(&r, il, &x).expect("whole"));
                for whole_max in [0, 128, RAW_CACHE_MAX_BYTES] {
                    let (out, qtype) = r.moe_cpu(il, &x, whole_max).expect("on demand");
                    assert_eq!(bits(out), want, "layer {il}, limit {whole_max}");
                    assert_eq!(qtype, GGUF_TYPE_F32);
                }
            }
            for bad in [vec![0.0f32; 7], vec![f32::NAN; 8]] {
                assert_eq!(
                    r.moe_cpu(il, &bad, 0).map(|o| bits(o.0)),
                    whole_moe(&r, il, &bad).map(bits),
                    "a refused input is refused with the same text"
                );
            }
        }
    }
    for il in [0, 2] {
        // Layer 2 does not exist: the first missing tensor is named, as before.
        r.cfg.layer.top_k = 0;
        let x = [0.0f32; 8];
        assert_eq!(
            r.moe_cpu(il, &x, 0).expect_err("refused"),
            whole_moe(&r, il, &x).expect_err("refused")
        );
    }

    // Each expert's matrix, and which tensors are held whole.
    for key in KEYS {
        assert!(matches!(
            r.expert_stack(0, key, RAW_CACHE_MAX_BYTES),
            Ok(ExpertStack::Whole(_))
        ));
    }
    let big = r.raw("blk.0.big_exps.weight").expect("whole big tensor");
    let mut lazy = r
        .expert_stack(0, "big_exps.weight", RAW_CACHE_MAX_BYTES)
        .expect("big stack");
    assert!(matches!(lazy, ExpertStack::OnDemand { .. }));
    assert_eq!(lazy.shape(), qe(&big).map(|e| e.shape()));
    assert_eq!(lazy.shape(), Ok([9, 4, 16_384]));
    for id in [8, 0, 3, 3] {
        let whole = qe(&big).expect("experts").expert(id).expect("expert");
        let one = lazy.expert(&r.reader, id).expect("one expert");
        assert_eq!((one.rows(), one.cols()), (whole.rows(), whole.cols()));
        for row in 0..4 {
            assert_eq!(
                bits(one.row(row).expect("row")),
                bits(whole.row(row).expect("row"))
            );
        }
    }
    assert!(
        lazy.expert(&r.reader, 9).is_err(),
        "expert 9 is past the end"
    );

    // Dims that are not a stack are refused with `QExperts::new`'s text, and so is a dtype.
    let flat = r.raw("blk.0.flat_exps.weight").expect("flat");
    let flat_lazy = r.expert_stack(0, "flat_exps.weight", 0).expect("stack");
    assert_eq!(flat_lazy.shape(), qe(&flat).map(|e| e.shape()));
    assert!(flat_lazy.shape().is_err());
    assert_eq!(
        QExperts::shape_of("t", 24, &[2, 2, 2]),
        QExperts::new("t", 24, &[2, 2, 2], &[0; 8]).map(|e| e.shape())
    );
    let _ = std::fs::remove_dir_all(p.parent().expect("fixture dir"));
}
