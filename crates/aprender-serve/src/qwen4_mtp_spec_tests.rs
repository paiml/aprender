use super::*;
use std::path::{Path, PathBuf};

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend((s.len() as u64).to_le_bytes());
    buf.extend(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    push_str(buf, k);
    buf.extend(8u32.to_le_bytes());
    push_str(buf, v);
}

fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    push_str(buf, k);
    buf.extend(4u32.to_le_bytes());
    buf.extend(v.to_le_bytes());
}

fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    push_str(buf, k);
    buf.extend(6u32.to_le_bytes());
    buf.extend(v.to_le_bytes());
}

fn push_kv_u32_arr(buf: &mut Vec<u8>, k: &str, vals: &[u32]) {
    push_str(buf, k);
    buf.extend(9u32.to_le_bytes());
    buf.extend(4u32.to_le_bytes());
    buf.extend((vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend(v.to_le_bytes());
    }
}

fn push_kv_u64_arr(buf: &mut Vec<u8>, k: &str, vals: &[u64]) {
    push_str(buf, k);
    buf.extend([9u32, 10].into_iter().flat_map(u32::to_le_bytes));
    buf.extend((vals.len() as u64).to_le_bytes());
    buf.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
}

fn f32_bytes(len: usize, seed: usize, scale: f32, bias: f32) -> Vec<u8> {
    (0..len)
        .flat_map(|i| ((((i * 13 + seed * 7 + 3) % 17) as f32 - 8.0) * scale + bias).to_le_bytes())
        .collect()
}

fn push_tensor(
    tensors: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
    omit: Option<&str>,
    ov: Option<(&str, &[usize])>,
    eh_off: usize,
    name: &str,
    row_major: &[usize],
    seed: usize,
    scale: f32,
    bias: f32,
) {
    if omit == Some(name) {
        return;
    }
    let shape = match ov {
        Some((t, d)) if t == name => d,
        _ => row_major,
    };
    let s = if name == "blk.2.nextn.eh_proj.weight" {
        seed + eh_off
    } else {
        seed
    };
    let count: usize = shape.iter().product();
    let ggml_dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
    tensors.push((
        name.to_string(),
        ggml_dims,
        f32_bytes(count, s, scale, bias),
    ));
}

/// Writes a synthetic 2-trunk-layer (GDN+PLE, QSA) + optional 1-MTP-layer (`blk.2`) `qwen4exp` GGUF.
fn write_mtp_qwen4_gguf_custom(
    path: &Path,
    with_mtp: bool,
    omit_tensor: Option<&str>,
    override_shape: Option<(&str, &[usize])>,
    eh_seed_offset: usize,
) {
    let (vocab, h, hc, lr) = (16usize, 8usize, 2usize, 4usize);
    let (nh, nkv, hd, idh, inh) = (2usize, 1usize, 4usize, 4usize, 2usize);
    let (nk, nv, dk, dv, ck) = (1usize, 2usize, 4usize, 4usize, 3usize);
    let (n_exp, ff) = (2usize, 4usize);
    let ch = hc * h;
    let gdn_qkv = 2 * nk * dk + nv * dv;
    let gdn_qkvz = gdn_qkv + nv * dv;

    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut add = |name: &str, row_major: &[usize], seed: usize, scale: f32, bias: f32| {
        push_tensor(
            &mut tensors,
            omit_tensor,
            override_shape,
            eh_seed_offset,
            name,
            row_major,
            seed,
            scale,
            bias,
        );
    };

    add("token_embd.weight", &[vocab, h], 1, 0.05, 0.0);
    add("output_hc_norm.weight", &[ch], 2, 0.01, 1.0);
    add("output_hc_down.weight", &[lr, ch], 3, 0.05, 0.0);
    add("output_hc_up.weight", &[ch, lr], 4, 0.05, 0.0);
    add("output.weight", &[vocab, h], 5, 0.05, 0.0);

    let total_blocks = if with_mtp { 3usize } else { 2usize };
    for il in 0..total_blocks {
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
            add(
                &format!("blk.{il}.attn_q.weight"),
                &[2 * nh * hd, h],
                base + 20,
                0.04,
                0.0,
            );
            add(
                &format!("blk.{il}.attn_k.weight"),
                &[nkv * hd, h],
                base + 21,
                0.04,
                0.0,
            );
            add(
                &format!("blk.{il}.attn_v.weight"),
                &[nkv * hd, h],
                base + 22,
                0.04,
                0.0,
            );
            add(
                &format!("blk.{il}.attn_output.weight"),
                &[h, nh * hd],
                base + 23,
                0.04,
                0.0,
            );
            add(
                &format!("blk.{il}.indexer.q_proj.weight"),
                &[inh * idh, h],
                base + 24,
                0.04,
                0.0,
            );
            add(
                &format!("blk.{il}.indexer.k_proj.weight"),
                &[idh, h],
                base + 25,
                0.04,
                0.0,
            );
            add(
                &format!("blk.{il}.attn_q_norm.weight"),
                &[hd],
                base + 26,
                0.01,
                1.0,
            );
            add(
                &format!("blk.{il}.attn_k_norm.weight"),
                &[hd],
                base + 27,
                0.01,
                1.0,
            );
            add(
                &format!("blk.{il}.indexer.q_norm.weight"),
                &[idh],
                base + 28,
                0.01,
                1.0,
            );
            add(
                &format!("blk.{il}.indexer.k_norm.weight"),
                &[idh],
                base + 29,
                0.01,
                1.0,
            );
        }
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

    if with_mtp {
        add("blk.2.nextn.enorm.weight", &[h], 501, 0.01, 1.0);
        add("blk.2.nextn.hnorm.weight", &[ch], 502, 0.01, 1.0);
        add("blk.2.nextn.eh_proj.weight", &[h, 2 * h], 503, 0.04, 0.0);
        add("blk.2.nextn.hc_head_norm.weight", &[ch], 504, 0.01, 1.0);
        add("blk.2.nextn.hc_head_down.weight", &[lr, ch], 505, 0.04, 0.0);
        add("blk.2.nextn.hc_head_up.weight", &[ch, lr], 506, 0.04, 0.0);
    }

    // PLE on layer 0 to verify PLE state rollback too.
    add("per_layer_token_embd.weight", &[36, 4], 901, 0.05, 0.0);
    add("blk.0.ple_key.weight", &[ch, 16], 902, 0.04, 0.0);
    add("blk.0.ple_value.weight", &[h, 16], 903, 0.04, 0.0);
    add("blk.0.ple_norm_key.weight", &[ch], 904, 0.01, 1.0);
    add("blk.0.ple_norm_query.weight", &[ch], 905, 0.01, 1.0);
    add("blk.0.ple_norm_conv.weight", &[ch], 906, 0.01, 1.0);
    add("blk.0.ple_conv1d.weight", &[ch, 2], 907, 0.04, 0.0);

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    push_kv_str(&mut kv, "general.architecture", "qwen4exp");
    push_kv_u32(&mut kv, "split.no", 0);
    push_kv_u32(&mut kv, "split.count", 1);
    push_kv_u32(&mut kv, "split.tensors.count", tensors.len() as u32);
    n_kv += 4;
    let u32_kvs: &[(&str, u32)] = &[
        ("qwen4exp.block_count", total_blocks as u32),
        ("qwen4exp.nextn_predict_layers", u32::from(with_mtp)),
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
        ("qwen4exp.attention.indexer.top_k", 8),
        ("qwen4exp.embedding_length_per_layer_input", 4),
        ("qwen4exp.ple.ngram_size", 3),
        ("qwen4exp.ple.heads_per_ngram", 2),
        ("qwen4exp.ple.conv_kernel", 2),
        ("qwen4exp.ple.eos_token_id", 15),
    ];
    for &(k, v) in u32_kvs {
        push_kv_u32(&mut kv, k, v);
        n_kv += 1;
    }
    push_kv_f32(&mut kv, "qwen4exp.rope.freq_base", 10_000.0);
    push_kv_f32(&mut kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_u32_arr(
        &mut kv,
        "qwen4exp.attention.recurrent_layers",
        if with_mtp { &[1, 0, 0] } else { &[1, 0] },
    );
    push_kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[0]);
    push_kv_u64_arr(&mut kv, "qwen4exp.ple.layer_multipliers", &[101, 211, 307]);
    push_kv_u64_arr(&mut kv, "qwen4exp.ple.head_vocab_sizes", &[9, 9, 9, 9]);
    push_kv_u64_arr(&mut kv, "qwen4exp.ple.head_offsets", &[0, 9, 18, 27]);
    n_kv += 7;

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend(n_kv.to_le_bytes());
    out.extend_from_slice(&kv);

    let mut data_off = 0u64;
    for (name, dims, data) in &tensors {
        push_str(&mut out, name);
        out.extend((dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend(d.to_le_bytes());
        }
        out.extend(0u32.to_le_bytes()); // F32
        out.extend(data_off.to_le_bytes());
        data_off += ((data.len() as u64) + 31) & !31;
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for (_, _, data) in &tensors {
        out.extend_from_slice(data);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }
    std::fs::write(path, out).expect("write synthetic qwen4 mtp gguf");
}

struct TempGguf(PathBuf);
impl TempGguf {
    fn new(tag: &str, with_mtp: bool, omit: Option<&str>) -> Self {
        Self::custom(tag, with_mtp, omit, None, 0)
    }
    fn custom(
        tag: &str,
        with_mtp: bool,
        omit: Option<&str>,
        override_shape: Option<(&str, &[usize])>,
        eh_seed_offset: usize,
    ) -> Self {
        let p = std::env::temp_dir().join(format!("q4_mtp_spec_{tag}_{}.gguf", std::process::id()));
        write_mtp_qwen4_gguf_custom(&p, with_mtp, omit, override_shape, eh_seed_offset);
        Self(p)
    }
}
impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn mtp_disabled_when_nextn_predict_layers_is_zero() {
    let f = TempGguf::new("disabled", false, None);
    let mut runner = Qwen4CpuRunner::open(&f.0, 32).expect("open");
    let mut mtp = Qwen4MtpDecoder::from_runner(&runner).expect("mtp");
    assert!(!mtp.is_enabled());
    assert_eq!(mtp.mtp_layer(), None);
    assert!(mtp.draft_token(&runner, 1, &[0.0; 16]).is_err());

    let greedy = runner.generate_greedy(&[1, 3], 5, None).expect("greedy");
    let (out, tel) = mtp
        .generate_greedy_mtp(&mut runner, &[1, 3], 5, None)
        .expect("mtp");
    assert_eq!(out, greedy);
    assert!(!tel.mtp_enabled);
    assert_eq!(tel.mtp_layer, None);
    assert_eq!(tel.speculative_tokens_drafted, 0);
    assert_eq!(tel.speculative_tokens_accepted, 0);
    assert_eq!(tel.speculative_rollbacks, 0);
    assert_eq!(tel.total_tokens_emitted, 5);
    assert_eq!(tel.acceptance_rate(), 0.0);
}

#[test]
fn mtp_refuses_missing_nextn_tensor_fail_closed() {
    let f = TempGguf::new("missing_eh", true, Some("blk.2.nextn.eh_proj.weight"));
    let runner = Qwen4CpuRunner::open(&f.0, 32).expect("open");
    let err = Qwen4MtpDecoder::from_runner(&runner)
        .err()
        .expect("must fail closed");
    assert!(err.contains("blk.2.nextn.eh_proj.weight"), "got: {err}");
}

#[test]
fn mtp_refuses_wrong_enorm_hnorm_and_eh_proj_shapes_at_load() {
    for (tag, tensor, bad_dims) in [
        ("short_enorm", "blk.2.nextn.enorm.weight", &[4usize][..]),
        ("long_enorm", "blk.2.nextn.enorm.weight", &[12usize][..]),
        ("short_hnorm", "blk.2.nextn.hnorm.weight", &[8usize][..]),
        ("bad_eh", "blk.2.nextn.eh_proj.weight", &[4usize, 16][..]),
    ] {
        let f = TempGguf::custom(tag, true, None, Some((tensor, bad_dims)), 0);
        let runner = Qwen4CpuRunner::open(&f.0, 32).expect("open");
        let err = Qwen4MtpDecoder::from_runner(&runner)
            .err()
            .expect("crafted shape must fail closed at load");
        assert!(err.contains(tensor), "{tag}: got {err}");
    }
    // Reshaped 2D hnorm [hc, h] == [2, 8] (product 16 == ch) matches qwen4exp_load Need::Reshape.
    let f2d = TempGguf::custom(
        "hnorm_2d",
        true,
        None,
        Some(("blk.2.nextn.hnorm.weight", &[2, 8])),
        0,
    );
    let mut r2d = Qwen4CpuRunner::open(&f2d.0, 32).expect("open 2d hnorm");
    let mut mtp2d = Qwen4MtpDecoder::from_runner(&r2d).expect("2d hnorm [hc, h] must be accepted");
    let (_, streams) = r2d.forward_token_with_streams(1).expect("fwd");
    assert!(
        mtp2d
            .draft_token(&r2d, 1, &streams)
            .expect("draft 2d hnorm")
            < 16
    );
}

#[test]
fn mtp_native_blk_nextn_matches_autoregressive_token_for_token() {
    let f = TempGguf::new("native_blk2", true, None);
    let mut runner = Qwen4CpuRunner::open(&f.0, 32).expect("open");
    let mut mtp = Qwen4MtpDecoder::from_runner(&runner).expect("mtp");
    assert!(mtp.is_enabled());
    assert_eq!(mtp.mtp_layer(), Some(2));
    assert!(mtp.draft_token(&runner, 1, &[0.0; 4]).is_err());

    // Pin direct blk.2 draft output so mutating mtp_layer index goes red.
    let (_, streams) = runner.forward_token_with_streams(1).expect("fwd");
    let d_base = mtp.draft_token(&runner, 1, &streams).expect("draft base");
    let f_alt = TempGguf::custom("native_blk2_alt", true, None, None, 11);
    let r_alt = Qwen4CpuRunner::open(&f_alt.0, 32).expect("open alt");
    let mut mtp_alt = Qwen4MtpDecoder::from_runner(&r_alt).expect("mtp alt");
    let d_alt = mtp_alt.draft_token(&r_alt, 1, &streams).expect("draft alt");
    assert!(d_base < 16 && d_alt < 16);
    assert_ne!(
        d_base, d_alt,
        "draft_token must read blk.2.nextn.eh_proj.weight"
    );

    let greedy = runner.generate_greedy(&[1, 3], 6, None).expect("greedy");
    let (out, tel) = mtp
        .generate_greedy_mtp(&mut runner, &[1, 3], 6, None)
        .expect("mtp");
    assert_eq!(
        out, greedy,
        "native blk.2 MTP must be 100% lossless vs autoregressive greedy"
    );
    assert!(tel.mtp_enabled);
    assert_eq!(tel.mtp_layer, Some(2));
    assert!(tel.speculative_tokens_drafted > 0);
    assert_eq!(
        tel.speculative_tokens_accepted + tel.speculative_rollbacks,
        tel.speculative_tokens_drafted
    );
    assert_eq!(tel.total_tokens_emitted, 6);
}

#[test]
fn mtp_all_accepted_all_rejected_and_mixed_preserve_exact_tokens_and_state() {
    let f = TempGguf::new("accept_reject", true, None);
    let mut runner = Qwen4CpuRunner::open(&f.0, 32).expect("open");
    let mut mtp = Qwen4MtpDecoder::from_runner(&runner).expect("mtp");

    let prompt = [2u32, 5];
    let greedy = runner.generate_greedy(&prompt, 6, None).expect("greedy");
    let baseline_after = runner
        .forward_token(greedy[5])
        .expect("baseline continuation");

    // 1. All-accepted: oracle proposes exact next greedy token every step.
    let mut step = 0usize;
    let (acc_out, acc_tel) = mtp
        .generate_greedy_mtp_with_drafter(&mut runner, &prompt, 6, None, |_, _, _, _| {
            let tok = greedy[2 * step + 1];
            step += 1;
            Ok(tok)
        })
        .expect("all-accepted");
    assert_eq!(acc_out, greedy);
    assert_eq!(acc_tel.speculative_tokens_drafted, 3);
    assert_eq!(acc_tel.speculative_tokens_accepted, 3);
    assert_eq!(acc_tel.speculative_rollbacks, 0);
    assert!((acc_tel.acceptance_rate() - 1.0).abs() < 1e-12);
    let after_acc = runner.forward_token(acc_out[5]).expect("acc continuation");
    assert_eq!(
        after_acc, baseline_after,
        "KV/GDN/PLE state must match exactly after all-accepted MTP"
    );

    // 2. All-rejected: adversarial drafter proposes wrong token every step -> triggers rollback.
    let mut rej_idx = 0usize;
    let (rej_out, rej_tel) = mtp
        .generate_greedy_mtp_with_drafter(&mut runner, &prompt, 6, None, |_, _, _, _| {
            let wrong = (greedy[rej_idx + 1] + 1) % 16;
            rej_idx += 1;
            Ok(wrong)
        })
        .expect("all-rejected");
    assert_eq!(rej_out, greedy);
    assert_eq!(rej_tel.speculative_tokens_drafted, 5);
    assert_eq!(rej_tel.speculative_tokens_accepted, 0);
    assert_eq!(rej_tel.speculative_rollbacks, 5);
    assert_eq!(rej_tel.acceptance_rate(), 0.0);
    let after_rej = runner.forward_token(rej_out[5]).expect("rej continuation");
    assert_eq!(
        after_rej, baseline_after,
        "KV/GDN/PLE rollback must leave zero residual corruption"
    );

    // 3. Mixed accept/reject: even calls accept, odd calls reject.
    let mut emitted_so_far = 0usize;
    let mut call = 0usize;
    let (mix_out, mix_tel) = mtp
        .generate_greedy_mtp_with_drafter(&mut runner, &prompt, 6, None, |_, _, _, _| {
            let want = greedy[emitted_so_far + 1];
            let tok = if call % 2 == 0 {
                emitted_so_far += 2;
                want
            } else {
                emitted_so_far += 1;
                (want + 1) % 16
            };
            call += 1;
            Ok(tok)
        })
        .expect("mixed");
    assert_eq!(mix_out, greedy);
    assert!(mix_tel.speculative_tokens_accepted > 0);
    assert!(mix_tel.speculative_rollbacks > 0);
    let after_mix = runner.forward_token(mix_out[5]).expect("mix continuation");
    assert_eq!(
        after_mix, baseline_after,
        "mixed accept/rollback must preserve exact KV/GDN/PLE state"
    );
}

#[test]
fn mtp_eos_stop_and_empty_prompt_refusal() {
    let f = TempGguf::new("eos_stop", true, None);
    let mut runner = Qwen4CpuRunner::open(&f.0, 32).expect("open");
    let mut mtp = Qwen4MtpDecoder::from_runner(&runner).expect("mtp");
    assert!(mtp.generate_greedy_mtp(&mut runner, &[], 4, None).is_err());

    let full = runner.generate_greedy(&[1, 3], 6, None).expect("full");
    // Stop when EOS matches an accepted draft token (index 1).
    let eos_on_draft = full[1];
    let want_len = full.iter().position(|&t| t == eos_on_draft).unwrap() + 1;
    let (out, tel) = mtp
        .generate_greedy_mtp_with_drafter(
            &mut runner,
            &[1, 3],
            6,
            Some(eos_on_draft),
            |_, _, _, _| Ok(eos_on_draft),
        )
        .expect("eos on draft");
    assert_eq!(out, &full[..want_len]);
    assert_eq!(tel.total_tokens_emitted, want_len);
}
