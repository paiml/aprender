use super::{
    greedy_argmax, run_timed_phases, run_timed_phases_streaming, run_timed_phases_streaming_stops,
    utf8_stream_delta, Qwen4BenchMetrics,
};

#[test]
fn greedy_argmax_matches_generate_greedy_tie_and_nan_rules() {
    // First max wins on ties (strict `>`).
    assert_eq!(greedy_argmax(&[2.0, 2.0, 1.0]), 0);
    // NaN values are ignored (not selected over finite values).
    assert_eq!(greedy_argmax(&[f32::NAN, 1.0, 3.0, f32::NAN]), 2);
    assert_eq!(greedy_argmax(&[f32::NEG_INFINITY, -10.0]), 1);
}

/// `pick` of a made-up model: it depends on every token fed so far, their order and the seed.
fn made_up_pick(seed: u32, fed: &[u32]) -> u32 {
    let mix = |h: u32, t: &u32| (h ^ (t + 1)).wrapping_mul(0x9E37_79B1).rotate_left(7);
    (fed.iter().fold(seed, mix) >> 9) % 5
}

/// `goOn` of `ProvableContracts/Theorems/Inference/DecodeLoop.lean`, line by line.
fn lean_decode(seed: u32, stop: Option<u32>, prompt: &[u32], n: usize, gen: Vec<u32>) -> Vec<u32> {
    if n == 0 {
        return gen;
    }
    let pick = made_up_pick(seed, &[prompt, &gen].concat());
    if stop == Some(pick) {
        return gen;
    }
    lean_decode(seed, stop, prompt, n - 1, [gen, vec![pick]].concat())
}

/// The rows of `cases` in the Lean file: seed of the model, stop tokens, prompt, budget and answer.
fn the_rows_of_the_lean_table_are_decoded() {
    let Some(lean) = crate::commands::lean_cases::workspace_file_or_skip(
        "the_rows_of_the_lean_table_are_decoded",
        "crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Inference/DecodeLoop.lean",
    ) else {
        return;
    };
    type Row = (u32, Vec<u32>, Vec<u32>, usize, Vec<u32>);
    let rows = crate::commands::lean_cases::rows::<Row>(&lean, "cases");
    for (seed, stops, prompt, budget, answer) in rows {
        // `madeUp` of the Lean file
        let mut fed = Vec::new();
        let forward = |token: u32| -> Result<Vec<f32>, String> {
            fed.push(token);
            let pick = fed.iter().fold(seed, |h, t| (h * 7 + t * t + 3) % 101) % 5;
            Ok((0..5).map(|token| f32::from(token == pick)).collect())
        };
        let got = run_timed_phases_streaming_stops(
            &prompt,
            budget,
            &stops,
            forward,
            |_, _| {},
            greedy_argmax,
        );
        let (got, _) = got.expect("the made-up model answers");
        assert_eq!(
            got, answer,
            "seed {seed}, stops {stops:?}, {prompt:?}, budget {budget}"
        );
    }
}

/// FALSIFY-QWEN4-END-8079: the decode loop is the one the Lean file speaks about.
#[test]
fn falsify_qwen4_end_8079_an_answer_ends_at_a_stop_token_or_the_budget() {
    the_rows_of_the_lean_table_are_decoded();
    for seed in 0..8000_u32 {
        let prompt = &[3, 1, 4][..1 + seed as usize % 3];
        for (budget, stop) in (0..7).flat_map(|n| [(n, Some(2)), (n, None)]) {
            let (mut fed, mut streamed) = (Vec::new(), Vec::new());
            let forward = |token| -> Result<Vec<f32>, String> {
                fed.push(token);
                let mut logits = vec![0.0; 5];
                logits[made_up_pick(seed, &fed) as usize] = 1.0;
                Ok(logits)
            };
            let on_token = |token, _| streamed.push(token);
            let (answer, _) = run_timed_phases_streaming(prompt, budget, stop, forward, on_token)
                .expect("the made-up model answers");
            let lean = lean_decode(seed, stop, prompt, budget, Vec::new());
            assert_eq!(answer, lean, "seed {seed}, budget {budget}, stop {stop:?}");
            assert_eq!(streamed, answer, "seed {seed}, budget {budget}");
            let next = made_up_pick(seed, &[prompt, &answer].concat());
            assert!(answer.len() == budget || stop == Some(next));
        }
    }
    // Multi-stop list: stopping on stop_tokens[1] inside the decode loop.
    let mut fed2 = Vec::new();
    let (ans2, _) = run_timed_phases_streaming_stops(
        &[3, 1],
        4,
        &[99, 2],
        |token| -> Result<Vec<f32>, String> {
            fed2.push(token);
            let next = match fed2.len() {
                1 | 2 => 0,
                3 => 1,
                4 => 2,
                _ => 3,
            };
            let mut logits = vec![0.0; 5];
            logits[next] = 1.0;
            Ok(logits)
        },
        |_, _| {},
        greedy_argmax,
    )
    .expect("multi-stop decode");
    assert_eq!(ans2, vec![0, 1]);
}

#[test]
fn run_timed_phases_credits_n_minus_1_decode_forwards_and_honors_eos() {
    // Distinct prompt=3 vs decode_forwards=2 kills n_prompt<->n_gen swap.
    let mut seen = Vec::new();
    let (gen, m) = run_timed_phases(
        &[10, 20, 30],
        3,
        Some(99),
        |tok| -> Result<Vec<f32>, &'static str> {
            seen.push(tok);
            let next = match seen.len() {
                1 | 2 => 0,
                3 => 1, // first generated token from prefill logits
                4 => 2, // decode forward #1
                _ => 3, // decode forward #2
            };
            let mut logits = vec![0.0f32; 5];
            logits[next] = 5.0;
            Ok(logits)
        },
    )
    .expect("timed phases");
    assert_eq!(gen, vec![1, 2, 3]);
    assert_eq!(seen, vec![10, 20, 30, 1, 2]);
    assert_eq!(m.prefill_tokens, 3);
    assert_eq!(m.decode_tokens, 2);
    assert!(m.prefill_ms >= 0.0 && m.decode_ms >= 0.0);

    // Budget == 0 emits 0 tokens and 0 decode forwards (kills `if budget > 0` removal and `- 1` underflow).
    let (gen0, m0) = run_timed_phases(
        &[10, 20],
        0,
        Some(99),
        |_| -> Result<Vec<f32>, &'static str> { Ok(vec![0.0, 5.0]) },
    )
    .expect("budget 0");
    assert!(gen0.is_empty());
    assert_eq!(m0.prefill_tokens, 2);
    assert_eq!(m0.decode_tokens, 0);

    // Budget == 1 with non-EOS token (eos=Some(99) != 1) isolates budget bound from EOS.
    let (gen1, m1) = run_timed_phases(&[10], 1, Some(99), |_| -> Result<Vec<f32>, &'static str> {
        Ok(vec![0.0, 5.0])
    })
    .expect("budget 1");
    assert_eq!(gen1, vec![1]);
    assert_eq!(m1.decode_tokens, 0);

    // Immediate EOS (token 1 == eos) stops before decode forwards and excludes EOS from generated.
    let (gen_eos, m_eos) =
        run_timed_phases(&[10], 5, Some(1), |_| -> Result<Vec<f32>, &'static str> {
            Ok(vec![0.0, 5.0])
        })
        .expect("eos first");
    assert!(gen_eos.is_empty());
    assert_eq!(m_eos.decode_tokens, 0);

    // Distinct phase durations kill prefill_ms <-> decode_ms swap at from_phases().
    let mut call_n = 0usize;
    let (_, m_timed) =
        run_timed_phases(&[10], 2, Some(99), |_| -> Result<Vec<f32>, &'static str> {
            call_n += 1;
            if call_n == 1 {
                std::thread::sleep(std::time::Duration::from_millis(8));
            }
            Ok(vec![0.0, 5.0])
        })
        .expect("timed swap check");
    assert!(
        m_timed.prefill_ms > m_timed.decode_ms + 3.0,
        "prefill_ms ({}) must reflect prefill delay vs decode_ms ({})",
        m_timed.prefill_ms,
        m_timed.decode_ms
    );

    // Forward error in prefill or decode must propagate (kills swallowing `?`).
    let err_prefill = run_timed_phases(&[10], 2, None, |_| -> Result<Vec<f32>, &'static str> {
        Err("prefill boom")
    });
    assert_eq!(err_prefill.unwrap_err(), "prefill boom");
    let mut dec_calls = 0usize;
    let err_decode = run_timed_phases(&[10], 3, None, |_| -> Result<Vec<f32>, &'static str> {
        dec_calls += 1;
        if dec_calls == 1 {
            Ok(vec![0.0, 5.0])
        } else {
            Err("decode boom")
        }
    });
    assert_eq!(err_decode.unwrap_err(), "decode boom");
}

#[test]
fn from_phases_computes_exact_pp_and_tg_rates() {
    let m = Qwen4BenchMetrics::from_phases(512, 1000.0, 128, 2000.0).expect("valid");
    assert_eq!(m.prefill_tokens, 512);
    assert!((m.prefill_ms - 1000.0).abs() < 1e-12);
    assert!((m.prefill_tok_s - 512.0).abs() < 1e-9);
    assert_eq!(m.decode_tokens, 128);
    assert!((m.decode_ms - 2000.0).abs() < 1e-12);
    assert!((m.decode_tok_s - 64.0).abs() < 1e-9);
}

#[test]
fn from_phases_handles_zero_tokens_and_zero_ms_cleanly() {
    let z_ms = Qwen4BenchMetrics::from_phases(512, 0.0, 128, 0.0).expect("zero ms");
    assert_eq!(z_ms.prefill_tok_s, 0.0);
    assert_eq!(z_ms.decode_tok_s, 0.0);

    let z_tok = Qwen4BenchMetrics::from_phases(0, 25.0, 0, 50.0).expect("zero tok");
    assert_eq!(z_tok.prefill_tok_s, 0.0);
    assert_eq!(z_tok.decode_tok_s, 0.0);
}

#[test]
fn from_phases_rejects_negative_and_non_finite_durations() {
    assert!(Qwen4BenchMetrics::from_phases(10, -0.1, 10, 1.0).is_err());
    assert!(Qwen4BenchMetrics::from_phases(10, 1.0, 10, -0.1).is_err());
    assert!(Qwen4BenchMetrics::from_phases(10, f64::NAN, 10, 1.0).is_err());
    assert!(Qwen4BenchMetrics::from_phases(10, 1.0, 10, f64::NAN).is_err());
    assert!(Qwen4BenchMetrics::from_phases(10, f64::INFINITY, 10, 1.0).is_err());
    assert!(Qwen4BenchMetrics::from_phases(10, 1.0, 10, f64::INFINITY).is_err());
    assert!(Qwen4BenchMetrics::from_phases(10, 1.0, 10, f64::NEG_INFINITY).is_err());
}

#[test]
fn aggregate_pools_across_iterations_and_rejects_empty_or_invalid() {
    assert!(Qwen4BenchMetrics::aggregate(&[]).is_err());
    let s1 = Qwen4BenchMetrics::from_phases(512, 500.0, 128, 1000.0).expect("s1");
    let s2 = Qwen4BenchMetrics::from_phases(512, 1500.0, 128, 3000.0).expect("s2");
    let agg = Qwen4BenchMetrics::aggregate(&[s1, s2]).expect("agg");
    assert_eq!(agg.prefill_tokens, 1024);
    assert!((agg.prefill_ms - 2000.0).abs() < 1e-12);
    assert!((agg.prefill_tok_s - 512.0).abs() < 1e-9);
    assert_eq!(agg.decode_tokens, 256);
    assert!((agg.decode_ms - 4000.0).abs() < 1e-12);
    assert!((agg.decode_tok_s - 64.0).abs() < 1e-9);

    let mut bad_p = s1;
    bad_p.prefill_ms = -1.0;
    assert!(Qwen4BenchMetrics::aggregate(&[bad_p]).is_err());
    // Mixed-sign pair (-1.0 + 1500.0 > 0) kills removing `< 0.0` check on prefill_ms.
    assert!(Qwen4BenchMetrics::aggregate(&[bad_p, s2]).is_err());
    let mut bad_d_neg = s1;
    bad_d_neg.decode_ms = -1.0;
    // Mixed-sign pair (-1.0 + 3000.0 > 0) kills removing `< 0.0` check on decode_ms.
    assert!(Qwen4BenchMetrics::aggregate(&[bad_d_neg, s2]).is_err());
    let mut bad_d = s1;
    bad_d.decode_ms = f64::NAN;
    assert!(Qwen4BenchMetrics::aggregate(&[bad_d]).is_err());

    // Saturating addition prevents overflow on extreme token counts.
    let big = Qwen4BenchMetrics::from_phases(usize::MAX, 10.0, usize::MAX, 10.0).expect("big");
    let sat = Qwen4BenchMetrics::aggregate(&[big, s1]).expect("saturate");
    assert_eq!(sat.prefill_tokens, usize::MAX);
    assert_eq!(sat.decode_tokens, usize::MAX);
}

#[test]
fn pool_splits_and_summarize_generation_preserve_distinct_fields() {
    assert_eq!(
        Qwen4BenchMetrics::pool_splits(&[]).expect("empty"),
        (std::time::Duration::ZERO, None)
    );
    let s1 = Qwen4BenchMetrics::from_phases(512, 250.0, 128, 1000.0).expect("s1");
    let s2 = Qwen4BenchMetrics::from_phases(512, 750.0, 128, 3000.0).expect("s2");
    let (ttft, pooled) = Qwen4BenchMetrics::pool_splits(&[s1, s2]).expect("pooled");
    assert_eq!(ttft, std::time::Duration::from_millis(250));
    let p = pooled.expect("some pooled");
    assert_eq!(p.prefill_tokens, 1024);
    assert_eq!(p.decode_tokens, 256);
    assert!((p.prefill_ms - 1000.0).abs() < 1e-12);
    assert!((p.decode_ms - 4000.0).abs() < 1e-12);

    let m = Qwen4BenchMetrics::from_phases(7, 12.5, 3, 4.25).expect("m");
    let (gen, txt, prompt_toks, total_ms) =
        Qwen4BenchMetrics::summarize_generation(vec![4, 5, 6], "hi".into(), m);
    assert_eq!(gen, vec![4, 5, 6]);
    assert_eq!(txt, "hi");
    assert_eq!(prompt_toks, 7);
    assert!((total_ms - 16.75).abs() < 1e-12);
}

#[test]
fn insert_into_json_emits_exact_llama_bench_keys() {
    let m = Qwen4BenchMetrics::from_phases(512, 1000.0, 128, 1600.0).expect("m");
    let mut obj = serde_json::Map::new();
    m.insert_into_json(&mut obj);
    assert_eq!(obj["prefill_tokens"], 512);
    assert_eq!(obj["prefill_ms"], 1000.0);
    assert_eq!(obj["prefill_tok_s"], 512.0);
    assert_eq!(obj["decode_tokens"], 128);
    assert_eq!(obj["decode_ms"], 1600.0);
    assert_eq!(obj["decode_tok_s"], 80.0);
}

#[test]
fn run_timed_phases_streaming_invokes_callback_before_next_forward() {
    let log = std::cell::RefCell::new(Vec::<(&'static str, u32)>::new());
    let (generated, metrics) = super::run_timed_phases_streaming(
        &[10, 11],
        3,
        Some(99),
        |tok| -> Result<Vec<f32>, &'static str> {
            log.borrow_mut().push(("fwd", tok));
            let mut logits = vec![0.0f32; 8];
            let next = match tok {
                11 => 2,
                2 => 5,
                _ => 7,
            };
            logits[next] = 10.0;
            Ok(logits)
        },
        |tok, is_final| {
            log.borrow_mut().push(("tok", tok));
            assert_eq!(is_final, tok == 7);
        },
    )
    .expect("streaming phases");
    assert_eq!(generated, vec![2, 5, 7]);
    assert_eq!(metrics.prefill_tokens, 2);
    assert_eq!(metrics.decode_tokens, 2);
    // Real callback streaming: each ("tok", t) MUST precede the subsequent ("fwd", t)
    assert_eq!(
        *log.borrow(),
        vec![
            ("fwd", 10),
            ("fwd", 11),
            ("tok", 2),
            ("fwd", 2),
            ("tok", 5),
            ("fwd", 5),
            ("tok", 7),
        ]
    );
}

#[test]
fn run_telemetry_json_and_stderr_banner_emit_pp_tg_and_mtp() {
    let m = Qwen4BenchMetrics::from_phases(512, 100.0, 128, 2000.0).expect("m");
    let mut obj_no_mtp = serde_json::Map::new();
    m.insert_run_telemetry_json(None, &mut obj_no_mtp);
    assert_eq!(obj_no_mtp["pp_tok_s"], 5120.0);
    assert_eq!(obj_no_mtp["tg_tok_s"], 64.0);
    assert_eq!(obj_no_mtp["prefill_ms"], 100.0);
    assert_eq!(obj_no_mtp["decode_ms"], 2000.0);
    assert!(!obj_no_mtp.contains_key("mtp_accept_rate"));

    let mut obj_mtp = serde_json::Map::new();
    m.insert_run_telemetry_json(Some(0.8), &mut obj_mtp);
    assert_eq!(obj_mtp["mtp_accept_rate"], 0.8);

    let b_no_mtp = m.format_stderr_timing_banner(None);
    assert_eq!(
        b_no_mtp,
        "[apr] pp=5120.00 tok/s (512 tok, 100.00 ms) tg=64.00 tok/s (128 tok, 2000.00 ms)"
    );
    let b_mtp = m.format_stderr_timing_banner(Some(0.8));
    assert_eq!(
        b_mtp,
        "[apr] pp=5120.00 tok/s (512 tok, 100.00 ms) tg=64.00 tok/s (128 tok, 2000.00 ms) mtp_accept_rate=0.8000"
    );
}

#[test]
fn run_timed_phases_streaming_never_emits_eos_token_on_first_or_subsequent_step() {
    // Case 1: first generated token is EOS (2) -> on_token must NOT be called
    let mut streamed_first = Vec::new();
    let (gen1, _) = run_timed_phases_streaming(
        &[0],
        4,
        Some(2),
        |_tok| Ok::<_, ()>(vec![0.0, 0.5, 9.0]),
        |t, _| streamed_first.push(t),
    )
    .expect("eos on first");
    assert!(
        gen1.is_empty(),
        "EOS on first token must not enter generated: {gen1:?}"
    );
    assert!(
        streamed_first.is_empty(),
        "EOS on first token must not stream: {streamed_first:?}"
    );

    // Case 2: first token is 1, second token is EOS (2) -> both generated and stream see [1] only
    let mut step = 0usize;
    let mut streamed_second = Vec::new();
    let (gen2, m2) = run_timed_phases_streaming(
        &[0],
        4,
        Some(2),
        |_tok| {
            step += 1;
            Ok::<_, ()>(if step == 1 {
                vec![0.0, 9.0, 0.5]
            } else {
                vec![0.0, 0.5, 9.0]
            })
        },
        |t, _| streamed_second.push(t),
    )
    .expect("eos on second");
    assert_eq!(gen2, vec![1], "EOS on decode step must not enter generated");
    assert_eq!(m2.decode_tokens, 1);
    assert_eq!(
        streamed_second,
        vec![1],
        "EOS on decode step must not stream: {streamed_second:?}"
    );

    // Case 3: budget == 1 -> first token receives is_final == true (kills is_final -> false at :27)
    let mut b1_flags = Vec::new();
    let (gen_b1, _) = run_timed_phases_streaming(
        &[0],
        1,
        Some(2),
        |_tok| Ok::<_, ()>(vec![0.0, 9.0, 0.5]),
        |t, is_final| b1_flags.push((t, is_final)),
    )
    .expect("budget 1 streaming");
    assert_eq!(gen_b1, vec![1]);
    assert_eq!(b1_flags, vec![(1, true)]);
}

#[test]
fn utf8_stream_delta_reassembles_split_multibyte_bpe_tokens_without_fffd() {
    // Split 3-byte UTF-8 '世' ([0xE4] + [0xB8, 0x96]) and 4-byte '🦀' ([0xF0, 0x9F] + [0xA6] + [0x80])
    let chunks: &[&[u8]] = &[
        b"hi",
        &[0xE4],
        &[0xB8, 0x96],
        b"!",
        &[0xF0, 0x9F],
        &[0xA6],
        &[0x80],
    ];
    let mut acc_bytes = Vec::new();
    let mut emitted_bytes = 0usize;
    let mut streamed_concat = String::new();
    let mut pieces = Vec::new();
    for &chunk in chunks {
        acc_bytes.extend_from_slice(chunk);
        let full = String::from_utf8_lossy(&acc_bytes);
        let delta = utf8_stream_delta(&full, &mut emitted_bytes, false).to_string();
        assert!(
            !delta.contains('\u{FFFD}'),
            "split multibyte chunk must never emit U+FFFD: {delta:?}"
        );
        streamed_concat.push_str(&delta);
        pieces.push(delta);
    }
    let final_text = String::from_utf8(acc_bytes).expect("valid utf8");
    assert_eq!(final_text, "hi世!🦀");
    assert_eq!(streamed_concat, final_text);
    assert_eq!(pieces, vec!["hi", "", "世", "!", "", "", "🦀"]);

    // Invalid/incomplete UTF-8 tail [0x61, 0x62, 0xE4]: withheld mid-stream, flushed at end
    let bad_chunks: &[&[u8]] = &[&[0x61, 0x62], &[0xE4]];
    let mut bad_acc = Vec::new();
    let mut bad_emitted = 0usize;
    let mut bad_concat = String::new();
    for &chunk in bad_chunks {
        bad_acc.extend_from_slice(chunk);
        let full = String::from_utf8_lossy(&bad_acc);
        bad_concat.push_str(utf8_stream_delta(&full, &mut bad_emitted, false));
    }
    assert_eq!(
        bad_concat, "ab",
        "incomplete trailing byte withheld mid-stream"
    );
    let bad_final = String::from_utf8_lossy(&bad_acc);
    bad_concat.push_str(utf8_stream_delta(&bad_final, &mut bad_emitted, true));
    assert_eq!(
        bad_concat, bad_final,
        "end-of-stream flush must make concat(stream) == final_text"
    );
    assert_eq!(bad_concat, "ab\u{FFFD}");
}

/// FALSIFY-SA-013: the greedy pick is a largest logit and the first of them, as proved for `greedy`
/// in `ProvableContracts/Theorems/Sampling/SeededDraw.lean`: every list of up to six logits out of
/// four values.
#[test]
fn falsify_sa_013_the_greedy_pick_is_the_first_largest_logit() {
    let values = [-7.5_f32, -1.0, 0.0, 2.25];
    for size in 1..=6_u32 {
        for n in 0..4_usize.pow(size) {
            let logits: Vec<f32> = (0..size).map(|i| values[n / 4_usize.pow(i) % 4]).collect();
            let pick = greedy_argmax(&logits) as usize;
            assert!(logits.iter().all(|&x| x <= logits[pick]), "{logits:?}");
            assert!(
                logits[..pick].iter().all(|&x| x < logits[pick]),
                "{logits:?}"
            );
        }
    }
}

/// FALSIFY-SA-013: the rows `pick_cases_hold` proves for the model.
#[test]
fn falsify_sa_013_greedy_argmax_gives_the_rows_of_the_lean_table() {
    let Some(lean) = crate::commands::lean_cases::workspace_file_or_skip(
        "falsify_sa_013_greedy_argmax_gives_the_rows_of_the_lean_table",
        "crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Sampling/SeededDraw.lean",
    ) else {
        return;
    };
    type Row = (Vec<f32>, usize);
    for (logits, pick) in crate::commands::lean_cases::rows::<Row>(&lean, "greedyCases") {
        assert_eq!(greedy_argmax(&logits) as usize, pick, "{logits:?}");
    }
}
