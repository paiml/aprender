//! Exact falsifier tests bound by `contracts/qwen4-20pct-faster-v1.yaml` (F-Q4F-001..006).

use std::path::PathBuf;

fn load_contract() -> serde_yaml::Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/qwen4-20pct-faster-v1.yaml");
    let text = std::fs::read_to_string(&path).expect("read qwen4-20pct-faster-v1.yaml");
    let doc: serde_yaml::Value = serde_yaml::from_str(&text).expect("parse YAML");
    let eqs = doc["equations"].as_mapping().expect("equations map");
    assert_eq!(eqs.len(), 6, "contract must declare exactly 6 equations");
    let fts = doc["falsification_tests"]
        .as_sequence()
        .expect("falsification_tests seq");
    assert_eq!(fts.len(), 6, "contract must declare exactly 6 falsifiers");
    doc
}

fn falsifier<'a>(doc: &'a serde_yaml::Value, id: &str) -> &'a serde_yaml::Value {
    doc["falsification_tests"]
        .as_sequence()
        .expect("seq")
        .iter()
        .find(|f| f["id"].as_str() == Some(id))
        .unwrap_or_else(|| panic!("missing falsifier {id}"))
}

#[test]
fn f_q4f_001_option_b_mtp_speculative_decode() {
    let doc = load_contract();
    assert_eq!(
        doc["equations"]["mtp_speculative_decode_gate"]["formula"].as_str(),
        Some(
            "mtp_enabled == true AND mtp_layer == \"blk.40\"\n\
             AND throughput_metric == \"accepted_tokens_per_sec\"\n\
             AND n_predict >= 128 AND ignore_eos == true\n\
             AND competitor_mode == \"llama.cpp_best_available\"\n"
        )
    );
    assert_eq!(
        falsifier(&doc, "F-Q4F-001")["prediction"].as_str(),
        Some("Any Pillar 1 receipt with throughput_metric != accepted_tokens_per_sec or mtp_enabled != true is REJECTED.")
    );
}

#[test]
fn f_q4f_002_statistical_dominance_and_pin_age() {
    let doc = load_contract();
    assert_eq!(
        doc["equations"]["statistical_dominance_and_idle_host"]["formula"].as_str(),
        Some(
            "n_warmup >= 1 AND n_measured >= 5 AND sample_cv_pct <= 5.0 AND (n_runs_min >= 15 OR bootstrap_95_lb_ratio >= 1.20)\n\
             AND competitor_pin_max_age_days <= 14\n\
             AND interleaved_abab == true AND idle_host_check == true\n\
             AND (min(apr_tps) >= 1.20 * max(comp_tps) OR bootstrap_95_lb_ratio >= 1.20)\n\
             AND (ttft_ratio_ub <= 1.0 / 1.20)\n"
        )
    );
    assert_eq!(
        falsifier(&doc, "F-Q4F-002")["prediction"].as_str(),
        Some("A receipt is REJECTED iff n_warmup < 1 OR n_measured < 5 OR sample_cv_pct > 5.0 OR (n_runs_min < 15 AND bootstrap_95_lb_ratio < 1.20) OR competitor_pin_max_age_days > 14 OR interleaved_abab != true OR idle_host_check != true OR (min(apr_tps) < 1.20 * max(comp_tps) AND bootstrap_95_lb_ratio < 1.20) OR ttft_ratio_ub > 1.0 / 1.20.")
    );
}

#[test]
fn f_q4f_003_roofline_and_uma_strategy() {
    let doc = load_contract();
    assert_eq!(
        doc["equations"]["roofline_and_uma_strategy_precondition"]["formula"].as_str(),
        Some(
            "measured_gb10_stream_gb_s == 241.24 AND uma_alloc_strategy == \"cudaMalloc\"\n\
             AND ceiling_tps(q) = measured_gb10_stream_gb_s / bytes_read_per_token(q)\n\
             AND nsys_profile_receipt_present == true\n"
        )
    );
    assert_eq!(
        falsifier(&doc, "F-Q4F-003")["prediction"].as_str(),
        Some("Selecting cudaHostRegister/pageable_mmap or omitting nsys_profile_receipt is REJECTED.")
    );
}

#[test]
fn f_q4f_004_full_logit_parity_and_ple() {
    let doc = load_contract();
    assert_eq!(
        doc["equations"]["full_logit_parity_and_ple_honesty"]["formula"].as_str(),
        Some(concat!(
            "|logits| == 248320 AND top1_match == true\n",
            "AND ((quant == Q8_0 => cosine(logits_apr, logits_ref) >= 0.999)\n",
            "  AND (quant == UD_Q4_K_M => cosine(logits_apr, logits_ref) >= 0.990))\n",
            "AND ple_layer_ran == true AND ple_kernel_launches > 0\n",
            "AND chunked_gdn_state_parity == true\n",
        ))
    );
    assert_eq!(
        falsifier(&doc, "F-Q4F-004")["prediction"].as_str(),
        Some("A receipt with top-1 only, ple_layer_ran=false, or zero PLE launches is REJECTED.")
    );
}

#[test]
fn f_q4f_005_six_verb_cli_suite() {
    let doc = load_contract();
    assert_eq!(
        doc["equations"]["six_verb_cli_suite_gate"]["formula"].as_str(),
        Some(
            "inspect_ms < 100 AND inspect_rss_mib < 100 AND inspect_speedup >= 1.20\n\
             AND tensors_ms < 100 AND tensors_rss_mib < 100 AND tensors_speedup >= 1.20\n\
             AND validate_hdr_ms < 100 AND validate_xxh64_speedup >= 1.20\n\
             AND eval_speedup >= 1.20 AND |delta_ppl| <= 0.05\n\
             AND bench_pp512_speedup >= 1.20 AND bench_tg128_speedup >= 1.20\n\
             AND quantize_mb_s_speedup >= 1.20 AND quantize_plan_exact == true\n"
        )
    );
    assert_eq!(
        falsifier(&doc, "F-Q4F-005")["prediction"].as_str(),
        Some("apr inspect or apr tensors reading > data_offset bytes or taking >= 100 ms is REJECTED.")
    );
}

#[test]
fn f_q4f_006_qlora_fairness_and_convergence() {
    let doc = load_contract();
    assert_eq!(
        doc["equations"]["qlora_fairness_and_convergence_gate"]["formula"].as_str(),
        Some(
            "base_quant == \"NF4\" AND lora_rank == 16 AND lora_alpha == 32\n\
             AND lr == 2e-4 AND optimizer == \"adamw_8bit\" AND seq_len == 512 AND batch_size == 1\n\
             AND non_pad_tps_ratio >= 1.20 AND competitor_fast_path_cuda == true\n\
             AND |loss_apr[0] - loss_comp[0]| <= 0.02\n\
             AND loss_apr[50] < loss_apr[0]\n\
             AND max(loss_apr[10..50]) < 1.1 * min(loss_apr[0..10])\n"
        )
    );
    assert_eq!(
        falsifier(&doc, "F-Q4F-006")["prediction"].as_str(),
        Some("Missing sm_121a CUDA fast-path kernels or max(loss[10:50]) >= 1.1*min(loss[0:10]) is REJECTED.")
    );
}
