//! Exact falsifier tests bound by `contracts/qwen4-20pct-faster-v1.yaml` (F-Q4F-001..006).

use sha2::{Digest, Sha256};
use std::path::PathBuf;

const EXPECTED_YAML_SHA256: &str =
    "571938368c78fa6d337809f76308dbc6d875bb141b244755ad5fec6b772ff4ca";

fn load_contract() -> serde_yaml::Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/qwen4-20pct-faster-v1.yaml");
    let text = std::fs::read_to_string(&path).expect("read qwen4-20pct-faster-v1.yaml");
    let digest = format!("{:x}", Sha256::digest(text.as_bytes()));
    assert_eq!(
        digest, EXPECTED_YAML_SHA256,
        "contract YAML SHA-256 drifted"
    );
    let doc: serde_yaml::Value = serde_yaml::from_str(&text).expect("parse YAML");
    assert_eq!(doc["equations"].as_mapping().expect("map").len(), 6);
    assert_eq!(
        doc["falsification_tests"].as_sequence().expect("seq").len(),
        6
    );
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
        Some("A receipt is REJECTED iff mtp_enabled != true OR mtp_layer != \"blk.40\" OR throughput_metric != \"accepted_tokens_per_sec\" OR !(n_predict >= 128) OR ignore_eos != true OR competitor_mode != \"llama.cpp_best_available\".")
    );
    let eval = |mtp: bool, layer: &str, metric: &str, n_pred: u32, ignore_eos: bool, mode: &str| {
        mtp && layer == "blk.40"
            && metric == "accepted_tokens_per_sec"
            && n_pred >= 128
            && ignore_eos
            && mode == "llama.cpp_best_available"
    };
    let rejected =
        |mtp: bool, layer: &str, metric: &str, n_pred: u32, ignore_eos: bool, mode: &str| {
            !mtp || layer != "blk.40"
                || metric != "accepted_tokens_per_sec"
                || !(n_pred >= 128)
                || !ignore_eos
                || mode != "llama.cpp_best_available"
        };
    assert!(!eval(
        true,
        "blk.40",
        "accepted_tokens_per_sec",
        64,
        true,
        "llama.cpp_best_available"
    ));
    assert!(rejected(
        true,
        "blk.40",
        "accepted_tokens_per_sec",
        64,
        true,
        "llama.cpp_best_available"
    ));
    assert!(eval(
        true,
        "blk.40",
        "accepted_tokens_per_sec",
        128,
        true,
        "llama.cpp_best_available"
    ));
    assert!(!rejected(
        true,
        "blk.40",
        "accepted_tokens_per_sec",
        128,
        true,
        "llama.cpp_best_available"
    ));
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
        Some("A receipt is REJECTED iff !(n_warmup >= 1) OR !(n_measured >= 5) OR !(sample_cv_pct <= 5.0) OR (!(n_runs_min >= 15) AND !(bootstrap_95_lb_ratio >= 1.20)) OR !(competitor_pin_max_age_days <= 14) OR interleaved_abab != true OR idle_host_check != true OR (!(min(apr_tps) >= 1.20 * max(comp_tps)) AND !(bootstrap_95_lb_ratio >= 1.20)) OR !(ttft_ratio_ub <= 1.0 / 1.20).")
    );
    let eval = |cv: f64, boot: f64, ttft: f64| cv <= 5.0 && boot >= 1.20 && ttft <= 1.0 / 1.20;
    let rejected =
        |cv: f64, boot: f64, ttft: f64| !(cv <= 5.0) || !(boot >= 1.20) || !(ttft <= 1.0 / 1.20);
    assert!(!eval(f64::NAN, 1.25, 0.80));
    assert!(rejected(f64::NAN, 1.25, 0.80));
    assert!(eval(2.0, 1.25, 0.80));
    assert!(!rejected(2.0, 1.25, 0.80));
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
        Some("A receipt is REJECTED iff measured_gb10_stream_gb_s != 241.24 OR uma_alloc_strategy != \"cudaMalloc\" OR ceiling_tps(q) != measured_gb10_stream_gb_s / bytes_read_per_token(q) OR nsys_profile_receipt_present != true.")
    );
    let eval = |stream: f64, uma: &str, nsys: bool| stream == 241.24 && uma == "cudaMalloc" && nsys;
    let rejected =
        |stream: f64, uma: &str, nsys: bool| stream != 241.24 || uma != "cudaMalloc" || !nsys;
    assert!(!eval(230.0, "cudaMalloc", true));
    assert!(rejected(230.0, "cudaMalloc", true));
    assert!(!eval(f64::NAN, "cudaMalloc", true));
    assert!(rejected(f64::NAN, "cudaMalloc", true));
    assert!(eval(241.24, "cudaMalloc", true));
    assert!(!rejected(241.24, "cudaMalloc", true));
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
        Some("A receipt is REJECTED iff |logits| != 248320 OR top1_match != true OR (quant == Q8_0 AND !(cosine(logits_apr, logits_ref) >= 0.999)) OR (quant == UD_Q4_K_M AND !(cosine(logits_apr, logits_ref) >= 0.990)) OR ple_layer_ran != true OR !(ple_kernel_launches > 0) OR chunked_gdn_state_parity != true.")
    );
    let eval =
        |dim: usize, top1: bool, quant: &str, cos: f64, ple: bool, launches: u32, gdn: bool| {
            dim == 248_320
                && top1
                && (quant != "Q8_0" || cos >= 0.999)
                && (quant != "UD_Q4_K_M" || cos >= 0.990)
                && ple
                && launches > 0
                && gdn
        };
    let rejected =
        |dim: usize, top1: bool, quant: &str, cos: f64, ple: bool, launches: u32, gdn: bool| {
            dim != 248_320
                || !top1
                || (quant == "Q8_0" && !(cos >= 0.999))
                || (quant == "UD_Q4_K_M" && !(cos >= 0.990))
                || !ple
                || !(launches > 0)
                || !gdn
        };
    assert!(!eval(248_320, true, "Q8_0", 0.9985, true, 40, true));
    assert!(rejected(248_320, true, "Q8_0", 0.9985, true, 40, true));
    assert!(!eval(248_320, true, "Q8_0", f64::NAN, true, 40, true));
    assert!(rejected(248_320, true, "Q8_0", f64::NAN, true, 40, true));
    assert!(eval(248_320, true, "Q8_0", 0.9992, true, 40, true));
    assert!(!rejected(248_320, true, "Q8_0", 0.9992, true, 40, true));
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
        Some("A receipt is REJECTED iff !(inspect_ms < 100) OR !(inspect_rss_mib < 100) OR !(inspect_speedup >= 1.20) OR !(tensors_ms < 100) OR !(tensors_rss_mib < 100) OR !(tensors_speedup >= 1.20) OR !(validate_hdr_ms < 100) OR !(validate_xxh64_speedup >= 1.20) OR !(eval_speedup >= 1.20) OR !(|delta_ppl| <= 0.05) OR !(bench_pp512_speedup >= 1.20) OR !(bench_tg128_speedup >= 1.20) OR !(quantize_mb_s_speedup >= 1.20) OR quantize_plan_exact != true.")
    );
    let eval = |inspect_ms: f64, inspect_rss: f64, inspect_speedup: f64| {
        inspect_ms < 100.0 && inspect_rss < 100.0 && inspect_speedup >= 1.20
    };
    let rejected = |inspect_ms: f64, inspect_rss: f64, inspect_speedup: f64| {
        !(inspect_ms < 100.0) || !(inspect_rss < 100.0) || !(inspect_speedup >= 1.20)
    };
    assert!(!eval(20.0, 20.0, 1.10));
    assert!(rejected(20.0, 20.0, 1.10));
    assert!(!eval(f64::NAN, 20.0, 1.25));
    assert!(rejected(f64::NAN, 20.0, 1.25));
    assert!(eval(20.0, 20.0, 1.25));
    assert!(!rejected(20.0, 20.0, 1.25));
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
        Some("A receipt is REJECTED iff base_quant != \"NF4\" OR lora_rank != 16 OR lora_alpha != 32 OR lr != 2e-4 OR optimizer != \"adamw_8bit\" OR seq_len != 512 OR batch_size != 1 OR !(non_pad_tps_ratio >= 1.20) OR competitor_fast_path_cuda != true OR !(|loss_apr[0] - loss_comp[0]| <= 0.02) OR !(loss_apr[50] < loss_apr[0]) OR !(max(loss_apr[10..50]) < 1.1 * min(loss_apr[0..10])).")
    );
    let eval = |non_pad_tps_ratio: f64, cuda_fast: bool, dloss0: f64, l0: f64, l50: f64| {
        non_pad_tps_ratio >= 1.20 && cuda_fast && dloss0.abs() <= 0.02 && l50 < l0
    };
    let rejected = |non_pad_tps_ratio: f64, cuda_fast: bool, dloss0: f64, l0: f64, l50: f64| {
        !(non_pad_tps_ratio >= 1.20) || !cuda_fast || !(dloss0.abs() <= 0.02) || !(l50 < l0)
    };
    assert!(!eval(1.05, true, 0.01, 2.5, 1.8));
    assert!(rejected(1.05, true, 0.01, 2.5, 1.8));
    assert!(!eval(f64::NAN, true, 0.01, 2.5, 1.8));
    assert!(rejected(f64::NAN, true, 0.01, 2.5, 1.8));
    assert!(eval(1.25, true, 0.01, 2.5, 1.8));
    assert!(!rejected(1.25, true, 0.01, 2.5, 1.8));
}
