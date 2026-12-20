use super::*;
use crate::commands::pull::detect_gguf_shards;

#[test]
fn quant_match_rank_exact_and_no_bleed() {
    assert_eq!(quant_match_rank("UD-Q4_K_M", "UD-Q4_K_M"), Some(0));
    assert_eq!(quant_match_rank("UD-Q4_K_M.gguf", "ud-q4_k_m"), Some(0));
    assert_eq!(
        quant_match_rank("Qwen4-35B-A3B-UD-Q4_K_M", "UD-Q4_K_M"),
        Some(1)
    );
    assert_eq!(quant_match_rank("Qwen4_UD-Q4_K_M", "UD-Q4_K_M"), Some(1));
    assert_eq!(quant_match_rank("Qwen4.UD-Q4_K_M", "UD-Q4_K_M"), Some(1));
    assert_eq!(quant_match_rank("UD-Q4_K_M/part", "UD-Q4_K_M"), Some(2));
    assert_eq!(quant_match_rank("BF16", "UD-Q4_K_M"), None);
    assert_eq!(
        quant_match_rank("Qwen4-35B-A3B-UD-Q4_K_M_XL", "UD-Q4_K_M"),
        None
    );
    assert_eq!(quant_match_rank("Qwen4-35B-A3B-Q4_K_M", "UD-Q4_K_M"), None);
    assert_eq!(quant_match_rank("Qwen4-35B-A3B-UD-Q4_K_M", ""), None);
    assert_eq!(quant_match_rank("model-", ""), None);
    assert_eq!(quant_match_rank("", ""), None);
    assert_eq!(quant_match_rank("UD-Q4_K_MX/part", "UD-Q4_K_M"), None);
    assert_eq!(
        quant_match_rank("x/UD-Q4_K_M/y/z.gguf", "UD-Q4_K_M"),
        Some(2)
    );
    assert_eq!(quant_match_rank("model-Q4_K_M", "Q4_K_M"), Some(1));
    assert_eq!(quant_match_rank("model-UD-Q4_K_M", "Q4_K_M"), Some(2));
    assert_eq!(quant_match_rank("UD-Q4_K_M", "Q4_K_M"), Some(2));
    assert_eq!(quant_match_rank("model-ud-ud-q4_k_m", "ud-q4_k_m"), Some(1));
    // Non-ASCII Kelvin sign must not match ASCII 'k' (kills to_ascii_lowercase -> to_lowercase)
    assert_eq!(quant_match_rank("UD-Q4_\u{212A}_M", "UD-Q4_K_M"), None);
    // Glued alphanumeric prefixes must not bleed into a quant tag (kills bare ends_with)
    assert_eq!(quant_match_rank("model-IQ4_K_M", "Q4_K_M"), None);
    assert_eq!(quant_match_rank("model-IQ4_0", "Q4_0"), None);
    assert_eq!(quant_match_rank("xQ4_K_M", "Q4_K_M"), None);
}

#[test]
fn pick_gguf_shard_group_follows_default_priority_ladder() {
    let ud_vs_plain = vec![
        ("m-q4_k_m".to_string(), vec!["m.gguf".to_string()]),
        ("x-ud-q4_k_m".to_string(), vec!["ud.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&ud_vs_plain),
        Some(vec!["ud.gguf".to_string()])
    );
    let ladder_1 = vec![
        ("m-q4_k_s".to_string(), vec!["s.gguf".to_string()]),
        ("m-q4_k_m".to_string(), vec!["m.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&ladder_1),
        Some(vec!["m.gguf".to_string()])
    );
    let ladder_2 = vec![
        ("m-q4_0".to_string(), vec!["q40.gguf".to_string()]),
        ("m-q4_k_s".to_string(), vec!["s.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&ladder_2),
        Some(vec!["s.gguf".to_string()])
    );
    let ladder_3 = vec![
        ("m-q8_0".to_string(), vec!["q8.gguf".to_string()]),
        ("m-q4_0".to_string(), vec!["q40.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&ladder_3),
        Some(vec!["q40.gguf".to_string()])
    );
    let ladder_4 = vec![
        ("m-bf16".to_string(), vec!["bf16.gguf".to_string()]),
        ("m-q8_0".to_string(), vec!["q8.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&ladder_4),
        Some(vec!["q8.gguf".to_string()])
    );
    // Non-ladder groups pick deterministically by stem (never None -> never regresses #1893)
    let one_non_prio = vec![("m-bf16".to_string(), vec!["a.gguf".to_string()])];
    assert_eq!(
        pick_gguf_shard_group(&one_non_prio),
        Some(vec!["a.gguf".to_string()])
    );
    let two_non_prio_fwd = vec![
        ("m-bf16".to_string(), vec!["a.gguf".to_string()]),
        ("m-f16".to_string(), vec!["b.gguf".to_string()]),
    ];
    let two_non_prio_rev = vec![
        ("m-f16".to_string(), vec!["b.gguf".to_string()]),
        ("m-bf16".to_string(), vec!["a.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&two_non_prio_fwd),
        Some(vec!["a.gguf".to_string()])
    );
    assert_eq!(
        pick_gguf_shard_group(&two_non_prio_rev),
        Some(vec!["a.gguf".to_string()])
    );
    // (a) 3 non-ladder groups -> pin deterministic min ("a.gguf")
    let three_non_prio = vec![
        ("m-q3_k".to_string(), vec!["c.gguf".to_string()]),
        ("m-bf16".to_string(), vec!["a.gguf".to_string()]),
        ("m-f16".to_string(), vec!["b.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&three_non_prio),
        Some(vec!["a.gguf".to_string()])
    );
    // (b) case-folding tie-break: "a-f16" < "b-bf16" despite uppercase 'B' < 'a' in ASCII
    let case_fold = vec![
        ("B-bf16".to_string(), vec!["A.gguf".to_string()]),
        ("a-f16".to_string(), vec!["b.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&case_fold),
        Some(vec!["b.gguf".to_string()])
    );
    // (1) rsplit('/') basename match beats lower-priority quant
    let subdir_q4 = vec![
        ("a/q4_k_m".to_string(), vec!["A.gguf".to_string()]),
        ("b-q8_0".to_string(), vec!["B.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&subdir_q4),
        Some(vec!["A.gguf".to_string()])
    );
    // (4) same-quant rank tie-break: rank 1 (suffix) beats rank 2 (dir), rank 0 (exact) beats rank 1
    let same_quant_dir_vs_suffix = vec![
        ("a/q4_k_m/model".to_string(), vec!["dir.gguf".to_string()]),
        ("b-q4_k_m".to_string(), vec!["suffix.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&same_quant_dir_vs_suffix),
        Some(vec!["suffix.gguf".to_string()])
    );
    let same_quant_exact_vs_suffix = vec![
        ("b-q4_k_m".to_string(), vec!["suffix.gguf".to_string()]),
        ("q4_k_m".to_string(), vec!["exact.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&same_quant_exact_vs_suffix),
        Some(vec!["exact.gguf".to_string()])
    );
    // Same-tier tie preserves first-seen order (kills min_by_key vs reversed iteration)
    let same_tier_tie = vec![
        ("m-q4_k_m".to_string(), vec!["a.gguf".to_string()]),
        ("n-q4_k_m".to_string(), vec!["b.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group(&same_tier_tie),
        Some(vec!["a.gguf".to_string()])
    );
    assert_eq!(pick_gguf_shard_group(&[]), None);
}

#[test]
fn detect_gguf_shards_uses_quant_ladder_not_alphabetical_bf16() {
    let files = [
        "BF16-00001-of-00002.gguf",
        "BF16-00002-of-00002.gguf",
        "UD-Q4_K_M-00001-of-00002.gguf",
        "UD-Q4_K_M-00002-of-00002.gguf",
    ];
    let picked = detect_gguf_shards(&files).expect("default pick");
    assert_eq!(
        picked,
        vec![
            "UD-Q4_K_M-00001-of-00002.gguf",
            "UD-Q4_K_M-00002-of-00002.gguf",
        ]
    );
    // (2) missing last part (1..=total vs 1..total) must return None
    assert_eq!(
        detect_gguf_shards(&["m-00001-of-00002.gguf", "m-00003-of-00002.gguf"]),
        None
    );
    // (3) single-part total == 1 (total >= 2 vs >= 1) must return None
    assert_eq!(detect_gguf_shards(&["m-00001-of-00001.gguf"]), None);
    // Over-complete 3-of-2 (parts.len() == total vs >= total) must return None
    assert_eq!(
        detect_gguf_shards(&[
            "m-00001-of-00002.gguf",
            "m-00002-of-00002.gguf",
            "m-00003-of-00002.gguf",
        ]),
        None
    );
    // Detect-level group iteration order (same rung & c.first fallback preserve BTreeMap order)
    assert_eq!(
        detect_gguf_shards(&[
            "a-q4_k_m-00001-of-00002.gguf",
            "a-q4_k_m-00002-of-00002.gguf",
            "b-q4_k_m-00001-of-00002.gguf",
            "b-q4_k_m-00002-of-00002.gguf",
        ]),
        Some(vec![
            "a-q4_k_m-00001-of-00002.gguf".to_string(),
            "a-q4_k_m-00002-of-00002.gguf".to_string(),
        ])
    );
    // 2 non-ladder complete shard groups through detect_gguf_shards return a complete group
    // (never None, preventing #1893 fallthrough to single-part select_best_gguf)
    assert_eq!(
        detect_gguf_shards(&[
            "m-f16-00001-of-00002.gguf",
            "m-f16-00002-of-00002.gguf",
            "m-bf16-00001-of-00002.gguf",
            "m-bf16-00002-of-00002.gguf",
        ]),
        Some(vec![
            "m-bf16-00001-of-00002.gguf".to_string(),
            "m-bf16-00002-of-00002.gguf".to_string(),
        ])
    );
    // (c) same prefix different totals (m, 2) and (m, 3) both complete -> pin BTreeMap order (2-part first)
    assert_eq!(
        detect_gguf_shards(&[
            "m-00001-of-00003.gguf",
            "m-00002-of-00003.gguf",
            "m-00003-of-00003.gguf",
            "m-00001-of-00002.gguf",
            "m-00002-of-00002.gguf",
        ]),
        Some(vec![
            "m-00001-of-00002.gguf".to_string(),
            "m-00002-of-00002.gguf".to_string(),
        ])
    );
}
