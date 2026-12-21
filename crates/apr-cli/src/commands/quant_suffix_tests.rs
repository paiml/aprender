use super::{pick_gguf_shard_group_for_quant, select_single_gguf_for_quant, split_repo_quant};
use crate::commands::pull::{detect_gguf_shards_for_quant, resolve_gguf_candidates, ResolvedModel};

#[test]
fn split_repo_quant_parses_valid_and_rejects_invalid_specifiers() {
    assert_eq!(
        split_repo_quant("Qwen4-35B-A3B-GGUF").expect("bare repo"),
        ("Qwen4-35B-A3B-GGUF", None)
    );
    assert_eq!(
        split_repo_quant("Qwen4-35B-A3B-GGUF:UD-Q4_K_M").expect("quant suffix"),
        ("Qwen4-35B-A3B-GGUF", Some("UD-Q4_K_M"))
    );
    // Exercises every allowed character class: lowercase, uppercase, digit, '-', '_', '.'.
    assert_eq!(
        split_repo_quant("repo:aZ09-_.m").expect("all allowed chars"),
        ("repo", Some("aZ09-_.m"))
    );

    let empty_err = split_repo_quant("").expect_err("empty repo must fail");
    assert!(
        empty_err
            .to_string()
            .contains("Empty HuggingFace repository name"),
        "got: {empty_err}"
    );

    for bad in [
        "repo:",
        ":Q4_K_M",
        "repo:a:b",
        "repo:.",
        "repo:..",
        "repo:Q4 K",
        "repo:Q4/K",
        "repo:Q4%20",
        "repo:Q4@v1",
    ] {
        let err = split_repo_quant(bad).expect_err(&format!("must reject {bad}"));
        assert!(
            err.to_string().contains("Invalid quant specifier"),
            "for {bad} got: {err}"
        );
    }
}

#[test]
fn pick_gguf_shard_group_for_quant_selects_requested_quant_and_tie_breaks() {
    let bf16 = vec![
        "BF16-00001-of-00002.gguf".to_string(),
        "BF16-00002-of-00002.gguf".to_string(),
    ];
    let ud = vec![
        "UD-Q4_K_M-00001-of-00002.gguf".to_string(),
        "UD-Q4_K_M-00002-of-00002.gguf".to_string(),
    ];
    let groups = vec![
        ("BF16".to_string(), bf16.clone()),
        ("UD-Q4_K_M".to_string(), ud.clone()),
    ];

    assert_eq!(
        pick_gguf_shard_group_for_quant(&groups, Some("UD-Q4_K_M")),
        Some(ud.clone())
    );
    assert_eq!(
        pick_gguf_shard_group_for_quant(&groups, Some("BF16")),
        Some(bf16)
    );
    assert_eq!(
        pick_gguf_shard_group_for_quant(&groups, Some("Q5_K_M")),
        None
    );
    assert_eq!(pick_gguf_shard_group_for_quant(&groups, None), Some(ud));

    // Rank tie-break: rank 0 ("q4_k_m") beats rank 1 ("a-q4_k_m"); rank 1 ("z-q4_k_m") beats rank 2 ("a-ud-q4_k_m").
    let rank_groups = vec![
        ("a-ud-q4_k_m".to_string(), vec!["r2.gguf".to_string()]),
        ("z-q4_k_m".to_string(), vec!["r1.gguf".to_string()]),
        ("q4_k_m".to_string(), vec!["r0.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group_for_quant(&rank_groups, Some("q4_k_m")),
        Some(vec!["r0.gguf".to_string()])
    );
    assert_eq!(
        pick_gguf_shard_group_for_quant(&rank_groups[..2], Some("q4_k_m")),
        Some(vec!["r1.gguf".to_string()])
    );

    // Case-folded tie-break, then original-case ASCII tie-break ('A' < 'a').
    let case_fold = vec![
        ("B-q4_k_m".to_string(), vec!["B.gguf".to_string()]),
        ("a-q4_k_m".to_string(), vec!["a.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group_for_quant(&case_fold, Some("q4_k_m")),
        Some(vec!["a.gguf".to_string()])
    );
    let exact_case = vec![
        ("a-q4_k_m".to_string(), vec!["lower.gguf".to_string()]),
        ("A-q4_k_m".to_string(), vec!["upper.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group_for_quant(&exact_case, Some("q4_k_m")),
        Some(vec!["upper.gguf".to_string()])
    );
}

#[test]
fn select_single_gguf_for_quant_ranks_and_tie_breaks() {
    let files = ["a-ud-q4_k_m.gguf", "z-q4_k_m.gguf", "q4_k_m.gguf"];
    assert_eq!(
        select_single_gguf_for_quant(&files, "q4_k_m"),
        Some("q4_k_m.gguf")
    );
    assert_eq!(
        select_single_gguf_for_quant(&files[..2], "q4_k_m"),
        Some("z-q4_k_m.gguf")
    );
    assert_eq!(select_single_gguf_for_quant(&files, "Q8_0"), None);

    assert_eq!(
        select_single_gguf_for_quant(&["B-q4_k_m.gguf", "a-q4_k_m.gguf"], "q4_k_m"),
        Some("a-q4_k_m.gguf")
    );
    assert_eq!(
        select_single_gguf_for_quant(&["a-q4_k_m.gguf", "A-q4_k_m.gguf"], "q4_k_m"),
        Some("A-q4_k_m.gguf")
    );
}

#[test]
fn resolve_gguf_candidates_handles_sharded_single_file_and_fails_closed_on_missing_quant() {
    let sharded = [
        "BF16-00001-of-00002.gguf",
        "BF16-00002-of-00002.gguf",
        "UD-Q4_K_M-00001-of-00002.gguf",
        "UD-Q4_K_M-00002-of-00002.gguf",
    ];
    assert_eq!(
        detect_gguf_shards_for_quant(&sharded, Some("BF16")),
        Some(vec![
            "BF16-00001-of-00002.gguf".to_string(),
            "BF16-00002-of-00002.gguf".to_string(),
        ])
    );

    match resolve_gguf_candidates(&sharded, "unsloth", "Qwen4-35B-A3B-GGUF", Some("BF16"))
        .expect("sharded BF16")
    {
        ResolvedModel::Sharded {
            org,
            repo,
            shard_files,
        } => {
            assert_eq!(org, "unsloth");
            assert_eq!(repo, "Qwen4-35B-A3B-GGUF");
            assert_eq!(
                shard_files,
                vec!["BF16-00001-of-00002.gguf", "BF16-00002-of-00002.gguf"]
            );
        }
        other => panic!("expected Sharded, got {other:?}"),
    }

    let singles = ["model-BF16.gguf", "model-Q4_K_M.gguf"];
    match resolve_gguf_candidates(&singles, "org", "repo", Some("Q4_K_M")).expect("single Q4_K_M") {
        ResolvedModel::SingleFile(u) => assert_eq!(u, "hf://org/repo/model-Q4_K_M.gguf"),
        other => panic!("expected SingleFile, got {other:?}"),
    }

    // Missing quant fails closed (never falls back to BF16).
    let err = resolve_gguf_candidates(&sharded, "org", "repo", Some("Q5_K_M"))
        .expect_err("missing quant must fail closed");
    assert!(
        err.to_string()
            .contains("No GGUF matching quant 'Q5_K_M' found in org/repo"),
        "got: {err}"
    );
    let err_empty = resolve_gguf_candidates(&[], "org", "repo", Some("UD-Q4_K_M"))
        .expect_err("empty list with quant must fail closed");
    assert!(
        err_empty
            .to_string()
            .contains("No GGUF matching quant 'UD-Q4_K_M' found in org/repo"),
        "got: {err_empty}"
    );

    // quant == None preserves default select_best_gguf for single-file repos.
    match resolve_gguf_candidates(&singles, "org", "repo", None).expect("default single") {
        ResolvedModel::SingleFile(u) => assert_eq!(u, "hf://org/repo/model-Q4_K_M.gguf"),
        other => panic!("expected SingleFile, got {other:?}"),
    }
}
