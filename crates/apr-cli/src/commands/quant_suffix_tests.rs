use super::{
    exact_quant_match_rank, pick_gguf_shard_group_for_quant, select_single_gguf_for_quant,
    split_repo_quant,
};
use crate::commands::pull::{
    detect_gguf_shards_for_quant, resolve_gguf_candidates, resolve_hf_filenames, resolve_hf_model,
    ResolvedModel,
};
use crate::error::CliError;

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

    // Exhaustively verify every ASCII byte 0..=127 against the allowlist (kills any extra byte).
    for b in 0u8..=127 {
        let candidate = format!("repo:q{}", b as char);
        let expected_ok = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.');
        assert_eq!(
            split_repo_quant(&candidate).is_ok(),
            expected_ok,
            "unexpected result for byte 0x{b:02x} ({:?})",
            b as char
        );
    }
    assert!(split_repo_quant("repo:q\u{00e9}").is_err());

    let empty_err = split_repo_quant("").expect_err("empty repo must fail");
    assert!(
        matches!(empty_err, CliError::ValidationFailed(ref m) if m.contains("Empty HuggingFace repository name")),
        "got: {empty_err}"
    );

    for bad in ["repo:", ":Q4_K_M", "repo:a:b", "repo:.", "repo:.."] {
        let err = split_repo_quant(bad).expect_err(&format!("must reject {bad}"));
        assert!(
            matches!(err, CliError::ValidationFailed(ref m) if m.contains("Invalid quant specifier")),
            "for {bad} got: {err}"
        );
    }
}

#[test]
fn exact_quant_match_rank_is_strict_on_delimiters_and_ud_prefix() {
    assert_eq!(
        exact_quant_match_rank("UD-Q4_K_M.gguf", "ud-q4_k_m"),
        Some(0)
    );
    assert_eq!(
        exact_quant_match_rank("Qwen4-35B-A3B-UD-Q4_K_M.gguf", "UD-Q4_K_M"),
        Some(1)
    );
    assert_eq!(
        exact_quant_match_rank("Qwen4.UD-Q4_K_M.gguf", "UD-Q4_K_M"),
        Some(1)
    );
    assert_eq!(
        exact_quant_match_rank("model-ud-ud-q4_k_m.gguf", "ud-q4_k_m"),
        Some(1)
    );
    assert_eq!(
        exact_quant_match_rank("x/UD-Q4_K_M/y/z.gguf", "UD-Q4_K_M"),
        Some(2)
    );
    assert_eq!(
        exact_quant_match_rank("model-Q4_K_M.gguf", "Q4_K_M"),
        Some(1)
    );
    // Word ending in "ud" before "-Q4_K_M" is NOT a UD- quant prefix (pins non-alphanumeric boundary).
    assert_eq!(
        exact_quant_match_rank("cloud-Q4_K_M.gguf", "Q4_K_M"),
        Some(1)
    );
    // Digit before "ud-Q4_K_M" is alphanumeric, not a UD- delimiter (kills is_ascii_alphabetic).
    assert_eq!(exact_quant_match_rank("1ud-Q4_K_M.gguf", "Q4_K_M"), Some(1));
    // UD- basename mismatch still falls through to exact directory-segment match (rank 2).
    assert_eq!(
        exact_quant_match_rank("Q4_K_M/UD-Q4_K_M.gguf", "Q4_K_M"),
        Some(2)
    );

    // Strict suffix: underscore/space sub-tokens (:K_M, :0, space) and UD-mismatch after any non-ASCII-alphanumeric delimiter must NEVER match.
    for (name, quant) in [
        ("model-Q4_K_M.gguf", "K_M"),
        ("model-Q5_K_M.gguf", "K_M"),
        ("q4_0.gguf", "0"),
        ("model-Q4_0.gguf", "0"),
        ("model-Q8_0.gguf", "0"),
        ("model Q4_K_M.gguf", "Q4_K_M"),
        ("\u{00e9}ud-Q4_K_M.gguf", "Q4_K_M"),
        ("model-UD-Q4_K_M.gguf", "Q4_K_M"),
        ("Qwen4_UD-Q4_K_M.gguf", "Q4_K_M"),
        ("Qwen4.UD-Q4_K_M.gguf", "Q4_K_M"),
        ("UD-Q4_K_M.gguf", "Q4_K_M"),
        ("Qwen4_UD-Q4_K_M.gguf", "UD-Q4_K_M"),
        ("Qwen4-35B-A3B-UD-Q4_K_M_XL.gguf", "UD-Q4_K_M"),
        ("UD-Q4_K_MX/part.gguf", "UD-Q4_K_M"),
        ("model-Q4_K_M.gguf", ""),
    ] {
        assert_eq!(
            exact_quant_match_rank(name, quant),
            None,
            "expected None for ({name}, {quant})"
        );
    }
}

#[test]
fn pick_and_select_for_quant_rank_and_fail_closed_on_ambiguity() {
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
        pick_gguf_shard_group_for_quant(&groups, Some("UD-Q4_K_M")).expect("ud"),
        Some(ud.clone())
    );
    assert_eq!(
        pick_gguf_shard_group_for_quant(&groups, Some("BF16")).expect("bf16"),
        Some(bf16)
    );
    assert_eq!(
        pick_gguf_shard_group_for_quant(&groups, Some("Q5_K_M")).expect("missing"),
        None
    );
    let ud_delim_groups = vec![
        ("qwen4_ud-q4_k_m".to_string(), vec!["u1.gguf".to_string()]),
        ("qwen4.ud-q4_k_m".to_string(), vec!["u2.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group_for_quant(&ud_delim_groups, Some("Q4_K_M")).expect("ud delim"),
        None
    );
    assert_eq!(
        pick_gguf_shard_group_for_quant(&groups, None).expect("default"),
        Some(ud)
    );

    // Unique best rank wins over lower ranks: rank 0 > rank 1 > rank 2.
    let rank_groups = vec![
        ("q4_k_m/part".to_string(), vec!["r2.gguf".to_string()]),
        ("z-q4_k_m".to_string(), vec!["r1.gguf".to_string()]),
        ("q4_k_m".to_string(), vec!["r0.gguf".to_string()]),
    ];
    assert_eq!(
        pick_gguf_shard_group_for_quant(&rank_groups, Some("q4_k_m")).expect("rank 0"),
        Some(vec!["r0.gguf".to_string()])
    );
    assert_eq!(
        pick_gguf_shard_group_for_quant(&rank_groups[..2], Some("q4_k_m")).expect("rank 1"),
        Some(vec!["r1.gguf".to_string()])
    );

    // Ambiguous same-rank candidates fail closed instead of silently picking by name.
    let ambig_groups = vec![
        ("b-q4_k_m".to_string(), vec!["b.gguf".to_string()]),
        ("a-q4_k_m".to_string(), vec!["a.gguf".to_string()]),
    ];
    let err = pick_gguf_shard_group_for_quant(&ambig_groups, Some("q4_k_m"))
        .expect_err("ambiguous shard quant must fail closed");
    assert!(
        matches!(err, CliError::ValidationFailed(ref m) if m.contains("Ambiguous quant 'q4_k_m'") && m.contains("a-q4_k_m, b-q4_k_m")),
        "got: {err}"
    );

    let files = ["q4_k_m/part.gguf", "z-q4_k_m.gguf", "q4_k_m.gguf"];
    assert_eq!(
        select_single_gguf_for_quant(&files, "q4_k_m").expect("rank 0"),
        Some("q4_k_m.gguf")
    );
    assert_eq!(
        select_single_gguf_for_quant(&files[..2], "q4_k_m").expect("rank 1"),
        Some("z-q4_k_m.gguf")
    );
    assert_eq!(
        select_single_gguf_for_quant(&files, "Q8_0").expect("missing"),
        None
    );
    let ambig_single = select_single_gguf_for_quant(&["b-Q4_K_M.gguf", "a-Q4_K_M.gguf"], "Q4_K_M")
        .expect_err("ambiguous single quant must fail closed");
    assert!(
        matches!(ambig_single, CliError::ValidationFailed(ref m) if m.contains("Ambiguous quant 'Q4_K_M'") && m.contains("a-Q4_K_M.gguf, b-Q4_K_M.gguf")),
        "got: {ambig_single}"
    );
}

#[test]
fn resolve_hf_model_and_filenames_enforce_quant_fail_closed_and_sharded_default() {
    // Direct resolve_hf_model calls reject invalid :quant BEFORE any network request
    // (kills replacing split_repo_quant(parts[1])? with (parts[1], None) or swallowing Err).
    for uri in ["hf://org/repo:", "hf://org/:Q4_K_M", "hf://org/repo:a:b"] {
        let err = resolve_hf_model(uri).expect_err(&format!("must reject {uri}"));
        assert!(
            matches!(err, CliError::ValidationFailed(ref m) if m.contains("Invalid quant specifier")),
            "for {uri} got: {err}"
        );
    }

    // Zero-GGUF repo with :quant fails closed instead of falling through to SafeTensors.
    let st_only = ["model.safetensors", "config.json"];
    let err = resolve_hf_filenames(&st_only, "org", "repo", Some("Q4_K_M"))
        .expect_err("zero-GGUF repo with :quant must fail closed");
    assert!(
        matches!(err, CliError::ValidationFailed(ref m) if m.contains("No GGUF matching quant 'Q4_K_M' found in org/repo")),
        "got: {err}"
    );
    match resolve_hf_filenames(&st_only, "org", "repo", None).expect("safetensors default") {
        ResolvedModel::SingleFile(u) => assert_eq!(u, "hf://org/repo/model.safetensors"),
        other => panic!("expected SingleFile, got {other:?}"),
    }

    let sharded = [
        "BF16-00001-of-00002.gguf",
        "BF16-00002-of-00002.gguf",
        "UD-Q4_K_M-00001-of-00002.gguf",
        "UD-Q4_K_M-00002-of-00002.gguf",
    ];
    assert_eq!(
        detect_gguf_shards_for_quant(&sharded, Some("BF16")).expect("sharded BF16"),
        Some(vec![
            "BF16-00001-of-00002.gguf".to_string(),
            "BF16-00002-of-00002.gguf".to_string(),
        ])
    );

    // quant == None on a sharded repo still returns Sharded via default ladder (guards #1893).
    match resolve_gguf_candidates(&sharded, "unsloth", "Qwen4-35B-A3B-GGUF", None)
        .expect("default sharded")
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
                vec![
                    "UD-Q4_K_M-00001-of-00002.gguf",
                    "UD-Q4_K_M-00002-of-00002.gguf",
                ]
            );
        }
        other => panic!("expected Sharded, got {other:?}"),
    }

    // Strict suffix :K_M on Q4_K_M/Q5_K_M repo fails closed instead of silently picking Q4_K_M.
    let singles = ["model-Q4_K_M.gguf", "model-Q5_K_M.gguf"];
    let km_err = resolve_gguf_candidates(&singles, "org", "repo", Some("K_M"))
        .expect_err(":K_M must fail closed");
    assert!(
        matches!(km_err, CliError::ValidationFailed(ref m) if m.contains("No GGUF matching quant 'K_M' found in org/repo")),
        "got: {km_err}"
    );
    match resolve_gguf_candidates(&singles, "org", "repo", Some("Q5_K_M")).expect("single Q5_K_M") {
        ResolvedModel::SingleFile(u) => assert_eq!(u, "hf://org/repo/model-Q5_K_M.gguf"),
        other => panic!("expected SingleFile, got {other:?}"),
    }
    match resolve_gguf_candidates(&singles, "org", "repo", None).expect("default single") {
        ResolvedModel::SingleFile(u) => assert_eq!(u, "hf://org/repo/model-Q4_K_M.gguf"),
        other => panic!("expected SingleFile, got {other:?}"),
    }
}
