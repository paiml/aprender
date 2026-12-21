use super::{exact_quant_match_rank, split_repo_quant, unique_best_match};
use crate::commands::pull::{
    resolve_gguf_candidates, resolve_hf_filenames, resolve_hf_model, resolve_hf_model_with_fetch,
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

    // Strict suffix: underscore/space sub-tokens, Kelvin sign, empty quant, and UD-mismatch must NEVER match.
    for (name, quant) in [
        ("model-Q4_K_M.gguf", "K_M"),
        ("model-Q5_K_M.gguf", "K_M"),
        ("q4_0.gguf", "0"),
        ("model-Q4_0.gguf", "0"),
        ("model-Q8_0.gguf", "0"),
        ("model Q4_K_M.gguf", "Q4_K_M"),
        ("model-Q4_\u{212A}_M.gguf", "Q4_K_M"),
        ("\u{00e9}ud-Q4_K_M.gguf", "Q4_K_M"),
        ("model-UD-Q4_K_M.gguf", "Q4_K_M"),
        ("Qwen4_UD-Q4_K_M.gguf", "Q4_K_M"),
        ("Qwen4.UD-Q4_K_M.gguf", "Q4_K_M"),
        ("UD-Q4_K_M.gguf", "Q4_K_M"),
        ("Qwen4_UD-Q4_K_M.gguf", "UD-Q4_K_M"),
        ("Qwen4-35B-A3B-UD-Q4_K_M_XL.gguf", "UD-Q4_K_M"),
        ("UD-Q4_K_MX/part.gguf", "UD-Q4_K_M"),
        ("model-Q4_K_M.gguf", ""),
        (".gguf", ""),
    ] {
        assert_eq!(
            exact_quant_match_rank(name, quant),
            None,
            "expected None for ({name}, {quant})"
        );
    }
}

#[test]
fn unique_best_match_ranks_and_fails_closed_on_ambiguity() {
    assert_eq!(
        unique_best_match::<u8>(vec![], "q4_k_m").expect("empty"),
        None
    );
    assert_eq!(
        unique_best_match(
            vec![
                (2, "q4_k_m/part", "r2"),
                (1, "z-q4_k_m", "r1"),
                (0, "q4_k_m", "r0")
            ],
            "q4_k_m"
        )
        .expect("rank 0 wins"),
        Some("r0")
    );
    assert_eq!(
        unique_best_match(
            vec![(2, "q4_k_m/part", "r2"), (1, "z-q4_k_m", "r1")],
            "q4_k_m"
        )
        .expect("rank 1 wins"),
        Some("r1")
    );
    let err = unique_best_match(vec![(1, "b-q4_k_m", "b"), (1, "a-q4_k_m", "a")], "q4_k_m")
        .expect_err("same-rank tie must fail closed");
    assert!(
        matches!(err, CliError::ValidationFailed(ref m) if m.contains("Ambiguous quant 'q4_k_m'") && m.contains("a-q4_k_m, b-q4_k_m")),
        "got: {err}"
    );
}

#[test]
fn resolve_gguf_candidates_handles_cross_kind_rank_ambiguity_and_ud_shards() {
    // Same-rank cross-kind tie (shard rank 1 vs single rank 1) fails closed.
    let cross_tie = [
        "model-Q4_K_M.gguf",
        "model2-Q4_K_M-00001-of-00002.gguf",
        "model2-Q4_K_M-00002-of-00002.gguf",
    ];
    let err = resolve_gguf_candidates(&cross_tie, "org", "repo", Some("Q4_K_M"))
        .expect_err("cross-kind same-rank tie must fail closed");
    assert!(
        matches!(err, CliError::ValidationFailed(ref m) if m.contains("Ambiguous quant 'Q4_K_M'")),
        "got: {err}"
    );

    // Rank 0 single beats rank 1 shard across kinds.
    let single_wins = [
        "Q4_K_M.gguf",
        "model2-Q4_K_M-00001-of-00002.gguf",
        "model2-Q4_K_M-00002-of-00002.gguf",
    ];
    match resolve_gguf_candidates(&single_wins, "org", "repo", Some("Q4_K_M"))
        .expect("rank 0 single")
    {
        ResolvedModel::SingleFile(u) => assert_eq!(u, "hf://org/repo/Q4_K_M.gguf"),
        other => panic!("expected SingleFile, got {other:?}"),
    }

    // Rank 0 shard beats rank 1 single across kinds.
    let shard_wins = [
        "model-Q4_K_M.gguf",
        "Q4_K_M-00001-of-00002.gguf",
        "Q4_K_M-00002-of-00002.gguf",
    ];
    match resolve_gguf_candidates(&shard_wins, "org", "repo", Some("Q4_K_M")).expect("rank 0 shard")
    {
        ResolvedModel::Sharded { shard_files, .. } => {
            assert_eq!(
                shard_files,
                vec!["Q4_K_M-00001-of-00002.gguf", "Q4_K_M-00002-of-00002.gguf"]
            );
        }
        other => panic!("expected Sharded, got {other:?}"),
    }

    // UD-delimited shard prefixes reject plain :Q4_K_M.
    let ud_shards = [
        "Qwen4_UD-Q4_K_M-00001-of-00002.gguf",
        "Qwen4_UD-Q4_K_M-00002-of-00002.gguf",
        "Qwen4.UD-Q4_K_M-00001-of-00002.gguf",
        "Qwen4.UD-Q4_K_M-00002-of-00002.gguf",
    ];
    let ud_err = resolve_gguf_candidates(&ud_shards, "org", "repo", Some("Q4_K_M"))
        .expect_err("UD-delimited shard prefixes must not match plain :Q4_K_M");
    assert!(
        matches!(ud_err, CliError::ValidationFailed(ref m) if m.contains("No GGUF matching quant 'Q4_K_M'")),
        "got: {ud_err}"
    );

    // Incomplete shard part is never selected as a SingleFile.
    let incomplete = ["model-Q4_K_M-00001-of-00002.gguf"];
    let inc_err = resolve_gguf_candidates(&incomplete, "org", "repo", Some("Q4_K_M"))
        .expect_err("incomplete shard must fail closed");
    assert!(
        matches!(inc_err, CliError::ValidationFailed(ref m) if m.contains("No GGUF matching quant 'Q4_K_M'")),
        "got: {inc_err}"
    );
}

#[test]
fn resolve_hf_model_and_filenames_enforce_quant_fail_closed_and_sharded_default() {
    // Direct resolve_hf_model calls reject invalid :quant BEFORE any network request.
    for uri in ["hf://org/repo:", "hf://org/:Q4_K_M", "hf://org/repo:a:b"] {
        let err = resolve_hf_model(uri).expect_err(&format!("must reject {uri}"));
        assert!(
            matches!(err, CliError::ValidationFailed(ref m) if m.contains("Invalid quant specifier")),
            "for {uri} got: {err}"
        );
    }

    // End-to-end resolve_hf_model_with_fetch pins exact api_url (repo without :quant)
    // AND quant passthrough to resolve_hf_filenames (kills api_url=parts[1] and quant=None mutants).
    let sharded_json = serde_json::json!({"siblings":[
        {"rfilename":"BF16-00001-of-00002.gguf"},
        {"rfilename":"BF16-00002-of-00002.gguf"},
        {"rfilename":"UD-Q4_K_M-00001-of-00002.gguf"},
        {"rfilename":"UD-Q4_K_M-00002-of-00002.gguf"}
    ]});
    let mut seen_url = String::new();
    match resolve_hf_model_with_fetch("hf://unsloth/Qwen4-35B-A3B-GGUF:BF16", |url| {
        seen_url = url;
        Ok(sharded_json)
    })
    .expect("resolve BF16 via fetch")
    {
        ResolvedModel::Sharded {
            org,
            repo,
            shard_files,
        } => {
            assert_eq!(
                seen_url,
                "https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF"
            );
            assert_eq!(org, "unsloth");
            assert_eq!(repo, "Qwen4-35B-A3B-GGUF");
            assert_eq!(
                shard_files,
                vec!["BF16-00001-of-00002.gguf", "BF16-00002-of-00002.gguf"]
            );
        }
        other => panic!("expected Sharded, got {other:?}"),
    }

    // Missing siblings array fails closed with "No files found in repository".
    let missing_err =
        resolve_hf_model_with_fetch("hf://org/repo:Q4_K_M", |_| Ok(serde_json::json!({})))
            .expect_err("missing siblings must fail");
    assert!(
        matches!(missing_err, CliError::ValidationFailed(ref m) if m.contains("No files found in repository")),
        "got: {missing_err}"
    );

    // Zero-GGUF repo with :quant fails closed instead of falling through to SafeTensors.
    let st_json = serde_json::json!({"siblings":[
        {"rfilename":"model.safetensors"},
        {"rfilename":"config.json"}
    ]});
    let err = resolve_hf_model_with_fetch("hf://org/repo:Q4_K_M", |url| {
        assert_eq!(url, "https://huggingface.co/api/models/org/repo");
        Ok(st_json)
    })
    .expect_err("zero-GGUF repo with :quant must fail closed");
    assert!(
        matches!(err, CliError::ValidationFailed(ref m) if m.contains("No GGUF matching quant 'Q4_K_M' found in org/repo")),
        "got: {err}"
    );
    match resolve_hf_filenames(&["model.safetensors", "config.json"], "org", "repo", None)
        .expect("safetensors default")
    {
        ResolvedModel::SingleFile(u) => assert_eq!(u, "hf://org/repo/model.safetensors"),
        other => panic!("expected SingleFile, got {other:?}"),
    }

    let sharded = [
        "BF16-00001-of-00002.gguf",
        "BF16-00002-of-00002.gguf",
        "UD-Q4_K_M-00001-of-00002.gguf",
        "UD-Q4_K_M-00002-of-00002.gguf",
    ];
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
