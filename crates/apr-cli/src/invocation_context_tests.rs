use super::*;
use std::fs;
use std::time::Instant;

fn minimal_gguf_bytes(arch: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    let key = b"general.architecture";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
    buf.extend_from_slice(arch.as_bytes());
    buf
}

fn make_params(
    model: &str,
    backend: Option<&str>,
    gpu_layers: Option<&str>,
    offline: bool,
) -> CommonModelParams {
    CommonModelParams {
        model: ModelRef::from(model.to_string()),
        gpu_layers: gpu_layers.map(String::from),
        backend: backend.map(String::from),
        ctx_size: None,
        mtp: None,
        endpoint: None,
        offline,
    }
}

#[test]
fn f_cross_verb_specifier_parity_hf_and_alias_and_errors() {
    let hf = resolve_model_spec("hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M@abc1234", false)
        .expect("valid hf uri");
    assert_eq!(
        hf,
        ResolvedModelSpec::HfUri(
            "unsloth/Qwen4-35B-A3B-GGUF".into(),
            Some("UD-Q4_K_M".into()),
            Some("abc1234".into()),
        )
    );

    let alias = resolve_model_spec("  qwen4:35b-a3b  ", false).expect("valid alias");
    assert_eq!(
        alias,
        ResolvedModelSpec::HfUri(
            "unsloth/Qwen4-35B-A3B-GGUF".into(),
            Some("UD-Q4_K_M".into()),
            None,
        )
    );

    let err = resolve_model_spec("qwen4:35b-a3b", true).unwrap_err();
    assert_eq!(err.exit_code_value(), 10);
    assert!(err.to_string().contains("offline"));

    // Pin :78 is_empty guard -> InvalidInput (exit 4), NOT FileNotFound (exit 3)
    for empty in ["", "   "] {
        let e = resolve_model_spec(empty, false).unwrap_err();
        assert_eq!(e.exit_code_value(), 4, "empty spec must be InvalidInput");
        assert!(e.to_string().contains("empty"), "got: {e}");
    }

    assert_eq!(
        resolve_model_spec("hf://noslash", false)
            .unwrap_err()
            .exit_code_value(),
        4
    );
    assert_eq!(
        resolve_model_spec("hf:///leading", false)
            .unwrap_err()
            .exit_code_value(),
        4
    );
    assert_eq!(
        resolve_model_spec("hf://trailing/", false)
            .unwrap_err()
            .exit_code_value(),
        4
    );
    assert_eq!(
        resolve_model_spec("hf://org/repo:", false)
            .unwrap_err()
            .exit_code_value(),
        4
    );
    assert_eq!(
        resolve_model_spec("hf://org/repo:Q4@", false)
            .unwrap_err()
            .exit_code_value(),
        4
    );
    assert_eq!(
        resolve_model_spec("/nonexistent/does-not-exist.gguf", false)
            .unwrap_err()
            .exit_code_value(),
        3
    );
}

#[test]
fn hf_uri_repo_name_does_not_false_trigger_embedding_kind_refusal() {
    // Regression for R1 finding: hf://org/bge-chat-GGUF:Q4_K_M must NOT be refused on Causal
    let p = make_params("hf://org/bge-chat-GGUF:Q4_K_M", None, None, false);
    let (ctx, _tok) = InvocationContext::open(&p, VerbModelKind::Causal)
        .expect("remote hf:// repo containing 'bge' must not fail Causal before header fetch");
    assert_eq!(ctx.architecture, "remote");
    assert_eq!(ctx.model_kind, DetectedModelKind::Causal);

    // Remote hf:// on Embedding and Rerank verbs both report Embedding prior to header fetch
    let p_emb = make_params("hf://org/bge-m3-GGUF:Q4_K_M", None, None, false);
    let (ctx_emb, _tok2) = InvocationContext::open(&p_emb, VerbModelKind::Embedding)
        .expect("remote hf:// on Embedding ok");
    assert_eq!(ctx_emb.model_kind, DetectedModelKind::Embedding);

    let p_rerank = make_params("hf://org/bge-reranker-GGUF:Q4_K_M", None, None, false);
    let (ctx_rerank, _tok3) = InvocationContext::open(&p_rerank, VerbModelKind::Rerank)
        .expect("remote hf:// on Rerank ok");
    assert_eq!(ctx_rerank.model_kind, DetectedModelKind::Embedding);

    // Pin :147 fail-closed exit 14 on zero-VRAM GPU budget even for remote HfUri (bytes == 0)
    let p_hf_gpu = make_params(
        "hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        Some("cuda"),
        None,
        false,
    );
    let zero_gpu = MemoryBudget("cuda", 0, false);
    let hf_err = InvocationContext::open_with_budget(&p_hf_gpu, VerbModelKind::Causal, zero_gpu)
        .unwrap_err();
    assert_eq!(hf_err.exit_code_value(), 14);
}

#[test]
fn f_unified_dispatch_exhaustive_missing_shard_and_non_split_edge_cases() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shard1 = dir.path().join("qwen4exp-00001-of-00002.gguf");
    fs::write(&shard1, minimal_gguf_bytes("qwen4exp")).expect("write shard1");

    let err = resolve_model_spec(shard1.to_str().unwrap(), false).unwrap_err();
    assert_eq!(err.exit_code_value(), 3);
    assert!(
        err.to_string().contains("00002-of-00002.gguf"),
        "got: {err}"
    );

    let shard2 = dir.path().join("qwen4exp-00002-of-00002.gguf");
    fs::write(&shard2, vec![0u8; 2 * 1024 * 1024]).expect("write shard2");
    let resolved = resolve_model_spec(shard1.to_str().unwrap(), false).expect("both shards");
    match resolved {
        ResolvedModelSpec::Local(_, shards) => assert_eq!(shards.len(), 2),
        other => panic!("expected Local, got {other:?}"),
    }

    // Pin multi-shard byte sum: shard1 (~60 B) + shard2 (2 MiB) = 2 MiB total required
    let split_gpu = make_params(shard1.to_str().unwrap(), Some("cuda"), None, false);
    let (split_ctx, _ts) = InvocationContext::open_with_budget(
        &split_gpu,
        VerbModelKind::Causal,
        MemoryBudget("cuda", 4 * 1024 * 1024, false),
    )
    .expect("4 MiB budget fits 2 MiB split shards");
    assert!(
        split_ctx.banner.contains("req_mib=2 "),
        "multi-shard sum must include shard2 (2 MiB), got: {}",
        split_ctx.banner
    );
    let tight_err = InvocationContext::open_with_budget(
        &split_gpu,
        VerbModelKind::Causal,
        MemoryBudget("cuda", 2 * 1024 * 1024, false),
    )
    .unwrap_err();
    assert_eq!(tight_err.exit_code_value(), 14);

    // Pin :105-110 early returns and :109 idx==0 / tot==0 / len!=5 guards
    for non_split in [
        "weights.bin",
        "plain.gguf",
        "00001-of-00002.gguf",
        "m-00000-of-00002.gguf",
        "m-00001-of-00000.gguf",
        "m-0001-of-00002.gguf",
        "m-00001-of-0002.gguf",
        "m-abcde-of-00002.gguf",
        "m-00001-of-abcde.gguf",
    ] {
        let p = dir.path().join(non_split);
        let shards = discover_split_shards(&p).expect(non_split);
        assert_eq!(
            shards,
            vec![p],
            "expected single-file passthrough for {non_split}"
        );
    }
}

#[test]
fn check_model_kind_pins_all_embedding_keywords_case_and_inspect() {
    // Pin :129 each of bert/embed/jina/bge + lowercase normalization
    for emb_arch in ["BERT", "JINA-v2", "BGE-large", "text-EMBED-3"] {
        assert_eq!(
            check_model_kind(emb_arch, VerbModelKind::Embedding).expect(emb_arch),
            DetectedModelKind::Embedding
        );
        assert_eq!(
            check_model_kind(emb_arch, VerbModelKind::Rerank).expect(emb_arch),
            DetectedModelKind::Embedding
        );
        assert!(check_model_kind(emb_arch, VerbModelKind::Causal).is_err());
        // Pin :132 (Inspect, Embedding) arm
        assert_eq!(
            check_model_kind(emb_arch, VerbModelKind::Inspect).expect(emb_arch),
            DetectedModelKind::Embedding
        );
    }

    // Pin (Inspect, Causal) arm
    assert_eq!(
        check_model_kind("qwen4exp", VerbModelKind::Inspect).expect("inspect causal"),
        DetectedModelKind::Causal
    );
}

#[test]
fn f_unified_dispatch_exhaustive_exit_14_banner_and_error_arg_order() {
    let mib = 1024u64 * 1024;
    let budget = MemoryBudget("cuda", 200 * mib, false);

    // Pin :145-146 shift width (>> 20) and exact banner formatting
    let (u, pct, banner) = compute_placement("qwen4exp", 100 * mib, budget, true).expect("fits");
    assert_eq!(u, 170 * mib);
    assert_eq!(pct, 15);
    assert_eq!(
        banner,
        "[apr] backend=cuda arch=qwen4exp req_mib=100 usable_mib=170 res=15%"
    );

    // Pin :150 error arg order: req_mib > usable_mib (not swapped!)
    let err = compute_placement("qwen4exp", 180 * mib, budget, true).unwrap_err();
    assert_eq!(err.exit_code_value(), 14);
    assert!(
        err.to_string().contains("180 MiB > 170 MiB (15% reserve)"),
        "error args swapped or malformed: {err}"
    );

    // Exact boundary + UMA 25% reserve
    let two_gib = 2u64 * 1024 * mib;
    let discrete = MemoryBudget("cuda", two_gib, false);
    let usable_discrete = two_gib * 85 / 100;
    assert!(compute_placement("qwen4exp", usable_discrete, discrete, true).is_ok());
    assert_eq!(
        compute_placement("qwen4exp", usable_discrete + 1, discrete, true)
            .unwrap_err()
            .exit_code_value(),
        14
    );

    let uma = MemoryBudget("cuda", two_gib, true);
    let usable_uma = two_gib * 75 / 100;
    assert!(compute_placement("qwen4exp", usable_uma, uma, true).is_ok());
    let uma_err = compute_placement("qwen4exp", usable_uma + 1, uma, true).unwrap_err();
    assert_eq!(uma_err.exit_code_value(), 14);
    assert!(uma_err.to_string().contains("25% reserve"));

    assert!(compute_placement("qwen4exp", usable_discrete + 1, discrete, false).is_ok());
}

#[test]
fn open_with_budget_pins_unknown_fallback_gpu_layers_max_budget_and_seal() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Pin :165 "unknown" architecture fallback for non-GGUF local file
    let raw_file = dir.path().join("raw.bin");
    fs::write(&raw_file, b"not-a-gguf-header").expect("write raw");
    let raw_params = make_params(raw_file.to_str().unwrap(), None, None, false);
    let (raw_ctx, _tok) = InvocationContext::open(&raw_params, VerbModelKind::Causal).expect("ok");
    assert_eq!(raw_ctx.architecture, "unknown");

    // Pin :189 u64::MAX budget + :186 ctx.banner with LITERAL usable_mib (u128 math, no saturation)
    let cuda_raw = make_params(raw_file.to_str().unwrap(), Some("cuda"), None, false);
    let (cuda_ctx, _tok_c) = InvocationContext::open(&cuda_raw, VerbModelKind::Causal)
        .expect("open() default u64::MAX budget must admit non-empty local file");
    assert_eq!(
        cuda_ctx.banner,
        "[apr] backend=cpu arch=unknown req_mib=0 usable_mib=14953358137753 res=15%"
    );

    // Pin mid-range 8 GiB budget with LITERAL usable_mib (8192 * 85 / 100 = 6963 MiB)
    let eight_gib = MemoryBudget("cuda", 8 * 1024 * 1024 * 1024, false);
    let (mid_ctx, _tok_m) =
        InvocationContext::open_with_budget(&cuda_raw, VerbModelKind::Causal, eight_gib)
            .expect("8 GiB budget ok");
    assert_eq!(
        mid_ctx.banner,
        "[apr] backend=cuda arch=unknown req_mib=0 usable_mib=6963 res=15%"
    );

    // Pin :170 check_model_kind(&a, v)? on Local success paths (both Causal and Embedding)
    let model = dir.path().join("qwen4exp.gguf");
    fs::write(&model, minimal_gguf_bytes("qwen4exp")).expect("write gguf");
    let emb_model = dir.path().join("nomic-bert.gguf");
    fs::write(&emb_model, minimal_gguf_bytes("nomic-bert")).expect("write emb gguf");

    let (c_ctx, _tc) = InvocationContext::open(
        &make_params(model.to_str().unwrap(), None, None, false),
        VerbModelKind::Causal,
    )
    .expect("local causal ok");
    assert_eq!(c_ctx.model_kind, DetectedModelKind::Causal);

    let (e_ctx, _te) = InvocationContext::open(
        &make_params(emb_model.to_str().unwrap(), None, None, false),
        VerbModelKind::Embedding,
    )
    .expect("local embedding ok");
    assert_eq!(e_ctx.model_kind, DetectedModelKind::Embedding);
    assert!(e_ctx
        .banner
        .starts_with("[apr] backend=cpu arch=nomic-bert "));

    // Pin :176 gpu_layers: "0" is NOT explicit GPU, "all"/"4" IS explicit GPU, backend="cpu" is NOT
    let zero_budget = MemoryBudget("cuda", 0, false);

    let p_ngl0 = make_params(model.to_str().unwrap(), None, Some("0"), false);
    assert!(
        InvocationContext::open_with_budget(&p_ngl0, VerbModelKind::Causal, zero_budget).is_ok()
    );

    let p_cpu = make_params(model.to_str().unwrap(), Some("cpu"), None, false);
    assert!(
        InvocationContext::open_with_budget(&p_cpu, VerbModelKind::Causal, zero_budget).is_ok()
    );

    for ngl in ["all", "4"] {
        let p_ngl = make_params(model.to_str().unwrap(), None, Some(ngl), false);
        let e = InvocationContext::open_with_budget(&p_ngl, VerbModelKind::Causal, zero_budget)
            .unwrap_err();
        assert_eq!(
            e.exit_code_value(),
            14,
            "gpu_layers={ngl} must enforce VRAM budget"
        );
    }

    // Pin <100ms refusal on Embedding/Rerank
    let params = make_params(model.to_str().unwrap(), None, None, false);
    let t0 = Instant::now();
    assert!(InvocationContext::open(&params, VerbModelKind::Embedding)
        .unwrap_err()
        .to_string()
        .contains("NOT_SUPPORTED"));
    assert!(t0.elapsed().as_millis() < 100);

    // Pin :32 InvocationToken seal (private tuple field AND only #[derive(Debug)], no Default/Clone)
    let src = include_str!("invocation_context.rs");
    assert!(
        src.contains("#[derive(Debug)]\npub struct InvocationToken(());"),
        "InvocationToken must only derive Debug and keep private unit field"
    );
    assert!(!src.contains("pub struct InvocationToken(pub"));
}
