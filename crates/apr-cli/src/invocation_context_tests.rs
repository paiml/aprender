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

    assert!(resolve_model_spec("", false).is_err());
    assert!(resolve_model_spec("hf://noslash", false).is_err());
    assert!(resolve_model_spec("hf:///leading", false).is_err());
    assert!(resolve_model_spec("hf://trailing/", false).is_err());
    assert!(resolve_model_spec("hf://org/repo:", false).is_err());
    assert!(resolve_model_spec("hf://org/repo:Q4@", false).is_err());
    assert_eq!(
        resolve_model_spec("/nonexistent/does-not-exist.gguf", false)
            .unwrap_err()
            .exit_code_value(),
        3
    );
}

#[test]
fn f_unified_dispatch_exhaustive_missing_shard_names_shard_2() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shard1 = dir.path().join("qwen4exp-00001-of-00002.gguf");
    fs::write(&shard1, minimal_gguf_bytes("qwen4exp")).expect("write shard1");

    let err = resolve_model_spec(shard1.to_str().unwrap(), false).unwrap_err();
    assert_eq!(err.exit_code_value(), 3);
    assert!(
        err.to_string().contains("00002-of-00002.gguf"),
        "expected missing shard name, got: {err}"
    );

    let shard2 = dir.path().join("qwen4exp-00002-of-00002.gguf");
    fs::write(&shard2, b"shard2").expect("write shard2");
    let resolved = resolve_model_spec(shard1.to_str().unwrap(), false).expect("both shards");
    match resolved {
        ResolvedModelSpec::Local(_, shards) => assert_eq!(shards.len(), 2),
        other => panic!("expected Local, got {other:?}"),
    }
}

#[test]
fn f_unified_dispatch_exhaustive_exit_14_on_2gib_vram_and_uma_reserves() {
    let two_gib = 2u64 * 1024 * 1024 * 1024;
    let discrete = MemoryBudget("cuda", two_gib, false);
    let usable_discrete = two_gib * 85 / 100;

    let (u, pct, banner) =
        compute_placement("qwen4exp", usable_discrete, discrete, true).expect("exact fit");
    assert_eq!(u, usable_discrete);
    assert_eq!(pct, 15);
    assert!(banner.starts_with("[apr] backend=cuda arch=qwen4exp"));

    let err = compute_placement("qwen4exp", usable_discrete + 1, discrete, true).unwrap_err();
    assert_eq!(err.exit_code_value(), 14);
    assert!(err.to_string().contains("15% reserve"));

    let uma = MemoryBudget("cuda", two_gib, true);
    let usable_uma = two_gib * 75 / 100;
    assert!(compute_placement("qwen4exp", usable_uma, uma, true).is_ok());
    let uma_err = compute_placement("qwen4exp", usable_uma + 1, uma, true).unwrap_err();
    assert_eq!(uma_err.exit_code_value(), 14);
    assert!(uma_err.to_string().contains("25% reserve"));

    assert!(compute_placement("qwen4exp", usable_discrete + 1, discrete, false).is_ok());
}

#[test]
fn open_with_budget_enforces_model_kind_under_100ms_and_mints_token() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("qwen4exp.gguf");
    fs::write(&model, minimal_gguf_bytes("qwen4exp")).expect("write gguf");

    let params = make_params(model.to_str().unwrap(), None, None, false);
    let t0 = Instant::now();
    let embed_err = InvocationContext::open(&params, VerbModelKind::Embedding).unwrap_err();
    assert!(t0.elapsed().as_millis() < 100, "refusal must be <100ms");
    assert!(embed_err.to_string().contains("NOT_SUPPORTED"));

    let rerank_err = InvocationContext::open(&params, VerbModelKind::Rerank).unwrap_err();
    assert!(rerank_err.to_string().contains("NOT_SUPPORTED"));

    let (ctx, _token) = InvocationContext::open(&params, VerbModelKind::Causal).expect("causal ok");
    assert_eq!(ctx.architecture, "qwen4exp");
    assert_eq!(ctx.model_kind, DetectedModelKind::Causal);
    assert!(InvocationContext::open(&params, VerbModelKind::Inspect).is_ok());

    // GPU budget exhaustion via open_with_budget -> exit 14
    let gpu_params = make_params(model.to_str().unwrap(), Some("cuda"), None, false);
    let tiny = MemoryBudget("cuda", 0, false);
    let err =
        InvocationContext::open_with_budget(&gpu_params, VerbModelKind::Causal, tiny).unwrap_err();
    assert_eq!(err.exit_code_value(), 14);

    // Embedding model refused on Causal, accepted on Embedding & Rerank
    let emb = dir.path().join("nomic-bert.gguf");
    fs::write(&emb, minimal_gguf_bytes("nomic-bert")).expect("write bert");
    let emb_params = make_params(emb.to_str().unwrap(), None, None, false);
    assert!(InvocationContext::open(&emb_params, VerbModelKind::Causal)
        .unwrap_err()
        .to_string()
        .contains("NOT_SUPPORTED"));
    assert!(InvocationContext::open(&emb_params, VerbModelKind::Embedding).is_ok());
    assert!(InvocationContext::open(&emb_params, VerbModelKind::Rerank).is_ok());
}
