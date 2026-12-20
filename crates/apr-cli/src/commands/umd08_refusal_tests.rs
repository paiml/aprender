//! UMD-08 fail-closed `<100ms` refusal tests (`F-UMD-005`).
#[cfg(feature = "training")]
use std::path::Path;
#[cfg(feature = "inference")]
use std::time::Instant;

#[cfg(feature = "training")]
use super::tune::{self, TuneMethod};

fn minimal_gguf(arch: &str, causal: Option<bool>) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    let kv_count: u64 = if causal.is_some() { 2 } else { 1 };
    buf.extend_from_slice(&kv_count.to_le_bytes());
    let key = b"general.architecture";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
    buf.extend_from_slice(arch.as_bytes());
    if let Some(c) = causal {
        let ckey = format!("{arch}.attention.causal");
        buf.extend_from_slice(&(ckey.len() as u64).to_le_bytes());
        buf.extend_from_slice(ckey.as_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(c));
    }
    buf
}

#[cfg(feature = "training")]
#[test]
fn umd08_tune_refuses_unimplemented_flags_fail_closed() {
    let err_freeze = tune::run(
        None,
        TuneMethod::Auto,
        None,
        24.0,
        true,
        Some("7B"),
        true,
        None,
        true,
    )
    .unwrap_err();
    assert_eq!(err_freeze.exit_code_value(), 12);
    assert_eq!(
        err_freeze.to_string(),
        "Not implemented: --freeze-base is not yet implemented in `apr tune` (planner-only)."
    );

    let err_train = tune::run(
        None,
        TuneMethod::Auto,
        None,
        24.0,
        true,
        Some("7B"),
        false,
        Some(Path::new("train.jsonl")),
        true,
    )
    .unwrap_err();
    assert_eq!(err_train.exit_code_value(), 12);
    assert_eq!(
        err_train.to_string(),
        "Not implemented: --train-data is not yet implemented in `apr tune` (planner-only). Use `apr finetune`."
    );

    // X2: guard order — when BOTH freeze_base=true and train_data=Some, --freeze-base fires first.
    let err_both = tune::run(
        None,
        TuneMethod::Auto,
        None,
        24.0,
        true,
        Some("7B"),
        true,
        Some(Path::new("train.jsonl")),
        true,
    )
    .unwrap_err();
    assert_eq!(err_both.exit_code_value(), 12);
    assert_eq!(
        err_both.to_string(),
        "Not implemented: --freeze-base is not yet implemented in `apr tune` (planner-only)."
    );
}

#[cfg(feature = "inference")]
fn empty_embed_flags() -> super::embed_gguf::EmbedFlags<'static> {
    super::embed_gguf::EmbedFlags {
        texts: &[],
        text_file: None,
        vocab: None,
        pool: "mean",
        normalize: true,
        task: None,
        title: None,
        dim: None,
        sizes: super::embed_gguf::BertSizes::default(),
        json: false,
    }
}

#[cfg(feature = "inference")]
#[test]
fn umd08_embed_and_rerank_refuse_causal_qwen4exp_under_100ms() {
    let dir = tempfile::tempdir().expect("tempdir");
    let causal_path = dir.path().join("qwen4exp.gguf");
    std::fs::write(&causal_path, minimal_gguf("qwen4exp", None)).expect("write gguf");

    // 1. rerank refuses causal GGUF <100ms with exact full string (B1).
    let t0 = Instant::now();
    let rerank_err = super::model_kind_gate::refuse_gguf_path(&causal_path, "rerank").unwrap_err();
    assert!(t0.elapsed().as_millis() < 100, "rerank refusal > 100ms");
    assert_eq!(
        rerank_err.to_string(),
        "Model load failed: NOT_SUPPORTED: 'qwen4exp' is a generative model \
         (ModelKind::Generative): `apr rerank` takes a BERT cross-encoder APR file, not GGUF. \
         Use `apr run`."
    );

    // 2. embed pre-mmap header gate fires BEFORE collect_texts (empty texts would be ValidationFailed).
    let flags_empty = empty_embed_flags();
    let t1 = Instant::now();
    let embed_err = super::embed_gguf::run(&causal_path, &flags_empty).unwrap_err();
    assert!(t1.elapsed().as_millis() < 100, "embed refusal > 100ms");
    assert_eq!(embed_err.exit_code_value(), 6, "got: {embed_err}");
    let embed_msg = embed_err.to_string();
    assert!(
        embed_msg.contains(
            "NOT_SUPPORTED: 'qwen4exp' is a generative model (ModelKind::Generative): `apr embed` \
             reads an embedding model. Use `apr run`."
        ),
        "got: {embed_msg}"
    );

    // 3. Unparseable GGUF header fails closed on BOTH embed_gguf::run and refuse_gguf_path (S1 + S2).
    let corrupt_path = dir.path().join("corrupt.gguf");
    std::fs::write(&corrupt_path, b"GGUF\x03\x00\x00\x00truncated").expect("write corrupt");
    let raw_hdr_err = super::model_header::gguf_model_header(&corrupt_path).unwrap_err();
    let err_embed_corrupt = super::embed_gguf::run(&corrupt_path, &flags_empty).unwrap_err();
    assert!(
        matches!(
            err_embed_corrupt,
            crate::error::CliError::ModelLoadFailed(_)
        ),
        "got: {err_embed_corrupt}"
    );
    assert_eq!(
        err_embed_corrupt.exit_code_value(),
        6,
        "got: {err_embed_corrupt}"
    );
    assert_eq!(
        err_embed_corrupt.to_string(),
        format!(
            "Model load failed: {}: {raw_hdr_err}",
            corrupt_path.display()
        ),
    );
    let err_rerank_corrupt =
        super::model_kind_gate::refuse_gguf_path(&corrupt_path, "rerank").unwrap_err();
    assert_eq!(
        err_rerank_corrupt.exit_code_value(),
        6,
        "got: {err_rerank_corrupt}"
    );
    assert_eq!(
        err_rerank_corrupt.to_string(),
        format!(
            "Model load failed: NOT_SUPPORTED: {}: {raw_hdr_err}",
            corrupt_path.display()
        ),
    );

    // 4. Non-GGUF magic returns Ok(()), while missing path & directory fail closed.
    let apr_path = dir.path().join("cross.apr");
    std::fs::write(&apr_path, b"APR2cross").expect("write apr");
    assert!(super::model_kind_gate::refuse_gguf_path(&apr_path, "rerank").is_ok());

    let missing_path = dir.path().join("does-not-exist.gguf");
    let raw_missing_err = std::fs::File::open(&missing_path).unwrap_err();
    let missing_err =
        super::model_kind_gate::refuse_gguf_path(&missing_path, "rerank").unwrap_err();
    assert_eq!(missing_err.exit_code_value(), 6, "got: {missing_err}");
    assert_eq!(
        missing_err.to_string(),
        format!(
            "Model load failed: NOT_SUPPORTED: {}: {raw_missing_err}",
            missing_path.display()
        ),
    );

    let dir_gguf = dir.path().join("fake-dir.gguf");
    std::fs::create_dir(&dir_gguf).expect("mkdir fake-dir.gguf");
    let dir_err = super::model_kind_gate::refuse_gguf_path(&dir_gguf, "rerank").unwrap_err();
    assert_eq!(dir_err.exit_code_value(), 6, "got: {dir_err}");
    assert!(
        dir_err.to_string().contains("NOT_SUPPORTED"),
        "got: {dir_err}"
    );

    // Zero-byte .gguf, non-GGUF magic .gguf, 3-byte b"GGU" .gguf (S3 full-string pins)
    for (fname, bytes) in [
        ("q.gguf", &b""[..]),
        ("bad.gguf", &b"ABCDxxxx"[..]),
        ("short.gguf", &b"GGU"[..]),
    ] {
        let p = dir.path().join(fname);
        std::fs::write(&p, bytes).expect("write bad gguf");
        let e = super::model_kind_gate::refuse_gguf_path(&p, "rerank").unwrap_err();
        assert_eq!(e.exit_code_value(), 6, "fname={fname} got: {e}");
        assert_eq!(
            e.to_string(),
            format!(
                "Model load failed: NOT_SUPPORTED: {}: invalid or empty GGUF header",
                p.display()
            ),
        );
    }

    let extless_dir = dir.path().join("fake-dir");
    std::fs::create_dir(&extless_dir).expect("mkdir fake-dir");
    let extless_err = super::model_kind_gate::refuse_gguf_path(&extless_dir, "rerank").unwrap_err();
    assert_eq!(extless_err.exit_code_value(), 6, "got: {extless_err}");
    assert!(
        extless_err.to_string().contains("NOT_SUPPORTED"),
        "got: {extless_err}"
    );

    let missing_apr = dir.path().join("missing-cross.apr");
    assert!(super::model_kind_gate::refuse_gguf_path(&missing_apr, "rerank").is_ok());

    let missing_upper = dir.path().join("q.GGUF");
    let upper_err = super::model_kind_gate::refuse_gguf_path(&missing_upper, "rerank").unwrap_err();
    assert_eq!(upper_err.exit_code_value(), 6, "got: {upper_err}");
    assert!(
        upper_err.to_string().contains("NOT_SUPPORTED"),
        "got: {upper_err}"
    );

    // 5. refuse_gguf_path Embedding arm + embed_gguf Embedding -> Ok arm (reaches collect_texts).
    let embed_path = dir.path().join("gemma-embed.gguf");
    std::fs::write(&embed_path, minimal_gguf("gemma-embedding2", Some(false)))
        .expect("write embed");
    let emb_rerank_err =
        super::model_kind_gate::refuse_gguf_path(&embed_path, "rerank").unwrap_err();
    assert_eq!(
        emb_rerank_err.to_string(),
        "Model load failed: NOT_SUPPORTED: 'gemma-embedding2' is an embedding model \
         (ModelKind::Embedding): `apr rerank` takes a BERT cross-encoder APR file, not GGUF. \
         Use `apr embed`."
    );

    let emb_ok_gate = super::embed_gguf::run(&embed_path, &flags_empty).unwrap_err();
    assert!(
        matches!(emb_ok_gate, crate::error::CliError::ValidationFailed(_)),
        "Embedding model must pass header gate and reach collect_texts ValidationFailed (got: {emb_ok_gate})"
    );
    assert!(
        emb_ok_gate.to_string().contains("at least one --text"),
        "got: {emb_ok_gate}"
    );

    // 6. refuse_gguf_path AND embed_gguf::run Err(reason) arm (causal contradiction on embedding arch).
    let contra_path = dir.path().join("contradiction.gguf");
    std::fs::write(&contra_path, minimal_gguf("gemma-embedding2", Some(true)))
        .expect("write contra");
    let contra_err = super::model_kind_gate::refuse_gguf_path(&contra_path, "rerank").unwrap_err();
    assert_eq!(contra_err.exit_code_value(), 6, "got: {contra_err}");
    assert!(
        contra_err.to_string().contains("attention.causal = true"),
        "got: {contra_err}"
    );
    let embed_contra_err = super::embed_gguf::run(&contra_path, &flags_empty).unwrap_err();
    assert!(
        matches!(embed_contra_err, crate::error::CliError::ModelLoadFailed(_)),
        "got: {embed_contra_err}"
    );
    assert_eq!(
        embed_contra_err.exit_code_value(),
        6,
        "got: {embed_contra_err}"
    );
    assert!(
        embed_contra_err
            .to_string()
            .contains("attention.causal = true"),
        "got: {embed_contra_err}"
    );
}

#[test]
fn umd08_refuse_gguf_path_fail_closed_all_features() {
    let dir = tempfile::tempdir().expect("tempdir");
    let empty_gguf = dir.path().join("q.gguf");
    std::fs::write(&empty_gguf, b"").expect("write empty");
    assert_eq!(
        super::model_kind_gate::refuse_gguf_path(&empty_gguf, "rerank")
            .unwrap_err()
            .exit_code_value(),
        6
    );
    let extless_dir = dir.path().join("fake-dir");
    std::fs::create_dir(&extless_dir).expect("mkdir");
    assert_eq!(
        super::model_kind_gate::refuse_gguf_path(&extless_dir, "rerank")
            .unwrap_err()
            .exit_code_value(),
        6
    );
    assert!(
        super::model_kind_gate::refuse_gguf_path(&dir.path().join("cross.apr"), "rerank").is_ok()
    );
    assert_eq!(
        super::model_kind_gate::refuse_gguf_path(&dir.path().join("q.GGUF"), "rerank")
            .unwrap_err()
            .exit_code_value(),
        6
    );

    // GGUF magic in a non-.gguf filename (kills `prefix == b"GGUF" || is_gguf_ext` -> `is_gguf_ext`)
    let magic_bin = dir.path().join("x.bin");
    std::fs::write(&magic_bin, minimal_gguf("qwen4exp", None)).expect("write x.bin");
    let magic_err = super::model_kind_gate::refuse_gguf_path(&magic_bin, "rerank").unwrap_err();
    assert_eq!(magic_err.exit_code_value(), 6, "got: {magic_err}");
    assert!(
        magic_err.to_string().contains("NOT_SUPPORTED"),
        "got: {magic_err}"
    );

    // UID-independent ENOTDIR test (non-NotFound even under uid 0): regular file `blocker`, path `blocker/x.apr`
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, b"file").expect("write blocker");
    let enotdir_path = blocker.join("x.apr");
    let enotdir_err =
        super::model_kind_gate::refuse_gguf_path(&enotdir_path, "rerank").unwrap_err();
    assert_eq!(enotdir_err.exit_code_value(), 6, "got: {enotdir_err}");
    assert!(
        enotdir_err.to_string().contains("NOT_SUPPORTED"),
        "got: {enotdir_err}"
    );
}

#[cfg(not(feature = "inference"))]
#[test]
fn umd08_stub_refuses_gguf_magic_on_non_gguf_extension() {
    let dir = tempfile::tempdir().expect("tempdir");
    let magic_apr = dir.path().join("cross.apr");
    std::fs::write(&magic_apr, minimal_gguf("qwen4exp", None)).expect("write cross.apr");
    let err = super::model_kind_gate::refuse_gguf_path(&magic_apr, "rerank").unwrap_err();
    assert_eq!(err.exit_code_value(), 6, "got: {err}");
    assert_eq!(
        err.to_string(),
        format!(
            "Model load failed: NOT_SUPPORTED: '{}' is a GGUF file: `apr rerank` takes a BERT \
             cross-encoder APR file, not GGUF. This build has no `inference` feature, so its kind \
             is not read; use `apr embed` for an embedding model or `apr run` for a generative one.",
            magic_apr.display()
        ),
    );
}

#[cfg(unix)]
#[test]
fn umd08_refuse_gguf_path_unreadable_chmod_000_fail_closed() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let unreadable_gguf = dir.path().join("x.gguf");
    let unreadable_apr = dir.path().join("x.apr");
    std::fs::write(&unreadable_gguf, minimal_gguf("qwen4exp", None)).expect("write x.gguf");
    std::fs::write(&unreadable_apr, b"APR2data").expect("write x.apr");
    std::fs::set_permissions(&unreadable_gguf, std::fs::Permissions::from_mode(0o000))
        .expect("chmod 000 x.gguf");
    std::fs::set_permissions(&unreadable_apr, std::fs::Permissions::from_mode(0o000))
        .expect("chmod 000 x.apr");

    // Skip cleanly if running as root (UID 0 bypasses mode 000).
    if std::fs::File::open(&unreadable_gguf).is_ok() {
        eprintln!("SKIP chmod-000 under uid 0");
        let _ = std::fs::set_permissions(&unreadable_gguf, std::fs::Permissions::from_mode(0o644));
        let _ = std::fs::set_permissions(&unreadable_apr, std::fs::Permissions::from_mode(0o644));
        return;
    }

    let err_gguf =
        super::model_kind_gate::refuse_gguf_path(&unreadable_gguf, "rerank").unwrap_err();
    let err_apr = super::model_kind_gate::refuse_gguf_path(&unreadable_apr, "rerank").unwrap_err();
    let _ = std::fs::set_permissions(&unreadable_gguf, std::fs::Permissions::from_mode(0o644));
    let _ = std::fs::set_permissions(&unreadable_apr, std::fs::Permissions::from_mode(0o644));

    assert_eq!(err_gguf.exit_code_value(), 6, "got: {err_gguf}");
    assert!(
        err_gguf.to_string().contains("NOT_SUPPORTED"),
        "got: {err_gguf}"
    );
    assert_eq!(err_apr.exit_code_value(), 6, "got: {err_apr}");
    assert!(
        err_apr.to_string().contains("NOT_SUPPORTED"),
        "got: {err_apr}"
    );
}

#[test]
fn umd08_refuse_non_generative_accepts_generative_path_and_bytes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bytes = minimal_gguf("qwen4exp", None);
    let gen_path = dir.path().join("qwen4exp.gguf");
    std::fs::write(&gen_path, &bytes).expect("write generative gguf");
    assert!(super::model_kind_gate::refuse_non_generative_path(&gen_path, "run").is_ok());
    assert!(super::model_kind_gate::refuse_non_generative_bytes(&bytes, "chat").is_ok());
}
