//! Integration test exercising `apr rerank` -> `model_kind_gate_stub::refuse_gguf_path`
//! under `--no-default-features` (and `model_kind_gate::refuse_gguf_path` under default features).
use clap::Parser as _;

fn run_rerank(path: &std::path::Path) -> apr_cli::CliError {
    let p = path.to_string_lossy().into_owned();
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            let cli = apr_cli::Cli::try_parse_from(["apr", "rerank", &p, "--query", "q"])
                .expect("parse rerank");
            apr_cli::execute_command(&cli).unwrap_err()
        })
        .expect("spawn")
        .join()
        .expect("join")
}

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

#[test]
fn umd08_rerank_refuses_gguf_magic_on_non_gguf_filename() {
    let dir = tempfile::tempdir().expect("tempdir");
    let magic_bin = dir.path().join("x.bin");
    std::fs::write(&magic_bin, minimal_gguf_bytes("qwen4exp")).expect("write x.bin");
    let err = run_rerank(&magic_bin);
    assert_eq!(err.exit_code_value(), 6, "got: {err}");
    #[cfg(not(feature = "inference"))]
    assert_eq!(
        err.to_string(),
        format!(
            "Model load failed: NOT_SUPPORTED: '{}' is a GGUF file: `apr rerank` takes a BERT \
             cross-encoder APR file, not GGUF. This build has no `inference` feature, so its kind \
             is not read; use `apr embed` for an embedding model or `apr run` for a generative one.",
            magic_bin.display()
        ),
    );
    #[cfg(feature = "inference")]
    assert!(err.to_string().contains("NOT_SUPPORTED"), "got: {err}");

    // Non-GGUF magic .gguf ("ABCDxxxx") + 3-byte "GGU" .gguf -> exit 6 + full exact message
    for (fname, bytes) in [("bad.gguf", &b"ABCDxxxx"[..]), ("short.gguf", &b"GGU"[..])] {
        let p = dir.path().join(fname);
        std::fs::write(&p, bytes).expect("write bad gguf");
        let e = run_rerank(&p);
        assert_eq!(e.exit_code_value(), 6, "fname={fname} got: {e}");
        #[cfg(not(feature = "inference"))]
        assert_eq!(
            e.to_string(),
            format!(
                "Model load failed: NOT_SUPPORTED: '{}' is a GGUF file: `apr rerank` takes a BERT \
                 cross-encoder APR file, not GGUF. This build has no `inference` feature, so its \
                 kind is not read; use `apr embed` for an embedding model or `apr run` for a \
                 generative one.",
                p.display()
            ),
        );
        #[cfg(feature = "inference")]
        assert_eq!(
            e.to_string(),
            format!(
                "Model load failed: NOT_SUPPORTED: {}: invalid or empty GGUF header",
                p.display()
            ),
        );
    }

    // X3: missing .gguf asserts FULL exact read-error string including `: {e}` (kills stub :42 drop)
    let missing_gguf = dir.path().join("does-not-exist.gguf");
    let raw_missing_err = std::fs::File::open(&missing_gguf).unwrap_err();
    let missing_err = run_rerank(&missing_gguf);
    assert_eq!(missing_err.exit_code_value(), 6, "got: {missing_err}");
    assert_eq!(
        missing_err.to_string(),
        format!(
            "Model load failed: NOT_SUPPORTED: {}: {raw_missing_err}",
            missing_gguf.display()
        ),
    );

    // UID-independent ENOTDIR test (non-NotFound even under uid 0): regular file `blocker`, path `blocker/x.apr`
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, b"file").expect("write blocker");
    let enotdir_err = run_rerank(&blocker.join("x.apr"));
    assert_eq!(enotdir_err.exit_code_value(), 6, "got: {enotdir_err}");
    assert!(
        enotdir_err.to_string().contains("NOT_SUPPORTED"),
        "got: {enotdir_err}"
    );
}

#[cfg(unix)]
#[test]
fn umd08_rerank_refuses_chmod_000_unreadable_files() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let unreadable_gguf = dir.path().join("x.gguf");
    let unreadable_apr = dir.path().join("x.apr");
    std::fs::write(&unreadable_gguf, minimal_gguf_bytes("qwen4exp")).expect("write x.gguf");
    std::fs::write(&unreadable_apr, b"APR2data").expect("write x.apr");
    std::fs::set_permissions(&unreadable_gguf, std::fs::Permissions::from_mode(0o000))
        .expect("chmod 000");
    std::fs::set_permissions(&unreadable_apr, std::fs::Permissions::from_mode(0o000))
        .expect("chmod 000");

    if std::fs::File::open(&unreadable_gguf).is_ok() {
        eprintln!("SKIP chmod-000 under uid 0");
        let _ = std::fs::set_permissions(&unreadable_gguf, std::fs::Permissions::from_mode(0o644));
        let _ = std::fs::set_permissions(&unreadable_apr, std::fs::Permissions::from_mode(0o644));
        return;
    }

    let err_gguf = run_rerank(&unreadable_gguf);
    let err_apr = run_rerank(&unreadable_apr);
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

#[cfg(not(feature = "inference"))]
#[test]
fn umd08_stub_run_passes_non_generative_path_gate_on_generative_gguf() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gen_path = dir.path().join("qwen4exp.gguf");
    std::fs::write(&gen_path, minimal_gguf_bytes("qwen4exp")).expect("write gguf");
    let p = gen_path.to_string_lossy().into_owned();
    let err = std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            let cli = apr_cli::Cli::try_parse_from(["apr", "run", &p, "--prompt", "hi"])
                .expect("parse run");
            apr_cli::execute_command(&cli).unwrap_err()
        })
        .expect("spawn")
        .join()
        .expect("join");
    // Must pass model_kind_gate_stub::refuse_non_generative_path (Ok(())) and fail on FeatureDisabled, not ModelLoadFailed (exit 6).
    assert_ne!(
        err.exit_code_value(),
        6,
        "refuse_non_generative_path stub must return Ok(()) on generative GGUF, got: {err}"
    );
}
