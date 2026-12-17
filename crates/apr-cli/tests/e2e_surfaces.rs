//! Track B-3 (`TT-4`): 5-Surface Deterministic E2E Suite for `apr`.
//!
//! Hermetic, offline Tier-1 coverage of all five operational surfaces:
//! 1. CLI verbs (`apr` binary subprocess)
//! 2. TUI deterministic presentation (`presentar_core::state_hash` BLAKE3 stability)
//! 3. HTTP(S) `apr serve` router + auth contract (`tower::ServiceExt::oneshot`)
//! 4. WASM brick performance budget & deterministic DOM state hash (+ Tier-2 ignored target check)
//! 5. Tracing fail-closed surface (`apr trace` on missing & corrupt model artifacts)

use presentar_core::state_hash::{hash_state_node, StateNode};
use presentar_core::wasm_perf_budget::{
    evaluate_wasm_brick_budget, UiStringInterner, WasmBrickMetrics, MAX_BRICK_WASM_GZ_BYTES,
};
use std::process::{Command, Output};

fn apr_cmd(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_apr"))
        .env("NO_COLOR", "1")
        .args(args)
        .output()
        .expect("spawn apr binary")
}

fn sample_frame(status_label: &str) -> StateNode {
    StateNode {
        x: 0.0,
        y: 0.0,
        width: 120.0,
        height: 40.0,
        visible: true,
        dirty: false,
        label: "apr-tui-root".into(),
        children: vec![
            StateNode {
                x: 0.0,
                y: 0.0,
                width: 120.0,
                height: 3.0,
                visible: true,
                dirty: false,
                label: status_label.into(),
                children: Vec::new(),
            },
            StateNode {
                x: 0.0,
                y: 3.0,
                width: 120.0,
                height: 37.0,
                visible: true,
                dirty: false,
                label: "tokens: 64 | tok/s: 42.5".into(),
                children: Vec::new(),
            },
        ],
    }
}

/// Surface 1 — CLI verbs: core verbs respond cleanly and missing artifacts fail closed.
#[test]
fn surface_1_cli_verbs_help_version_and_fail_closed() {
    let ver = apr_cmd(&["--version"]);
    assert!(ver.status.success(), "apr --version failed");
    assert!(!String::from_utf8_lossy(&ver.stdout).trim().is_empty());

    for verb in [
        "inspect", "validate", "lint", "run", "qa", "test", "trace", "pv", "contract",
    ] {
        let out = apr_cmd(&[verb, "--help"]);
        assert!(
            out.status.success(),
            "apr {verb} --help exited {:?}",
            out.status.code()
        );
        assert!(!String::from_utf8_lossy(&out.stdout).trim().is_empty());
    }

    let missing = apr_cmd(&["inspect", "/nonexistent/e2e_surface_missing.gguf"]);
    assert!(
        !missing.status.success(),
        "apr inspect on nonexistent file must fail closed"
    );
}

/// Surface 2 — TUI deterministic presentation: BLAKE3 `state_hash` stability & mutation sensitivity.
#[test]
fn surface_2_tui_deterministic_state_hash() {
    let digest_a = hash_state_node(&sample_frame("READY")).expect("hash frame_a");
    let digest_b = hash_state_node(&sample_frame("READY")).expect("hash frame_b");
    let digest_mut = hash_state_node(&sample_frame("DECODING")).expect("hash mutated frame");

    assert_eq!(digest_a, digest_b, "identical TUI frames must hash equally");
    assert_eq!(digest_a.to_hex().len(), 64);
    assert_ne!(digest_a, digest_mut, "mutated frame must change state_hash");

    let mut bad = sample_frame("NAN");
    bad.width = f32::NAN;
    assert!(
        hash_state_node(&bad).is_err(),
        "NaN layout must fail closed"
    );
}

/// Surface 3 — HTTP(S) `apr serve` router & auth contract via in-process `oneshot`.
#[cfg(feature = "inference")]
#[tokio::test]
async fn surface_3_http_serve_health_models_and_error_contracts() {
    use apr_cli::serve_auth::{layer, AuthGate};
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use tower::ServiceExt;

    let state = realizar::api::AppState::demo().expect("demo AppState");
    let router = layer(
        AuthGate::from_plain_key("e2e-surface-secret"),
        realizar::api::create_router(state),
    );
    let send = |uri: &str, auth: Option<&str>| {
        let mut b = Request::builder().uri(uri);
        if let Some(tok) = auth {
            b = b.header("authorization", format!("Bearer {tok}"));
        }
        let req = b.body(Body::empty()).expect("build request");
        router.clone().oneshot(req)
    };

    assert_eq!(
        send("/health", None).await.expect("unauth health").status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        send("/health", Some("e2e-surface-secret"))
            .await
            .expect("health")
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        send("/v1/models", None).await.expect("unauth").status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        send("/v1/models", Some("e2e-surface-secret"))
            .await
            .expect("models")
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        send("/v1/e2e_surface_no_such_route", Some("e2e-surface-secret"))
            .await
            .expect("404")
            .status(),
        StatusCode::NOT_FOUND
    );
}

/// Surface 4 — WASM Tier-1 hermetic brick budget & deterministic DOM state hash.
#[test]
fn surface_4_wasm_brick_budget_and_deterministic_dom_hash() {
    let ok = evaluate_wasm_brick_budget(WasmBrickMetrics {
        wasm_gz_bytes: 32_768,
        rodata_bytes: 2_048,
        total_wasm_bytes: 100_000,
        steady_state_memory_grows: 0,
    });
    assert!(ok.passed && ok.violations.is_empty(), "{:?}", ok.violations);

    let over = evaluate_wasm_brick_budget(WasmBrickMetrics {
        wasm_gz_bytes: MAX_BRICK_WASM_GZ_BYTES + 1,
        rodata_bytes: 10_000,
        total_wasm_bytes: 100_000,
        steady_state_memory_grows: 2,
    });
    assert!(!over.passed && over.violations.len() >= 2);

    let mut interner = UiStringInterner::default();
    let id1 = interner.intern("qwen4-wasm-panel");
    assert_eq!(id1, interner.intern("qwen4-wasm-panel"));
    assert_eq!(interner.resolve(id1), Some("qwen4-wasm-panel"));
    assert_eq!(
        hash_state_node(&sample_frame("WASM-READY"))
            .expect("hash DOM")
            .to_hex()
            .len(),
        64
    );
}

/// Surface 4 — WASM Tier-2 target availability check (ignored in Tier-1 hermetic runs).
#[test]
#[ignore = "requires wasm32-unknown-unknown target installed"]
fn surface_4_wasm_tier2_target_installed() {
    let out = Command::new("rustup")
        .args(["target", "list", "--installed"])
        .output()
        .expect("run rustup target list");
    assert!(out.status.success());
    let targets = String::from_utf8_lossy(&out.stdout);
    assert!(
        targets
            .lines()
            .any(|l| l.trim() == "wasm32-unknown-unknown"),
        "wasm32-unknown-unknown target not installed"
    );
}

/// Surface 5 — Tracing fail-closed surface on missing and corrupt model files.
#[test]
fn surface_5_tracing_fail_closed_on_missing_and_corrupt_models() {
    let missing = apr_cmd(&["trace", "/nonexistent/e2e_surface_trace.gguf"]);
    assert!(!missing.status.success(), "apr trace missing must fail");
    assert!(
        !missing.stdout.is_empty() || !missing.stderr.is_empty(),
        "apr trace missing must emit a diagnostic"
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let corrupt = dir.path().join("corrupt.gguf");
    std::fs::write(&corrupt, b"BAD!").expect("write corrupt gguf");
    let corrupt_out = apr_cmd(&["trace", corrupt.to_str().expect("utf-8 path")]);
    assert!(!corrupt_out.status.success(), "apr trace corrupt must fail");
    assert!(
        !corrupt_out.stdout.is_empty() || !corrupt_out.stderr.is_empty(),
        "apr trace corrupt must emit a diagnostic"
    );
}
