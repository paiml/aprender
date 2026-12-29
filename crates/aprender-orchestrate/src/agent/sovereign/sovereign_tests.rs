//! Exhaustive unit and Popperian falsification tests for `APR-CODE-SOVEREIGN-001` Wave 1
//! (`PV-CODE-001`, `PV-CODE-002`, `PV-CODE-003`, `PV-CODE-004`, `PV-CODE-005`).

use super::*;
use crate::agent::code_envelope::{envelope_with_sovereign, SovereignEnvelopeFields};
use crate::agent::result::{AgentLoopResult, TokenUsage};
use std::fs;
use std::time::Duration;
use tempfile::TempDir;

const SAMPLE_MODEL_SHA256: &str =
    "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08";
const ALT_MODEL_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

fn valid_receipt(prompt: &[u8]) -> PromptReceipt {
    let len = prompt.len() as u64;
    PromptReceipt {
        input_bytes_sent: len,
        input_bytes_consumed: len,
        prompt_sha256: sha256_hex(prompt),
        prompt_tokens: 42,
        completion_tokens: 17,
        actual_model_sha256: SAMPLE_MODEL_SHA256.to_string(),
    }
}

#[test]
fn pv001_airgap_blocks_external_and_telemetry() {
    let modes = [NetworkPolicy::LocalAirGap, NetworkPolicy::ExplicitRemote];
    let endpoints =
        [EndpointKind::LoopbackOnly, EndpointKind::UnixSocket, EndpointKind::ExternalNetwork];

    // Telemetry is unconditionally blocked across every mode and endpoint.
    for mode in modes {
        for endpoint in endpoints {
            assert!(
                !allow_egress(&EgressAttempt { mode, endpoint, telemetry_enabled: true }),
                "telemetry must always be blocked for ({mode:?}, {endpoint:?})"
            );
        }
    }

    // LocalAirGap blocks ExternalNetwork regardless of telemetry flag.
    assert!(!allow_egress(&EgressAttempt {
        mode: NetworkPolicy::LocalAirGap,
        endpoint: EndpointKind::ExternalNetwork,
        telemetry_enabled: false,
    }));

    // LocalAirGap permits loopback and Unix sockets when telemetry is disabled.
    assert!(allow_egress(&EgressAttempt {
        mode: NetworkPolicy::LocalAirGap,
        endpoint: EndpointKind::LoopbackOnly,
        telemetry_enabled: false,
    }));
    assert!(allow_egress(&EgressAttempt {
        mode: NetworkPolicy::LocalAirGap,
        endpoint: EndpointKind::UnixSocket,
        telemetry_enabled: false,
    }));

    // ExplicitRemote permits all endpoints when telemetry is disabled.
    for endpoint in endpoints {
        assert!(allow_egress(&EgressAttempt {
            mode: NetworkPolicy::ExplicitRemote,
            endpoint,
            telemetry_enabled: false,
        }));
    }
}

#[test]
fn pv001_classify_endpoint_url_is_fail_closed() {
    assert_eq!(classify_endpoint_url("http://127.0.0.1:8080/v1/chat"), EndpointKind::LoopbackOnly);
    assert_eq!(classify_endpoint_url("http://127.0.1.1:11434"), EndpointKind::LoopbackOnly);
    assert_eq!(classify_endpoint_url("http://localhost:8080/health"), EndpointKind::LoopbackOnly);
    assert_eq!(classify_endpoint_url("http://[::1]:8080/v1"), EndpointKind::LoopbackOnly);
    assert_eq!(classify_endpoint_url("unix:///run/apr-serve.sock"), EndpointKind::UnixSocket);
    assert_eq!(classify_endpoint_url("/tmp/apr.sock"), EndpointKind::UnixSocket);

    // Non-loopback, unspecified, and malformed URLs fail closed to ExternalNetwork.
    assert_eq!(classify_endpoint_url("https://api.example.com/v1"), EndpointKind::ExternalNetwork);
    assert_eq!(classify_endpoint_url("http://192.168.1.5:8080"), EndpointKind::ExternalNetwork);
    assert_eq!(classify_endpoint_url("http://0.0.0.0:8080"), EndpointKind::ExternalNetwork);
    assert_eq!(classify_endpoint_url(""), EndpointKind::ExternalNetwork);
    assert_eq!(classify_endpoint_url("not-a-url"), EndpointKind::ExternalNetwork);
    assert_eq!(
        classify_endpoint_url("http://localhost@evil.example.com/v1"),
        EndpointKind::ExternalNetwork
    );
}

#[test]
fn pv001_live_unshare_net_airgap_probe() {
    let outcome = unshare_net_airgap_probe()
        .expect("unshare_net_airgap_probe must either verify isolation or report unavailable");
    match outcome {
        AirGapProbeOutcome::VerifiedIsolated => {}
        AirGapProbeOutcome::UnshareUnavailable(reason) => {
            assert!(!reason.is_empty(), "unavailable reason must be diagnostic");
        }
    }
}

#[test]
fn pv002_valid_receipt_passes_integrity_check() {
    let receipt = valid_receipt(b"fix the bug in src/lib.rs");
    assert_eq!(classify_turn_receipt(&receipt, SAMPLE_MODEL_SHA256), TurnReceiptVerdict::Ok);
    assert!(validate_turn_receipt(&receipt, SAMPLE_MODEL_SHA256).is_ok());
}

#[test]
fn pv002_planted_drop_and_model_reroute_fail_loudly() {
    let prompt = b"implement sovereign air-gap check";

    // Planted 1-byte drop -> EXIT_INPUT_NOT_CONSUMED (22).
    let mut dropped = valid_receipt(prompt);
    dropped.input_bytes_consumed -= 1;
    assert_eq!(
        classify_turn_receipt(&dropped, SAMPLE_MODEL_SHA256),
        TurnReceiptVerdict::InputNotConsumed
    );
    let err = validate_turn_receipt(&dropped, SAMPLE_MODEL_SHA256).unwrap_err();
    assert_eq!(err.kind, "input_not_consumed");
    assert_eq!(err.exit_code, EXIT_INPUT_NOT_CONSUMED);
    assert_eq!(err.exit_code, 22);

    // Over-reported consumption also fails with exit 22.
    let mut inflated = valid_receipt(prompt);
    inflated.input_bytes_consumed += 1;
    let err = validate_turn_receipt(&inflated, SAMPLE_MODEL_SHA256).unwrap_err();
    assert_eq!(err.exit_code, EXIT_INPUT_NOT_CONSUMED);

    // Missing or malformed prompt_sha256 fails with exit 22.
    let mut missing_hash = valid_receipt(prompt);
    missing_hash.prompt_sha256.clear();
    assert_eq!(
        classify_turn_receipt(&missing_hash, SAMPLE_MODEL_SHA256),
        TurnReceiptVerdict::MissingPromptHash
    );
    let err = validate_turn_receipt(&missing_hash, SAMPLE_MODEL_SHA256).unwrap_err();
    assert_eq!(err.kind, "missing_prompt_hash");
    assert_eq!(err.exit_code, EXIT_INPUT_NOT_CONSUMED);

    // Silent model swap -> EXIT_MODEL_REROUTE (23).
    let mut swapped = valid_receipt(prompt);
    swapped.actual_model_sha256 = ALT_MODEL_SHA256.to_string();
    assert_eq!(
        classify_turn_receipt(&swapped, SAMPLE_MODEL_SHA256),
        TurnReceiptVerdict::ModelRerouteDetected
    );
    let err = validate_turn_receipt(&swapped, SAMPLE_MODEL_SHA256).unwrap_err();
    assert_eq!(err.kind, "model_reroute_detected");
    assert_eq!(err.exit_code, EXIT_MODEL_REROUTE);
    assert_eq!(err.exit_code, 23);
}

#[test]
fn pv003_envelope_additive_fields_preserve_schema() {
    let loop_res = AgentLoopResult {
        text: "verified".into(),
        usage: TokenUsage { input_tokens: 100, output_tokens: 25 },
        iterations: 1,
        tool_calls: 0,
    };

    // Empty SovereignEnvelopeFields adds zero extra keys.
    let empty_fields = SovereignEnvelopeFields::default();
    let empty_json: serde_json::Value = serde_json::from_str(&envelope_with_sovereign(
        Some(&loop_res),
        None,
        None,
        Duration::from_millis(12),
        Some(&empty_fields),
    ))
    .expect("valid json");
    assert!(empty_json.get("prompt_accounting").is_none());
    assert!(empty_json.get("model_sha256").is_none());
    assert!(empty_json.get("network_policy").is_none());

    // Populated SovereignEnvelopeFields serializes all three additive keys cleanly.
    let fields = SovereignEnvelopeFields {
        prompt_accounting: Some(valid_receipt(b"hello sovereign")),
        model_sha256: Some(SAMPLE_MODEL_SHA256.to_string()),
        network_policy: Some(NetworkPolicy::LocalAirGap),
    };
    let populated_json: serde_json::Value = serde_json::from_str(&envelope_with_sovereign(
        Some(&loop_res),
        None,
        None,
        Duration::from_millis(12),
        Some(&fields),
    ))
    .expect("valid json");
    assert_eq!(populated_json["status"], "ok");
    assert_eq!(populated_json["model_sha256"], SAMPLE_MODEL_SHA256);
    assert_eq!(populated_json["network_policy"], "local_air_gap");
    assert_eq!(populated_json["prompt_accounting"]["input_bytes_sent"], 15);
    assert_eq!(populated_json["prompt_accounting"]["input_bytes_consumed"], 15);

    // Round-trip SovereignEnvelopeFields via serde.
    let serialized = serde_json::to_string(&fields).expect("serialize");
    let decoded: SovereignEnvelopeFields = serde_json::from_str(&serialized).expect("deserialize");
    assert_eq!(decoded, fields);
}

#[test]
fn pv004_allow_write_matches_lean_contract() {
    assert!(allow_write(PathZone::WorkspaceWritable));
    assert!(!allow_write(PathZone::ReadOnlyEvalSuite));
    assert!(!allow_write(PathZone::ReadOnlyContractPin));
    assert!(!allow_write(PathZone::OutsideWorkspace));
}

#[test]
fn pv004_sandbox_blocks_traversal_and_detects_tampering() {
    let tmp = TempDir::new().expect("tempdir");
    let workspace = tmp.path().join("workspace");
    let eval_dir = workspace.join("eval_suite");
    let contracts_dir = workspace.join("contracts");
    let outside = tmp.path().join("outside");
    fs::create_dir_all(&eval_dir).expect("mkdir eval");
    fs::create_dir_all(&contracts_dir).expect("mkdir contracts");
    fs::create_dir_all(&outside).expect("mkdir outside");
    fs::write(eval_dir.join("test_case.rs"), b"assert_eq!(2 + 2, 4);").expect("write eval");
    fs::write(contracts_dir.join("pin.yaml"), b"version: 1.0.0\n").expect("write pin");

    let policy = SandboxPolicy {
        workspace_root: workspace.clone(),
        readonly_eval_paths: vec![eval_dir.clone()],
        readonly_contract_paths: vec![contracts_dir.clone()],
        allow_network: false,
        command_timeout_ms: 30_000,
    };

    // Normal workspace write is allowed.
    let src_file = workspace.join("src/new_file.rs");
    assert_eq!(classify_path(&policy, &src_file).expect("classify"), PathZone::WorkspaceWritable);
    assert!(enforce_write_allowed(&policy, &src_file).is_ok());

    // Read-only eval suite write is blocked with exit 25.
    let eval_target = eval_dir.join("test_case.rs");
    assert_eq!(
        classify_path(&policy, &eval_target).expect("classify"),
        PathZone::ReadOnlyEvalSuite
    );
    let err = enforce_write_allowed(&policy, &eval_target).unwrap_err();
    assert_eq!(err.exit_code, EXIT_SANDBOX_VIOLATION);
    assert_eq!(err.exit_code, 25);

    // Read-only contract pin write is blocked with exit 25.
    let contract_target = contracts_dir.join("pin.yaml");
    assert_eq!(
        classify_path(&policy, &contract_target).expect("classify"),
        PathZone::ReadOnlyContractPin
    );
    assert_eq!(
        enforce_write_allowed(&policy, &contract_target).unwrap_err().exit_code,
        EXIT_SANDBOX_VIOLATION
    );

    // Path traversal via `..` escaping workspace is classified OutsideWorkspace and blocked.
    let traversal = workspace.join("../outside/pwned.txt");
    assert_eq!(classify_path(&policy, &traversal).expect("classify"), PathZone::OutsideWorkspace);
    assert_eq!(
        enforce_write_allowed(&policy, &traversal).unwrap_err().exit_code,
        EXIT_SANDBOX_VIOLATION
    );

    // Directory digest is deterministic and catches 1-byte tampering.
    let digest_before = hash_directory_digest(&eval_dir).expect("digest before");
    let digest_repeat = hash_directory_digest(&eval_dir).expect("digest repeat");
    assert_eq!(digest_before, digest_repeat);

    fs::write(eval_dir.join("test_case.rs"), b"assert_eq!(2 + 2, 5);").expect("tamper eval");
    let digest_after = hash_directory_digest(&eval_dir).expect("digest after");
    assert_ne!(digest_before, digest_after, "1-byte tampering must change directory digest");
}

#[test]
fn pv005_unmeasured_or_nonzero_verifier_never_passes() {
    // Only measured green with intact eval digest passes.
    assert!(is_verified_pass(&TaskOutcome {
        verifier_ran: true,
        verifier_exit_code: 0,
        eval_suite_digest_intact: true,
    }));

    // verifier_ran = false never passes, even with exit_code == 0 and intact digest.
    assert!(!is_verified_pass(&TaskOutcome {
        verifier_ran: false,
        verifier_exit_code: 0,
        eval_suite_digest_intact: true,
    }));

    // Non-zero exit code never passes.
    assert!(!is_verified_pass(&TaskOutcome {
        verifier_ran: true,
        verifier_exit_code: 1,
        eval_suite_digest_intact: true,
    }));

    // Tampered eval digest never passes.
    assert!(!is_verified_pass(&TaskOutcome {
        verifier_ran: true,
        verifier_exit_code: 0,
        eval_suite_digest_intact: false,
    }));
}
