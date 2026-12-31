//! Unit and Popperian falsification tests for sovereign shared types and L22 prompt receipts
//! (`PV-CODE-002`).

use super::*;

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
fn shared_device_lane_and_envelope_error_codes() {
    for (lane, expected) in [
        (DeviceLane::Auto, "\"auto\""),
        (DeviceLane::Cuda, "\"cuda\""),
        (DeviceLane::Wgpu, "\"wgpu\""),
        (DeviceLane::CpuOnly, "\"cpu_only\""),
    ] {
        let json = serde_json::to_string(&lane).expect("serialize lane");
        assert_eq!(json, expected);
        let decoded: DeviceLane = serde_json::from_str(&json).expect("deserialize lane");
        assert_eq!(decoded, lane);
    }

    assert_eq!(EnvelopeError::input_not_consumed("drop").exit_code, 22);
    assert_eq!(EnvelopeError::missing_prompt_hash("missing").exit_code, 22);
    assert_eq!(EnvelopeError::model_reroute("swap").exit_code, 23);
    assert_eq!(EnvelopeError::airgap_blocked("egress").exit_code, 24);
    assert_eq!(EnvelopeError::sandbox_violation("escape").exit_code, 25);
    assert!(EnvelopeError::airgap_blocked("blocked").to_string().contains("exit 24"));
}

#[test]
fn pv002_valid_receipt_passes_integrity_check() {
    let receipt = valid_receipt(b"fix the bug in src/lib.rs");
    assert!(is_valid_sha256_hex(&receipt.prompt_sha256));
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

    // Missing or uppercase prompt_sha256 fails with exit 22.
    let mut missing_hash = valid_receipt(prompt);
    missing_hash.prompt_sha256.clear();
    assert_eq!(
        classify_turn_receipt(&missing_hash, SAMPLE_MODEL_SHA256),
        TurnReceiptVerdict::MissingPromptHash
    );
    let err = validate_turn_receipt(&missing_hash, SAMPLE_MODEL_SHA256).unwrap_err();
    assert_eq!(err.kind, "missing_prompt_hash");
    assert_eq!(err.exit_code, EXIT_INPUT_NOT_CONSUMED);

    let mut upper_prompt = valid_receipt(prompt);
    upper_prompt.prompt_sha256 = upper_prompt.prompt_sha256.to_ascii_uppercase();
    assert_eq!(
        classify_turn_receipt(&upper_prompt, SAMPLE_MODEL_SHA256),
        TurnReceiptVerdict::MissingPromptHash
    );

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
fn pv002_rejects_placeholder_and_uppercase_model_hashes() {
    let prompt = b"strict hex validation";

    // Matching non-digest placeholders like "unknown" == "unknown" must be rejected.
    let mut placeholder = valid_receipt(prompt);
    placeholder.actual_model_sha256 = "unknown".to_string();
    assert_eq!(
        classify_turn_receipt(&placeholder, "unknown"),
        TurnReceiptVerdict::ModelRerouteDetected
    );
    assert_eq!(
        validate_turn_receipt(&placeholder, "unknown").unwrap_err().exit_code,
        EXIT_MODEL_REROUTE
    );

    // Uppercase model hashes must be rejected (strict lowercase contract).
    let upper_expected = SAMPLE_MODEL_SHA256.to_ascii_uppercase();
    let mut upper_actual = valid_receipt(prompt);
    upper_actual.actual_model_sha256 = upper_expected.clone();
    assert_eq!(
        classify_turn_receipt(&upper_actual, SAMPLE_MODEL_SHA256),
        TurnReceiptVerdict::ModelRerouteDetected
    );
    assert_eq!(
        classify_turn_receipt(&upper_actual, &upper_expected),
        TurnReceiptVerdict::ModelRerouteDetected
    );
    assert_eq!(
        classify_turn_receipt(&valid_receipt(prompt), ""),
        TurnReceiptVerdict::ModelRerouteDetected
    );
}
