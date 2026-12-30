//! Unit tests for `pacha` sign/verify error exits and signer trust classification (#9892).

use super::{cmd_sign, cmd_verify, verify_signature_trust, VerifyTrust};
use pacha::signing::{sign_model_with_id, SigningKey};

#[test]
fn test_cmd_sign_missing_key_returns_err() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let model_path = dir.path().join("model.apr");
    std::fs::write(&model_path, b"model payload").expect("write model");
    let missing_key = dir.path().join("missing-key.pem");

    let err = cmd_sign(
        model_path.to_str().expect("utf8 model path"),
        Some(missing_key.to_str().expect("utf8 key path")),
        None,
        None,
    )
    .expect_err("missing key file must return Err");

    assert!(err.to_string().contains("Signing key not found"), "unexpected error: {err}");
}

#[test]
fn test_cmd_sign_missing_model_returns_err() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let key_path = dir.path().join("signing-key.pem");
    let signing_key = SigningKey::generate();
    std::fs::write(&key_path, signing_key.to_pem()).expect("write signing key");
    let missing_model = dir.path().join("missing-model.apr");

    let err = cmd_sign(
        missing_model.to_str().expect("utf8 model path"),
        Some(key_path.to_str().expect("utf8 key path")),
        None,
        None,
    )
    .expect_err("missing model file must return Err");

    assert!(err.to_string().contains("Model not found"), "unexpected error: {err}");
}

#[test]
fn test_cmd_verify_missing_model_returns_err() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let missing_model = dir.path().join("missing-model.apr");

    let err = cmd_verify(missing_model.to_str().expect("utf8 model path"), None, None)
        .expect_err("missing model file must return Err");

    assert!(err.to_string().contains("Model not found"), "unexpected error: {err}");
}

#[test]
fn test_cmd_verify_missing_signature_returns_err() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let model_path = dir.path().join("model.apr");
    std::fs::write(&model_path, b"model payload").expect("write model");
    let missing_sig = dir.path().join("missing.sig");

    let err_explicit = cmd_verify(
        model_path.to_str().expect("utf8 model path"),
        Some(missing_sig.to_str().expect("utf8 sig path")),
        None,
    )
    .expect_err("explicit missing signature file must return Err");
    assert!(
        err_explicit.to_string().contains("Signature not found"),
        "unexpected error: {err_explicit}"
    );

    let err_default = cmd_verify(model_path.to_str().expect("utf8 model path"), None, None)
        .expect_err("default missing signature file must return Err");
    assert!(
        err_default.to_string().contains("Signature not found"),
        "unexpected error: {err_default}"
    );
}

#[test]
fn test_verify_signature_trust_trusted_vs_self_asserted() {
    let payload = b"sovereign model weights";
    let signing_key = SigningKey::generate();
    let expected_hex = signing_key.verifying_key().to_hex();
    let signature =
        sign_model_with_id(payload, &signing_key, Some("release@paiml.com".to_string()))
            .expect("sign payload");

    let trusted = verify_signature_trust(payload, &signature, Some(&expected_hex))
        .expect("trusted key verification succeeds");
    assert_eq!(trusted, VerifyTrust::TrustedKey);
    assert_eq!(trusted.status_label(), "VALID (trusted key)");

    let self_asserted = verify_signature_trust(payload, &signature, None)
        .expect("self-asserted verification succeeds");
    assert_eq!(self_asserted, VerifyTrust::SelfAsserted);
    assert_eq!(
        self_asserted.status_label(),
        "VALID (UNTRUSTED / self-asserted key — provide --key to verify signer identity)"
    );

    assert_ne!(trusted, self_asserted);
    assert_ne!(trusted.status_label(), self_asserted.status_label());
}

#[test]
fn test_verify_signature_trust_wrong_expected_key_returns_err() {
    let payload = b"sovereign model weights";
    let signer_key = SigningKey::generate();
    let other_key = SigningKey::generate();
    let signature = sign_model_with_id(payload, &signer_key, None).expect("sign payload");

    let other_hex = other_key.verifying_key().to_hex();
    let err = verify_signature_trust(payload, &signature, Some(&other_hex))
        .expect_err("mismatched expected key must fail verification");
    assert!(err.to_string().contains("Signature verification failed"), "unexpected error: {err}");
}

#[test]
fn test_cmd_sign_and_verify_roundtrip() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let key_path = dir.path().join("signing-key.pem");
    let model_path = dir.path().join("model.apr");
    let sig_path = dir.path().join("model.apr.sig");

    let signing_key = SigningKey::generate();
    let verifying_hex = signing_key.verifying_key().to_hex();
    let other_hex = SigningKey::generate().verifying_key().to_hex();

    std::fs::write(&key_path, signing_key.to_pem()).expect("write signing key");
    std::fs::write(&model_path, b"roundtrip model bytes").expect("write model");

    let model_str = model_path.to_str().expect("utf8 model path");
    let key_str = key_path.to_str().expect("utf8 key path");
    let sig_str = sig_path.to_str().expect("utf8 sig path");

    cmd_sign(model_str, Some(key_str), Some(sig_str), Some("ci@paiml.com"))
        .expect("cmd_sign succeeds");
    assert!(sig_path.exists(), "signature file should be created");

    cmd_verify(model_str, Some(sig_str), Some(&verifying_hex))
        .expect("cmd_verify with trusted key succeeds");
    cmd_verify(model_str, Some(sig_str), None)
        .expect("cmd_verify without --key succeeds as self-asserted");
    cmd_verify(model_str, Some(sig_str), Some(&other_hex))
        .expect_err("cmd_verify with wrong key must fail");
}
