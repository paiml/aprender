//! Unit tests for Ed25519 signature trust classification (`load_verified_with_trust`).

use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use super::super::{
    load_verified, load_verified_with_trust, save_signed, ModelType, SaveOptions, SignatureTrust,
    SigningKey, VerifiedModel,
};
use crate::error::Result;

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct TrustTestModel {
    weights: Vec<f32>,
    bias: f32,
}

#[test]
fn test_load_verified_with_trust_trusted_key() {
    let model = TrustTestModel {
        weights: vec![1.0, 2.0, 3.0],
        bias: 0.25,
    };
    let signing_key = SigningKey::from_bytes(&[7u8; 32]);
    let verifying_key = signing_key.verifying_key();

    let dir = tempdir().expect("create temp dir");
    let path = dir.path().join("trusted.apr");

    save_signed(
        &model,
        ModelType::Custom,
        &path,
        SaveOptions::default(),
        &signing_key,
    )
    .expect("save_signed should succeed");

    let verified: VerifiedModel<TrustTestModel> =
        load_verified_with_trust(&path, ModelType::Custom, Some(&verifying_key))
            .expect("load_verified_with_trust with trusted key should succeed");

    assert_eq!(verified.model, model);
    assert_eq!(verified.trust, SignatureTrust::TrustedKey);
    assert_eq!(verified.signer_key, *verifying_key.as_bytes());
}

#[test]
fn test_load_verified_with_trust_self_asserted_untrusted() {
    let model = TrustTestModel {
        weights: vec![4.0, 5.0],
        bias: -0.5,
    };
    let signing_key = SigningKey::from_bytes(&[11u8; 32]);
    let verifying_key = signing_key.verifying_key();

    let dir = tempdir().expect("create temp dir");
    let path = dir.path().join("self_asserted.apr");

    save_signed(
        &model,
        ModelType::Custom,
        &path,
        SaveOptions::default(),
        &signing_key,
    )
    .expect("save_signed should succeed");

    let verified: VerifiedModel<TrustTestModel> =
        load_verified_with_trust(&path, ModelType::Custom, None)
            .expect("load_verified_with_trust with embedded key should succeed");

    assert_eq!(verified.model, model);
    assert_eq!(verified.trust, SignatureTrust::SelfAssertedUntrusted);
    assert_eq!(verified.signer_key, *verifying_key.as_bytes());
}

#[test]
fn test_load_verified_with_trust_rejects_wrong_trusted_key() {
    let model = TrustTestModel {
        weights: vec![9.0],
        bias: 1.0,
    };
    let signing_key = SigningKey::from_bytes(&[13u8; 32]);
    let wrong_key = SigningKey::from_bytes(&[17u8; 32]).verifying_key();

    let dir = tempdir().expect("create temp dir");
    let path = dir.path().join("wrong_key.apr");

    save_signed(
        &model,
        ModelType::Custom,
        &path,
        SaveOptions::default(),
        &signing_key,
    )
    .expect("save_signed should succeed");

    let result: Result<VerifiedModel<TrustTestModel>> =
        load_verified_with_trust(&path, ModelType::Custom, Some(&wrong_key));
    let err = result.expect_err("verification with wrong trusted key must fail");
    assert!(
        err.to_string().contains("Signature verification failed"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_load_verified_backward_compat_matches_with_trust() {
    let model = TrustTestModel {
        weights: vec![0.5, 1.5],
        bias: 2.5,
    };
    let signing_key = SigningKey::from_bytes(&[19u8; 32]);
    let verifying_key = signing_key.verifying_key();

    let dir = tempdir().expect("create temp dir");
    let path = dir.path().join("compat.apr");

    save_signed(
        &model,
        ModelType::Custom,
        &path,
        SaveOptions::default(),
        &signing_key,
    )
    .expect("save_signed should succeed");

    let loaded_trusted: TrustTestModel =
        load_verified(&path, ModelType::Custom, Some(&verifying_key))
            .expect("load_verified with trusted key should succeed");
    let loaded_self: TrustTestModel = load_verified(&path, ModelType::Custom, None)
        .expect("load_verified with embedded key should succeed");

    assert_eq!(loaded_trusted, model);
    assert_eq!(loaded_self, model);
}
