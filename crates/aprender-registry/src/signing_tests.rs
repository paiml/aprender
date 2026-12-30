use super::*;

/// Construct the exact forged signature that the removed `not(feature = "signing")`
/// BLAKE3 fallback previously accepted: `r || BLAKE3(r || public_key || message)`.
fn forge_legacy_blake3_signature(verifying_key: &VerifyingKey, message: &[u8]) -> Signature {
    let r = [0x42u8; 32];
    let mut hasher = blake3::Hasher::new();
    hasher.update(&r);
    hasher.update(verifying_key.as_bytes());
    hasher.update(message);
    let s = hasher.finalize();

    let mut forged = [0u8; 64];
    forged[..32].copy_from_slice(&r);
    forged[32..].copy_from_slice(s.as_bytes());
    Signature::from_bytes(&forged).expect("64-byte forged signature")
}

#[cfg(not(feature = "signing"))]
fn assert_signing_unavailable(err: PachaError) {
    match err {
        PachaError::UnsupportedOperation { operation, reason } => {
            assert!(
                !operation.is_empty(),
                "unsupported operation must describe the attempted action"
            );
            assert!(
                reason.contains("signing"),
                "refusal must name the missing `signing` feature; got: {reason}"
            );
        }
        other => panic!("expected PachaError::UnsupportedOperation, got: {other:?}"),
    }
}

#[cfg(not(feature = "signing"))]
#[test]
fn test_signing_key_from_bytes_fails_closed_without_signing_feature() {
    let err = SigningKey::from_bytes(&[0x11u8; 32])
        .expect_err("SigningKey::from_bytes must fail closed without `signing`");
    assert_signing_unavailable(err);
}

#[cfg(not(feature = "signing"))]
#[test]
fn test_signing_key_from_pem_fails_closed_without_signing_feature() {
    let pem = "-----BEGIN PACHA ED25519 SIGNING KEY-----\n\
               AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=\n\
               -----END PACHA ED25519 SIGNING KEY-----\n";
    let err = SigningKey::from_pem(pem)
        .expect_err("SigningKey::from_pem must fail closed without `signing`");
    assert_signing_unavailable(err);
}

#[cfg(not(feature = "signing"))]
#[test]
fn test_sign_model_fails_closed_without_signing_feature() {
    let key = SigningKey { _private: () };
    let err = sign_model(b"model weights", &key)
        .expect_err("sign_model must fail closed without `signing`");
    assert_signing_unavailable(err);

    let err_with_id = sign_model_with_id(b"model weights", &key, Some("dev@example.com".into()))
        .expect_err("sign_model_with_id must fail closed without `signing`");
    assert_signing_unavailable(err_with_id);
}

#[cfg(not(feature = "signing"))]
#[test]
fn test_verifying_key_rejects_forged_signature_without_signing_feature() {
    let vk = VerifyingKey::from_bytes(&[0xAAu8; 32]).expect("32-byte verifying key");
    let message = b"forged payload";
    let forged = forge_legacy_blake3_signature(&vk, message);

    let err = vk
        .verify(message, &forged)
        .expect_err("VerifyingKey::verify must reject forged signatures without `signing`");
    assert_signing_unavailable(err);

    let zero_sig = Signature::from_bytes(&[0u8; 64]).expect("64-byte signature");
    let err_zero = vk
        .verify(message, &zero_sig)
        .expect_err("VerifyingKey::verify must fail closed on arbitrary bytes without `signing`");
    assert_signing_unavailable(err_zero);
}

#[cfg(not(feature = "signing"))]
#[test]
fn test_verify_model_rejects_forged_envelope_without_signing_feature() {
    let model_data = b"forged model weights";
    let content_hash = hex_encode(blake3::hash(model_data).as_bytes());
    let vk = VerifyingKey::from_bytes(&[0xBBu8; 32]).expect("32-byte verifying key");
    let forged_sig = forge_legacy_blake3_signature(&vk, content_hash.as_bytes());
    let envelope = ModelSignature::new(content_hash, forged_sig, &vk, None);

    assert_signing_unavailable(
        envelope
            .verify(model_data)
            .expect_err("ModelSignature::verify must fail closed without `signing`"),
    );
    assert_signing_unavailable(
        verify_model(model_data, &envelope)
            .expect_err("verify_model must fail closed without `signing`"),
    );
    assert_signing_unavailable(
        verify_model_with_key(model_data, &envelope, &vk)
            .expect_err("verify_model_with_key must fail closed without `signing`"),
    );
}

#[cfg(feature = "signing")]
#[test]
fn test_ed25519_rejects_legacy_blake3_forged_signature() {
    let key = SigningKey::generate();
    let vk = key.verifying_key();
    let message = b"forged payload";
    let forged = forge_legacy_blake3_signature(&vk, message);

    assert!(
        vk.verify(message, &forged).is_err(),
        "real Ed25519 verification must reject forged legacy BLAKE3 signatures"
    );

    let model_data = b"forged model weights";
    let content_hash = hex_encode(blake3::hash(model_data).as_bytes());
    let forged_model_sig = forge_legacy_blake3_signature(&vk, content_hash.as_bytes());
    let envelope = ModelSignature::new(content_hash, forged_model_sig, &vk, None);

    assert!(
        verify_model(model_data, &envelope).is_err(),
        "verify_model must reject a forged legacy BLAKE3 envelope"
    );
    assert!(
        verify_model_with_key(model_data, &envelope, &vk).is_err(),
        "verify_model_with_key must reject a forged legacy BLAKE3 envelope"
    );
}
