//! HUB-01 tests: Space & Visualization artifact kinds and BLAKE3 Merkle bundle manifests.

use pacha::bundle::{validate_rel_path, BundleEntry, BundleManifest, HubArtifactKind};
use std::str::FromStr;

#[test]
fn all_five_hub_artifact_kinds_roundtrip_and_unknown_refused() {
    let cases = [
        ("model", HubArtifactKind::Model),
        ("dataset", HubArtifactKind::Dataset),
        ("recipe", HubArtifactKind::Recipe),
        ("space", HubArtifactKind::Space),
        ("visualization", HubArtifactKind::Visualization),
    ];
    for (s, kind) in cases {
        assert_eq!(kind.as_str(), s);
        assert_eq!(HubArtifactKind::from_str(s).expect("parse"), kind);
    }
    assert!(HubArtifactKind::from_str("unknown").is_err());
}

#[test]
fn merkle_manifest_is_order_independent_and_detects_tampering() {
    let e1 = BundleEntry::from_bytes("index.html", b"<html>space</html>").expect("e1");
    let e2 = BundleEntry::from_bytes("app/main.wasm", b"\0asm\x01\0\0\0").expect("e2");

    let m_a = BundleManifest::build(
        HubArtifactKind::Space,
        "qlora-studio",
        "0.78.0",
        vec![e1.clone(), e2.clone()],
    )
    .expect("build a");
    let m_b = BundleManifest::build(HubArtifactKind::Space, "qlora-studio", "0.78.0", vec![e2, e1])
        .expect("build b");

    assert_eq!(m_a.merkle_root, m_b.merkle_root);
    assert_eq!(m_a.merkle_root.len(), 64);
    m_a.verify_integrity().expect("integrity ok");

    // Tampering with any entry or kind must fail verification.
    let mut tampered = m_a.clone();
    tampered.entries[0].size_bytes += 1;
    assert!(tampered.verify_integrity().is_err());

    let mut wrong_kind = m_a;
    wrong_kind.kind = HubArtifactKind::Visualization;
    assert!(wrong_kind.verify_integrity().is_err());
}

#[test]
fn refuses_path_traversal_absolute_backslash_and_duplicates() {
    for bad in [
        "",
        "/etc/passwd",
        "../secret.bin",
        "a/../b.wasm",
        "a\\b.wasm",
        "a//b.wasm",
        "./index.html",
        "a\0b",
    ] {
        assert!(validate_rel_path(bad).is_err(), "expected refusal for {bad:?}");
        assert!(BundleEntry::from_bytes(bad, b"x").is_err());
    }
    let e = BundleEntry::from_bytes("app.wasm", b"123").expect("valid");
    assert!(BundleManifest::build(HubArtifactKind::Space, "s", "1", vec![e.clone(), e]).is_err());

    // NUL in name/version refused and schema_version tamper detected.
    assert!(BundleManifest::build(HubArtifactKind::Space, "x\0y", "z", vec![]).is_err());
    assert!(BundleManifest::build(HubArtifactKind::Space, "x", "y\0z", vec![]).is_err());
    let mut m = BundleManifest::build(HubArtifactKind::Space, "ok", "1.0", vec![]).expect("ok");
    m.schema_version = 2;
    assert!(m.verify_integrity().is_err());
}
