//! Deterministic security & integration tests for all 12 MCP browser tools (`APR-BROWSER-001` PR-3/3).

use apr_browser_daemon::{
    CanonicalPublishReceipt, DaemonError, NonceReplayStore, PeerCred, ProfileId, ProfileRegistry,
    PublishReceiptVerifier,
};
use apr_browser_mcp::{
    list_browser_tools, BrowserMcpServer, ClickRequest, McpBrowserError, OriginKeyedKeyring,
    PublishRequest, ScreenshotOverlay, TypeInput, MCP_BROWSER_TOOL_NAMES,
};
use aprender_browser::{
    A11yBudget, A11yNode, BoxModel, BrowserError, BrowserPolicy, DenyReason, Viewport,
    WebMcpToolClass,
};
use aprender_cdp::BackendNodeId;
use ed25519_dalek::{Signer, SigningKey};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::PathBuf;

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    let mut out = String::with_capacity(64);
    for b in h.finalize() {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!("apr-mcp-{tag}-{ns}"))
}

#[test]
fn schema_exposes_exact_12_canonical_mcp_tools() {
    let tools = list_browser_tools();
    assert_eq!(tools.len(), 12);
    for (spec, expected) in tools.iter().zip(MCP_BROWSER_TOOL_NAMES.iter()) {
        assert_eq!(spec.name, *expected);
        assert_eq!(spec.input_schema["type"], "object");
    }
}

#[test]
fn mcp_server_enforces_zero_plaintext_keyring_occlusion_eval_and_ed25519_publish() {
    let tmp = unique_tmp_dir("e2e");
    let mut policy = BrowserPolicy::new();
    policy
        .allow_origin("https://www.coursera.org")
        .allow_origin("http://127.0.0.1:8080")
        .allow_loopback_port(8080)
        .register_webmcp_tool("read_caption_status", WebMcpToolClass::ReadOnly);

    let signing_key = SigningKey::from_bytes(&[9u8; 32]);
    let mut verifier = PublishReceiptVerifier::new();
    verifier.add_trusted_issuer("noah-ed25519-2027", signing_key.verifying_key());

    let mut keyring = OriginKeyedKeyring::new();
    keyring.insert(
        "https://www.coursera.org",
        "coursera/password",
        "UltraSecretPass!2027",
    );

    let nonces = NonceReplayStore::open(tmp.join("used_nonces.txt")).expect("nonces");
    let profiles = ProfileRegistry::new(tmp.join("profiles"));
    let mut srv = BrowserMcpServer::new(profiles, policy, verifier, nonces, keyring);

    // 1. Open session & navigate
    let sess = srv
        .open_session(PeerCred { uid: 1000, pid: 77 }, "coursera", 1000)
        .expect("open");
    assert_eq!(sess.profile, ProfileId::Coursera);
    let epoch = srv
        .goto(ProfileId::Coursera, "https://www.coursera.org/studio", 1001)
        .expect("goto");
    assert_eq!(epoch, 1);

    // 2. Zero-plaintext origin-keyed credential injection
    let elem = srv.nav.mint_ref(BackendNodeId(10));
    assert!(matches!(
        srv.type_into(
            ProfileId::Coursera,
            elem,
            "https://evil.test",
            TypeInput::CredentialRef("coursera/password".to_string()),
            1002
        ),
        Err(McpBrowserError::CredentialOriginMismatch { .. })
    ));
    let typed = srv
        .type_into(
            ProfileId::Coursera,
            elem,
            "https://www.coursera.org",
            TypeInput::CredentialRef("coursera/password".to_string()),
            1003,
        )
        .expect("typed");
    assert_eq!(typed.typed_chars, "UltraSecretPass!2027".chars().count());
    assert!(
        !srv.handle_dialog(
            ProfileId::Coursera,
            "echo UltraSecretPass!2027",
            false,
            1004
        )
        .contains("UltraSecretPass!2027"),
        "injected secret must be scrubbed from subsequent outputs"
    );

    // 3. A11y snapshot wraps untrusted data with nonce & refuses echo
    let (_tree, wrapped) = srv.a11y_snapshot(
        vec![A11yNode {
            backend_node_id: BackendNodeId(10),
            role: "button".to_string(),
            name: "Publish".to_string(),
            depth: 1,
            children: Vec::new(),
        }],
        A11yBudget::default(),
    );
    assert!(matches!(
        srv.type_into(
            ProfileId::Coursera,
            elem,
            "https://www.coursera.org",
            TypeInput::Plaintext(wrapped),
            1005
        ),
        Err(McpBrowserError::Browser(BrowserError::UntrustedEcho))
    ));

    // 4. Anti-clickjacking & SPA stale ref on browser_click
    let vp = Viewport {
        width: 1280.0,
        height: 720.0,
    };
    let bx = BoxModel {
        x: 20.0,
        y: 20.0,
        width: 100.0,
        height: 40.0,
    };
    assert!(matches!(
        srv.click(
            ProfileId::Coursera,
            ClickRequest {
                elem_ref: elem,
                box_model: bx,
                hit_node_id: Some(BackendNodeId(999)),
                viewport: vp,
                opacity: 1.0,
                visible: true,
            },
            1006,
        ),
        Err(McpBrowserError::Browser(BrowserError::Occluded(_)))
    ));
    let clicked = srv
        .click(
            ProfileId::Coursera,
            ClickRequest {
                elem_ref: elem,
                box_model: bx,
                hit_node_id: Some(BackendNodeId(10)),
                viewport: vp,
                opacity: 1.0,
                visible: true,
            },
            1007,
        )
        .expect("click");
    assert!((clicked.x - 70.0).abs() < 1e-6);

    // 5. EvalJs structurally forbidden on Authenticated, allowed on Dev loopback
    assert_eq!(
        srv.eval_js(ProfileId::Coursera, "https://www.coursera.org/studio", 1008),
        Err(McpBrowserError::Browser(BrowserError::PolicyDenied(
            DenyReason::EvalForbiddenOnAuthProfile
        )))
    );
    assert!(srv
        .eval_js(ProfileId::Dev, "http://127.0.0.1:8080/test", 1009)
        .is_ok());

    // 6. WebMCP static allowlist
    assert!(srv
        .webmcp_call(ProfileId::Coursera, "read_caption_status", 1010)
        .is_ok());
    assert!(matches!(
        srv.webmcp_call(ProfileId::Coursera, "delete_course", 1011),
        Err(McpBrowserError::Browser(BrowserError::PolicyDenied(
            DenyReason::WebMcpMutatingOrUnknown
        )))
    ));

    // 7. Screenshot metadata + zero-TOCTOU upload + Ed25519 publish & replay defense
    let shot = BrowserMcpServer::screenshot(
        vp,
        2.0,
        vec![ScreenshotOverlay {
            label: "e1".to_string(),
            backend_node_id: BackendNodeId(10),
            box_model: bx,
        }],
    );
    assert_eq!(shot.overlays.len(), 1);

    std::fs::create_dir_all(&tmp).expect("mkdir");
    let film = tmp.join("lesson.mp4");
    std::fs::write(&film, b"mp4-bytes").expect("write");
    let film_hash = sha256_hex(b"mp4-bytes");
    let staged = srv
        .upload_file(
            ProfileId::Coursera,
            &film,
            &tmp.join("stage"),
            &film_hash,
            1012,
        )
        .expect("staged");
    assert!(staged.exists());

    let receipt = CanonicalPublishReceipt {
        v: 1,
        issuer_key_id: "noah-ed25519-2027".to_string(),
        profile: "coursera".to_string(),
        action: "publish".to_string(),
        course_id: "c4".to_string(),
        lesson_id: "23-GVOWk".to_string(),
        item_id: "item-42".to_string(),
        content_sha256: film_hash,
        envelope_digest: sha256_hex(b"env-42"),
        iat: 1000,
        exp: 4600,
        nonce128: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string(),
    };
    let sig = signing_key.sign(&receipt.canonical_bytes()).to_bytes();
    let pub_req = PublishRequest {
        expected_item_id: "item-42".to_string(),
        receipt,
        signature_bytes: sig,
        now_unix_secs: 1013,
    };
    srv.publish(ProfileId::Coursera, &pub_req).expect("publish");
    assert!(matches!(
        srv.publish(ProfileId::Coursera, &pub_req),
        Err(McpBrowserError::Daemon(DaemonError::ReceiptReplay { .. }))
    ));

    // 8. Hash-chained audit log verifies cleanly
    let entries = srv.audit_log().expect("audit chain");
    assert!(entries.len() >= 8);
    let _ = std::fs::remove_dir_all(&tmp);
}
