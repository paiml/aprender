//! Deterministic security & falsification tests for `apr-browser-daemon` (`APR-BROWSER-001` PR-2/3).

use apr_browser_daemon::{
    stage_and_verify_upload, ActionEnvelope, AuditLedger, CanonicalPublishReceipt, DaemonError,
    HitlApproval, HitlGate, NonceReplayStore, PeerCred, ProfileId, ProfileRegistry,
    PublishReceiptVerifier, SessionTable, SingletonLockStatus,
};
use aprender_cdp::TargetId;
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
    std::env::temp_dir().join(format!("apr-daemon-{tag}-{ns}"))
}

#[test]
fn profile_registry_enforces_1_profile_1_proc_1_cgroup_and_stale_lock_recovery() {
    let mut reg = ProfileRegistry::new(PathBuf::from("/var/lib/apr-browser/profiles"));
    assert!(ProfileId::parse("unknown").is_err());

    let (cfg, slice) = reg.launch_spec(ProfileId::Coursera, true).expect("spec");
    assert_eq!(slice, "apr-browser-coursera.slice");
    assert!(cfg
        .build_args()
        .expect("args")
        .contains(&"--remote-debugging-pipe".to_string()));

    // #10193 R2: /tmp user_data_dir must be rejected by launch_spec.
    let tmp_base = unique_tmp_dir("prof");
    let tmp_reg = ProfileRegistry::new(tmp_base.clone());
    assert!(matches!(
        tmp_reg.launch_spec(ProfileId::Coursera, true),
        Err(DaemonError::InvalidProfile(_))
    ));

    reg.register_proc(ProfileId::Coursera, 4242)
        .expect("first proc");
    assert!(matches!(
        reg.register_proc(ProfileId::Coursera, 9999),
        Err(DaemonError::ProfileBusy(_))
    ));

    let pdir = tmp_reg.profile_dir(ProfileId::Coursera);
    std::fs::create_dir_all(&pdir).expect("mkdir");
    std::fs::write(pdir.join("SingletonLock"), "lambda-4242").expect("write lock");

    assert_eq!(
        ProfileRegistry::recover_singleton_lock(&pdir, |pid| pid == 4242).expect("live"),
        SingletonLockStatus::LiveProcess { pid: 4242 }
    );
    assert_eq!(
        ProfileRegistry::recover_singleton_lock(&pdir, |_| false).expect("stale"),
        SingletonLockStatus::StaleRecovered { stale_pid: 4242 }
    );
    assert_eq!(
        ProfileRegistry::recover_singleton_lock(&pdir, |_| false).expect("absent"),
        SingletonLockStatus::Absent
    );
    let _ = std::fs::remove_dir_all(&tmp_base);
}

#[test]
fn session_table_blocks_cross_profile_target_and_peer_spoofing() {
    let mut reg = ProfileRegistry::new(PathBuf::from("/var/lib/apr-browser/profiles"));
    reg.register_proc(ProfileId::Coursera, 100)
        .expect("coursera");
    reg.register_proc(ProfileId::Dev, 101).expect("dev");
    let t_coursera = TargetId("tgt-coursera-1".to_string());
    let t_dev = TargetId("tgt-dev-1".to_string());
    reg.bind_target(ProfileId::Coursera, t_coursera.clone())
        .expect("bind");
    reg.bind_target(ProfileId::Dev, t_dev.clone())
        .expect("bind");

    let mut sessions = SessionTable::new();
    let peer_a = PeerCred {
        uid: 1000,
        pid: 500,
    };
    let peer_b = PeerCred {
        uid: 1001,
        pid: 501,
    };
    let sess = sessions.open_session(peer_a, ProfileId::Coursera);

    assert_eq!(
        sessions
            .authorize_target(&sess.id, peer_a, &t_coursera, &reg)
            .expect("allowed"),
        ProfileId::Coursera
    );
    assert!(matches!(
        sessions.authorize_target(&sess.id, peer_a, &t_dev, &reg),
        Err(DaemonError::CrossProfileDenied(_))
    ));
    assert!(matches!(
        sessions.authorize_target(&sess.id, peer_b, &t_coursera, &reg),
        Err(DaemonError::CrossProfileDenied(_))
    ));
    assert!(sessions.should_deliver_event(&sess.id, ProfileId::Coursera));
    assert!(!sessions.should_deliver_event(&sess.id, ProfileId::Dev));
}

#[test]
fn hitl_gate_enforces_non_self_approval_digest_and_expiry() {
    let env = ActionEnvelope {
        tool: "browser_click".to_string(),
        target_ref: "e12".to_string(),
        origin: "https://www.coursera.org".to_string(),
        payload_digest: sha256_hex(b"click-publish"),
        epoch: 3,
        expiry: 2000,
    };
    let digest = env.digest_sha256();

    let self_approval = HitlApproval {
        requester_uid: 1000,
        approver_uid: 1000,
        envelope_digest: digest.clone(),
    };
    assert_eq!(
        HitlGate::verify(&env, &self_approval, 1500),
        Err(DaemonError::SelfApprovalDenied { uid: 1000 })
    );

    let valid = HitlApproval {
        requester_uid: 1000,
        approver_uid: 2000,
        envelope_digest: digest,
    };
    assert!(HitlGate::verify(&env, &valid, 1500).is_ok());
    assert!(matches!(
        HitlGate::verify(&env, &valid, 2001),
        Err(DaemonError::HitlInvalid(_))
    ));
}

#[test]
fn ed25519_publish_receipt_blocks_replay_tamper_and_upload_toctou() {
    let tmp = unique_tmp_dir("receipt");
    let nonce_path = tmp.join("used_nonces.txt");
    let mut store = NonceReplayStore::open(nonce_path).expect("open store");

    let signing_key = SigningKey::from_bytes(&[7u8; 32]);
    let mut verifier = PublishReceiptVerifier::new();
    verifier.add_trusted_issuer("noah-ed25519-2027", signing_key.verifying_key());

    let content = b"verified-mp4-stream-bytes";
    let content_hash = sha256_hex(content);
    let receipt = CanonicalPublishReceipt {
        v: 1,
        issuer_key_id: "noah-ed25519-2027".to_string(),
        profile: "coursera".to_string(),
        action: "publish".to_string(),
        course_id: "c4-databricks".to_string(),
        lesson_id: "23-GVOWk".to_string(),
        item_id: "item-99".to_string(),
        content_sha256: content_hash.clone(),
        envelope_digest: sha256_hex(b"env-99"),
        iat: 1000,
        exp: 4600,
        nonce128: "0123456789abcdef0123456789abcdef".to_string(),
    };
    let sig = signing_key.sign(&receipt.canonical_bytes()).to_bytes();

    // First use succeeds.
    verifier
        .verify_and_consume(&receipt, &sig, "item-99", 2000, &mut store)
        .expect("valid receipt");

    // Replay is rejected with E_RECEIPT_REPLAY.
    assert!(matches!(
        verifier.verify_and_consume(&receipt, &sig, "item-99", 2001, &mut store),
        Err(DaemonError::ReceiptReplay { .. })
    ));

    // Tampered item_id breaks signature.
    let mut tampered = receipt;
    tampered.nonce128 = "fedcba9876543210fedcba9876543210".to_string();
    assert!(matches!(
        verifier.verify_and_consume(&tampered, &sig, "item-99", 2001, &mut store),
        Err(DaemonError::ReceiptInvalid(_))
    ));

    // Streaming upload staging rejects TOCTOU mismatch and accepts matching bytes.
    std::fs::create_dir_all(&tmp).expect("mkdir");
    let src_file = tmp.join("film.mp4");
    std::fs::write(&src_file, content).expect("write src");
    let staged = stage_and_verify_upload(&src_file, &tmp.join("stage"), &content_hash)
        .expect("verified stage");
    assert!(staged.exists());
    assert!(matches!(
        stage_and_verify_upload(&src_file, &tmp.join("stage"), &sha256_hex(b"wrong")),
        Err(DaemonError::UploadHashMismatch { .. })
    ));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn audit_ledger_detects_tampering() {
    let mut ledger = AuditLedger::new();
    ledger.append(1000, "coursera", "navigate https://www.coursera.org");
    ledger.append(1001, "coursera", "publish item-99");
    ledger.verify_chain().expect("intact chain");

    ledger.entries_mut()[0].action = "tampered".to_string();
    assert!(matches!(
        ledger.verify_chain(),
        Err(DaemonError::AuditTampered(_))
    ));
}

#[test]
fn canonical_hashing_rejects_delimiter_injection_second_preimages() {
    // 1. ActionEnvelope: shifting "|ref=x" between `tool` and `target_ref` must not collide.
    let env_a = ActionEnvelope {
        tool: "click|ref=x".to_string(),
        target_ref: "y".to_string(),
        origin: "https://www.coursera.org".to_string(),
        payload_digest: sha256_hex(b"payload"),
        epoch: 7,
        expiry: 2000,
    };
    let env_b = ActionEnvelope {
        tool: "click".to_string(),
        target_ref: "x|ref=y".to_string(),
        origin: "https://www.coursera.org".to_string(),
        payload_digest: sha256_hex(b"payload"),
        epoch: 7,
        expiry: 2000,
    };
    assert_ne!(env_a.digest_sha256(), env_b.digest_sha256());

    // Also test exact boundary shift where the old `tool={}|ref={}` format collided identically:
    // `tool = "click|ref=x", target_ref = ""` vs `tool = "click", target_ref = "x"`.
    let env_exact_a = ActionEnvelope {
        tool: "click|ref=x".to_string(),
        target_ref: String::new(),
        origin: "https://www.coursera.org".to_string(),
        payload_digest: sha256_hex(b"payload"),
        epoch: 7,
        expiry: 2000,
    };
    let env_exact_b = ActionEnvelope {
        tool: "click".to_string(),
        target_ref: "x".to_string(),
        origin: "https://www.coursera.org".to_string(),
        payload_digest: sha256_hex(b"payload"),
        epoch: 7,
        expiry: 2000,
    };
    assert_ne!(env_exact_a.digest_sha256(), env_exact_b.digest_sha256());

    // 2. CanonicalPublishReceipt: injecting "\nlesson_id=L2" in `course_id` vs separate fields
    // must produce distinct canonical bytes AND fail Ed25519 signature verification across receipts.
    let tmp = unique_tmp_dir("delim-receipt");
    let mut store = NonceReplayStore::open(tmp.join("used_nonces.txt")).expect("open store");
    let signing_key = SigningKey::from_bytes(&[9u8; 32]);
    let mut verifier = PublishReceiptVerifier::new();
    verifier.add_trusted_issuer("noah-ed25519-2027", signing_key.verifying_key());

    let receipt_injected = CanonicalPublishReceipt {
        v: 1,
        issuer_key_id: "noah-ed25519-2027".to_string(),
        profile: "coursera".to_string(),
        action: "publish".to_string(),
        course_id: "C1\nlesson_id=L2".to_string(),
        lesson_id: "L3".to_string(),
        item_id: "item-1".to_string(),
        content_sha256: sha256_hex(b"video-bytes"),
        envelope_digest: sha256_hex(b"env-1"),
        iat: 1000,
        exp: 4600,
        nonce128: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string(),
    };
    let receipt_separate = CanonicalPublishReceipt {
        course_id: "C1".to_string(),
        lesson_id: "L2\nlesson_id=L3".to_string(),
        ..receipt_injected.clone()
    };
    assert_ne!(
        receipt_injected.canonical_bytes(),
        receipt_separate.canonical_bytes()
    );

    let sig_injected = signing_key
        .sign(&receipt_injected.canonical_bytes())
        .to_bytes();
    assert!(matches!(
        verifier.verify_and_consume(&receipt_separate, &sig_injected, "item-1", 2000, &mut store),
        Err(DaemonError::ReceiptInvalid(_))
    ));
    verifier
        .verify_and_consume(&receipt_injected, &sig_injected, "item-1", 2000, &mut store)
        .expect("valid signature over original receipt");
    let _ = std::fs::remove_dir_all(&tmp);

    // 3. AuditLedger: shifting "|act" between `profile` and `action` must produce distinct hashes.
    let mut ledger_a = AuditLedger::new();
    ledger_a.append(1000, "coursera|act", "publish");
    let mut ledger_b = AuditLedger::new();
    ledger_b.append(1000, "coursera", "act|publish");
    assert_ne!(
        ledger_a.entries()[0].entry_hash,
        ledger_b.entries()[0].entry_hash
    );
}
