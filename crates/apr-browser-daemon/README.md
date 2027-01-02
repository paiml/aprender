# apr-browser-daemon

Sovereign per-profile browser broker (`APR-BROWSER-001` Track A PR-2/3, `#![forbid(unsafe_code)]`, `publish = false`).

Part of the [aprender](https://github.com/paiml/aprender) monorepo.

## Security Invariants
- **1-Profile = 1-Process = 1-Cgroup (`profile`)**: Strict `ProfileId` allowlist (`dev`, `trends`, `coursera`, `linkedin`, `bluesky`), dedicated `apr-browser-<profile>.slice`, `0700` profile directory enforcement, and stale-`SingletonLock` PID recovery.
- **Unforgeable Sessions (`session`)**: 128-bit random `DaemonSessionId` bound to Unix socket `PeerCred { uid, pid }` and pinned to one `ProfileId`; denies cross-profile `TargetId` access and filters cross-profile `targetCreated` events (`E_CROSS_PROFILE_DENIED`).
- **Non-Self HITL (`hitl`)**: Enforces `approver_uid != requester_uid` (`E_SELF_APPROVAL_DENIED`), SHA256 canonical envelope digest binding, and expiry validation.
- **Ed25519 `PUBLISH FREE` Receipts (`receipt`)**: Canonical JSON signing payload, compiled-in `issuer_key_id` public key allowlist (never embedded key / `alg:none`), `fsync`'d `used_nonces` replay table (`E_RECEIPT_REPLAY`), and streaming-hash sealed temp-file verification (zero upload TOCTOU).
- **Hash-Chained Audit Ledger (`audit`)**: Append-only SHA256 `prev_hash` chain with tamper detection.
