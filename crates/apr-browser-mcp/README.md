# apr-browser-mcp

12-tool sovereign browser MCP server (`APR-BROWSER-001` Track A PR-3/3, `#![forbid(unsafe_code)]`, `publish = false`).

Part of the [aprender](https://github.com/paiml/aprender) monorepo.

## 12 Canonical MCP Browser Tools
1. `browser_open_session`
2. `browser_goto`
3. `browser_a11y_snapshot`
4. `browser_click`
5. `browser_type`
6. `browser_screenshot`
7. `browser_handle_dialog`
8. `browser_upload_file`
9. `browser_publish`
10. `browser_eval`
11. `browser_webmcp_call`
12. `browser_audit_log`

## Security Guarantees
- **Zero-Plaintext Credential Injection (`keyring`)**: `OriginKeyedKeyring` resolves `(origin, credential_ref)` strictly by exact canonical origin, registers the secret in `CanonicalRedactor::register_tab_secret`, and returns `{ typed_chars }` only.
- **Anti-Clickjacking & SPA Safety (`dispatcher`)**: `browser_click` enforces `NavState::validate_ref` (`E_STALE_REF`) and `verify_clickable_target` (`E_OCCLUDED`).
- **Policy, Nonce Barrier & Ed25519 Receipts**: `browser_eval` is structurally blocked on authenticated profiles; `browser_goto`/`browser_type` refuse `<untrusted_browser_data>` nonce echoes; `browser_publish` verifies Ed25519 receipts + `fsync`'d `used_nonces` replay store (`E_RECEIPT_REPLAY`) and appends to the hash-chained `AuditLedger`.
