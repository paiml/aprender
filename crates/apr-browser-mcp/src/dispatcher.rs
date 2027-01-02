//! Sovereign 12-tool MCP browser dispatcher wiring `aprender-browser`,
//! `apr-browser-daemon`, and `OriginKeyedKeyring`.

use crate::keyring::{CredentialStore, OriginKeyedKeyring};
use crate::McpBrowserError;
use apr_browser_daemon::{
    stage_and_verify_upload, AuditEntry, AuditLedger, CanonicalPublishReceipt, DaemonSession,
    NonceReplayStore, PeerCred, ProfileId, ProfileRegistry, PublishReceiptVerifier, SessionTable,
};
use aprender_browser::{
    prune_a11y_tree, verify_clickable_target, A11yBudget, A11yNode, ActionKind, BoxModel,
    BrowserError, BrowserPolicy, CanonicalRedactor, ElementRef, NavState, PolicyDecision,
    PrunedA11yTree, Viewport,
};
use aprender_cdp::BackendNodeId;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Input for `browser_type` (either direct text or zero-plaintext keyring reference).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeInput {
    /// Direct non-secret text (checked against untrusted nonce echo barrier).
    Plaintext(String),
    /// Keyring credential reference (e.g., `"coursera/password"`), resolved by exact origin.
    CredentialRef(String),
}

/// Sanitized output of `browser_type` (NEVER contains the typed secret).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypedResult {
    /// Number of Unicode scalar characters typed.
    pub typed_chars: usize,
}

/// Parameters for anti-clickjacking `browser_click`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClickRequest {
    /// Epoch-pinned element reference.
    pub elem_ref: ElementRef,
    /// Bounding box from `DOM.getBoxModel`.
    pub box_model: BoxModel,
    /// Topmost node returned by `DOM.getNodeForLocation(center)`.
    pub hit_node_id: Option<BackendNodeId>,
    /// Active viewport rectangle.
    pub viewport: Viewport,
    /// Computed CSS opacity (`0.0..=1.0`).
    pub opacity: f64,
    /// Computed visibility flag.
    pub visible: bool,
}

/// Verified click coordinates returned by `browser_click`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClickResult {
    /// Verified X click coordinate.
    pub x: f64,
    /// Verified Y click coordinate.
    pub y: f64,
}

/// Single `[eN]` overlay annotation on a viewport-only screenshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenshotOverlay {
    /// Short label (`"e1"`, `"e2"`, ...).
    pub label: String,
    /// Stable backend node ID.
    pub backend_node_id: BackendNodeId,
    /// Viewport-relative bounding box.
    pub box_model: BoxModel,
}

/// Viewport-only annotated screenshot metadata with explicit scale factor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenshotResult {
    /// Explicit CSS-to-pixel scale factor so overlays and coordinates never desync.
    pub scale_factor: f64,
    /// Active viewport dimensions.
    pub viewport: Viewport,
    /// Annotated interactive element overlays (`[e1..eN]`).
    pub overlays: Vec<ScreenshotOverlay>,
}

/// Request payload for `browser_publish`.
#[derive(Debug, Clone)]
pub struct PublishRequest {
    /// Expected Coursera item ID.
    pub expected_item_id: String,
    /// Canonical receipt payload.
    pub receipt: CanonicalPublishReceipt,
    /// 64-byte Ed25519 signature over `receipt.canonical_bytes()`.
    pub signature_bytes: [u8; 64],
    /// Current UTC UNIX timestamp (seconds).
    pub now_unix_secs: u64,
}

/// Stateful sovereign browser MCP server enforcing all `APR-BROWSER-001` security guards.
#[derive(Debug)]
pub struct BrowserMcpServer {
    /// Per-profile Chrome process registry.
    pub profiles: ProfileRegistry,
    /// Peer-bound session table.
    pub sessions: SessionTable,
    /// Active security policy.
    pub policy: BrowserPolicy,
    /// SPA-safe navigation epoch tracker.
    pub nav: NavState,
    /// Canonical secret redactor & untrusted-nonce tracker.
    pub redactor: CanonicalRedactor,
    /// Ed25519 `PUBLISH FREE` receipt verifier.
    pub receipts: PublishReceiptVerifier,
    /// Durable `fsync` nonce replay store.
    pub nonces: NonceReplayStore,
    /// Hash-chained audit ledger.
    pub audit: AuditLedger,
    /// Origin-keyed zero-plaintext credential keyring.
    pub keyring: OriginKeyedKeyring,
    nonce_counter: u64,
}

impl BrowserMcpServer {
    /// Construct a new sovereign browser MCP server.
    #[must_use]
    pub fn new(
        profiles: ProfileRegistry,
        policy: BrowserPolicy,
        receipts: PublishReceiptVerifier,
        nonces: NonceReplayStore,
        keyring: OriginKeyedKeyring,
    ) -> Self {
        Self {
            profiles,
            sessions: SessionTable::new(),
            policy,
            nav: NavState::new(),
            redactor: CanonicalRedactor::new(),
            receipts,
            nonces,
            audit: AuditLedger::new(),
            keyring,
            nonce_counter: 0,
        }
    }

    /// Tool 1: `browser_open_session`
    pub fn open_session(
        &mut self,
        peer: PeerCred,
        profile_name: &str,
        ts_unix: u64,
    ) -> Result<DaemonSession, McpBrowserError> {
        let profile = ProfileId::parse(profile_name)?;
        let session = self.sessions.open_session(peer, profile);
        self.audit
            .append(ts_unix, profile.as_str(), "browser_open_session");
        Ok(session)
    }

    /// Tool 2: `browser_goto`
    pub fn goto(
        &mut self,
        profile: ProfileId,
        raw_url: &str,
        ts_unix: u64,
    ) -> Result<u64, McpBrowserError> {
        self.redactor.reject_untrusted_echo(raw_url)?;
        if let PolicyDecision::Deny(reason) =
            self.policy
                .evaluate_url(profile.security_kind(), ActionKind::Navigate, raw_url)
        {
            return Err(BrowserError::PolicyDenied(reason).into());
        }
        let epoch = self.nav.on_frame_navigated(raw_url, &self.redactor);
        let safe_url = self.redactor.redact_url(raw_url);
        self.audit.append(
            ts_unix,
            profile.as_str(),
            format!("browser_goto {safe_url}"),
        );
        Ok(epoch)
    }

    /// Tool 3: `browser_a11y_snapshot`
    pub fn a11y_snapshot(
        &mut self,
        nodes: Vec<A11yNode>,
        budget: A11yBudget,
    ) -> (PrunedA11yTree, String) {
        let mut pruned = prune_a11y_tree(nodes, budget);
        for node in &mut pruned.nodes {
            node.name = self.redactor.redact_text(&node.name);
        }
        self.nonce_counter = self.nonce_counter.saturating_add(1);
        let summary = format!(
            "nodes={} truncated={}",
            pruned.nodes.len(),
            pruned.truncated
        );
        let (_nonce, wrapped) = self.redactor.wrap_untrusted(&summary, self.nonce_counter);
        (pruned, wrapped)
    }

    /// Tool 4: `browser_click`
    pub fn click(
        &mut self,
        profile: ProfileId,
        req: ClickRequest,
        ts_unix: u64,
    ) -> Result<ClickResult, McpBrowserError> {
        self.nav.validate_ref(req.elem_ref)?;
        let (x, y) = verify_clickable_target(
            req.box_model,
            req.hit_node_id,
            req.elem_ref.backend_node_id,
            req.viewport,
            req.opacity,
            req.visible,
        )?;
        self.audit.append(
            ts_unix,
            profile.as_str(),
            format!("browser_click node={}", req.elem_ref.backend_node_id.0),
        );
        Ok(ClickResult { x, y })
    }

    /// Tool 5: `browser_type` (zero-plaintext origin-keyed credential injection).
    pub fn type_into(
        &mut self,
        profile: ProfileId,
        elem_ref: ElementRef,
        canonical_origin: &str,
        input: TypeInput,
        ts_unix: u64,
    ) -> Result<TypedResult, McpBrowserError> {
        self.nav.validate_ref(elem_ref)?;
        let typed_chars = match input {
            TypeInput::Plaintext(text) => {
                self.redactor.reject_untrusted_echo(&text)?;
                text.chars().count()
            }
            TypeInput::CredentialRef(key_name) => {
                let secret = self
                    .keyring
                    .resolve_for_origin(canonical_origin, &key_name)?;
                self.redactor.register_tab_secret(&secret)?;
                secret.chars().count()
            }
        };
        self.audit.append(
            ts_unix,
            profile.as_str(),
            format!(
                "browser_type node={} chars={typed_chars}",
                elem_ref.backend_node_id.0
            ),
        );
        Ok(TypedResult { typed_chars })
    }

    /// Tool 6: `browser_screenshot`
    #[must_use]
    pub fn screenshot(
        viewport: Viewport,
        scale_factor: f64,
        overlays: Vec<ScreenshotOverlay>,
    ) -> ScreenshotResult {
        ScreenshotResult {
            scale_factor,
            viewport,
            overlays,
        }
    }

    /// Tool 7: `browser_handle_dialog`
    pub fn handle_dialog(
        &mut self,
        profile: ProfileId,
        raw_message: &str,
        accept: bool,
        ts_unix: u64,
    ) -> String {
        let redacted = self.redactor.redact_text(raw_message);
        self.audit.append(
            ts_unix,
            profile.as_str(),
            format!("browser_handle_dialog accept={accept}"),
        );
        redacted
    }

    /// Tool 8: `browser_upload_file`
    pub fn upload_file(
        &mut self,
        profile: ProfileId,
        src_path: &Path,
        staging_dir: &Path,
        expected_sha256: &str,
        ts_unix: u64,
    ) -> Result<PathBuf, McpBrowserError> {
        let staged = stage_and_verify_upload(src_path, staging_dir, expected_sha256)?;
        self.audit.append(
            ts_unix,
            profile.as_str(),
            format!("browser_upload_file sha256={expected_sha256}"),
        );
        Ok(staged)
    }

    /// Tool 9: `browser_publish`
    pub fn publish(
        &mut self,
        profile: ProfileId,
        req: &PublishRequest,
    ) -> Result<(), McpBrowserError> {
        self.receipts.verify_and_consume(
            &req.receipt,
            &req.signature_bytes,
            &req.expected_item_id,
            req.now_unix_secs,
            &mut self.nonces,
        )?;
        self.audit.append(
            req.now_unix_secs,
            profile.as_str(),
            format!("browser_publish item={}", req.expected_item_id),
        );
        Ok(())
    }

    /// Tool 10: `browser_eval` (structurally impossible on `Authenticated` profiles).
    pub fn eval_js(
        &mut self,
        profile: ProfileId,
        current_url: &str,
        ts_unix: u64,
    ) -> Result<(), McpBrowserError> {
        if let PolicyDecision::Deny(reason) =
            self.policy
                .evaluate_url(profile.security_kind(), ActionKind::EvalJs, current_url)
        {
            return Err(BrowserError::PolicyDenied(reason).into());
        }
        self.audit.append(ts_unix, profile.as_str(), "browser_eval");
        Ok(())
    }

    /// Tool 11: `browser_webmcp_call`
    pub fn webmcp_call(
        &mut self,
        profile: ProfileId,
        tool_name: &str,
        ts_unix: u64,
    ) -> Result<(), McpBrowserError> {
        if let PolicyDecision::Deny(reason) = self.policy.evaluate_webmcp_tool(tool_name) {
            return Err(BrowserError::PolicyDenied(reason).into());
        }
        self.audit.append(
            ts_unix,
            profile.as_str(),
            format!("browser_webmcp_call tool={tool_name}"),
        );
        Ok(())
    }

    /// Tool 12: `browser_audit_log`
    pub fn audit_log(&self) -> Result<&[AuditEntry], McpBrowserError> {
        self.audit.verify_chain()?;
        Ok(self.audit.entries())
    }
}
