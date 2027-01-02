//! Pre-egress `Fetch.enable` gate for redirects, sub-resources, OOPIFs, workers,
//! and service workers (`BR-003` / `BR-003c`), plus belt-and-braces navigation abort.

use crate::nav::NavState;
use crate::policy::{ActionKind, BrowserPolicy, DenyReason, PolicyDecision, ProfileKind};
use crate::redactor::CanonicalRedactor;
use aprender_cdp::{CdpCommand, SessionId};
use serde::{Deserialize, Serialize};

/// Target classification under `Target.setAutoAttach { flatten: true, waitForDebuggerOnStart: true }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TargetKind {
    /// Top-level page document.
    Page,
    /// Out-of-process iframe (OOPIF).
    Iframe,
    /// Dedicated web worker.
    Worker,
    /// Shared worker.
    SharedWorker,
    /// Service worker (`fetch()` interception).
    ServiceWorker,
}

/// Parsed `Fetch.requestPaused` event at `requestStage: "Request"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PausedRequest {
    /// CDP `Fetch.RequestId`.
    pub request_id: String,
    /// Target URL about to be requested (including 302 redirect destination).
    pub url: String,
    /// True iff this is a top-level/frame document navigation vs sub-resource/SW fetch.
    pub is_navigation: bool,
    /// Target kind originating the request.
    pub target_kind: TargetKind,
    /// Optional flattened session ID.
    pub session_id: Option<SessionId>,
}

/// Concrete CDP action emitted by `FetchEgressGate`.
#[derive(Debug, Clone, PartialEq)]
pub enum EgressAction {
    /// Request permitted: emit `Fetch.continueRequest`.
    Continue(CdpCommand),
    /// Request blocked BEFORE egress: emit `Fetch.failRequest("BlockedByClient")`.
    FailBlocked {
        /// CDP `Fetch.failRequest` command.
        command: CdpCommand,
        /// Exact policy denial reason.
        reason: DenyReason,
    },
}

/// Pre-egress `Fetch.enable` policy gate.
#[derive(Debug, Clone)]
pub struct FetchEgressGate {
    profile: ProfileKind,
    policy: BrowserPolicy,
}

impl FetchEgressGate {
    /// Construct a new pre-egress gate bound to a profile and policy.
    #[must_use]
    pub fn new(profile: ProfileKind, policy: BrowserPolicy) -> Self {
        Self { profile, policy }
    }

    /// Evaluate a paused request BEFORE any network bytes leave the browser.
    #[must_use]
    pub fn handle_paused_request(&self, cmd_id: u64, req: &PausedRequest) -> EgressAction {
        let action = if req.is_navigation {
            ActionKind::Navigate
        } else {
            ActionKind::SubresourceFetch
        };
        match self.policy.evaluate_url(self.profile, action, &req.url) {
            PolicyDecision::Allow => EgressAction::Continue(CdpCommand::fetch_continue(
                cmd_id,
                &req.request_id,
                req.session_id.clone(),
            )),
            PolicyDecision::Deny(reason) => EgressAction::FailBlocked {
                command: CdpCommand::fetch_fail_blocked(
                    cmd_id,
                    &req.request_id,
                    req.session_id.clone(),
                ),
                reason,
            },
        }
    }

    /// Belt-and-braces `Page.frameNavigated` check: if a frame somehow landed on a
    /// non-allowlisted URL, bump `nav_state.nav_epoch` (recording the redacted URL)
    /// and emit `[Page.stopLoading, Page.navigate("about:blank")]` with overflow-safe
    /// distinct command IDs. `about:blank` is only recorded in `nav_state` once the
    /// subsequent `Page.frameNavigated("about:blank")` event is actually observed.
    pub fn belt_and_braces_on_frame_navigated(
        &self,
        first_cmd_id: u64,
        landed_url: &str,
        session_id: Option<SessionId>,
        nav_state: &mut NavState,
        redactor: &CanonicalRedactor,
    ) -> Vec<CdpCommand> {
        nav_state.on_frame_navigated(landed_url, redactor);
        match self
            .policy
            .evaluate_url(self.profile, ActionKind::Navigate, landed_url)
        {
            PolicyDecision::Allow => Vec::new(),
            PolicyDecision::Deny(_) => {
                let nav_cmd_id = first_cmd_id.checked_add(1).unwrap_or(1);
                vec![
                    CdpCommand::page_stop_loading(first_cmd_id, session_id.clone()),
                    CdpCommand::page_navigate(nav_cmd_id, "about:blank", session_id),
                ]
            }
        }
    }
}
