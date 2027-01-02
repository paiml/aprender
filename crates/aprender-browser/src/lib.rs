#![forbid(unsafe_code)]
//! Sovereign pure-Rust browser automation core (`APR-BROWSER-001`).

pub mod a11y;
pub mod egress;
pub mod nav;
pub mod occlusion;
pub mod policy;
pub mod redactor;

use thiserror::Error;

/// Top-level errors returned by `aprender-browser` core guards.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum BrowserError {
    /// Action denied by `BrowserPolicy::evaluate`.
    #[error("E_POLICY_DENIED: {0}")]
    PolicyDenied(policy::DenyReason),
    /// Element reference belongs to a prior navigation epoch.
    #[error("E_STALE_REF: expected epoch {expected}, got {got}")]
    StaleRef {
        /// Current document navigation epoch.
        expected: u64,
        /// Stale epoch supplied by caller.
        got: u64,
    },
    /// Click target is hidden, zero-opacity, off-viewport, or occluded by another node.
    #[error("E_OCCLUDED: {0}")]
    Occluded(String),
    /// Caller attempted to echo an untrusted browser data nonce back into an action.
    #[error("E_UNTRUSTED_ECHO: untrusted browser data nonce echoed into outbound action")]
    UntrustedEcho,
    /// Input URL could not be parsed.
    #[error("E_INVALID_URL: {0}")]
    InvalidUrl(String),
    /// Dynamic secret rejected (too short or invalid).
    #[error("E_INVALID_SECRET: {0}")]
    InvalidSecret(String),
}

pub use a11y::{prune_a11y_tree, A11yBudget, A11yNode, PrunedA11yTree};
pub use egress::{EgressAction, FetchEgressGate, PausedRequest, TargetKind};
pub use nav::{ElementRef, NavState};
pub use occlusion::{verify_clickable_target, BoxModel, Viewport, MIN_CLICKABLE_OPACITY};
pub use policy::{
    is_loopback_host, ActionCtx, ActionKind, BrowserPolicy, DenyReason, PolicyDecision,
    ProfileKind, Scheme, WebMcpToolClass,
};
pub use redactor::{CanonicalRedactor, RedactedHeader};
