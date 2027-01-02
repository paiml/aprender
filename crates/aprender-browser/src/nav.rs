//! SPA-safe navigation epoch tracking (`BR-006`).
//!
//! `nav_epoch` increments on BOTH `Page.frameNavigated` AND
//! `Page.navigatedWithinDocument` (`history.pushState` on SPAs like Coursera/LinkedIn)
//! so stale element refs from a previous SPA route are rejected deterministically.

use crate::redactor::CanonicalRedactor;
use crate::BrowserError;
use aprender_cdp::BackendNodeId;
use serde::{Deserialize, Serialize};

/// Epoch-pinned element reference returned to callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ElementRef {
    /// Stable CDP backend DOM node ID.
    pub backend_node_id: BackendNodeId,
    /// `nav_epoch` active when this reference was minted.
    pub nav_epoch: u64,
}

/// Per-tab navigation epoch state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NavState {
    nav_epoch: u64,
    current_url: String,
}

impl Default for NavState {
    fn default() -> Self {
        Self::new()
    }
}

impl NavState {
    /// Initialize a fresh tab at epoch 0 (`about:blank`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            nav_epoch: 0,
            current_url: "about:blank".to_string(),
        }
    }

    /// Current monotonic navigation epoch.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.nav_epoch
    }

    /// Last observed URL.
    #[must_use]
    pub fn current_url(&self) -> &str {
        &self.current_url
    }

    /// Mint an element ref bound to the current epoch.
    #[must_use]
    pub const fn mint_ref(&self, backend_node_id: BackendNodeId) -> ElementRef {
        ElementRef {
            backend_node_id,
            nav_epoch: self.nav_epoch,
        }
    }

    /// Handle `Page.frameNavigated`: bump epoch and record redacted URL using the tab's redactor.
    pub fn on_frame_navigated(&mut self, url: &str, redactor: &CanonicalRedactor) -> u64 {
        self.nav_epoch = self.nav_epoch.saturating_add(1);
        self.current_url = redactor.redact_url(url);
        self.nav_epoch
    }

    /// Handle `Page.navigatedWithinDocument` (`history.pushState` / hash SPA route):
    /// bump epoch and record redacted URL so prior SPA view refs cannot act on the new route.
    pub fn on_navigated_within_document(&mut self, url: &str, redactor: &CanonicalRedactor) -> u64 {
        self.nav_epoch = self.nav_epoch.saturating_add(1);
        self.current_url = redactor.redact_url(url);
        self.nav_epoch
    }

    /// Verify that `elem_ref` belongs to the active `nav_epoch`, else `E_STALE_REF`.
    pub const fn validate_ref(&self, elem_ref: ElementRef) -> Result<(), BrowserError> {
        if elem_ref.nav_epoch != self.nav_epoch {
            return Err(BrowserError::StaleRef {
                expected: self.nav_epoch,
                got: elem_ref.nav_epoch,
            });
        }
        Ok(())
    }
}
