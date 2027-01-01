#![forbid(unsafe_code)]
//! 12-tool sovereign browser MCP server (`APR-BROWSER-001` Track A PR-3/3).

pub mod dispatcher;
pub mod keyring;
pub mod schema;

use apr_browser_daemon::DaemonError;
use aprender_browser::BrowserError;
use thiserror::Error;

/// Top-level errors returned by the browser MCP dispatcher.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum McpBrowserError {
    /// Policy, stale-ref, occlusion, or untrusted-echo error from `aprender-browser`.
    #[error(transparent)]
    Browser(#[from] BrowserError),
    /// Daemon isolation, HITL, receipt, replay, or audit error from `apr-browser-daemon`.
    #[error(transparent)]
    Daemon(#[from] DaemonError),
    /// Requested credential does not exist for the exact canonical origin.
    #[error(
        "E_CREDENTIAL_ORIGIN_MISMATCH: credential '{key}' not permitted for origin '{origin}'"
    )]
    CredentialOriginMismatch {
        /// Canonical page origin.
        origin: String,
        /// Requested credential key (e.g., `"coursera/password"`).
        key: String,
    },
    /// Unknown MCP tool name.
    #[error("E_UNKNOWN_TOOL: '{0}'")]
    UnknownTool(String),
}

pub use dispatcher::{
    BrowserMcpServer, ClickRequest, ClickResult, PublishRequest, ScreenshotOverlay,
    ScreenshotResult, TypeInput, TypedResult,
};
pub use keyring::{CredentialStore, OriginKeyedKeyring};
pub use schema::{list_browser_tools, McpToolSpec, MCP_BROWSER_TOOL_NAMES};
