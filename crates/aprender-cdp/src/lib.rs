#![forbid(unsafe_code)]
//! Canonical Chrome DevTools Protocol (CDP) transport for `aprender-browser` and `probar`.
//!
//! Primary transport is `--remote-debugging-pipe` (NUL-delimited JSON-RPC 2.0 over fd 3/4),
//! eliminating TCP port listeners, `DevToolsActivePort` races, and DNS-rebinding vectors.

pub mod chrome_args;
pub mod dialog;
pub mod protocol;
pub mod transport;

pub use chrome_args::{ChromeLaunchConfig, ChromeSwitchError};
pub use dialog::{
    navigate_racing_dialog, navigate_racing_dialog_with_handler, DialogEvent, NavigateOutcome,
    NavigateResult,
};
pub use protocol::{
    BackendNodeId, CdpCommand, CdpErrorObject, CdpEvent, CdpMessage, CdpResponse, NodeId,
    RemoteObjectId, SessionId, TargetId,
};
pub use transport::{
    CdpTransport, PipeTransport, TcpFallbackConfig, TransportError, MAX_CDP_FRAME_BYTES,
    MAX_CONSECUTIVE_EMPTY_FRAMES,
};
