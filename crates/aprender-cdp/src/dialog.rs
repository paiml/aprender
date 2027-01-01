//! Load-time JavaScript dialog race resolver (`BR-006`).
//!
//! Uses `tokio::select!` to race `Page.navigate`'s command response against an
//! inbound `Page.javascriptDialogOpening` event and a hard timeout so a page
//! firing `alert()` during load never deadlocks navigation.

use crate::protocol::{CdpCommand, CdpMessage, CdpResponse, SessionId};
use crate::transport::{CdpTransport, TransportError};
use std::time::Duration;

/// Parsed `Page.javascriptDialogOpening` event payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialogEvent {
    /// Dialog type (`alert`, `confirm`, `prompt`, `beforeunload`).
    pub dialog_type: String,
    /// Raw message text (caller MUST redact via `CanonicalRedactor` before logging).
    pub message: String,
    /// Originating page URL.
    pub url: String,
}

/// Terminal outcome of `navigate_racing_dialog`.
#[derive(Debug, Clone, PartialEq)]
pub enum NavigateOutcome {
    /// `Page.navigate` completed normally with its response frame.
    Navigated(CdpResponse),
    /// A load-time JS dialog interrupted `Page.navigate` and was captured cleanly.
    DialogOpened(DialogEvent),
    /// Neither navigation nor a dialog completed within the deadline.
    TimedOut,
}

/// Send `Page.navigate` and race its response against `Page.javascriptDialogOpening`
/// and `timeout` using `tokio::select!`.
pub async fn navigate_racing_dialog<T: CdpTransport>(
    transport: &mut T,
    cmd_id: u64,
    url: &str,
    session_id: Option<SessionId>,
    timeout: Duration,
) -> Result<NavigateOutcome, TransportError> {
    let expected_session = session_id.clone();
    let cmd = CdpCommand::page_navigate(cmd_id, url, session_id);
    transport.send(&cmd).await?;

    let deadline = tokio::time::sleep(timeout);
    tokio::pin!(deadline);

    loop {
        tokio::select! {
            biased;
            () = &mut deadline => {
                return Ok(NavigateOutcome::TimedOut);
            }
            msg = transport.recv() => {
                match msg? {
                    CdpMessage::Response(resp) if resp.id == cmd_id => {
                        if let Some(err) = resp.error {
                            return Err(TransportError::CdpError {
                                code: err.code,
                                message: err.message,
                            });
                        }
                        return Ok(NavigateOutcome::Navigated(resp));
                    }
                    CdpMessage::Event(ev)
                        if ev.method == "Page.javascriptDialogOpening"
                            && ev.session_id == expected_session =>
                    {
                        let dialog_type = ev.params.get("type")
                            .and_then(|v| v.as_str())
                            .unwrap_or("alert")
                            .to_string();
                        let message = ev.params.get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let ev_url = ev.params.get("url")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        return Ok(NavigateOutcome::DialogOpened(DialogEvent {
                            dialog_type,
                            message,
                            url: ev_url,
                        }));
                    }
                    CdpMessage::Response(_) | CdpMessage::Event(_) => {}
                }
            }
        }
    }
}
