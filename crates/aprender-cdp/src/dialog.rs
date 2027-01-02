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

/// Complete result of `navigate_racing_dialog`, preserving any interleaved CDP
/// messages (such as `Fetch.requestPaused` or other-session events) received
/// before the navigation resolved.
#[derive(Debug, Clone, PartialEq)]
pub struct NavigateResult {
    /// Terminal outcome of the navigation race.
    pub outcome: NavigateOutcome,
    /// Interleaved CDP messages observed in arrival order (never silently dropped).
    pub interleaved: Vec<CdpMessage>,
}

/// Send `Page.navigate` and race its response against `Page.javascriptDialogOpening`
/// and `timeout` using `tokio::select!`, preserving all interleaved CDP messages.
pub async fn navigate_racing_dialog<T: CdpTransport>(
    transport: &mut T,
    cmd_id: u64,
    url: &str,
    session_id: Option<SessionId>,
    timeout: Duration,
) -> Result<NavigateResult, TransportError> {
    let mut interleaved = Vec::new();
    let outcome =
        navigate_racing_dialog_with_handler(transport, cmd_id, url, session_id, timeout, |msg| {
            interleaved.push(msg);
            None
        })
        .await?;
    Ok(NavigateResult {
        outcome,
        interleaved,
    })
}

/// Send `Page.navigate` and race its response against `Page.javascriptDialogOpening`
/// and `timeout`, invoking `on_interleaved` for every non-matching CDP message.
///
/// If `on_interleaved` returns `Some(cmd)` (e.g., `Fetch.continueRequest` or
/// `Fetch.failRequest` from `FetchEgressGate`), that command is sent immediately on
/// `transport` within the same deadline so `Fetch.enable` cannot deadlock navigation.
pub async fn navigate_racing_dialog_with_handler<T, F>(
    transport: &mut T,
    cmd_id: u64,
    url: &str,
    session_id: Option<SessionId>,
    timeout: Duration,
    mut on_interleaved: F,
) -> Result<NavigateOutcome, TransportError>
where
    T: CdpTransport,
    F: FnMut(CdpMessage) -> Option<CdpCommand>,
{
    let expected_session = session_id.clone();
    let cmd = CdpCommand::page_navigate(cmd_id, url, session_id);

    let deadline = tokio::time::sleep(timeout);
    tokio::pin!(deadline);

    let send_res = tokio::select! {
        biased;
        () = &mut deadline => return Ok(NavigateOutcome::TimedOut),
        res = transport.send(&cmd) => res,
    };
    send_res?;

    loop {
        tokio::select! {
            biased;
            () = &mut deadline => {
                return Ok(NavigateOutcome::TimedOut);
            }
            msg = transport.recv() => {
                match msg? {
                    CdpMessage::Response(resp)
                        if resp.id == cmd_id && resp.session_id == expected_session =>
                    {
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
                    other => {
                        if let Some(reply_cmd) = on_interleaved(other) {
                            let reply_res = tokio::select! {
                                biased;
                                () = &mut deadline => return Ok(NavigateOutcome::TimedOut),
                                res = transport.send(&reply_cmd) => res,
                            };
                            reply_res?;
                        }
                    }
                }
            }
        }
    }
}
