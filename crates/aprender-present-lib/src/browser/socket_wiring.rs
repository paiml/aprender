// Used only by the wasm WebSocket wiring; native builds see it as dead code.
#![allow(dead_code)]
//! Which event handlers a WebSocket is wired with, and on which connect path.
//!
//! The browser `websocket` module is wasm32-only because it touches web-sys
//! types. The handler list lives here, free of web-sys. Native `cargo test`
//! checks that `handler_plan` returns the same four handlers for both connect
//! paths, and that `websocket.rs` calls `wire` with each path's `ConnectPath`.
//! It does not run the live wasm wiring, so it cannot prove that a socket
//! gets its handlers at runtime.

/// Event handler attached to a socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SocketHandler {
    Open,
    Message,
    Error,
    Close,
}

/// Which connect path is wiring a socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConnectPath {
    /// First connection from `WebSocketClient::connect`.
    Initial,
    /// Replacement socket created by the reconnect timer.
    Reconnect,
}

/// Handlers to attach for a connect path. Both paths wire the same four.
pub(crate) fn handler_plan(_path: ConnectPath) -> [SocketHandler; 4] {
    [
        SocketHandler::Open,
        SocketHandler::Message,
        SocketHandler::Error,
        SocketHandler::Close,
    ]
}

/// What a socket's close event means for the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CloseOutcome {
    /// Clean close, or the client asked to disconnect. Schedule nothing.
    Disconnected,
    /// Unexpected unclean close with retries left. Schedule a replacement.
    Reconnect,
    /// Unexpected unclean close with no retries left.
    Failed,
}

/// Decide what a close event means.
///
/// `intentional` is set by `disconnect()` and `Drop`. The browser reports a
/// socket closed while still `CONNECTING` as unclean, so without this flag an
/// intentional disconnect would schedule another reconnect.
pub(crate) fn close_outcome(
    was_clean: bool,
    intentional: bool,
    should_reconnect: bool,
) -> CloseOutcome {
    if was_clean || intentional {
        CloseOutcome::Disconnected
    } else if should_reconnect {
        CloseOutcome::Reconnect
    } else {
        CloseOutcome::Failed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // An intentional disconnect is not a failure. The browser can report such
    // a close as unclean when the socket was still CONNECTING, and retries may
    // still be allowed.
    #[test]
    fn test_intentional_unclean_close_does_not_reconnect() {
        assert_eq!(
            close_outcome(false, true, true),
            CloseOutcome::Disconnected,
            "an intentional disconnect must never schedule a reconnect"
        );
    }

    #[test]
    fn test_unintentional_unclean_close_reconnects_while_retries_remain() {
        assert_eq!(close_outcome(false, false, true), CloseOutcome::Reconnect);
    }

    #[test]
    fn test_unintentional_unclean_close_fails_when_retries_exhausted() {
        assert_eq!(close_outcome(false, false, false), CloseOutcome::Failed);
    }

    #[test]
    fn test_clean_close_is_disconnected_either_way() {
        assert_eq!(close_outcome(true, false, true), CloseOutcome::Disconnected);
        assert_eq!(close_outcome(true, true, true), CloseOutcome::Disconnected);
    }

    // The reconnect path must wire the same four handlers as the first connect.
    #[test]
    fn test_reconnect_wires_all_four_handlers() {
        let plan = handler_plan(ConnectPath::Reconnect);
        for expected in [
            SocketHandler::Open,
            SocketHandler::Message,
            SocketHandler::Error,
            SocketHandler::Close,
        ] {
            assert_eq!(
                plan.iter().filter(|h| **h == expected).count(),
                1,
                "reconnect plan must wire {expected:?} exactly once"
            );
        }
    }

    #[test]
    fn test_reconnect_plan_matches_initial_plan() {
        assert_eq!(
            handler_plan(ConnectPath::Reconnect),
            handler_plan(ConnectPath::Initial)
        );
    }

    // `handler_plan` ignores its argument, so the plan tests above cannot see
    // a reconnect path that stops calling `wire`. The wasm-only websocket
    // module is not compiled natively, so this guard reads its source and
    // requires both connect paths to call `wire` with their own ConnectPath.
    #[test]
    fn test_reconnect_closure_calls_same_wire_as_connect() {
        const SRC: &str = include_str!("websocket.rs");
        assert!(
            SRC.contains("self.wiring().wire(&ws, ConnectPath::Initial);"),
            "connect() must wire the first socket with ConnectPath::Initial"
        );
        assert!(
            SRC.contains("wiring_clone.wire(&new_ws, ConnectPath::Reconnect);"),
            "the reconnect closure must wire the replacement socket with ConnectPath::Reconnect"
        );
    }
}
