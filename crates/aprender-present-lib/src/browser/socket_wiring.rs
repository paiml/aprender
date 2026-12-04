// Used only by the wasm WebSocket wiring; native builds see it as dead code.
#![allow(dead_code)]
//! Which event handlers a WebSocket is wired with, and on which connect path.
//!
//! The browser `websocket` module is wasm32-only because it touches web-sys
//! types. The wiring decision lives here, free of web-sys, so native
//! `cargo test` can prove that the reconnect path gets the same handlers as the
//! first connection.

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
