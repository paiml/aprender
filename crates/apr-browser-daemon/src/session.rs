//! Unforgeable 128-bit random daemon sessions bound to `peer_cred` and pinned to one profile.

use crate::profile::{ProfileId, ProfileRegistry};
use crate::DaemonError;
use aprender_cdp::TargetId;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;

/// 128-bit cryptographic random session token (32 lowercase hex chars).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DaemonSessionId(pub String);

impl DaemonSessionId {
    /// Mint a fresh 128-bit random session ID.
    #[must_use]
    pub fn generate() -> Self {
        let mut bytes = [0u8; 16];
        rand::rng().fill_bytes(&mut bytes);
        let mut hex = String::with_capacity(32);
        for b in bytes {
            let _ = write!(hex, "{b:02x}");
        }
        Self(hex)
    }
}

/// Unix domain socket peer credentials (`SO_PEERCRED`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PeerCred {
    /// Peer effective user ID.
    pub uid: u32,
    /// Peer process ID.
    pub pid: u32,
}

/// Session pinned at connect time to a single `(PeerCred, ProfileId)` pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonSession {
    /// Unforgeable 128-bit session token.
    pub id: DaemonSessionId,
    /// Peer credential captured at socket accept.
    pub peer: PeerCred,
    /// Single profile this session is permitted to access.
    pub profile: ProfileId,
}

/// Active daemon session table enforcing strict per-profile & peer isolation.
#[derive(Debug, Default)]
pub struct SessionTable {
    sessions: HashMap<DaemonSessionId, DaemonSession>,
}

impl SessionTable {
    /// Create an empty session table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mint and pin a new session for `(peer, profile)`.
    pub fn open_session(&mut self, peer: PeerCred, profile: ProfileId) -> DaemonSession {
        let id = DaemonSessionId::generate();
        let session = DaemonSession {
            id: id.clone(),
            peer,
            profile,
        };
        self.sessions.insert(id, session.clone());
        session
    }

    /// Authorize a command for `session_id` from `caller_peer` targeting `target`.
    ///
    /// Denies forged session IDs, mismatched peer credentials, and foreign-profile targets.
    pub fn authorize_target(
        &self,
        session_id: &DaemonSessionId,
        caller_peer: PeerCred,
        target: &TargetId,
        registry: &ProfileRegistry,
    ) -> Result<ProfileId, DaemonError> {
        let session = self.sessions.get(session_id).ok_or_else(|| {
            DaemonError::CrossProfileDenied("unknown or expired session_id".to_string())
        })?;
        if session.peer != caller_peer {
            return Err(DaemonError::CrossProfileDenied(format!(
                "peer_cred mismatch: session bound to uid={} pid={}, caller uid={} pid={}",
                session.peer.uid, session.peer.pid, caller_peer.uid, caller_peer.pid
            )));
        }
        if !registry.owns_target(session.profile, target) {
            return Err(DaemonError::CrossProfileDenied(format!(
                "target '{}' does not belong to pinned profile '{}'",
                target.0,
                session.profile.as_str()
            )));
        }
        Ok(session.profile)
    }

    /// Return `true` iff a `targetCreated` event for `event_profile` may be delivered
    /// to `session_id` (prevents cross-profile event leaks).
    #[must_use]
    pub fn should_deliver_event(
        &self,
        session_id: &DaemonSessionId,
        event_profile: ProfileId,
    ) -> bool {
        self.sessions
            .get(session_id)
            .is_some_and(|s| s.profile == event_profile)
    }
}
