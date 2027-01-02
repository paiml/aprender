//! Single owning turn state machine with monotonic epoch fencing,
//! explicit `Idle -> Active -> Completed -> Idle` lifecycle, unresolved
//! intent tracking, and non-silent stale-completion routing.

use std::collections::BTreeSet;
use std::fmt;

/// Why the turn actor entered [`TurnActorState::Poisoned`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoisonReason {
    /// Crash recovery detected one or more `ToolIntent`s without terminal `ToolOutcome`s.
    UnreconciledToolIntents {
        /// All tool call IDs requiring explicit operator reconciliation.
        tool_call_ids: Vec<String>,
    },
    /// Active turn was interrupted or panicked.
    Interrupted(String),
}

impl fmt::Display for PoisonReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnreconciledToolIntents { tool_call_ids } => {
                write!(f, "unreconciled tool intents {tool_call_ids:?}")
            }
            Self::Interrupted(msg) => write!(f, "interrupted: {msg}"),
        }
    }
}

/// Current lifecycle state of the single turn owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnActorState {
    /// Quiescent between turns; `/model` switches and new turns are allowed.
    Idle,
    /// A turn is actively executing under `epoch`.
    Active {
        /// Monotonically increasing fencing epoch.
        epoch: u64,
        /// Monotonically increasing turn identifier.
        turn_id: u64,
    },
    /// Turn finished cleanly; awaiting transition back to `Idle`.
    Completed {
        /// Completed epoch.
        epoch: u64,
        /// Completed turn ID.
        turn_id: u64,
    },
    /// Turn requires explicit reconciliation before any new tool execution.
    Poisoned {
        /// Epoch of the poisoned turn.
        epoch: u64,
        /// Turn ID of the poisoned turn.
        turn_id: u64,
        /// Structured poison reason.
        reason: PoisonReason,
    },
}

/// Verdict when a background task attempts to commit a stream/UI event for `epoch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitVerdict {
    /// Event belongs to the active epoch and may mutate state.
    Accepted,
    /// Event came from a superseded, finished, or poisoned epoch; dropped atomically.
    StaleDropped,
}

/// Routing decision for a tool completion arriving with `epoch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionRoute {
    /// Completion belongs to the active epoch and resolved a pending intent.
    ActiveAccepted,
    /// Completion arrived on the active epoch for an unknown or already-completed `tool_call_id`.
    UnknownOrDuplicateRejected,
    /// Late completion from a non-active epoch: MUST be recorded as `StaleToolOutcome`.
    RecordStaleAudit {
        /// Original epoch of the late completion.
        original_epoch: u64,
    },
}

/// Errors returned by [`TurnActor`] lifecycle transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnActorError {
    /// Cannot start a new turn while another turn is active or unreturned.
    AlreadyActive {
        /// Active epoch.
        epoch: u64,
    },
    /// Turn actor is poisoned and requires explicit reconciliation.
    Poisoned(PoisonReason),
    /// Operation requires an active turn, but actor is `Idle` or `Completed`.
    NotActive,
    /// Operation requires quiescent `Idle` state with synced WAL (or `Completed`/`Poisoned` for transition).
    NotQuiescent,
    /// `register_intent` received a duplicate `tool_call_id` for the active turn.
    DuplicateIntent(String),
    /// `TurnEnd` attempted while one or more `ToolIntent`s are unresolved.
    UnresolvedIntents(Vec<String>),
    /// Epoch did not match the currently active turn.
    StaleEpoch {
        /// Expected active epoch.
        expected: u64,
        /// Caller-supplied epoch.
        got: u64,
    },
    /// Monotonic epoch or turn ID counter overflowed `u64::MAX`.
    CounterOverflow {
        /// Name of the counter that overflowed (`"epoch"` or `"turn_id"`).
        kind: &'static str,
    },
}

impl fmt::Display for TurnActorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyActive { epoch } => {
                write!(f, "turn already active at epoch {epoch}")
            }
            Self::Poisoned(reason) => write!(f, "turn actor poisoned: {reason}"),
            Self::NotActive => write!(f, "operation requires an active turn"),
            Self::NotQuiescent => {
                write!(f, "operation requires quiescent Idle state with synced WAL")
            }
            Self::DuplicateIntent(id) => write!(f, "duplicate tool intent '{id}'"),
            Self::UnresolvedIntents(ids) => {
                write!(f, "cannot finish turn with unresolved intents: {ids:?}")
            }
            Self::StaleEpoch { expected, got } => {
                write!(f, "stale epoch {got} (active epoch is {expected})")
            }
            Self::CounterOverflow { kind } => {
                write!(f, "monotonic {kind} counter overflowed u64::MAX")
            }
        }
    }
}

impl std::error::Error for TurnActorError {}

/// Single owning session turn state machine (intentionally non-`Clone`).
#[derive(Debug)]
pub struct TurnActor {
    next_epoch: u64,
    next_turn_id: u64,
    state: TurnActorState,
    pending_intents: BTreeSet<String>,
}

impl Default for TurnActor {
    fn default() -> Self {
        Self::new()
    }
}

impl TurnActor {
    /// Create a fresh idle turn actor.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_epoch: 1,
            next_turn_id: 1,
            state: TurnActorState::Idle,
            pending_intents: BTreeSet::new(),
        }
    }

    /// Restore a turn actor from a recovered WAL; enters `Poisoned` immediately if
    /// any `ToolIntent` lacked a terminal `ToolOutcome`. Fails closed on counter overflow.
    pub fn from_recovered(
        last_epoch: u64,
        last_turn_id: u64,
        interrupted_tool_ids: &[String],
    ) -> Result<Self, TurnActorError> {
        let next_epoch =
            last_epoch.checked_add(1).ok_or(TurnActorError::CounterOverflow { kind: "epoch" })?;
        let next_turn_id = last_turn_id
            .checked_add(1)
            .ok_or(TurnActorError::CounterOverflow { kind: "turn_id" })?;
        if !interrupted_tool_ids.is_empty() {
            let pending_intents: BTreeSet<String> = interrupted_tool_ids.iter().cloned().collect();
            let tool_call_ids: Vec<String> = pending_intents.iter().cloned().collect();
            return Ok(Self {
                next_epoch,
                next_turn_id,
                state: TurnActorState::Poisoned {
                    epoch: last_epoch,
                    turn_id: last_turn_id,
                    reason: PoisonReason::UnreconciledToolIntents { tool_call_ids },
                },
                pending_intents,
            });
        }
        Ok(Self {
            next_epoch,
            next_turn_id,
            state: TurnActorState::Idle,
            pending_intents: BTreeSet::new(),
        })
    }

    /// Inspect current actor state.
    #[must_use]
    pub const fn state(&self) -> &TurnActorState {
        &self.state
    }

    /// Inspect all currently unresolved tool call IDs in deterministic order.
    #[must_use]
    pub const fn pending_intents(&self) -> &BTreeSet<String> {
        &self.pending_intents
    }

    /// Number of currently unresolved tool intents.
    #[must_use]
    pub fn pending_intent_count(&self) -> usize {
        self.pending_intents.len()
    }

    /// Start a new turn, returning `(epoch, turn_id)`.
    pub fn begin_turn(&mut self) -> Result<(u64, u64), TurnActorError> {
        match &self.state {
            TurnActorState::Idle => {
                let epoch = self.next_epoch;
                let turn_id = self.next_turn_id;
                let new_next_epoch = self
                    .next_epoch
                    .checked_add(1)
                    .ok_or(TurnActorError::CounterOverflow { kind: "epoch" })?;
                let new_next_turn_id = self
                    .next_turn_id
                    .checked_add(1)
                    .ok_or(TurnActorError::CounterOverflow { kind: "turn_id" })?;
                self.next_epoch = new_next_epoch;
                self.next_turn_id = new_next_turn_id;
                self.state = TurnActorState::Active { epoch, turn_id };
                Ok((epoch, turn_id))
            }
            TurnActorState::Active { epoch, .. } | TurnActorState::Completed { epoch, .. } => {
                Err(TurnActorError::AlreadyActive { epoch: *epoch })
            }
            TurnActorState::Poisoned { reason, .. } => {
                Err(TurnActorError::Poisoned(reason.clone()))
            }
        }
    }

    /// Register a committed `ToolIntent` for the active epoch.
    pub fn register_intent(
        &mut self,
        epoch: u64,
        tool_call_id: impl Into<String>,
    ) -> Result<(), TurnActorError> {
        match &self.state {
            TurnActorState::Active { epoch: active, .. } if *active == epoch => {
                let id = tool_call_id.into();
                if !self.pending_intents.insert(id.clone()) {
                    return Err(TurnActorError::DuplicateIntent(id));
                }
                Ok(())
            }
            TurnActorState::Active { epoch: active, .. } => {
                Err(TurnActorError::StaleEpoch { expected: *active, got: epoch })
            }
            TurnActorState::Poisoned { reason, .. } => {
                Err(TurnActorError::Poisoned(reason.clone()))
            }
            TurnActorState::Idle | TurnActorState::Completed { .. } => {
                Err(TurnActorError::NotActive)
            }
        }
    }

    /// Route a tool completion: active-epoch completions for pending intents resolve them;
    /// unknown or already-completed active-epoch IDs are rejected; stale-epoch completions
    /// return [`CompletionRoute::RecordStaleAudit`] so they are durably audited as
    /// `StaleToolOutcome` instead of silently vanishing.
    #[must_use]
    pub fn complete_intent(&mut self, epoch: u64, tool_call_id: &str) -> CompletionRoute {
        match self.state {
            TurnActorState::Active { epoch: active, .. } if active == epoch => {
                if self.pending_intents.remove(tool_call_id) {
                    CompletionRoute::ActiveAccepted
                } else {
                    CompletionRoute::UnknownOrDuplicateRejected
                }
            }
            _ => CompletionRoute::RecordStaleAudit { original_epoch: epoch },
        }
    }

    /// Gate a state mutation or UI/stream commit against the active epoch.
    #[must_use]
    pub fn commit_event(&self, epoch: u64) -> CommitVerdict {
        match self.state {
            TurnActorState::Active { epoch: active, .. } if active == epoch => {
                CommitVerdict::Accepted
            }
            _ => CommitVerdict::StaleDropped,
        }
    }

    /// Complete the active turn (`Active -> Completed`); fails closed if any intent
    /// is still unresolved.
    pub fn complete_turn(&mut self, epoch: u64) -> Result<(), TurnActorError> {
        match &self.state {
            TurnActorState::Active { epoch: active, turn_id } if *active == epoch => {
                if !self.pending_intents.is_empty() {
                    return Err(TurnActorError::UnresolvedIntents(
                        self.pending_intents.iter().cloned().collect(),
                    ));
                }
                self.state = TurnActorState::Completed { epoch: *active, turn_id: *turn_id };
                Ok(())
            }
            TurnActorState::Active { epoch: active, .. } => {
                Err(TurnActorError::StaleEpoch { expected: *active, got: epoch })
            }
            TurnActorState::Poisoned { reason, .. } => {
                Err(TurnActorError::Poisoned(reason.clone()))
            }
            TurnActorState::Idle | TurnActorState::Completed { .. } => {
                Err(TurnActorError::NotActive)
            }
        }
    }

    /// Transition a finished turn back to `Idle` (`Completed -> Idle`).
    pub fn return_to_idle(&mut self) -> Result<(), TurnActorError> {
        match &self.state {
            TurnActorState::Completed { .. } => {
                self.state = TurnActorState::Idle;
                Ok(())
            }
            TurnActorState::Poisoned { reason, .. } => {
                Err(TurnActorError::Poisoned(reason.clone()))
            }
            TurnActorState::Idle | TurnActorState::Active { .. } => {
                Err(TurnActorError::NotQuiescent)
            }
        }
    }

    /// Mark an interrupted or panicked active turn as `Poisoned`.
    pub fn poison_turn(&mut self, epoch: u64, reason: PoisonReason) -> Result<(), TurnActorError> {
        match &self.state {
            TurnActorState::Active { epoch: active, turn_id } if *active == epoch => {
                self.state = TurnActorState::Poisoned { epoch: *active, turn_id: *turn_id, reason };
                Ok(())
            }
            TurnActorState::Active { epoch: active, .. } => {
                Err(TurnActorError::StaleEpoch { expected: *active, got: epoch })
            }
            TurnActorState::Poisoned { reason: existing, .. } => {
                Err(TurnActorError::Poisoned(existing.clone()))
            }
            TurnActorState::Idle | TurnActorState::Completed { .. } => {
                Err(TurnActorError::NotActive)
            }
        }
    }

    /// Explicitly reconcile a poisoned turn and return to `Idle`.
    pub fn reconcile(&mut self) -> Result<(), TurnActorError> {
        match self.state {
            TurnActorState::Poisoned { .. } => {
                self.pending_intents.clear();
                self.state = TurnActorState::Idle;
                Ok(())
            }
            _ => Err(TurnActorError::NotQuiescent),
        }
    }

    /// Verify the actor is quiescent (`Idle`), has 0 pending intents, and WAL is
    /// synced before performing a `/model` switch.
    pub fn allow_model_switch(&self, wal_synced: bool) -> Result<(), TurnActorError> {
        if let TurnActorState::Poisoned { reason, .. } = &self.state {
            return Err(TurnActorError::Poisoned(reason.clone()));
        }
        if self.state == TurnActorState::Idle && self.pending_intents.is_empty() && wal_synced {
            Ok(())
        } else {
            Err(TurnActorError::NotQuiescent)
        }
    }
}

#[cfg(test)]
#[path = "turn_actor_tests.rs"]
mod tests;
