//! Training job lifecycle state machine and cache-padded cooperative interrupter.

use core::fmt;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::JobStatus::{
    Cancelled, Cancelling, Failed, Planned, Queued, Running, Succeeded, Validating,
};
use crate::{CachePadded, JobStatus};

/// Exhaustive table of legal [`JobStatus`] lifecycle transitions.
pub const ALLOWED_TRANSITIONS: &[(JobStatus, JobStatus)] = &[
    (Validating, Planned),
    (Validating, Failed),
    (Validating, Cancelled),
    (Planned, Queued),
    (Planned, Failed),
    (Planned, Cancelled),
    (Queued, Running),
    (Queued, Failed),
    (Queued, Cancelled),
    (Running, Cancelling),
    (Running, Succeeded),
    (Running, Failed),
    (Running, Cancelled),
    (Cancelling, Cancelled),
    (Cancelling, Failed),
];

/// Error returned when an illegal [`JobStatus`] transition is attempted.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TransitionError {
    pub from: JobStatus,
    pub to: JobStatus,
}

impl fmt::Display for TransitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "illegal transition {:?} -> {:?}", self.from, self.to)
    }
}

impl std::error::Error for TransitionError {}

impl JobStatus {
    /// All eight lifecycle states in canonical order.
    pub const ALL: [Self; 8] = [
        Validating, Planned, Queued, Running, Cancelling, Succeeded, Failed, Cancelled,
    ];

    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Succeeded | Failed | Cancelled)
    }

    #[must_use]
    pub fn can_transition_to(self, next: Self) -> bool {
        ALLOWED_TRANSITIONS
            .iter()
            .any(|&(from, to)| from == self && to == next)
    }

    /// Validates `self -> next`, returning `Ok(next)` when legal.
    ///
    /// # Errors
    /// Returns [`TransitionError`] when `self -> next` is not in [`ALLOWED_TRANSITIONS`].
    pub fn transition(self, next: Self) -> Result<Self, TransitionError> {
        if self.can_transition_to(next) {
            Ok(next)
        } else {
            Err(TransitionError {
                from: self,
                to: next,
            })
        }
    }

    /// Maps the 8 internal lifecycle states to the 6 OpenAI fine-tuning status strings.
    #[must_use]
    pub const fn openai_status(self) -> &'static str {
        match self {
            Validating => "validating_files",
            Planned | Queued => "queued",
            Running | Cancelling => "running",
            Succeeded => "succeeded",
            Failed => "failed",
            Cancelled => "cancelled",
        }
    }
}

/// Stateful wrapper enforcing [`ALLOWED_TRANSITIONS`] on a job's [`JobStatus`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct JobStateMachine {
    current: JobStatus,
}

impl Default for JobStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl JobStateMachine {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            current: Validating,
        }
    }
    #[must_use]
    pub const fn with_status(status: JobStatus) -> Self {
        Self { current: status }
    }
    #[must_use]
    pub const fn status(&self) -> JobStatus {
        self.current
    }
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        self.current.is_terminal()
    }
    /// Advances to `next` if legal; leaves `self` unchanged on error.
    ///
    /// # Errors
    /// Returns [`TransitionError`] when `self.status() -> next` is illegal.
    pub fn transition(&mut self, next: JobStatus) -> Result<JobStatus, TransitionError> {
        let next = self.current.transition(next)?;
        self.current = next;
        Ok(next)
    }
}

/// Cache-padded cooperative cancellation and one-shot checkpoint signaler.
#[derive(Debug)]
pub struct Interrupter {
    stop_requested: CachePadded<AtomicBool>,
    checkpoint_requested: CachePadded<AtomicBool>,
}

impl Default for Interrupter {
    fn default() -> Self {
        Self::new()
    }
}

impl Interrupter {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stop_requested: CachePadded::new(AtomicBool::new(false)),
            checkpoint_requested: CachePadded::new(AtomicBool::new(false)),
        }
    }
    pub fn request_stop(&self) {
        self.stop_requested.store(true, Ordering::Release);
    }
    #[must_use]
    pub fn should_stop(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire)
    }
    pub fn request_checkpoint(&self) {
        self.checkpoint_requested.store(true, Ordering::Release);
    }
    /// Atomically consumes a pending checkpoint request (`swap(false, AcqRel)`).
    #[must_use]
    pub fn take_checkpoint_request(&self) -> bool {
        self.checkpoint_requested.swap(false, Ordering::AcqRel)
    }
    pub fn reset(&self) {
        self.stop_requested.store(false, Ordering::Release);
        self.checkpoint_requested.store(false, Ordering::Release);
    }
}
