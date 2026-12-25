//! Canonical pure-Rust MVU contract (`MvuApp`) and FIFO virtual-clock sequencer (`MvuController`).

use crate::state_hash::StateNode;
#[cfg(feature = "digest")]
use crate::state_hash::{hash_state_node, StateDigest, StateHashError};
use crate::subscription::{EventCx, Subscription, SubscriptionClock};
use std::collections::VecDeque;
use std::fmt;

/// Hard upper bound on synchronous FIFO command re-entry steps per dispatch/tick.
pub const MAX_MVU_REENTRY: usize = 64;

/// Fail-closed error returned by [`MvuController`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MvuError {
    #[cfg(feature = "digest")]
    StateHash(StateHashError),
    ReentryLimitExceeded {
        limit: usize,
    },
}

#[cfg(feature = "digest")]
impl From<StateHashError> for MvuError {
    fn from(err: StateHashError) -> Self {
        Self::StateHash(err)
    }
}

impl fmt::Display for MvuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(feature = "digest")]
            Self::StateHash(e) => write!(f, "{e}"),
            Self::ReentryLimitExceeded { limit } => {
                write!(f, "MVU re-entry queue exceeded limit of {limit} steps")
            }
        }
    }
}

impl std::error::Error for MvuError {}

/// One committed step in a deterministic FIFO [`MvuController`] trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MvuStep<M> {
    pub seq: u64,
    pub msg: M,
    #[cfg(feature = "digest")]
    pub digest: StateDigest,
}

/// Canonical pure-Rust Model-View-Update application trait.
pub trait MvuApp {
    type Msg: Clone + PartialEq + fmt::Debug + Send;
    fn update(&mut self, msg: Self::Msg) -> Vec<Self::Msg>;
    fn subscriptions(&self) -> Subscription<Self::Msg> {
        Subscription::None
    }
    fn state_node(&self) -> StateNode;
}

/// Sole FIFO virtual-clock sequencer for an [`MvuApp`].
#[derive(Debug)]
pub struct MvuController<A: MvuApp> {
    app: A,
    clock: SubscriptionClock,
    queue: VecDeque<A::Msg>,
    seq: u64,
}

impl<A: MvuApp> MvuController<A> {
    #[must_use]
    pub const fn new(app: A) -> Self {
        Self {
            app,
            clock: SubscriptionClock::new(),
            queue: VecDeque::new(),
            seq: 0,
        }
    }

    #[must_use]
    pub const fn app(&self) -> &A {
        &self.app
    }

    #[must_use]
    pub const fn seq(&self) -> u64 {
        self.seq
    }

    #[cfg(feature = "digest")]
    pub fn digest(&self) -> Result<StateDigest, MvuError> {
        Ok(hash_state_node(&self.app.state_node())?)
    }

    pub fn dispatch(&mut self, msg: A::Msg) -> Result<Vec<MvuStep<A::Msg>>, MvuError> {
        self.queue.push_back(msg);
        self.drain()
    }

    pub fn tick(&mut self, now_ms: f64) -> Result<Vec<MvuStep<A::Msg>>, MvuError> {
        let mut cx = EventCx::new();
        let sub = self.app.subscriptions();
        self.clock.step(&sub, now_ms, &mut cx);
        self.queue.extend(cx.take());
        self.drain()
    }

    fn drain(&mut self) -> Result<Vec<MvuStep<A::Msg>>, MvuError> {
        let mut steps = Vec::new();
        while let Some(msg) = self.queue.pop_front() {
            if steps.len() >= MAX_MVU_REENTRY {
                self.queue.clear();
                return Err(MvuError::ReentryLimitExceeded {
                    limit: MAX_MVU_REENTRY,
                });
            }
            let follow_ups = self.app.update(msg.clone());
            self.queue.extend(follow_ups);
            #[cfg(feature = "digest")]
            let digest = match self.digest() {
                Ok(d) => d,
                Err(err) => {
                    self.queue.clear();
                    return Err(err);
                }
            };
            self.seq = self.seq.saturating_add(1);
            steps.push(MvuStep {
                seq: self.seq,
                msg,
                #[cfg(feature = "digest")]
                digest,
            });
        }
        Ok(steps)
    }
}

#[cfg(test)]
#[path = "mvu_tests.rs"]
mod tests;
