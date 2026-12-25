//! Model-View-Update core of Presentar, small enough for a WASM page.
//!
//! [`MvuApp`] is the application, [`MvuController`] the only place that passes messages to it, and
//! [`Subscription`] says when time sends one. Without features the crate has no dependencies. The
//! feature `digest` adds a deterministic BLAKE3 digest of the state to every step.

pub mod mvu;
pub mod state_hash;
pub mod subscription;

pub use mvu::{MvuApp, MvuController, MvuError, MvuStep, MAX_MVU_REENTRY};
pub use state_hash::StateNode;
pub use subscription::{EventCx, Subscription, SubscriptionClock, MAX_SUBSCRIPTION_STEP_MS};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
