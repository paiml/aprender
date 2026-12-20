//! Typed MVU event context and declarative subscriptions (`EventCx<M>`, `Subscription<M>`).

/// Upper bound (ms) applied to a single clock step so tab stalls never burst unboundedly
/// or permanently halt subscription timers.
pub const MAX_SUBSCRIPTION_STEP_MS: f64 = 1_000.0;

/// Typed collector for messages emitted during an event or subscription step.
#[derive(Debug)]
pub struct EventCx<M> {
    messages: Vec<M>,
}

impl<M> Default for EventCx<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M> EventCx<M> {
    /// Create an empty event context.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            messages: Vec::new(),
        }
    }

    /// Enqueue a typed message for dispatch.
    pub fn emit(&mut self, msg: M) {
        self.messages.push(msg);
    }

    /// Drain all emitted messages in FIFO order.
    pub fn take(&mut self) -> Vec<M> {
        std::mem::take(&mut self.messages)
    }
}

/// Declarative time/frame subscriptions produced by `State::subscriptions`.
#[derive(Default)]
pub enum Subscription<M> {
    /// No active subscription.
    #[default]
    None,
    /// Combine multiple subscriptions.
    Batch(Vec<Self>),
    /// Emit a message every `interval_ms` of clamped logical time (`interval_ms == 0` is a no-op).
    EveryMs {
        /// Period in milliseconds (must be > 0 to fire).
        interval_ms: u64,
        /// Maps the logical tick timestamp (ms) into a typed message.
        on_tick: fn(u64) -> M,
    },
    /// Emit a message on every positive-dt frame tick with the clamped delta in milliseconds.
    SimTick {
        /// Maps the clamped frame delta (ms) into a typed message.
        on_frame: fn(f64) -> M,
    },
}

/// Monotone, stall-clamped clock driving [`Subscription`] evaluation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SubscriptionClock {
    last_ms: Option<f64>,
    elapsed_ms: f64,
}

impl SubscriptionClock {
    /// Create a fresh clock with no observed timestamp.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_ms: None,
            elapsed_ms: 0.0,
        }
    }

    /// Advance the clock to `now_ms` and emit due subscription messages into `cx`.
    ///
    /// Non-finite (`NaN`/`±Inf`) or backwards timestamps are ignored without corrupting state.
    /// Single-step deltas are clamped to [`MAX_SUBSCRIPTION_STEP_MS`].
    pub fn step<M>(&mut self, sub: &Subscription<M>, now_ms: f64, cx: &mut EventCx<M>) {
        if !now_ms.is_finite() {
            return;
        }
        let Some(last) = self.last_ms else {
            self.last_ms = Some(now_ms);
            return;
        };
        if now_ms < last {
            return;
        }
        let dt = (now_ms - last).min(MAX_SUBSCRIPTION_STEP_MS);
        self.last_ms = Some(now_ms);
        let prev_elapsed = self.elapsed_ms;
        let next_elapsed = prev_elapsed + dt;
        self.elapsed_ms = next_elapsed;
        eval_subscription(sub, prev_elapsed, next_elapsed, dt, cx);
    }
}

fn eval_subscription<M>(
    sub: &Subscription<M>,
    prev_elapsed: f64,
    next_elapsed: f64,
    dt: f64,
    cx: &mut EventCx<M>,
) {
    match sub {
        Subscription::None => {}
        Subscription::Batch(subs) => {
            for child in subs {
                eval_subscription(child, prev_elapsed, next_elapsed, dt, cx);
            }
        }
        Subscription::SimTick { on_frame } => {
            if dt > 0.0 {
                cx.emit(on_frame(dt));
            }
        }
        Subscription::EveryMs {
            interval_ms,
            on_tick,
        } => {
            if *interval_ms == 0 || dt <= 0.0 {
                return;
            }
            let step = *interval_ms as f64;
            let prev_bucket = (prev_elapsed / step).floor() as u64;
            let next_bucket = (next_elapsed / step).floor() as u64;
            for k in (prev_bucket + 1)..=next_bucket {
                cx.emit(on_tick(k.saturating_mul(*interval_ms)));
            }
        }
    }
}

#[cfg(test)]
#[path = "subscription_tests.rs"]
mod tests;
