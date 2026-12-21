//! Typed MVU event context and declarative subscriptions (`EventCx<M>`, `Subscription<M>`).

/// Upper bound (ms) per clock step so tab stalls never burst unboundedly or halt timers.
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
    #[must_use]
    pub const fn new() -> Self {
        Self {
            messages: Vec::new(),
        }
    }

    pub fn emit(&mut self, msg: M) {
        self.messages.push(msg);
    }

    pub fn take(&mut self) -> Vec<M> {
        std::mem::take(&mut self.messages)
    }
}

/// Declarative time/frame subscriptions produced by `State::subscriptions`.
#[derive(Default)]
pub enum Subscription<M> {
    #[default]
    None,
    Batch(Vec<Self>),
    EveryMs {
        interval_ms: u64,
        on_tick: fn(u64) -> M,
    },
    SimTick {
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
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_ms: None,
            elapsed_ms: 0.0,
        }
    }

    /// Advance to `now_ms` and emit due messages into `cx` (clamped to `MAX_SUBSCRIPTION_STEP_MS`).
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
        let prev = self.elapsed_ms;
        let next = prev + dt;
        self.elapsed_ms = next;
        eval_subscription(sub, prev, next, dt, cx);
    }
}

fn eval_every_ms<M>(
    interval_ms: u64,
    on_tick: fn(u64) -> M,
    prev: f64,
    next: f64,
    dt: f64,
    cx: &mut EventCx<M>,
) {
    if interval_ms == 0 || dt <= 0.0 {
        return;
    }
    let step = interval_ms as f64;
    let prev_bucket = (prev / step).floor() as u64;
    let next_bucket = (next / step).floor() as u64;
    for k in (prev_bucket + 1)..=next_bucket {
        cx.emit(on_tick(k.saturating_mul(interval_ms)));
    }
}

fn eval_subscription<M>(sub: &Subscription<M>, prev: f64, next: f64, dt: f64, cx: &mut EventCx<M>) {
    match sub {
        Subscription::None => {}
        Subscription::Batch(subs) => subs
            .iter()
            .for_each(|s| eval_subscription(s, prev, next, dt, cx)),
        Subscription::SimTick { on_frame } if dt > 0.0 => cx.emit(on_frame(dt)),
        Subscription::SimTick { .. } => {}
        Subscription::EveryMs {
            interval_ms,
            on_tick,
        } => eval_every_ms(*interval_ms, *on_tick, prev, next, dt, cx),
    }
}

#[cfg(test)]
#[path = "subscription_tests.rs"]
mod tests;
