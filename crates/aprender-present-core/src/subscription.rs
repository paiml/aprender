//! Typed MVU subscriptions for timers and animation frames.
/// Maximum interval ticks emitted in a single `collect_messages` step.
pub const MAX_TICKS_PER_STEP: u64 = 1024;
/// Declarative subscription producing typed messages from external clocks.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum Subscription<M> {
    /// No active subscription.
    #[default]
    None,
    /// Composite batch of subscriptions evaluated in order.
    Batch(Vec<Self>),
    /// Periodic timer firing every `period_ms` milliseconds (`> 0`).
    Interval {
        id: u64,
        period_ms: u32,
        on_tick: fn(u64) -> M,
    },
    /// Animation-frame subscription firing on each render frame timestamp.
    AnimationFrame { id: u64, on_frame: fn(f64) -> M },
}
impl<M> Subscription<M> {
    /// Construct a validated periodic interval subscription (`period_ms > 0`).
    pub fn interval(id: u64, period_ms: u32, on_tick: fn(u64) -> M) -> Result<Self, &'static str> {
        (period_ms > 0)
            .then_some(Self::Interval {
                id,
                period_ms,
                on_tick,
            })
            .ok_or("period_ms must be > 0")
    }
    /// Construct an animation-frame subscription.
    #[must_use]
    pub const fn animation_frame(id: u64, on_frame: fn(f64) -> M) -> Self {
        Self::AnimationFrame { id, on_frame }
    }
    /// Combine subscriptions, dropping `None` entries and collapsing singletons.
    #[must_use]
    pub fn batch(subs: impl IntoIterator<Item = Self>) -> Self {
        let mut flat = Vec::new();
        for s in subs {
            match s {
                Self::None => {}
                Self::Batch(v) => flat.extend(v),
                o => flat.push(o),
            }
        }
        match flat.len() {
            0 => Self::None,
            1 => flat.pop().unwrap_or(Self::None),
            _ => Self::Batch(flat),
        }
    }
    /// Collect all messages fired over `(prev_ms, now_ms]` and optional `frame_ms`.
    pub fn collect_messages(
        &self,
        prev_ms: u64,
        now_ms: u64,
        frame_ms: Option<f64>,
    ) -> Result<Vec<M>, &'static str> {
        if now_ms < prev_ms {
            return Err("monotonic time violation");
        }
        if frame_ms.is_some_and(|t| !t.is_finite() || t < 0.0) {
            return Err("invalid frame timestamp");
        }
        let mut out = Vec::new();
        self.collect_into(prev_ms, now_ms, frame_ms, &mut out)?;
        Ok(out)
    }
    fn collect_into(
        &self,
        prev: u64,
        now: u64,
        frame: Option<f64>,
        out: &mut Vec<M>,
    ) -> Result<(), &'static str> {
        match self {
            Self::None => Ok(()),
            Self::Batch(v) => v
                .iter()
                .try_for_each(|s| s.collect_into(prev, now, frame, out)),
            Self::Interval { period_ms: 0, .. } => Err("period_ms must be > 0"),
            Self::Interval {
                period_ms, on_tick, ..
            } => {
                let (p, last) = (u64::from(*period_ms), now / u64::from(*period_ms));
                if let Some(first) = (prev / p).checked_add(1).filter(|&f| last >= f) {
                    if last - first + 1 > MAX_TICKS_PER_STEP {
                        return Err("tick burst exceeds cap");
                    }
                    out.extend((first..=last).map(|k| on_tick(k * p)));
                }
                Ok(())
            }
            Self::AnimationFrame { on_frame, .. } => {
                if let Some(t) = frame {
                    out.push(on_frame(t));
                }
                Ok(())
            }
        }
    }
}
#[cfg(test)]
#[path = "subscription_tests.rs"]
mod tests;
