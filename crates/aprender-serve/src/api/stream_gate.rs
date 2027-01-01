//! Two-phase stream settlement gate (aprender#9981): Phase 1 logical stop
//! silences output; Phase 2 physical KV retirement waits for the matching
//! active batch step to complete (`contracts/apr-serve-cancellation-v1.yaml`).

/// Monotonic generation ticket binding an active batch step to its stream slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamTicket(pub u64);

impl StreamTicket {
    /// Advance to the next strictly monotonic ticket generation, returning `None`
    /// on `u64::MAX` exhaustion so generations never wrap and collide with stale tickets.
    #[must_use]
    pub const fn next(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
}

/// High-level action produced by [`settle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettleAction {
    /// Ticket mismatch or already retired: zero side effects.
    IgnoreStale,
    /// Downstream queue has no credit: defer without dropping or retiring KV.
    DeferBackpressure,
    /// Emit output to the downstream queue and keep KV resident.
    EmitAndContinue,
    /// Emit final output to the downstream queue and retire physical KV.
    EmitAndRetire,
    /// Silence output (Phase 1 stop active) and retire physical KV.
    SilenceAndRetire,
}

/// Side-effect flags returned by [`settle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettleDecision {
    /// Classified settlement action.
    pub action: SettleAction,
    /// Whether to emit the step's output to the downstream stream.
    pub emit_output: bool,
    /// Whether to execute Phase 2 physical KV retirement.
    pub retire_kv: bool,
    /// Whether one unit of bounded stream queue credit is consumed.
    pub consume_credit: bool,
    /// Whether the step is deferred due to bounded queue backpressure.
    pub backpressure: bool,
}

impl SettleDecision {
    /// Construct the canonical decision flags for `action`.
    #[must_use]
    pub const fn from_action(action: SettleAction) -> Self {
        let (emit_output, retire_kv, consume_credit, backpressure) = match action {
            SettleAction::IgnoreStale => (false, false, false, false),
            SettleAction::DeferBackpressure => (false, false, false, true),
            SettleAction::EmitAndContinue => (true, false, true, false),
            SettleAction::EmitAndRetire => (true, true, true, false),
            SettleAction::SilenceAndRetire => (false, true, false, false),
        };
        Self {
            action,
            emit_output,
            retire_kv,
            consume_credit,
            backpressure,
        }
    }
}

/// Pure two-phase settlement predicate for a single completing batch step.
#[must_use]
#[allow(clippy::fn_params_excessive_bools)]
pub const fn settle(
    current_ticket: StreamTicket,
    received_ticket: StreamTicket,
    cancelled: bool,
    remaining: usize,
    final_chunk: bool,
    eos: bool,
    queue_has_room: bool,
) -> SettleDecision {
    let action = if received_ticket.0 != current_ticket.0 {
        SettleAction::IgnoreStale
    } else if cancelled {
        SettleAction::SilenceAndRetire
    } else if !queue_has_room {
        SettleAction::DeferBackpressure
    } else if final_chunk || eos || remaining == 0 {
        SettleAction::EmitAndRetire
    } else {
        SettleAction::EmitAndContinue
    };
    SettleDecision::from_action(action)
}

/// Lifecycle phase of a stream slot under two-phase stop vs. KV retirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatePhase {
    /// Slot is live and emitting on matching completions.
    Active,
    /// Phase 1: logical stop recorded; output silenced awaiting matching step.
    Stopping,
    /// Phase 2: physical KV retired; further settles are fenced as stale.
    Retired,
}

/// Stateful per-slot settlement gate enforcing bounded credit, per-step monotonic
/// ticket fencing, in-flight step tracking, and single physical KV retirement.
///
/// Caller contract for [`SettleAction::DeferBackpressure`]: the gate does not buffer
/// token payloads; when `DeferBackpressure` is returned, `in_flight` stays armed with
/// the same ticket so the caller must retain the pending step output and retry
/// [`Self::on_step_complete`] after [`Self::release_credit`] (or call
/// [`Self::request_stop`] and settle to [`SettleAction::SilenceAndRetire`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSettlementGate {
    in_flight: Option<StreamTicket>,
    next_ticket: Option<StreamTicket>,
    phase: GatePhase,
    queue_capacity: usize,
    queue_in_flight: usize,
    retired_count: usize,
}

impl StreamSettlementGate {
    /// Create an active idle gate whose first step will mint `initial_ticket`, with
    /// bounded downstream `queue_capacity`.
    #[must_use]
    pub const fn new(initial_ticket: StreamTicket, queue_capacity: usize) -> Self {
        Self {
            in_flight: None,
            next_ticket: Some(initial_ticket),
            phase: GatePhase::Active,
            queue_capacity,
            queue_in_flight: 0,
            retired_count: 0,
        }
    }

    /// Ticket of the currently in-flight batch step, or `None` when idle or retired.
    pub const fn active_ticket(&self) -> Option<StreamTicket> {
        self.in_flight
    }

    /// Current lifecycle phase.
    pub const fn phase(&self) -> GatePhase {
        self.phase
    }

    /// Whether a batch step is currently in flight for this slot.
    pub const fn step_in_flight(&self) -> bool {
        self.in_flight.is_some()
    }

    /// Whether the bounded downstream stream queue has room for one more chunk.
    pub const fn queue_has_room(&self) -> bool {
        self.queue_in_flight < self.queue_capacity
    }

    /// Number of unacknowledged chunks currently occupying downstream queue slots.
    pub const fn queue_in_flight(&self) -> usize {
        self.queue_in_flight
    }

    /// Number of physical KV retirements triggered for this slot (invariant: `<= 1`).
    pub const fn retired_count(&self) -> usize {
        self.retired_count
    }

    /// Start a new batch step and mint its strictly monotonic [`StreamTicket`].
    ///
    /// Returns `None` if the gate is no longer [`GatePhase::Active`], a step is already
    /// in flight, or the `u64` ticket space is exhausted (failing closed without wrap).
    pub fn begin_step(&mut self) -> Option<StreamTicket> {
        if self.phase != GatePhase::Active || self.in_flight.is_some() {
            return None;
        }
        let ticket = self.next_ticket?;
        self.in_flight = Some(ticket);
        self.next_ticket = ticket.next();
        Some(ticket)
    }

    /// Record Phase 1 logical stop.
    ///
    /// - When a step is in flight (`in_flight.is_some()`), transitions `Active -> Stopping`
    ///   and returns `false` so physical KV retirement waits for the matching step completion.
    /// - When idle (`in_flight.is_none()`), transitions `Active -> Retired` immediately
    ///   and returns `true` so an idle slot can never strand in `Stopping`.
    /// - Once `Stopping` or `Retired`, this is a no-op returning `false`.
    pub fn request_stop(&mut self) -> bool {
        if self.phase != GatePhase::Active {
            return false;
        }
        if self.in_flight.is_some() {
            self.phase = GatePhase::Stopping;
            false
        } else {
            self.phase = GatePhase::Retired;
            self.retired_count += 1;
            true
        }
    }

    /// Return `count` drained queue slots back to the bounded credit budget.
    pub fn release_credit(&mut self, count: usize) {
        self.queue_in_flight = self.queue_in_flight.saturating_sub(count);
    }

    /// Settle a completing batch step and update credit and retirement phase.
    ///
    /// Rejects with [`SettleAction::IgnoreStale`] (zero state mutation) if already
    /// [`GatePhase::Retired`], if no step is in flight, or if `received_ticket` does
    /// not match the currently in-flight step's ticket.
    pub fn on_step_complete(
        &mut self,
        received_ticket: StreamTicket,
        remaining: usize,
        final_chunk: bool,
        eos: bool,
    ) -> SettleDecision {
        if self.phase == GatePhase::Retired {
            return SettleDecision::from_action(SettleAction::IgnoreStale);
        }
        let Some(active) = self.in_flight else {
            return SettleDecision::from_action(SettleAction::IgnoreStale);
        };
        let d = settle(
            active,
            received_ticket,
            self.phase == GatePhase::Stopping,
            remaining,
            final_chunk,
            eos,
            self.queue_has_room(),
        );
        self.queue_in_flight += usize::from(d.consume_credit);
        if d.retire_kv {
            self.phase = GatePhase::Retired;
            self.in_flight = None;
            self.retired_count += 1;
        } else if d.action == SettleAction::EmitAndContinue {
            self.in_flight = None;
        }
        d
    }
}

#[cfg(test)]
#[path = "stream_gate_tests.rs"]
mod tests;
