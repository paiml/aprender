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

/// Stateful per-slot settlement gate enforcing bounded credit, in-flight step
/// tracking, and single physical KV retirement.
///
/// Caller contract for [`SettleAction::DeferBackpressure`]: the gate does not buffer
/// token payloads; when `DeferBackpressure` is returned, the caller must retain the
/// pending step output and retry [`Self::on_step_complete`] after [`Self::release_credit`]
/// (or call [`Self::request_stop`] and settle to [`SettleAction::SilenceAndRetire`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSettlementGate {
    ticket: StreamTicket,
    phase: GatePhase,
    step_in_flight: bool,
    queue_capacity: usize,
    queue_in_flight: usize,
    retired_count: usize,
}

impl StreamSettlementGate {
    /// Create an active idle gate bound to `ticket` with bounded downstream `queue_capacity`.
    #[must_use]
    pub const fn new(ticket: StreamTicket, queue_capacity: usize) -> Self {
        Self {
            ticket,
            phase: GatePhase::Active,
            step_in_flight: false,
            queue_capacity,
            queue_in_flight: 0,
            retired_count: 0,
        }
    }

    /// Current generation ticket owned by this slot.
    pub const fn ticket(&self) -> StreamTicket {
        self.ticket
    }

    /// Current lifecycle phase.
    pub const fn phase(&self) -> GatePhase {
        self.phase
    }

    /// Whether a batch step is currently in flight for this slot.
    pub const fn step_in_flight(&self) -> bool {
        self.step_in_flight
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

    /// Mark a batch step as in-flight for this slot. Returns `false` if already
    /// in-flight or no longer [`GatePhase::Active`].
    pub fn begin_step(&mut self) -> bool {
        if self.phase != GatePhase::Active || self.step_in_flight {
            return false;
        }
        self.step_in_flight = true;
        true
    }

    /// Record Phase 1 logical stop.
    ///
    /// - When a step is in flight (`step_in_flight == true`), transitions `Active -> Stopping`
    ///   and returns `false` so physical KV retirement waits for the matching step completion.
    /// - When idle (`step_in_flight == false`), transitions `Active -> Retired` immediately
    ///   and returns `true` so an idle slot can never strand in `Stopping`.
    /// - Once `Stopping` or `Retired`, this is a no-op returning `false`.
    pub fn request_stop(&mut self) -> bool {
        if self.phase != GatePhase::Active {
            return false;
        }
        if self.step_in_flight {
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
        let d = settle(
            self.ticket,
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
            self.step_in_flight = false;
            self.retired_count += 1;
        } else if d.action == SettleAction::EmitAndContinue {
            self.step_in_flight = false;
        }
        d
    }
}

#[cfg(test)]
#[path = "stream_gate_tests.rs"]
mod tests;
