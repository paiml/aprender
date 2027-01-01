use super::*;

fn expected_action(
    ticket_match: bool,
    cancelled: bool,
    remaining: usize,
    final_chunk: bool,
    eos: bool,
    queue_has_room: bool,
) -> SettleAction {
    if !ticket_match {
        SettleAction::IgnoreStale
    } else if cancelled {
        SettleAction::SilenceAndRetire
    } else if !queue_has_room {
        SettleAction::DeferBackpressure
    } else if final_chunk || eos || remaining == 0 {
        SettleAction::EmitAndRetire
    } else {
        SettleAction::EmitAndContinue
    }
}

fn check_truth_table_case(
    cur: StreamTicket,
    ticket_match: bool,
    cancelled: bool,
    remaining: usize,
    final_chunk: bool,
    eos: bool,
    queue_has_room: bool,
) {
    let recv = if ticket_match { cur } else { StreamTicket(41) };
    let d = settle(
        cur,
        recv,
        cancelled,
        remaining,
        final_chunk,
        eos,
        queue_has_room,
    );
    let expected = expected_action(
        ticket_match,
        cancelled,
        remaining,
        final_chunk,
        eos,
        queue_has_room,
    );
    assert_eq!(d, SettleDecision::from_action(expected));
}

#[test]
fn settle_exhaustive_truth_table() {
    let cur = StreamTicket(42);
    // Enumerate all 2 * 2 * 3 * 2 * 2 * 2 = 96 input combinations.
    for bits in 0u8..32 {
        let ticket_match = (bits & 1) != 0;
        let cancelled = (bits & 2) != 0;
        let final_chunk = (bits & 4) != 0;
        let eos = (bits & 8) != 0;
        let queue_has_room = (bits & 16) != 0;
        for remaining in [0usize, 1, 5] {
            check_truth_table_case(
                cur,
                ticket_match,
                cancelled,
                remaining,
                final_chunk,
                eos,
                queue_has_room,
            );
        }
    }
}

#[test]
fn stale_tickets_have_zero_effects_in_every_phase() {
    let init = StreamTicket(10);
    let mut gate = StreamSettlementGate::new(init, 4);

    // Between-step completion while idle (no active ticket) is fenced.
    let d_idle = gate.on_step_complete(init, 0, true, true);
    assert_eq!(d_idle.action, SettleAction::IgnoreStale);
    assert_eq!(gate.phase(), GatePhase::Active);
    assert_eq!(gate.active_ticket(), None);
    assert_eq!(gate.retired_count(), 0);

    let cur = gate.begin_step().expect("first step");
    assert_eq!(cur, init);

    for stale in [
        StreamTicket(0),
        StreamTicket(9),
        StreamTicket(11),
        StreamTicket(u64::MAX),
    ] {
        let d = gate.on_step_complete(stale, 0, true, true);
        assert_eq!(d.action, SettleAction::IgnoreStale);
        assert!(!d.emit_output && !d.retire_kv && !d.consume_credit && !d.backpressure);
        assert_eq!(gate.phase(), GatePhase::Active);
        assert_eq!(gate.active_ticket(), Some(cur));
        assert_eq!(gate.queue_in_flight(), 0);
        assert_eq!(gate.retired_count(), 0);
    }

    // Also fenced while Phase 1 stop is active with a step in flight.
    assert!(!gate.request_stop());
    assert_eq!(gate.phase(), GatePhase::Stopping);
    let d = gate.on_step_complete(StreamTicket(9), 0, true, true);
    assert_eq!(d.action, SettleAction::IgnoreStale);
    assert_eq!(gate.phase(), GatePhase::Stopping);
    assert_eq!(gate.active_ticket(), Some(cur));
    assert_eq!(gate.retired_count(), 0);
}

#[test]
fn stop_while_idle_retires_immediately_without_stranding() {
    let cur = StreamTicket(17);
    let mut gate = StreamSettlementGate::new(cur, 2);
    assert!(!gate.step_in_flight());

    // Stopping an idle slot retires KV immediately instead of stranding in Stopping.
    assert!(gate.request_stop());
    assert_eq!(gate.phase(), GatePhase::Retired);
    assert_eq!(gate.retired_count(), 1);
    assert_eq!(gate.begin_step(), None);

    // Second stop is a no-op and subsequent settles are fenced as stale.
    assert!(!gate.request_stop());
    assert_eq!(gate.retired_count(), 1);
    let d = gate.on_step_complete(cur, 0, true, true);
    assert_eq!(d.action, SettleAction::IgnoreStale);
    assert_eq!(gate.retired_count(), 1);
}

#[test]
fn duplicate_step_n_completion_during_step_n_plus_1_is_fenced() {
    let mut gate = StreamSettlementGate::new(StreamTicket(50), 4);

    // Step N completes normally.
    let t1 = gate.begin_step().expect("step 1");
    let d1 = gate.on_step_complete(t1, 3, false, false);
    assert_eq!(d1.action, SettleAction::EmitAndContinue);
    assert_eq!(gate.active_ticket(), None);
    assert_eq!(gate.queue_in_flight(), 1);

    // Between-step duplicate of step N is fenced.
    let d_between = gate.on_step_complete(t1, 3, false, false);
    assert_eq!(d_between.action, SettleAction::IgnoreStale);
    assert_eq!(gate.queue_in_flight(), 1);
    assert_eq!(gate.phase(), GatePhase::Active);

    // Step N+1 starts with a fresh strictly monotonic ticket.
    let t2 = gate.begin_step().expect("step 2");
    assert_eq!(t2, StreamTicket(51));
    assert_eq!(gate.active_ticket(), Some(t2));

    // Cross-step duplicate of step N arriving during step N+1 is fenced with zero mutation.
    let d_dup = gate.on_step_complete(t1, 3, false, false);
    assert_eq!(d_dup.action, SettleAction::IgnoreStale);
    assert!(!d_dup.emit_output && !d_dup.retire_kv && !d_dup.consume_credit);
    assert_eq!(gate.active_ticket(), Some(t2));
    assert_eq!(gate.queue_in_flight(), 1);
    assert_eq!(gate.phase(), GatePhase::Active);

    // Stop while step N+1 is still in flight MUST defer KV retirement (Stopping, not Retired).
    assert!(!gate.request_stop());
    assert_eq!(gate.phase(), GatePhase::Stopping);
    assert_eq!(gate.retired_count(), 0);

    // Matching step N+1 completion silences output and retires KV once.
    let d2 = gate.on_step_complete(t2, 2, false, false);
    assert_eq!(d2.action, SettleAction::SilenceAndRetire);
    assert_eq!(gate.phase(), GatePhase::Retired);
    assert_eq!(gate.active_ticket(), None);
    assert_eq!(gate.retired_count(), 1);
}

#[test]
fn cancel_before_completion_defers_kv_retirement_until_matching_step() {
    let mut gate = StreamSettlementGate::new(StreamTicket(7), 2);

    // Emit one normal chunk first.
    let t1 = gate.begin_step().expect("step 1");
    let d1 = gate.on_step_complete(t1, 5, false, false);
    assert_eq!(d1.action, SettleAction::EmitAndContinue);
    assert_eq!(gate.queue_in_flight(), 1);
    assert_eq!(gate.retired_count(), 0);

    // Start next step, then Phase 1 logical stop silences future output without retiring KV yet.
    let t2 = gate.begin_step().expect("step 2");
    assert!(!gate.request_stop());
    assert_eq!(gate.phase(), GatePhase::Stopping);
    assert_eq!(gate.retired_count(), 0);

    // Stale ticket (both old t1 and future t2+1) cannot complete Phase 2 retirement.
    for stale in [t1, t2.next().expect("non-max")] {
        let d_stale = gate.on_step_complete(stale, 4, false, false);
        assert_eq!(d_stale.action, SettleAction::IgnoreStale);
        assert_eq!(gate.phase(), GatePhase::Stopping);
        assert_eq!(gate.active_ticket(), Some(t2));
        assert_eq!(gate.retired_count(), 0);
    }

    // Phase 2: matching active batch step completes -> silence output, retire KV.
    let d2 = gate.on_step_complete(t2, 4, false, false);
    assert_eq!(d2.action, SettleAction::SilenceAndRetire);
    assert!(!d2.emit_output);
    assert!(d2.retire_kv);
    assert!(!d2.consume_credit);
    assert_eq!(gate.phase(), GatePhase::Retired);
    assert_eq!(gate.retired_count(), 1);
    assert_eq!(gate.queue_in_flight(), 1);
}

#[test]
fn cancel_after_completion_is_a_noop() {
    let mut gate = StreamSettlementGate::new(StreamTicket(3), 2);
    let cur = gate.begin_step().expect("step 1");

    let d = gate.on_step_complete(cur, 4, false, true);
    assert_eq!(d.action, SettleAction::EmitAndRetire);
    assert_eq!(gate.phase(), GatePhase::Retired);
    assert_eq!(gate.retired_count(), 1);

    // Late stop after Phase 2 retirement does not regress phase or double-retire.
    assert!(!gate.request_stop());
    assert_eq!(gate.phase(), GatePhase::Retired);
    assert_eq!(gate.retired_count(), 1);
}

#[test]
fn bounded_queue_backpressure_defers_without_dropping_or_retiring() {
    let mut gate = StreamSettlementGate::new(StreamTicket(100), 2);

    let t1 = gate.begin_step().expect("step 1");
    assert_eq!(
        gate.on_step_complete(t1, 3, false, false).action,
        SettleAction::EmitAndContinue
    );
    let t2 = gate.begin_step().expect("step 2");
    assert_eq!(
        gate.on_step_complete(t2, 2, false, false).action,
        SettleAction::EmitAndContinue
    );
    assert!(!gate.queue_has_room());
    assert_eq!(gate.queue_in_flight(), 2);

    // Terminal chunk hits backpressure: must NOT drop output and must NOT retire KV.
    let t3 = gate.begin_step().expect("step 3");
    let d_bp = gate.on_step_complete(t3, 0, true, true);
    assert_eq!(d_bp.action, SettleAction::DeferBackpressure);
    assert!(d_bp.backpressure);
    assert!(!d_bp.emit_output);
    assert!(!d_bp.retire_kv);
    assert!(!d_bp.consume_credit);
    assert_eq!(gate.phase(), GatePhase::Active);
    assert_eq!(gate.active_ticket(), Some(t3));
    assert_eq!(gate.retired_count(), 0);

    // Consumer drains one slot -> retry with same ticket succeeds and retires KV cleanly.
    gate.release_credit(1);
    assert!(gate.queue_has_room());
    let d_final = gate.on_step_complete(t3, 0, true, true);
    assert_eq!(d_final.action, SettleAction::EmitAndRetire);
    assert!(d_final.emit_output);
    assert!(d_final.retire_kv);
    assert!(d_final.consume_credit);
    assert_eq!(gate.phase(), GatePhase::Retired);
    assert_eq!(gate.retired_count(), 1);
    assert_eq!(gate.queue_in_flight(), 2);
}

#[test]
fn cancel_under_full_backpressure_retires_without_deadlock() {
    let mut gate = StreamSettlementGate::new(StreamTicket(55), 1);

    let t1 = gate.begin_step().expect("step 1");
    assert_eq!(
        gate.on_step_complete(t1, 5, false, false).action,
        SettleAction::EmitAndContinue
    );
    assert!(!gate.queue_has_room());

    // Deferred while active with step in flight.
    let t2 = gate.begin_step().expect("step 2");
    assert_eq!(
        gate.on_step_complete(t2, 4, false, false).action,
        SettleAction::DeferBackpressure
    );
    assert!(gate.step_in_flight());

    // Client disconnects while downstream queue is completely full.
    assert!(!gate.request_stop());
    let d = gate.on_step_complete(t2, 4, false, false);
    assert_eq!(d.action, SettleAction::SilenceAndRetire);
    assert!(!d.emit_output);
    assert!(d.retire_kv);
    assert!(!d.consume_credit);
    assert_eq!(gate.phase(), GatePhase::Retired);
    assert_eq!(gate.retired_count(), 1);
}

#[test]
fn zero_capacity_queue_defers_active_and_retires_on_stop() {
    let mut gate = StreamSettlementGate::new(StreamTicket(1), 0);
    assert!(!gate.queue_has_room());

    let cur = gate.begin_step().expect("step 1");
    let d1 = gate.on_step_complete(cur, 1, false, false);
    assert_eq!(d1.action, SettleAction::DeferBackpressure);
    assert_eq!(gate.retired_count(), 0);

    assert!(!gate.request_stop());
    let d2 = gate.on_step_complete(cur, 1, false, false);
    assert_eq!(d2.action, SettleAction::SilenceAndRetire);
    assert_eq!(gate.phase(), GatePhase::Retired);
    assert_eq!(gate.retired_count(), 1);
}

#[test]
fn eos_final_chunk_and_zero_remaining_each_settle_and_retire() {
    for (remaining, final_chunk, eos) in [(4, true, false), (4, false, true), (0, false, false)] {
        let mut gate = StreamSettlementGate::new(StreamTicket(12), 1);
        let cur = gate.begin_step().expect("step 1");
        let d = gate.on_step_complete(cur, remaining, final_chunk, eos);
        assert_eq!(d.action, SettleAction::EmitAndRetire);
        assert!(d.emit_output && d.retire_kv && d.consume_credit);
        assert_eq!(gate.phase(), GatePhase::Retired);
        assert_eq!(gate.retired_count(), 1);
    }
}

#[test]
fn idempotent_double_settle_rejection_after_emit_or_silence_retire() {
    for cancel_first in [false, true] {
        let mut gate = StreamSettlementGate::new(StreamTicket(99), 4);
        let cur = gate.begin_step().expect("step 1");
        if cancel_first {
            assert!(!gate.request_stop());
        }
        let first = gate.on_step_complete(cur, 0, true, true);
        assert!(first.retire_kv);
        assert_eq!(gate.phase(), GatePhase::Retired);
        assert_eq!(gate.retired_count(), 1);

        let inflight_after_first = gate.queue_in_flight();

        // Duplicate settles with matching and non-matching tickets are all rejected.
        for ticket in [cur, cur.next().expect("non-max"), StreamTicket(0)] {
            for (rem, fin, eos) in [(5, false, false), (0, true, true), (1, false, true)] {
                let dup = gate.on_step_complete(ticket, rem, fin, eos);
                assert_eq!(dup.action, SettleAction::IgnoreStale);
                assert!(!dup.emit_output);
                assert!(!dup.retire_kv);
                assert!(!dup.consume_credit);
                assert!(!dup.backpressure);
                assert_eq!(gate.retired_count(), 1);
                assert_eq!(gate.queue_in_flight(), inflight_after_first);
            }
        }
    }
}

#[test]
fn stream_ticket_next_checked_rejects_u64_max_wrap() {
    assert_eq!(StreamTicket(0).next(), Some(StreamTicket(1)));
    assert_eq!(
        StreamTicket(u64::MAX - 1).next(),
        Some(StreamTicket(u64::MAX))
    );
    // Exhaustion fails closed instead of wrapping to 0 and colliding with stale tickets.
    assert_eq!(StreamTicket(u64::MAX).next(), None);

    let mut gate = StreamSettlementGate::new(StreamTicket(u64::MAX), 2);
    let last = gate.begin_step().expect("u64::MAX issued once");
    assert_eq!(last, StreamTicket(u64::MAX));
    assert_eq!(
        gate.on_step_complete(last, 2, false, false).action,
        SettleAction::EmitAndContinue
    );
    // Next begin_step fails closed instead of wrapping to StreamTicket(0).
    assert_eq!(gate.begin_step(), None);
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn phase_rank(p: GatePhase) -> u8 {
    match p {
        GatePhase::Active => 0,
        GatePhase::Stopping => 1,
        GatePhase::Retired => 2,
    }
}

fn assert_step_invariants(
    gate: &StreamSettlementGate,
    cap: usize,
    active_before: Option<StreamTicket>,
    ticket: StreamTicket,
    phase_before: GatePhase,
    inflight_before: usize,
    retired_before: usize,
    had_room: bool,
    d: SettleDecision,
) {
    assert!(phase_rank(gate.phase()) >= phase_rank(phase_before));
    assert!(gate.retired_count() <= 1);
    assert!(gate.queue_in_flight() <= cap);
    assert_eq!(
        gate.phase() == GatePhase::Retired,
        gate.retired_count() == 1
    );

    if active_before != Some(ticket) || phase_before == GatePhase::Retired {
        assert_eq!(d.action, SettleAction::IgnoreStale);
        assert!(!d.emit_output && !d.retire_kv && !d.consume_credit);
        assert_eq!(gate.phase(), phase_before);
        assert_eq!(gate.active_ticket(), active_before);
        assert_eq!(gate.queue_in_flight(), inflight_before);
        assert_eq!(gate.retired_count(), retired_before);
    }
    if phase_before != GatePhase::Active {
        assert!(!d.emit_output);
    }
    if phase_before == GatePhase::Active && active_before == Some(ticket) && !had_room {
        assert_eq!(d.action, SettleAction::DeferBackpressure);
        assert!(!d.retire_kv);
        assert_eq!(gate.phase(), GatePhase::Active);
        assert_eq!(gate.active_ticket(), active_before);
    }
}

fn replay_step(
    gate: &mut StreamSettlementGate,
    rng: &mut XorShift64,
    cap: usize,
    last_completed: &mut Option<StreamTicket>,
    fallback: StreamTicket,
) {
    let phase_before = gate.phase();
    let active_before = gate.active_ticket();
    let inflight_before = gate.queue_in_flight();
    let retired_before = gate.retired_count();

    match rng.next_u64() % 10 {
        0 => {
            let was_idle_active = phase_before == GatePhase::Active && active_before.is_none();
            let retired_now = gate.request_stop();
            assert_eq!(retired_now, was_idle_active);
            assert!(phase_rank(gate.phase()) >= phase_rank(phase_before));
            assert_eq!(
                gate.retired_count(),
                retired_before + usize::from(was_idle_active)
            );
            assert_eq!(gate.queue_in_flight(), inflight_before);
        },
        1..=2 => {
            let minted = gate.begin_step();
            assert_eq!(
                minted.is_some(),
                phase_before == GatePhase::Active && active_before.is_none()
            );
            assert_eq!(gate.phase(), phase_before);
            assert_eq!(gate.retired_count(), retired_before);
        },
        3 => {
            let drain = (rng.next_u64() % 3 + 1) as usize;
            gate.release_credit(drain);
            assert!(gate.queue_in_flight() <= inflight_before);
            assert_eq!(gate.phase(), phase_before);
            assert_eq!(gate.retired_count(), retired_before);
        },
        _ => {
            let cur = active_before.unwrap_or(fallback);
            let ticket = match rng.next_u64() % 5 {
                0 => StreamTicket(cur.0.saturating_sub(1)),
                1 => cur.next().expect("replay cur < u64::MAX"),
                2 => last_completed.unwrap_or(StreamTicket(0)),
                _ => cur,
            };
            let remaining = (rng.next_u64() % 4) as usize;
            let final_chunk = (rng.next_u64() & 1) == 1;
            let eos = (rng.next_u64() & 1) == 1;
            let had_room = gate.queue_has_room();
            let d = gate.on_step_complete(ticket, remaining, final_chunk, eos);
            if d.action == SettleAction::EmitAndContinue {
                *last_completed = Some(ticket);
            }
            assert_step_invariants(
                gate,
                cap,
                active_before,
                ticket,
                phase_before,
                inflight_before,
                retired_before,
                had_room,
                d,
            );
        },
    }
}

#[test]
fn seeded_adversarial_fault_replay_preserves_all_invariants() {
    for seed in 1u64..=64 {
        let mut rng = XorShift64::new(seed);
        let cap = (rng.next_u64() % 5) as usize;
        let init = StreamTicket(rng.next_u64() % 1000 + 10);
        let mut gate = StreamSettlementGate::new(init, cap);
        let mut last_completed = None;
        for _step in 0..200 {
            replay_step(&mut gate, &mut rng, cap, &mut last_completed, init);
        }
    }
}
