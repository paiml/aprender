use super::ledger::{CloseDecision, KvPageLedger, RowState, Ticket, MAX_REFS};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }
}

#[test]
fn reserve_credits_only_already_pinned_pages_and_conserves_capacity() {
    let mut ledger = KvPageLedger::new(8);
    let mut scratch = vec![usize::MAX; 8];

    // Row A reserves unpinned pages [0, 1] with total demand 4 (2 pins + 2 suffix).
    assert!(ledger.reserve(&[0, 1], 4, &mut scratch));
    assert_eq!(ledger.pinned(), 2);
    assert_eq!(ledger.committed(), 4);
    assert_eq!(ledger.refs()[0], 1);
    assert_eq!(ledger.refs()[1], 1);
    assert!(ledger.check_invariants());

    // Row B shares already-pinned [0, 1] and claims unpinned [2] with demand 5:
    // shared = 2 (only pages 0,1), net_add = 5 - 2 = 3 -> committed = 4 + 3 = 7 <= 8.
    assert!(ledger.reserve(&[0, 1, 2], 5, &mut scratch));
    assert_eq!(ledger.pinned(), 3);
    assert_eq!(ledger.committed(), 7);
    assert_eq!(ledger.refs()[0], 2);
    assert_eq!(ledger.refs()[1], 2);
    assert_eq!(ledger.refs()[2], 1);
    assert!(ledger.check_invariants());

    // Row C tries to claim unpinned [3, 4] with demand 2: shared = 0, net_add = 2 > 8 - 7.
    let before = ledger.clone();
    assert!(!ledger.reserve(&[3, 4], 2, &mut scratch));
    assert_eq!(ledger, before);
}

#[test]
fn reserve_rejects_duplicate_aliases_oob_and_invalid_args_atomically() {
    let mut ledger = KvPageLedger::new(6);
    // Dirty scratch_ranks with arbitrary values to verify O(|table|) sparse-set trick.
    let mut scratch = vec![0, 1, 2, 0, 99, 3];
    assert!(ledger.reserve(&[0, 1], 2, &mut scratch));
    let snap = ledger.clone();

    // Duplicate aliases at various positions (adjacent and non-adjacent).
    assert!(!ledger.reserve(&[0, 0], 2, &mut scratch));
    assert!(!ledger.reserve(&[2, 3, 2], 3, &mut scratch));
    assert!(!ledger.reserve(&[0, 2, 3, 0], 4, &mut scratch));
    assert_eq!(ledger, snap);

    // Out-of-bounds page.
    assert!(!ledger.reserve(&[0, 6], 2, &mut scratch));
    assert_eq!(ledger, snap);

    // Demand smaller than table length.
    assert!(!ledger.reserve(&[0, 1, 2], 2, &mut scratch));
    assert_eq!(ledger, snap);

    // Scratch buffer shorter than capacity.
    let mut short_scratch = vec![0; 5];
    assert!(!ledger.reserve(&[2], 1, &mut short_scratch));
    assert_eq!(ledger, snap);

    // Huge demand overflow guard.
    assert!(!ledger.reserve(&[0], usize::MAX, &mut scratch));
    assert_eq!(ledger, snap);
    assert!(ledger.check_invariants());
}

#[test]
fn reserve_enforces_max_refs_and_drains_cleanly() {
    let mut ledger = KvPageLedger::new(2);
    let mut scratch = vec![0; 2];

    for _ in 0..MAX_REFS {
        assert!(ledger.reserve(&[0], 1, &mut scratch));
    }
    assert_eq!(ledger.refs()[0], MAX_REFS);
    assert_eq!(ledger.pinned(), 1);
    assert_eq!(ledger.committed(), 1);

    // Next reservation on page 0 must fail with zero mutation.
    let snap = ledger.clone();
    assert!(!ledger.reserve(&[0], 1, &mut scratch));
    assert_eq!(ledger, snap);

    // Drain all MAX_REFS holders.
    for _ in 0..MAX_REFS {
        let mut st = RowState::OpenIdle;
        assert_eq!(
            ledger.close(&[0], 1, &mut st, true, None),
            CloseDecision::Discharged
        );
        assert_eq!(st, RowState::ClosedSpent);
    }
    assert_eq!(ledger.pinned(), 0);
    assert_eq!(ledger.committed(), 0);
    assert_eq!(ledger.refs()[0], 0);
    assert!(ledger.check_invariants());
}

#[test]
fn grow_trades_suffix_demand_for_pin_preserving_committed() {
    let mut ledger = KvPageLedger::new(6);
    let mut scratch = vec![0; 6];
    let mut table = vec![0];
    let demand = 3;

    assert!(ledger.reserve(&table, demand, &mut scratch));
    assert_eq!(ledger.pinned(), 1);
    assert_eq!(ledger.committed(), 3);

    // Reject already-pinned page, OOB page, and stopped/spent rows.
    let snap = ledger.clone();
    assert!(!ledger.grow(&mut table, demand, RowState::OpenIdle, 0));
    assert!(!ledger.grow(&mut table, demand, RowState::OpenIdle, 6));
    assert!(!ledger.grow(&mut table, demand, RowState::StoppedIssued(1), 1));
    assert!(!ledger.grow(&mut table, demand, RowState::ClosedSpent, 1));
    assert_eq!(ledger, snap);
    assert_eq!(table, vec![0]);

    // Claim two unpinned suffix pages: committed stays 3 while pinned rises 1 -> 2 -> 3.
    assert!(ledger.grow(&mut table, demand, RowState::OpenIdle, 1));
    assert_eq!(ledger.pinned(), 2);
    assert_eq!(ledger.committed(), 3);
    assert!(ledger.grow(&mut table, demand, RowState::OpenIssued(1), 2));
    assert_eq!(ledger.pinned(), 3);
    assert_eq!(ledger.committed(), 3);
    assert_eq!(table, vec![0, 1, 2]);
    assert!(ledger.check_invariants());

    // No suffix demand left -> grow must reject atomically.
    let snap = ledger.clone();
    assert!(!ledger.grow(&mut table, demand, RowState::OpenIdle, 3));
    assert_eq!(ledger, snap);
    assert_eq!(table, vec![0, 1, 2]);
}

#[test]
fn retract_releases_only_private_suffix_pages_when_idle() {
    let mut ledger = KvPageLedger::new(6);
    let mut scratch = vec![0; 6];

    // Row A reserves [0, 1] with demand 4 and grows to [0, 1, 2, 3].
    let mut table_a = vec![0, 1];
    assert!(ledger.reserve(&table_a, 4, &mut scratch));
    assert!(ledger.grow(&mut table_a, 4, RowState::OpenIdle, 2));
    assert!(ledger.grow(&mut table_a, 4, RowState::OpenIdle, 3));

    // Row B forks shared prefix [0, 1] with demand 2.
    assert!(ledger.reserve(&[0, 1], 2, &mut scratch));
    assert_eq!(ledger.pinned(), 4);
    assert_eq!(ledger.committed(), 4);

    // Reject retract while in-flight (issued != completed) or non-idle/spent state.
    let snap = ledger.clone();
    assert!(!ledger.retract(&mut table_a, 4, RowState::OpenIdle, 5, 4, 2));
    assert!(!ledger.retract(&mut table_a, 4, RowState::OpenIssued(5), 5, 5, 2));
    assert!(!ledger.retract(&mut table_a, 4, RowState::ClosedSpent, 5, 5, 2));
    assert_eq!(ledger, snap);
    assert_eq!(table_a, vec![0, 1, 2, 3]);

    // Negative control: reject retract reaching into shared prefix (page 1 has refs == 2).
    assert!(!ledger.retract(&mut table_a, 4, RowState::OpenIdle, 5, 5, 1));
    assert_eq!(ledger, snap);
    assert_eq!(table_a, vec![0, 1, 2, 3]);

    // Valid retract of private suffix [2, 3] (refs == 1): pinned 4 -> 2, committed stays 4.
    assert!(ledger.retract(&mut table_a, 4, RowState::OpenIdle, 5, 5, 2));
    assert_eq!(table_a, vec![0, 1]);
    assert_eq!(ledger.pinned(), 2);
    assert_eq!(ledger.committed(), 4);
    assert_eq!(ledger.refs()[2], 0);
    assert_eq!(ledger.refs()[3], 0);
    assert!(ledger.check_invariants());

    // Freed suffix budget can immediately grow into new unpinned pages.
    assert!(ledger.grow(&mut table_a, 4, RowState::OpenIdle, 4));
    assert_eq!(ledger.pinned(), 3);
    assert_eq!(ledger.committed(), 4);
    assert!(ledger.check_invariants());
}

#[test]
fn close_four_state_lifecycle_prevents_shared_pin_theft() {
    let mut ledger = KvPageLedger::new(4);
    let mut scratch = vec![0; 4];

    // Row A and Row B both pin shared page 0.
    assert!(ledger.reserve(&[0], 2, &mut scratch));
    assert!(ledger.reserve(&[0], 2, &mut scratch));
    assert_eq!(ledger.refs()[0], 2);
    assert_eq!(ledger.pinned(), 1);
    assert_eq!(ledger.committed(), 3);

    // Row A is OpenIssued(10): stale ticket 9 rejected; first Stop defers to StoppedIssued(10).
    let mut st_a = RowState::OpenIssued(10);
    assert_eq!(
        ledger.close(&[0], 2, &mut st_a, false, Some(9)),
        CloseDecision::RejectedStale
    );
    assert_eq!(st_a, RowState::OpenIssued(10));

    // Stop with stale ticket still defers without discharging.
    assert_eq!(
        ledger.close(&[0], 2, &mut st_a, true, Some(9)),
        CloseDecision::Deferred(10)
    );
    assert_eq!(st_a, RowState::StoppedIssued(10));
    assert_eq!(ledger.refs()[0], 2);
    assert_eq!(ledger.committed(), 3);

    // Duplicate Stop while StoppedIssued(10) stays Pending(10) with zero mutation.
    assert_eq!(
        ledger.close(&[0], 2, &mut st_a, true, None),
        CloseDecision::Pending(10)
    );
    assert_eq!(
        ledger.close(&[0], 2, &mut st_a, false, Some(11)),
        CloseDecision::RejectedStale
    );
    assert_eq!(ledger.refs()[0], 2);

    // Matching completion ticket 10 discharges Row A once -> ClosedSpent.
    assert_eq!(
        ledger.close(&[0], 2, &mut st_a, false, Some(10)),
        CloseDecision::Discharged
    );
    assert_eq!(st_a, RowState::ClosedSpent);
    assert_eq!(ledger.refs()[0], 1);
    assert_eq!(ledger.pinned(), 1);
    assert_eq!(ledger.committed(), 2);

    // Negative control: late/duplicate completion on ClosedSpent MUST NOT steal Row B's pin!
    let snap = ledger.clone();
    assert_eq!(
        ledger.close(&[0], 2, &mut st_a, true, Some(10)),
        CloseDecision::RejectedSpent
    );
    assert_eq!(
        ledger.close(&[0], 2, &mut st_a, false, Some(10)),
        CloseDecision::RejectedSpent
    );
    assert_eq!(ledger, snap);
    assert_eq!(ledger.refs()[0], 1);

    // Row B completes normally to idle, then closes cleanly.
    let mut st_b = RowState::OpenIssued(20);
    assert_eq!(
        ledger.close(&[0], 2, &mut st_b, false, Some(20)),
        CloseDecision::CompletedToIdle
    );
    assert_eq!(st_b, RowState::OpenIdle);
    assert_eq!(
        ledger.close(&[0], 2, &mut st_b, true, None),
        CloseDecision::Discharged
    );
    assert_eq!(ledger.pinned(), 0);
    assert_eq!(ledger.committed(), 0);
    assert!(ledger.check_invariants());
}

struct SimRow {
    table: Vec<usize>,
    demand: usize,
    state: RowState,
    issued: Ticket,
    completed: Ticket,
}

fn assert_shadow_matches(ledger: &KvPageLedger, rows: &[SimRow]) {
    assert!(ledger.check_invariants());
    let mut shadow_refs = vec![0u16; ledger.capacity()];
    let mut live_suffix = 0usize;
    for row in rows {
        if row.state != RowState::ClosedSpent {
            for &p in &row.table {
                shadow_refs[p] += 1;
            }
            live_suffix += row.demand - row.table.len();
        }
    }
    let shadow_pinned = shadow_refs.iter().filter(|&&r| r > 0).count();
    assert_eq!(ledger.refs(), shadow_refs.as_slice());
    assert_eq!(ledger.pinned(), shadow_pinned);
    assert_eq!(ledger.committed(), shadow_pinned + live_suffix);
}

fn replay_reserve(
    ledger: &mut KvPageLedger,
    rows: &mut Vec<SimRow>,
    scratch: &mut [usize],
    rng: &mut XorShift64,
    cap: usize,
) {
    let mut prefix = Vec::new();
    let live_idx: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.state != RowState::ClosedSpent && !r.table.is_empty())
        .map(|(i, _)| i)
        .collect();
    if !live_idx.is_empty() && rng.gen_range(3) != 0 {
        let parent = &rows[live_idx[rng.gen_range(live_idx.len())]];
        let take = 1 + rng.gen_range(parent.table.len());
        prefix.extend_from_slice(&parent.table[..take]);
    } else {
        prefix.push(rng.gen_range(cap));
    }
    if rng.gen_range(5) == 0 && !prefix.is_empty() {
        let dup = prefix[rng.gen_range(prefix.len())];
        prefix.push(dup);
        let snap = ledger.clone();
        assert!(!ledger.reserve(&prefix, prefix.len() + 1, scratch));
        assert_eq!(*ledger, snap);
        return;
    }
    let demand = prefix.len() + rng.gen_range(4);
    let snap = ledger.clone();
    if ledger.reserve(&prefix, demand, scratch) {
        rows.push(SimRow {
            table: prefix,
            demand,
            state: RowState::OpenIdle,
            issued: 0,
            completed: 0,
        });
    } else {
        assert_eq!(*ledger, snap);
    }
}

fn replay_close(
    ledger: &mut KvPageLedger,
    rows: &mut [SimRow],
    rng: &mut XorShift64,
    next_ticket: Ticket,
) {
    if rows.is_empty() {
        return;
    }
    let idx = rng.gen_range(rows.len());
    let stop = rng.gen_range(2) == 0;
    let completed_ticket = match rng.gen_range(4) {
        0 => None,
        1 => Some(rows[idx].issued),
        2 => Some(rows[idx].issued.saturating_sub(1)),
        _ => Some(next_ticket + 7),
    };
    let was_spent = rows[idx].state == RowState::ClosedSpent;
    let snap = ledger.clone();
    let dec = ledger.close(
        &rows[idx].table,
        rows[idx].demand,
        &mut rows[idx].state,
        stop,
        completed_ticket,
    );
    if was_spent {
        assert_eq!(dec, CloseDecision::RejectedSpent);
        assert_eq!(*ledger, snap);
    }
    if dec == CloseDecision::CompletedToIdle {
        rows[idx].completed = rows[idx].issued;
    }
}

fn replay_grow_or_issue(
    ledger: &mut KvPageLedger,
    rows: &mut [SimRow],
    rng: &mut XorShift64,
    cap: usize,
    next_ticket: &mut Ticket,
    is_issue: bool,
) {
    if rows.is_empty() {
        return;
    }
    let idx = rng.gen_range(rows.len());
    if rows[idx].state != RowState::OpenIdle {
        return;
    }
    if is_issue {
        let t = *next_ticket;
        *next_ticket += 1;
        rows[idx].issued = t;
        rows[idx].state = RowState::OpenIssued(t);
        return;
    }
    let page = rng.gen_range(cap);
    let snap = ledger.clone();
    if !ledger.grow(
        &mut rows[idx].table,
        rows[idx].demand,
        rows[idx].state,
        page,
    ) {
        assert_eq!(*ledger, snap);
    }
}

fn replay_retract(ledger: &mut KvPageLedger, rows: &mut [SimRow], rng: &mut XorShift64) {
    if rows.is_empty() {
        return;
    }
    let idx = rng.gen_range(rows.len());
    let clear_from = rng.gen_range(rows[idx].table.len() + 1);
    let snap = ledger.clone();
    if !ledger.retract(
        &mut rows[idx].table,
        rows[idx].demand,
        rows[idx].state,
        rows[idx].issued,
        rows[idx].completed,
        clear_from,
    ) {
        assert_eq!(*ledger, snap);
    }
}

fn replay_drain_all(ledger: &mut KvPageLedger, rows: &mut [SimRow]) {
    for row in rows {
        match row.state {
            RowState::OpenIdle => {
                assert_eq!(
                    ledger.close(&row.table, row.demand, &mut row.state, true, None),
                    CloseDecision::Discharged
                );
            },
            RowState::OpenIssued(t) | RowState::StoppedIssued(t) => {
                assert_eq!(
                    ledger.close(&row.table, row.demand, &mut row.state, true, Some(t)),
                    CloseDecision::Discharged
                );
            },
            RowState::ClosedSpent => {},
        }
        let snap = ledger.clone();
        assert_eq!(
            ledger.close(
                &row.table,
                row.demand,
                &mut row.state,
                true,
                Some(row.issued)
            ),
            CloseDecision::RejectedSpent
        );
        assert_eq!(*ledger, snap);
    }
}

#[test]
fn seeded_adversarial_fault_replay_preserves_invariants_and_drains_to_zero() {
    let cap = 24usize;
    let mut ledger = KvPageLedger::new(cap);
    let mut scratch = vec![0xDEAD_BEEF; cap];
    let mut rng = XorShift64(0x9981_CAFE_BABE_1234);
    let mut rows: Vec<SimRow> = Vec::new();
    let mut next_ticket: Ticket = 1;

    for _step in 0..800 {
        match rng.gen_range(10) {
            0..=2 => replay_reserve(&mut ledger, &mut rows, &mut scratch, &mut rng, cap),
            3 | 4 => replay_grow_or_issue(
                &mut ledger,
                &mut rows,
                &mut rng,
                cap,
                &mut next_ticket,
                false,
            ),
            5 => replay_grow_or_issue(
                &mut ledger,
                &mut rows,
                &mut rng,
                cap,
                &mut next_ticket,
                true,
            ),
            6 => replay_retract(&mut ledger, &mut rows, &mut rng),
            _ => replay_close(&mut ledger, &mut rows, &mut rng, next_ticket),
        }
        assert_shadow_matches(&ledger, &rows);
    }

    replay_drain_all(&mut ledger, &mut rows);
    assert_eq!(ledger.pinned(), 0);
    assert_eq!(ledger.committed(), 0);
    assert!(ledger.refs().iter().all(|&r| r == 0));
    assert!(ledger.check_invariants());
}

#[test]
fn close_rejects_duplicate_page_alias_without_stealing_peer_pin() {
    let mut ledger = KvPageLedger::new(4);
    let mut scratch = vec![0; 4];
    assert!(ledger.reserve(&[0], 2, &mut scratch));
    assert!(ledger.reserve(&[0], 2, &mut scratch));
    assert_eq!(ledger.refs()[0], 2);

    let snap = ledger.clone();
    let mut st = RowState::OpenIdle;
    assert_eq!(
        ledger.close(&[0, 0], 2, &mut st, true, None),
        CloseDecision::RejectedInvalid
    );
    assert_eq!(st, RowState::OpenIdle);
    assert_eq!(ledger, snap);
    assert!(ledger.check_invariants());
}

#[test]
fn retract_rejects_duplicate_page_alias_atomically() {
    let mut ledger = KvPageLedger::new(4);
    let mut scratch = vec![0; 4];
    assert!(ledger.reserve(&[0, 1], 3, &mut scratch));
    let snap = ledger.clone();

    // Intra-suffix duplicate alias.
    let mut bad_table = vec![0, 1, 1];
    assert!(!ledger.retract(&mut bad_table, 3, RowState::OpenIdle, 1, 1, 1));
    assert_eq!(bad_table, vec![0, 1, 1]);
    assert_eq!(ledger, snap);

    // Cross-boundary prefix/suffix duplicate alias (page 0 in both prefix and suffix).
    let mut cross_table = vec![0, 1, 0];
    assert!(!ledger.retract(&mut cross_table, 3, RowState::OpenIdle, 1, 1, 2));
    assert_eq!(cross_table, vec![0, 1, 0]);
    assert_eq!(ledger, snap);
    assert!(ledger.check_invariants());

    // ClosedSpent stale-table pin-theft attack via retract must reject without touching peer pin.
    let mut ledger2 = KvPageLedger::new(4);
    let mut s2 = vec![0; 4];
    assert!(ledger2.reserve(&[0], 1, &mut s2));
    assert!(ledger2.reserve(&[0], 1, &mut s2));
    let mut st_a = RowState::OpenIdle;
    assert_eq!(
        ledger2.close(&[0], 1, &mut st_a, true, None),
        CloseDecision::Discharged
    );
    assert_eq!(st_a, RowState::ClosedSpent);
    let snap2 = ledger2.clone();
    let mut stale_a = vec![0];
    assert!(!ledger2.retract(&mut stale_a, 1, st_a, 1, 1, 0));
    assert!(!ledger2.grow(&mut stale_a, 2, st_a, 1));
    assert_eq!(ledger2, snap2);
    assert_eq!(ledger2.refs()[0], 1);
    assert!(ledger2.check_invariants());
}
