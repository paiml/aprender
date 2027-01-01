//! Pure physical-page ledger for paged KV cache admission, growth, retraction,
//! and four-state row lifecycle accounting (`occupied(refs) == pinned <= committed <= capacity`).

/// Maximum reference count permitted on a single physical page (reserves MSB for O(1) alias mark).
pub const MAX_REFS: u16 = u16::MAX >> 1;
const SEEN_BIT: u16 = 1 << 15;
/// Monotonic ticket identifying an in-flight execution step for a row.
pub type Ticket = u64;
/// Four-state lifecycle for a ledger row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowState {
    /// Row is open with no in-flight execution step.
    OpenIdle,
    /// Row is open with an in-flight execution step carrying `Ticket`.
    OpenIssued(Ticket),
    /// Row was stopped while `Ticket` is in-flight; pins stay held until completion.
    StoppedIssued(Ticket),
    /// Row is closed and all pins and suffix demand have been discharged.
    ClosedSpent,
}
/// Outcome of a [`KvPageLedger::close`] transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseDecision {
    /// Pins and suffix demand were discharged and state became [`RowState::ClosedSpent`].
    Discharged,
    /// First stop deferred discharge until the in-flight `Ticket` completes.
    Deferred(Ticket),
    /// Row is already stopped and still awaiting completion of `Ticket`.
    Pending(Ticket),
    /// Non-stop matching completion returned the row to [`RowState::OpenIdle`].
    CompletedToIdle,
    /// No stop or completion event was supplied for an open row.
    NoOp,
    /// Stale or mismatched completion ticket was rejected with zero mutation.
    RejectedStale,
    /// Row is already [`RowState::ClosedSpent`]; rejected so peers' pins cannot be stolen.
    RejectedSpent,
    /// Discharge arguments violated bounds or pin preconditions; rejected with zero mutation.
    RejectedInvalid,
}

/// Pure KV physical-page reference and suffix-demand ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPageLedger {
    refs: Vec<u16>,
    pinned: usize,
    committed: usize,
}

impl KvPageLedger {
    /// Create a new ledger managing `capacity` physical pages.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            refs: vec![0; capacity],
            pinned: 0,
            committed: 0,
        }
    }
    /// Total physical page capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.refs.len()
    }
    /// Number of physical pages with `ref_count > 0`.
    #[must_use]
    pub fn pinned(&self) -> usize {
        self.pinned
    }
    /// Total committed pages (`pinned + sum(reserved_suffix_demand)`).
    #[must_use]
    pub fn committed(&self) -> usize {
        self.committed
    }
    /// Per-page reference counts slice.
    #[must_use]
    pub fn refs(&self) -> &[u16] {
        &self.refs
    }

    /// Check `occupied(refs) == pinned <= committed <= capacity`.
    #[must_use]
    pub fn check_invariants(&self) -> bool {
        let occ = self.refs.iter().filter(|&&r| r > 0).count();
        occ == self.pinned && self.pinned <= self.committed && self.committed <= self.refs.len()
    }

    /// Reserve prefix pages `table` and total budget `demand` (`>= table.len()`).
    /// Rejects OOB pages, duplicate aliases in `O(|table|)` via `scratch_ranks` (no alloc),
    /// `ref_count >= MAX_REFS`, or over-capacity demand; credits only already-pinned pages.
    pub fn reserve(&mut self, table: &[usize], demand: usize, scratch_ranks: &mut [usize]) -> bool {
        let (cap, mut shared) = (self.refs.len(), 0usize);
        if demand < table.len() || scratch_ranks.len() < cap {
            return false;
        }
        for (idx, &page) in table.iter().enumerate() {
            let dup = page < cap && scratch_ranks[page] < idx && table[scratch_ranks[page]] == page;
            if page >= cap || dup || self.refs[page] >= MAX_REFS {
                return false;
            }
            scratch_ranks[page] = idx;
            shared += usize::from(self.refs[page] > 0);
        }
        if demand - shared > cap - self.committed {
            return false;
        }
        for &page in table {
            self.refs[page] += 1;
        }
        self.pinned += table.len() - shared;
        self.committed += demand - shared;
        true
    }

    /// Claim one unpinned page (`refs[page] == 0`), trading 1 suffix demand for 1 pin.
    /// Rejects stopped or spent rows (`StoppedIssued`, `ClosedSpent`).
    pub fn grow(
        &mut self,
        table: &mut Vec<usize>,
        demand: usize,
        state: RowState,
        page: usize,
    ) -> bool {
        if !matches!(state, RowState::OpenIdle | RowState::OpenIssued(_))
            || table.len() >= demand
            || self.refs.get(page) != Some(&0)
            || self.pinned >= self.committed
        {
            return false;
        }
        self.refs[page] = 1;
        self.pinned += 1;
        table.push(page);
        true
    }

    /// Retract single-reader (`refs[p] == 1`) suffix pages `table[clear_from..]` back into
    /// suffix demand (`committed` preserved). Rejects non-idle/spent rows, in-flight steps
    /// (`issued != completed`), OOB/unpinned pages, or any duplicate alias across the full table.
    pub fn retract(
        &mut self,
        table: &mut Vec<usize>,
        demand: usize,
        state: RowState,
        issued: Ticket,
        completed: Ticket,
        clear_from: usize,
    ) -> bool {
        if state != RowState::OpenIdle
            || issued != completed
            || clear_from > table.len()
            || demand < table.len()
        {
            return false;
        }
        for (i, &p) in table.iter().enumerate() {
            let valid = self.refs.get(p).is_some_and(|&r| {
                if i < clear_from {
                    r > 0 && (r & SEEN_BIT) == 0
                } else {
                    r == 1
                }
            });
            if !valid {
                for &q in &table[..i] {
                    self.refs[q] &= !SEEN_BIT;
                }
                return false;
            }
            self.refs[p] |= SEEN_BIT;
        }
        for &p in &table[..clear_from] {
            self.refs[p] &= !SEEN_BIT;
        }
        for &p in &table[clear_from..] {
            self.refs[p] = 0;
        }
        self.pinned -= table.len() - clear_from;
        table.truncate(clear_from);
        true
    }
    /// Advance the four-state row lifecycle on `stop` and/or `completed_ticket`.
    pub fn close(
        &mut self,
        table: &[usize],
        demand: usize,
        state: &mut RowState,
        stop: bool,
        completed: Option<Ticket>,
    ) -> CloseDecision {
        use CloseDecision as D;
        use RowState as S;
        match (*state, stop, completed) {
            (S::ClosedSpent, _, _) => D::RejectedSpent,
            (S::OpenIdle, true, _) => self.discharge(table, demand, state),
            (S::OpenIssued(t), true, Some(c)) | (S::StoppedIssued(t), _, Some(c)) if c == t => {
                self.discharge(table, demand, state)
            },
            (S::OpenIssued(t), true, _) => {
                *state = S::StoppedIssued(t);
                D::Deferred(t)
            },
            (S::OpenIssued(t), false, Some(c)) if c == t => {
                *state = S::OpenIdle;
                D::CompletedToIdle
            },
            (S::StoppedIssued(t), _, None) => D::Pending(t),
            (S::OpenIdle | S::OpenIssued(_), false, None) => D::NoOp,
            (_, _, Some(_)) => D::RejectedStale,
        }
    }

    fn discharge(&mut self, table: &[usize], demand: usize, state: &mut RowState) -> CloseDecision {
        if demand < table.len() {
            return CloseDecision::RejectedInvalid;
        }
        let mut released = 0usize;
        for (i, &p) in table.iter().enumerate() {
            let Some(&r) = self.refs.get(p) else {
                for &q in &table[..i] {
                    self.refs[q] &= !SEEN_BIT;
                }
                return CloseDecision::RejectedInvalid;
            };
            if r == 0 || (r & SEEN_BIT) != 0 {
                for &q in &table[..i] {
                    self.refs[q] &= !SEEN_BIT;
                }
                return CloseDecision::RejectedInvalid;
            }
            self.refs[p] = r | SEEN_BIT;
            released += usize::from(r == 1);
        }
        let total = released + (demand - table.len());
        if total > self.committed || released > self.pinned {
            for &p in table {
                self.refs[p] &= !SEEN_BIT;
            }
            return CloseDecision::RejectedInvalid;
        }
        for &p in table {
            self.refs[p] = (self.refs[p] & !SEEN_BIT) - 1;
        }
        self.pinned -= released;
        self.committed -= total;
        *state = RowState::ClosedSpent;
        CloseDecision::Discharged
    }
}
