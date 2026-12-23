//! Backward operation trait and the order the steps run in
//!
//! An op is set after its inputs exist, so the highest op number first is a
//! valid order: each step runs once, after every user of its result.

use super::Tensor;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Trait for backward pass operations
pub trait BackwardOp {
    /// Perform backward pass
    fn backward(&self);
}

static NEXT: AtomicU64 = AtomicU64::new(0);

type Pending = BTreeMap<u64, Rc<dyn BackwardOp>>;

thread_local! {
    /// Steps waiting in this thread's pass; `None` outside a pass.
    static PENDING: RefCell<Option<Pending>> = const { RefCell::new(None) };
}

/// Every op set from now on gets this number or a higher one.
pub(super) fn next_number() -> u64 {
    NEXT.load(Ordering::Relaxed)
}

struct Step {
    number: u64,
    op: Rc<dyn BackwardOp>,
}

pub(super) fn numbered(op: Rc<dyn BackwardOp>) -> Rc<dyn BackwardOp> {
    Rc::new(Step { number: NEXT.fetch_add(1, Ordering::Relaxed), op })
}

impl BackwardOp for Step {
    /// Inside a pass this only queues the op; outside it runs a whole pass.
    fn backward(&self) {
        let queued = PENDING.with_borrow_mut(|p| {
            p.as_mut().map(|p| p.insert(self.number, Rc::clone(&self.op))).is_some()
        });
        if !queued {
            pass(0, || self.backward());
        }
    }
}

/// Run what `start` queues, and all it leads to, before returning.
///
/// For an op that reads a gradient of its own inner graph. `cut` is the tensor
/// made just before that graph. Older steps are left to the outer pass.
pub(crate) fn finish(cut: &Tensor, start: impl FnOnce()) {
    // With no outer pass there is nobody to leave older steps to.
    let nested = PENDING.with_borrow(Option::is_some);
    pass(if nested { cut.born() } else { 0 }, start);
}

// The steps run by the current outermost pass, kept in debug builds only.
thread_local!(static RAN: RefCell<std::collections::BTreeSet<u64>> = RefCell::default());

/// Puts the outer pass back, also on a panic.
struct Outer(Option<Pending>);

impl Drop for Outer {
    fn drop(&mut self) {
        let left = PENDING.replace(self.0.take());
        if !std::thread::panicking() {
            if let Some(mut left) = left {
                PENDING.with_borrow_mut(|p| p.iter_mut().for_each(|p| p.append(&mut left)));
            }
        }
    }
}

fn pass(floor: u64, start: impl FnOnce()) {
    let _outer = Outer(PENDING.replace(Some(Pending::new())));
    if _outer.0.is_none() {
        RAN.take();
    }
    start();
    let highest = || {
        PENDING.with_borrow_mut(|p| {
            let p = p.as_mut()?;
            let number = *p.last_key_value()?.0;
            (number >= floor).then(|| p.pop_last()).flatten()
        })
    };
    while let Some((number, op)) = highest() {
        debug_assert!(
            RAN.with_borrow_mut(|r| r.insert(number)),
            "backward step {number} ran twice"
        );
        op.backward();
    }
}
