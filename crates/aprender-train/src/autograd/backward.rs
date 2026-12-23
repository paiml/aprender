//! Backward operation trait and the order the steps run in
//!
//! An op is set after its inputs exist, so the highest op number first is a
//! valid order: each step runs once, after every user of its result.

use super::Tensor;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Trait for backward pass operations
pub trait BackwardOp {
    /// Perform backward pass
    fn backward(&self);
}

static NEXT: AtomicU64 = AtomicU64::new(0);

type Pending = BTreeMap<u64, Step>;

thread_local! {
    /// Steps waiting in this thread's pass; `None` outside a pass.
    static PENDING: RefCell<Option<Pending>> = const { RefCell::new(None) };
    /// Current pass state: `0` when no pass runs; inside one, an even pass id (`2, 4, ...`)
    /// whose lowest bit is set while the running step's gradient is left over from an earlier pass.
    static PASS: Cell<u64> = const { Cell::new(0) };
}

/// Every op set from now on gets this number or a higher one.
pub(super) fn next_number() -> u64 {
    NEXT.load(Ordering::Relaxed)
}

/// Even id of the running pass, or `0` when no pass runs.
pub(super) fn active_pass() -> u64 {
    PASS.get() & !1
}

/// True while the running step's gradient is left over from an earlier pass.
pub(crate) fn step_has_stale_grad() -> bool {
    PASS.get() & 1 != 0
}

#[derive(Clone)]
struct Step {
    number: u64,
    op: Rc<dyn BackwardOp>,
    spent: Rc<Cell<u64>>,
}

pub(super) fn numbered(op: Rc<dyn BackwardOp>, spent: Rc<Cell<u64>>) -> Rc<dyn BackwardOp> {
    Rc::new(Step { number: NEXT.fetch_add(1, Ordering::Relaxed), op, spent })
}

impl BackwardOp for Step {
    /// Inside a pass this only queues the op; outside it runs a whole pass.
    fn backward(&self) {
        let queued = PENDING
            .with_borrow_mut(|p| p.as_mut().map(|p| p.insert(self.number, self.clone())).is_some());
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

struct End;
impl Drop for End {
    fn drop(&mut self) {
        PENDING.take();
        PASS.set(0);
    }
}

fn pass(floor: u64, start: impl FnOnce()) {
    let _end = if active_pass() == 0 {
        PENDING.set(Some(Pending::new()));
        PASS.set((NEXT.fetch_add(1, Ordering::Relaxed) + 1) * 2);
        Some(End)
    } else {
        None
    };
    let pass = active_pass();
    start();
    let highest = || {
        PENDING.with_borrow_mut(|p| {
            let p = p.as_mut()?;
            if *p.last_key_value()?.0 >= floor {
                p.pop_last()
            } else {
                None
            }
        })
    };
    while let Some((number, step)) = highest() {
        let prev = step.spent.replace(pass);
        assert_ne!(
            prev, pass,
            "backward step {number} ran twice in this pass; \
             do not finish a nested pass past a step that the outer pass still uses"
        );
        PASS.set(pass | u64::from(prev != 0));
        step.op.backward();
    }
}
