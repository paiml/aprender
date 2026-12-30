//! An op whose output is used twice must still run once, with its full gradient.
//! When backward recursed from each user, these failed.

use crate::autograd::{add, backward, scale, BackwardOp, Tensor};
use std::cell::Cell;
use std::rc::Rc;

/// `n` chained residual steps `h = h + 0.5 h`.
fn residual_chain(x: &Tensor, n: usize) -> Tensor {
    (0..n).fold(x.clone(), |h, _| add(&h, &scale(&h, 0.5)))
}

#[test]
fn order_proof_output_used_twice() {
    let x = Tensor::from_vec(vec![1.0], true);
    let y = scale(&x, 1.0);
    let mut z = add(&y, &y);
    backward(&mut z, None);
    assert_eq!(x.grad().expect("gradient").to_vec(), vec![2.0]);
}

#[test]
fn order_proof_chained_residuals() {
    let got: Vec<f32> = (1..=3)
        .map(|n| {
            let x = Tensor::from_vec(vec![1.0], true);
            backward(&mut residual_chain(&x, n), None);
            x.grad().expect("gradient")[0]
        })
        .collect();
    assert_eq!(got, vec![1.5, 2.25, 3.375]);
}

struct CountingOp(Rc<Cell<usize>>);

impl BackwardOp for CountingOp {
    fn backward(&self) {
        self.0.set(self.0.get() + 1);
    }
}

#[test]
fn order_proof_leaf_side_op_runs_once() {
    let runs: Vec<usize> = (1..=10)
        .map(|n| {
            let count = Rc::new(Cell::new(0));
            let mut x = Tensor::from_vec(vec![1.0], true);
            x.set_backward_op(Rc::new(CountingOp(Rc::clone(&count))));
            backward(&mut residual_chain(&x, n), None);
            count.get()
        })
        .collect();
    assert_eq!(runs, vec![1; 10]);
}
