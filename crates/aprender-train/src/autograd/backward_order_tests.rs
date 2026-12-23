//! One backward pass must run each step once, after all users of its result.

use crate::autograd::{add, matmul_nt, swish, BackwardOp};
use crate::transformer::{Transformer, TransformerConfig};
use crate::Tensor;
use std::cell::Cell;
use std::rc::Rc;

struct Counted {
    x: Tensor,
    out_grad: Rc<std::cell::RefCell<Option<ndarray::Array1<f32>>>>,
    runs: Rc<Cell<usize>>,
}

impl BackwardOp for Counted {
    fn backward(&self) {
        self.runs.set(self.runs.get() + 1);
        let Some(g) = self.out_grad.borrow().clone() else { return };
        self.x.accumulate_grad(g);
        if let Some(op) = self.x.backward_op() {
            op.backward();
        }
    }
}

fn counted(x: &Tensor, all: &mut Vec<Rc<Cell<usize>>>) -> Tensor {
    let mut out = Tensor::new(x.data().clone(), true);
    let runs = Rc::new(Cell::new(0));
    all.push(runs.clone());
    let op = Counted { x: x.clone(), out_grad: out.grad_cell(), runs };
    out.set_backward_op(Rc::new(op));
    out
}

fn run_backward(out: &Tensor, seed: &[f32]) {
    out.set_grad(ndarray::Array1::from(seed.to_vec()));
    out.backward_op().expect("backward op").backward();
}

const IDS: [u32; 4] = [3, 141, 59, 265];

fn config(blocks: usize) -> TransformerConfig {
    let mut c = TransformerConfig::tiny();
    c.num_hidden_layers = blocks;
    c
}

/// `block` false is a chain over block 0's weights that uses each result once,
/// to show that the finite-difference check itself can be trusted.
fn logits(m: &Transformer, block: bool) -> Tensor {
    if block {
        return m.forward(&IDS);
    }
    let (s, h, v, i) = (IDS.len(), 64, 1000, 256);
    let l = &m.layers[0];
    let x = l.input_norm.forward_batched(&m.embed_tokens.forward(&IDS), s, h);
    let y = swish(&matmul_nt(&x, &l.ffn.w_gate, s, h, i));
    let z = matmul_nt(&y, &l.ffn.w_down, s, i, h);
    let n = l.post_attn_norm.forward_batched(&z, s, h);
    let head = Tensor::new(m.embed_tokens.weight.data().clone(), false);
    matmul_nt(&n, &head, s, h, v)
}

fn seed() -> Vec<f32> {
    (0..IDS.len() * 1000).map(|i| (i as f32 * 0.7371).sin()).collect()
}

fn loss(m: &Transformer, block: bool) -> f64 {
    let c = seed();
    logits(m, block).data().iter().zip(&c).map(|(&y, &c)| f64::from(y) * f64::from(c)).sum()
}

const NAMES: [&str; 6] = ["w_q", "w_o", "w_gate", "w_down", "input_norm", "post_norm"];

fn weight(m: &mut Transformer, k: usize) -> &mut Tensor {
    let l = &mut m.layers[0];
    match k {
        0 => &mut l.self_attn.w_q,
        1 => &mut l.self_attn.w_o,
        2 => &mut l.ffn.w_gate,
        3 => &mut l.ffn.w_down,
        4 => &mut l.input_norm.weight,
        _ => &mut l.post_attn_norm.weight,
    }
}

/// Worst relative error of the 3 largest gradients of each weight, block 0.
fn worst_errors(block: bool) -> Vec<f64> {
    let mut m = Transformer::new(&config(2));
    let out = logits(&m, block);
    run_backward(&out, &seed());
    let mut worst = Vec::new();
    let first = if block { 0 } else { 2 };
    for (k, name) in NAMES.iter().enumerate().skip(first) {
        let g = weight(&mut m, k).grad().expect("grad").to_vec();
        let mut idx: Vec<usize> = (0..g.len()).collect();
        idx.sort_by(|&a, &b| g[b].abs().total_cmp(&g[a].abs()));
        let mut w = 0.0_f64;
        for &i in &idx[..3] {
            let fd: Vec<f64> = [1e-2_f32, 3e-3]
                .iter()
                .map(|&eps| {
                    let old = weight(&mut m, k).data()[i];
                    let (hi, lo) = (old + eps, old - eps);
                    weight(&mut m, k).data_mut()[i] = hi;
                    let up = loss(&m, block);
                    weight(&mut m, k).data_mut()[i] = lo;
                    let down = loss(&m, block);
                    weight(&mut m, k).data_mut()[i] = old;
                    (up - down) / f64::from(hi - lo)
                })
                .collect();
            let err = (f64::from(g[i]) - fd[1]).abs() / fd[1].abs().max(1e-9);
            println!(
                "block={block} {name}[{i}] analytic {:.6} fd(1e-2) {:.6} fd(3e-3) {:.6} err {err:.4}",
                g[i], fd[0], fd[1]
            );
            w = w.max(err);
        }
        worst.push(w);
    }
    worst
}

#[test]
fn finite_difference_agrees_on_a_single_use_chain() {
    let e = worst_errors(false);
    assert!(e.iter().all(|&e| e < 0.02), "{e:?}");
}

#[test]
fn finite_difference_agrees_in_two_blocks() {
    let e = worst_errors(true);
    assert!(e.iter().all(|&e| e < 0.02), "{e:?}");
}

#[test]
#[ignore = "numbers only"]
fn backward_time_by_blocks() {
    for blocks in [1, 2, 4, 6] {
        let m = Transformer::new(&config(blocks));
        let out = m.forward(&IDS);
        let t = std::time::Instant::now();
        run_backward(&out, &seed());
        println!("blocks {blocks}: backward {:?}", t.elapsed());

        let w = Tensor::from_vec(vec![1.0], true);
        let mut all = Vec::new();
        let mut h = counted(&w, &mut all);
        for _ in 0..2 * blocks {
            let branch = counted(&h, &mut all);
            h = counted(&add(&h, &branch), &mut all);
        }
        run_backward(&h, &[1.0]);
        let total: usize = all.iter().map(|c| c.get()).sum();
        println!("  chain with {} skips: {} steps, {total} runs", 2 * blocks, all.len());
    }
}

/// Reads the gradient of `x_in` right after its inner graph, like the bridges.
struct Bridge {
    inner: Tensor,
    x_in: Tensor,
    x: Tensor,
    out_grad: Rc<std::cell::RefCell<Option<ndarray::Array1<f32>>>>,
}

impl BackwardOp for Bridge {
    fn backward(&self) {
        let Some(g) = self.out_grad.borrow().clone() else { return };
        self.inner.accumulate_grad(g);
        let op = self.inner.backward_op().expect("inner op");
        crate::autograd::finish(&self.x_in, || op.backward());
        self.x.accumulate_grad(self.x_in.take_grad().expect("inner graph has finished"));
        if let Some(op) = self.x.backward_op() {
            op.backward();
        }
    }
}

#[test]
fn nested_pass_leaves_older_steps_to_the_outer_pass() {
    let w = Tensor::from_vec(vec![1.0], true);
    let mut all = Vec::new();
    let x = counted(&w, &mut all);
    let x_in = Tensor::new(x.data().clone(), true);
    // the inner graph also reaches back to `x`, and `x` is used again outside
    let inner = add(&counted(&x_in, &mut all), &x);
    let mut out = Tensor::new(inner.data().clone(), true);
    let op = Bridge { inner, x_in, x: x.clone(), out_grad: out.grad_cell() };
    out.set_backward_op(Rc::new(op));
    run_backward(&add(&out, &x), &[1.0]);
    assert_eq!(w.grad().expect("grad").to_vec(), vec![3.0]);
    assert!(all.iter().all(|c| c.get() == 1));
}

#[test]
fn step_shared_by_nested_and_outer_pass_runs_once() {
    let (w, v) = (Tensor::from_vec(vec![1.0], true), Tensor::from_vec(vec![1.0], true));
    let cut = Tensor::new(w.data().clone(), true);
    let s = add(&cut, &v);
    let inner = crate::autograd::scale(&s, 3.0);
    let mut out = Tensor::new(inner.data().clone(), true);
    let op = Bridge { inner, x_in: cut, x: w.clone(), out_grad: out.grad_cell() };
    out.set_backward_op(Rc::new(op));
    let z = add(&out, &s);
    run_backward(&z, &[1.0]);
    assert_eq!(v.grad().expect("grad").to_vec(), vec![4.0]);
    assert_eq!(w.grad().expect("grad").to_vec(), vec![4.0]);
}

struct Panics;

impl BackwardOp for Panics {
    fn backward(&self) {
        panic!("planted");
    }
}

#[test]
fn pass_is_reset_after_a_panic() {
    let mut bad = Tensor::from_vec(vec![1.0], true);
    bad.set_backward_op(Rc::new(Panics));
    let op = bad.backward_op().expect("op");
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| op.backward())).is_err());
    let w = Tensor::from_vec(vec![1.0], true);
    run_backward(&crate::autograd::scale(&w, 2.0), &[1.0]);
    assert_eq!(w.grad().expect("grad").to_vec(), vec![2.0]);
}

#[test]
fn finish_outside_a_pass_loses_no_step() {
    let w = Tensor::from_vec(vec![1.0], true);
    let s = counted(&w, &mut Vec::new());
    // the cut is newer than `s`, and there is no outer pass to leave it to
    let cut = Tensor::from_vec(vec![0.0], true);
    s.set_grad(ndarray::Array1::from(vec![1.0]));
    let op = s.backward_op().expect("op");
    crate::autograd::finish(&cut, || op.backward());
    assert_eq!(w.grad().expect("no step was dropped").to_vec(), vec![1.0]);
}

/// Asks twice for a step that is newer than the cut, so each nested pass runs it.
struct Twice {
    x: Tensor,
    cut: Tensor,
}

impl BackwardOp for Twice {
    fn backward(&self) {
        for _ in 0..2 {
            let op = self.x.backward_op().expect("op");
            crate::autograd::finish(&self.cut, || op.backward());
        }
    }
}

#[test]
#[should_panic(expected = "ran twice")]
fn a_step_run_twice_in_one_pass_panics() {
    let cut = Tensor::from_vec(vec![0.0], true);
    let x = counted(&Tensor::from_vec(vec![1.0], true), &mut Vec::new());
    let mut y = Tensor::from_vec(vec![1.0], true);
    y.set_backward_op(Rc::new(Twice { x, cut }));
    run_backward(&y, &[1.0]);
}

/// Runs `inner` down to an old `cut` (running `shared` early), then adds another gradient to `shared`.
struct EarlyAdd {
    inner: Tensor,
    shared: Tensor,
    cut: Tensor,
}

impl BackwardOp for EarlyAdd {
    fn backward(&self) {
        crate::autograd::finish(&self.cut, || {
            self.inner.accumulate_grad(ndarray::Array1::ones(1));
            self.inner.backward_op().expect("inner op").backward();
        });
        self.shared.accumulate_grad(ndarray::Array1::ones(1));
    }
}

#[test]
#[should_panic(expected = "already ran in this pass")]
fn nested_pass_running_shared_step_early_panics() {
    let w = Tensor::from_vec(vec![1.0], true);
    let cut = Tensor::from_vec(vec![0.0], true);
    let shared = crate::autograd::scale(&w, 2.0);
    let inner = crate::autograd::scale(&shared, 5.0);
    let mut y = Tensor::from_vec(vec![1.0], true);
    y.set_backward_op(Rc::new(EarlyAdd { inner, shared, cut }));
    run_backward(&y, &[1.0]);
}

#[test]
#[should_panic(expected = "already ran in this pass")]
fn tensor_built_before_input_op_set_panics() {
    let w = Tensor::from_vec(vec![1.0], true);
    let mut x = Tensor::from_vec(vec![2.0], true);
    let y = crate::autograd::scale(&x, 3.0);
    let op = Counted { x: w, out_grad: x.grad_cell(), runs: Rc::new(Cell::new(0)) };
    x.set_backward_op(Rc::new(op));
    run_backward(&add(&x, &y), &[1.0]);
}

struct Replaceable {
    input: Rc<std::cell::RefCell<Tensor>>,
    out_grad: Rc<std::cell::RefCell<Option<ndarray::Array1<f32>>>>,
}

impl BackwardOp for Replaceable {
    fn backward(&self) {
        let Some(g) = self.out_grad.borrow().clone() else { return };
        let input = self.input.borrow().clone();
        input.accumulate_grad(g);
        if let Some(op) = input.backward_op() {
            op.backward();
        }
    }
}

#[test]
#[should_panic(expected = "already ran in this pass")]
fn tensor_whose_input_was_replaced_panics() {
    let w = Tensor::from_vec(vec![1.0], true);
    let slot = Rc::new(std::cell::RefCell::new(Tensor::from_vec(vec![1.0], true)));
    let mut out = Tensor::from_vec(vec![1.0], true);
    out.set_backward_op(Rc::new(Replaceable {
        input: Rc::clone(&slot),
        out_grad: out.grad_cell(),
    }));
    let newer = crate::autograd::scale(&w, 2.0);
    *slot.borrow_mut() = newer.clone();
    run_backward(&add(&out, &newer), &[1.0]);
}

#[test]
#[should_panic(expected = "already set")]
fn setting_backward_op_twice_panics() {
    let mut y = crate::autograd::scale(&Tensor::from_vec(vec![1.0], true), 2.0);
    y.set_backward_op(Rc::new(Panics));
}

#[test]
fn frozen_non_leaf_does_not_leak_stale_gradient() {
    let w = Tensor::from_vec(vec![1.0], true);
    let mut mid = crate::autograd::scale(&w, 2.0);
    crate::autograd::backward(&mut mid, None);
    assert_eq!(w.grad().expect("pass 1 grad").to_vec(), vec![2.0]);
    w.zero_grad();
    mid.set_requires_grad(false);
    assert!(mid.backward_op().is_none());
    let v = Tensor::from_vec(vec![3.0], true);
    let mut out = add(&mid, &v);
    crate::autograd::backward(&mut out, None);
    assert!(w.grad().is_none(), "frozen non-leaf must not leak stale grad");
    assert_eq!(v.grad().expect("trainable input grad").to_vec(), vec![1.0]);
}
