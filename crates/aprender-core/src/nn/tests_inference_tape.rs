//! Forwards with no backward: what each one leaves on this thread's tape.

use super::{LayerNorm, Linear, Module, GELU};
use crate::autograd::{clear_graph, graph_tape_len, no_grad, Tensor};

struct Small {
    up: Linear,
    norm: LayerNorm,
    gelu: GELU,
    down: Linear,
}

impl Small {
    /// Built by the constructors: every weight asks for a gradient.
    fn new() -> Self {
        Self {
            up: Linear::with_seed(4, 8, Some(1)),
            norm: LayerNorm::new(&[8]),
            gelu: GELU::new(),
            down: Linear::with_seed(8, 2, Some(2)),
        }
    }

    /// Weights replaced by plain tensors, as the BERT loader behind
    /// `apr embed` and `apr rerank` does.
    fn loaded() -> Self {
        let plain = |shape: &[usize]| Tensor::from_vec(vec![0.5; shape.iter().product()], shape);
        let mut m = Self::new();
        m.up.set_weight(plain(&[8, 4]));
        m.up.set_bias(plain(&[8]));
        m.norm.set_weight(plain(&[8]));
        m.norm.set_bias(plain(&[8]));
        m.down.set_weight(plain(&[2, 8]));
        m.down.set_bias(plain(&[2]));
        m
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let h = self.norm.forward(&self.up.forward(x));
        self.down.forward(&self.gelu.forward(&h))
    }
}

/// Tape length after 1, 10 and 1000 calls on an empty tape.
fn lengths(call: impl Fn()) -> [usize; 3] {
    clear_graph();
    let mut out = [0; 3];
    for n in 1..=1000 {
        call();
        match n {
            1 => out[0] = graph_tape_len(),
            10 => out[1] = graph_tape_len(),
            1000 => out[2] = graph_tape_len(),
            _ => {}
        }
    }
    clear_graph();
    out
}

fn input() -> Tensor {
    Tensor::from_vec(vec![0.25; 4], &[1, 4])
}

#[test]
fn inference_tape_stays_empty_with_loaded_weights_and_under_no_grad() {
    let x = input();
    let loaded = Small::loaded();
    let fresh = Small::new();
    let as_commands = lengths(|| drop(loaded.forward(&x)));
    let guarded = lengths(|| drop(no_grad(|| fresh.forward(&x))));
    println!("tape loaded={as_commands:?} no_grad={guarded:?}");
    assert_eq!(as_commands, [0, 0, 0]);
    assert_eq!(guarded, [0, 0, 0]);
}

#[test]
fn inference_tape_grows_with_every_call_without_no_grad() {
    let x = input();
    let mut fresh = Small::new();
    let training_mode = lengths(|| drop(fresh.forward(&x)));
    fresh.up.eval();
    fresh.norm.eval();
    fresh.down.eval();
    let eval_mode = lengths(|| drop(fresh.forward(&x)));
    println!("tape train={training_mode:?} eval={eval_mode:?}");
    let per_call = training_mode[0];
    assert!(per_call > 0);
    assert_eq!(training_mode, [per_call, 10 * per_call, 1000 * per_call]);
    assert_eq!(eval_mode, training_mode, "eval() does not stop recording");
}
