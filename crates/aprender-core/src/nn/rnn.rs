//! Recurrent Neural Network layers.
//!
//! # Layers
//! - GRU: Gated Recurrent Unit (Cho et al., 2014)
//! - LSTM: Long Short-Term Memory (Hochreiter & Schmidhuber, 1997)

use std::sync::Arc;

use super::linear::Linear;
use super::module::Module;
use crate::autograd::{is_grad_enabled, with_graph, GradFn, Tensor};

/// Gated Recurrent Unit (GRU) layer.
///
/// ```text
/// r_t = σ(W_ir @ x_t + W_hr @ h_{t-1} + b_r)  // reset gate
/// z_t = σ(W_iz @ x_t + W_hz @ h_{t-1} + b_z)  // update gate
/// n_t = tanh(W_in @ x_t + r_t * (W_hn @ h_{t-1}) + b_n)  // candidate
/// h_t = (1 - z_t) * n_t + z_t * h_{t-1}  // hidden state
/// ```
pub struct GRU {
    input_size: usize,
    hidden_size: usize,
    // Gates: reset, update, new
    w_ir: Linear,
    w_hr: Linear,
    w_iz: Linear,
    w_hz: Linear,
    w_in: Linear,
    w_hn: Linear,
    training: bool,
}

impl GRU {
    #[must_use]
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            input_size,
            hidden_size,
            w_ir: Linear::new(input_size, hidden_size),
            w_hr: Linear::new(hidden_size, hidden_size),
            w_iz: Linear::new(input_size, hidden_size),
            w_hz: Linear::new(hidden_size, hidden_size),
            w_in: Linear::new(input_size, hidden_size),
            w_hn: Linear::new(hidden_size, hidden_size),
            training: true,
        }
    }

    /// Forward pass for single timestep.
    #[must_use]
    pub fn forward_step(&self, x: &Tensor, h: &Tensor) -> Tensor {
        // Reset gate
        let r = sigmoid_tensor(&add_tensors(&self.w_ir.forward(x), &self.w_hr.forward(h)));

        // Update gate
        let z = sigmoid_tensor(&add_tensors(&self.w_iz.forward(x), &self.w_hz.forward(h)));

        // Candidate hidden state
        let n = tanh_tensor(&add_tensors(
            &self.w_in.forward(x),
            &mul_tensors(&r, &self.w_hn.forward(h)),
        ));

        // New hidden state: (1-z)*n + z*h
        let one_minus_z = sub_from_one(&z);
        add_tensors(&mul_tensors(&one_minus_z, &n), &mul_tensors(&z, h))
    }

    /// Forward pass for sequence [batch, `seq_len`, `input_size`].
    #[must_use]
    pub fn forward_sequence(&self, x: &Tensor, h0: Option<&Tensor>) -> (Tensor, Tensor) {
        let batch = x.shape()[0];
        let seq_len = x.shape()[1];

        let mut h = match h0 {
            Some(h) => h.clone(),
            None => Tensor::zeros(&[batch, self.hidden_size]),
        };

        let mut steps = Vec::with_capacity(seq_len);

        for t in 0..seq_len {
            let xt = slice_timestep(x, t);
            h = self.forward_step(&xt, &h);
            steps.push(h.clone());
        }

        let output = stack_steps(&steps, batch, self.hidden_size);
        (output, h)
    }

    #[must_use]
    pub fn input_size(&self) -> usize {
        self.input_size
    }

    #[must_use]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }
}

impl Module for GRU {
    fn forward(&self, input: &Tensor) -> Tensor {
        let (output, _) = self.forward_sequence(input, None);
        output
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut p = self.w_ir.parameters();
        p.extend(self.w_hr.parameters());
        p.extend(self.w_iz.parameters());
        p.extend(self.w_hz.parameters());
        p.extend(self.w_in.parameters());
        p.extend(self.w_hn.parameters());
        p
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut p = self.w_ir.parameters_mut();
        p.extend(self.w_hr.parameters_mut());
        p.extend(self.w_iz.parameters_mut());
        p.extend(self.w_hz.parameters_mut());
        p.extend(self.w_in.parameters_mut());
        p.extend(self.w_hn.parameters_mut());
        p
    }

    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn training(&self) -> bool {
        self.training
    }
}

impl std::fmt::Debug for GRU {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GRU")
            .field("input_size", &self.input_size)
            .field("hidden_size", &self.hidden_size)
            .finish_non_exhaustive()
    }
}

// Helper functions
/// ONE PATH: Delegates to `nn::functional::sigmoid` (UCBD §4).
fn sigmoid_tensor(x: &Tensor) -> Tensor {
    crate::nn::functional::sigmoid(x)
}

/// ONE PATH: Delegates to `nn::functional::tanh` (UCBD §4).
fn tanh_tensor(x: &Tensor) -> Tensor {
    crate::nn::functional::tanh(x)
}

/// ONE PATH: Delegates to `Tensor::add` (UCBD §4).
fn add_tensors(a: &Tensor, b: &Tensor) -> Tensor {
    a.add(b)
}

fn mul_tensors(a: &Tensor, b: &Tensor) -> Tensor {
    a.mul(b)
}

fn sub_from_one(x: &Tensor) -> Tensor {
    Tensor::ones(x.shape()).sub(x)
}

fn slice_timestep(x: &Tensor, t: usize) -> Tensor {
    let (batch, seq_len, input_size) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let picks = (0..batch).map(|b| (0, b * seq_len + t)).collect();
    gather_rows(&[x], picks, input_size, &[batch, input_size])
}

/// The hidden states step by step, in the order `[step][sample]`.
fn stack_steps(steps: &[Tensor], batch: usize, hidden: usize) -> Tensor {
    let picks = (0..steps.len())
        .flat_map(|t| (0..batch).map(move |b| (t, b)))
        .collect();
    let sources: Vec<&Tensor> = steps.iter().collect();
    gather_rows(&sources, picks, hidden, &[batch, steps.len(), hidden])
}

/// Builds a tensor of `shape` from rows of `row` values: `picks[i]` names the
/// source, and the row in it, that becomes row `i`.
fn gather_rows(
    sources: &[&Tensor],
    picks: Vec<(usize, usize)>,
    row: usize,
    shape: &[usize],
) -> Tensor {
    let data: Vec<f32> = picks
        .iter()
        .flat_map(|&(s, r)| &sources[s].data()[r * row..(r + 1) * row])
        .copied()
        .collect();
    let mut result = Tensor::from_vec(data, shape);
    let wanted = || sources.iter().filter(|t| t.requires_grad_enabled());
    if is_grad_enabled() && wanted().next().is_some() {
        let shapes = sources
            .iter()
            .map(|t| t.requires_grad_enabled().then(|| t.shape().to_vec()))
            .collect();
        let grad_fn: Arc<dyn GradFn> = Arc::new(GatherBackward { shapes, picks, row });
        result.requires_grad_(true);
        result.set_grad_fn(grad_fn.clone());
        with_graph(|graph| {
            for &source in wanted() {
                graph.register_tensor(source.clone());
            }
            let ids = wanted().map(|t| t.id()).collect();
            graph.record(result.id(), grad_fn, ids);
        });
    }
    result
}

/// Backward step of [`gather_rows`]: each row goes back where it came from.
struct GatherBackward {
    /// `None` for a source that takes no gradient.
    shapes: Vec<Option<Vec<usize>>>,
    picks: Vec<(usize, usize)>,
    row: usize,
}

impl GradFn for GatherBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let zeros = |s: &Vec<usize>| vec![0.0; s.iter().product()];
        let mut grads: Vec<Option<Vec<f32>>> =
            self.shapes.iter().map(|s| s.as_ref().map(zeros)).collect();
        let rows = grad_output.data().chunks(self.row.max(1));
        for (from, &(s, r)) in rows.zip(&self.picks) {
            if let Some(grad) = &mut grads[s] {
                for (to, g) in grad[r * self.row..].iter_mut().zip(from) {
                    *to += g;
                }
            }
        }
        grads
            .into_iter()
            .zip(&self.shapes)
            .filter_map(|(grad, shape)| Some(Tensor::from_vec(grad?, shape.as_ref()?)))
            .collect()
    }

    fn name(&self) -> &'static str {
        "GatherBackward"
    }
}

/// Bidirectional RNN wrapper.
///
/// Processes sequence in both forward and backward directions,
/// concatenating outputs.
pub struct Bidirectional {
    forward_rnn: GRU,
    backward_rnn: GRU,
    input_size: usize,
    hidden_size: usize,
    training: bool,
}

impl Bidirectional {
    #[must_use]
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            forward_rnn: GRU::new(input_size, hidden_size),
            backward_rnn: GRU::new(input_size, hidden_size),
            input_size,
            hidden_size,
            training: true,
        }
    }

    /// Forward pass returns concatenated [forward; backward] outputs.
    #[must_use]
    pub fn forward_sequence(&self, x: &Tensor) -> (Tensor, Tensor, Tensor) {
        let batch = x.shape()[0];
        let seq_len = x.shape()[1];

        // Forward pass
        let (fwd_out, fwd_h) = self.forward_rnn.forward_sequence(x, None);

        // Backward pass (reverse sequence)
        let x_rev = reverse_sequence(x);
        let (bwd_out_rev, bwd_h) = self.backward_rnn.forward_sequence(&x_rev, None);
        let bwd_out = reverse_sequence(&bwd_out_rev);

        // Concatenate outputs
        let output = concat_last_dim(&fwd_out, &bwd_out, batch, seq_len, self.hidden_size);

        (output, fwd_h, bwd_h)
    }

    #[must_use]
    pub fn output_size(&self) -> usize {
        self.hidden_size * 2
    }

    #[must_use]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }
}

impl Module for Bidirectional {
    fn forward(&self, input: &Tensor) -> Tensor {
        let (output, _, _) = self.forward_sequence(input);
        output
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut p = self.forward_rnn.parameters();
        p.extend(self.backward_rnn.parameters());
        p
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut p = self.forward_rnn.parameters_mut();
        p.extend(self.backward_rnn.parameters_mut());
        p
    }

    fn train(&mut self) {
        self.training = true;
        self.forward_rnn.train();
        self.backward_rnn.train();
    }

    fn eval(&mut self) {
        self.training = false;
        self.forward_rnn.eval();
        self.backward_rnn.eval();
    }

    fn training(&self) -> bool {
        self.training
    }
}

impl std::fmt::Debug for Bidirectional {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bidirectional")
            .field("input_size", &self.input_size)
            .field("hidden_size", &self.hidden_size)
            .finish_non_exhaustive()
    }
}

fn reverse_sequence(x: &Tensor) -> Tensor {
    let (batch, seq_len, features) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let mut data = vec![0.0; batch * seq_len * features];

    for b in 0..batch {
        for t in 0..seq_len {
            let src = b * seq_len * features + t * features;
            let dst = b * seq_len * features + (seq_len - 1 - t) * features;
            data[dst..dst + features].copy_from_slice(&x.data()[src..src + features]);
        }
    }
    Tensor::new(&data, &[batch, seq_len, features])
}

fn concat_last_dim(a: &Tensor, b: &Tensor, batch: usize, seq_len: usize, hidden: usize) -> Tensor {
    let out_size = hidden * 2;
    let mut data = vec![0.0; batch * seq_len * out_size];

    for ba in 0..batch {
        for t in 0..seq_len {
            let dst = ba * seq_len * out_size + t * out_size;
            let src_a = ba * seq_len * hidden + t * hidden;
            let src_b = ba * seq_len * hidden + t * hidden;

            data[dst..dst + hidden].copy_from_slice(&a.data()[src_a..src_a + hidden]);
            data[dst + hidden..dst + out_size].copy_from_slice(&b.data()[src_b..src_b + hidden]);
        }
    }
    Tensor::new(&data, &[batch, seq_len, out_size])
}

/// Long Short-Term Memory (LSTM) layer.
///
/// Standard LSTM with forget, input, output gates and cell state.
///
/// ```text
/// f_t = σ(W_if @ x_t + W_hf @ h_{t-1} + b_f)  // forget gate
/// i_t = σ(W_ii @ x_t + W_hi @ h_{t-1} + b_i)  // input gate
/// g_t = tanh(W_ig @ x_t + W_hg @ h_{t-1} + b_g)  // candidate cell
/// o_t = σ(W_io @ x_t + W_ho @ h_{t-1} + b_o)  // output gate
/// c_t = f_t * c_{t-1} + i_t * g_t  // cell state
/// h_t = o_t * tanh(c_t)  // hidden state
/// ```
///
/// # Reference
///
/// Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation.
pub struct LSTM {
    input_size: usize,
    hidden_size: usize,
    // Gates: forget, input, cell, output
    w_if: Linear,
    w_hf: Linear,
    w_ii: Linear,
    w_hi: Linear,
    w_ig: Linear,
    w_hg: Linear,
    w_io: Linear,
    w_ho: Linear,
    training: bool,
}

impl LSTM {
    #[must_use]
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            input_size,
            hidden_size,
            w_if: Linear::new(input_size, hidden_size),
            w_hf: Linear::new(hidden_size, hidden_size),
            w_ii: Linear::new(input_size, hidden_size),
            w_hi: Linear::new(hidden_size, hidden_size),
            w_ig: Linear::new(input_size, hidden_size),
            w_hg: Linear::new(hidden_size, hidden_size),
            w_io: Linear::new(input_size, hidden_size),
            w_ho: Linear::new(hidden_size, hidden_size),
            training: true,
        }
    }

    /// Forward pass for single timestep.
    #[must_use]
    pub fn forward_step(&self, x: &Tensor, h: &Tensor, c: &Tensor) -> (Tensor, Tensor) {
        // Forget gate
        let f = sigmoid_tensor(&add_tensors(&self.w_if.forward(x), &self.w_hf.forward(h)));

        // Input gate
        let i = sigmoid_tensor(&add_tensors(&self.w_ii.forward(x), &self.w_hi.forward(h)));

        // Candidate cell
        let g = tanh_tensor(&add_tensors(&self.w_ig.forward(x), &self.w_hg.forward(h)));

        // Output gate
        let o = sigmoid_tensor(&add_tensors(&self.w_io.forward(x), &self.w_ho.forward(h)));

        // New cell state: c_t = f * c_{t-1} + i * g
        let c_new = add_tensors(&mul_tensors(&f, c), &mul_tensors(&i, &g));

        // New hidden state: h_t = o * tanh(c_t)
        let h_new = mul_tensors(&o, &tanh_tensor(&c_new));

        (h_new, c_new)
    }

    /// Forward pass for sequence [batch, `seq_len`, `input_size`].
    #[must_use]
    pub fn forward_sequence(
        &self,
        x: &Tensor,
        h0: Option<&Tensor>,
        c0: Option<&Tensor>,
    ) -> (Tensor, Tensor, Tensor) {
        let batch = x.shape()[0];
        let seq_len = x.shape()[1];

        let mut h = match h0 {
            Some(h) => h.clone(),
            None => Tensor::zeros(&[batch, self.hidden_size]),
        };

        let mut c = match c0 {
            Some(c) => c.clone(),
            None => Tensor::zeros(&[batch, self.hidden_size]),
        };

        let mut steps = Vec::with_capacity(seq_len);

        for t in 0..seq_len {
            let xt = slice_timestep(x, t);
            let (h_new, c_new) = self.forward_step(&xt, &h, &c);
            h = h_new;
            c = c_new;
            steps.push(h.clone());
        }

        let output = stack_steps(&steps, batch, self.hidden_size);
        (output, h, c)
    }

    #[must_use]
    pub fn input_size(&self) -> usize {
        self.input_size
    }

    #[must_use]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }
}

impl Module for LSTM {
    fn forward(&self, input: &Tensor) -> Tensor {
        let (output, _, _) = self.forward_sequence(input, None, None);
        output
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut p = self.w_if.parameters();
        p.extend(self.w_hf.parameters());
        p.extend(self.w_ii.parameters());
        p.extend(self.w_hi.parameters());
        p.extend(self.w_ig.parameters());
        p.extend(self.w_hg.parameters());
        p.extend(self.w_io.parameters());
        p.extend(self.w_ho.parameters());
        p
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut p = self.w_if.parameters_mut();
        p.extend(self.w_hf.parameters_mut());
        p.extend(self.w_ii.parameters_mut());
        p.extend(self.w_hi.parameters_mut());
        p.extend(self.w_ig.parameters_mut());
        p.extend(self.w_hg.parameters_mut());
        p.extend(self.w_io.parameters_mut());
        p.extend(self.w_ho.parameters_mut());
        p
    }

    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn training(&self) -> bool {
        self.training
    }
}

impl std::fmt::Debug for LSTM {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LSTM")
            .field("input_size", &self.input_size)
            .field("hidden_size", &self.hidden_size)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[path = "rnn_tests.rs"]
mod tests;
