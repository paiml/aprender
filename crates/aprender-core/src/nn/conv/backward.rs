//! Backward step of the convolution layers. A 1D signal is an image of height
//! one, so the layers share it.

use std::sync::Arc;

use crate::autograd::{is_grad_enabled, with_graph, GradFn, Tensor};

/// Gradients of `conv(input, weight) + bias`: the reverse of im2col.
struct ConvBackward {
    /// Kept only when the weight takes a gradient.
    input: Option<Tensor>,
    /// Kept only when the input takes a gradient.
    weight: Option<Tensor>,
    input_shape: Vec<usize>,
    weight_shape: Vec<usize>,
    stride: (usize, usize),
    padding: (usize, usize),
    bias: bool,
}

/// `[a, b, c]` as `[a, b, 1, c]`.
fn dims4(shape: &[usize]) -> [usize; 4] {
    match *shape {
        [a, b, c] => [a, b, 1, c],
        _ => [shape[0], shape[1], shape[2], shape[3]],
    }
}

impl GradFn for ConvBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let [n, ic, h, w] = dims4(&self.input_shape);
        let [oc, _, kh, kw] = dims4(&self.weight_shape);
        let ((sh, sw), (ph, pw)) = (self.stride, self.padding);
        let out_h = (h + 2 * ph - kh) / sh + 1;
        let out_w = (w + 2 * pw - kw) / sw + 1;
        let mut d_input = vec![0.0; n * ic * h * w];
        let mut d_weight = vec![0.0; oc * ic * kh * kw];
        let mut d_bias = vec![0.0; oc];

        for (at, &g) in grad_output.data().iter().enumerate() {
            let (oh, ow) = (at / out_w % out_h, at % out_w);
            let out_channel = at / (out_h * out_w) % oc;
            let sample = at / (oc * out_h * out_w);
            d_bias[out_channel] += g;
            for tap in 0..ic * kh * kw {
                let (c, y, x) = (tap / (kh * kw), tap / kw % kh, tap % kw);
                // A position in the padding has no input to return to.
                let ih = (oh * sh + y).checked_sub(ph).filter(|&i| i < h);
                let iw = (ow * sw + x).checked_sub(pw).filter(|&i| i < w);
                let (Some(ih), Some(iw)) = (ih, iw) else {
                    continue;
                };
                let i = ((sample * ic + c) * h + ih) * w + iw;
                let k = out_channel * ic * kh * kw + tap;
                if let Some(weight) = &self.weight {
                    d_input[i] += g * weight.data()[k];
                }
                if let Some(input) = &self.input {
                    d_weight[k] += g * input.data()[i];
                }
            }
        }

        // Same order as the operands in `record`.
        let mut grads = Vec::new();
        if self.weight.is_some() {
            grads.push(Tensor::from_vec(d_input, &self.input_shape));
        }
        if self.input.is_some() {
            grads.push(Tensor::from_vec(d_weight, &self.weight_shape));
        }
        if self.bias {
            grads.push(Tensor::from_vec(d_bias, &[oc]));
        }
        grads
    }

    fn name(&self) -> &'static str {
        "ConvBackward"
    }
}

/// Records one backward step for the layer that made `result`. An operand that
/// needs no gradient is left out, and nothing is kept for its gradient.
pub(super) fn record(
    result: &mut Tensor,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize),
    padding: (usize, usize),
) {
    let wants_input = input.requires_grad_enabled();
    let wants_weight = weight.requires_grad_enabled();
    let operands: Vec<&Tensor> = [Some(input), Some(weight), bias]
        .into_iter()
        .flatten()
        .filter(|t| t.requires_grad_enabled())
        .collect();
    if !is_grad_enabled() || operands.is_empty() {
        return;
    }
    let grad_fn: Arc<dyn GradFn> = Arc::new(ConvBackward {
        input: wants_weight.then(|| input.clone()),
        weight: wants_input.then(|| weight.clone()),
        input_shape: input.shape().to_vec(),
        weight_shape: weight.shape().to_vec(),
        stride,
        padding,
        bias: bias.is_some_and(|b| b.requires_grad_enabled()),
    });
    result.requires_grad_(true);
    result.set_grad_fn(grad_fn.clone());
    with_graph(|graph| {
        for operand in &operands {
            graph.register_tensor((*operand).clone());
        }
        let ids = operands.iter().map(|t| t.id()).collect();
        graph.record(result.id(), grad_fn, ids);
    });
}
