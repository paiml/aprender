//! Moving values by index, with a backward step: what a graph layer needs to
//! send node features along edges. The two steps are each other's adjoint.

use std::sync::Arc;

use super::grad_fn::GradFn;
use super::{is_grad_enabled, with_graph, Tensor};

/// `out[i] = x[picks[i]]` (flat indices into `x`), 0 where the pick is `None`.
pub(crate) fn take(x: &Tensor, picks: Vec<Option<usize>>, shape: &[usize]) -> Tensor {
    let data = picks
        .iter()
        .map(|p| p.map_or(0.0, |i| x.data()[i]))
        .collect();
    let from = x.shape().to_vec();
    record(
        Tensor::from_vec(data, shape),
        x,
        TakeBackward { picks, from },
    )
}

/// Row `r` of the result is row `rows[r]` of the 2D tensor `x`.
pub(crate) fn gather_rows(x: &Tensor, rows: &[usize]) -> Tensor {
    assert_eq!(
        x.ndim(),
        2,
        "gather_rows requires a 2D tensor, got shape {:?}",
        x.shape()
    );
    let (n, width) = (x.shape()[0], x.shape()[1]);
    for &r in rows {
        assert!(r < n, "gather_rows: row {r} out of bounds for {n} rows");
    }
    let picks = rows
        .iter()
        .flat_map(|&r| (0..width).map(move |j| Some(r * width + j)))
        .collect();
    take(x, picks, &[rows.len(), width])
}

/// Adds row `r` of the 2D tensor `x` into row `rows[r]` of `n` zero rows.
pub(crate) fn scatter_add_rows(x: &Tensor, rows: &[usize], n: usize) -> Tensor {
    assert_eq!(
        x.ndim(),
        2,
        "scatter_add_rows requires a 2D tensor, got shape {:?}",
        x.shape()
    );
    assert_eq!(
        rows.len(),
        x.shape()[0],
        "scatter_add_rows: rows length {} does not match input rows {}",
        rows.len(),
        x.shape()[0]
    );
    let width = x.shape()[1];
    let mut data = vec![0.0; n * width];
    for (r, &to) in rows.iter().enumerate() {
        assert!(
            to < n,
            "scatter_add_rows: target row {to} out of bounds for {n} rows"
        );
        for j in 0..width {
            data[to * width + j] += x.data()[r * width + j];
        }
    }
    let back = ScatterAddRowsBackward {
        rows: rows.to_vec(),
        width,
    };
    record(Tensor::from_vec(data, &[n, width]), x, back)
}

fn record(mut out: Tensor, x: &Tensor, step: impl GradFn + 'static) -> Tensor {
    if is_grad_enabled() && x.requires_grad_enabled() {
        out.requires_grad_(true);
        let step: Arc<dyn GradFn> = Arc::new(step);
        out.set_grad_fn(step.clone());
        with_graph(|graph| {
            graph.register_tensor(x.clone());
            graph.record(out.id(), step, vec![x.id()]);
        });
    }
    out
}

struct TakeBackward {
    picks: Vec<Option<usize>>,
    from: Vec<usize>,
}

impl GradFn for TakeBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let mut grad = vec![0.0; self.from.iter().product()];
        for (&pick, &g) in self.picks.iter().zip(grad_output.data()) {
            if let Some(i) = pick {
                grad[i] += g;
            }
        }
        vec![Tensor::from_vec(grad, &self.from)]
    }

    fn name(&self) -> &'static str {
        "TakeBackward"
    }
}

struct ScatterAddRowsBackward {
    rows: Vec<usize>,
    width: usize,
}

impl GradFn for ScatterAddRowsBackward {
    fn backward(&self, grad_output: &Tensor) -> Vec<Tensor> {
        let w = self.width;
        let grad = self
            .rows
            .iter()
            .flat_map(|&to| &grad_output.data()[to * w..(to + 1) * w])
            .copied()
            .collect();
        vec![Tensor::from_vec(grad, &[self.rows.len(), w])]
    }

    fn name(&self) -> &'static str {
        "ScatterAddRowsBackward"
    }
}

#[cfg(test)]
#[path = "by_index_tests.rs"]
mod tests;
