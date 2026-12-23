//! Message passing built from recorded operations, so that gradients reach the
//! node features and every weight below them.

use crate::autograd::{gather_rows, scatter_add_rows, take, Tensor};

/// Node `n` gets the sum of `coef * x[src]` over the edges `(src, n, coef)`, in edge order.
pub(crate) fn propagate(x: &Tensor, edges: &[(usize, usize, f32)], n: usize) -> Tensor {
    let srcs: Vec<usize> = edges.iter().map(|e| e.0).collect();
    let dsts: Vec<usize> = edges.iter().map(|e| e.1).collect();
    let width = x.shape()[1];
    let coef = edges
        .iter()
        .flat_map(|e| std::iter::repeat_n(e.2, width))
        .collect();
    let messages = gather_rows(x, &srcs).mul(&Tensor::from_vec(coef, &[edges.len(), width]));
    scatter_add_rows(&messages, &dsts, n)
}

/// Multi-head attention over the edges `(src, dst)` entering each node.
///
/// `h` holds `[nodes, heads * d]` features, `a_src` and `a_dst` `[heads, d]` weights.
/// Per head, `alpha` is the softmax over the edges entering a node of
/// `LeakyReLU(a_src · h[src] + a_dst · h[dst])`, and the node gets
/// `Σ scale * alpha * h[src]` (0 when no edge enters it).
pub(crate) fn attend(
    h: &Tensor,
    a_src: &Tensor,
    a_dst: &Tensor,
    edges: &[(usize, usize)],
    slope: f32,
    scale: f32,
) -> Tensor {
    let (n, width) = (h.shape()[0], h.shape()[1]);
    let (heads, d, e) = (a_src.shape()[0], a_src.shape()[1], edges.len());
    if e == 0 {
        return Tensor::zeros(&[n, width]);
    }
    let srcs: Vec<usize> = edges.iter().map(|edge| edge.0).collect();
    let dsts: Vec<usize> = edges.iter().map(|edge| edge.1).collect();
    let (h_src, h_dst) = (gather_rows(h, &srcs), gather_rows(h, &dsts));
    let per_edge = |a: &Tensor| {
        let picks = (0..e * width).map(|i| Some(i % width)).collect();
        take(a, picks, &[e, width])
    };
    let products = h_src
        .mul(&per_edge(a_src))
        .add(&h_dst.mul(&per_edge(a_dst)));
    // Sum the d products of each head: [e * heads, d] -> [e, heads]
    let columns = products.view(&[e * heads, d]).transpose();
    let scores = scatter_add_rows(&columns, &vec![0; d], 1)
        .view(&[e, heads])
        .leaky_relu(slope);

    // The largest score per node and head is a constant: softmax ignores a shift.
    let mut max = vec![f32::NEG_INFINITY; n * heads];
    for (i, &score) in scores.data().iter().enumerate() {
        let slot = &mut max[dsts[i / heads] * heads + i % heads];
        *slot = slot.max(score);
    }
    let shift = (0..e * heads)
        .map(|i| max[dsts[i / heads] * heads + i % heads])
        .collect();
    let exp = scores.sub(&Tensor::from_vec(shift, &[e, heads])).exp();
    let total = gather_rows(&scatter_add_rows(&exp, &dsts, n), &dsts);
    let alpha = exp.div(&total);

    let picks = (0..e * width)
        .map(|i| Some(i / width * heads + i % width / d))
        .collect();
    let scales = Tensor::from_vec(vec![scale; e * width], &[e, width]);
    let messages = h_src.mul(&take(&alpha, picks, &[e, width]).mul(&scales));
    scatter_add_rows(&messages, &dsts, n)
}
