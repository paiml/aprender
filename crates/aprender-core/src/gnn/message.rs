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

/// Row `i` is the sum of the rows of `x` listed in `lists[i]`.
pub(crate) fn sum_rows(x: &Tensor, lists: &[Vec<usize>]) -> Tensor {
    let edges: Vec<_> = lists
        .iter()
        .enumerate()
        .flat_map(|(i, list)| list.iter().map(move |&r| (r, i, 1.0)))
        .collect();
    propagate(x, &edges, lists.len())
}

/// Row `i` is the mean of the rows of `x` listed in `lists[i]`, 0 for an empty list.
pub(crate) fn mean_rows(x: &Tensor, lists: &[Vec<usize>]) -> Tensor {
    let width = x.shape()[1];
    let counts = lists
        .iter()
        .flat_map(|list| std::iter::repeat_n(list.len().max(1) as f32, width))
        .collect();
    sum_rows(x, lists).div(&Tensor::from_vec(counts, &[lists.len(), width]))
}

/// Columns of `a` followed by the columns of `b`.
pub(crate) fn concat_cols(a: &Tensor, b: &Tensor) -> Tensor {
    let (left, right) = (a.shape()[1], b.shape()[1]);
    if a.shape()[0] == 0 {
        return Tensor::zeros(&[0, left + right]); // transpose refuses an empty tensor
    }
    let first: Vec<usize> = (0..left).collect();
    let second: Vec<usize> = (left..left + right).collect();
    scatter_add_rows(&a.transpose(), &first, left + right)
        .add(&scatter_add_rows(&b.transpose(), &second, left + right))
        .transpose()
}

/// Row `i`, column `j` is the largest `x[r][j]` over `r` in `lists[i]` (the first
/// one on a tie). It is 0 for an empty list and where `is_none` says so.
pub(crate) fn max_rows(x: &Tensor, lists: &[Vec<usize>], is_none: fn(f32) -> bool) -> Tensor {
    let width = x.shape()[1];
    let mut picks = Vec::with_capacity(lists.len() * width);
    for list in lists {
        for j in 0..width {
            let at = |r: &usize| x.data()[r * width + j];
            let max = list.iter().map(at).fold(f32::NEG_INFINITY, f32::max);
            let row = list.iter().find(|r| at(r) == max).or_else(|| list.first());
            picks.push(row.filter(|_| !is_none(max)).map(|&r| r * width + j));
        }
    }
    take(x, picks, &[lists.len(), width])
}

/// Each row divided by its L2 norm. A row whose norm is not above `eps` is divided by `small`.
pub(crate) fn unit_rows(x: &Tensor, eps: f32, small: f32) -> Tensor {
    let (n, width) = (x.shape()[0], x.shape()[1]);
    if n == 0 {
        return x.clone();
    }
    let squares = scatter_add_rows(&x.mul(x).transpose(), &vec![0; width], 1);
    let is_small: Vec<bool> = squares
        .data()
        .iter()
        .map(|s| s.is_nan() || s.sqrt() <= eps)
        .collect();
    // 1 is added under the root of a small row: its slope at 0 is infinite.
    let shift = is_small.iter().map(|&s| f32::from(u8::from(s))).collect();
    let norms = squares.add(&Tensor::from_vec(shift, &[1, n])).sqrt();
    let picks = (0..n * width)
        .map(|i| Some(i / width).filter(|&row| !is_small[row]))
        .collect();
    let fixed = (0..n * width)
        .map(|i| if is_small[i / width] { small } else { 0.0 })
        .collect();
    x.div(&take(&norms, picks, &[n, width]).add(&Tensor::from_vec(fixed, &[n, width])))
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
