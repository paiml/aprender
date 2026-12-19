//! Einstein summation via TTGT (Transpose-Transpose-GEMM-Transpose).
//!
//! Parses subscript notation like `"ijk,jkl->il"` and reduces tensor
//! contractions to matrix multiplication.
//!
//! Contract: `contracts/tensor-einsum-f32-v1.yaml`.

use crate::error::TensorError;
use crate::tensor::{element_count, Tensor};
use std::collections::HashMap;

/// Parsed einsum subscript describing one contraction.
#[derive(Debug)]
struct EinsumPlan {
    /// Index labels for each input tensor.
    input_labels: Vec<Vec<char>>,
    /// Index labels for the output tensor.
    output_labels: Vec<char>,
}

/// Reject an output part with a label that is not a lowercase letter,
/// or with one label on two axes: every term of the sum would then be
/// added more than once.
fn check_output_part(output_labels: &[char]) -> Result<(), TensorError> {
    for (at, &c) in output_labels.iter().enumerate() {
        if !c.is_ascii_lowercase() {
            return Err(TensorError::InvalidSubscript(format!(
                "output label must be lowercase ascii, got '{c}'"
            )));
        }
        if output_labels[..at].contains(&c) {
            return Err(TensorError::InvalidSubscript(format!(
                "output index '{c}' appears more than once"
            )));
        }
    }
    Ok(())
}

/// Parse an einsum subscript string like `"ijk,jkl->il"`.
fn parse_subscripts(subscripts: &str) -> Result<EinsumPlan, TensorError> {
    let parts: Vec<&str> = subscripts.split("->").collect();
    if parts.len() != 2 {
        return Err(TensorError::InvalidSubscript(
            "expected exactly one '->' separator".into(),
        ));
    }

    let input_part = parts[0];
    let output_part = parts[1];

    let input_labels: Vec<Vec<char>> = input_part.split(',').map(|s| s.chars().collect()).collect();

    if input_labels.is_empty() {
        return Err(TensorError::InvalidSubscript(
            "no input tensors specified".into(),
        ));
    }

    for labels in &input_labels {
        for &c in labels {
            if !c.is_ascii_lowercase() {
                return Err(TensorError::InvalidSubscript(format!(
                    "index label must be lowercase ascii, got '{c}'"
                )));
            }
        }
    }

    let output_labels: Vec<char> = output_part.chars().collect();
    check_output_part(&output_labels)?;

    Ok(EinsumPlan {
        input_labels,
        output_labels,
    })
}

/// Build a map from index label to dimension size, validating consistency.
fn build_index_sizes(
    plan: &EinsumPlan,
    shapes: &[&[usize]],
) -> Result<HashMap<char, usize>, TensorError> {
    let mut sizes: HashMap<char, usize> = HashMap::new();

    for (t, labels) in plan.input_labels.iter().enumerate() {
        let shape = shapes[t];
        if labels.len() != shape.len() {
            return Err(TensorError::InvalidSubscript(format!(
                "input {} has {} labels but shape has {} dims",
                t,
                labels.len(),
                shape.len()
            )));
        }
        for (&label, &dim) in labels.iter().zip(shape.iter()) {
            if let Some(&existing) = sizes.get(&label) {
                if existing != dim {
                    return Err(TensorError::ContractionDimensionMismatch {
                        index: label,
                        size_a: existing,
                        size_b: dim,
                    });
                }
            } else {
                sizes.insert(label, dim);
            }
        }
    }

    Ok(sizes)
}

/// Perform Einstein summation on two input tensors.
///
/// Supports subscript notation like `"ijk,jkl->il"`.
/// Reduces tensor contractions to explicit loops (TTGT strategy).
///
/// # Errors
///
/// Returns error if subscripts are invalid or dimensions don't match.
pub fn einsum(subscripts: &str, a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    einsum_binary(subscripts, a, b)
}

/// Perform Einstein summation on an arbitrary number of input tensors.
///
/// Supports subscript notation like `"ij,jk,kl->il"` with pairwise reduction.
/// For 2 inputs, delegates directly. For N>2 inputs, reduces left-to-right.
///
/// # Errors
///
/// Returns error if subscripts are invalid or dimensions don't match.
pub fn einsum_nary(subscripts: &str, inputs: &[&Tensor]) -> Result<Tensor, TensorError> {
    let plan = parse_subscripts(subscripts)?;

    if plan.input_labels.len() != inputs.len() {
        return Err(TensorError::InvalidSubscript(format!(
            "subscript has {} inputs but {} tensors provided",
            plan.input_labels.len(),
            inputs.len()
        )));
    }

    if inputs.is_empty() {
        return Err(TensorError::InvalidSubscript(
            "no input tensors specified".into(),
        ));
    }

    if inputs.len() == 1 {
        // Single tensor: just select/sum as needed
        return einsum_single(&plan, inputs[0]);
    }

    if inputs.len() == 2 {
        return einsum_binary(subscripts, inputs[0], inputs[1]);
    }

    // The pairwise steps below see only the labels they need, so the
    // whole subscript is checked here: one size for each label, and
    // every output label in an input.
    let shapes: Vec<&[usize]> = inputs.iter().map(|t| t.shape()).collect();
    let index_sizes = build_index_sizes(&plan, &shapes)?;
    validate_output_labels(&plan.output_labels, &index_sizes)?;

    // N-ary: pairwise left-to-right reduction
    // First contraction: inputs[0] and inputs[1]
    let mut result = reduce_pair(
        inputs[0],
        inputs[1],
        &plan.input_labels[0],
        &plan.input_labels[1],
        &plan.output_labels,
        &plan.input_labels[2..],
    )?;

    // Track which labels the current result carries
    let mut result_labels = intermediate_labels(
        &plan.input_labels[0],
        &plan.input_labels[1],
        &plan.output_labels,
        &plan.input_labels[2..],
    );

    // Contract remaining inputs one at a time
    for i in 2..inputs.len() {
        let next = reduce_pair(
            &result,
            inputs[i],
            &result_labels,
            &plan.input_labels[i],
            &plan.output_labels,
            &plan.input_labels[i + 1..],
        )?;
        result_labels = intermediate_labels(
            &result_labels,
            &plan.input_labels[i],
            &plan.output_labels,
            &plan.input_labels[i + 1..],
        );
        result = next;
    }

    Ok(result)
}

/// Compute intermediate labels for a pair contraction.
/// Keep all labels that appear in the final output or in remaining inputs.
fn intermediate_labels(
    a_labels: &[char],
    b_labels: &[char],
    output_labels: &[char],
    remaining: &[Vec<char>],
) -> Vec<char> {
    let mut labels = Vec::new();
    let mut seen = Vec::new();

    for &l in a_labels.iter().chain(b_labels.iter()) {
        if seen.contains(&l) {
            continue;
        }
        seen.push(l);
        let needed_later = remaining.iter().any(|r| r.contains(&l)) || output_labels.contains(&l);
        if needed_later {
            labels.push(l);
        }
    }
    labels
}

/// Contract two tensors, keeping indices needed for later contractions.
fn reduce_pair(
    a: &Tensor,
    b: &Tensor,
    a_labels: &[char],
    b_labels: &[char],
    final_output: &[char],
    remaining: &[Vec<char>],
) -> Result<Tensor, TensorError> {
    let out_labels = intermediate_labels(a_labels, b_labels, final_output, remaining);

    // Build subscript string for this pair
    let a_str: String = a_labels.iter().collect();
    let b_str: String = b_labels.iter().collect();
    let o_str: String = out_labels.iter().collect();
    let sub = format!("{a_str},{b_str}->{o_str}");

    einsum_binary(&sub, a, b)
}

/// Single-tensor einsum (trace, transpose, etc.)
fn einsum_single(plan: &EinsumPlan, a: &Tensor) -> Result<Tensor, TensorError> {
    let inputs = [a.shape()];
    let index_sizes = build_index_sizes(plan, &inputs)?;
    let a_labels = &plan.input_labels[0];
    let out_labels = &plan.output_labels;
    validate_output_labels(out_labels, &index_sizes)?;

    let out_shape: Vec<usize> = out_labels.iter().map(|l| index_sizes[l]).collect();
    if element_count(&out_shape).is_none() {
        return Err(TensorError::TooLarge);
    }
    let mut output = Tensor::zeros(out_shape);

    // Contracted indices: in input but not in output, each once (a
    // label written twice, as in "ii->", is one index of the sum).
    let mut contracted: Vec<char> = Vec::new();
    for &l in a_labels {
        if !out_labels.contains(&l) && !contracted.contains(&l) {
            contracted.push(l);
        }
    }

    let mut all_labels: Vec<char> = out_labels.clone();
    all_labels.extend_from_slice(&contracted);
    let all_sizes: Vec<usize> = all_labels.iter().map(|l| index_sizes[l]).collect();
    // Every size here is a size of the input, which holds at least
    // that many elements, or none: the product fits or is 0.
    let total = element_count(&all_sizes).unwrap_or(0);

    if total == 0 {
        return Ok(output);
    }

    let ndim = all_labels.len();
    let mut indices = vec![0usize; ndim];

    for _ in 0..total {
        let label_vals: HashMap<char, usize> = all_labels
            .iter()
            .zip(indices.iter())
            .map(|(&l, &v)| (l, v))
            .collect();

        let a_idx: Vec<usize> = a_labels.iter().map(|l| label_vals[l]).collect();
        let out_idx: Vec<usize> = out_labels.iter().map(|l| label_vals[l]).collect();

        let val = a.get(&a_idx);
        let cur = output.get(&out_idx);
        output.set(&out_idx, cur + val);

        increment_indices(&mut indices, &all_sizes);
    }

    Ok(output)
}

/// Increment a multi-index (odometer style) given dimension sizes.
fn increment_indices(indices: &mut [usize], sizes: &[usize]) {
    let mut d = indices.len();
    loop {
        if d == 0 {
            break;
        }
        d -= 1;
        indices[d] += 1;
        if indices[d] < sizes[d] {
            break;
        }
        indices[d] = 0;
    }
}

/// A checked two-input subscript: the labels, their sizes and the output shape.
struct BinaryPlan {
    plan: EinsumPlan,
    index_sizes: HashMap<char, usize>,
    contracted: Vec<char>,
    out_shape: Vec<usize>,
}

/// Check a two-input subscript against two shapes, without reading any data.
fn plan_binary(
    subscripts: &str,
    a_shape: &[usize],
    b_shape: &[usize],
) -> Result<BinaryPlan, TensorError> {
    let plan = parse_subscripts(subscripts)?;
    if plan.input_labels.len() != 2 {
        return Err(TensorError::InvalidSubscript(
            "binary einsum requires exactly 2 input operands in subscript".into(),
        ));
    }

    let index_sizes = build_index_sizes(&plan, &[a_shape, b_shape])?;
    let a_labels = &plan.input_labels[0];
    let b_labels = &plan.input_labels[1];
    let out_labels = &plan.output_labels;

    let contracted = collect_contracted_indices(a_labels, b_labels, out_labels);
    validate_contracted_in_both(&contracted, a_labels, b_labels)?;
    validate_output_labels(out_labels, &index_sizes)?;

    let out_shape: Vec<usize> = out_labels.iter().map(|l| index_sizes[l]).collect();
    let terms: Vec<usize> = out_labels
        .iter()
        .chain(contracted.iter())
        .map(|l| index_sizes[l])
        .collect();
    if element_count(&out_shape).is_none() || element_count(&terms).is_none() {
        return Err(TensorError::TooLarge);
    }
    Ok(BinaryPlan {
        plan,
        index_sizes,
        contracted,
        out_shape,
    })
}

/// The shape [`einsum`] gives for two inputs of these shapes.
///
/// Reads no data and reserves no memory, so a caller can learn the size of
/// a result before asking for it.
///
/// # Errors
///
/// Returns the error [`einsum`] would return for the same subscripts and shapes.
pub fn einsum_shape(
    subscripts: &str,
    a_shape: &[usize],
    b_shape: &[usize],
) -> Result<Vec<usize>, TensorError> {
    plan_binary(subscripts, a_shape, b_shape).map(|p| p.out_shape)
}

/// Binary einsum (the core 2-input implementation).
fn einsum_binary(subscripts: &str, a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    let p = plan_binary(subscripts, a.shape(), b.shape())?;
    let mut output = Tensor::zeros(p.out_shape);
    contract_tensors(
        a,
        b,
        &mut output,
        &p.plan.input_labels[0],
        &p.plan.input_labels[1],
        &p.plan.output_labels,
        &p.contracted,
        &p.index_sizes,
    );
    Ok(output)
}

/// Return labels appearing in either input but not in the output (input order, deduped).
fn collect_contracted_indices(
    a_labels: &[char],
    b_labels: &[char],
    out_labels: &[char],
) -> Vec<char> {
    let mut contracted = Vec::new();
    for labels in [a_labels, b_labels] {
        for &label in labels {
            if !out_labels.contains(&label) && !contracted.contains(&label) {
                contracted.push(label);
            }
        }
    }
    contracted
}

/// Reject an output label that no input carries: it has no size.
fn validate_output_labels(
    out_labels: &[char],
    index_sizes: &HashMap<char, usize>,
) -> Result<(), TensorError> {
    for label in out_labels {
        if !index_sizes.contains_key(label) {
            return Err(TensorError::InvalidSubscript(format!(
                "output index '{label}' does not appear in an input"
            )));
        }
    }
    Ok(())
}

/// Reject subscripts where a contracted index appears in only one operand.
fn validate_contracted_in_both(
    contracted: &[char],
    a_labels: &[char],
    b_labels: &[char],
) -> Result<(), TensorError> {
    for &c in contracted {
        if !a_labels.contains(&c) || !b_labels.contains(&c) {
            return Err(TensorError::InvalidSubscript(format!(
                "contracted index '{c}' must appear in both inputs"
            )));
        }
    }
    Ok(())
}

/// Core contraction loop: iterate over all output and contracted indices.
#[allow(clippy::too_many_arguments)]
fn contract_tensors(
    a: &Tensor,
    b: &Tensor,
    output: &mut Tensor,
    a_labels: &[char],
    b_labels: &[char],
    out_labels: &[char],
    contracted: &[char],
    index_sizes: &HashMap<char, usize>,
) {
    // All unique indices = output indices + contracted indices
    let mut all_labels: Vec<char> = out_labels.to_vec();
    all_labels.extend_from_slice(contracted);

    let all_sizes: Vec<usize> = all_labels.iter().map(|l| index_sizes[l]).collect();

    // `plan_binary` saw that the count fits; with a zero size it is 0
    // whatever the other sizes are.
    let total = element_count(&all_sizes).unwrap_or(0);
    if total == 0 {
        return;
    }

    let ndim = all_labels.len();
    let mut indices = vec![0usize; ndim];

    for _ in 0..total {
        // Build label->value map
        let label_vals: HashMap<char, usize> = all_labels
            .iter()
            .zip(indices.iter())
            .map(|(&l, &v)| (l, v))
            .collect();

        // Index into A
        let a_idx: Vec<usize> = a_labels.iter().map(|l| label_vals[l]).collect();
        // Index into B
        let b_idx: Vec<usize> = b_labels.iter().map(|l| label_vals[l]).collect();
        // Index into output
        let out_idx: Vec<usize> = out_labels.iter().map(|l| label_vals[l]).collect();

        let val = a.get(&a_idx) * b.get(&b_idx);
        let cur = output.get(&out_idx);
        output.set(&out_idx, cur + val);

        increment_indices(&mut indices, &all_sizes);
    }
}

/// Matrix multiply: `"ij,jk->ik"` convenience wrapper.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    einsum("ij,jk->ik", a, b)
}

/// Batch matrix multiply: `"bij,bjk->bik"` convenience wrapper.
pub fn batch_matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    einsum("bij,bjk->bik", a, b)
}

/// Outer product: `"i,j->ij"` convenience wrapper.
pub fn outer(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    einsum("i,j->ij", a, b)
}

/// Trace via einsum: `"ii->"` but implemented as sum of diagonal.
pub fn trace(a: &Tensor) -> Result<f32, TensorError> {
    if a.ndim() != 2 || a.shape()[0] != a.shape()[1] {
        return Err(TensorError::InvalidSubscript(
            "trace requires a square 2D tensor".into(),
        ));
    }
    let n = a.shape()[0];
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += a.get(&[i, i]);
    }
    Ok(sum)
}
