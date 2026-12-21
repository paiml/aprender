//! PMAT-291: Graph executor -- dispatches tensor operations to CUDA kernels.
//!
//! Each TensorOp maps to ONE kernel launch. The executor walks the compute
//! graph in topological order and dispatches the appropriate kernel for each
//! node. Combined with CUDA graph capture, this reduces 430 launches to
//! ~15 tensor-level dispatches, then 1 graph replay.
//!
//! # Kernel Mapping
//!
//! | TensorOp  | Kernel                        | Source |
//! |-----------|-------------------------------|--------|
//! | MulMat    | BatchedHwDp4aQ4KGemvKernel    | trueno-gpu/kernels/quantize/q4k/ |
//! | RmsNorm   | BatchedVectorizedRmsNormKernel | trueno-gpu/kernels/layernorm/ |
//! | Add       | BatchedResidualAddKernel       | trueno-gpu/kernels/ |
//! | Rope      | BatchedRopeKernel              | trueno-gpu/kernels/ |
//! | Mul       | FusedGateUpSwigluKernel        | trueno-gpu/kernels/quantize/q4k/ |
//! | SoftMax   | (attention dispatch)           | realizr attention module |
//! | Copy      | cuMemcpyDtoDAsync              | trueno driver |

use super::{ComputeGraph, TensorNode, TensorOp};

/// Result of executing a compute graph.
#[derive(Debug)]
pub struct GraphExecResult {
    /// Number of kernel launches performed
    pub n_launches: usize,
    /// Total execution time in microseconds (if timing enabled)
    pub elapsed_us: Option<u64>,
}

/// Trait for dispatching tensor operations to GPU kernels.
///
/// Implementors provide the actual kernel launch logic for each TensorOp.
/// This decouples the graph execution from the specific kernel implementations,
/// allowing realizr to plug in its own kernel dispatch (DP4A, FP8, cuBLASLt).
pub trait KernelDispatch {
    /// Dispatch a MulMat operation (quantized GEMV or GEMM).
    ///
    /// # Arguments
    /// * `node` - The tensor node with weight_ptr in params and input data
    /// * `input_ptr` - Device pointer to input activation
    /// * `output_ptr` - Device pointer to output buffer
    /// * `m` - Batch size
    /// * `n` - Output dimension
    /// * `k` - Input dimension
    fn dispatch_mul_mat(
        &mut self,
        node: &TensorNode,
        input_ptr: u64,
        output_ptr: u64,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), crate::GpuError>;

    /// Dispatch a RmsNorm operation.
    fn dispatch_rms_norm(
        &mut self,
        node: &TensorNode,
        input_ptr: u64,
        output_ptr: u64,
        hidden_dim: u32,
        m: u32,
        epsilon: f32,
    ) -> Result<(), crate::GpuError>;

    /// Dispatch an element-wise Add (residual connection).
    fn dispatch_add(
        &mut self,
        a_ptr: u64,
        b_ptr: u64,
        output_ptr: u64,
        n_elements: usize,
    ) -> Result<(), crate::GpuError>;

    /// Dispatch RoPE position embedding.
    fn dispatch_rope(
        &mut self,
        node: &TensorNode,
        qk_ptr: u64,
        positions: &[u32],
        head_dim: u32,
        num_heads: u32,
    ) -> Result<(), crate::GpuError>;

    /// Dispatch attention (incremental or flash).
    fn dispatch_attention(
        &mut self,
        node: &TensorNode,
        q_ptr: u64,
        k_ptr: u64,
        v_ptr: u64,
        output_ptr: u64,
        m: u32,
        layer_idx: usize,
    ) -> Result<(), crate::GpuError>;

    /// Dispatch KV cache scatter (copy).
    fn dispatch_copy(
        &mut self,
        src_ptr: u64,
        dst_ptr: u64,
        size_bytes: usize,
    ) -> Result<(), crate::GpuError>;

    /// Dispatch element-wise multiply (SwiGLU gate).
    fn dispatch_mul(
        &mut self,
        a_ptr: u64,
        b_ptr: u64,
        output_ptr: u64,
        n_elements: usize,
    ) -> Result<(), crate::GpuError>;

    /// Dispatch SiLU activation.
    fn dispatch_silu(
        &mut self,
        input_ptr: u64,
        output_ptr: u64,
        n_elements: usize,
    ) -> Result<(), crate::GpuError>;

    /// Dispatch a fused residual Add + RmsNorm pair (`residual_out = a + b`,
    /// `norm_out = rmsnorm(residual_out)`).
    ///
    /// Returns the number of kernel launches performed. The default
    /// implementation falls back to [`Self::dispatch_add`] followed by
    /// [`Self::dispatch_rms_norm`] and returns `2`; implementors with a fused
    /// kernel override this method to launch once and return `1`.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_fused_residual_rmsnorm(
        &mut self,
        norm_node: &TensorNode,
        a_ptr: u64,
        b_ptr: u64,
        residual_out_ptr: u64,
        norm_out_ptr: u64,
        hidden_dim: u32,
        m: u32,
        epsilon: f32,
        n_elements: usize,
    ) -> Result<usize, crate::GpuError> {
        self.dispatch_add(a_ptr, b_ptr, residual_out_ptr, n_elements)?;
        self.dispatch_rms_norm(
            norm_node,
            residual_out_ptr,
            norm_out_ptr,
            hidden_dim,
            m,
            epsilon,
        )?;
        Ok(2)
    }

    /// Dispatch a fused SwiGLU pair (`out = silu(gate) * up`), eliding the
    /// single-consumer intermediate write to `silu_tmp_ptr`.
    ///
    /// Returns the number of kernel launches performed. The default
    /// implementation falls back to [`Self::dispatch_silu`] followed by
    /// [`Self::dispatch_mul`] and returns `2`; implementors with a fused
    /// kernel override this method to launch once and return `1`.
    fn dispatch_fused_swiglu(
        &mut self,
        gate_ptr: u64,
        up_ptr: u64,
        silu_tmp_ptr: u64,
        output_ptr: u64,
        n_elements: usize,
    ) -> Result<usize, crate::GpuError> {
        self.dispatch_silu(gate_ptr, silu_tmp_ptr, n_elements)?;
        self.dispatch_mul(silu_tmp_ptr, up_ptr, output_ptr, n_elements)?;
        Ok(2)
    }
}

fn required_inputs(op: TensorOp) -> usize {
    match op {
        TensorOp::None => 0,
        TensorOp::MulMat | TensorOp::RmsNorm | TensorOp::Rope | TensorOp::Copy | TensorOp::Silu => {
            1
        }
        TensorOp::Add | TensorOp::Mul => 2,
        TensorOp::SoftMax => 3,
    }
}

fn checked_size(
    a: u32,
    b: u32,
    elem_bytes: usize,
    max_size: usize,
) -> Result<usize, crate::GpuError> {
    (a as usize)
        .checked_mul(b as usize)
        .and_then(|n| n.checked_mul(elem_bytes))
        .filter(|&n| n <= max_size)
        .ok_or_else(|| {
            crate::GpuError::InvalidParameter(format!(
                "tensor size {a} * {b} * {elem_bytes} exceeds limit {max_size}"
            ))
        })
}

fn validate_graph(graph: &ComputeGraph, max_size: usize) -> Result<Vec<usize>, crate::GpuError> {
    let mut sizes = Vec::with_capacity(graph.nodes.len());
    for (node_idx, node) in graph.nodes.iter().enumerate() {
        let req = required_inputs(node.op);
        if node.inputs.len() < req {
            return Err(crate::GpuError::InvalidParameter(format!(
                "node {node_idx} ({:?}) requires {req} input(s), got {}",
                node.op,
                node.inputs.len()
            )));
        }
        for &input_idx in &node.inputs {
            if input_idx >= node_idx {
                return Err(crate::GpuError::InvalidParameter(format!(
                    "node {node_idx} ({:?}) input {input_idx} must precede node",
                    node.op
                )));
            }
        }
        let size = match node.op {
            TensorOp::Copy => checked_size(node.shape[0], node.shape[1], 4, max_size)?,
            TensorOp::Add | TensorOp::Mul | TensorOp::Silu => {
                checked_size(node.shape[0], node.shape[2], 1, max_size)?
            }
            _ => 0,
        };
        sizes.push(size);
    }
    for &out_idx in &graph.outputs {
        if out_idx >= graph.nodes.len() {
            return Err(crate::GpuError::InvalidParameter(format!(
                "output node {out_idx} out of bounds (len {})",
                graph.nodes.len()
            )));
        }
    }
    Ok(sizes)
}

/// Execute a compute graph using the provided kernel dispatcher.
///
/// Validates input arity, topological ordering, and `usize` element/byte-size
/// arithmetic upfront before dispatching any kernel. Leaf nodes
/// (`TensorOp::None`) are skipped -- they represent input tensors whose data
/// is already on device.
///
/// Returns the number of kernel launches performed.
pub fn execute_graph<D: KernelDispatch>(
    graph: &ComputeGraph,
    dispatcher: &mut D,
) -> Result<usize, crate::GpuError> {
    execute_graph_with_limit(graph, dispatcher, usize::MAX)
}

fn can_fuse_add_rmsnorm(graph: &ComputeGraph, idx: usize) -> bool {
    let Some(norm) = graph.nodes.get(idx + 1) else {
        return false;
    };
    let add = &graph.nodes[idx];
    add.op == TensorOp::Add
        && norm.op == TensorOp::RmsNorm
        && norm.inputs.first() == Some(&idx)
        && add.shape[0] == norm.shape[0]
        && add.shape[2] == norm.shape[2]
        && add.data_ptr != norm.data_ptr
}

fn consumer_count(graph: &ComputeGraph, producer_idx: usize) -> usize {
    graph.nodes[producer_idx + 1..]
        .iter()
        .flat_map(|n| n.inputs.iter())
        .filter(|&&inp| inp == producer_idx)
        .count()
}

fn swiglu_up_input(graph: &ComputeGraph, idx: usize) -> Option<usize> {
    let mul = graph.nodes.get(idx + 1)?;
    let silu = &graph.nodes[idx];
    if silu.op != TensorOp::Silu
        || mul.op != TensorOp::Mul
        || silu.shape[0] != mul.shape[0]
        || silu.shape[2] != mul.shape[2]
        || graph.is_output(idx)
        || consumer_count(graph, idx) != 1
    {
        return None;
    }
    if mul.inputs[0] == idx {
        Some(mul.inputs[1])
    } else if mul.inputs[1] == idx {
        Some(mul.inputs[0])
    } else {
        None
    }
}

fn execute_graph_with_limit<D: KernelDispatch>(
    graph: &ComputeGraph,
    dispatcher: &mut D,
    max_size: usize,
) -> Result<usize, crate::GpuError> {
    let sizes = validate_graph(graph, max_size)?;
    let mut n_launches = 0;
    let mut idx = 0;

    while idx < graph.nodes.len() {
        if can_fuse_add_rmsnorm(graph, idx) {
            let add = &graph.nodes[idx];
            let norm = &graph.nodes[idx + 1];
            n_launches += dispatcher.dispatch_fused_residual_rmsnorm(
                norm,
                graph.nodes[add.inputs[0]].data_ptr,
                graph.nodes[add.inputs[1]].data_ptr,
                add.data_ptr,
                norm.data_ptr,
                norm.shape[0],
                norm.shape[2],
                norm.params.scalar,
                sizes[idx],
            )?;
            idx += 2;
            continue;
        }
        if let Some(up_idx) = swiglu_up_input(graph, idx) {
            let silu = &graph.nodes[idx];
            let mul = &graph.nodes[idx + 1];
            n_launches += dispatcher.dispatch_fused_swiglu(
                graph.nodes[silu.inputs[0]].data_ptr,
                graph.nodes[up_idx].data_ptr,
                silu.data_ptr,
                mul.data_ptr,
                sizes[idx],
            )?;
            idx += 2;
            continue;
        }

        let node = &graph.nodes[idx];
        let size = sizes[idx];
        match node.op {
            TensorOp::None => {
                // Leaf node -- input data already on device, nothing to dispatch
            }
            TensorOp::MulMat => {
                let input_ptr = graph.nodes[node.inputs[0]].data_ptr;
                dispatcher.dispatch_mul_mat(
                    node,
                    input_ptr,
                    node.data_ptr,
                    node.shape[2], // m (batch)
                    node.shape[0], // n (output dim)
                    node.shape[1], // k (input dim)
                )?;
                n_launches += 1;
            }
            TensorOp::RmsNorm => {
                let input_ptr = graph.nodes[node.inputs[0]].data_ptr;
                dispatcher.dispatch_rms_norm(
                    node,
                    input_ptr,
                    node.data_ptr,
                    node.shape[0],      // hidden_dim
                    node.shape[2],      // m (batch)
                    node.params.scalar, // epsilon
                )?;
                n_launches += 1;
            }
            TensorOp::Add => {
                let a_ptr = graph.nodes[node.inputs[0]].data_ptr;
                let b_ptr = graph.nodes[node.inputs[1]].data_ptr;
                dispatcher.dispatch_add(a_ptr, b_ptr, node.data_ptr, size)?;
                n_launches += 1;
            }
            TensorOp::Rope => {
                let input_ptr = graph.nodes[node.inputs[0]].data_ptr;
                // positions passed via params.int_param as base position
                dispatcher.dispatch_rope(
                    node,
                    input_ptr,
                    &[],           // positions filled at runtime
                    node.shape[0], // head_dim
                    node.shape[1], // num_heads
                )?;
                n_launches += 1;
            }
            TensorOp::SoftMax => {
                // Attention is dispatched as a compound operation
                // The dispatcher handles Q/K/V/output internally
                dispatcher.dispatch_attention(
                    node,
                    graph.nodes[node.inputs[0]].data_ptr,
                    graph.nodes[node.inputs[1]].data_ptr,
                    graph.nodes[node.inputs[2]].data_ptr,
                    node.data_ptr,
                    node.shape[2],                  // m
                    node.params.int_param as usize, // layer_idx
                )?;
                n_launches += 1;
            }
            TensorOp::Copy => {
                let src_ptr = graph.nodes[node.inputs[0]].data_ptr;
                dispatcher.dispatch_copy(src_ptr, node.data_ptr, size)?;
                n_launches += 1;
            }
            TensorOp::Mul => {
                dispatcher.dispatch_mul(
                    graph.nodes[node.inputs[0]].data_ptr,
                    graph.nodes[node.inputs[1]].data_ptr,
                    node.data_ptr,
                    size,
                )?;
                n_launches += 1;
            }
            TensorOp::Silu => {
                dispatcher.dispatch_silu(
                    graph.nodes[node.inputs[0]].data_ptr,
                    node.data_ptr,
                    size,
                )?;
                n_launches += 1;
            }
        }
        idx += 1;
    }

    Ok(n_launches)
}

#[cfg(test)]
#[path = "executor_fusion_tests.rs"]
mod fusion_tests;

#[cfg(test)]
#[path = "executor_swiglu_fusion_tests.rs"]
mod swiglu_fusion_tests;

#[cfg(test)]
#[path = "executor_output_pin_tests.rs"]
mod output_pin_tests;

#[cfg(test)]
#[path = "executor_validation_tests.rs"]
mod validation_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Mock dispatcher that counts launches
    struct CountingDispatcher {
        launches: usize,
    }

    impl KernelDispatch for CountingDispatcher {
        fn dispatch_mul_mat(
            &mut self,
            _: &TensorNode,
            _: u64,
            _: u64,
            _: u32,
            _: u32,
            _: u32,
        ) -> Result<(), crate::GpuError> {
            self.launches += 1;
            Ok(())
        }
        fn dispatch_rms_norm(
            &mut self,
            _: &TensorNode,
            _: u64,
            _: u64,
            _: u32,
            _: u32,
            _: f32,
        ) -> Result<(), crate::GpuError> {
            self.launches += 1;
            Ok(())
        }
        fn dispatch_add(
            &mut self,
            _: u64,
            _: u64,
            _: u64,
            _: usize,
        ) -> Result<(), crate::GpuError> {
            self.launches += 1;
            Ok(())
        }
        fn dispatch_rope(
            &mut self,
            _: &TensorNode,
            _: u64,
            _: &[u32],
            _: u32,
            _: u32,
        ) -> Result<(), crate::GpuError> {
            self.launches += 1;
            Ok(())
        }
        fn dispatch_attention(
            &mut self,
            _: &TensorNode,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u32,
            _: usize,
        ) -> Result<(), crate::GpuError> {
            self.launches += 1;
            Ok(())
        }
        fn dispatch_copy(&mut self, _: u64, _: u64, _: usize) -> Result<(), crate::GpuError> {
            self.launches += 1;
            Ok(())
        }
        fn dispatch_mul(
            &mut self,
            _: u64,
            _: u64,
            _: u64,
            _: usize,
        ) -> Result<(), crate::GpuError> {
            self.launches += 1;
            Ok(())
        }
        fn dispatch_silu(&mut self, _: u64, _: u64, _: usize) -> Result<(), crate::GpuError> {
            self.launches += 1;
            Ok(())
        }
    }

    #[test]
    fn test_execute_empty_graph() {
        let g = ComputeGraph::new();
        let mut d = CountingDispatcher { launches: 0 };
        let n = execute_graph(&g, &mut d).unwrap();
        assert_eq!(n, 0);
        assert_eq!(d.launches, 0);
    }

    #[test]
    fn test_execute_single_layer_graph() {
        use super::super::OpParams;

        let mut g = ComputeGraph::new();

        // Build a minimal transformer layer graph:
        // input -> rmsnorm -> mul_mat(Q) -> attention -> add(residual)
        let input = g.add_leaf(0x1000, [1536, 1, 4, 0]);
        let normed = g.add_op(
            TensorOp::RmsNorm,
            0x2000,
            [1536, 1, 4, 0],
            vec![input],
            OpParams {
                gamma_ptr: 0x3000,
                scalar: 1e-6,
                ..Default::default()
            },
        );
        let q = g.add_op(
            TensorOp::MulMat,
            0x4000,
            [1536, 1536, 4, 0],
            vec![normed],
            OpParams {
                weight_ptr: 0x5000,
                ..Default::default()
            },
        );
        let k = g.add_op(
            TensorOp::MulMat,
            0x6000,
            [256, 1536, 4, 0],
            vec![normed],
            OpParams {
                weight_ptr: 0x7000,
                ..Default::default()
            },
        );
        let v = g.add_op(
            TensorOp::MulMat,
            0x8000,
            [256, 1536, 4, 0],
            vec![normed],
            OpParams {
                weight_ptr: 0x9000,
                ..Default::default()
            },
        );
        let attn = g.add_op(
            TensorOp::SoftMax,
            0xA000,
            [1536, 1, 4, 0],
            vec![q, k, v],
            OpParams {
                int_param: 0,
                ..Default::default()
            },
        );
        let _residual = g.add_op(
            TensorOp::Add,
            0xB000,
            [1536, 1, 4, 0],
            vec![input, attn],
            OpParams::default(),
        );

        let mut d = CountingDispatcher { launches: 0 };
        let n = execute_graph(&g, &mut d).unwrap();

        // 6 ops: rmsnorm + 3 mul_mat + attention + add = 6 launches
        assert_eq!(n, 6);
        assert_eq!(d.launches, 6);
        assert_eq!(g.n_ops(), 6);
    }
}
