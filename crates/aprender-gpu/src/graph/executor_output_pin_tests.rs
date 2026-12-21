use super::*;
use crate::graph::OpParams;
use crate::GpuError;

#[derive(Default)]
struct PinRecordingDispatcher {
    events: Vec<&'static str>,
}

impl KernelDispatch for PinRecordingDispatcher {
    fn dispatch_mul_mat(
        &mut self,
        _: &TensorNode,
        _: u64,
        _: u64,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<(), GpuError> {
        self.events.push("mul_mat");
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
    ) -> Result<(), GpuError> {
        self.events.push("rms_norm");
        Ok(())
    }
    fn dispatch_add(&mut self, _: u64, _: u64, _: u64, _: usize) -> Result<(), GpuError> {
        self.events.push("add");
        Ok(())
    }
    fn dispatch_rope(
        &mut self,
        _: &TensorNode,
        _: u64,
        _: &[u32],
        _: u32,
        _: u32,
    ) -> Result<(), GpuError> {
        self.events.push("rope");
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
    ) -> Result<(), GpuError> {
        self.events.push("attention");
        Ok(())
    }
    fn dispatch_copy(&mut self, _: u64, _: u64, _: usize) -> Result<(), GpuError> {
        self.events.push("copy");
        Ok(())
    }
    fn dispatch_mul(&mut self, _: u64, _: u64, _: u64, _: usize) -> Result<(), GpuError> {
        self.events.push("mul");
        Ok(())
    }
    fn dispatch_silu(&mut self, _: u64, _: u64, _: usize) -> Result<(), GpuError> {
        self.events.push("silu");
        Ok(())
    }
    fn dispatch_fused_residual_rmsnorm(
        &mut self,
        _: &TensorNode,
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        _: u32,
        _: u32,
        _: f32,
        _: usize,
    ) -> Result<usize, GpuError> {
        self.events.push("fused_add_rmsnorm");
        Ok(1)
    }
    fn dispatch_fused_swiglu(
        &mut self,
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        _: usize,
    ) -> Result<usize, GpuError> {
        self.events.push("fused_swiglu");
        Ok(1)
    }
}

#[test]
fn mark_output_rejects_oob_and_deduplicates_valid_indices() {
    let mut g = ComputeGraph::new();
    assert!(!g.mark_output(0), "empty graph must reject index 0");
    assert!(g.outputs.is_empty());

    let l0 = g.add_leaf(0x1000, [8, 1, 1, 0]);
    assert!(g.mark_output(l0));
    assert!(g.is_output(l0));
    assert_eq!(g.outputs, vec![0]);

    // Marking the same index again must not duplicate it.
    assert!(g.mark_output(l0));
    assert_eq!(g.outputs, vec![0]);

    // Exact len boundary (1 >= 1) must be rejected.
    assert!(!g.mark_output(1));
    assert!(!g.is_output(1));
    assert_eq!(g.outputs, vec![0]);
}

#[test]
fn marked_silu_output_prevents_swiglu_fusion_and_preserves_intermediate() {
    let mut g = ComputeGraph::new();
    let gate = g.add_leaf(0x1000, [16, 1, 2, 0]);
    let up = g.add_leaf(0x2000, [16, 1, 2, 0]);
    let silu = g.add_op(
        TensorOp::Silu,
        0x3000,
        [16, 1, 2, 0],
        vec![gate],
        OpParams::default(),
    );
    let _mul = g.add_op(
        TensorOp::Mul,
        0x4000,
        [16, 1, 2, 0],
        vec![silu, up],
        OpParams::default(),
    );

    // Unmarked: fuses to 1 launch.
    let mut d_unmarked = PinRecordingDispatcher::default();
    assert_eq!(execute_graph(&g, &mut d_unmarked).unwrap(), 1);
    assert_eq!(d_unmarked.events, vec!["fused_swiglu"]);

    // Marked as host-observed output: must NOT fuse so silu buffer is written.
    assert!(g.mark_output(silu));
    let mut d_marked = PinRecordingDispatcher::default();
    assert_eq!(execute_graph(&g, &mut d_marked).unwrap(), 2);
    assert_eq!(d_marked.events, vec!["silu", "mul"]);
}

#[test]
fn marked_add_output_still_fuses_add_rmsnorm_because_residual_is_written() {
    let mut g = ComputeGraph::new();
    let a = g.add_leaf(0x1000, [16, 1, 2, 0]);
    let b = g.add_leaf(0x2000, [16, 1, 2, 0]);
    let res = g.add_op(
        TensorOp::Add,
        0x3000,
        [16, 1, 2, 0],
        vec![a, b],
        OpParams::default(),
    );
    let _norm = g.add_op(
        TensorOp::RmsNorm,
        0x4000,
        [16, 1, 2, 0],
        vec![res],
        OpParams {
            gamma_ptr: 0x9000,
            scalar: 1e-6,
            ..Default::default()
        },
    );
    assert!(g.mark_output(res));

    let mut d = PinRecordingDispatcher::default();
    assert_eq!(execute_graph(&g, &mut d).unwrap(), 1);
    assert_eq!(d.events, vec!["fused_add_rmsnorm"]);
}

#[test]
fn oob_output_index_rejected_upfront_with_zero_launches() {
    let mut g = ComputeGraph::new();
    let l0 = g.add_leaf(0x1000, [8, 1, 1, 0]);
    let _s = g.add_op(
        TensorOp::Silu,
        0x2000,
        [8, 1, 1, 0],
        vec![l0],
        OpParams::default(),
    );
    // Exact len boundary (2 >= 2) injected directly into public outputs vec.
    g.outputs.push(2);

    let mut d = PinRecordingDispatcher::default();
    let err = execute_graph(&g, &mut d).expect_err("oob output must fail upfront");
    assert!(matches!(err, GpuError::InvalidParameter(m) if m.contains("out of bounds")));
    assert!(
        d.events.is_empty(),
        "must launch 0 kernels when outputs contains oob index"
    );
}
