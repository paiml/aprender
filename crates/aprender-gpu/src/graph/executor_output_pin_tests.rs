use std::collections::HashMap;

use super::*;
use crate::graph::OpParams;
use crate::GpuError;

#[derive(Default)]
struct PinRecordingDispatcher {
    events: Vec<&'static str>,
    bufs: HashMap<u64, Vec<f32>>,
    fused_add_ptrs: Vec<(u64, u64)>,
}

impl PinRecordingDispatcher {
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }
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
    fn dispatch_mul(&mut self, a: u64, b: u64, out: u64, n: usize) -> Result<(), GpuError> {
        self.events.push("mul");
        if let (Some(va), Some(vb)) = (self.bufs.get(&a), self.bufs.get(&b)) {
            let y = va[..n].iter().zip(&vb[..n]).map(|(x, y)| x * y).collect();
            self.bufs.insert(out, y);
        }
        Ok(())
    }
    fn dispatch_silu(&mut self, inp: u64, out: u64, n: usize) -> Result<(), GpuError> {
        self.events.push("silu");
        if let Some(vx) = self.bufs.get(&inp) {
            let y = vx[..n].iter().map(|&v| Self::silu(v)).collect();
            self.bufs.insert(out, y);
        }
        Ok(())
    }
    fn dispatch_fused_residual_rmsnorm(
        &mut self,
        _: &TensorNode,
        _: u64,
        _: u64,
        res_out: u64,
        norm_out: u64,
        _: u32,
        _: u32,
        _: f32,
        _: usize,
    ) -> Result<usize, GpuError> {
        self.events.push("fused_add_rmsnorm");
        self.fused_add_ptrs.push((res_out, norm_out));
        Ok(1)
    }
    fn dispatch_fused_swiglu(
        &mut self,
        gate: u64,
        up: u64,
        _tmp: u64,
        out: u64,
        n: usize,
    ) -> Result<usize, GpuError> {
        self.events.push("fused_swiglu");
        if let (Some(vg), Some(vu)) = (self.bufs.get(&gate), self.bufs.get(&up)) {
            let y = vg[..n]
                .iter()
                .zip(&vu[..n])
                .map(|(&g, &u)| Self::silu(g) * u)
                .collect();
            self.bufs.insert(out, y);
        }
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
fn marked_silu_output_prevents_swiglu_fusion_and_writes_intermediate_buffer() {
    let mut g = ComputeGraph::new();
    let gate = g.add_leaf(0x1000, [2, 1, 2, 0]);
    let up = g.add_leaf(0x2000, [2, 1, 2, 0]);
    let silu = g.add_op(
        TensorOp::Silu,
        0x3000,
        [2, 1, 2, 0],
        vec![gate],
        OpParams::default(),
    );
    let _mul = g.add_op(
        TensorOp::Mul,
        0x4000,
        [2, 1, 2, 0],
        vec![silu, up],
        OpParams::default(),
    );

    let gate_vals = vec![0.0_f32, 1.0, -2.0, 0.5];
    let up_vals = vec![2.0_f32, -1.5, 0.5, 4.0];
    let mut init = HashMap::new();
    init.insert(0x1000, gate_vals.clone());
    init.insert(0x2000, up_vals.clone());

    // Unmarked: fuses to 1 launch and elides the intermediate 0x3000 write.
    let mut d_unmarked = PinRecordingDispatcher {
        bufs: init.clone(),
        ..Default::default()
    };
    assert_eq!(execute_graph(&g, &mut d_unmarked).unwrap(), 1);
    assert_eq!(d_unmarked.events, vec!["fused_swiglu"]);
    assert!(
        !d_unmarked.bufs.contains_key(&0x3000),
        "unmarked fused SwiGLU must elide intermediate 0x3000 write"
    );

    // Marked as host-observed output: must NOT fuse and must write exact silu(gate) to 0x3000.
    assert!(g.mark_output(silu));
    let mut d_marked = PinRecordingDispatcher {
        bufs: init,
        ..Default::default()
    };
    assert_eq!(execute_graph(&g, &mut d_marked).unwrap(), 2);
    assert_eq!(d_marked.events, vec!["silu", "mul"]);

    let written_silu = d_marked
        .bufs
        .get(&0x3000)
        .expect("marked silu intermediate buffer 0x3000 must be written");
    let expected_silu: Vec<f32> = gate_vals.iter().map(|&x| x / (1.0 + (-x).exp())).collect();
    for (&got, &exp) in written_silu.iter().zip(&expected_silu) {
        assert!((got - exp).abs() < 1e-6, "silu got={got} expected={exp}");
    }
    for (&a, &b) in d_marked.bufs[&0x4000].iter().zip(&d_unmarked.bufs[&0x4000]) {
        assert!((a - b).abs() < 1e-6, "mul output mismatch: {a} vs {b}");
    }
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
    assert_eq!(d.fused_add_ptrs, vec![(0x3000, 0x4000)]);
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
