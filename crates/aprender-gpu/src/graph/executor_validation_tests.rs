use super::*;
use crate::graph::OpParams;
use crate::GpuError;

#[derive(Debug, Default)]
struct RecordingDispatcher {
    events: Vec<(&'static str, Vec<u64>, usize)>,
}

impl KernelDispatch for RecordingDispatcher {
    fn dispatch_mul_mat(
        &mut self,
        _: &TensorNode,
        input_ptr: u64,
        output_ptr: u64,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<(), GpuError> {
        self.events
            .push(("mul_mat", vec![input_ptr, output_ptr], 0));
        Ok(())
    }
    fn dispatch_rms_norm(
        &mut self,
        _: &TensorNode,
        input_ptr: u64,
        output_ptr: u64,
        _: u32,
        _: u32,
        _: f32,
    ) -> Result<(), GpuError> {
        self.events
            .push(("rms_norm", vec![input_ptr, output_ptr], 0));
        Ok(())
    }
    fn dispatch_add(
        &mut self,
        a: u64,
        b: u64,
        out: u64,
        n_elements: usize,
    ) -> Result<(), GpuError> {
        self.events.push(("add", vec![a, b, out], n_elements));
        Ok(())
    }
    fn dispatch_rope(
        &mut self,
        _: &TensorNode,
        qk_ptr: u64,
        _: &[u32],
        _: u32,
        _: u32,
    ) -> Result<(), GpuError> {
        self.events.push(("rope", vec![qk_ptr], 0));
        Ok(())
    }
    fn dispatch_attention(
        &mut self,
        _: &TensorNode,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        _: u32,
        _: usize,
    ) -> Result<(), GpuError> {
        self.events.push(("attention", vec![q, k, v, out], 0));
        Ok(())
    }
    fn dispatch_copy(&mut self, src: u64, dst: u64, size: usize) -> Result<(), GpuError> {
        self.events.push(("copy", vec![src, dst], size));
        Ok(())
    }
    fn dispatch_mul(
        &mut self,
        a: u64,
        b: u64,
        out: u64,
        n_elements: usize,
    ) -> Result<(), GpuError> {
        self.events.push(("mul", vec![a, b, out], n_elements));
        Ok(())
    }
    fn dispatch_silu(&mut self, inp: u64, out: u64, n_elements: usize) -> Result<(), GpuError> {
        self.events.push(("silu", vec![inp, out], n_elements));
        Ok(())
    }
}

#[test]
fn missing_inputs_rejected_for_every_op_with_zero_launches() {
    let cases = [
        (TensorOp::MulMat, vec![], "requires 1 input(s), got 0"),
        (TensorOp::RmsNorm, vec![], "requires 1 input(s), got 0"),
        (TensorOp::Rope, vec![], "requires 1 input(s), got 0"),
        (TensorOp::Copy, vec![], "requires 1 input(s), got 0"),
        (TensorOp::Silu, vec![], "requires 1 input(s), got 0"),
        (TensorOp::Add, vec![0], "requires 2 input(s), got 1"),
        (TensorOp::Mul, vec![0], "requires 2 input(s), got 1"),
        (TensorOp::SoftMax, vec![0, 1], "requires 3 input(s), got 2"),
    ];

    for (op, inputs, expected_msg) in cases {
        let mut g = ComputeGraph::new();
        let l0 = g.add_leaf(0x1000, [4, 1, 1, 0]);
        let _valid = g.add_op(
            TensorOp::RmsNorm,
            0x2000,
            [4, 1, 1, 0],
            vec![l0],
            OpParams::default(),
        );
        let _bad = g.add_op(op, 0x3000, [4, 1, 1, 0], inputs, OpParams::default());

        let mut d = RecordingDispatcher::default();
        let err = execute_graph(&g, &mut d).expect_err("missing input must fail");
        match err {
            GpuError::InvalidParameter(msg) => {
                assert!(msg.contains(expected_msg), "op={op:?} got: {msg}");
            }
            other => panic!("expected InvalidParameter for {op:?}, got {other:?}"),
        }
        assert!(
            d.events.is_empty(),
            "op={op:?} must launch 0 kernels on invalid graph"
        );
    }
}

#[test]
fn non_topological_and_oob_inputs_rejected_with_zero_launches() {
    // Self-loop (input == node_idx), forward reference (input == node_idx + 1),
    // out-of-bounds (input == 99), and leaf with self-input.
    let cases: [(&str, usize); 3] = [("self-loop", 2), ("forward-ref", 3), ("oob", 99)];

    for (label, bad_idx) in cases {
        let mut g = ComputeGraph::new();
        let l0 = g.add_leaf(0x1000, [4, 1, 1, 0]);
        let _valid = g.add_op(
            TensorOp::Silu,
            0x2000,
            [4, 1, 1, 0],
            vec![l0],
            OpParams::default(),
        );
        let _bad = g.add_op(
            TensorOp::Silu,
            0x3000,
            [4, 1, 1, 0],
            vec![bad_idx],
            OpParams::default(),
        );
        let _later = g.add_leaf(0x4000, [4, 1, 1, 0]);

        let mut d = RecordingDispatcher::default();
        let err = execute_graph(&g, &mut d).expect_err(label);
        match err {
            GpuError::InvalidParameter(msg) => {
                assert!(msg.contains("must precede node"), "{label}: {msg}");
            }
            other => panic!("{label}: expected InvalidParameter, got {other:?}"),
        }
        assert!(d.events.is_empty(), "{label}: must launch 0 kernels");
    }

    // Even a TensorOp::None node with a bogus input index must be rejected.
    let mut g = ComputeGraph::new();
    let _bad_leaf = g.add_op(
        TensorOp::None,
        0x1000,
        [4, 1, 1, 0],
        vec![0],
        OpParams::default(),
    );
    let mut d = RecordingDispatcher::default();
    let err = execute_graph(&g, &mut d).expect_err("leaf self-ref must fail");
    assert!(matches!(err, GpuError::InvalidParameter(m) if m.contains("must precede node")));
}

#[test]
fn copy_byte_size_overflow_rejected_upfront_with_zero_launches() {
    let mut g = ComputeGraph::new();
    let l0 = g.add_leaf(0x1000, [4, 1, 1, 0]);
    let _valid = g.add_op(
        TensorOp::Silu,
        0x2000,
        [4, 1, 1, 0],
        vec![l0],
        OpParams::default(),
    );
    let _overflow = g.add_op(
        TensorOp::Copy,
        0x3000,
        [u32::MAX, u32::MAX, 1, 0],
        vec![l0],
        OpParams::default(),
    );

    let mut d = RecordingDispatcher::default();
    let err = execute_graph(&g, &mut d).expect_err("Copy byte size overflow must fail");
    assert!(matches!(err, GpuError::InvalidParameter(m) if m.contains("overflows usize")));
    assert!(
        d.events.is_empty(),
        "upfront validation must prevent earlier launches"
    );
}

#[test]
fn valid_graph_dispatches_exact_slots_and_non_wrapping_u32_products() {
    let mut g = ComputeGraph::new();
    let a = g.add_leaf(0xA000, [4, 1, 1, 0]);
    let b = g.add_leaf(0xB000, [4, 1, 1, 0]);
    let c = g.add_leaf(0xC000, [4, 1, 1, 0]);

    let _mm = g.add_op(
        TensorOp::MulMat,
        0x1001,
        [8, 4, 2, 0],
        vec![a],
        OpParams::default(),
    );
    let _rn = g.add_op(
        TensorOp::RmsNorm,
        0x1002,
        [4, 1, 2, 0],
        vec![b],
        OpParams::default(),
    );
    let _rp = g.add_op(
        TensorOp::Rope,
        0x1003,
        [64, 4, 1, 0],
        vec![c],
        OpParams::default(),
    );
    let _att = g.add_op(
        TensorOp::SoftMax,
        0x1004,
        [4, 1, 1, 0],
        vec![a, b, c],
        OpParams::default(),
    );
    let _add = g.add_op(
        TensorOp::Add,
        0x1005,
        [u32::MAX, 1, 2, 0],
        vec![a, b],
        OpParams::default(),
    );
    let _mul = g.add_op(
        TensorOp::Mul,
        0x1006,
        [u32::MAX, 1, 2, 0],
        vec![b, c],
        OpParams::default(),
    );
    let _silu = g.add_op(
        TensorOp::Silu,
        0x1007,
        [u32::MAX, 1, 2, 0],
        vec![c],
        OpParams::default(),
    );
    let _cpy = g.add_op(
        TensorOp::Copy,
        0x1008,
        [u32::MAX, 2, 1, 0],
        vec![a],
        OpParams::default(),
    );

    let mut d = RecordingDispatcher::default();
    let n = execute_graph(&g, &mut d).expect("valid graph must succeed");
    assert_eq!(n, 8);

    let wide_elems = (u32::MAX as usize) * 2;
    assert_eq!(
        d.events,
        vec![
            ("mul_mat", vec![0xA000, 0x1001], 0),
            ("rms_norm", vec![0xB000, 0x1002], 0),
            ("rope", vec![0xC000], 0),
            ("attention", vec![0xA000, 0xB000, 0xC000, 0x1004], 0),
            ("add", vec![0xA000, 0xB000, 0x1005], wide_elems),
            ("mul", vec![0xB000, 0xC000, 0x1006], wide_elems),
            ("silu", vec![0xC000, 0x1007], wide_elems),
            ("copy", vec![0xA000, 0x1008], wide_elems * 4),
        ]
    );
}
