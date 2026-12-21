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
fn copy_byte_size_exact_boundary_and_overflow_zero_launches() {
    let max_b = (usize::MAX / 4) / (u32::MAX as usize);
    let max_b_u32 = u32::try_from(max_b).expect("max_b fits u32 on 32/64-bit");

    // Largest valid Copy byte size must succeed with exact non-wrapping size.
    let mut g_ok = ComputeGraph::new();
    let l0 = g_ok.add_leaf(0x1000, [4, 1, 1, 0]);
    let _ok = g_ok.add_op(
        TensorOp::Copy,
        0x2000,
        [u32::MAX, max_b_u32, 1, 0],
        vec![l0],
        OpParams::default(),
    );
    let mut d_ok = RecordingDispatcher::default();
    assert_eq!(
        execute_graph(&g_ok, &mut d_ok).expect("boundary Copy must succeed"),
        1
    );
    assert_eq!(
        d_ok.events,
        vec![(
            "copy",
            vec![0x1000, 0x2000],
            (u32::MAX as usize) * max_b * 4
        )]
    );

    // max_b + 1 overflows usize and must fail upfront before earlier nodes launch.
    let mut g_err = ComputeGraph::new();
    let l0 = g_err.add_leaf(0x1000, [4, 1, 1, 0]);
    let _valid = g_err.add_op(
        TensorOp::Silu,
        0x2000,
        [4, 1, 1, 0],
        vec![l0],
        OpParams::default(),
    );
    let _overflow = g_err.add_op(
        TensorOp::Copy,
        0x3000,
        [u32::MAX, max_b_u32 + 1, 1, 0],
        vec![l0],
        OpParams::default(),
    );
    let mut d_err = RecordingDispatcher::default();
    let err = execute_graph(&g_err, &mut d_err).expect_err("Copy boundary+1 must overflow");
    assert!(matches!(err, GpuError::InvalidParameter(m) if m.contains("exceeds limit")));
    assert!(
        d_err.events.is_empty(),
        "upfront validation must prevent earlier launches"
    );
}

#[test]
fn add_mul_silu_size_limit_validated_upfront_host_independently() {
    let cases = [
        (TensorOp::Add, "add", vec![0, 0]),
        (TensorOp::Mul, "mul", vec![0, 0]),
        (TensorOp::Silu, "silu", vec![0]),
    ];
    let limit = u32::MAX as usize;

    for (op, name, inputs) in cases {
        // Exactly at limit (u32::MAX * 1 == limit) must succeed (pins <= vs <).
        let mut g_ok = ComputeGraph::new();
        let l0 = g_ok.add_leaf(0x1000, [4, 1, 1, 0]);
        let _valid = g_ok.add_op(
            TensorOp::Silu,
            0x2000,
            [4, 1, 1, 0],
            vec![l0],
            OpParams::default(),
        );
        let _at_limit = g_ok.add_op(
            op,
            0x3000,
            [u32::MAX, 1, 1, 0],
            inputs.clone(),
            OpParams::default(),
        );
        let mut d_ok = RecordingDispatcher::default();
        assert_eq!(
            execute_graph_with_limit(&g_ok, &mut d_ok, limit).expect("size == limit must succeed"),
            2
        );
        assert_eq!(d_ok.events[1].0, name);
        assert_eq!(d_ok.events[1].2, limit);

        // Exceeding limit (65536 * 65536 == limit + 1) must fail upfront with 0 launches on every host.
        let mut g_err = ComputeGraph::new();
        let l0 = g_err.add_leaf(0x1000, [4, 1, 1, 0]);
        let _valid = g_err.add_op(
            TensorOp::Silu,
            0x2000,
            [4, 1, 1, 0],
            vec![l0],
            OpParams::default(),
        );
        let _over = g_err.add_op(
            op,
            0x3000,
            [65_536, 1, 65_536, 0],
            inputs,
            OpParams::default(),
        );
        let mut d_err = RecordingDispatcher::default();
        let err = execute_graph_with_limit(&g_err, &mut d_err, limit)
            .expect_err("size > limit must fail upfront");
        assert!(matches!(err, GpuError::InvalidParameter(m) if m.contains("exceeds limit")));
        assert!(
            d_err.events.is_empty(),
            "{name}: upfront check must launch 0 kernels"
        );
    }
}

#[test]
fn extra_valid_topological_inputs_allowed_while_oob_extra_rejected() {
    let mut g_ok = ComputeGraph::new();
    let l0 = g_ok.add_leaf(0x1000, [4, 1, 1, 0]);
    let _rn = g_ok.add_op(
        TensorOp::RmsNorm,
        0x2000,
        [4, 1, 1, 0],
        vec![l0, l0],
        OpParams::default(),
    );
    let mut d_ok = RecordingDispatcher::default();
    assert_eq!(
        execute_graph(&g_ok, &mut d_ok).expect("over-arity with valid inputs is allowed"),
        1
    );

    let mut g_bad = ComputeGraph::new();
    let l0 = g_bad.add_leaf(0x1000, [4, 1, 1, 0]);
    let _rn = g_bad.add_op(
        TensorOp::RmsNorm,
        0x2000,
        [4, 1, 1, 0],
        vec![l0, 99],
        OpParams::default(),
    );
    let mut d_bad = RecordingDispatcher::default();
    let err = execute_graph(&g_bad, &mut d_bad).expect_err("oob extra input must fail");
    assert!(matches!(err, GpuError::InvalidParameter(m) if m.contains("must precede node")));
    assert!(d_bad.events.is_empty());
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
