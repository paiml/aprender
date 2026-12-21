use super::*;
use crate::graph::OpParams;
use crate::GpuError;

#[derive(Debug, PartialEq)]
enum Event {
    Add {
        a: u64,
        b: u64,
        out: u64,
        n: usize,
    },
    RmsNorm {
        inp: u64,
        out: u64,
        hidden: u32,
        m: u32,
        eps_bits: u32,
        gamma: u64,
    },
    Fused {
        a: u64,
        b: u64,
        res_out: u64,
        norm_out: u64,
        hidden: u32,
        m: u32,
        eps_bits: u32,
        gamma: u64,
        n: usize,
    },
    Silu {
        inp: u64,
        out: u64,
        n: usize,
    },
    Mul {
        a: u64,
        b: u64,
        out: u64,
        n: usize,
    },
}

#[derive(Default)]
struct FusedDispatcher {
    events: Vec<Event>,
    fail_fused: bool,
}

impl KernelDispatch for FusedDispatcher {
    fn dispatch_mul_mat(
        &mut self,
        _: &TensorNode,
        _: u64,
        _: u64,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<(), GpuError> {
        Ok(())
    }
    fn dispatch_rms_norm(
        &mut self,
        node: &TensorNode,
        inp: u64,
        out: u64,
        hidden: u32,
        m: u32,
        eps: f32,
    ) -> Result<(), GpuError> {
        self.events.push(Event::RmsNorm {
            inp,
            out,
            hidden,
            m,
            eps_bits: eps.to_bits(),
            gamma: node.params.gamma_ptr,
        });
        Ok(())
    }
    fn dispatch_add(&mut self, a: u64, b: u64, out: u64, n: usize) -> Result<(), GpuError> {
        self.events.push(Event::Add { a, b, out, n });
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
        Ok(())
    }
    fn dispatch_copy(&mut self, _: u64, _: u64, _: usize) -> Result<(), GpuError> {
        Ok(())
    }
    fn dispatch_mul(&mut self, a: u64, b: u64, out: u64, n: usize) -> Result<(), GpuError> {
        self.events.push(Event::Mul { a, b, out, n });
        Ok(())
    }
    fn dispatch_silu(&mut self, inp: u64, out: u64, n: usize) -> Result<(), GpuError> {
        self.events.push(Event::Silu { inp, out, n });
        Ok(())
    }
    fn dispatch_fused_residual_rmsnorm(
        &mut self,
        norm_node: &TensorNode,
        a: u64,
        b: u64,
        res_out: u64,
        norm_out: u64,
        hidden: u32,
        m: u32,
        eps: f32,
        n: usize,
    ) -> Result<usize, GpuError> {
        if self.fail_fused {
            return Err(GpuError::InvalidLaunchConfig("injected fused error".into()));
        }
        self.events.push(Event::Fused {
            a,
            b,
            res_out,
            norm_out,
            hidden,
            m,
            eps_bits: eps.to_bits(),
            gamma: norm_node.params.gamma_ptr,
            n,
        });
        Ok(1)
    }
}

#[derive(Default)]
struct FallbackDispatcher {
    events: Vec<Event>,
    fail_add: bool,
}

impl KernelDispatch for FallbackDispatcher {
    fn dispatch_mul_mat(
        &mut self,
        _: &TensorNode,
        _: u64,
        _: u64,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<(), GpuError> {
        Ok(())
    }
    fn dispatch_rms_norm(
        &mut self,
        node: &TensorNode,
        inp: u64,
        out: u64,
        hidden: u32,
        m: u32,
        eps: f32,
    ) -> Result<(), GpuError> {
        self.events.push(Event::RmsNorm {
            inp,
            out,
            hidden,
            m,
            eps_bits: eps.to_bits(),
            gamma: node.params.gamma_ptr,
        });
        Ok(())
    }
    fn dispatch_add(&mut self, a: u64, b: u64, out: u64, n: usize) -> Result<(), GpuError> {
        if self.fail_add {
            return Err(GpuError::InvalidLaunchConfig("injected add error".into()));
        }
        self.events.push(Event::Add { a, b, out, n });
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
        Ok(())
    }
    fn dispatch_copy(&mut self, _: u64, _: u64, _: usize) -> Result<(), GpuError> {
        Ok(())
    }
    fn dispatch_mul(&mut self, a: u64, b: u64, out: u64, n: usize) -> Result<(), GpuError> {
        self.events.push(Event::Mul { a, b, out, n });
        Ok(())
    }
    fn dispatch_silu(&mut self, inp: u64, out: u64, n: usize) -> Result<(), GpuError> {
        self.events.push(Event::Silu { inp, out, n });
        Ok(())
    }
}

fn build_add_rmsnorm_graph() -> ComputeGraph {
    let mut g = ComputeGraph::new();
    let a = g.add_leaf(0x1000, [1536, 1, 4, 0]);
    let b = g.add_leaf(0x2000, [1536, 1, 4, 0]);
    let res = g.add_op(
        TensorOp::Add,
        0x3000,
        [1536, 1, 4, 0],
        vec![a, b],
        OpParams::default(),
    );
    // Mirrors build_layer_graph: norm_out reuses b_ptr (0x2000) while res_out is distinct (0x3000).
    let _norm = g.add_op(
        TensorOp::RmsNorm,
        0x2000,
        [1536, 1, 4, 0],
        vec![res],
        OpParams {
            gamma_ptr: 0x9000,
            scalar: 1e-6,
            ..Default::default()
        },
    );
    g
}

#[test]
fn fuses_adjacent_add_rmsnorm_and_advances_past_both_nodes() {
    let mut g = build_add_rmsnorm_graph();
    let norm_idx = g.nodes.len() - 1;
    g.add_op(
        TensorOp::Silu,
        0x5000,
        [1536, 1, 4, 0],
        vec![norm_idx],
        OpParams::default(),
    );
    let mut d = FusedDispatcher::default();
    let launches = execute_graph(&g, &mut d).expect("fused execution must succeed");
    assert_eq!(launches, 2);
    assert_eq!(
        d.events,
        vec![
            Event::Fused {
                a: 0x1000,
                b: 0x2000,
                res_out: 0x3000,
                norm_out: 0x2000,
                hidden: 1536,
                m: 4,
                eps_bits: (1e-6_f32).to_bits(),
                gamma: 0x9000,
                n: 1536 * 4,
            },
            Event::Silu {
                inp: 0x2000,
                out: 0x5000,
                n: 1536 * 4,
            },
        ]
    );
}

#[test]
fn default_fallback_dispatches_add_then_rmsnorm_as_two_launches() {
    let g = build_add_rmsnorm_graph();
    let mut d = FallbackDispatcher::default();
    let launches = execute_graph(&g, &mut d).expect("fallback execution must succeed");
    assert_eq!(launches, 2);
    assert_eq!(
        d.events,
        vec![
            Event::Add {
                a: 0x1000,
                b: 0x2000,
                out: 0x3000,
                n: 1536 * 4,
            },
            Event::RmsNorm {
                inp: 0x3000,
                out: 0x2000,
                hidden: 1536,
                m: 4,
                eps_bits: (1e-6_f32).to_bits(),
                gamma: 0x9000,
            },
        ]
    );
}

#[test]
fn does_not_fuse_when_any_precondition_fails() {
    // 1. Add at end of graph (no successor).
    let mut g_end = ComputeGraph::new();
    let a = g_end.add_leaf(0x1000, [8, 1, 2, 0]);
    let b = g_end.add_leaf(0x2000, [8, 1, 2, 0]);
    g_end.add_op(
        TensorOp::Add,
        0x3000,
        [8, 1, 2, 0],
        vec![a, b],
        OpParams::default(),
    );
    let mut d = FusedDispatcher::default();
    assert_eq!(execute_graph(&g_end, &mut d).unwrap(), 1);
    assert!(matches!(d.events.as_slice(), [Event::Add { .. }]));

    // 2. Add followed by Silu (not RmsNorm).
    let mut g_op = ComputeGraph::new();
    let a = g_op.add_leaf(0x1000, [8, 1, 2, 0]);
    let b = g_op.add_leaf(0x2000, [8, 1, 2, 0]);
    let res = g_op.add_op(
        TensorOp::Add,
        0x3000,
        [8, 1, 2, 0],
        vec![a, b],
        OpParams::default(),
    );
    g_op.add_op(
        TensorOp::Silu,
        0x4000,
        [8, 1, 2, 0],
        vec![res],
        OpParams::default(),
    );
    let mut d = FusedDispatcher::default();
    assert_eq!(execute_graph(&g_op, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Add { .. }, Event::Silu { .. }]
    ));

    // 3. RmsNorm reads leaf instead of Add output.
    let mut g_inp = ComputeGraph::new();
    let a = g_inp.add_leaf(0x1000, [8, 1, 2, 0]);
    let b = g_inp.add_leaf(0x2000, [8, 1, 2, 0]);
    g_inp.add_op(
        TensorOp::Add,
        0x3000,
        [8, 1, 2, 0],
        vec![a, b],
        OpParams::default(),
    );
    g_inp.add_op(
        TensorOp::RmsNorm,
        0x4000,
        [8, 1, 2, 0],
        vec![a],
        OpParams::default(),
    );
    let mut d = FusedDispatcher::default();
    assert_eq!(execute_graph(&g_inp, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Add { .. }, Event::RmsNorm { .. }]
    ));

    // 4. Mismatched hidden_dim (shape[0]).
    let mut g_h = ComputeGraph::new();
    let a = g_h.add_leaf(0x1000, [8, 1, 2, 0]);
    let b = g_h.add_leaf(0x2000, [8, 1, 2, 0]);
    let res = g_h.add_op(
        TensorOp::Add,
        0x3000,
        [8, 1, 2, 0],
        vec![a, b],
        OpParams::default(),
    );
    g_h.add_op(
        TensorOp::RmsNorm,
        0x4000,
        [16, 1, 2, 0],
        vec![res],
        OpParams::default(),
    );
    let mut d = FusedDispatcher::default();
    assert_eq!(execute_graph(&g_h, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Add { .. }, Event::RmsNorm { .. }]
    ));

    // 5. Mismatched batch (shape[2]).
    let mut g_m = ComputeGraph::new();
    let a = g_m.add_leaf(0x1000, [8, 1, 2, 0]);
    let b = g_m.add_leaf(0x2000, [8, 1, 2, 0]);
    let res = g_m.add_op(
        TensorOp::Add,
        0x3000,
        [8, 1, 2, 0],
        vec![a, b],
        OpParams::default(),
    );
    g_m.add_op(
        TensorOp::RmsNorm,
        0x4000,
        [8, 1, 4, 0],
        vec![res],
        OpParams::default(),
    );
    let mut d = FusedDispatcher::default();
    assert_eq!(execute_graph(&g_m, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Add { .. }, Event::RmsNorm { .. }]
    ));

    // 6. Aliased add.data_ptr == norm.data_ptr.
    let mut g_alias = ComputeGraph::new();
    let a = g_alias.add_leaf(0x1000, [8, 1, 2, 0]);
    let b = g_alias.add_leaf(0x2000, [8, 1, 2, 0]);
    let res = g_alias.add_op(
        TensorOp::Add,
        0x3000,
        [8, 1, 2, 0],
        vec![a, b],
        OpParams::default(),
    );
    g_alias.add_op(
        TensorOp::RmsNorm,
        0x3000,
        [8, 1, 2, 0],
        vec![res],
        OpParams::default(),
    );
    let mut d = FusedDispatcher::default();
    assert_eq!(execute_graph(&g_alias, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Add { .. }, Event::RmsNorm { .. }]
    ));

    // 7. Non-Add producer (Mul) followed by RmsNorm.
    let mut g_mul = ComputeGraph::new();
    let a = g_mul.add_leaf(0x1000, [8, 1, 2, 0]);
    let b = g_mul.add_leaf(0x2000, [8, 1, 2, 0]);
    let prod = g_mul.add_op(
        TensorOp::Mul,
        0x3000,
        [8, 1, 2, 0],
        vec![a, b],
        OpParams::default(),
    );
    g_mul.add_op(
        TensorOp::RmsNorm,
        0x4000,
        [8, 1, 2, 0],
        vec![prod],
        OpParams::default(),
    );
    let mut d = FusedDispatcher::default();
    assert_eq!(execute_graph(&g_mul, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Mul { .. }, Event::RmsNorm { .. }]
    ));
}

#[test]
fn fallback_propagates_add_error_without_calling_rmsnorm() {
    let g = build_add_rmsnorm_graph();
    let mut d = FallbackDispatcher {
        events: Vec::new(),
        fail_add: true,
    };
    let err = execute_graph(&g, &mut d).expect_err("fallback add error must propagate");
    assert!(matches!(err, GpuError::InvalidLaunchConfig(m) if m.contains("injected add error")));
    assert!(d.events.is_empty(), "RmsNorm must not run when Add fails");
}

#[test]
fn fused_dispatch_error_propagates_and_halts_downstream_nodes() {
    let mut g = build_add_rmsnorm_graph();
    let norm_idx = g.nodes.len() - 1;
    g.add_op(
        TensorOp::Silu,
        0x5000,
        [1536, 1, 4, 0],
        vec![norm_idx],
        OpParams::default(),
    );

    let mut d = FusedDispatcher {
        events: Vec::new(),
        fail_fused: true,
    };
    let err = execute_graph(&g, &mut d).expect_err("fused error must propagate");
    assert!(matches!(err, GpuError::InvalidLaunchConfig(m) if m.contains("injected fused error")));
    assert!(
        d.events.is_empty(),
        "downstream Silu must not execute after fused Err"
    );
}
