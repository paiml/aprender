use std::collections::HashMap;

use super::*;
use crate::graph::OpParams;
use crate::GpuError;

#[derive(Debug, PartialEq)]
enum Event {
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
    Add {
        a: u64,
        b: u64,
        out: u64,
        n: usize,
    },
    FusedSwiglu {
        gate: u64,
        up: u64,
        tmp: u64,
        out: u64,
        n: usize,
    },
}

#[derive(Default)]
struct FusedSwigluDispatcher {
    events: Vec<Event>,
    fail_fused: bool,
}

impl KernelDispatch for FusedSwigluDispatcher {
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
        _: &TensorNode,
        _: u64,
        _: u64,
        _: u32,
        _: u32,
        _: f32,
    ) -> Result<(), GpuError> {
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
    fn dispatch_fused_swiglu(
        &mut self,
        gate: u64,
        up: u64,
        tmp: u64,
        out: u64,
        n: usize,
    ) -> Result<usize, GpuError> {
        if self.fail_fused {
            return Err(GpuError::InvalidLaunchConfig(
                "injected swiglu error".into(),
            ));
        }
        self.events.push(Event::FusedSwiglu {
            gate,
            up,
            tmp,
            out,
            n,
        });
        Ok(1)
    }
}

#[derive(Default)]
struct FallbackSwigluDispatcher {
    events: Vec<Event>,
    fail_silu: bool,
}

impl KernelDispatch for FallbackSwigluDispatcher {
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
        _: &TensorNode,
        _: u64,
        _: u64,
        _: u32,
        _: u32,
        _: f32,
    ) -> Result<(), GpuError> {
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
        if self.fail_silu {
            return Err(GpuError::InvalidLaunchConfig("injected silu error".into()));
        }
        self.events.push(Event::Silu { inp, out, n });
        Ok(())
    }
}

fn build_swiglu_graph() -> ComputeGraph {
    let mut g = ComputeGraph::new();
    let gate = g.add_leaf(0x1000, [64, 1, 2, 0]);
    let up = g.add_leaf(0x2000, [64, 1, 2, 0]);
    let act = g.add_op(
        TensorOp::Silu,
        0x3000,
        [64, 1, 2, 0],
        vec![gate],
        OpParams::default(),
    );
    let _out = g.add_op(
        TensorOp::Mul,
        0x4000,
        [64, 1, 2, 0],
        vec![act, up],
        OpParams::default(),
    );
    g
}

#[test]
fn fuses_adjacent_silu_mul_and_advances_past_both_nodes() {
    let mut g = build_swiglu_graph();
    let out_idx = g.nodes.len() - 1;
    let leaf0 = 0;
    g.add_op(
        TensorOp::Add,
        0x5000,
        [64, 1, 2, 0],
        vec![out_idx, leaf0],
        OpParams::default(),
    );

    let mut d = FusedSwigluDispatcher::default();
    let launches = execute_graph(&g, &mut d).expect("fused swiglu must succeed");
    assert_eq!(launches, 2);
    assert_eq!(
        d.events,
        vec![
            Event::FusedSwiglu {
                gate: 0x1000,
                up: 0x2000,
                tmp: 0x3000,
                out: 0x4000,
                n: 128,
            },
            Event::Add {
                a: 0x4000,
                b: 0x1000,
                out: 0x5000,
                n: 128,
            },
        ]
    );
}

#[test]
fn default_fallback_dispatches_silu_then_mul_and_propagates_error() {
    let g = build_swiglu_graph();
    let mut d = FallbackSwigluDispatcher::default();
    let launches = execute_graph(&g, &mut d).expect("fallback swiglu must succeed");
    assert_eq!(launches, 2);
    assert_eq!(
        d.events,
        vec![
            Event::Silu {
                inp: 0x1000,
                out: 0x3000,
                n: 128,
            },
            Event::Mul {
                a: 0x3000,
                b: 0x2000,
                out: 0x4000,
                n: 128,
            },
        ]
    );

    let mut d_err = FallbackSwigluDispatcher {
        events: Vec::new(),
        fail_silu: true,
    };
    let err = execute_graph(&g, &mut d_err).expect_err("silu error must propagate");
    assert!(matches!(err, GpuError::InvalidLaunchConfig(m) if m.contains("injected silu error")));
    assert!(d_err.events.is_empty(), "Mul must not run after Silu fails");
}

#[test]
fn does_not_fuse_when_any_precondition_fails() {
    // 1. Silu at end of graph.
    let mut g1 = ComputeGraph::new();
    let x = g1.add_leaf(0x1000, [8, 1, 2, 0]);
    g1.add_op(
        TensorOp::Silu,
        0x2000,
        [8, 1, 2, 0],
        vec![x],
        OpParams::default(),
    );
    let mut d = FusedSwigluDispatcher::default();
    assert_eq!(execute_graph(&g1, &mut d).unwrap(), 1);
    assert!(matches!(d.events.as_slice(), [Event::Silu { .. }]));

    // 2. Silu followed by Add (not Mul).
    let mut g2 = ComputeGraph::new();
    let x = g2.add_leaf(0x1000, [8, 1, 2, 0]);
    let s = g2.add_op(
        TensorOp::Silu,
        0x2000,
        [8, 1, 2, 0],
        vec![x],
        OpParams::default(),
    );
    g2.add_op(
        TensorOp::Add,
        0x3000,
        [8, 1, 2, 0],
        vec![s, x],
        OpParams::default(),
    );
    let mut d = FusedSwigluDispatcher::default();
    assert_eq!(execute_graph(&g2, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Silu { .. }, Event::Add { .. }]
    ));

    // 3. Mul reads neither Silu output (Mul(x, y)) -> must not fuse.
    let mut g3 = ComputeGraph::new();
    let x = g3.add_leaf(0x1000, [8, 1, 2, 0]);
    let y = g3.add_leaf(0x2000, [8, 1, 2, 0]);
    let _s = g3.add_op(
        TensorOp::Silu,
        0x3000,
        [8, 1, 2, 0],
        vec![x],
        OpParams::default(),
    );
    g3.add_op(
        TensorOp::Mul,
        0x4000,
        [8, 1, 2, 0],
        vec![x, y],
        OpParams::default(),
    );
    let mut d = FusedSwigluDispatcher::default();
    assert_eq!(execute_graph(&g3, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Silu { .. }, Event::Mul { .. }]
    ));

    // Commutative operand order Mul(up, silu) MUST fuse with exact gate/up pointers.
    let mut g_comm = ComputeGraph::new();
    let x = g_comm.add_leaf(0x1000, [8, 1, 2, 0]);
    let y = g_comm.add_leaf(0x2000, [8, 1, 2, 0]);
    let s = g_comm.add_op(
        TensorOp::Silu,
        0x3000,
        [8, 1, 2, 0],
        vec![x],
        OpParams::default(),
    );
    g_comm.add_op(
        TensorOp::Mul,
        0x4000,
        [8, 1, 2, 0],
        vec![y, s],
        OpParams::default(),
    );
    let mut d_comm = FusedSwigluDispatcher::default();
    assert_eq!(execute_graph(&g_comm, &mut d_comm).unwrap(), 1);
    assert_eq!(
        d_comm.events,
        vec![Event::FusedSwiglu {
            gate: 0x1000,
            up: 0x2000,
            tmp: 0x3000,
            out: 0x4000,
            n: 16,
        }]
    );

    // 4. Self-square Mul([s, s]) has consumer_count == 2 -> must not fuse.
    let mut g4 = ComputeGraph::new();
    let x = g4.add_leaf(0x1000, [8, 1, 2, 0]);
    let s = g4.add_op(
        TensorOp::Silu,
        0x2000,
        [8, 1, 2, 0],
        vec![x],
        OpParams::default(),
    );
    g4.add_op(
        TensorOp::Mul,
        0x3000,
        [8, 1, 2, 0],
        vec![s, s],
        OpParams::default(),
    );
    let mut d = FusedSwigluDispatcher::default();
    assert_eq!(execute_graph(&g4, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Silu { .. }, Event::Mul { .. }]
    ));

    // 5. Second consumer at a later node reads Silu output -> must not elide Silu write.
    let mut g5 = build_swiglu_graph();
    let silu_idx = 2;
    let mul_idx = 3;
    g5.add_op(
        TensorOp::Add,
        0x5000,
        [64, 1, 2, 0],
        vec![mul_idx, silu_idx],
        OpParams::default(),
    );
    let mut d = FusedSwigluDispatcher::default();
    assert_eq!(execute_graph(&g5, &mut d).unwrap(), 3);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Silu { .. }, Event::Mul { .. }, Event::Add { .. }]
    ));

    // 6. Mismatched shape[0].
    let mut g6 = ComputeGraph::new();
    let x = g6.add_leaf(0x1000, [8, 1, 2, 0]);
    let y = g6.add_leaf(0x2000, [16, 1, 2, 0]);
    let s = g6.add_op(
        TensorOp::Silu,
        0x3000,
        [8, 1, 2, 0],
        vec![x],
        OpParams::default(),
    );
    g6.add_op(
        TensorOp::Mul,
        0x4000,
        [16, 1, 2, 0],
        vec![s, y],
        OpParams::default(),
    );
    let mut d = FusedSwigluDispatcher::default();
    assert_eq!(execute_graph(&g6, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Silu { .. }, Event::Mul { .. }]
    ));

    // 7. Mismatched shape[2].
    let mut g7 = ComputeGraph::new();
    let x = g7.add_leaf(0x1000, [8, 1, 2, 0]);
    let y = g7.add_leaf(0x2000, [8, 1, 4, 0]);
    let s = g7.add_op(
        TensorOp::Silu,
        0x3000,
        [8, 1, 2, 0],
        vec![x],
        OpParams::default(),
    );
    g7.add_op(
        TensorOp::Mul,
        0x4000,
        [8, 1, 4, 0],
        vec![s, y],
        OpParams::default(),
    );
    let mut d = FusedSwigluDispatcher::default();
    assert_eq!(execute_graph(&g7, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Silu { .. }, Event::Mul { .. }]
    ));

    // 8. Non-Silu producer (Add) followed by Mul.
    let mut g8 = ComputeGraph::new();
    let x = g8.add_leaf(0x1000, [8, 1, 2, 0]);
    let y = g8.add_leaf(0x2000, [8, 1, 2, 0]);
    let a = g8.add_op(
        TensorOp::Add,
        0x3000,
        [8, 1, 2, 0],
        vec![x, y],
        OpParams::default(),
    );
    g8.add_op(
        TensorOp::Mul,
        0x4000,
        [8, 1, 2, 0],
        vec![a, y],
        OpParams::default(),
    );
    let mut d = FusedSwigluDispatcher::default();
    assert_eq!(execute_graph(&g8, &mut d).unwrap(), 2);
    assert!(matches!(
        d.events.as_slice(),
        [Event::Add { .. }, Event::Mul { .. }]
    ));
}

#[test]
fn fused_swiglu_error_propagates_and_halts_downstream() {
    let mut g = build_swiglu_graph();
    let out_idx = g.nodes.len() - 1;
    g.add_op(
        TensorOp::Add,
        0x5000,
        [64, 1, 2, 0],
        vec![out_idx, 0],
        OpParams::default(),
    );
    let mut d = FusedSwigluDispatcher {
        events: Vec::new(),
        fail_fused: true,
    };
    let err = execute_graph(&g, &mut d).expect_err("fused swiglu error must propagate");
    assert!(matches!(err, GpuError::InvalidLaunchConfig(m) if m.contains("injected swiglu error")));
    assert!(d.events.is_empty(), "downstream Add must not run after Err");
}

struct CpuNumericDispatcher {
    bufs: HashMap<u64, Vec<f32>>,
    use_fused: bool,
}

impl CpuNumericDispatcher {
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }
}

impl KernelDispatch for CpuNumericDispatcher {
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
        let x = self.bufs[&inp].clone();
        let gamma = self.bufs[&node.params.gamma_ptr].clone();
        let h = hidden as usize;
        let mut y = vec![0.0f32; h * m as usize];
        for row in 0..m as usize {
            let s = &x[row * h..(row + 1) * h];
            let ms = s.iter().map(|v| v * v).sum::<f32>() / h as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for j in 0..h {
                y[row * h + j] = s[j] * inv * gamma[j];
            }
        }
        self.bufs.insert(out, y);
        Ok(())
    }
    fn dispatch_add(&mut self, a: u64, b: u64, out: u64, n: usize) -> Result<(), GpuError> {
        let y: Vec<f32> = self.bufs[&a][..n]
            .iter()
            .zip(&self.bufs[&b][..n])
            .map(|(x, y)| x + y)
            .collect();
        self.bufs.insert(out, y);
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
        let y: Vec<f32> = self.bufs[&a][..n]
            .iter()
            .zip(&self.bufs[&b][..n])
            .map(|(x, y)| x * y)
            .collect();
        self.bufs.insert(out, y);
        Ok(())
    }
    fn dispatch_silu(&mut self, inp: u64, out: u64, n: usize) -> Result<(), GpuError> {
        let y: Vec<f32> = self.bufs[&inp][..n]
            .iter()
            .map(|&v| Self::silu(v))
            .collect();
        self.bufs.insert(out, y);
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
        if !self.use_fused {
            self.dispatch_add(a, b, res_out, n)?;
            self.dispatch_rms_norm(norm_node, res_out, norm_out, hidden, m, eps)?;
            return Ok(2);
        }
        let va = self.bufs[&a].clone();
        let vb = self.bufs[&b].clone();
        let gamma = self.bufs[&norm_node.params.gamma_ptr].clone();
        let h = hidden as usize;
        let mut res = vec![0.0f32; n];
        let mut normed = vec![0.0f32; n];
        for row in 0..m as usize {
            let mut sq = 0.0f32;
            for j in 0..h {
                let r = va[row * h + j] + vb[row * h + j];
                res[row * h + j] = r;
                sq += r * r;
            }
            let inv = 1.0 / (sq / h as f32 + eps).sqrt();
            for j in 0..h {
                normed[row * h + j] = res[row * h + j] * inv * gamma[j];
            }
        }
        self.bufs.insert(res_out, res);
        self.bufs.insert(norm_out, normed);
        Ok(1)
    }
    fn dispatch_fused_swiglu(
        &mut self,
        gate: u64,
        up: u64,
        tmp: u64,
        out: u64,
        n: usize,
    ) -> Result<usize, GpuError> {
        if !self.use_fused {
            self.dispatch_silu(gate, tmp, n)?;
            self.dispatch_mul(tmp, up, out, n)?;
            return Ok(2);
        }
        let y: Vec<f32> = self.bufs[&gate][..n]
            .iter()
            .zip(&self.bufs[&up][..n])
            .map(|(&g, &u)| Self::silu(g) * u)
            .collect();
        self.bufs.insert(out, y);
        Ok(1)
    }
}

#[test]
fn cpu_numeric_equivalence_for_fused_swiglu_and_multi_consumer_add_rmsnorm() {
    let mut g = ComputeGraph::new();
    let x = g.add_leaf(1, [4, 1, 2, 0]);
    let o = g.add_leaf(2, [4, 1, 2, 0]);
    let up = g.add_leaf(3, [4, 1, 2, 0]);
    // Residual1 + FfnNorm (fuses), with Residual1 ALSO consumed later by Residual2.
    let res1 = g.add_op(
        TensorOp::Add,
        10,
        [4, 1, 2, 0],
        vec![x, o],
        OpParams::default(),
    );
    let norm = g.add_op(
        TensorOp::RmsNorm,
        2, // reuses o_proj buffer, mirroring build_layer_graph
        [4, 1, 2, 0],
        vec![res1],
        OpParams {
            gamma_ptr: 99,
            scalar: 1e-6,
            ..Default::default()
        },
    );
    // Silu + Mul (fuses to SwiGLU), single consumer.
    let act = g.add_op(
        TensorOp::Silu,
        20,
        [4, 1, 2, 0],
        vec![norm],
        OpParams::default(),
    );
    let swiglu = g.add_op(
        TensorOp::Mul,
        21,
        [4, 1, 2, 0],
        vec![act, up],
        OpParams::default(),
    );
    // Second consumer of res1: res2 = res1 + swiglu.
    let _res2 = g.add_op(
        TensorOp::Add,
        30,
        [4, 1, 2, 0],
        vec![res1, swiglu],
        OpParams::default(),
    );

    let mut init = HashMap::new();
    init.insert(1, vec![0.5, -1.2, 2.3, -0.4, 1.1, 0.7, -2.0, 0.3]);
    init.insert(2, vec![-0.2, 0.8, -0.5, 1.4, -0.9, 1.2, 0.4, -0.6]);
    init.insert(3, vec![1.5, -0.7, 0.9, 2.1, -1.3, 0.6, 1.8, -0.5]);
    init.insert(99, vec![1.1, 0.9, 1.25, 0.85]);

    let mut fused = CpuNumericDispatcher {
        bufs: init.clone(),
        use_fused: true,
    };
    let mut unfused = CpuNumericDispatcher {
        bufs: init,
        use_fused: false,
    };

    assert_eq!(execute_graph(&g, &mut fused).unwrap(), 3); // 1 fused add+norm + 1 fused swiglu + 1 add
    assert_eq!(execute_graph(&g, &mut unfused).unwrap(), 5); // 2 + 2 + 1
    assert!(
        !fused.bufs.contains_key(&20),
        "fused SwiGLU elides single-consumer tmp write"
    );

    for (&a, &b) in fused.bufs[&30].iter().zip(&unfused.bufs[&30]) {
        assert!((a - b).abs() < 1e-6, "fused={a} vs unfused={b}");
    }
}
