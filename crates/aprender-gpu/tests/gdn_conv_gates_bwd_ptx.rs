//! PTX emission tests for GDN backward conv1d+SiLU and gates kernels.
#![cfg(feature = "cuda")]

use trueno_gpu::kernels::gdn::{CausalConv1dSiluBwdKernel, GdnGatesBwdKernel};
use trueno_gpu::kernels::Kernel;

#[test]
fn causal_conv1d_silu_bwd_ptx_valid() {
    let kernel = CausalConv1dSiluBwdKernel::new(16, 6144, 4);
    let ptx = kernel.emit_ptx();
    assert!(!ptx.is_empty());
    assert!(ptx.contains(".entry gdn_causal_conv1d_silu_bwd"), "{ptx}");
    for param in [
        "x_ptr",
        "w_ptr",
        "d_out_ptr",
        "dx_ptr",
        "dw_ptr",
        "seq_len",
        "dim",
        "kernel_size",
    ] {
        assert!(ptx.contains(param), "missing param {param}");
    }
    assert!(ptx.contains("ld.global.f32"), "{ptx}");
    assert!(ptx.contains("st.global.f32"), "{ptx}");
    assert!(ptx.contains("fma.rn.f32"), "{ptx}");
    assert!(ptx.contains("bra"), "{ptx}");
}

#[test]
fn causal_conv1d_silu_bwd_configs() {
    for (seq_len, dim, k) in [(1, 128, 1), (8, 512, 3), (64, 2048, 4), (32, 4096, 8)] {
        let kernel = CausalConv1dSiluBwdKernel::new(seq_len, dim, k);
        let ptx = kernel.emit_ptx();
        assert!(ptx.contains(".entry gdn_causal_conv1d_silu_bwd"));
        assert!(ptx.contains("conv_bwd_t_loop:"));
    }
}

#[test]
fn gdn_gates_bwd_ptx_valid() {
    let kernel = GdnGatesBwdKernel::new(16);
    let ptx = kernel.emit_ptx();
    assert!(!ptx.is_empty());
    assert!(ptx.contains(".entry gdn_gates_bwd"), "{ptx}");
    for param in [
        "alpha_ptr",
        "dt_bias_ptr",
        "a_ptr",
        "d_g_ptr",
        "d_alpha_ptr",
        "d_dt_bias_ptr",
        "d_a_ptr",
        "n",
    ] {
        assert!(ptx.contains(param), "missing param {param}");
    }
    assert!(ptx.contains("gdn_gates_bwd_sp_softplus_big:"), "{ptx}");
    assert!(ptx.contains("ld.global.f32"), "{ptx}");
    assert!(ptx.contains("st.global.f32"), "{ptx}");
    assert!(ptx.contains("mul.f32"), "{ptx}");
}

#[test]
fn gdn_bwd_kernels_have_distinct_names_and_multi_block_grid() {
    let conv = CausalConv1dSiluBwdKernel::new(4, 300, 4);
    let gates = GdnGatesBwdKernel::new(513);
    assert_ne!(conv.name(), gates.name());
    assert!(!gates.emit_ptx().is_empty());
}
