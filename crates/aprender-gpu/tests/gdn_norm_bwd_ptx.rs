#![cfg(feature = "cuda")]

use trueno_gpu::kernels::gdn::{GatedRmsNormBwdKernel, L2NormBwdKernel};
use trueno_gpu::kernels::Kernel;

#[test]
fn l2_norm_bwd_emits_valid_ptx_and_distinct_names() {
    let k64 = L2NormBwdKernel::new(64, 8, 1e-6);
    let k128 = L2NormBwdKernel::new(128, 16, 1e-6);

    assert_ne!(k64.name(), k128.name());
    assert_eq!(k128.grid(), (16, 1, 1));
    assert_eq!(k128.block(), (32, 1, 1));

    let ptx = k128.emit_ptx();
    assert!(!ptx.is_empty());
    assert!(ptx.contains(".entry gdn_l2_norm_bwd_128"), "{ptx}");
    assert!(ptx.contains("x_ptr"), "{ptx}");
    assert!(ptx.contains("d_out_ptr"), "{ptx}");
    assert!(ptx.contains("d_x_ptr"), "{ptx}");
    assert!(ptx.contains("rsqrt.approx.f32"), "{ptx}");
    assert!(ptx.contains("shfl.sync.down"), "{ptx}");
    assert!(ptx.contains("fma.rn.f32"), "{ptx}");
    assert!(!ptx.contains("div.rn.f32"), "{ptx}");
}

#[test]
fn gated_rmsnorm_bwd_emits_valid_ptx_and_distinct_names() {
    let k64 = GatedRmsNormBwdKernel::new(64, 8, 1e-6);
    let k128 = GatedRmsNormBwdKernel::new(128, 16, 1e-6);

    assert_ne!(k64.name(), k128.name());
    assert_eq!(k128.grid(), (16, 1, 1));
    assert_eq!(k128.block(), (32, 1, 1));

    let ptx = k128.emit_ptx();
    assert!(!ptx.is_empty());
    assert!(ptx.contains(".entry gdn_gated_rmsnorm_bwd_128"), "{ptx}");
    for param in [
        "o_ptr",
        "z_ptr",
        "w_ptr",
        "d_out_ptr",
        "d_o_ptr",
        "d_z_ptr",
        "d_w_ptr",
    ] {
        assert!(ptx.contains(param), "missing param {param}:\n{ptx}");
    }
    assert!(ptx.contains("rsqrt.approx.f32"), "{ptx}");
    assert!(ptx.contains("shfl.sync.down"), "{ptx}");
    assert!(ptx.contains("ex2.approx.f32"), "{ptx}");
    assert!(ptx.contains("div.rn.f32"), "{ptx}");
}
