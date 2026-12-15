//! PTX emission tests for `DeltaRuleBpttBwdKernel`.

use trueno_gpu::kernels::gdn::DeltaRuleBpttBwdKernel;
use trueno_gpu::kernels::Kernel;

#[test]
fn delta_bptt_bwd_emits_valid_ptx_and_loop() {
    let kernel = DeltaRuleBpttBwdKernel::new(16, 128);
    let ptx = kernel.emit_ptx();

    assert!(!ptx.is_empty(), "PTX must be non-empty");
    assert!(
        ptx.contains(".entry gdn_delta_bptt_bwd_s16_d128"),
        "missing .entry: {ptx}"
    );
    assert!(
        ptx.contains("sub.u32") || ptx.contains("sub.s32"),
        "expected reverse-time sub instruction in PTX: {ptx}"
    );
    assert!(
        ptx.contains("@%p") && ptx.contains("bra bptt_bwd_loop"),
        "expected conditional branch_if loop in PTX: {ptx}"
    );

    for param in ["d_q_ptr", "d_k_ptr", "d_v_ptr", "d_g_ptr", "d_beta_ptr"] {
        assert!(ptx.contains(param), "missing gradient param {param}: {ptx}");
    }
}

#[test]
fn delta_bptt_bwd_distinct_names_across_configs() {
    let k1 = DeltaRuleBpttBwdKernel::new(8, 64);
    let k2 = DeltaRuleBpttBwdKernel::new(16, 64);
    let k3 = DeltaRuleBpttBwdKernel::new(16, 128);

    assert_ne!(k1.name(), k2.name());
    assert_ne!(k2.name(), k3.name());
    assert_ne!(k1.name(), k3.name());
}
