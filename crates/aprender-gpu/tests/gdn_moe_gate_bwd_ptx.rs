use trueno_gpu::kernels::gdn::MoeSharedGateBwdKernel;
use trueno_gpu::kernels::Kernel;

#[test]
fn moe_shared_gate_bwd_emits_valid_ptx_with_expected_params() {
    let kernel = MoeSharedGateBwdKernel::new(16, 2048);
    let ptx = kernel.emit_ptx();

    assert!(!ptx.is_empty(), "PTX output must not be empty");
    assert!(
        ptx.contains(".entry moe_shared_gate_bwd_16_2048"),
        "missing .entry: {ptx}"
    );
    for param in ["g", "s", "d_y", "d_s", "d_g"] {
        assert!(
            ptx.contains(&format!(".param .u64 {param}")),
            "missing param {param} in PTX:\n{ptx}"
        );
    }
    assert!(ptx.contains("ex2.approx.f32"), "expected sigmoid ex2");
    assert!(ptx.contains("st.global.f32"), "expected global stores");
    assert_eq!(kernel.grid(), (1, 1, 1));
    assert_eq!(kernel.block(), (256, 1, 1));
}

#[test]
fn moe_shared_gate_bwd_distinct_names_across_configs() {
    let k1 = MoeSharedGateBwdKernel::new(8, 1024);
    let k2 = MoeSharedGateBwdKernel::new(8, 2048);
    let k3 = MoeSharedGateBwdKernel::new(32, 1024);

    assert_ne!(k1.name(), k2.name());
    assert_ne!(k1.name(), k3.name());
    assert_ne!(k2.name(), k3.name());

    let ptx2 = k2.emit_ptx();
    let ptx3 = k3.emit_ptx();
    assert!(ptx2.contains(".entry moe_shared_gate_bwd_8_2048"));
    assert!(ptx3.contains(".entry moe_shared_gate_bwd_32_1024"));
}
