#![cfg(feature = "cuda")]

use trueno_gpu::kernels::gdn::DeltaRuleScanSaveStatesKernel;
use trueno_gpu::kernels::Kernel;

#[test]
fn delta_scan_states_emits_valid_ptx_with_states_out_and_loop() {
    let kernel = DeltaRuleScanSaveStatesKernel::new(4, 2, 16);
    let ptx = kernel.emit_ptx();

    assert!(!ptx.is_empty(), "PTX must be non-empty");
    assert!(
        ptx.contains(".entry gdn_delta_rule_scan_states_s4_d16"),
        "PTX missing .entry for kernel name: {ptx}"
    );
    assert!(
        ptx.contains(".param .u64 states_out"),
        "PTX missing states_out parameter: {ptx}"
    );
    assert!(
        ptx.contains("gdn_scan_states_loop:"),
        "PTX missing loop label: {ptx}"
    );
    // 16 per-token state stores + 1 output store + 16 final state stores = 33
    assert_eq!(
        ptx.matches("st.global.f32").count(),
        33,
        "expected per-token state_out stores + output + final state stores"
    );
    assert_eq!(kernel.grid(), (2, 1, 1));
    assert_eq!(kernel.block(), (16, 1, 1));
    assert_eq!(kernel.shared_bytes(), 16 * 2 * 4);
}

#[test]
fn delta_scan_states_distinct_names_across_configs() {
    let k1 = DeltaRuleScanSaveStatesKernel::new(4, 2, 16);
    let k2 = DeltaRuleScanSaveStatesKernel::new(8, 2, 16);
    let k3 = DeltaRuleScanSaveStatesKernel::new(4, 2, 32);

    assert_ne!(k1.name(), k2.name());
    assert_ne!(k1.name(), k3.name());
    assert_ne!(k2.name(), k3.name());

    assert!(k1.emit_ptx().contains(&format!(".entry {}", k1.name())));
    assert!(k2.emit_ptx().contains(&format!(".entry {}", k2.name())));
    assert!(k3.emit_ptx().contains(&format!(".entry {}", k3.name())));
}
