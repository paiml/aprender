#![cfg(feature = "cuda")]

use trueno_gpu::kernels::{
    Kernel, Qwen4MoeIndirectDownShared2Kernel, Qwen4MoeIndirectGateUpSwiglu2Kernel,
};

#[test]
fn qwen4_cuda_08b_public_reexports_wired() {
    assert_eq!(
        Qwen4MoeIndirectGateUpSwiglu2Kernel::new(32, 32, 1, 1).name(),
        "qwen4_moe_indirect_gate_up_swiglu2_q8_0"
    );
    assert_eq!(
        Qwen4MoeIndirectDownShared2Kernel::new(32, 32, 1, 1).name(),
        "qwen4_moe_indirect_down_shared2_q8_0"
    );
}
