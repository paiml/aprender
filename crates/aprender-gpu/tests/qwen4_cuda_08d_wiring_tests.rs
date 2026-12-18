#![cfg(feature = "cuda")]

use trueno_gpu::kernels::{Kernel, Qwen4InitStreamsKernel, Qwen4SharedExpGateUpSwiglu2Kernel};

#[test]
fn qwen4_cuda_08d_public_reexports_wired() {
    assert_eq!(
        Qwen4SharedExpGateUpSwiglu2Kernel::new(32, 1).name(),
        "qwen4_shexp_gate_up_swiglu2_q8_0"
    );
    assert_eq!(
        Qwen4InitStreamsKernel::new(1, 1).name(),
        "qwen4_init_streams"
    );
}
