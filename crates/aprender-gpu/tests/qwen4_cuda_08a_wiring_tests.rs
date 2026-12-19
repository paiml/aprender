#![cfg(feature = "cuda")]

use trueno_gpu::kernels::{
    Kernel, Qwen4Q8_0Gemv1Kernel, Qwen4Q8_0Gemv2Kernel, Qwen4Q8_0Gemv2SmallNKernel,
};

#[test]
fn qwen4_cuda_08a_public_reexports_wired() {
    assert_eq!(
        Qwen4Q8_0Gemv1Kernel::new(32, 1).name(),
        "qwen4_q8_0_gemv1_4warp"
    );
    assert_eq!(
        Qwen4Q8_0Gemv2Kernel::new(32, 1).name(),
        "qwen4_q8_0_gemv2_4warp"
    );
    assert_eq!(
        Qwen4Q8_0Gemv2SmallNKernel::new(32, 1).name(),
        "qwen4_q8_0_gemv2_1warp"
    );
}
