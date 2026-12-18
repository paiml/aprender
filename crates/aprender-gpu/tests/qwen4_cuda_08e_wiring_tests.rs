#![cfg(feature = "cuda")]

use trueno_gpu::kernels::{
    Kernel, Qwen4HcPostDownKernel, Qwen4HcStreamMixSumKernel, Qwen4PerStreamRmsNormKernel,
    Qwen4SwigluVecKernel,
};

#[test]
fn qwen4_cuda_08e_public_reexports_wired() {
    assert_eq!(
        Qwen4PerStreamRmsNormKernel::new(1, 1, 0.0).name(),
        "qwen4_per_stream_rms_norm"
    );
    assert_eq!(
        Qwen4HcPostDownKernel::new(1, 1).name(),
        "qwen4_hc_post_down"
    );
    assert_eq!(
        Qwen4HcStreamMixSumKernel::new(1, 1).name(),
        "qwen4_hc_stream_mix_sum"
    );
    assert_eq!(Qwen4SwigluVecKernel::new(1).name(), "qwen4_swiglu_vec");
}
