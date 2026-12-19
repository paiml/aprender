#![cfg(feature = "cuda")]

use trueno_gpu::kernels::{Kernel, Qwen4F32GemvV4Kernel, Qwen4FusedGdnDecode2Kernel};

#[test]
fn qwen4_cuda_08c_public_reexports_wired() {
    assert_eq!(Qwen4F32GemvV4Kernel::new(4, 1).name(), "qwen4_f32_gemv_v4");
    assert_eq!(
        Qwen4FusedGdnDecode2Kernel::new(1, 4, 1, 32).name(),
        "qwen4_fused_gdn_decode2_tiled"
    );
}
