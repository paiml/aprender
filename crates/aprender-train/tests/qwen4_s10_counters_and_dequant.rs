//! G9 S10 (#8892): unit tests for CUDA matmul honesty counters and QSA/GDN loader error paths.

use entrenar::autograd::{
    cuda_matmul_calls_count, is_cuda_matmul_disabled, reset_cuda_matmul_calls,
};

#[test]
fn cuda_matmul_counter_resets_cleanly_and_reports_disabled_without_cuda_feature() {
    reset_cuda_matmul_calls();
    assert_eq!(cuda_matmul_calls_count(), 0);
    #[cfg(not(all(feature = "realizar", feature = "cuda")))]
    assert!(
        is_cuda_matmul_disabled(),
        "without realizar+cuda features, is_cuda_matmul_disabled must return true"
    );
    #[cfg(all(feature = "realizar", feature = "cuda"))]
    let _ = is_cuda_matmul_disabled();
}
