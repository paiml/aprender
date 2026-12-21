use super::plan_mwv_q5k_launch;

#[test]
fn plan_mwv_q5k_launch_clamps_warps_and_separates_cache_keys_and_block_dims() {
    // Zero warps clamps to 1 warp / 32 threads; >32 warps clamps to 32 warps / 1024 threads (CUDA max).
    assert_eq!(plan_mwv_q5k_launch(256, 64, 0), (1, [256, 64, 1], 32));
    assert_eq!(plan_mwv_q5k_launch(256, 64, 32), (32, [256, 64, 32], 1024));
    assert_eq!(plan_mwv_q5k_launch(256, 64, 33), (32, [256, 64, 32], 1024));
    // Default GPU profile (3 warps = 96 threads).
    assert_eq!(plan_mwv_q5k_launch(256, 64, 3), (3, [256, 64, 3], 96));
    // Distinct warp counts for identical (k, n) must produce distinct cache keys and block widths.
    let p4 = plan_mwv_q5k_launch(256, 64, 4);
    let p1 = plan_mwv_q5k_launch(256, 64, 1);
    assert_eq!(p4, (4, [256, 64, 4], 128));
    assert_eq!(p1, (1, [256, 64, 1], 32));
    assert_ne!(p4.1, p1.1);
    assert_ne!(p4.2, p1.2);
    // Distinct k, n, warps pin argument order (kills k/n swap).
    assert_eq!(plan_mwv_q5k_launch(1024, 128, 6), (6, [1024, 128, 6], 192));
}
