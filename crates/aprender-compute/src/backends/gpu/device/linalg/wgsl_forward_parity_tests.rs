//! MHW-WGPU-01 unit tests: Norm vs NeoX RoPE parity vs f64 oracle, per-head QK-RMSNorm,
//! and storage buffer partitioning avoiding 2-4 GiB single-buffer caps.

use super::{apply_per_head_rmsnorm, partition_storage_buffer, rope_rotate_heads_typed};

#[test]
fn mhw_wgpu_01_rope_norm_vs_neox_layout() {
    let mut norm = vec![1.0f32, 0.0, 0.0, 0.0];
    rope_rotate_heads_typed(&mut norm, 1, 4, 3, 10_000.0, 0);
    let a = 3.0f64;
    assert!((f64::from(norm[0]) - a.cos()).abs() < 1e-6);
    assert!((f64::from(norm[1]) - a.sin()).abs() < 1e-6);
    assert_eq!(norm[2], 0.0);
    assert_eq!(norm[3], 0.0);

    let mut neox = vec![1.0f32, 0.0, 0.0, 0.0];
    rope_rotate_heads_typed(&mut neox, 1, 4, 3, 10_000.0, 2);
    assert!((f64::from(neox[0]) - a.cos()).abs() < 1e-6);
    assert_eq!(neox[1], 0.0);
    assert!((f64::from(neox[2]) - a.sin()).abs() < 1e-6);
}

#[test]
fn mhw_wgpu_01_per_head_qk_rmsnorm_matches_f64_oracle() {
    let mut q = vec![3.0f32, 4.0, -1.0, 2.0];
    let w = vec![1.5f32, 0.5];
    let eps = 1e-6f32;
    apply_per_head_rmsnorm(&mut q, 2, 2, &w, eps);

    // Head 0: [3, 4] -> mean_sq = 12.5
    let inv0 = 1.0 / (12.5f64 + f64::from(eps)).sqrt();
    assert!((f64::from(q[0]) - 3.0 * inv0 * 1.5).abs() < 1e-6);
    assert!((f64::from(q[1]) - 4.0 * inv0 * 0.5).abs() < 1e-6);

    // Head 1: [-1, 2] -> mean_sq = 2.5
    let inv1 = 1.0 / (2.5f64 + f64::from(eps)).sqrt();
    assert!((f64::from(q[2]) - (-1.0) * inv1 * 1.5).abs() < 1e-6);
    assert!((f64::from(q[3]) - 2.0 * inv1 * 0.5).abs() < 1e-6);
}

#[test]
fn mhw_wgpu_01_storage_buffer_partition_respects_max_binding() {
    // 151_936 vocab rows x 14_336 bytes/row (~2.18 GiB) under 1 GiB max binding
    let row_bytes = 3584 * 4;
    let max_binding = 1u64 << 30;
    let parts = partition_storage_buffer(151_936, row_bytes, max_binding).unwrap();
    assert!(parts.len() >= 3);
    let mut covered = 0usize;
    for p in &parts {
        assert!(p.byte_len <= max_binding);
        assert_eq!(p.row_start, covered);
        assert_eq!(p.byte_offset, covered as u64 * row_bytes);
        covered += p.row_count;
    }
    assert_eq!(covered, 151_936);

    // Fail closed on zero or oversized single row
    assert!(partition_storage_buffer(10, 0, 1024).is_err());
    assert!(partition_storage_buffer(10, 2048, 1024).is_err());
}
