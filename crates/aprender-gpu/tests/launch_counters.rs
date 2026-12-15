use std::sync::Mutex;
use trueno_gpu::launch_counters::{
    record_kernel_launch, reset_kernel_launches, snapshot_kernel_launches, total_kernel_launches,
};

static TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn test_launch_counters_record_snapshot_reset() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_kernel_launches();
    assert_eq!(total_kernel_launches(), 0);
    assert!(snapshot_kernel_launches().is_empty());

    record_kernel_launch("gemm_f32");
    record_kernel_launch("gemm_f32");
    record_kernel_launch("rmsnorm");

    assert_eq!(total_kernel_launches(), 3);
    let snap = snapshot_kernel_launches();
    assert_eq!(snap.get("gemm_f32").copied(), Some(2));
    assert_eq!(snap.get("rmsnorm").copied(), Some(1));

    reset_kernel_launches();
    assert_eq!(total_kernel_launches(), 0);
    assert!(snapshot_kernel_launches().is_empty());
}
