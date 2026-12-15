use entrenar::autograd::{
    cpu_matmul_calls_count, is_device_strict, matmul_compute, reset_cpu_matmul_calls,
    set_device_strict, DeviceStrictGuard,
};
use std::sync::Mutex;

static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(not(all(feature = "realizar", feature = "cuda")))]
#[test]
fn test_cpu_matmul_calls_increment_and_reset() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_device_strict(false);
    reset_cpu_matmul_calls();
    assert_eq!(cpu_matmul_calls_count(), 0);

    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [5.0f32, 6.0, 7.0, 8.0];
    let c = matmul_compute(&a, &b, 2, 2, 2);
    assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);
    assert_eq!(cpu_matmul_calls_count(), 1);

    reset_cpu_matmul_calls();
    assert_eq!(cpu_matmul_calls_count(), 0);
}

#[test]
fn test_device_strict_guard_restores_state() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_device_strict(false);
    assert!(!is_device_strict());

    {
        let _strict = DeviceStrictGuard::new(true);
        assert!(is_device_strict());
    }

    assert!(!is_device_strict());
}

#[test]
fn test_device_strict_is_thread_local() {
    let _strict = DeviceStrictGuard::new(true);
    assert!(is_device_strict());
    let other_thread_strict = std::thread::spawn(is_device_strict).join().expect("thread join");
    assert!(!other_thread_strict);
}

#[cfg(not(all(feature = "realizar", feature = "cuda")))]
#[test]
#[should_panic(expected = "DeviceStrict: refusing silent CPU matmul fallback")]
fn test_device_strict_refuses_cpu_fallback() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _strict = DeviceStrictGuard::new(true);
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [5.0f32, 6.0, 7.0, 8.0];
    let _ = matmul_compute(&a, &b, 2, 2, 2);
}
