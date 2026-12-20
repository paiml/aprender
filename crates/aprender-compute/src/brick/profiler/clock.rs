//! Unified monotonic nanosecond clock for native, WASI (`std::time::Instant` /
//! `CLOCKID_MONOTONIC`), and `wasm32-unknown-unknown` (`globalThis.performance.now()`).

/// Current monotonic timestamp in nanoseconds.
///
/// Uses `std::time::Instant` on native and WASI targets (backed by WASI
/// `CLOCKID_MONOTONIC` in `std`), and `globalThis.performance.now()` on
/// `wasm32-unknown-unknown` (supporting both `Window` and `WorkerGlobalScope`).
/// Panics on `wasm32-unknown-unknown` if `globalThis.performance.now()` is unavailable
/// rather than silently returning `0`.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[inline]
#[must_use]
pub(crate) fn now_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// Current monotonic timestamp in nanoseconds via `globalThis.performance.now()`.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[inline]
#[must_use]
pub(crate) fn now_ns() -> u64 {
    use wasm_bindgen::JsCast;
    let perf = js_sys::Reflect::get(&js_sys::global(), &"performance".into())
        .ok()
        .expect("globalThis.performance unavailable on wasm32-unknown-unknown");
    let func = js_sys::Reflect::get(&perf, &"now".into())
        .ok()
        .and_then(|v| v.dyn_into::<js_sys::Function>().ok())
        .expect("globalThis.performance.now unavailable on wasm32-unknown-unknown");
    let ms = func
        .call0(&perf)
        .ok()
        .and_then(|v| v.as_f64())
        .filter(|ms| ms.is_finite() && *ms >= 0.0)
        .expect("globalThis.performance.now() returned invalid timestamp");
    (ms * 1_000_000.0) as u64
}
