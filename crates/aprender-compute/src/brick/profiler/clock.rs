//! Unified monotonic clock for native, WASI (`CLOCKID_MONOTONIC`), and `wasm32-unknown-unknown`.

/// Unified monotonic nanosecond clock across native, WASI, and browser WASM.
#[derive(Debug, Clone, Copy, Default)]
pub struct MonotonicClock;

impl MonotonicClock {
    /// Current monotonic timestamp in nanoseconds.
    #[inline]
    #[must_use]
    pub fn now_ns() -> u64 {
        now_ns()
    }

    /// Probe minimum non-zero clock tick delta in nanoseconds over 64 samples.
    #[must_use]
    pub fn clock_resolution_ns() -> u64 {
        let (mut min_delta, mut prev) = (None::<u64>, now_ns());
        for _ in 0..64 {
            let (mut cur, mut spins) = (now_ns(), 0u32);
            while cur == prev && spins < 10_000 {
                cur = now_ns();
                spins += 1;
            }
            if cur > prev {
                min_delta = Some(min_delta.map_or(cur - prev, |m| m.min(cur - prev)));
            }
            prev = cur;
        }
        min_delta.unwrap_or(0)
    }

    /// Whether browser `globalThis.crossOriginIsolated` is true (`false` off web).
    #[must_use]
    pub fn cross_origin_isolated() -> bool {
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        return js_sys::Reflect::get(&js_sys::global(), &"crossOriginIsolated".into())
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        false
    }
}

/// Current monotonic timestamp in nanoseconds (native `Instant`, WASI `CLOCKID_MONOTONIC`, or web `performance.now()`).
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[inline]
#[must_use]
pub fn now_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// Current monotonic timestamp in nanoseconds via `globalThis.performance.now()`.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[inline]
#[must_use]
pub fn now_ns() -> u64 {
    use wasm_bindgen::JsCast;
    js_sys::Reflect::get(&js_sys::global(), &"performance".into())
        .ok()
        .and_then(|p| {
            let f = js_sys::Reflect::get(&p, &"now".into())
                .ok()?
                .dyn_into::<js_sys::Function>()
                .ok()?;
            f.call0(&p).ok()?.as_f64()
        })
        .filter(|ms| ms.is_finite() && *ms >= 0.0)
        .map_or(0, |ms| (ms * 1_000_000.0) as u64)
}
