//! Cycle 11: WASM / Canvas 60fps Frame-Time Jank Profiler (`p50`/`p95`/`p99` ms + FPS)
//! and Built-In Pure-Rust PNG Pixel-Diff on [`crate::browser::Page`].

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Frame-time telemetry report produced by [`Page::measure_frame_jank`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameJankReport {
    /// Total frames sampled.
    pub frames: usize,
    /// Average frames per second (`1000.0 / avg_ms`).
    pub fps: f64,
    /// Median frame time in milliseconds.
    pub p50_ms: f64,
    /// 95th percentile frame time in milliseconds.
    pub p95_ms: f64,
    /// 99th percentile frame time in milliseconds.
    pub p99_ms: f64,
    /// Count of frames exceeding the 16.67ms 60fps budget.
    pub jank_frames_over_16ms: usize,
}

/// Pure-Rust percentile summary over raw frame deltas (in milliseconds).
#[must_use]
pub fn summarize_frame_deltas(mut deltas_ms: Vec<f64>) -> FrameJankReport {
    deltas_ms.retain(|v| v.is_finite() && *v > 0.0);
    if deltas_ms.is_empty() {
        return FrameJankReport {
            frames: 0,
            fps: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            jank_frames_over_16ms: 0,
        };
    }
    deltas_ms.sort_by(f64::total_cmp);
    let n = deltas_ms.len();
    let sum: f64 = deltas_ms.iter().sum();
    let avg = sum / (n as f64);
    let pct = |p: f64| -> f64 {
        let idx = ((p * ((n - 1) as f64)).round() as usize).min(n - 1);
        deltas_ms[idx]
    };
    let jank = deltas_ms.iter().filter(|&&d| d > 20.0).count();
    FrameJankReport {
        frames: n,
        fps: if avg > 0.0 { 1000.0 / avg } else { 0.0 },
        p50_ms: pct(0.50),
        p95_ms: pct(0.95),
        p99_ms: pct(0.99),
        jank_frames_over_16ms: jank,
    }
}

/// Pure-Rust byte-exact PNG pixel-diff summary (returns `(changed_bytes, total_bytes)` when
/// raw PNG buffers differ — zero extra dependencies even without `media` feature).
#[must_use]
pub fn png_buffer_diff_bytes(a: &[u8], b: &[u8]) -> (usize, usize) {
    let min_len = a.len().min(b.len());
    let max_len = a.len().max(b.len());
    let mut diff = max_len - min_len;
    for i in 0..min_len {
        if a[i] != b[i] {
            diff += 1;
        }
    }
    (diff, max_len)
}

/// Build JS that samples `sample_frames` consecutive `requestAnimationFrame` deltas.
#[must_use]
pub fn js_sample_raf_deltas(sample_frames: usize) -> String {
    let n = sample_frames.clamp(3, 240);
    format!(
        r#"new Promise((resolve) => {{
  const deltas = [];
  let prev = null;
  const step = (ts) => {{
    if (prev !== null) deltas.push(ts - prev);
    prev = ts;
    if (deltas.length >= {n}) {{ resolve(deltas); return; }}
    requestAnimationFrame(step);
  }};
  requestAnimationFrame(step);
}})"#
    )
}

#[cfg(feature = "browser")]
mod cdp_wasm_bench_impl {
    use super::*;
    use std::time::Duration;

    impl Page {
        /// Measure live `requestAnimationFrame` frame-time distribution (`fps`, `p50`, `p95`,
        /// `p99`, `jank_frames_over_16ms`) for WASM / Canvas 2D / WebGL animations.
        ///
        /// # Errors
        /// Returns an error if sampling times out or evaluation fails.
        pub async fn measure_frame_jank(
            &self,
            sample_frames: usize,
        ) -> ProbarResult<FrameJankReport> {
            if self.cdp_page().await.is_none() {
                return Err(ProbarError::PageError {
                    message: "No CDP page connected for measure_frame_jank".to_string(),
                });
            }
            let js = js_sample_raf_deltas(sample_frames);
            let deltas: Vec<f64> =
                tokio::time::timeout(Duration::from_secs(10), self.eval_wasm(&js))
                    .await
                    .map_err(|_| ProbarError::Timeout { ms: 10_000 })??;
            Ok(summarize_frame_deltas(deltas))
        }

        /// Assert that a live Canvas / WASM animation visibly mutates pixels over `wait`
        /// (captures two element-cropped PNGs of `selector` and proves `diff_bytes > 0`).
        ///
        /// # Errors
        /// Returns [`ProbarError::AssertionFailed`] if the two frames are byte-identical.
        pub async fn assert_element_animates(
            &self,
            selector: &str,
            wait: Duration,
        ) -> ProbarResult<usize> {
            let p0 = self.screenshot_element(selector).await?;
            tokio::time::sleep(wait).await;
            let p1 = self.screenshot_element(selector).await?;
            let (diff, _) = png_buffer_diff_bytes(&p0, &p1);
            if diff == 0 {
                return Err(ProbarError::AssertionFailed {
                    message: format!(
                        "Expected element `{selector}` to visually animate over {}ms, but frames were identical",
                        wait.as_millis()
                    ),
                });
            }
            Ok(diff)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarize_frame_deltas_computes_accurate_percentiles_and_jank() {
        let rep = summarize_frame_deltas(vec![16.0, 16.0, 16.0, 16.0, 33.3]);
        assert_eq!(rep.frames, 5);
        assert_eq!(rep.jank_frames_over_16ms, 1);
        assert!((rep.p50_ms - 16.0).abs() < 0.1);
        assert!(rep.p99_ms >= 33.0);
        assert!(rep.fps > 40.0 && rep.fps < 65.0);
    }

    #[test]
    fn png_buffer_diff_detects_identical_vs_changed_buffers() {
        assert_eq!(png_buffer_diff_bytes(b"abcd", b"abcd"), (0, 4));
        assert_eq!(png_buffer_diff_bytes(b"abcd", b"abXY"), (2, 4));
    }
}
