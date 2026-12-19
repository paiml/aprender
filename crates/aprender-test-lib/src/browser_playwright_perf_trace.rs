//! Wave 12B: Live Chrome Performance Profile & Long-Task (`>50ms`) Observer
//! (`enable_long_task_observer`, `collect_long_tasks`, `collect_perf_profile`)
//! combining CDP `Performance.getMetrics` (JSHeapUsedSize, LayoutCount, RecalcStyleCount)
//! with live W3C `PerformanceObserver({ type: "longtask" })`.

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// A single W3C Long Task (`duration_ms >= 50.0`) captured on the main thread.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LongTaskEntry {
    /// Entry name (e.g. `"self"` or `"same-origin-descendant"`).
    pub name: String,
    /// Start timestamp in milliseconds.
    pub start_time_ms: f64,
    /// Blocking duration in milliseconds.
    pub duration_ms: f64,
}

/// Unified live Chrome performance profile snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerfProfileSnapshot {
    /// Used JS heap bytes from CDP `Performance.getMetrics`.
    pub js_heap_used_bytes: u64,
    /// Total JS heap bytes from CDP `Performance.getMetrics`.
    pub js_heap_total_bytes: u64,
    /// Cumulative layout count from CDP `Performance.getMetrics`.
    pub layout_count: u64,
    /// Cumulative style recalculation count from CDP `Performance.getMetrics`.
    pub recalc_style_count: u64,
    /// DOM node count from CDP `Performance.getMetrics`.
    pub nodes_count: u64,
    /// Recorded main-thread Long Tasks (`>= 50ms`).
    pub long_tasks: Vec<LongTaskEntry>,
}

/// Build JS that installs a buffered W3C `longtask` `PerformanceObserver` on `window.__probarLongTasks`.
#[must_use]
pub const fn js_install_long_task_observer() -> &'static str {
    r#"(() => {
  if (window.__probarLongTaskObs) {
    try { window.__probarLongTaskObs.disconnect(); } catch (_) {}
  }
  window.__probarLongTasks = [];
  if (typeof PerformanceObserver !== 'function') return false;
  try {
    const obs = new PerformanceObserver((list) => {
      for (const e of list.getEntries()) {
        window.__probarLongTasks.push({
          name: String(e.name || 'self'),
          start_time_ms: Number(e.startTime || 0),
          duration_ms: Number(e.duration || 0)
        });
      }
    });
    obs.observe({ type: 'longtask', buffered: true });
    window.__probarLongTaskObs = obs;
    return true;
  } catch (_) {
    return false;
  }
})()"#
}

#[cfg(feature = "browser")]
mod perf_trace_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::performance::{
        EnableParams as PerfEnableParams, GetMetricsParams,
    };

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Install a live W3C `longtask` (`>= 50ms`) observer on this page.
        pub async fn enable_long_task_observer(&self) -> ProbarResult<bool> {
            if self.cdp_page().await.is_none() {
                return Err(page_err(
                    "No CDP page connected for enable_long_task_observer",
                ));
            }
            self.eval_wasm(js_install_long_task_observer()).await
        }

        /// Return all main-thread Long Tasks (`>= 50ms`) recorded so far.
        pub async fn collect_long_tasks(&self) -> ProbarResult<Vec<LongTaskEntry>> {
            if self.cdp_page().await.is_none() {
                return Err(page_err("No CDP page connected for collect_long_tasks"));
            }
            self.eval_wasm(
                "Array.isArray(window.__probarLongTasks) ? window.__probarLongTasks : []",
            )
            .await
        }

        /// Capture a unified live Chrome performance snapshot combining CDP `Performance.getMetrics`
        /// (`JSHeapUsedSize`, `LayoutCount`, `RecalcStyleCount`, `Nodes`) with recorded Long Tasks.
        pub async fn collect_perf_profile(&self) -> ProbarResult<PerfProfileSnapshot> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for collect_perf_profile"))?;
            let _ = inner.execute(PerfEnableParams::default()).await;
            let metrics = inner
                .execute(GetMetricsParams::default())
                .await
                .map_err(|e| page_err(format!("Performance.getMetrics: {e}")))?;
            drop(inner);

            let mut js_heap_used_bytes = 0u64;
            let mut js_heap_total_bytes = 0u64;
            let mut layout_count = 0u64;
            let mut recalc_style_count = 0u64;
            let mut nodes_count = 0u64;

            for m in metrics.result.metrics {
                let v = if m.value.is_finite() && m.value >= 0.0 {
                    m.value as u64
                } else {
                    0
                };
                match m.name.as_str() {
                    "JSHeapUsedSize" => js_heap_used_bytes = v,
                    "JSHeapTotalSize" => js_heap_total_bytes = v,
                    "LayoutCount" => layout_count = v,
                    "RecalcStyleCount" => recalc_style_count = v,
                    "Nodes" => nodes_count = v,
                    _ => {}
                }
            }

            let long_tasks = self.collect_long_tasks().await?;
            Ok(PerfProfileSnapshot {
                js_heap_used_bytes,
                js_heap_total_bytes,
                layout_count,
                recalc_style_count,
                nodes_count,
                long_tasks,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perf_profile_and_long_task_types_roundtrip_json() {
        let p = PerfProfileSnapshot {
            js_heap_used_bytes: 1_048_576,
            js_heap_total_bytes: 2_097_152,
            layout_count: 4,
            recalc_style_count: 9,
            nodes_count: 120,
            long_tasks: vec![LongTaskEntry {
                name: "self".into(),
                start_time_ms: 12.5,
                duration_ms: 68.0,
            }],
        };
        assert_eq!(
            serde_json::from_str::<PerfProfileSnapshot>(&serde_json::to_string(&p).unwrap())
                .unwrap(),
            p
        );
        assert!(js_install_long_task_observer().contains("longtask"));
    }
}
