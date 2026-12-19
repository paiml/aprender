//! Wave 27 (Fable52 Wave 30 hardened): Live Runtime Error Collector (`install_error_collector`,
//! `drain_collected_errors`, `assert_zero_runtime_errors`), Resource Timing Profiler
//! (`collect_resource_timings`, `summarize_resource_timings`), and Web Vitals / Navigation
//! Timing Snapshot (`capture_web_vitals_snapshot`, `check_web_vitals_budget`).

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;

/// A captured browser runtime error (`console.error`, `pageerror`, or `unhandledrejection`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeErrorEntry {
    /// Error category (`"console.error"`, `"pageerror"`, or `"unhandledrejection"`).
    pub kind: String,
    /// Human-readable error message (capped to 4096 chars).
    pub message: String,
}

/// A single PerformanceResourceTiming entry from `performance.getEntriesByType("resource")`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceTimingEntry {
    /// Resource URL or name.
    pub name: String,
    /// Initiator type (`"script"`, `"fetch"`, `"xmlhttprequest"`, `"link"`, `"img"`, etc.).
    pub initiator_type: String,
    /// Total duration in milliseconds.
    pub duration_ms: f64,
    /// Encoded transfer size in bytes (0 for cross-origin opaque or memory-cached resources).
    pub transfer_size: u64,
}

/// Aggregate summary of captured resource timing entries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceTimingSummary {
    /// Number of captured resource timing entries.
    pub total_entries: usize,
    /// Sum of `transfer_size` across all entries.
    pub total_transfer_bytes: u64,
    /// Slowest single resource duration in milliseconds.
    pub max_duration_ms: f64,
    /// Name/URL of the slowest resource (empty if no entries).
    pub slowest_name: String,
}

/// Navigation Timing L2 + Paint Timing snapshot for Core Web Vitals budget gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NavigationVitalsSnapshot {
    /// Time to First Byte (`responseStart - requestStart`) in milliseconds.
    pub ttfb_ms: f64,
    /// `domContentLoadedEventEnd - startTime` in milliseconds.
    pub dom_content_loaded_ms: f64,
    /// `loadEventEnd - startTime` in milliseconds.
    pub load_event_ms: f64,
    /// First Contentful Paint (`first-contentful-paint`) in milliseconds if available.
    pub fcp_ms: Option<f64>,
    /// Total count of PerformanceResourceTiming entries currently recorded.
    pub resource_count: usize,
}

/// Summarize a slice of [`ResourceTimingEntry`] values into aggregate totals and slowest resource.
#[must_use]
pub fn summarize_resource_timings(entries: &[ResourceTimingEntry]) -> ResourceTimingSummary {
    let mut total_transfer_bytes: u64 = 0;
    let mut max_duration_ms: f64 = 0.0;
    let mut slowest_name = String::new();

    for entry in entries {
        total_transfer_bytes = total_transfer_bytes.saturating_add(entry.transfer_size);
        if entry.duration_ms.is_finite() && entry.duration_ms > max_duration_ms {
            max_duration_ms = entry.duration_ms;
            slowest_name = entry.name.clone();
        }
    }

    ResourceTimingSummary {
        total_entries: entries.len(),
        total_transfer_bytes,
        max_duration_ms,
        slowest_name,
    }
}

/// Verify that a [`NavigationVitalsSnapshot`] has finite non-negative timings within budgets.
///
/// # Errors
/// Returns `ProbarError::PageError` when TTFB or FCP is non-finite, negative, or exceeds budget.
pub fn check_web_vitals_budget(
    snapshot: &NavigationVitalsSnapshot,
    max_ttfb_ms: f64,
    max_fcp_ms: f64,
) -> ProbarResult<()> {
    if !max_ttfb_ms.is_finite()
        || max_ttfb_ms <= 0.0
        || !max_fcp_ms.is_finite()
        || max_fcp_ms <= 0.0
    {
        return Err(ProbarError::PageError {
            message: "check_web_vitals_budget: budgets must be finite and > 0".to_string(),
        });
    }
    if !snapshot.ttfb_ms.is_finite() || snapshot.ttfb_ms < 0.0 {
        return Err(ProbarError::PageError {
            message: format!("invalid non-finite or negative TTFB: {}", snapshot.ttfb_ms),
        });
    }
    if snapshot.ttfb_ms > max_ttfb_ms {
        return Err(ProbarError::PageError {
            message: format!(
                "TTFB budget exceeded: {:.1}ms > {:.1}ms",
                snapshot.ttfb_ms, max_ttfb_ms
            ),
        });
    }
    if let Some(fcp) = snapshot.fcp_ms {
        if !fcp.is_finite() || fcp < 0.0 {
            return Err(ProbarError::PageError {
                message: format!("invalid non-finite or negative FCP: {fcp}"),
            });
        }
        if fcp > max_fcp_ms {
            return Err(ProbarError::PageError {
                message: format!("FCP budget exceeded: {fcp:.1}ms > {max_fcp_ms:.1}ms"),
            });
        }
    }
    Ok(())
}

#[cfg(feature = "browser")]
mod telemetry_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::page::AddScriptToEvaluateOnNewDocumentParams;

    const ERROR_COLLECTOR_SCRIPT: &str = r#"(() => {
  if (window.__probarErrCollectorInstalled) return "already";
  window.__probarErrCollectorInstalled = true;
  window.__probarErrLog = [];
  let inErrorHook = false;
  const safeStr = (v) => {
    try {
      if (v instanceof Error) return String(v.message || v).slice(0, 4096);
      if (typeof v === "string") return v.slice(0, 4096);
      return String(JSON.stringify(v)).slice(0, 4096);
    } catch (_) {
      try { return String(v).slice(0, 4096); } catch (_) { return "[unserializable]"; }
    }
  };
  const pushErr = (kind, msg) => {
    if (!Array.isArray(window.__probarErrLog)) window.__probarErrLog = [];
    if (window.__probarErrLog.length >= 256) window.__probarErrLog.shift();
    window.__probarErrLog.push({ kind: String(kind), message: String(msg ?? "").slice(0, 4096) });
  };
  window.addEventListener("error", (ev) => {
    pushErr("pageerror", ev && ev.message ? ev.message : "window error");
  });
  window.addEventListener("unhandledrejection", (ev) => {
    const r = ev && ev.reason;
    pushErr("unhandledrejection", safeStr(r ?? "unhandled rejection"));
  });
  const origError = console.error;
  console.error = function(...args) {
    if (!inErrorHook) {
      inErrorHook = true;
      try { pushErr("console.error", args.map(safeStr).join(" ")); } finally { inErrorHook = false; }
    }
    return origError.apply(console, args);
  };
  return "installed";
})()"#;

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Install an idempotent browser error collector (`console.error`, `pageerror`,
        /// `unhandledrejection`) on both the current document and future navigations.
        pub async fn install_error_collector(&self) -> ProbarResult<()> {
            let already: bool = self
                .eval_wasm("Boolean(window.__probarErrCollectorInstalled)")
                .await
                .unwrap_or(false);
            if !already {
                let cdp = self
                    .cdp_page()
                    .await
                    .ok_or_else(|| page_err("install_error_collector: no CDP page connected"))?;
                cdp.execute(AddScriptToEvaluateOnNewDocumentParams::new(
                    ERROR_COLLECTOR_SCRIPT.to_string(),
                ))
                .await
                .map_err(|e| page_err(format!("install_error_collector init script: {e}")))?;
                drop(cdp);
            }
            let _: String = self.eval_wasm(ERROR_COLLECTOR_SCRIPT).await?;
            Ok(())
        }

        /// Drain and return all runtime errors collected since installation or the previous drain.
        pub async fn drain_collected_errors(&self) -> ProbarResult<Vec<RuntimeErrorEntry>> {
            let raw: String = self
                .eval_wasm(
                    r#"(() => {
  const out = Array.isArray(window.__probarErrLog) ? window.__probarErrLog.slice() : [];
  window.__probarErrLog = [];
  return JSON.stringify(out);
})()"#,
                )
                .await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("drain_collected_errors parse: {e}")))
        }

        /// Drain collected runtime errors and fail loudly if any `console.error`, `pageerror`,
        /// or `unhandledrejection` occurred.
        pub async fn assert_zero_runtime_errors(&self) -> ProbarResult<()> {
            let errors = self.drain_collected_errors().await?;
            if errors.is_empty() {
                return Ok(());
            }
            let detail = errors
                .iter()
                .map(|e| format!("[{}] {}", e.kind, e.message))
                .collect::<Vec<_>>()
                .join("; ");
            Err(page_err(format!(
                "assert_zero_runtime_errors: captured {} error(s): {detail}",
                errors.len()
            )))
        }

        /// Collect up to `max_entries` (clamped to `[1, 2000]`) PerformanceResourceTiming entries.
        pub async fn collect_resource_timings(
            &self,
            max_entries: usize,
        ) -> ProbarResult<Vec<ResourceTimingEntry>> {
            let cap = max_entries.clamp(1, 2000);
            let js = format!(
                r#"(() => {{
  const entries = (performance.getEntriesByType("resource") || []).slice(0, {cap});
  return JSON.stringify(entries.map((e) => ({{
    name: String(e.name || ""),
    initiator_type: String(e.initiatorType || ""),
    duration_ms: Number.isFinite(e.duration) && e.duration > 0 ? e.duration : 0,
    transfer_size: Number.isFinite(e.transferSize) && e.transferSize > 0
      ? Math.min(Math.round(e.transferSize), Number.MAX_SAFE_INTEGER) : 0
  }})));
}})()"#
            );
            let raw: String = self.eval_wasm(&js).await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("collect_resource_timings parse: {e}")))
        }

        /// Capture a Navigation Timing L2 + Paint Timing (`first-contentful-paint`) snapshot.
        pub async fn capture_web_vitals_snapshot(&self) -> ProbarResult<NavigationVitalsSnapshot> {
            let raw: String = self
                .eval_wasm(
                    r#"(() => {
  const nav = (performance.getEntriesByType("navigation") || [])[0];
  const paints = performance.getEntriesByType("paint") || [];
  const fcpEntry = paints.find((p) => p.name === "first-contentful-paint");
  const resources = performance.getEntriesByType("resource") || [];
  const ttfb = nav && Number.isFinite(nav.responseStart - nav.requestStart)
    ? Math.max(0, nav.responseStart - nav.requestStart) : 0;
  const dcl = nav && Number.isFinite(nav.domContentLoadedEventEnd)
    ? Math.max(0, nav.domContentLoadedEventEnd) : 0;
  const load = nav && Number.isFinite(nav.loadEventEnd)
    ? Math.max(0, nav.loadEventEnd) : 0;
  const fcp = fcpEntry && Number.isFinite(fcpEntry.startTime) ? Math.max(0, fcpEntry.startTime) : null;
  return JSON.stringify({
    ttfb_ms: ttfb,
    dom_content_loaded_ms: dcl,
    load_event_ms: load,
    fcp_ms: fcp,
    resource_count: resources.length
  });
})()"#,
                )
                .await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("capture_web_vitals_snapshot parse: {e}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_summarize_resource_timings_aggregates_and_slowest() {
        let entries = vec![
            ResourceTimingEntry {
                name: "https://example.test/app.js".to_string(),
                initiator_type: "script".to_string(),
                duration_ms: 12.5,
                transfer_size: 4096,
            },
            ResourceTimingEntry {
                name: "https://example.test/app.wasm".to_string(),
                initiator_type: "fetch".to_string(),
                duration_ms: 88.2,
                transfer_size: 160_000,
            },
        ];
        let summary = summarize_resource_timings(&entries);
        assert_eq!(summary.total_entries, 2);
        assert_eq!(summary.total_transfer_bytes, 164_096);
        assert!((summary.max_duration_ms - 88.2).abs() < 1e-6);
        assert_eq!(summary.slowest_name, "https://example.test/app.wasm");
    }

    #[test]
    fn test_check_web_vitals_budget_pass_fail_and_nan_guard() {
        let good = NavigationVitalsSnapshot {
            ttfb_ms: 25.0,
            dom_content_loaded_ms: 120.0,
            load_event_ms: 180.0,
            fcp_ms: Some(95.0),
            resource_count: 10,
        };
        assert!(check_web_vitals_budget(&good, 500.0, 1800.0).is_ok());
        assert!(check_web_vitals_budget(&good, 10.0, 1800.0).is_err());
        assert!(check_web_vitals_budget(&good, 500.0, 50.0).is_err());
        assert!(check_web_vitals_budget(&good, 0.0, 1800.0).is_err());

        let nan_ttfb = NavigationVitalsSnapshot {
            ttfb_ms: f64::NAN,
            ..good.clone()
        };
        assert!(check_web_vitals_budget(&nan_ttfb, 500.0, 1800.0).is_err());
        let neg_fcp = NavigationVitalsSnapshot {
            fcp_ms: Some(-5.0),
            ..good
        };
        assert!(check_web_vitals_budget(&neg_fcp, 500.0, 1800.0).is_err());
    }
}
