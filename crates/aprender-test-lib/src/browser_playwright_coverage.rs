//! Wave 18: Live CDP JavaScript & CSS Code Coverage (`start_js_coverage`,
//! `stop_js_coverage`, `start_css_coverage`, `stop_css_coverage`) and
//! Network Conditions Emulation (`emulate_network_conditions`, `NetworkProfile`)
//! — Playwright `page.coverage`, Puppeteer, and Lighthouse parity.

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Per-script JavaScript execution coverage captured via CDP `Profiler.takePreciseCoverage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsScriptCoverage {
    /// CDP script identifier.
    pub script_id: String,
    /// Script source URL (empty for inline/eval scripts).
    pub url: String,
    /// Number of V8 coverage ranges observed.
    pub total_ranges: usize,
    /// Number of V8 coverage ranges executed at least once (`count > 0`).
    pub covered_ranges: usize,
    /// Total byte span across ranges.
    pub total_bytes: u64,
    /// Executed byte span across ranges.
    pub covered_bytes: u64,
}

/// Single CSS rule usage record captured via CDP `CSS.stopRuleUsageTracking`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CssRuleUsageRecord {
    /// CDP stylesheet identifier.
    pub style_sheet_id: String,
    /// Rule start offset in characters.
    pub start_offset: f64,
    /// Rule end offset in characters.
    pub end_offset: f64,
    /// Whether the CSS rule matched at least one element.
    pub used: bool,
}

/// Aggregated JS or CSS coverage summary metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoverageSummary {
    /// Total items (ranges or CSS rules) tracked.
    pub total_items: usize,
    /// Items executed / matched.
    pub used_items: usize,
    /// Coverage percentage (`0.0..=100.0`).
    pub coverage_pct: f64,
}

/// Summarize JavaScript coverage across all captured scripts.
#[must_use]
pub fn summarize_js_coverage(scripts: &[JsScriptCoverage]) -> CoverageSummary {
    let total_items: usize = scripts.iter().map(|s| s.total_ranges).sum();
    let used_items: usize = scripts.iter().map(|s| s.covered_ranges).sum();
    let coverage_pct = if total_items == 0 {
        0.0
    } else {
        (used_items as f64 / total_items as f64) * 100.0
    };
    CoverageSummary {
        total_items,
        used_items,
        coverage_pct,
    }
}

/// Summarize CSS rule usage coverage across all tracked stylesheet rules.
#[must_use]
pub fn summarize_css_coverage(rules: &[CssRuleUsageRecord]) -> CoverageSummary {
    let total_items = rules.len();
    let used_items = rules.iter().filter(|r| r.used).count();
    let coverage_pct = if total_items == 0 {
        0.0
    } else {
        (used_items as f64 / total_items as f64) * 100.0
    };
    CoverageSummary {
        total_items,
        used_items,
        coverage_pct,
    }
}

/// Network throttling profile for CDP `Network.emulateNetworkConditions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NetworkProfile {
    /// Whether the browser is completely offline.
    pub offline: bool,
    /// Additional round-trip latency in milliseconds.
    pub latency_ms: f64,
    /// Maximum download throughput in bytes/sec (`-1.0` = unlimited).
    pub download_throughput_bps: f64,
    /// Maximum upload throughput in bytes/sec (`-1.0` = unlimited).
    pub upload_throughput_bps: f64,
}

impl NetworkProfile {
    /// Offline mode (all network fetches fail immediately).
    #[must_use]
    pub const fn offline() -> Self {
        Self {
            offline: true,
            latency_ms: 0.0,
            download_throughput_bps: 0.0,
            upload_throughput_bps: 0.0,
        }
    }

    /// Standard Lighthouse / DevTools Slow 3G preset (`400ms` RTT, `50 KB/s`).
    #[must_use]
    pub const fn slow_3g() -> Self {
        Self {
            offline: false,
            latency_ms: 400.0,
            download_throughput_bps: 50_000.0,
            upload_throughput_bps: 50_000.0,
        }
    }

    /// Unrestricted online network (disables throttling).
    #[must_use]
    pub const fn online() -> Self {
        Self {
            offline: false,
            latency_ms: 0.0,
            download_throughput_bps: -1.0,
            upload_throughput_bps: -1.0,
        }
    }
}

#[cfg(feature = "browser")]
mod coverage_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::css::{
        EnableParams as CssEnableParams, StartRuleUsageTrackingParams, StopRuleUsageTrackingParams,
    };
    use chromiumoxide::cdp::browser_protocol::dom::EnableParams as DomEnableParams;
    #[allow(deprecated)]
    use chromiumoxide::cdp::browser_protocol::network::{
        EmulateNetworkConditionsParams, EnableParams as NetworkEnableParams,
    };
    use chromiumoxide::cdp::js_protocol::profiler::{
        EnableParams as ProfilerEnableParams, StartPreciseCoverageParams,
        StopPreciseCoverageParams, TakePreciseCoverageParams,
    };

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Start precise V8 JavaScript code coverage via CDP `Profiler.startPreciseCoverage`
        /// (Playwright `page.coverage.startJSCoverage()` parity).
        pub async fn start_js_coverage(&self) -> ProbarResult<()> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("start_js_coverage requires live CDP page"))?;
            inner
                .execute(ProfilerEnableParams::default())
                .await
                .map_err(|e| page_err(format!("Profiler.enable failed: {e}")))?;
            let params = StartPreciseCoverageParams::builder()
                .call_count(true)
                .detailed(true)
                .build();
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Profiler.startPreciseCoverage failed: {e}")))?;
            Ok(())
        }

        /// Stop V8 JavaScript coverage and return per-script coverage records.
        pub async fn stop_js_coverage(&self) -> ProbarResult<Vec<JsScriptCoverage>> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("stop_js_coverage requires live CDP page"))?;
            let resp = inner
                .execute(TakePreciseCoverageParams::default())
                .await
                .map_err(|e| page_err(format!("Profiler.takePreciseCoverage failed: {e}")))?;
            inner
                .execute(StopPreciseCoverageParams::default())
                .await
                .map_err(|e| page_err(format!("Profiler.stopPreciseCoverage failed: {e}")))?;

            let mut out = Vec::with_capacity(resp.result.result.len());
            for script in &resp.result.result {
                let mut total_ranges = 0usize;
                let mut covered_ranges = 0usize;
                let mut total_bytes = 0u64;
                let mut covered_bytes = 0u64;
                for func in &script.functions {
                    for range in &func.ranges {
                        total_ranges += 1;
                        let span = u64::try_from(
                            range.end_offset.saturating_sub(range.start_offset).max(0),
                        )
                        .unwrap_or(0);
                        total_bytes += span;
                        if range.count > 0 {
                            covered_ranges += 1;
                            covered_bytes += span;
                        }
                    }
                }
                out.push(JsScriptCoverage {
                    script_id: script.script_id.as_ref().to_string(),
                    url: script.url.clone(),
                    total_ranges,
                    covered_ranges,
                    total_bytes,
                    covered_bytes,
                });
            }
            Ok(out)
        }

        /// Start CSS rule usage tracking via CDP `CSS.startRuleUsageTracking`
        /// (Playwright `page.coverage.startCSSCoverage()` parity).
        pub async fn start_css_coverage(&self) -> ProbarResult<()> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("start_css_coverage requires live CDP page"))?;
            inner
                .execute(DomEnableParams::default())
                .await
                .map_err(|e| page_err(format!("DOM.enable failed: {e}")))?;
            inner
                .execute(CssEnableParams::default())
                .await
                .map_err(|e| page_err(format!("CSS.enable failed: {e}")))?;
            inner
                .execute(StartRuleUsageTrackingParams::default())
                .await
                .map_err(|e| page_err(format!("CSS.startRuleUsageTracking failed: {e}")))?;
            Ok(())
        }

        /// Stop CSS rule usage tracking and return all matched/unmatched rule records.
        pub async fn stop_css_coverage(&self) -> ProbarResult<Vec<CssRuleUsageRecord>> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("stop_css_coverage requires live CDP page"))?;
            let resp = inner
                .execute(StopRuleUsageTrackingParams::default())
                .await
                .map_err(|e| page_err(format!("CSS.stopRuleUsageTracking failed: {e}")))?;
            let out = resp
                .rule_usage
                .iter()
                .map(|r| CssRuleUsageRecord {
                    style_sheet_id: r.style_sheet_id.as_ref().to_string(),
                    start_offset: r.start_offset,
                    end_offset: r.end_offset,
                    used: r.used,
                })
                .collect();
            Ok(out)
        }

        /// Emulate offline mode, latency, and bandwidth throttling via CDP
        /// `Network.emulateNetworkConditions`.
        pub async fn emulate_network_conditions(
            &self,
            profile: &NetworkProfile,
        ) -> ProbarResult<()> {
            if !profile.latency_ms.is_finite()
                || profile.latency_ms < 0.0
                || !profile.download_throughput_bps.is_finite()
                || !profile.upload_throughput_bps.is_finite()
            {
                return Err(page_err(
                    "NetworkProfile floats must be finite and latency_ms >= 0.0",
                ));
            }
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("emulate_network_conditions requires live CDP page"))?;
            inner
                .execute(NetworkEnableParams::default())
                .await
                .map_err(|e| page_err(format!("Network.enable failed: {e}")))?;
            #[allow(deprecated)]
            let params = EmulateNetworkConditionsParams::new(
                profile.offline,
                profile.latency_ms,
                profile.download_throughput_bps,
                profile.upload_throughput_bps,
            );
            inner
                .execute(params)
                .await
                .map_err(|e| page_err(format!("Network.emulateNetworkConditions failed: {e}")))?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_summaries_and_network_profiles_are_accurate() {
        let js = vec![JsScriptCoverage {
            script_id: "1".into(),
            url: "app.js".into(),
            total_ranges: 4,
            covered_ranges: 3,
            total_bytes: 200,
            covered_bytes: 150,
        }];
        let js_sum = summarize_js_coverage(&js);
        assert_eq!(js_sum.total_items, 4);
        assert_eq!(js_sum.used_items, 3);
        assert!((js_sum.coverage_pct - 75.0).abs() < 0.01);

        let css = vec![
            CssRuleUsageRecord {
                style_sheet_id: "s1".into(),
                start_offset: 0.0,
                end_offset: 20.0,
                used: true,
            },
            CssRuleUsageRecord {
                style_sheet_id: "s1".into(),
                start_offset: 21.0,
                end_offset: 45.0,
                used: false,
            },
        ];
        let css_sum = summarize_css_coverage(&css);
        assert_eq!(css_sum.used_items, 1);
        assert!((css_sum.coverage_pct - 50.0).abs() < 0.01);

        assert!(NetworkProfile::offline().offline);
        assert!(!NetworkProfile::online().offline);
        assert!((NetworkProfile::slow_3g().latency_ms - 400.0).abs() < 0.01);
    }
}
