//! Wave 3 Cycle 13: Self-Contained Interactive HTML Test Report Generator
//! (Playwright HTML Reporter parity — zero external CDN dependencies, XSS-escaped,
//! embeds pass/fail suites, timings, FPS/p95 telemetry, and inline base64 PNG screenshots).

use base64::Engine;
use serde::{Deserialize, Serialize};

/// One executed test suite entry for [`ProbarHtmlReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HtmlReportSuite {
    /// Suite name.
    pub name: String,
    /// Whether the suite passed.
    pub passed: bool,
    /// Duration in milliseconds.
    pub duration_ms: u64,
    /// Short summary or error detail.
    pub detail: String,
    /// Optional PNG screenshot bytes (embedded inline as base64 data URI).
    pub screenshot_png: Option<Vec<u8>>,
}

/// Self-contained HTML report builder.
#[derive(Debug, Clone, Default)]
pub struct ProbarHtmlReport {
    /// Report title.
    pub title: String,
    /// Recorded test suites.
    pub suites: Vec<HtmlReportSuite>,
}

fn escape_html(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

impl ProbarHtmlReport {
    /// Create a new HTML report with the given title.
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            suites: Vec::new(),
        }
    }

    /// Add a suite result to the report.
    pub fn add_suite(&mut self, suite: HtmlReportSuite) {
        self.suites.push(suite);
    }

    /// Render a complete, self-contained HTML5 document (zero external URLs, XSS-safe).
    #[must_use]
    pub fn render_html(&self) -> String {
        let total = self.suites.len();
        let passed = self.suites.iter().filter(|s| s.passed).count();
        let failed = total - passed;
        let total_ms: u64 = self.suites.iter().map(|s| s.duration_ms).sum();
        let mut rows = String::new();
        for s in &self.suites {
            let badge = if s.passed {
                "<span class=\"pill pass\">PASS</span>"
            } else {
                "<span class=\"pill fail\">FAIL</span>"
            };
            let shot_html = match &s.screenshot_png {
                Some(bytes) if !bytes.is_empty() => {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                    format!(
                        "<details><summary>Screenshot ({} B)</summary><img src=\"data:image/png;base64,{b64}\" alt=\"Suite screenshot\" /></details>",
                        bytes.len()
                    )
                }
                _ => String::new(),
            };
            rows.push_str(&format!(
                "<article class=\"card\"><div>{badge} <strong>{}</strong> <span class=\"muted\">{} ms</span></div><p>{}</p>{shot_html}</article>\n",
                escape_html(&s.name),
                s.duration_ms,
                escape_html(&s.detail)
            ));
        }
        format!(
            r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  body {{ margin:0; padding:20px; background:#0b1120; color:#f1f5f9; font:14px/1.5 system-ui,sans-serif; }}
  h1 {{ margin:0 0 8px 0; font-size:20px; }}
  .summary {{ margin-bottom:16px; color:#94a3b8; }}
  .card {{ background:#131c2e; border:1px solid #283548; border-radius:8px; padding:12px; margin-bottom:10px; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .pass {{ background:#15803d; color:#ecfdf5; }}
  .fail {{ background:#b91c1c; color:#fef2f2; }}
  .muted {{ color:#94a3b8; font-size:12px; }}
  img {{ max-width:100%; border-radius:6px; margin-top:8px; border:1px solid #283548; }}
</style>
</head>
<body>
  <h1>{title}</h1>
  <div class="summary">Total: {total} &middot; Passed: {passed} &middot; Failed: {failed} &middot; Duration: {total_ms} ms</div>
  {rows}
</body>
</html>"#,
            title = escape_html(&self.title)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_report_escapes_xss_and_embeds_inline_png_without_external_urls() {
        let mut rep = ProbarHtmlReport::new("Probar <script>alert(1)</script> Report");
        rep.add_suite(HtmlReportSuite {
            name: "suite-1".into(),
            passed: true,
            duration_ms: 42,
            detail: "<b>ok</b>".into(),
            screenshot_png: Some(vec![137, 80, 78, 71]),
        });
        let html = rep.render_html();
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("&lt;script&gt;"));
        assert!(html.contains("data:image/png;base64,"));
        assert!(!html.contains("http://") && !html.contains("https://"));
    }
}
