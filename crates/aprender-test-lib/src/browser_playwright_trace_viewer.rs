//! Wave 8A: Self-Contained Interactive Trace Viewer Web GUI (timeline scrubber +
//! synchronized embedded PNG frames + action/console/network inspector),
//! closing `CRUX-2673` (`roadmap-trace-gui`) for [`crate::browser::Page`].

use base64::Engine;
use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::ProbarResult;

/// A single recorded action step in an interactive Probar trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceActionStep {
    /// Zero-based sequential step index.
    pub index: usize,
    /// Relative timestamp in milliseconds from trace start.
    pub timestamp_ms: u64,
    /// Action duration in milliseconds.
    pub duration_ms: u64,
    /// Action name (e.g. `"goto"`, `"click"`, `"fill"`, `"expect_text"`).
    pub action: String,
    /// Optional target selector or URL.
    pub target: Option<String>,
    /// Status (`"pass"` or `"fail"`).
    pub status: String,
    /// Optional PNG screenshot captured at this step.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_png: Option<Vec<u8>>,
    /// Console lines associated with this step.
    pub console_lines: Vec<String>,
    /// Optional network summary (e.g. `"GET /app.wasm -> 200"`).
    pub network_note: Option<String>,
}

/// Interactive single-file Trace Viewer Web GUI builder.
#[derive(Debug, Clone, Default)]
pub struct ProbarTraceViewer {
    /// Trace title shown in the viewer header.
    pub title: String,
    /// Ordered trace steps.
    pub steps: Vec<TraceActionStep>,
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

impl ProbarTraceViewer {
    /// Create a new interactive trace viewer session.
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            steps: Vec::new(),
        }
    }

    /// Append a recorded step to the trace timeline.
    pub fn record_step(&mut self, mut step: TraceActionStep) {
        step.index = self.steps.len();
        self.steps.push(step);
    }

    /// Return the total number of recorded steps.
    #[must_use]
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Return true if no steps have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Render a self-contained, offline-ready, XSS-safe interactive Trace Viewer HTML page
    /// with timeline scrubber slider, keyboard navigation, screenshot viewport, and inspector.
    #[must_use]
    pub fn render_trace_viewer_html(&self) -> String {
        let title_esc = escape_html(&self.title);
        let payload_items: Vec<serde_json::Value> = self
            .steps
            .iter()
            .map(|s| {
                let b64 = s.screenshot_png.as_ref().map(|bytes| {
                    format!(
                        "data:image/png;base64,{}",
                        base64::engine::general_purpose::STANDARD.encode(bytes)
                    )
                });
                serde_json::json!({
                    "index": s.index,
                    "timestamp_ms": s.timestamp_ms,
                    "duration_ms": s.duration_ms,
                    "action": s.action,
                    "target": s.target,
                    "status": s.status,
                    "screenshot": b64,
                    "console_lines": s.console_lines,
                    "network_note": s.network_note,
                })
            })
            .collect();
        // Escape `<` as `\u003c` so neither `</script>` nor `<!--<script` can break the script block.
        let data_json = serde_json::to_string(&payload_items)
            .unwrap_or_else(|_| "[]".to_string())
            .replace('<', "\\u003c");
        let max_idx = self.steps.len().saturating_sub(1);

        format!(
            r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{title_esc} — Probar Trace Viewer</title>
<style>
  :root {{ --bg:#0b1120; --panel:#131c2e; --border:#283548; --fg:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --pass:#22c55e; --fail:#ef4444; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:16px; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui,sans-serif; }}
  header {{ display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:12px; }}
  h1 {{ margin:0; font-size:18px; }}
  .scrubber {{ display:flex; align-items:center; gap:10px; background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px 12px; margin-bottom:12px; }}
  .scrubber input[type=range] {{ flex:1; }}
  .grid {{ display:grid; grid-template-columns:300px 1fr; gap:12px; }}
  .panel {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:12px; }}
  .step-btn {{ width:100%; text-align:left; background:#1e293b; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:8px; margin-bottom:6px; cursor:pointer; }}
  .step-btn.active {{ border-color:var(--accent); background:#0c4a6e; }}
  .badge-pass {{ color:var(--pass); font-weight:700; }}
  .badge-fail {{ color:var(--fail); font-weight:700; }}
  #tv-shot {{ max-width:100%; border:1px solid var(--border); border-radius:6px; display:block; margin-bottom:10px; }}
  pre {{ background:#090d16; padding:10px; border-radius:6px; overflow:auto; font-size:12px; }}
</style>
</head>
<body>
<header>
  <h1>{title_esc}</h1>
  <div id="tv-summary">Steps: {count}</div>
</header>
<main>
  <div class="scrubber">
    <button id="tv-prev" type="button">Prev</button>
    <input id="tv-slider" type="range" min="0" max="{max_idx}" value="0" aria-label="Timeline step" />
    <button id="tv-next" type="button">Next</button>
    <span id="tv-counter">0 / {max_idx}</span>
  </div>
  <div class="grid">
    <div class="panel" id="tv-list"></div>
    <div class="panel" id="tv-detail">
      <div id="tv-action-title"></div>
      <img id="tv-shot" alt="Trace step screenshot" style="display:none;" />
      <pre id="tv-inspector"></pre>
    </div>
  </div>
</main>
<script>
const STEPS = {data_json};
let cur = 0;
function selectStep(i) {{
  if (!STEPS.length) return;
  cur = Math.max(0, Math.min(STEPS.length - 1, i));
  document.getElementById('tv-slider').value = String(cur);
  document.getElementById('tv-counter').textContent = (cur + 1) + ' / ' + STEPS.length;
  const s = STEPS[cur];
  document.getElementById('tv-action-title').textContent = '#' + s.index + ' ' + s.action + (s.target ? ' (' + s.target + ')' : '') + ' [' + s.duration_ms + 'ms]';
  const img = document.getElementById('tv-shot');
  if (s.screenshot) {{ img.src = s.screenshot; img.style.display = 'block'; }}
  else {{ img.removeAttribute('src'); img.style.display = 'none'; }}
  document.getElementById('tv-inspector').textContent = JSON.stringify({{
    status: s.status,
    timestamp_ms: s.timestamp_ms,
    duration_ms: s.duration_ms,
    network: s.network_note,
    console: s.console_lines
  }}, null, 2);
  document.querySelectorAll('.step-btn').forEach((b, idx) => b.classList.toggle('active', idx === cur));
}}
const listEl = document.getElementById('tv-list');
STEPS.forEach((s, idx) => {{
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'step-btn';
  b.dataset.stepIndex = String(idx);
  b.textContent = '#' + idx + ' ' + s.action + ' (' + s.duration_ms + 'ms) ' + s.status.toUpperCase();
  b.addEventListener('click', () => selectStep(idx));
  listEl.appendChild(b);
}});
document.getElementById('tv-slider').addEventListener('input', (e) => selectStep(parseInt(e.target.value, 10) || 0));
document.getElementById('tv-prev').addEventListener('click', () => selectStep(cur - 1));
document.getElementById('tv-next').addEventListener('click', () => selectStep(cur + 1));
window.addEventListener('keydown', (e) => {{
  if (e.target && e.target.id === 'tv-slider') return;
  if (e.key === 'ArrowRight') selectStep(cur + 1);
  else if (e.key === 'ArrowLeft') selectStep(cur - 1);
}});
if (STEPS.length) selectStep(0);
</script>
</body>
</html>"#,
            count = self.steps.len()
        )
    }
}

#[cfg(feature = "browser")]
impl ProbarTraceViewer {
    /// Capture a live Chrome screenshot + metadata step directly from a [`Page`] with explicit status.
    /// If capturing the screenshot fails, the step is still recorded with `screenshot_png: None`.
    pub async fn capture_page_step_with_status(
        &mut self,
        page: &Page,
        action: impl Into<String>,
        target: Option<String>,
        status: impl Into<String>,
        timestamp_ms: u64,
        duration_ms: u64,
    ) {
        let shot = page.screenshot().await.ok();
        self.record_step(TraceActionStep {
            index: 0,
            timestamp_ms,
            duration_ms,
            action: action.into(),
            target,
            status: status.into(),
            screenshot_png: shot,
            console_lines: Vec::new(),
            network_note: None,
        });
    }

    /// Capture a live Chrome screenshot + metadata step directly from a [`Page`].
    pub async fn capture_page_step(
        &mut self,
        page: &Page,
        action: impl Into<String>,
        target: Option<String>,
        timestamp_ms: u64,
        duration_ms: u64,
    ) -> ProbarResult<()> {
        let shot = page.screenshot().await?;
        self.record_step(TraceActionStep {
            index: 0,
            timestamp_ms,
            duration_ms,
            action: action.into(),
            target,
            status: "pass".to_string(),
            screenshot_png: Some(shot),
            console_lines: Vec::new(),
            network_note: None,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_viewer_renders_xss_safe_scrubber_html() {
        let mut tv = ProbarTraceViewer::new("<script>alert(1)</script>");
        tv.record_step(TraceActionStep {
            index: 0,
            timestamp_ms: 10,
            duration_ms: 42,
            action: "click".into(),
            target: Some("#submit".into()),
            status: "pass".into(),
            screenshot_png: Some(vec![0x89, b'P', b'N', b'G']),
            console_lines: vec!["</script><img src=x>".into()],
            network_note: Some("GET /app.wasm 200".into()),
        });
        let html = tv.render_trace_viewer_html();
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(html.contains("data:image/png;base64,"));
        assert!(html.contains("\\u003c/script>"));
    }
}
