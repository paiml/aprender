//! Browser control-coverage runner for `apr test web` (#9887).
//!
//! Opens each configured page in headless Chrome at desktop and phone viewports,
//! discovers interactive controls (buttons, inputs, selects, clickable canvases),
//! registers them in [`UxCoverageTracker`], exercises each control, checks whether
//! the page's observable state changed, and fails naming every unused or inert
//! control (or reporting a zero-control page without counting it as 100%).

use crate::result::{ProbarError, ProbarResult};
use crate::ux_coverage::{ElementId, InteractionType, UxCoverageTracker};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Default desktop viewport (`1280x800`).
pub const DEFAULT_DESKTOP_VIEWPORT: (&str, u32, u32) = ("desktop", 1280, 800);
/// Default phone viewport (`390x844`).
pub const DEFAULT_PHONE_VIEWPORT: (&str, u32, u32) = ("phone", 390, 844);

/// Viewport specification for web control testing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewportSpec {
    /// Human-readable viewport name (e.g. `"desktop"`, `"phone"`).
    pub name: String,
    /// Viewport width in CSS pixels.
    pub width: u32,
    /// Viewport height in CSS pixels.
    pub height: u32,
}

/// One page to open and exercise in the browser.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPageSpec {
    /// URL to open (`http://...`, `https://...`, or `file://...`).
    pub url: String,
    /// Optional human-readable page name (defaults to `url`).
    #[serde(default)]
    pub name: Option<String>,
}

impl WebPageSpec {
    /// Effective display name for reporting.
    #[must_use]
    pub fn display_name(&self) -> &str {
        self.name.as_deref().unwrap_or(&self.url)
    }
}

/// Configuration for `apr test web <config>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebTestConfig {
    /// Pages to open and test. Must be non-empty.
    pub pages: Vec<WebPageSpec>,
    /// Viewports to test each page at. Defaults to desktop (`1280x800`) and phone (`390x844`).
    #[serde(default = "default_viewports")]
    pub viewports: Vec<ViewportSpec>,
    /// Optional explicit Chrome/Chromium executable path.
    #[serde(default)]
    pub executable_path: Option<String>,
}

/// Default desktop + phone viewports.
#[must_use]
pub fn default_viewports() -> Vec<ViewportSpec> {
    vec![
        ViewportSpec {
            name: DEFAULT_DESKTOP_VIEWPORT.0.to_string(),
            width: DEFAULT_DESKTOP_VIEWPORT.1,
            height: DEFAULT_DESKTOP_VIEWPORT.2,
        },
        ViewportSpec {
            name: DEFAULT_PHONE_VIEWPORT.0.to_string(),
            width: DEFAULT_PHONE_VIEWPORT.1,
            height: DEFAULT_PHONE_VIEWPORT.2,
        },
    ]
}

impl WebTestConfig {
    /// Parse a YAML or JSON config string and validate it is non-empty.
    ///
    /// # Errors
    /// Returns [`ProbarError::InvalidState`] if parsing fails or `pages`/`viewports` is empty.
    pub fn parse_str(raw: &str) -> ProbarResult<Self> {
        let cfg: Self = serde_saphyr::from_str_with_options(
            raw,
            serde_saphyr::options! {
                strict_booleans: true,
                merge_keys: serde_saphyr::MergeKeyPolicy::AsOrdinary,
                emit_comments: false,
                reject_non_finite_typeless_float: false
            },
        )
        .map_err(|e| ProbarError::InvalidState {
            message: format!("failed to parse web test config: {e}"),
        })?;
        if cfg.pages.is_empty() {
            return Err(ProbarError::InvalidState {
                message: "web test config lists zero pages".to_string(),
            });
        }
        if cfg.viewports.is_empty() {
            return Err(ProbarError::InvalidState {
                message: "web test config lists zero viewports".to_string(),
            });
        }
        Ok(cfg)
    }

    /// Load and validate a YAML or JSON config file from disk.
    ///
    /// # Errors
    /// Returns [`ProbarError::InvalidState`] on I/O or validation failure.
    pub fn from_file(path: &Path) -> ProbarResult<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| ProbarError::InvalidState {
            message: format!("cannot read web test config {}: {e}", path.display()),
        })?;
        Self::parse_str(&raw)
    }
}

/// Category of interactive DOM control discovered on a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlKind {
    /// `<button>`, `[role="button"]`, or button `<input>`.
    Button,
    /// `<input>` (text, checkbox, radio, range, etc.) or `<textarea>`.
    Input,
    /// `<select>` dropdown.
    Select,
    /// Clickable `<canvas>`.
    Canvas,
}

impl ControlKind {
    /// Element type key used in [`UxCoverageTracker`].
    #[must_use]
    pub const fn tracker_type(self) -> &'static str {
        match self {
            Self::Button => "button",
            Self::Input => "input",
            Self::Select => "select",
            Self::Canvas => "canvas",
        }
    }
}

/// One interactive control discovered on a page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredControl {
    /// Control category.
    pub kind: ControlKind,
    /// Stable identifier (DOM `id`, `name`, text label, or synthetic index).
    pub id: String,
    /// CSS selector targeting this control.
    pub selector: String,
    /// Human-readable label for failure messages.
    pub label: String,
}

/// Outcome of exercising one discovered control.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlOutcome {
    /// Control identifier.
    pub id: String,
    /// Control category.
    pub kind: ControlKind,
    /// Human-readable label.
    pub label: String,
    /// Whether the harness was able to exercise the control.
    pub used: bool,
    /// Whether observable page state (DOM text/HTML, form values, URL, or canvas pixels) changed.
    pub state_changed: bool,
    /// Failure explanation if `!used || !state_changed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Per-(page, viewport) control-coverage report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewportReport {
    /// Page display name.
    pub page: String,
    /// Page URL.
    pub url: String,
    /// Viewport name.
    pub viewport: String,
    /// Viewport width.
    pub width: u32,
    /// Viewport height.
    pub height: u32,
    /// Number of interactive controls discovered.
    pub total_controls: usize,
    /// Number of controls exercised.
    pub exercised_controls: usize,
    /// Number of controls that changed observable page state (recorded in `UxCoverageTracker`).
    pub effective_controls: usize,
    /// Coverage percentage (`0.0..=100.0`). Always `0.0` when `total_controls == 0`.
    pub coverage_pct: f64,
    /// True when the page had zero interactive controls (reported explicitly, never 100%).
    pub no_controls: bool,
    /// Names of controls that were never used or changed nothing.
    pub unused_or_inert: Vec<String>,
    /// Per-control outcomes.
    pub controls: Vec<ControlOutcome>,
    /// True iff `total_controls > 0` and every control was used and changed page state.
    pub passed: bool,
}

/// Aggregate report across all configured pages and viewports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebControlsReport {
    /// Overall pass/fail verdict.
    pub passed: bool,
    /// Individual `(page, viewport)` results.
    pub viewports: Vec<ViewportReport>,
    /// Human-readable failure lines (non-empty whenever `!passed`).
    pub failures: Vec<String>,
}

/// Evaluate discovered controls and their observed outcomes using [`UxCoverageTracker`].
///
/// Enforces all `#9887` invariants:
/// - Every discovered control is registered in `UxCoverageTracker`.
/// - Only controls that were both used and changed page state are recorded as covered.
/// - A page with zero controls has `no_controls = true`, `coverage_pct = 0.0`, and `passed = false`.
/// - Any unused or inert control causes `passed = false` and is named in `unused_or_inert`.
#[must_use]
pub fn evaluate_page_controls(
    page: &WebPageSpec,
    viewport: &ViewportSpec,
    discovered: &[DiscoveredControl],
    outcomes: Vec<ControlOutcome>,
) -> ViewportReport {
    let mut tracker = UxCoverageTracker::new();
    for ctrl in discovered {
        match ctrl.kind {
            ControlKind::Button => tracker.register_button(&ctrl.id),
            ControlKind::Input => tracker.register_input(&ctrl.id),
            ControlKind::Select => tracker.register_clickable("select", &ctrl.id),
            ControlKind::Canvas => tracker.register_clickable("canvas", &ctrl.id),
        }
    }

    let mut unused_or_inert = Vec::new();
    let mut exercised_controls = 0usize;
    let mut effective_controls = 0usize;

    for outcome in &outcomes {
        if outcome.used {
            exercised_controls += 1;
        }
        if outcome.used && outcome.state_changed {
            effective_controls += 1;
            match outcome.kind {
                ControlKind::Button => tracker.click(&outcome.id),
                ControlKind::Input => tracker.input(&outcome.id),
                ControlKind::Select => {
                    tracker.record_interaction(
                        &ElementId::new("select", &outcome.id),
                        InteractionType::Click,
                    );
                }
                ControlKind::Canvas => {
                    tracker.record_interaction(
                        &ElementId::new("canvas", &outcome.id),
                        InteractionType::Click,
                    );
                }
            }
        } else {
            let display = if outcome.label.is_empty() || outcome.label == outcome.id {
                format!("{}:{}", outcome.kind.tracker_type(), outcome.id)
            } else {
                format!(
                    "{}:{} ({})",
                    outcome.kind.tracker_type(),
                    outcome.id,
                    outcome.label
                )
            };
            unused_or_inert.push(display);
        }
    }

    let total_controls = discovered.len();
    let no_controls = total_controls == 0;
    let coverage_pct = if no_controls {
        0.0
    } else {
        tracker.element_coverage() * 100.0
    };
    let passed = !no_controls && unused_or_inert.is_empty() && tracker.is_complete();

    ViewportReport {
        page: page.display_name().to_string(),
        url: page.url.clone(),
        viewport: viewport.name.clone(),
        width: viewport.width,
        height: viewport.height,
        total_controls,
        exercised_controls,
        effective_controls,
        coverage_pct,
        no_controls,
        unused_or_inert,
        controls: outcomes,
        passed,
    }
}

/// Build an aggregate [`WebControlsReport`] from individual viewport reports.
#[must_use]
pub fn aggregate_reports(viewports: Vec<ViewportReport>) -> WebControlsReport {
    let mut failures = Vec::new();
    for vp in &viewports {
        if vp.no_controls {
            failures.push(format!(
                "{} ({} {}x{}): page has no interactive controls (0% — does not count as 100%)",
                vp.page, vp.viewport, vp.width, vp.height
            ));
        } else {
            for ctrl in &vp.controls {
                if !ctrl.used || !ctrl.state_changed {
                    let why = ctrl.reason.as_deref().unwrap_or(if !ctrl.used {
                        "was never used"
                    } else {
                        "changed nothing"
                    });
                    failures.push(format!(
                        "{} ({} {}x{}): control {}:{} ({}) {}",
                        vp.page,
                        vp.viewport,
                        vp.width,
                        vp.height,
                        ctrl.kind.tracker_type(),
                        ctrl.id,
                        ctrl.label,
                        why
                    ));
                }
            }
        }
    }
    let passed = !viewports.is_empty() && failures.is_empty() && viewports.iter().all(|v| v.passed);
    WebControlsReport {
        passed,
        viewports,
        failures,
    }
}

#[cfg(feature = "browser")]
mod browser_runner {
    use super::*;
    use crate::chromium_driver::ChromiumDriver;
    use crate::driver::{DriverConfig, ProbarDriver};

    const DISCOVER_CONTROLS_JS: &str = r#"(() => {
  const controls = [];
  const seen = new Set();
  let idx = 0;
  const isVisible = (el) => {
    const s = window.getComputedStyle(el);
    if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity) === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const labelFor = (el, fallback) => {
    const t = (el.getAttribute('aria-label') || el.innerText || el.value || el.getAttribute('name') || el.id || fallback || '').trim();
    return t.slice(0, 80);
  };
  const add = (el, kind) => {
    if (seen.has(el) || el.disabled || !isVisible(el)) return;
    seen.add(el);
    const seq = idx++;
    el.setAttribute('data-probar-ctl', String(seq));
    const id = (el.id || el.getAttribute('name') || `${kind}_${seq}`).trim();
    controls.push({
      kind,
      id,
      selector: `[data-probar-ctl="${seq}"]`,
      label: labelFor(el, id),
    });
  };
  document.querySelectorAll('button, [role="button"], input[type="button"], input[type="submit"], input[type="reset"]').forEach(el => add(el, 'button'));
  document.querySelectorAll('input:not([type="hidden"]):not([type="button"]):not([type="submit"]):not([type="reset"]), textarea').forEach(el => add(el, 'input'));
  document.querySelectorAll('select').forEach(el => add(el, 'select'));
  document.querySelectorAll('canvas').forEach(el => {
    const s = window.getComputedStyle(el);
    const clickable = el.onclick != null || el.hasAttribute('onclick') || el.hasAttribute('tabindex') || el.getAttribute('role') === 'button' || s.cursor === 'pointer';
    if (clickable) add(el, 'canvas');
  });
  return controls;
})()"#;

    const SNAPSHOT_STATE_JS: &str = r#"(() => {
  const fields = Array.from(document.querySelectorAll('input, textarea, select')).map(el => ({
    id: el.id || el.name || el.tagName,
    value: el.value ?? '',
    checked: Boolean(el.checked),
    selectedIndex: typeof el.selectedIndex === 'number' ? el.selectedIndex : -1,
  }));
  const canvases = Array.from(document.querySelectorAll('canvas')).map(c => {
    try { return c.toDataURL(); } catch (_) { return `${c.width}x${c.height}`; }
  });
  return JSON.stringify({
    href: window.location.href,
    title: document.title,
    text: document.body ? document.body.innerText : '',
    html: document.body ? document.body.innerHTML : '',
    fields,
    canvases,
  });
})()"#;

    fn exercise_control_js(ctrl: &DiscoveredControl) -> String {
        let sel = serde_json::to_string(&ctrl.selector).unwrap_or_else(|_| "\"\"".to_string());
        match ctrl.kind {
            ControlKind::Button => format!(
                r#"(() => {{
  const el = document.querySelector({sel});
  if (!el) return {{ used: false, reason: 'element disappeared' }};
  el.focus();
  el.click();
  return {{ used: true }};
}})()"#
            ),
            ControlKind::Input => format!(
                r#"(() => {{
  const el = document.querySelector({sel});
  if (!el) return {{ used: false, reason: 'element disappeared' }};
  el.focus();
  const t = (el.type || '').toLowerCase();
  if (t === 'checkbox' || t === 'radio') {{
    el.click();
  }} else if (t === 'range' || t === 'number') {{
    const cur = Number(el.value || 0);
    const step = Number(el.step || 1) || 1;
    const max = el.max !== '' ? Number(el.max) : cur + step;
    const next = cur + step <= max ? cur + step : cur - step;
    el.value = String(next);
    el.dispatchEvent(new Event('input', {{ bubbles: true }}));
    el.dispatchEvent(new Event('change', {{ bubbles: true }}));
  }} else {{
    el.value = (el.value || '') + 'x';
    el.dispatchEvent(new Event('input', {{ bubbles: true }}));
    el.dispatchEvent(new Event('change', {{ bubbles: true }}));
  }}
  el.blur();
  return {{ used: true }};
}})()"#
            ),
            ControlKind::Select => format!(
                r#"(() => {{
  const el = document.querySelector({sel});
  if (!el) return {{ used: false, reason: 'element disappeared' }};
  if (el.options.length < 2) return {{ used: false, reason: 'select has fewer than 2 options' }};
  el.focus();
  el.selectedIndex = (el.selectedIndex + 1) % el.options.length;
  el.dispatchEvent(new Event('input', {{ bubbles: true }}));
  el.dispatchEvent(new Event('change', {{ bubbles: true }}));
  el.blur();
  return {{ used: true }};
}})()"#
            ),
            ControlKind::Canvas => format!(
                r#"(() => {{
  const el = document.querySelector({sel});
  if (!el) return {{ used: false, reason: 'element disappeared' }};
  const r = el.getBoundingClientRect();
  const cx = r.left + r.width / 2;
  const cy = r.top + r.height / 2;
  const opts = {{ bubbles: true, cancelable: true, clientX: cx, clientY: cy }};
  el.dispatchEvent(new PointerEvent('pointerdown', opts));
  el.dispatchEvent(new MouseEvent('mousedown', opts));
  el.dispatchEvent(new PointerEvent('pointerup', opts));
  el.dispatchEvent(new MouseEvent('mouseup', opts));
  el.dispatchEvent(new MouseEvent('click', opts));
  return {{ used: true }};
}})()"#
            ),
        }
    }

    /// Run headless Chrome across every page and viewport in `config` (#9887).
    ///
    /// # Errors
    /// Returns a [`ProbarError`] if Chrome cannot be launched or page navigation/JS fails.
    pub async fn run_web_controls(config: &WebTestConfig) -> ProbarResult<WebControlsReport> {
        let mut viewports = Vec::with_capacity(config.pages.len() * config.viewports.len());
        for viewport in &config.viewports {
            let driver_cfg = DriverConfig {
                headless: true,
                viewport_width: viewport.width,
                viewport_height: viewport.height,
                executable_path: config.executable_path.clone(),
                ..DriverConfig::default()
            };
            let mut driver = ChromiumDriver::launch(driver_cfg).await?;
            for page in &config.pages {
                driver.navigate(&page.url).await?;
                let raw_controls = driver.execute_js(DISCOVER_CONTROLS_JS).await?;
                let discovered: Vec<DiscoveredControl> = serde_json::from_value(raw_controls)
                    .map_err(|e| ProbarError::InvalidState {
                        message: format!("failed to decode discovered controls: {e}"),
                    })?;

                let mut outcomes = Vec::with_capacity(discovered.len());
                for ctrl in &discovered {
                    let before = driver.execute_js(SNAPSHOT_STATE_JS).await?;
                    let res = driver.execute_js(&exercise_control_js(ctrl)).await?;
                    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                    let after = driver.execute_js(SNAPSHOT_STATE_JS).await?;
                    let used = res
                        .get("used")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    let state_changed = used && before != after;
                    let reason = if !used {
                        Some(
                            res.get("reason")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("was never used")
                                .to_string(),
                        )
                    } else if !state_changed {
                        Some("changed nothing".to_string())
                    } else {
                        None
                    };
                    outcomes.push(ControlOutcome {
                        id: ctrl.id.clone(),
                        kind: ctrl.kind,
                        label: ctrl.label.clone(),
                        used,
                        state_changed,
                        reason,
                    });
                }
                viewports.push(evaluate_page_controls(
                    page,
                    viewport,
                    &discovered,
                    outcomes,
                ));
            }
            let _ = driver.close().await;
        }
        Ok(aggregate_reports(viewports))
    }
}

#[cfg(feature = "browser")]
pub use browser_runner::run_web_controls;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_to_desktop_and_phone() {
        let cfg = WebTestConfig::parse_str("pages:\n  - url: http://127.0.0.1:8080/\n")
            .expect("valid yaml");
        assert_eq!(cfg.pages.len(), 1);
        assert_eq!(cfg.viewports.len(), 2);
        assert_eq!(cfg.viewports[0].name, "desktop");
        assert_eq!(cfg.viewports[1].name, "phone");
    }

    #[test]
    fn config_rejects_empty_pages() {
        let err = WebTestConfig::parse_str("pages: []\n").expect_err("empty pages refused");
        assert!(err.to_string().contains("zero pages"));
    }

    #[test]
    fn empty_page_is_reported_as_zero_percent_and_fails() {
        let page = WebPageSpec {
            url: "file:///empty.html".to_string(),
            name: Some("empty".to_string()),
        };
        let vp = default_viewports()[0].clone();
        let rep = evaluate_page_controls(&page, &vp, &[], vec![]);
        assert!(rep.no_controls);
        assert_eq!(rep.coverage_pct, 0.0);
        assert!(!rep.passed);

        let agg = aggregate_reports(vec![rep]);
        assert!(!agg.passed);
        assert!(agg.failures[0].contains("no interactive controls"));
        assert!(agg.failures[0].contains("does not count as 100%"));
    }

    #[test]
    fn inert_button_fails_and_names_the_button() {
        let page = WebPageSpec {
            url: "file:///inert.html".to_string(),
            name: Some("inert".to_string()),
        };
        let vp = default_viewports()[0].clone();
        let discovered = vec![DiscoveredControl {
            kind: ControlKind::Button,
            id: "dead-btn".to_string(),
            selector: "[data-probar-ctl=\"0\"]".to_string(),
            label: "Do Nothing".to_string(),
        }];
        let outcomes = vec![ControlOutcome {
            id: "dead-btn".to_string(),
            kind: ControlKind::Button,
            label: "Do Nothing".to_string(),
            used: true,
            state_changed: false,
            reason: Some("changed nothing".to_string()),
        }];
        let rep = evaluate_page_controls(&page, &vp, &discovered, outcomes);
        assert!(!rep.passed);
        assert_eq!(rep.coverage_pct, 0.0);
        assert!(rep.unused_or_inert.iter().any(|s| s.contains("dead-btn")));

        let agg = aggregate_reports(vec![rep]);
        assert!(!agg.passed);
        assert!(agg.failures[0].contains("dead-btn"));
        assert!(agg.failures[0].contains("changed nothing"));
    }

    #[test]
    fn working_controls_pass_at_100_percent() {
        let page = WebPageSpec {
            url: "file:///working.html".to_string(),
            name: Some("working".to_string()),
        };
        let vp = default_viewports()[0].clone();
        let discovered = vec![
            DiscoveredControl {
                kind: ControlKind::Button,
                id: "live-btn".to_string(),
                selector: "[data-probar-ctl=\"0\"]".to_string(),
                label: "Click Me".to_string(),
            },
            DiscoveredControl {
                kind: ControlKind::Input,
                id: "name-in".to_string(),
                selector: "[data-probar-ctl=\"1\"]".to_string(),
                label: "Name".to_string(),
            },
        ];
        let outcomes = discovered
            .iter()
            .map(|c| ControlOutcome {
                id: c.id.clone(),
                kind: c.kind,
                label: c.label.clone(),
                used: true,
                state_changed: true,
                reason: None,
            })
            .collect();
        let rep = evaluate_page_controls(&page, &vp, &discovered, outcomes);
        assert!(rep.passed);
        assert!(!rep.no_controls);
        assert_eq!(rep.coverage_pct, 100.0);
        assert!(rep.unused_or_inert.is_empty());

        let agg = aggregate_reports(vec![rep]);
        assert!(agg.passed);
        assert!(agg.failures.is_empty());
    }

    #[cfg(feature = "browser")]
    #[tokio::test]
    async fn browser_inert_working_and_empty_pages_end_to_end() {
        // Real headless Chrome end-to-end test for all three Done-When criteria of #9887.
        let dir = tempfile::tempdir().expect("tempdir");
        let inert_path = dir.path().join("inert.html");
        let working_path = dir.path().join("working.html");
        let empty_path = dir.path().join("empty.html");

        std::fs::write(
            &inert_path,
            "<!doctype html><html><body><button id=\"dead-btn\">Do Nothing</button></body></html>",
        )
        .expect("write inert");
        std::fs::write(
            &working_path,
            "<!doctype html><html><body><button id=\"live-btn\" onclick=\"document.getElementById('out').textContent='clicked'\">Click Me</button><div id=\"out\"></div></body></html>",
        )
        .expect("write working");
        std::fs::write(
            &empty_path,
            "<!doctype html><html><body><h1>Static</h1><p>No controls here</p></body></html>",
        )
        .expect("write empty");

        let file_url = |p: &Path| format!("file://{}", p.display());

        // 1. Page with one button that does nothing -> fails and names the button.
        let cfg_inert = WebTestConfig {
            pages: vec![WebPageSpec {
                url: file_url(&inert_path),
                name: Some("inert".to_string()),
            }],
            viewports: default_viewports(),
            executable_path: None,
        };
        let rep_inert = run_web_controls(&cfg_inert)
            .await
            .expect("chrome runs inert page");
        assert!(!rep_inert.passed, "inert button must fail");
        assert_eq!(rep_inert.viewports.len(), 2, "desktop + phone viewports");
        assert!(
            rep_inert.failures.iter().any(|f| f.contains("dead-btn")),
            "failure must name dead-btn: {:?}",
            rep_inert.failures
        );

        // 2. Same page with the button working -> passes on desktop and phone.
        let cfg_working = WebTestConfig {
            pages: vec![WebPageSpec {
                url: file_url(&working_path),
                name: Some("working".to_string()),
            }],
            viewports: default_viewports(),
            executable_path: None,
        };
        let rep_working = run_web_controls(&cfg_working)
            .await
            .expect("chrome runs working page");
        assert!(
            rep_working.passed,
            "working button must pass: {:?}",
            rep_working.failures
        );
        assert!(rep_working
            .viewports
            .iter()
            .all(|v| v.coverage_pct == 100.0));

        // 3. Page without any control -> reported as such, 0%, fails (does not count as 100%).
        let cfg_empty = WebTestConfig {
            pages: vec![WebPageSpec {
                url: file_url(&empty_path),
                name: Some("empty".to_string()),
            }],
            viewports: default_viewports(),
            executable_path: None,
        };
        let rep_empty = run_web_controls(&cfg_empty)
            .await
            .expect("chrome runs empty page");
        assert!(!rep_empty.passed, "zero-control page must not pass");
        assert!(rep_empty
            .viewports
            .iter()
            .all(|v| v.no_controls && v.coverage_pct == 0.0));
    }
}
