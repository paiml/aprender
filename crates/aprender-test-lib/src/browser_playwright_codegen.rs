//! Wave 8B: Live DOM Event Recorder & Probar Rust Test Codegen (`start_codegen_recorder` /
//! `stop_codegen_recorder` -> runnable `#[tokio::test]` Rust code),
//! closing `CRUX-2674` (`roadmap-codegen`) for [`crate::browser::Page`].

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Locator strategy chosen automatically by the live codegen recorder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodegenLocatorKind {
    /// `data-testid` attribute (`page.get_by_test_id(...)`).
    TestId,
    /// `aria-label` attribute (`page.get_by_label(...)`).
    Label,
    /// CSS selector (`page.locator(...)`).
    Css,
}

/// A single recorded user interaction captured in the browser.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedUserAction {
    /// Action type (`"click"`, `"fill"`, `"press_enter"`).
    pub action: String,
    /// Chosen semantic locator strategy.
    pub locator_kind: CodegenLocatorKind,
    /// Locator value (test-id, label, or CSS selector).
    pub locator_value: String,
    /// Optional typed text value (for `"fill"`).
    pub value: Option<String>,
}

/// Collection of recorded user actions with runnable Probar Rust code generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodegenRecording {
    /// Starting page URL when recording began.
    pub start_url: String,
    /// Ordered recorded interactions.
    pub actions: Vec<RecordedUserAction>,
}

impl CodegenRecording {
    /// Emit a complete, runnable `#[tokio::test]` Probar Rust test function from the recorded actions.
    #[must_use]
    pub fn to_probar_rust_test(&self, test_fn_name: &str) -> String {
        let mut safe_name: String = test_fn_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if safe_name.is_empty()
            || !safe_name
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        {
            safe_name = format!("test_{safe_name}");
        }
        let mut out = format!(
            "#[tokio::test]\nasync fn {safe_name}() {{\n    let browser = Browser::launch(BrowserConfig::default().with_headless(true)).await.unwrap();\n    let mut page = browser.new_page().await.unwrap();\n    page.goto({url:?}).await.unwrap();\n",
            url = self.start_url
        );
        for step in &self.actions {
            let loc = match step.locator_kind {
                CodegenLocatorKind::TestId => {
                    format!("page.get_by_test_id({:?})", step.locator_value)
                }
                CodegenLocatorKind::Label => {
                    format!("page.get_by_label({:?})", step.locator_value)
                }
                CodegenLocatorKind::Css => format!("page.locator({:?})", step.locator_value),
            };
            match step.action.as_str() {
                "click" => out.push_str(&format!("    {loc}.click().await.unwrap();\n")),
                "fill" => {
                    let val = step.value.as_deref().unwrap_or("");
                    out.push_str(&format!("    {loc}.fill({val:?}).await.unwrap();\n"));
                }
                "press_enter" => {
                    out.push_str("    page.press_key(\"Enter\").await.unwrap();\n");
                }
                _ => {}
            }
        }
        out.push_str("}\n");
        out
    }
}

/// Build the JS snippet that installs the live DOM interaction recorder on `window.__probarCodegen`.
#[must_use]
pub const fn js_install_codegen_recorder() -> &'static str {
    r#"(() => {
  const bestLocator = (rawEl) => {
    if (!rawEl || rawEl.nodeType !== 1) return { kind: 'css', val: 'body' };
    const el = rawEl.closest('[data-testid],[aria-label],button,a[href],input,select,textarea,[role="button"]') || rawEl;
    const tid = el.getAttribute('data-testid');
    if (tid) return { kind: 'test_id', val: tid };
    const aria = el.getAttribute('aria-label');
    if (aria) return { kind: 'label', val: aria };
    if (el.id) return { kind: 'css', val: '#' + el.id };
    return { kind: 'css', val: el.tagName.toLowerCase() };
  };
  if (window.__probarCodegen && window.__probarCodegen.teardown) {
    window.__probarCodegen.teardown();
  }
  const actions = [];
  const onClick = (ev) => {
    const loc = bestLocator(ev.target);
    actions.push({ action: 'click', locator_kind: loc.kind, locator_value: loc.val, value: null });
  };
  const onChange = (ev) => {
    const el = ev.target;
    if (!el || (el.tagName !== 'INPUT' && el.tagName !== 'TEXTAREA' && el.tagName !== 'SELECT')) return;
    const t = (el.type || '').toLowerCase();
    if (t === 'checkbox' || t === 'radio' || t === 'file') return;
    const loc = bestLocator(el);
    const val = t === 'password' ? '[REDACTED]' : String(el.value ?? '');
    actions.push({ action: 'fill', locator_kind: loc.kind, locator_value: loc.val, value: val });
  };
  const onKeyDown = (ev) => {
    if (ev.key === 'Enter') {
      const el = ev.target;
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA')) {
        const t = (el.type || '').toLowerCase();
        if (t !== 'checkbox' && t !== 'radio' && t !== 'file') {
          const loc = bestLocator(el);
          const val = t === 'password' ? '[REDACTED]' : String(el.value ?? '');
          const last = actions[actions.length - 1];
          if (!last || last.action !== 'fill' || last.locator_value !== loc.val || last.value !== val) {
            actions.push({ action: 'fill', locator_kind: loc.kind, locator_value: loc.val, value: val });
          }
        }
      }
      const loc = bestLocator(ev.target);
      actions.push({ action: 'press_enter', locator_kind: loc.kind, locator_value: loc.val, value: null });
    }
  };
  document.addEventListener('click', onClick, true);
  document.addEventListener('change', onChange, true);
  document.addEventListener('keydown', onKeyDown, true);
  window.__probarCodegen = {
    start_url: window.location.href,
    actions,
    teardown: () => {
      document.removeEventListener('click', onClick, true);
      document.removeEventListener('change', onChange, true);
      document.removeEventListener('keydown', onKeyDown, true);
    }
  };
  return true;
})()"#
}

#[cfg(feature = "browser")]
mod codegen_impl {
    use super::*;

    impl Page {
        /// Install the live DOM event recorder on this page (captures clicks, fills, and Enter keys
        /// using semantic `data-testid` / `aria-label` / `#id` locators).
        pub async fn start_codegen_recorder(&self) -> ProbarResult<()> {
            if self.cdp_page().await.is_none() {
                return Err(ProbarError::PageError {
                    message: "No CDP page connected for start_codegen_recorder".to_string(),
                });
            }
            let _: bool = self.eval_wasm(js_install_codegen_recorder()).await?;
            Ok(())
        }

        /// Stop the live DOM event recorder and return a [`CodegenRecording`] capable of emitting
        /// runnable Probar Rust test code via [`CodegenRecording::to_probar_rust_test`].
        pub async fn stop_codegen_recorder(&self) -> ProbarResult<CodegenRecording> {
            if self.cdp_page().await.is_none() {
                return Err(ProbarError::PageError {
                    message: "No CDP page connected for stop_codegen_recorder".to_string(),
                });
            }
            let script = r#"(() => {
                const rec = window.__probarCodegen;
                if (!rec) return { start_url: window.location.href, actions: [] };
                if (rec.teardown) rec.teardown();
                const out = { start_url: rec.start_url, actions: rec.actions.slice() };
                delete window.__probarCodegen;
                return out;
            })()"#;
            self.eval_wasm(script).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codegen_emits_valid_probar_rust_test() {
        let rec = CodegenRecording {
            start_url: "http://127.0.0.1:8080/".into(),
            actions: vec![
                RecordedUserAction {
                    action: "fill".into(),
                    locator_kind: CodegenLocatorKind::Label,
                    locator_value: "Email".into(),
                    value: Some("noah@paiml.com".into()),
                },
                RecordedUserAction {
                    action: "click".into(),
                    locator_kind: CodegenLocatorKind::TestId,
                    locator_value: "submit-btn".into(),
                    value: None,
                },
            ],
        };
        let code = rec.to_probar_rust_test("recorded_login_flow");
        assert!(code.contains("async fn recorded_login_flow()"));
        assert!(code.contains(r#"page.get_by_label("Email").fill("noah@paiml.com")"#));
        assert!(code.contains(r#"page.get_by_test_id("submit-btn").click()"#));
    }
}
