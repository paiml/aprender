//! Wave 26 (Fable52 Wave 30 hardened): Playwright Web-First Auto-Retrying DOM Assertions
//! (`expect_element_count`, `expect_element_attribute`, `expect_element_class`,
//! `expect_element_enabled`, `expect_element_checked`, `expect_element_value`) —
//! Playwright `toHaveCount`, `toHaveAttribute`, `toHaveClass`, `toBeEnabled`/`toBeDisabled`,
//! `toBeChecked`, and `toHaveValue` parity.

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Minimum allowed assertion poll timeout in milliseconds.
const MIN_ASSERTION_TIMEOUT_MS: u64 = 50;
/// Maximum allowed assertion poll timeout in milliseconds.
const MAX_ASSERTION_TIMEOUT_MS: u64 = 60_000;
/// Poll interval between auto-retry attempts in milliseconds.
#[cfg(feature = "browser")]
const ASSERTION_POLL_INTERVAL_MS: u64 = 25;

/// HTML ASCII whitespace characters per DOMTokenList specification.
fn is_html_ascii_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0c')
}

/// Clamp an assertion timeout to `[50, 60_000]` ms so callers cannot stall indefinitely
/// or trigger instant false failures with `0`.
#[must_use]
pub fn clamp_assertion_timeout_ms(timeout_ms: u64) -> u64 {
    timeout_ms.clamp(MIN_ASSERTION_TIMEOUT_MS, MAX_ASSERTION_TIMEOUT_MS)
}

/// Check whether an HTML `class` attribute string contains `expected_class` as a whole
/// HTML ASCII whitespace-delimited token.
#[must_use]
pub fn class_list_contains(class_attr: &str, expected_class: &str) -> bool {
    if expected_class.is_empty() || expected_class.chars().any(is_html_ascii_whitespace) {
        return false;
    }
    class_attr
        .split(is_html_ascii_whitespace)
        .any(|token| token == expected_class)
}

#[cfg(feature = "browser")]
mod assertions_impl {
    use super::*;
    use serde::Deserialize;
    use std::time::{Duration, Instant};

    #[derive(Deserialize)]
    struct RawAttrProbe {
        found: bool,
        value: Option<String>,
    }

    #[derive(Deserialize)]
    struct RawStringProbe {
        found: bool,
        value: String,
    }

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    fn encode_js_str(label: &str, value: &str) -> ProbarResult<String> {
        serde_json::to_string(value).map_err(|e| page_err(format!("{label} encode: {e}")))
    }

    fn is_fatal_eval_error(err: &ProbarError) -> bool {
        let msg = err.to_string();
        msg.contains("SyntaxError") || msg.contains("Failed to execute 'querySelector")
    }

    /// Poll an async probe with hard deadline enforcement (`timeout_at`) until it returns
    /// `Ok((Some(v), _))` or `timeout_ms` elapses. Fails fast on fatal selector syntax errors.
    async fn poll_until<T, F, Fut>(label: &str, timeout_ms: u64, mut probe: F) -> ProbarResult<T>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = ProbarResult<(Option<T>, String)>>,
    {
        let clamped = clamp_assertion_timeout_ms(timeout_ms);
        let deadline = Instant::now() + Duration::from_millis(clamped);
        let tokio_deadline = tokio::time::Instant::from_std(deadline);
        loop {
            let last_observed = match tokio::time::timeout_at(tokio_deadline, probe()).await {
                Ok(Ok((Some(val), _))) => return Ok(val),
                Ok(Ok((None, obs))) => obs,
                Ok(Err(e)) => {
                    if is_fatal_eval_error(&e) {
                        return Err(e);
                    }
                    format!("eval error: {e}")
                }
                Err(_) => {
                    return Err(page_err(format!(
                        "{label}: timed out after {clamped}ms while awaiting probe"
                    )));
                }
            };
            let now = Instant::now();
            if now >= deadline {
                return Err(page_err(format!(
                    "{label}: timed out after {clamped}ms (last observed: {last_observed})"
                )));
            }
            let remaining = deadline.saturating_duration_since(now);
            let sleep_dur = remaining.min(Duration::from_millis(ASSERTION_POLL_INTERVAL_MS));
            tokio::time::sleep(sleep_dur).await;
        }
    }

    impl Page {
        /// Auto-retry until `document.querySelectorAll(selector).length == expected`.
        pub async fn expect_element_count(
            &self,
            selector: &str,
            expected: usize,
            timeout_ms: u64,
        ) -> ProbarResult<usize> {
            let sel_json = encode_js_str("expect_element_count", selector)?;
            let js = format!("(() => document.querySelectorAll({sel_json}).length)()");
            let label = format!("expect_element_count({selector:?} == {expected})");
            poll_until(&label, timeout_ms, || async {
                let count: usize = self.eval_wasm(&js).await?;
                if count == expected {
                    Ok((Some(count), count.to_string()))
                } else {
                    Ok((None, format!("count={count}")))
                }
            })
            .await
        }

        /// Auto-retry until `el.getAttribute(attr) === expected`.
        pub async fn expect_element_attribute(
            &self,
            selector: &str,
            attr: &str,
            expected: &str,
            timeout_ms: u64,
        ) -> ProbarResult<String> {
            let sel_json = encode_js_str("expect_element_attribute selector", selector)?;
            let attr_json = encode_js_str("expect_element_attribute attr", attr)?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return JSON.stringify({{ found: false, value: null }});
  return JSON.stringify({{ found: true, value: el.getAttribute({attr_json}) }});
}})()"#
            );
            let label = format!("expect_element_attribute({selector:?}, {attr:?} == {expected:?})");
            poll_until(&label, timeout_ms, || async {
                let raw: String = self.eval_wasm(&js).await?;
                let parsed: RawAttrProbe = serde_json::from_str(&raw)
                    .map_err(|e| page_err(format!("expect_element_attribute parse: {e}")))?;
                if !parsed.found {
                    return Ok((None, "element not found".to_string()));
                }
                match parsed.value {
                    Some(val) if val == expected => Ok((Some(val.clone()), val)),
                    Some(val) => Ok((None, format!("attr={val:?}"))),
                    None => Ok((None, "attr=null".to_string())),
                }
            })
            .await
        }

        /// Auto-retry until `selector` has CSS class `class_name`, returning its full `className`.
        pub async fn expect_element_class(
            &self,
            selector: &str,
            class_name: &str,
            timeout_ms: u64,
        ) -> ProbarResult<String> {
            if class_name.is_empty() || class_name.chars().any(is_html_ascii_whitespace) {
                return Err(page_err(format!(
                    "expect_element_class: invalid class token {class_name:?}"
                )));
            }
            let sel_json = encode_js_str("expect_element_class selector", selector)?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return JSON.stringify({{ found: false, value: "" }});
  const cls = typeof el.className === "string" ? el.className : (el.getAttribute("class") || "");
  return JSON.stringify({{ found: true, value: cls }});
}})()"#
            );
            let label = format!("expect_element_class({selector:?} contains {class_name:?})");
            poll_until(&label, timeout_ms, || async {
                let raw: String = self.eval_wasm(&js).await?;
                let parsed: RawStringProbe = serde_json::from_str(&raw)
                    .map_err(|e| page_err(format!("expect_element_class parse: {e}")))?;
                if !parsed.found {
                    return Ok((None, "element not found".to_string()));
                }
                if class_list_contains(&parsed.value, class_name) {
                    Ok((Some(parsed.value.clone()), parsed.value))
                } else {
                    Ok((None, format!("class={:?}", parsed.value)))
                }
            })
            .await
        }

        /// Auto-retry until `selector` matches `expected_enabled` (`true` = enabled, `false` = disabled).
        /// Uses native CSS `:disabled` (spec-accurate for `<fieldset>`/`<optgroup>`) plus `aria-disabled="true"`.
        pub async fn expect_element_enabled(
            &self,
            selector: &str,
            expected_enabled: bool,
            timeout_ms: u64,
        ) -> ProbarResult<bool> {
            let sel_json = encode_js_str("expect_element_enabled selector", selector)?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return -1;
  const nativeDis = typeof el.matches === "function" ? el.matches(":disabled") : Boolean(el.disabled);
  const ariaDis = Boolean(el.closest && el.closest('[aria-disabled="true"]'));
  return (nativeDis || ariaDis) ? 0 : 1;
}})()"#
            );
            let label = format!("expect_element_enabled({selector:?} == {expected_enabled})");
            poll_until(&label, timeout_ms, || async {
                let state: i64 = self.eval_wasm(&js).await?;
                if state < 0 {
                    return Ok((None, "element not found".to_string()));
                }
                let is_enabled = state == 1;
                if is_enabled == expected_enabled {
                    Ok((Some(is_enabled), format!("enabled={is_enabled}")))
                } else {
                    Ok((None, format!("enabled={is_enabled}")))
                }
            })
            .await
        }

        /// Auto-retry until checkbox/radio/switch `selector` matches `expected_checked`.
        pub async fn expect_element_checked(
            &self,
            selector: &str,
            expected_checked: bool,
            timeout_ms: u64,
        ) -> ProbarResult<bool> {
            let sel_json = encode_js_str("expect_element_checked selector", selector)?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return -1;
  const checked = Boolean(el.checked) || el.getAttribute("aria-checked") === "true";
  return checked ? 1 : 0;
}})()"#
            );
            let label = format!("expect_element_checked({selector:?} == {expected_checked})");
            poll_until(&label, timeout_ms, || async {
                let state: i64 = self.eval_wasm(&js).await?;
                if state < 0 {
                    return Ok((None, "element not found".to_string()));
                }
                let is_checked = state == 1;
                if is_checked == expected_checked {
                    Ok((Some(is_checked), format!("checked={is_checked}")))
                } else {
                    Ok((None, format!("checked={is_checked}")))
                }
            })
            .await
        }

        /// Auto-retry until input/select/textarea `selector` has `.value === expected_value`.
        pub async fn expect_element_value(
            &self,
            selector: &str,
            expected_value: &str,
            timeout_ms: u64,
        ) -> ProbarResult<String> {
            let sel_json = encode_js_str("expect_element_value selector", selector)?;
            let js = format!(
                r#"(() => {{
  const el = document.querySelector({sel_json});
  if (!el) return JSON.stringify({{ found: false, value: "" }});
  return JSON.stringify({{ found: true, value: String(el.value ?? "") }});
}})()"#
            );
            let label = format!("expect_element_value({selector:?} == {expected_value:?})");
            poll_until(&label, timeout_ms, || async {
                let raw: String = self.eval_wasm(&js).await?;
                let parsed: RawStringProbe = serde_json::from_str(&raw)
                    .map_err(|e| page_err(format!("expect_element_value parse: {e}")))?;
                if !parsed.found {
                    return Ok((None, "element not found".to_string()));
                }
                if parsed.value == expected_value {
                    Ok((Some(parsed.value.clone()), parsed.value))
                } else {
                    Ok((None, format!("value={:?}", parsed.value)))
                }
            })
            .await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clamp_assertion_timeout_ms_bounds() {
        assert_eq!(clamp_assertion_timeout_ms(0), 50);
        assert_eq!(clamp_assertion_timeout_ms(10), 50);
        assert_eq!(clamp_assertion_timeout_ms(1500), 1500);
        assert_eq!(clamp_assertion_timeout_ms(999_999), 60_000);
    }

    #[test]
    fn test_class_list_contains_exact_ascii_tokens() {
        assert!(class_list_contains("btn btn-primary active", "active"));
        assert!(class_list_contains("  pill\tselected\n", "selected"));
        assert!(!class_list_contains("btn-primary", "btn"));
        assert!(!class_list_contains("active", ""));
        assert!(!class_list_contains("a b", "a b"));
        assert!(!class_list_contains("a\u{00a0}b", "a"));
    }
}
