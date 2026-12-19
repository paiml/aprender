//! Wave 29 (Fable52 Wave 30 hardened): Live DOM Security, Safe-Link Hygiene,
//! Iframe Sandbox & Frozen-Global Integrity Auditor (`audit_link_href_safety`,
//! `assert_safe_links`, `audit_iframe_sandboxes`, `verify_frozen_global`,
//! `is_dangerous_href`, `is_sandbox_escape_risk`) — Playwright + OWASP DOM XSS
//! & WebMCP Surface Integrity parity.

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Live link hygiene & XSS href scheme audit result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkSafetyReport {
    /// Total `<a href>`, `<area href>`, SVG `xlink:href`, `<form action>`, and `<button formaction>` inspected.
    pub total_links: usize,
    /// Dangerous executable URI values (`javascript:`, `vbscript:`, active `data:` MIME types).
    pub dangerous_hrefs: Vec<String>,
    /// Links with `target="_blank"` lacking both `noopener` and `noreferrer` in `rel`.
    pub tabnabbing_risks: usize,
}

/// Security inspection entry for a single `<iframe>` element in the live DOM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IframeSandboxEntry {
    /// `src` attribute (empty if `srcdoc`-only).
    pub src: String,
    /// Whether the `sandbox` attribute is present.
    pub has_sandbox: bool,
    /// Parsed `sandbox` attribute tokens (lowercased).
    pub sandbox_tokens: Vec<String>,
    /// `true` when `sandbox` is missing OR combines `allow-scripts` with `allow-same-origin`.
    pub escape_risk: bool,
}

/// Integrity audit of a frozen `window.<global>` surface (e.g. WebMCP / plugin API bridge).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenGlobalReport {
    /// Whether `window[name]` is an own property that is an object or function.
    pub exists: bool,
    /// Whether `Object.isFrozen(window[name])` is `true`.
    pub is_frozen: bool,
    /// Whether the own property descriptor is non-writable (or getter-only with no setter).
    pub non_writable: bool,
    /// Whether the own property descriptor has `configurable === false`.
    pub non_configurable: bool,
    /// Sorted own enumerable property keys of the global object.
    pub keys: Vec<String>,
}

/// Dangerous executable URI prefixes checked after stripping ASCII whitespace and control characters.
const DANGEROUS_URI_PREFIXES: &[&str] = &[
    "javascript:",
    "vbscript:",
    "data:text/html",
    "data:image/svg+xml",
    "data:application/xhtml+xml",
    "data:text/xml",
    "data:application/xml",
    "data:text/javascript",
    "data:application/javascript",
];

/// Return `true` when an `href` uses a dangerous executable URI scheme (`javascript:`,
/// `vbscript:`, or executable `data:` MIME types) after stripping ASCII whitespace and control chars.
#[must_use]
pub fn is_dangerous_href(href: &str) -> bool {
    let cleaned: String = href
        .chars()
        .filter(|c| !c.is_ascii_control() && !c.is_ascii_whitespace())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    DANGEROUS_URI_PREFIXES
        .iter()
        .any(|prefix| cleaned.starts_with(prefix))
}

/// Return `true` when an iframe sandbox configuration allows sandbox escape
/// (either `has_sandbox == false`, or both `allow-scripts` and `allow-same-origin` are granted).
#[must_use]
pub fn is_sandbox_escape_risk(has_sandbox: bool, sandbox_tokens: &[String]) -> bool {
    if !has_sandbox {
        return true;
    }
    let has_scripts = sandbox_tokens
        .iter()
        .any(|t| t.eq_ignore_ascii_case("allow-scripts"));
    let has_same_origin = sandbox_tokens
        .iter()
        .any(|t| t.eq_ignore_ascii_case("allow-same-origin"));
    has_scripts && has_same_origin
}

#[cfg(feature = "browser")]
mod security_audit_impl {
    use super::*;

    #[derive(Deserialize)]
    struct RawLinkSafety {
        total_links: usize,
        hrefs: Vec<String>,
        tabnabbing_risks: usize,
    }

    #[derive(Deserialize)]
    struct RawIframeSandbox {
        src: String,
        has_sandbox: bool,
        sandbox_tokens: Vec<String>,
    }

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Audit links, SVG `xlink:href`, `<form action>`, and `<button formaction>` for
        /// dangerous executable URI schemes and `target="_blank"` tabnabbing risks.
        pub async fn audit_link_href_safety(&self) -> ProbarResult<LinkSafetyReport> {
            let raw: String = self
                .eval_wasm(
                    r#"(() => {
  const els = Array.from(document.querySelectorAll("a[href], area[href], a[xlink\\:href], form[action], button[formaction]"));
  const hrefs = [];
  let tabnab = 0;
  for (const el of els) {
    const uri = el.getAttribute("href")
      || el.getAttributeNS("http://www.w3.org/1999/xlink", "href")
      || el.getAttribute("action")
      || el.getAttribute("formaction")
      || "";
    hrefs.push(String(uri));
    if ((el.getAttribute("target") || "").toLowerCase() === "_blank") {
      const rel = (el.getAttribute("rel") || "").toLowerCase().split(/\s+/);
      if (!rel.includes("noopener") && !rel.includes("noreferrer")) tabnab += 1;
    }
  }
  return JSON.stringify({ total_links: els.length, hrefs, tabnabbing_risks: tabnab });
})()"#,
                )
                .await?;
            let parsed: RawLinkSafety = serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("audit_link_href_safety parse: {e}")))?;
            let dangerous_hrefs = parsed
                .hrefs
                .into_iter()
                .filter(|h| is_dangerous_href(h))
                .collect();
            Ok(LinkSafetyReport {
                total_links: parsed.total_links,
                dangerous_hrefs,
                tabnabbing_risks: parsed.tabnabbing_risks,
            })
        }

        /// Assert that zero links or form actions use dangerous executable URI schemes.
        pub async fn assert_safe_links(&self) -> ProbarResult<LinkSafetyReport> {
            let report = self.audit_link_href_safety().await?;
            if !report.dangerous_hrefs.is_empty() {
                return Err(page_err(format!(
                    "assert_safe_links: found {} dangerous href(s): {:?}",
                    report.dangerous_hrefs.len(),
                    report.dangerous_hrefs
                )));
            }
            Ok(report)
        }

        /// Inspect all `<iframe>` elements in the live DOM for sandbox attributes and escape risks.
        pub async fn audit_iframe_sandboxes(&self) -> ProbarResult<Vec<IframeSandboxEntry>> {
            let raw: String = self
                .eval_wasm(
                    r#"(() => {
  const frames = Array.from(document.querySelectorAll("iframe"));
  return JSON.stringify(frames.map((f) => {
    const hasSandbox = f.hasAttribute("sandbox");
    const tokens = hasSandbox
      ? (f.getAttribute("sandbox") || "").trim().split(/\s+/).filter(Boolean).map((s) => s.toLowerCase())
      : [];
    return {
      src: String(f.getAttribute("src") || ""),
      has_sandbox: hasSandbox,
      sandbox_tokens: tokens
    };
  }));
})()"#,
                )
                .await?;
            let items: Vec<RawIframeSandbox> = serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("audit_iframe_sandboxes parse: {e}")))?;
            Ok(items
                .into_iter()
                .map(|item| {
                    let escape_risk =
                        is_sandbox_escape_risk(item.has_sandbox, &item.sandbox_tokens);
                    IframeSandboxEntry {
                        src: item.src,
                        has_sandbox: item.has_sandbox,
                        sandbox_tokens: item.sandbox_tokens,
                        escape_risk,
                    }
                })
                .collect())
        }

        /// Verify that `window[global_name]` is an own property that is frozen, non-writable
        /// (or getter-only), and non-configurable.
        pub async fn verify_frozen_global(
            &self,
            global_name: &str,
        ) -> ProbarResult<FrozenGlobalReport> {
            let name_json = serde_json::to_string(global_name)
                .map_err(|e| page_err(format!("verify_frozen_global encode: {e}")))?;
            let js = format!(
                r#"(() => {{
  const name = {name_json};
  const desc = Object.getOwnPropertyDescriptor(window, name);
  const val = desc ? window[name] : undefined;
  const exists = Boolean(desc) && val !== null && (typeof val === "object" || typeof val === "function");
  const nonWritable = Boolean(desc) && (desc.writable === false || (typeof desc.get === "function" && desc.set === undefined));
  const keys = exists ? Object.keys(val).sort() : [];
  return JSON.stringify({{
    exists,
    is_frozen: exists ? Object.isFrozen(val) : false,
    non_writable: nonWritable,
    non_configurable: Boolean(desc) && desc.configurable === false,
    keys
  }});
}})()"#
            );
            let raw: String = self.eval_wasm(&js).await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("verify_frozen_global parse: {e}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_dangerous_href_catches_xss_schemes() {
        assert!(is_dangerous_href("javascript:alert(1)"));
        assert!(is_dangerous_href("  JaVa\tScRiPt:void(0)"));
        assert!(is_dangerous_href("vbscript:msgbox(1)"));
        assert!(is_dangerous_href(
            "data:text/html,<script>alert(1)</script>"
        ));
        assert!(is_dangerous_href(
            "data:image/svg+xml,<svg onload=alert(1)>"
        ));
        assert!(is_dangerous_href("data:application/xhtml+xml,<html/>"));
        assert!(is_dangerous_href("data:text/javascript,alert(1)"));
        assert!(!is_dangerous_href("https://example.org/docs"));
        assert!(!is_dangerous_href("#course/paiml-sandbox"));
        assert!(!is_dangerous_href("mailto:info@example.org"));
    }

    #[test]
    fn test_is_sandbox_escape_risk_checks_combo() {
        assert!(is_sandbox_escape_risk(false, &[]));
        assert!(!is_sandbox_escape_risk(
            true,
            &["allow-scripts".to_string()]
        ));
        assert!(!is_sandbox_escape_risk(
            true,
            &["allow-same-origin".to_string()]
        ));
        assert!(is_sandbox_escape_risk(
            true,
            &["allow-scripts".to_string(), "allow-same-origin".to_string()]
        ));
    }
}
