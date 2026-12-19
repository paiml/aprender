//! Wave 7B: Extended WCAG 2.1/2.2 Live `axe-core` Ruleset (12 additional live DOM rules,
//! bringing Probar's built-in live accessibility engine to 30 rules with zero external JS).

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// A single WCAG 2.1/2.2 rule violation discovered on the live DOM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WcagViolation {
    /// `axe-core` canonical rule ID (e.g. `"html-has-lang"`, `"aria-hidden-focus"`, `"meta-viewport"`).
    pub rule_id: String,
    /// WCAG success criterion tag (e.g. `"wcag2a"`, `"wcag21aa"`, `"best-practice"`).
    pub wcag_tag: String,
    /// Severity (`"critical"`, `"serious"`, `"moderate"`, `"minor"`).
    pub impact: String,
    /// Offending element selector/description.
    pub element: String,
    /// Human-readable explanation.
    pub message: String,
}

/// Complete list of the 12 canonical `axe-core` rule IDs evaluated by [`js_wcag22_rules_audit`].
pub const WCAG22_RULE_IDS: &[&str] = &[
    "html-has-lang",
    "document-title",
    "landmark-one-main",
    "bypass",
    "link-name",
    "meta-viewport",
    "tabindex",
    "aria-valid-attr-value",
    "aria-hidden-focus",
    "frame-title",
    "table-th-headers",
    "autocomplete-valid",
];

/// Build JS that evaluates all 12 WCAG 2.1/2.2 `axe-core` rules against the live DOM.
#[must_use]
pub const fn js_wcag22_rules_audit() -> &'static str {
    r##"(() => {
  const out = [];
  const push = (rule_id, wcag_tag, impact, el, message) => {
    const tag = el && el.tagName ? el.tagName.toLowerCase() : 'document';
    const id = el && el.id ? '#' + el.id : '';
    out.push({ rule_id, wcag_tag, impact, element: tag + id, message });
  };
  const vis = (el) => {
    if (!el) return false;
    if (typeof el.checkVisibility === 'function') {
      return el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true });
    }
    const cs = getComputedStyle(el);
    return cs.display !== 'none' && cs.visibility !== 'hidden';
  };

  // 1. html-has-lang (WCAG 3.1.1)
  const lang = (document.documentElement.getAttribute('lang') || '').trim();
  if (!lang || !/^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,8})*$/.test(lang)) {
    push('html-has-lang', 'wcag2a', 'serious', document.documentElement, '<html> lacks a valid BCP-47 lang attribute');
  }

  // 2. document-title (WCAG 2.4.2)
  if (!(document.title || '').trim()) {
    push('document-title', 'wcag2a', 'serious', document.head || document.documentElement, 'Document must have a non-empty <title>');
  }

  // 3. landmark-one-main (best-practice)
  if (document.querySelectorAll('main, [role="main"]').length === 0) {
    push('landmark-one-main', 'best-practice', 'moderate', document.body, 'Document lacks a <main> or role="main" landmark');
  }

  // 4. bypass (WCAG 2.4.1)
  const hasBypass = Boolean(document.querySelector('a[href^="#"], nav, [role="navigation"], main, [role="main"]'));
  if (!hasBypass) {
    push('bypass', 'wcag2a', 'serious', document.body, 'Page lacks skip link or navigation/main landmarks');
  }

  // 5. link-name (WCAG 4.1.2)
  for (const a of document.querySelectorAll('a[href]')) {
    if (!vis(a)) continue;
    const name = (a.getAttribute('aria-label') || a.getAttribute('title') || a.textContent || '').trim();
    const imgAlt = a.querySelector('img[alt]') ? (a.querySelector('img[alt]').getAttribute('alt') || '').trim() : '';
    if (!name && !imgAlt) {
      push('link-name', 'wcag2a', 'serious', a, 'Visible link has no discernible text or aria-label');
    }
  }

  // 6. meta-viewport (WCAG 1.4.4)
  for (const m of document.querySelectorAll('meta[name="viewport"]')) {
    const c = (m.getAttribute('content') || '').toLowerCase();
    const maxScaleMatch = c.match(/maximum-scale\s*=\s*([0-9]*\.?[0-9]+)/);
    const maxScaleLow = maxScaleMatch ? parseFloat(maxScaleMatch[1]) < 2.0 : false;
    if (/user-scalable\s*=\s*(no|0)\b/.test(c) || maxScaleLow) {
      push('meta-viewport', 'wcag2aa', 'critical', m, 'Viewport meta disables zooming/scaling');
    }
  }

  // 7. tabindex (best-practice)
  for (const el of document.querySelectorAll('[tabindex]')) {
    if (!vis(el)) continue;
    const ti = parseInt(el.getAttribute('tabindex') || '0', 10);
    if (ti > 0) {
      push('tabindex', 'best-practice', 'serious', el, 'Positive tabindex=' + ti + ' disrupts natural focus order');
    }
  }

  // 8. aria-valid-attr-value (WCAG 4.1.2)
  const boolAttrs = ['aria-hidden', 'aria-expanded', 'aria-disabled', 'aria-modal', 'aria-selected'];
  for (const attr of boolAttrs) {
    for (const el of document.querySelectorAll('[' + attr + ']')) {
      const val = (el.getAttribute(attr) || '').trim();
      if (val !== 'true' && val !== 'false') {
        push('aria-valid-attr-value', 'wcag2a', 'critical', el, attr + ' has invalid boolean value "' + val + '"');
      }
    }
  }

  // 9. aria-hidden-focus (WCAG 4.1.2)
  const focusSel = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
  for (const hidden of document.querySelectorAll('[aria-hidden="true"]')) {
    const candidates = [hidden, ...hidden.querySelectorAll(focusSel)];
    for (const f of candidates) {
      if (f.matches(focusSel) && vis(f)) {
        push('aria-hidden-focus', 'wcag2a', 'serious', f, 'Focusable element is inside an aria-hidden="true" ancestor');
      }
    }
  }

  // 10. frame-title (WCAG 4.1.2)
  for (const fr of document.querySelectorAll('iframe')) {
    if (!vis(fr)) continue;
    const t = (fr.getAttribute('title') || fr.getAttribute('aria-label') || '').trim();
    if (!t) {
      push('frame-title', 'wcag2a', 'serious', fr, 'Visible <iframe> lacks a non-empty title or aria-label');
    }
  }

  // 11. table-th-headers (WCAG 1.3.1)
  for (const tbl of document.querySelectorAll('table')) {
    if (!vis(tbl)) continue;
    const role = (tbl.getAttribute('role') || '').toLowerCase();
    if (role === 'presentation' || role === 'none') continue;
    if (tbl.querySelectorAll('td').length > 0 && tbl.querySelectorAll('th').length === 0) {
      push('table-th-headers', 'wcag2a', 'moderate', tbl, 'Data <table> has <td> cells without any <th> header');
    }
  }

  // 12. autocomplete-valid (WCAG 1.3.5)
  const validAc = new Set(['off', 'on', 'name', 'email', 'username', 'new-password', 'current-password', 'one-time-code', 'organization', 'street-address', 'country', 'postal-code', 'tel', 'url', 'bday']);
  for (const inp of document.querySelectorAll('input[autocomplete], select[autocomplete], textarea[autocomplete]')) {
    const tok = (inp.getAttribute('autocomplete') || '').trim().toLowerCase().split(/\s+/).pop() || '';
    if (tok && !validAc.has(tok) && !tok.startsWith('cc-') && !tok.startsWith('billing') && !tok.startsWith('shipping') && !tok.startsWith('section-')) {
      push('autocomplete-valid', 'wcag21aa', 'serious', inp, 'Invalid autocomplete token "' + tok + '"');
    }
  }

  return out;
})()"##
}

#[cfg(feature = "browser")]
mod wcag22_impl {
    use super::*;

    impl Page {
        /// Run the 12-rule WCAG 2.1/2.2 `axe-core` audit against the live DOM.
        pub async fn audit_wcag22_rules(&self) -> ProbarResult<Vec<WcagViolation>> {
            if self.cdp_page().await.is_none() {
                return Err(ProbarError::PageError {
                    message: "No CDP page connected for audit_wcag22_rules".to_string(),
                });
            }
            self.eval_wasm(js_wcag22_rules_audit()).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wcag22_js_builder_covers_all_twelve_rules() {
        let js = js_wcag22_rules_audit();
        for rule in WCAG22_RULE_IDS {
            assert!(js.contains(rule), "missing WCAG rule {rule}");
        }
    }

    #[test]
    fn wcag_violation_roundtrips_json() {
        let v = WcagViolation {
            rule_id: "aria-hidden-focus".into(),
            wcag_tag: "wcag2a".into(),
            impact: "serious".into(),
            element: "button#trap".into(),
            message: "Focusable element inside aria-hidden".into(),
        };
        assert_eq!(
            serde_json::from_str::<WcagViolation>(&serde_json::to_string(&v).unwrap()).unwrap(),
            v
        );
    }
}
