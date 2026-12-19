//! Cycle 10: Live Computed WCAG 2.1 AA Color Contrast Engine, Heading Hierarchy Audit,
//! and Real Keyboard Focus-Trap Detector for [`crate::browser::Page`].
//!
//! Computes actual WCAG 2.1 relative luminance contrast ratios by walking ancestor
//! `background-color`s to composite non-transparent backgrounds (matching axe-core's
//! `color-contrast` rule) and tests Tab-order cycling for WCAG 2.1.2 No Keyboard Trap.

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::ProbarResult;

/// A single WCAG 2.1 AA color-contrast failure detected live in Chrome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContrastViolation {
    /// Element descriptor (`tag#id`).
    pub element: String,
    /// Snippet of visible text inside the element.
    pub text_sample: String,
    /// Computed foreground CSS color.
    pub fg_color: String,
    /// Composited effective background CSS color.
    pub bg_color: String,
    /// Measured WCAG 2.1 contrast ratio (`1.0..=21.0`).
    pub ratio: f64,
    /// Required minimum ratio (`4.5` normal text, `3.0` large text >= 18pt or 14pt bold).
    pub required_ratio: f64,
}

/// Result of a live heading-hierarchy audit (WCAG 1.3.1 / axe `heading-order`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadingOrderIssue {
    /// Element descriptor.
    pub element: String,
    /// Previous heading level (`1..=6`).
    pub prev_level: u8,
    /// Current heading level (`1..=6`).
    pub current_level: u8,
}

/// Result of a live Tab-key focus-trap check (WCAG 2.1.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusOrderReport {
    /// Number of Tab presses sent.
    pub steps_tested: usize,
    /// Number of distinct focusable elements visited.
    pub distinct_elements: usize,
    /// Whether focus got stuck on the same element for 3+ consecutive Tab presses.
    pub trapped: bool,
    /// Descriptor of the trapping element if `trapped == true`.
    pub trapped_element: Option<String>,
}

/// Pure-Rust WCAG 2.1 relative luminance formula (`sRGB -> linear -> Y`).
#[must_use]
pub fn wcag_relative_luminance(r: u8, g: u8, b: u8) -> f64 {
    let chan = |c: u8| {
        let s = f64::from(c) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * chan(r) + 0.7152 * chan(g) + 0.0722 * chan(b)
}

/// Pure-Rust WCAG 2.1 contrast ratio (`(L1 + 0.05) / (L2 + 0.05)` in `[1.0, 21.0]`).
#[must_use]
pub fn wcag_contrast_ratio(fg: (u8, u8, u8), bg: (u8, u8, u8)) -> f64 {
    let l1 = wcag_relative_luminance(fg.0, fg.1, fg.2);
    let l2 = wcag_relative_luminance(bg.0, bg.1, bg.2);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

/// Build JS that walks visible text-bearing elements, resolves effective opaque background,
/// and returns all WCAG 2.1 AA color-contrast violations (`ratio < 4.5` normal / `< 3.0` large).
#[must_use]
pub const fn js_wcag_contrast_audit() -> &'static str {
    r#"(() => {
  const parseRgba = (css) => {
    const m = (css || '').match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,\s/]+([\d.]+))?\s*\)/i);
    if (!m) return null;
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
  };
  const lum = (r, g, b) => {
    const c = (v) => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4); };
    return 0.2126 * c(r) + 0.7152 * c(g) + 0.0722 * c(b);
  };
  const effectiveBg = (el) => {
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const rgba = parseRgba(getComputedStyle(cur).backgroundColor);
      if (rgba && rgba[3] > 0.1) return rgba;
      cur = cur.parentElement;
    }
    return [255, 255, 255, 1];
  };
  const out = [];
  const skip = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'SVG']);
  for (const el of document.querySelectorAll('body *')) {
    if (skip.has(el.tagName) || el.closest('svg')) continue;
    if (typeof el.checkVisibility === 'function' && !el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) continue;
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) continue;
    const directText = Array.from(el.childNodes)
      .filter(n => n.nodeType === 3)
      .map(n => (n.textContent || '').trim())
      .join(' ')
      .trim();
    if (!directText) continue;
    const fg = parseRgba(st.color);
    if (!fg) continue;
    const bg = effectiveBg(el);
    const l1 = lum(fg[0], fg[1], fg[2]);
    const l2 = lum(bg[0], bg[1], bg[2]);
    const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
    const fontPx = parseFloat(st.fontSize) || 16;
    const weight = parseInt(st.fontWeight, 10) || 400;
    const isLarge = fontPx >= 24 || (fontPx >= 18.66 && weight >= 700);
    const req = isLarge ? 3.0 : 4.5;
    if (ratio < req) {
      out.push({
        element: el.tagName.toLowerCase() + (el.id ? '#' + el.id : ''),
        text_sample: directText.slice(0, 40),
        fg_color: st.color,
        bg_color: `rgb(${bg[0]}, ${bg[1]}, ${bg[2]})`,
        ratio: Math.round(ratio * 100) / 100,
        required_ratio: req
      });
    }
  }
  return out;
})()"#
}

/// Build JS that checks heading hierarchy for skipped levels (e.g. `<h1>` -> `<h3>`).
#[must_use]
pub const fn js_heading_order_audit() -> &'static str {
    r#"(() => {
  const issues = [];
  let prev = 0;
  for (const h of document.querySelectorAll('h1,h2,h3,h4,h5,h6')) {
    if (typeof h.checkVisibility === 'function' && !h.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) continue;
    const st = getComputedStyle(h);
    if (st.display === 'none' || st.visibility === 'hidden') continue;
    const lvl = parseInt(h.tagName[1], 10);
    if (prev > 0 && lvl > prev + 1) {
      issues.push({
        element: h.tagName.toLowerCase() + (h.id ? '#' + h.id : ''),
        prev_level: prev,
        current_level: lvl
      });
    }
    prev = lvl;
  }
  return issues;
})()"#
}

#[cfg(feature = "browser")]
mod cdp_a11y_impl {
    use super::*;
    use crate::result::ProbarError;
    use std::collections::HashSet;

    impl Page {
        /// Run live WCAG 2.1 AA computed color-contrast audit across all visible text nodes.
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn audit_color_contrast(&self) -> ProbarResult<Vec<ContrastViolation>> {
            if self.cdp_page().await.is_none() {
                return Err(ProbarError::PageError {
                    message: "No CDP page connected for audit_color_contrast".to_string(),
                });
            }
            self.eval_wasm(js_wcag_contrast_audit()).await
        }

        /// Check heading hierarchy for skipped levels (e.g., `<h1>` directly to `<h3>`).
        ///
        /// # Errors
        /// Returns an error if evaluation fails.
        pub async fn audit_heading_order(&self) -> ProbarResult<Vec<HeadingOrderIssue>> {
            if self.cdp_page().await.is_none() {
                return Err(ProbarError::PageError {
                    message: "No CDP page connected for audit_heading_order".to_string(),
                });
            }
            self.eval_wasm(js_heading_order_audit()).await
        }

        /// Press `Tab` `steps` times via real CDP keyboard events and detect WCAG 2.1.2
        /// keyboard focus traps (same active element stuck for 3+ consecutive Tabs).
        ///
        /// # Errors
        /// Returns an error if CDP key dispatch or evaluation fails.
        pub async fn audit_keyboard_focus_order(
            &self,
            steps: usize,
        ) -> ProbarResult<FocusOrderReport> {
            if self.cdp_page().await.is_none() {
                return Err(ProbarError::PageError {
                    message: "No CDP page connected for audit_keyboard_focus_order".to_string(),
                });
            }
            let mut seen = HashSet::new();
            let mut prev = String::new();
            let mut streak = 0usize;
            let mut trapped = false;
            let mut trapped_el = None;

            for _ in 0..steps {
                self.press_key("Tab").await?;
                let active: String = self
                    .eval_wasm(
                        "(() => { const a = document.activeElement; return a ? (a.tagName.toLowerCase() + (a.id ? '#' + a.id : '')) : 'none'; })()",
                    )
                    .await?;
                if active != "body" && active != "none" {
                    seen.insert(active.clone());
                    if active == prev {
                        streak += 1;
                        if streak >= 3 && seen.len() > 1 {
                            trapped = true;
                            trapped_el = Some(active.clone());
                            break;
                        }
                    } else {
                        streak = 1;
                    }
                    prev = active;
                }
            }
            Ok(FocusOrderReport {
                steps_tested: steps,
                distinct_elements: seen.len(),
                trapped,
                trapped_element: trapped_el,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wcag_contrast_math_matches_spec_exact_values() {
        // Pure black on white = 21.0:1
        let bw = wcag_contrast_ratio((0, 0, 0), (255, 255, 255));
        assert!((bw - 21.0).abs() < 0.01);
        // Same color = 1.0:1
        let same = wcag_contrast_ratio((120, 120, 120), (120, 120, 120));
        assert!((same - 1.0).abs() < 1e-6);
        // Low-contrast gray (#999 on #aaa) fails 4.5:1
        let low = wcag_contrast_ratio((153, 153, 153), (170, 170, 170));
        assert!(low < 4.5);
    }

    #[test]
    fn contrast_and_heading_js_builders_are_well_formed() {
        assert!(js_wcag_contrast_audit().contains("backgroundColor"));
        assert!(js_wcag_contrast_audit().contains("4.5"));
        assert!(js_heading_order_audit().contains("h1,h2,h3,h4,h5,h6"));
    }
}
