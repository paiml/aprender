//! Wave 28 (Fable52 Wave 30 hardened): Live DOM Integrity, Responsive Overflow &
//! Semantic Landmark Auditor (`find_duplicate_element_ids`, `assert_no_duplicate_ids`,
//! `check_horizontal_overflow`, `assert_no_horizontal_overflow`, `audit_semantic_landmarks`,
//! `has_horizontal_overflow`, `summarize_landmark_issues`).

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// A duplicate `id` attribute detected in the live DOM tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateIdReport {
    /// The duplicated HTML `id` value.
    pub id: String,
    /// Number of elements sharing this `id` (`>= 2`).
    pub count: usize,
}

/// Responsive horizontal overflow & clipped-control inspection result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewportOverflowReport {
    /// `document.documentElement.scrollWidth` in CSS pixels.
    pub scroll_width: f64,
    /// `document.documentElement.clientWidth || window.innerWidth` in CSS pixels.
    pub inner_width: f64,
    /// Number of visible `<button>` / `<a>` elements extending beyond `inner_width`.
    pub clipped_controls: usize,
    /// `true` when `scroll_width > inner_width + 1.0`.
    pub has_overflow: bool,
}

/// Semantic HTML landmark and accessible button labeling audit report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticLandmarksReport {
    /// Count of visible `<main>` or `[role="main"]` landmarks.
    pub main_landmarks: usize,
    /// Count of visible `<nav>` or `[role="navigation"]` landmarks.
    pub nav_landmarks: usize,
    /// Count of `<h1>` elements.
    pub h1_count: usize,
    /// Total visible `<button>` elements inspected.
    pub total_buttons: usize,
    /// Visible icon-only `<button>` elements lacking accessible name.
    pub unlabeled_icon_buttons: usize,
}

/// Return `true` when `scroll_width` exceeds `inner_width` by more than `tolerance_px`.
#[must_use]
pub fn has_horizontal_overflow(scroll_width: f64, inner_width: f64, tolerance_px: f64) -> bool {
    if !scroll_width.is_finite() || !inner_width.is_finite() || !tolerance_px.is_finite() {
        return false;
    }
    scroll_width > inner_width + tolerance_px.max(0.0)
}

/// Summarize structural landmark & button accessibility issues from a [`SemanticLandmarksReport`].
#[must_use]
pub fn summarize_landmark_issues(report: &SemanticLandmarksReport) -> Vec<String> {
    let mut issues = Vec::new();
    if report.main_landmarks == 0 {
        issues.push("missing <main> / role=\"main\" landmark".to_string());
    }
    if report.nav_landmarks == 0 {
        issues.push("missing <nav> / role=\"navigation\" landmark".to_string());
    }
    if report.h1_count == 0 {
        issues.push("missing <h1> heading".to_string());
    }
    if report.unlabeled_icon_buttons > 0 {
        issues.push(format!(
            "{} icon-only button(s) lack accessible label",
            report.unlabeled_icon_buttons
        ));
    }
    issues
}

#[cfg(feature = "browser")]
mod dom_audit_impl {
    use super::*;

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// Scan the live document for duplicate non-empty `id` attributes.
        pub async fn find_duplicate_element_ids(&self) -> ProbarResult<Vec<DuplicateIdReport>> {
            let raw: String = self
                .eval_wasm(
                    r#"(() => {
  const counts = Object.create(null);
  for (const el of document.querySelectorAll("[id]")) {
    const id = el.getAttribute("id");
    if (id && id.length > 0) counts[id] = (counts[id] || 0) + 1;
  }
  const dups = Object.keys(counts)
    .filter((k) => counts[k] > 1)
    .sort()
    .map((id) => ({ id, count: counts[id] }));
  return JSON.stringify(dups);
})()"#,
                )
                .await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("find_duplicate_element_ids parse: {e}")))
        }

        /// Assert that every non-empty `id` attribute in the live document is unique.
        pub async fn assert_no_duplicate_ids(&self) -> ProbarResult<()> {
            let dups = self.find_duplicate_element_ids().await?;
            if dups.is_empty() {
                return Ok(());
            }
            let detail = dups
                .iter()
                .map(|d| format!("#{} (x{})", d.id, d.count))
                .collect::<Vec<_>>()
                .join(", ");
            Err(page_err(format!(
                "assert_no_duplicate_ids: found {} duplicate DOM id(s): {detail}",
                dups.len()
            )))
        }

        /// Measure document horizontal overflow and count visible `<button>`/`<a>` controls
        /// clipped past the viewport content width (`clientWidth`).
        pub async fn check_horizontal_overflow(&self) -> ProbarResult<ViewportOverflowReport> {
            let raw: String = self
                .eval_wasm(
                    r#"(() => {
  const de = document.documentElement;
  const sw = de ? de.scrollWidth : 0;
  const iw = (de && de.clientWidth) || window.innerWidth || 0;
  let clipped = 0;
  for (const el of document.querySelectorAll("button, a")) {
    const style = window.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden") continue;
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0 && r.right > iw + 1) clipped += 1;
  }
  return JSON.stringify({
    scroll_width: sw,
    inner_width: iw,
    clipped_controls: clipped,
    has_overflow: sw > iw + 1
  });
})()"#,
                )
                .await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("check_horizontal_overflow parse: {e}")))
        }

        /// Assert that the live document has zero horizontal overflow (`scrollWidth <= clientWidth + 1`).
        pub async fn assert_no_horizontal_overflow(&self) -> ProbarResult<ViewportOverflowReport> {
            let report = self.check_horizontal_overflow().await?;
            if !report.scroll_width.is_finite() || !report.inner_width.is_finite() {
                return Err(page_err(
                    "assert_no_horizontal_overflow: non-finite viewport metrics",
                ));
            }
            if has_horizontal_overflow(report.scroll_width, report.inner_width, 1.0) {
                return Err(page_err(format!(
                    "assert_no_horizontal_overflow: scrollWidth={:.0} > clientWidth={:.0} (clipped_controls={})",
                    report.scroll_width, report.inner_width, report.clipped_controls
                )));
            }
            Ok(report)
        }

        /// Audit visible semantic landmarks (`<main>`, `<nav>`, `<h1>`) and unlabeled icon-only buttons
        /// (Unicode-aware, recognizing `aria-label`, `aria-labelledby`, `title`, `.sr-only`, `img[alt]`, `svg title`).
        pub async fn audit_semantic_landmarks(&self) -> ProbarResult<SemanticLandmarksReport> {
            let raw: String = self
                .eval_wasm(
                    r#"(() => {
  const isHidden = (el) => {
    if (el.closest && el.closest('[aria-hidden="true"], [hidden]')) return true;
    const st = window.getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden") return true;
    if (typeof el.checkVisibility === "function" && !el.checkVisibility({ checkVisibilityCSS: true })) return true;
    return false;
  };
  const mainCount = Array.from(document.querySelectorAll('main, [role="main"]')).filter((e) => !isHidden(e)).length;
  const navCount = Array.from(document.querySelectorAll('nav, [role="navigation"]')).filter((e) => !isHidden(e)).length;
  const h1Count = document.querySelectorAll("h1").length;
  const buttons = Array.from(document.querySelectorAll("button")).filter((b) => !isHidden(b));
  let unlabeled = 0;
  for (const b of buttons) {
    const rawText = (b.textContent || "").trim();
    const hasWordText = /[\p{L}\p{N}]/u.test(rawText);
    const ariaLabel = (b.getAttribute("aria-label") || "").trim();
    const ariaBy = (b.getAttribute("aria-labelledby") || "").trim();
    const title = (b.getAttribute("title") || "").trim();
    const hasSr = Boolean(b.querySelector(".sr-only"));
    const hasAlt = Boolean(b.querySelector('img[alt]:not([alt=""]), svg title'));
    if (!hasWordText && !ariaLabel && !ariaBy && !title && !hasSr && !hasAlt) unlabeled += 1;
  }
  return JSON.stringify({
    main_landmarks: mainCount,
    nav_landmarks: navCount,
    h1_count: h1Count,
    total_buttons: buttons.length,
    unlabeled_icon_buttons: unlabeled
  });
})()"#,
                )
                .await?;
            serde_json::from_str(&raw)
                .map_err(|e| page_err(format!("audit_semantic_landmarks parse: {e}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_has_horizontal_overflow_tolerance() {
        assert!(!has_horizontal_overflow(1280.0, 1280.0, 1.0));
        assert!(!has_horizontal_overflow(1280.5, 1280.0, 1.0));
        assert!(has_horizontal_overflow(1310.0, 1280.0, 1.0));
        assert!(!has_horizontal_overflow(f64::NAN, 1280.0, 1.0));
    }

    #[test]
    fn test_summarize_landmark_issues_reports_missing_and_unlabeled() {
        let bad = SemanticLandmarksReport {
            main_landmarks: 0,
            nav_landmarks: 0,
            h1_count: 0,
            total_buttons: 5,
            unlabeled_icon_buttons: 2,
        };
        let issues = summarize_landmark_issues(&bad);
        assert_eq!(issues.len(), 4);

        let good = SemanticLandmarksReport {
            main_landmarks: 1,
            nav_landmarks: 1,
            h1_count: 1,
            total_buttons: 5,
            unlabeled_icon_buttons: 0,
        };
        assert!(summarize_landmark_issues(&good).is_empty());
    }
}
