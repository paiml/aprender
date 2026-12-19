//! Wave 15B: Playwright Page-Level Web-First Matchers & Waiters for [`crate::browser::Page`]:
//! - `wait_for_url(pattern, timeout_ms)` (`page.waitForURL`)
//! - `wait_for_function(js_predicate, timeout_ms)` (`page.waitForFunction`)
//! - `expect_page_title(expected, timeout_ms)` (`expect(page).toHaveTitle`)
//! - `expect_page_url(expected_substr, timeout_ms)` (`expect(page).toHaveURL`)
//! - `assert_aria_snapshot_matches(expected_lines)` (`expect(page).toMatchAriaSnapshot`)

use crate::result::{ProbarError, ProbarResult};

#[cfg(feature = "browser")]
use crate::browser::Page;

/// Check whether `actual_snapshot` contains every expected ARIA line in order (ignoring leading/trailing whitespace).
/// Returns `Ok(())` on match or an [`ProbarError::AssertionError`] with the first missing line.
pub fn diff_aria_snapshot_lines(
    actual_snapshot: &str,
    expected_lines: &[&str],
) -> ProbarResult<()> {
    let actual: Vec<&str> = actual_snapshot
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let mut cursor = 0usize;
    for expected in expected_lines {
        let needle = expected.trim();
        if needle.is_empty() {
            continue;
        }
        let mut found = None;
        for (i, line) in actual.iter().enumerate().skip(cursor) {
            if line.contains(needle) {
                found = Some(i + 1);
                break;
            }
        }
        if let Some(next) = found {
            cursor = next;
        } else {
            return Err(ProbarError::AssertionError {
                message: format!(
                    "ARIA snapshot mismatch: missing expected line {needle:?} (after line {cursor}) in:\n{actual_snapshot}"
                ),
            });
        }
    }
    Ok(())
}

#[cfg(feature = "browser")]
mod matchers_impl {
    use super::*;
    use std::time::{Duration, Instant};

    impl Page {
        /// Web-first assertion: wait until `document.title` contains `expected` (`expect(page).toHaveTitle`).
        pub async fn expect_page_title(&self, expected: &str, timeout_ms: u64) -> ProbarResult<()> {
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
            loop {
                if let Ok(title) = self.eval_wasm::<String>("document.title || ''").await {
                    if title.contains(expected) {
                        return Ok(());
                    }
                }
                if Instant::now() >= deadline {
                    let last = self.eval_wasm::<String>("document.title || ''").await.ok();
                    return Err(ProbarError::AssertionError {
                        message: format!(
                            "expect_page_title({expected:?}) failed after {timeout_ms}ms (got {last:?})"
                        ),
                    });
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        }

        /// Web-first assertion: wait until `window.location.href` contains `expected_substr` (`expect(page).toHaveURL`).
        pub async fn expect_page_url(
            &self,
            expected_substr: &str,
            timeout_ms: u64,
        ) -> ProbarResult<String> {
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
            loop {
                if let Ok(href) = self.eval_wasm::<String>("window.location.href").await {
                    if href.contains(expected_substr) {
                        return Ok(href);
                    }
                }
                if Instant::now() >= deadline {
                    let last = self.eval_wasm::<String>("window.location.href").await.ok();
                    return Err(ProbarError::AssertionError {
                        message: format!(
                            "expect_page_url({expected_substr:?}) failed after {timeout_ms}ms (got {last:?})"
                        ),
                    });
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        }

        /// Assert that the live ARIA accessibility tree matches `expected_lines` in order
        /// (Playwright `expect(page).toMatchAriaSnapshot(...)`).
        pub async fn assert_aria_snapshot_matches(
            &self,
            expected_lines: &[&str],
        ) -> ProbarResult<()> {
            let snap = self.aria_snapshot("body").await?;
            diff_aria_snapshot_lines(&snap, expected_lines)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aria_snapshot_diff_enforces_ordered_lines() {
        let snap = "- main\n  - heading \"Hello Probar\"\n  - button \"Submit Order\"\n";
        assert!(diff_aria_snapshot_lines(
            snap,
            &["heading \"Hello Probar\"", "button \"Submit Order\""]
        )
        .is_ok());
        assert!(diff_aria_snapshot_lines(
            snap,
            &["button \"Submit Order\"", "heading \"Hello Probar\""]
        )
        .is_err());
        assert!(diff_aria_snapshot_lines(snap, &["button \"Missing\""]).is_err());
    }
}
