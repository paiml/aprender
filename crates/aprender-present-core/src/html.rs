//! HTML escaping for prerendered markup (APR-MAP-001 / #7538).
//!
//! Every text node and attribute value a widget interpolates into `to_html()` passes through
//! [`escape_html`], so user content such as `<script>` or `"` cannot become markup.

/// Escapes the five characters that are significant in HTML text and attribute values.
pub fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            other => out.push(other),
        }
    }
    out
}

/// Prerenders a brick as a complete static HTML document (#7888).
///
/// The body is the brick's `to_html` (each widget escapes its own text), the style block is
/// its `to_css`. The WASM runtime attaches to the body after load.
#[must_use]
pub fn prerender(root: &dyn crate::brick_types::Brick) -> String {
    format!(
        "<!DOCTYPE html>\n<html>\n<head>\n<meta charset=\"utf-8\">\n<style>{}</style>\n</head>\n<body>{}</body>\n</html>",
        root.to_css(),
        root.to_html()
    )
}

/// Renders a link as `<a href="..">label</a>` for prerendered markup (#8042, slice of #7888).
///
/// Both values are escaped. Only `http`, `https`, `mailto` and relative URLs are allowed; every
/// other scheme is refused with `None`. Scheme detection ignores whitespace and control
/// characters, so `java\tscript:` and `JaVaScRiPt:` are refused too. Returns `None` for an
/// empty or refused href.
#[must_use]
pub fn anchor_html(href: &str, label: &str) -> Option<String> {
    let href = href.trim_matches(|c: char| c.is_whitespace() || c.is_control());
    if href.is_empty() || !is_safe_href(href) {
        return None;
    }
    Some(format!(
        "<a href=\"{}\">{}</a>",
        escape_html(href),
        escape_html(label)
    ))
}

/// True when the href has no scheme, or its scheme is on the allow-list.
fn is_safe_href(href: &str) -> bool {
    // Browsers strip tabs and newlines from URLs, so judge the URL with them removed.
    let normalized: String = href
        .chars()
        .filter(|c| !(c.is_whitespace() || c.is_control()))
        .collect();
    let scheme_end = normalized.find(['/', '?', '#']).unwrap_or(normalized.len());
    match normalized[..scheme_end].find(':') {
        None => true,
        Some(colon) => {
            let scheme = normalized[..colon].to_ascii_lowercase();
            matches!(scheme.as_str(), "http" | "https" | "mailto")
        }
    }
}

#[cfg(test)]
mod anchor_tests {
    use super::anchor_html;

    #[test]
    fn allows_http_https_mailto_and_relative() {
        assert_eq!(
            anchor_html("https://example.com/a", "Docs").as_deref(),
            Some("<a href=\"https://example.com/a\">Docs</a>")
        );
        assert!(anchor_html("http://example.com", "x").is_some());
        assert!(anchor_html("mailto:ops@example.com", "Mail").is_some());
        assert!(anchor_html("/guide/start", "Guide").is_some());
        assert!(anchor_html("guide.html#top", "Top").is_some());
    }

    #[test]
    fn refuses_script_and_data_schemes() {
        assert_eq!(anchor_html("javascript:alert(1)", "x"), None);
        assert_eq!(anchor_html("data:text/html,<script>", "x"), None);
        assert_eq!(anchor_html("vbscript:msgbox", "x"), None);
        assert_eq!(anchor_html("file:///etc/passwd", "x"), None);
    }

    #[test]
    fn refuses_whitespace_and_case_tricks() {
        assert_eq!(anchor_html("java\tscript:alert(1)", "x"), None);
        assert_eq!(anchor_html("java\nscript:alert(1)", "x"), None);
        assert_eq!(anchor_html("  JaVaScRiPt:alert(1)", "x"), None);
        assert_eq!(anchor_html("\u{0}javascript:alert(1)", "x"), None);
    }

    #[test]
    fn refuses_empty_href() {
        assert_eq!(anchor_html("", "x"), None);
        assert_eq!(anchor_html("   ", "x"), None);
    }

    #[test]
    fn escapes_href_and_label() {
        let html = anchor_html("/search?q=\"a\"&b=<c>", "<b>Go</b>").expect("relative href");
        assert_eq!(
            html,
            "<a href=\"/search?q=&quot;a&quot;&amp;b=&lt;c&gt;\">&lt;b&gt;Go&lt;/b&gt;</a>"
        );
    }

    #[test]
    fn colon_after_slash_is_not_a_scheme() {
        assert!(anchor_html("/redirect/https:x", "x").is_some());
        assert!(anchor_html("page.html?next=javascript:x", "x").is_some());
    }
}

#[cfg(test)]
mod tests {
    use super::escape_html;

    #[test]
    fn escapes_markup_characters() {
        assert_eq!(
            escape_html(r#"a < b & <script>x</script> "q" 'y'"#),
            "a &lt; b &amp; &lt;script&gt;x&lt;/script&gt; &quot;q&quot; &#x27;y&#x27;"
        );
    }

    #[test]
    fn plain_text_is_unchanged() {
        assert_eq!(escape_html("Learn production AI"), "Learn production AI");
    }

    #[test]
    fn ampersand_is_escaped_once() {
        assert_eq!(escape_html("&amp;"), "&amp;amp;");
    }
}

#[cfg(test)]
mod prerender_tests {
    use super::prerender;
    use crate::brick_types::{Brick, BrickAssertion, BrickBudget, BrickVerification};
    use std::time::Duration;

    struct Stub;

    impl Brick for Stub {
        fn brick_name(&self) -> &'static str {
            "stub"
        }
        fn assertions(&self) -> &[BrickAssertion] {
            &[]
        }
        fn budget(&self) -> BrickBudget {
            BrickBudget::default()
        }
        fn verify(&self) -> BrickVerification {
            BrickVerification {
                passed: vec![],
                failed: vec![],
                verification_time: Duration::ZERO,
            }
        }
        fn to_html(&self) -> String {
            "<h2>Hi</h2>".to_string()
        }
        fn to_css(&self) -> String {
            ".brick-stub { display: block; }".to_string()
        }
    }

    #[test]
    fn prerender_wraps_brick_in_static_document() {
        let doc = prerender(&Stub);
        assert!(doc.starts_with("<!DOCTYPE html>"), "{doc}");
        assert!(
            doc.contains("<style>.brick-stub { display: block; }</style>"),
            "{doc}"
        );
        assert!(doc.contains("<body><h2>Hi</h2></body>"), "{doc}");
        assert!(doc.ends_with("</html>"), "{doc}");
    }
}
