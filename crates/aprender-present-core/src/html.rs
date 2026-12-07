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

/// Link schemes a prerendered `<a>` may use. Every other scheme (`javascript:`, `data:`,
/// `vbscript:`, …) is refused.
const ALLOWED_LINK_SCHEMES: [&str; 3] = ["http", "https", "mailto"];

/// Renders a prerendered `<a>` link, or `None` when the target is not a safe link (#8042).
///
/// Both values are escaped. Scheme detection drops ASCII whitespace and control characters
/// first, as a browser's URL parser does, so `java\tscript:` is read as `javascript:` and refused.
/// Relative targets (no scheme) are allowed.
#[must_use]
pub fn anchor_html(href: &str, label: &str) -> Option<String> {
    if !is_safe_link_target(href) {
        return None;
    }
    Some(format!(
        "<a href=\"{}\">{}</a>",
        escape_html(href),
        escape_html(label)
    ))
}

fn is_safe_link_target(href: &str) -> bool {
    let normalized: String = href
        .chars()
        .filter(|c| !c.is_ascii_whitespace() && !c.is_ascii_control())
        .collect();
    // A colon before the first `/`, `?` or `#` makes the text a scheme; anything else is relative.
    let path_start = normalized.find(['/', '?', '#']).unwrap_or(normalized.len());
    match normalized[..path_start].find(':') {
        None => true,
        Some(colon) => {
            let scheme = normalized[..colon].to_ascii_lowercase();
            ALLOWED_LINK_SCHEMES.contains(&scheme.as_str())
        }
    }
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

#[cfg(test)]
mod anchor_tests {
    use super::anchor_html;

    #[test]
    fn allows_http_https_mailto_and_relative_targets() {
        assert_eq!(
            anchor_html("https://example.com/a", "Docs").as_deref(),
            Some("<a href=\"https://example.com/a\">Docs</a>")
        );
        assert!(anchor_html("http://example.com", "x").is_some());
        assert!(anchor_html("mailto:ana@example.com", "mail").is_some());
        assert!(anchor_html("/course/week-1", "Week 1").is_some());
        assert!(anchor_html("page.html#top", "Top").is_some());
        assert!(anchor_html("/a:b", "colon after slash").is_some());
    }

    #[test]
    fn refuses_script_and_data_schemes() {
        assert!(anchor_html("javascript:alert(1)", "x").is_none());
        assert!(anchor_html("JavaScript:alert(1)", "x").is_none());
        assert!(anchor_html("data:text/html,<script>x</script>", "x").is_none());
        assert!(anchor_html("vbscript:msgbox", "x").is_none());
    }

    #[test]
    fn refuses_whitespace_and_control_character_tricks() {
        assert!(anchor_html("java\tscript:alert(1)", "x").is_none());
        assert!(anchor_html("java\nscript:alert(1)", "x").is_none());
        assert!(anchor_html("  javascript:alert(1)", "x").is_none());
        assert!(anchor_html("\u{1}javascript:alert(1)", "x").is_none());
    }

    #[test]
    fn escapes_href_and_label() {
        let html = anchor_html("/x?a=1&b=\"2\"", "<b>Bold</b>").expect("relative link");
        assert_eq!(
            html,
            "<a href=\"/x?a=1&amp;b=&quot;2&quot;\">&lt;b&gt;Bold&lt;/b&gt;</a>"
        );
    }
}
