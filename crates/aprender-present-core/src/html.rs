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
