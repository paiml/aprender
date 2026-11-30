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
