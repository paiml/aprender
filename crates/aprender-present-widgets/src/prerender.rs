//! Static HTML document prerendering for Presentar widget trees (#7888).
//!
//! Emits a complete static HTML5 document wrapping a root [`Widget`]'s
//! `to_html()` and collected CSS so the WASM runtime can attach after load.

use presentar_core::{html::escape_html, Widget};

/// Prerenders a widget tree into a complete static HTML document (#7888).
///
/// Uses `root.accessible_name()` as the document `<title>` when present and
/// non-empty, falling back to `root.brick_name()`. The title is HTML-escaped.
/// The WASM runtime attaches to `<body>` after load.
#[must_use]
pub fn prerender(root: &dyn Widget) -> String {
    let title = root
        .accessible_name()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| root.brick_name());
    prerender_with_title(root, title)
}

/// Prerenders a widget tree into a complete static HTML document with an
/// explicit HTML-escaped `<title>` (#7888).
#[must_use]
pub fn prerender_with_title(root: &dyn Widget, title: &str) -> String {
    let escaped_title = escape_html(title);
    let css = collect_css(root).replace("</", "<\\/");
    let body = root.to_html();
    format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>{escaped_title}</title>\n<style>{css}</style>\n</head>\n<body>{body}</body>\n</html>"
    )
}

fn collect_css(root: &dyn Widget) -> String {
    let mut rules = Vec::new();
    collect_css_rec(root, &mut rules);
    rules.join("\n")
}

fn collect_css_rec(widget: &dyn Widget, rules: &mut Vec<String>) {
    let css = widget.to_css();
    if !css.is_empty() && !rules.contains(&css) {
        rules.push(css);
    }
    for child in widget.children() {
        collect_css_rec(child.as_ref(), rules);
    }
}
