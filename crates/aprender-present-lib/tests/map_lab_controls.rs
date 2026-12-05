//! MAP-6 static half: every interactive control in the MAP-8 lab page is listed in a committed file
//! (APR-MAP-001 section 5, PMAT-7917, parent #7514).
//!
//! Plain `cargo test`: no browser, no network. It parses `tests/map_lab/index.html` and compares the
//! interactive control ids it finds with `tests/map_lab/controls.txt`, in both directions. The
//! browser drive that exercises each listed control is a LAB follow-up, not this file.
//!
//! Scanner rules: only live markup is read (HTML comments and `<script>`/`<style>` bodies are
//! dropped). A control is an element whose tag is interactive (`a`, `button`, `canvas`, `details`,
//! `input`, `select`, `summary`, `textarea`) or which carries a `data-control` attribute. Every
//! control must carry an `id`, because the list is keyed by id.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

const PAGE: &str = "tests/map_lab/index.html";
const LIST: &str = "tests/map_lab/controls.txt";

const INTERACTIVE_TAGS: &[&str] = &[
    "a", "button", "canvas", "details", "input", "select", "summary", "textarea",
];

struct Element {
    tag: String,
    attrs: Vec<(String, String)>,
}

impl Element {
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

fn manifest_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn read(rel: &str) -> String {
    fs::read_to_string(manifest_path(rel)).expect("committed file is readable")
}

/// The tag name that starts `s` (ASCII letters, digits and `-`).
fn tag_name(s: &str) -> &str {
    let len = s
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
        .unwrap_or(s.len());
    &s[..len]
}

/// Byte index of the `>` that closes the tag whose body starts at `s`, skipping quoted text.
fn tag_end(s: &str) -> usize {
    let mut quote: Option<char> = None;
    for (i, c) in s.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if c == '>' => return i,
            None => {}
        }
    }
    s.len()
}

/// Attribute name/value pairs from the text between a tag name and its closing `>`.
fn parse_attrs(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = s.trim_start();
    while !rest.is_empty() {
        let name_len = rest
            .find(|c: char| c.is_whitespace() || c == '=' || c == '/')
            .unwrap_or(rest.len());
        let name = rest[..name_len].to_ascii_lowercase();
        rest = rest[name_len..].trim_start();
        let mut had_eq = false;
        let mut value = String::new();
        if let Some(after_eq) = rest.strip_prefix('=') {
            had_eq = true;
            rest = after_eq.trim_start();
            match rest.chars().next() {
                Some(q) if q == '"' || q == '\'' => {
                    let inner = &rest[1..];
                    let close = inner.find(q).unwrap_or(inner.len());
                    value = inner[..close].to_string();
                    rest = &inner[(close + 1).min(inner.len())..];
                }
                _ => {
                    let vlen = rest.find(char::is_whitespace).unwrap_or(rest.len());
                    value = rest[..vlen].to_string();
                    rest = &rest[vlen..];
                }
            }
        }
        if name.is_empty() && !had_eq {
            // A stray character such as `/`: drop it and move on.
            rest = rest.chars().next().map_or("", |c| &rest[c.len_utf8()..]);
        } else if !name.is_empty() {
            out.push((name, value));
        }
        rest = rest.trim_start();
    }
    out
}

/// Every start tag in `markup`, in document order. Closing tags and `<!...>` are skipped.
fn elements(markup: &str) -> Vec<Element> {
    let mut found = Vec::new();
    let mut rest = markup;
    while let Some(lt) = rest.find('<') {
        let body = &rest[lt + 1..];
        let name = tag_name(body);
        if !name.starts_with(|c: char| c.is_ascii_alphabetic()) {
            // A start tag opens only when `<` is followed by an ASCII letter (HTML). Text such as
            // `1 <2` or `a <- b`, and closing tags, are not start tags. Resume right after the `<`:
            // skipping to a `>` here would hide the element that follows.
            rest = body;
            continue;
        }
        let end = tag_end(body);
        found.push(Element {
            tag: name.to_ascii_lowercase(),
            attrs: parse_attrs(&body[name.len()..end]),
        });
        rest = &body[end..];
    }
    found
}

/// The markup a browser would see as elements: no comments, no script or style bodies.
fn strip_non_markup(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    loop {
        let Some(lt) = rest.find('<') else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..lt]);
        rest = &rest[lt..];
        if let Some(after_open) = rest.strip_prefix("<!--") {
            rest = after_open.find("-->").map_or("", |e| &after_open[e + 3..]);
            continue;
        }
        // Quote-aware: a `>` inside an attribute value does not end the start tag.
        let open_end = (tag_end(&rest[1..]) + 2).min(rest.len());
        let name = tag_name(&rest[1..]).to_ascii_lowercase();
        out.push_str(&rest[..open_end]);
        rest = &rest[open_end..];
        if name == "script" || name == "style" {
            let lowered = rest.to_ascii_lowercase();
            let close = lowered.find(&format!("</{name}")).unwrap_or(rest.len());
            rest = &rest[close..];
        }
    }
    out
}

/// Interactive control id -> kind (the tag that carries it), read from the page.
fn page_controls(html: &str) -> Result<BTreeMap<String, String>, String> {
    let mut controls = BTreeMap::new();
    for el in elements(&strip_non_markup(html)) {
        let interactive =
            INTERACTIVE_TAGS.contains(&el.tag.as_str()) || el.attr("data-control").is_some();
        if !interactive {
            continue;
        }
        let id = match el.attr("id") {
            Some(id) if !id.is_empty() => id,
            _ => return Err(format!("interactive <{}> has no id", el.tag)),
        };
        if controls.insert(id.to_string(), el.tag.clone()).is_some() {
            return Err(format!("duplicate control id `{id}`"));
        }
    }
    Ok(controls)
}

/// Committed list: one `<id> <kind>` per line; blank lines and `#` comments are ignored.
fn list_controls(text: &str) -> Result<BTreeMap<String, String>, String> {
    let mut controls = BTreeMap::new();
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(id), Some(kind), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(format!(
                "controls.txt line {}: want `<id> <kind>`, got `{line}`",
                n + 1
            ));
        };
        if controls.insert(id.to_string(), kind.to_string()).is_some() {
            return Err(format!("controls.txt line {}: duplicate `{id}`", n + 1));
        }
    }
    Ok(controls)
}

/// Compares the page with the list in both directions. Err lists every problem.
fn check(html: &str, list_text: &str) -> Result<(), String> {
    let page = page_controls(html)?;
    let listed = list_controls(list_text)?;
    let mut problems = Vec::new();
    for (id, kind) in &page {
        match listed.get(id) {
            None => problems.push(format!(
                "unlisted control `{id}` ({kind}) is in index.html but not in controls.txt"
            )),
            Some(listed_kind) if listed_kind != kind => problems.push(format!(
                "control `{id}`: controls.txt says {listed_kind}, index.html has {kind}"
            )),
            Some(_) => {}
        }
    }
    for id in listed.keys() {
        if !page.contains_key(id) {
            problems.push(format!(
                "stale entry `{id}`: in controls.txt but not an interactive control in index.html"
            ));
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems.join("\n"))
    }
}

#[test]
fn map_lab_page_controls_match_committed_list() {
    let html = read(PAGE);
    let list = read(LIST);
    let page = page_controls(&html).expect("page controls parse");
    assert!(
        page.contains_key("lab"),
        "scanner must find the lab canvas, found {page:?}"
    );
    if let Err(problems) = check(&html, &list) {
        panic!("MAP-6 control list drift:\n{problems}");
    }
}

#[test]
fn planted_unlisted_button_fails() {
    let html = read(PAGE);
    let list = read(LIST);
    let planted = html.replacen(
        "<canvas id=\"lab\">",
        "<button id=\"planted-save\" type=\"button\">Save</button>\n<canvas id=\"lab\">",
        1,
    );
    assert_ne!(planted, html, "plant must change the page");
    let err = check(&planted, &list).expect_err("an unlisted button must fail the check");
    assert!(err.contains("unlisted control `planted-save`"), "{err}");
}

#[test]
fn planted_unlisted_data_control_fails() {
    let html = read(PAGE);
    let list = read(LIST);
    let planted = html.replacen(
        "<canvas id=\"lab\">",
        "<div id=\"planted-zoom\" data-control=\"zoom\"></div>\n<canvas id=\"lab\">",
        1,
    );
    assert_ne!(planted, html, "plant must change the page");
    let err = check(&planted, &list).expect_err("an unlisted data-control must fail the check");
    assert!(
        err.contains("unlisted control `planted-zoom` (div)"),
        "{err}"
    );
}

#[test]
fn planted_stale_entry_fails() {
    let html = read(PAGE);
    let list = format!("{}ghost-btn button\n", read(LIST));
    let err = check(&html, &list).expect_err("a listed id absent from the page must fail");
    assert!(err.contains("stale entry `ghost-btn`"), "{err}");
}

#[test]
fn planted_kind_mismatch_fails() {
    let html = read(PAGE);
    let err = check(&html, "lab button\n").expect_err("a wrong kind must fail");
    assert!(
        err.contains("controls.txt says button, index.html has canvas"),
        "{err}"
    );
}

#[test]
fn planted_control_without_id_fails() {
    let html = read(PAGE);
    let planted = html.replacen(
        "<canvas id=\"lab\">",
        "<input type=\"range\">\n<canvas id=\"lab\">",
        1,
    );
    let err = page_controls(&planted).expect_err("a control without an id must fail");
    assert!(err.contains("no id"), "{err}");
}

#[test]
fn comments_and_script_strings_are_not_controls() {
    let html = read(PAGE);
    let list = read(LIST);
    let planted = html.replacen(
        "<canvas id=\"lab\">",
        "<!-- <button id=\"in-comment\"></button> -->\n\
         <script>const s = \"<button id=\\\"in-script\\\"></button>\";</script>\n\
         <canvas id=\"lab\">",
        1,
    );
    assert_ne!(planted, html, "plant must change the page");
    check(&planted, &list).expect("ids inside comments and scripts are not page controls");
}

#[test]
fn gt_inside_attribute_does_not_hide_a_control() {
    // A `>` inside a quoted attribute must not end the start tag early: the button after it is
    // still an element and must still be listed.
    let html =
        "<script data-x=\">\">var a = 1;</script><button id=\"ghost\" data-x=\"a>b\">x</button>";
    let controls = page_controls(html).expect("page parses");
    assert_eq!(controls.get("ghost").map(String::as_str), Some("button"));
}

#[test]
fn malformed_list_line_fails() {
    let err = list_controls("lab\n").expect_err("a line with no kind must fail");
    assert!(err.contains("want `<id> <kind>`"), "{err}");
}

#[test]
fn bare_less_than_in_text_does_not_hide_the_next_control() {
    // A `<` in text is not a tag. The scanner must resume right after it, so the button that
    // follows is still an element and must still be listed.
    let html = "<p>1 < 2 <button id=\"ghost\">x</button></p>";
    let controls = page_controls(html).expect("page parses");
    assert_eq!(controls.get("ghost").map(String::as_str), Some("button"));
}

#[test]
fn less_than_before_a_digit_or_dash_does_not_hide_the_next_control() {
    // HTML opens a start tag only for `<` then an ASCII letter. `<2` and `<-` are text.
    let html = "<p>1 <2 and a <- b <button id=\"ghost3\">x</button></p>";
    let controls = page_controls(html).expect("page parses");
    assert_eq!(controls.get("ghost3").map(String::as_str), Some("button"));
}

#[test]
fn bare_apostrophe_after_a_bare_less_than_does_not_hide_the_next_control() {
    // An apostrophe in the text after a bare `<` must not open a quote that runs to the end of
    // the page and swallows the button after it.
    let html = "<p>a < b don't</p><button id=\"ghost2\">x</button>";
    let controls = page_controls(html).expect("page parses");
    assert_eq!(controls.get("ghost2").map(String::as_str), Some("button"));
}
