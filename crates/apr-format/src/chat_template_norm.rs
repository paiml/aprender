//! Normalization helpers for HuggingFace Jinja2 chat templates (#8079).
//!
//! Shared by `aprender-serve` and `aprender-core` so every `minijinja` compilation
//! site applies the exact same preprocessing without duplicating the scanner.

use std::borrow::Cow;

fn jinja_kw(s: &str) -> &str {
    let s = s.strip_prefix(['-', '+']).unwrap_or(s);
    s.strip_suffix(['-', '+']).unwrap_or(s).trim()
}

fn find_jinja_tag_end(bytes: &[u8], mut i: usize, close: u8) -> Option<usize> {
    let mut quote = 0u8;
    while i < bytes.len() {
        let b = bytes[i];
        if quote != 0 {
            i += if b == b'\\' { 2 } else { 1 };
            if b == quote {
                quote = 0;
            }
        } else if b == b'\'' || b == b'"' {
            quote = b;
            i += 1;
        } else if b == close && bytes.get(i + 1) == Some(&b'}') {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

fn step_jinja_open(
    template: &str,
    i: usize,
    in_raw: &mut bool,
    changed: &mut bool,
    out: &mut String,
) -> Option<usize> {
    let bytes = template.as_bytes();
    let next = bytes.get(i + 1).copied();
    if *in_raw {
        if next == Some(b'%') {
            if let Some(end) = find_jinja_tag_end(bytes, i + 2, b'%') {
                out.push_str(&template[i..end + 2]);
                *in_raw = jinja_kw(&template[i + 2..end]) != "endraw";
                return Some(end + 2);
            }
        }
        out.push('{');
        return Some(i + 1);
    }
    let end = match next {
        Some(b'#') => template[i + 2..].find("#}").map(|r| i + 2 + r)?,
        Some(b'{') => find_jinja_tag_end(bytes, i + 2, b'}')?,
        Some(b'%') => find_jinja_tag_end(bytes, i + 2, b'%')?,
        _ => {
            out.push('{');
            return Some(i + 1);
        }
    };
    let inner = &template[i + 2..end];
    if next == Some(b'%') && matches!(jinja_kw(inner), "generation" | "endgeneration") {
        out.push_str("{#");
        out.push_str(inner);
        out.push_str("#}");
        *changed = true;
    } else {
        if next == Some(b'%') && jinja_kw(inner) == "raw" {
            *in_raw = true;
        }
        out.push_str(&template[i..end + 2]);
    }
    Some(end + 2)
}

/// Rewrite HuggingFace `{% generation %}`/`{% endgeneration %}` tags into `{# ... #}`
/// comments before `minijinja` compilation (#8079), skipping `{# ... #}` comments,
/// `{% raw %}...{% endraw %}` blocks, and quoted strings inside `{{ ... }}`/`{% ... %}`.
#[must_use]
pub fn normalize_generation_blocks(template: &str) -> Cow<'_, str> {
    if !template.contains("generation") {
        return Cow::Borrowed(template);
    }
    let (bytes, mut out, mut i, mut in_raw, mut changed) = (
        template.as_bytes(),
        String::with_capacity(template.len()),
        0,
        false,
        false,
    );
    while let Some(rel) = bytes[i..].iter().position(|&b| b == b'{') {
        out.push_str(&template[i..i + rel]);
        i += rel;
        let Some(next_i) = step_jinja_open(template, i, &mut in_raw, &mut changed, &mut out) else {
            break;
        };
        i = next_i;
    }
    if !changed {
        return Cow::Borrowed(template);
    }
    out.push_str(&template[i..]);
    Cow::Owned(out)
}
