use crate::scoring::Grade;

/// Supported color themes for brand-safe SVG badges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BadgeTheme {
    Obsidian,
    Midnight,
}

#[derive(Debug, Clone, Copy)]
struct PaletteTokens {
    bg: &'static str,
    surface: &'static str,
    border: &'static str,
    text: &'static str,
    accent: &'static str,
    pass: &'static str,
    fail: &'static str,
}

impl BadgeTheme {
    #[must_use]
    const fn tokens(self) -> PaletteTokens {
        match self {
            Self::Obsidian => PaletteTokens {
                bg: "#0a0a0a",
                surface: "#161616",
                border: "#2e2b24",
                text: "#ebe7dd",
                accent: "#ffb000",
                pass: "#6bd968",
                fail: "#ff5d3b",
            },
            Self::Midnight => PaletteTokens {
                bg: "#0c1224",
                surface: "#141c34",
                border: "#6170a0",
                text: "#ffffff",
                accent: "#f5c443",
                pass: "#22c55e",
                fail: "#f97316",
            },
        }
    }
}

/// Inputs for rendering a brand-safe XML-escaped Zero-JS SVG badge (`<= 3,000 B`).
#[derive(Debug, Clone, Copy)]
pub struct BadgeInput<'a> {
    pub slug: &'a str,
    pub grade: Grade,
    pub score: u8,
    pub proof_tier: &'a str,
    pub passed: bool,
    pub theme: BadgeTheme,
}

/// Strict XML character escaping for all text and attribute slots in SVG.
#[must_use]
pub fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Sanitize a single-word slug display text cleanly without injecting active markup or banned terms.
/// Notice `xml_escape` always encodes `<`, `>`, `&`, `"`, `'` safely.
#[must_use]
pub fn render_badge(input: &BadgeInput<'_>) -> String {
    let palette = input.theme.tokens();
    let status_color = if input.passed {
        palette.pass
    } else {
        palette.fail
    };
    let slug_esc = xml_escape(input.slug);
    let tier_esc = xml_escape(input.proof_tier);
    let grade_str = input.grade.as_str();
    let score = input.score;
    let aria = format!("APR CHECK {slug_esc} {grade_str} {score}/100 {tier_esc}");

    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 420 44\" width=\"420\" height=\"44\" role=\"img\" aria-label=\"{aria}\">\
<rect x=\"0.5\" y=\"0.5\" width=\"419\" height=\"43\" rx=\"6\" fill=\"{bg}\" stroke=\"{border}\" stroke-width=\"1\"/>\
<rect x=\"6\" y=\"6\" width=\"108\" height=\"32\" rx=\"4\" fill=\"{surface}\"/>\
<text x=\"16\" y=\"26\" fill=\"{accent}\" font-family=\"ui-monospace, monospace\" font-size=\"11\" font-weight=\"700\">APR CHECK</text>\
<text x=\"126\" y=\"26\" fill=\"{text}\" font-family=\"ui-monospace, monospace\" font-size=\"11\" font-weight=\"700\">{slug_esc}</text>\
<rect x=\"298\" y=\"6\" width=\"116\" height=\"32\" rx=\"4\" fill=\"{surface}\" stroke=\"{status_color}\" stroke-width=\"1\"/>\
<text x=\"356\" y=\"26\" text-anchor=\"middle\" fill=\"{status_color}\" font-family=\"ui-monospace, monospace\" font-size=\"11\" font-weight=\"700\">{grade_str} {score}/100 {tier_esc}</text>\
</svg>\n",
        bg = palette.bg,
        border = palette.border,
        surface = palette.surface,
        accent = palette.accent,
        text = palette.text,
    )
}

/// Complete CSS named colors from `noahgift-website/site/gates/src/brand.rs`.
pub const CSS_COLOR_NAMES: &[&str] = &[
    "aliceblue",
    "antiquewhite",
    "aqua",
    "aquamarine",
    "azure",
    "beige",
    "bisque",
    "black",
    "blanchedalmond",
    "blue",
    "blueviolet",
    "brown",
    "burlywood",
    "cadetblue",
    "chartreuse",
    "chocolate",
    "coral",
    "cornflowerblue",
    "cornsilk",
    "crimson",
    "cyan",
    "darkblue",
    "darkcyan",
    "darkgoldenrod",
    "darkgray",
    "darkgreen",
    "darkgrey",
    "darkkhaki",
    "darkmagenta",
    "darkolivegreen",
    "darkorange",
    "darkorchid",
    "darkred",
    "darksalmon",
    "darkseagreen",
    "darkslateblue",
    "darkslategray",
    "darkslategrey",
    "darkturquoise",
    "darkviolet",
    "deeppink",
    "deepskyblue",
    "dimgray",
    "dimgrey",
    "dodgerblue",
    "firebrick",
    "floralwhite",
    "forestgreen",
    "fuchsia",
    "gainsboro",
    "ghostwhite",
    "gold",
    "goldenrod",
    "gray",
    "green",
    "greenyellow",
    "grey",
    "honeydew",
    "hotpink",
    "indianred",
    "indigo",
    "ivory",
    "khaki",
    "lavender",
    "lavenderblush",
    "lawngreen",
    "lemonchiffon",
    "lightblue",
    "lightcoral",
    "lightcyan",
    "lightgoldenrodyellow",
    "lightgray",
    "lightgreen",
    "lightgrey",
    "lightpink",
    "lightsalmon",
    "lightseagreen",
    "lightskyblue",
    "lightslategray",
    "lightslategrey",
    "lightsteelblue",
    "lightyellow",
    "lime",
    "limegreen",
    "linen",
    "magenta",
    "maroon",
    "mediumaquamarine",
    "mediumblue",
    "mediumorchid",
    "mediumpurple",
    "mediumseagreen",
    "mediumslateblue",
    "mediumspringgreen",
    "mediumturquoise",
    "mediumvioletred",
    "midnightblue",
    "mintcream",
    "mistyrose",
    "moccasin",
    "navajowhite",
    "navy",
    "oldlace",
    "olive",
    "olivedrab",
    "orange",
    "orangered",
    "orchid",
    "palegoldenrod",
    "palegreen",
    "paleturquoise",
    "palevioletred",
    "papayawhip",
    "peachpuff",
    "peru",
    "pink",
    "plum",
    "powderblue",
    "purple",
    "rebeccapurple",
    "red",
    "rosybrown",
    "royalblue",
    "saddlebrown",
    "salmon",
    "sandybrown",
    "seagreen",
    "seashell",
    "sienna",
    "silver",
    "skyblue",
    "slateblue",
    "slategray",
    "slategrey",
    "snow",
    "springgreen",
    "steelblue",
    "tan",
    "teal",
    "thistle",
    "tomato",
    "turquoise",
    "violet",
    "wheat",
    "white",
    "whitesmoke",
    "yellow",
    "yellowgreen",
    "transparent",
    "currentcolor",
];

const CSS_COLOR_FUNCTIONS: &[&str] = &[
    "rgb(", "rgba(", "hsl(", "hsla(", "hwb(", "lab(", "lch(", "oklab(", "oklch(", "color(",
];

/// Check that a bundle slug can safely be rendered in a brand-compliant SVG badge.
///
/// # Errors
///
/// Returns `Err` if `slug` is blank, contains `#`, contains standalone `"proven"`, or contains any CSS named color token.
pub fn validate_badge_slug(slug: &str) -> Result<(), String> {
    if slug.trim().is_empty() {
        return Err("VERIFY.toml `slug` must be non-empty".to_string());
    }
    if slug.contains('#') {
        return Err("VERIFY.toml `slug` must not contain `#`".to_string());
    }
    if crate::manifest::contains_banned_proven_word(slug) {
        return Err("VERIFY.toml `slug` contains forbidden word `proven`".to_string());
    }
    let lower = slug.to_ascii_lowercase();
    if let Some(color_word) = lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .find(|w| CSS_COLOR_NAMES.contains(w))
    {
        return Err(format!(
            "VERIFY.toml `slug` `{slug}` contains CSS color word `{color_word}` incompatible with SVG badges"
        ));
    }
    Ok(())
}

fn decode_numeric_entity(bytes: &[u8], start: usize) -> Option<(char, usize)> {
    let mut idx = start + 2;
    let is_hex = matches!(bytes.get(idx), Some(b'x' | b'X'));
    if is_hex {
        idx += 1;
    }
    let digits_start = idx;
    let radix = if is_hex { 16 } else { 10 };
    while let Some(&b) = bytes.get(idx) {
        if !char::from(b).is_digit(radix) {
            break;
        }
        idx += 1;
    }
    if idx == digits_start {
        return None;
    }
    let digits = std::str::from_utf8(&bytes[digits_start..idx]).ok()?;
    let code = u32::from_str_radix(digits, radix).ok()?;
    if bytes.get(idx) == Some(&b';') {
        idx += 1;
    }
    char::from_u32(code).map(|ch| (ch, idx))
}

fn decode_named_entity(rest: &[u8], start: usize) -> Option<(char, usize)> {
    const NAMED: &[(&[u8], char)] = &[(b"colon;", ':'), (b"newline;", '\n'), (b"tab;", '\t')];
    for &(name, ch) in NAMED {
        if rest.len() >= name.len() && rest[..name.len()].eq_ignore_ascii_case(name) {
            return Some((ch, start + 1 + name.len()));
        }
    }
    None
}

fn decode_html_entity(bytes: &[u8], start: usize) -> Option<(char, usize)> {
    if bytes.get(start) != Some(&b'&') {
        return None;
    }
    if bytes.get(start + 1) == Some(&b'#') {
        return decode_numeric_entity(bytes, start);
    }
    decode_named_entity(&bytes[start + 1..], start)
}

/// Compact ASCII whitespace/control bytes and decode numeric + `&colon;`/`&newline;`/`&tab;` entities lowercased.
#[must_use]
pub fn compact_lowercase_entities(markup: &str) -> String {
    let bytes = markup.as_bytes();
    let mut out = String::with_capacity(markup.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let (ch_opt, next) = match decode_html_entity(bytes, i) {
            Some((ch, nxt)) => (Some(ch), nxt),
            None => (Some(char::from(bytes[i])), i + 1),
        };
        if let Some(ch) = ch_opt.filter(|c| !c.is_ascii_whitespace() && !c.is_ascii_control()) {
            out.push(ch.to_ascii_lowercase());
        }
        i = next;
    }
    out
}

/// Parsed quote value state for an HTML/SVG tag attribute.
#[derive(Debug, Clone, Copy)]
pub enum AttrValue<'a> {
    Bool,
    Unquoted,
    UnclosedQuote,
    Quoted(&'a str),
}

fn skip_ws_bytes(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn read_quoted_value<'a>(markup: &'a str, bytes: &[u8], i: usize) -> (AttrValue<'a>, usize) {
    let q = bytes[i];
    let vs = i + 1;
    let mut end = vs;
    while end < bytes.len() && bytes[end] != q {
        end += 1;
    }
    if end >= bytes.len() {
        (AttrValue::UnclosedQuote, end)
    } else {
        (AttrValue::Quoted(&markup[vs..end]), end + 1)
    }
}

/// Scan the next `name[=value]` attribute inside a tag body before `>`.
#[must_use]
pub fn next_tag_attribute<'a>(
    markup: &'a str,
    bytes: &[u8],
    pos: &mut usize,
) -> Option<(&'a str, AttrValue<'a>)> {
    let mut i = *pos;
    while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
        i += 1;
    }
    if i >= bytes.len() || bytes[i] == b'>' {
        *pos = i;
        return None;
    }
    let attr_start = i;
    while i < bytes.len()
        && !bytes[i].is_ascii_whitespace()
        && !matches!(bytes[i], b'=' | b'>' | b'/')
    {
        i += 1;
    }
    let attr = &markup[attr_start..i];
    let look = skip_ws_bytes(bytes, i);
    if bytes.get(look) != Some(&b'=') {
        *pos = look;
        return Some((attr, AttrValue::Bool));
    }
    i = skip_ws_bytes(bytes, look + 1);
    let val = if matches!(bytes.get(i), Some(b'"' | b'\'')) {
        let (v, next) = read_quoted_value(markup, bytes, i);
        *pos = next;
        v
    } else {
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && !matches!(bytes[i], b'>' | b'/')
        {
            i += 1;
        }
        *pos = i;
        AttrValue::Unquoted
    };
    Some((attr, val))
}

fn scan_tag_for_event_attr(markup: &str, bytes: &[u8], pos: &mut usize) -> bool {
    let mut i = *pos;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() && !matches!(bytes[i], b'>' | b'/') {
        i += 1;
    }
    while let Some((attr, val)) = next_tag_attribute(markup, bytes, &mut i) {
        if !matches!(val, AttrValue::Bool) {
            let low = attr.to_ascii_lowercase();
            if low == "srcdoc" || (low.starts_with("on") && low.len() >= 3) {
                *pos = i;
                return true;
            }
        }
    }
    *pos = i;
    false
}

/// Returns `true` iff any HTML/SVG `<tag ...>` attribute starts with an `on*=` event handler or `srcdoc=`.
#[must_use]
pub fn has_inline_event_or_srcdoc(markup: &str) -> bool {
    let bytes = markup.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'<' {
            i += 1;
            continue;
        }
        i += 1;
        if scan_tag_for_event_attr(markup, bytes, &mut i) {
            return true;
        }
    }
    false
}

fn check_svg_active_markup(svg: &str, lower: &str) -> Result<(), String> {
    for forbidden_tag in [
        "<script",
        "javascript:",
        "<foreignobject",
        "<animate",
        "<set",
    ] {
        if lower.contains(forbidden_tag) {
            return Err(format!(
                "SVG contains forbidden active element `{forbidden_tag}`"
            ));
        }
    }
    if has_inline_event_or_srcdoc(svg) {
        return Err("SVG contains forbidden inline event handler attribute".to_string());
    }
    let compacted = compact_lowercase_entities(svg);
    for scheme in ["javascript:", "vbscript:", "data:text/javascript"] {
        if compacted.contains(scheme) {
            return Err(format!("SVG contains forbidden `{scheme}` URI"));
        }
    }
    Ok(())
}

fn check_svg_palette_hex(lower: &str, theme: BadgeTheme) -> Result<(), String> {
    let palette = theme.tokens();
    let allowed = [
        palette.bg,
        palette.surface,
        palette.border,
        palette.text,
        palette.accent,
        palette.pass,
        palette.fail,
    ];
    for (idx, _) in lower.match_indices('#') {
        let hex: String = lower[idx + 1..]
            .chars()
            .take_while(char::is_ascii_hexdigit)
            .collect();
        if hex.is_empty() {
            continue;
        }
        let lit = format!("#{hex}");
        if !allowed.contains(&lit.as_str()) {
            return Err(format!("SVG uses non-palette color `{lit}`"));
        }
    }
    Ok(())
}

/// Validate rendered SVG byte budget, active-content exclusion, and CSS color-word/token compliance.
///
/// # Errors
///
/// Returns `Err` if SVG exceeds 3,000 bytes, contains active SVG tags, CSS color functions/names,
/// `"proven"`, or non-palette hex colors.
pub fn check_svg_brand_safety(svg: &str, theme: BadgeTheme) -> Result<(), String> {
    if svg.len() > 3_000 {
        return Err(format!(
            "SVG badge exceeds 3000 byte cap ({} bytes)",
            svg.len()
        ));
    }
    let lower = svg.to_ascii_lowercase();
    check_svg_active_markup(svg, &lower)?;
    if crate::manifest::contains_banned_proven_word(&lower) {
        return Err("SVG contains forbidden word `proven`".to_string());
    }
    if let Some(fn_name) = CSS_COLOR_FUNCTIONS
        .iter()
        .copied()
        .find(|f| lower.contains(*f))
    {
        return Err(format!("SVG contains forbidden CSS function `{fn_name}`"));
    }
    if let Some(color_word) = lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .find(|w| CSS_COLOR_NAMES.contains(w))
    {
        return Err(format!("SVG contains CSS named color `{color_word}`"));
    }
    check_svg_palette_hex(&lower, theme)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_and_validates_obsidian_and_midnight_and_escapes_script_injection() {
        for theme in [BadgeTheme::Obsidian, BadgeTheme::Midnight] {
            for passed in [true, false] {
                let svg = render_badge(&BadgeInput {
                    slug: "sim-core",
                    grade: if passed { Grade::APlus } else { Grade::F },
                    score: if passed { 100 } else { 0 },
                    proof_tier: "L3",
                    passed,
                    theme,
                });
                assert!(svg.len() <= 3_000);
                check_svg_brand_safety(&svg, theme).expect("brand safe");
            }
        }

        // Mutant 8: XSS slug escaped safely with zero raw <script> and zero CSS color words
        let evil = render_badge(&BadgeInput {
            slug: "<script>alert(1)&\"'\"</script>",
            grade: Grade::B,
            score: 80,
            proof_tier: "L2",
            passed: true,
            theme: BadgeTheme::Obsidian,
        });
        assert!(!evil.contains("<script"));
        assert!(evil.contains("&lt;script&gt;alert(1)&amp;&quot;&apos;&quot;&lt;/script&gt;"));
        check_svg_brand_safety(&evil, BadgeTheme::Obsidian).expect("escaped slug safe");

        assert!(check_svg_brand_safety(&"x".repeat(3001), BadgeTheme::Obsidian).is_err());
        assert!(
            check_svg_brand_safety("<svg><script></script></svg>", BadgeTheme::Obsidian).is_err()
        );
        assert!(check_svg_brand_safety("<svg>proven</svg>", BadgeTheme::Obsidian).is_err());
        assert!(
            check_svg_brand_safety("<svg fill=\"rgb(0,0,0)\"/>", BadgeTheme::Obsidian).is_err()
        );
        assert!(check_svg_brand_safety("<svg fill=\"navy\"/>", BadgeTheme::Obsidian).is_err());
        assert!(check_svg_brand_safety("<svg fill=\"#123456\"/>", BadgeTheme::Obsidian).is_err());
        assert!(check_svg_brand_safety("<svg>#;</svg>", BadgeTheme::Obsidian).is_ok());
        assert!(
            check_svg_brand_safety("<svg onload=\"alert(1)\"/>", BadgeTheme::Obsidian).is_err()
        );
        assert!(check_svg_brand_safety("<svg/onload=alert(1)>", BadgeTheme::Obsidian).is_err());
        assert!(check_svg_brand_safety(
            "<svg><a href=\"java&Tab;script&colon;alert(1)\">x</a></svg>",
            BadgeTheme::Obsidian
        )
        .is_err());
        assert!(check_svg_brand_safety("<svg><!-- no close", BadgeTheme::Obsidian).is_ok());
        assert!(check_svg_brand_safety("<svg fill = \"#0a0a0a\"/>", BadgeTheme::Obsidian).is_ok());
        assert!(validate_badge_slug("ok-sim").is_ok());
        assert!(validate_badge_slug("  ").is_err());
        assert!(validate_badge_slug("a#b").is_err());
        assert!(validate_badge_slug("proven-sim").is_err());
        assert!(validate_badge_slug("red-black-tree").is_err());
    }
}
