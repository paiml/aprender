//! Accessibility validation for games.
//!
//! Per spec Section 6.3: "Automated a11y testing for games."
//!
//! This module provides tools for validating accessibility compliance:
//! - Color contrast analysis (WCAG 2.1 AA)
//! - Focus indicator detection
//! - Reduced motion preference handling
//! - Screen reader compatibility

use crate::result::{ProbarError, ProbarResult};
use std::sync::OnceLock;

/// Minimum contrast ratio for normal text (WCAG 2.1 AA)
pub const MIN_CONTRAST_NORMAL: f32 = 4.5;

/// Minimum contrast ratio for large text (WCAG 2.1 AA)
pub const MIN_CONTRAST_LARGE: f32 = 3.0;

/// Minimum contrast ratio for UI components (WCAG 2.1 AA)
pub const MIN_CONTRAST_UI: f32 = 3.0;
/// Minimum interactive target size in CSS px (WCAG 2.5.8 AA).
pub const MIN_TARGET_SIZE_CSS_PX: f32 = 24.0;

/// Minimum character length for `<meta name="description">` (#7556).
pub const SEO_META_DESC_MIN_LEN: usize = 50;
/// Maximum character length for `<meta name="description">` (#7556).
pub const SEO_META_DESC_MAX_LEN: usize = 160;
/// Documented SEO audit weights summing to 100 (#7556).
pub const SEO_AUDIT_WEIGHTS: [(&str, u8); 6] = [
    ("title-present", 20),
    ("meta-description", 20),
    ("single-h1", 15),
    ("html-lang", 15),
    ("viewport-meta", 15),
    ("image-alts", 15),
];
/// Accessibility category weight in the combined score (sums with `SEO_CATEGORY_WEIGHT` to 100).
pub const ACCESSIBILITY_CATEGORY_WEIGHT: u8 = 50;
/// SEO category weight in the combined score (sums with `ACCESSIBILITY_CATEGORY_WEIGHT` to 100).
pub const SEO_CATEGORY_WEIGHT: u8 = 50;

/// Color represented as RGB values
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Color {
    /// Red component (0-255)
    pub r: u8,
    /// Green component (0-255)
    pub g: u8,
    /// Blue component (0-255)
    pub b: u8,
}

impl Color {
    /// Create a new color
    #[must_use]
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    /// Create from hex value (e.g., 0xFF5500)
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn from_hex(hex: u32) -> Self {
        Self {
            r: ((hex >> 16) & 0xFF) as u8,
            g: ((hex >> 8) & 0xFF) as u8,
            b: (hex & 0xFF) as u8,
        }
    }

    /// Get the relative luminance (per WCAG 2.1)
    #[must_use]
    pub fn relative_luminance(&self) -> f32 {
        // Convert to sRGB
        let r = srgb_to_linear(f32::from(self.r) / 255.0);
        let g = srgb_to_linear(f32::from(self.g) / 255.0);
        let b = srgb_to_linear(f32::from(self.b) / 255.0);

        // Calculate luminance
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    /// Calculate contrast ratio with another color
    #[must_use]
    pub fn contrast_ratio(&self, other: &Self) -> f32 {
        let l1 = self.relative_luminance();
        let l2 = other.relative_luminance();

        let lighter = l1.max(l2);
        let darker = l1.min(l2);

        (lighter + 0.05) / (darker + 0.05)
    }

    /// Check if contrast meets WCAG AA for normal text
    #[must_use]
    pub fn meets_wcag_aa_normal(&self, other: &Self) -> bool {
        self.contrast_ratio(other) >= MIN_CONTRAST_NORMAL
    }

    /// Check if contrast meets WCAG AA for large text
    #[must_use]
    pub fn meets_wcag_aa_large(&self, other: &Self) -> bool {
        self.contrast_ratio(other) >= MIN_CONTRAST_LARGE
    }

    /// Check if contrast meets WCAG AA for UI components
    #[must_use]
    pub fn meets_wcag_aa_ui(&self, other: &Self) -> bool {
        self.contrast_ratio(other) >= MIN_CONTRAST_UI
    }
}

/// Convert sRGB to linear RGB (per WCAG 2.1)
fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.03928 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// Results of a contrast analysis
#[derive(Debug, Clone)]
pub struct ContrastAnalysis {
    /// Minimum contrast ratio found
    pub min_ratio: f32,
    /// Maximum contrast ratio found
    pub max_ratio: f32,
    /// Average contrast ratio
    pub avg_ratio: f32,
    /// Number of color pairs analyzed
    pub pairs_analyzed: usize,
    /// Color pairs that fail WCAG AA
    pub failing_pairs: Vec<ContrastPair>,
    /// Whether the analysis passes WCAG AA
    pub passes_wcag_aa: bool,
}

impl ContrastAnalysis {
    /// Create an empty analysis
    #[must_use]
    pub fn empty() -> Self {
        Self {
            min_ratio: f32::MAX,
            max_ratio: 0.0,
            avg_ratio: 0.0,
            pairs_analyzed: 0,
            failing_pairs: Vec::new(),
            passes_wcag_aa: true,
        }
    }

    /// Add a color pair to the analysis
    pub fn add_pair(&mut self, foreground: Color, background: Color, context: impl Into<String>) {
        let ratio = foreground.contrast_ratio(&background);
        self.pairs_analyzed += 1;

        self.min_ratio = self.min_ratio.min(ratio);
        self.max_ratio = self.max_ratio.max(ratio);

        // Rolling average
        self.avg_ratio = self.avg_ratio + (ratio - self.avg_ratio) / (self.pairs_analyzed as f32);

        // Check WCAG AA
        if ratio < MIN_CONTRAST_NORMAL {
            self.passes_wcag_aa = false;
            self.failing_pairs.push(ContrastPair {
                foreground,
                background,
                ratio,
                context: context.into(),
            });
        }
    }
}

/// A pair of colors with their contrast ratio
#[derive(Debug, Clone)]
pub struct ContrastPair {
    /// Foreground color
    pub foreground: Color,
    /// Background color
    pub background: Color,
    /// Contrast ratio between them
    pub ratio: f32,
    /// Context where this pair was found
    pub context: String,
}

/// Configuration for accessibility validation
#[derive(Debug, Clone)]
pub struct AccessibilityConfig {
    /// Check color contrast
    pub check_contrast: bool,
    /// Check focus indicators
    pub check_focus: bool,
    /// Check reduced motion
    pub check_reduced_motion: bool,
    /// Check keyboard navigation
    pub check_keyboard: bool,
    /// Minimum contrast ratio for text
    pub min_contrast_text: f32,
    /// Minimum contrast ratio for UI
    pub min_contrast_ui: f32,
}

impl Default for AccessibilityConfig {
    fn default() -> Self {
        Self {
            check_contrast: true,
            check_focus: true,
            check_reduced_motion: true,
            check_keyboard: true,
            min_contrast_text: MIN_CONTRAST_NORMAL,
            min_contrast_ui: MIN_CONTRAST_UI,
        }
    }
}

/// Result of an accessibility audit
///
/// Construct via [`AccessibilityAudit::new`] or [`AccessibilityValidator::audit`].
/// Callers that populate public fields manually without calling `check_*` or
/// [`AccessibilityAudit::add_issue`] should call [`AccessibilityAudit::mark_measured`]
/// so [`CategoryScores::from_audits`] treats the audit as measured.
#[derive(Debug, Clone)]
pub struct AccessibilityAudit {
    /// Contrast analysis results
    pub contrast: ContrastAnalysis,
    /// Whether focus indicators are present
    pub has_focus_indicators: bool,
    /// Whether reduced motion is respected
    pub respects_reduced_motion: bool,
    /// Keyboard navigation issues
    pub keyboard_issues: Vec<KeyboardIssue>,
    /// Overall accessibility score (0-100)
    pub score: u8,
    /// Issues found
    pub issues: Vec<AccessibilityIssue>,
    /// True once at least one accessibility check or finding has been recorded.
    measured: bool,
}

impl AccessibilityAudit {
    /// Create a new empty audit
    #[must_use]
    pub fn new() -> Self {
        Self {
            contrast: ContrastAnalysis::empty(),
            has_focus_indicators: true,
            respects_reduced_motion: true,
            keyboard_issues: Vec::new(),
            score: 100,
            issues: Vec::new(),
            measured: false,
        }
    }

    /// Mark this audit as having executed at least one accessibility check.
    ///
    /// Needed when populating public fields directly instead of calling
    /// `check_*`, [`Self::add_issue`], or [`AccessibilityValidator::audit`].
    pub fn mark_measured(&mut self) {
        self.measured = true;
    }

    /// Whether at least one accessibility check or finding has been recorded.
    #[must_use]
    pub fn is_measured(&self) -> bool {
        self.measured
            || !self.issues.is_empty()
            || self.contrast.pairs_analyzed > 0
            || !self.has_focus_indicators
            || !self.respects_reduced_motion
            || !self.keyboard_issues.is_empty()
    }

    /// Check if the audit passes
    #[must_use]
    pub fn passes(&self) -> bool {
        self.issues.is_empty() && self.score >= 80
    }

    /// Check markup for accessible names/labels (WCAG 1.1.1, 4.1.2) and
    /// heading order (WCAG 1.3.1). Slice 1 of the axe-parity rules (#7555).
    pub fn check_markup(&mut self, html: &str) {
        self.measured = true;
        let mut found = Vec::new();
        let tags = scan_tags(html);
        markup_void_issues(&tags, &mut found);
        markup_name_issues(html, &tags, &mut found);
        markup_heading_issues(&tags, &mut found);
        for issue in found {
            self.add_issue(issue);
        }
    }

    /// Check interactive target sizes against the WCAG 2.5.8 AA minimum
    /// (24x24 CSS px, `MIN_TARGET_SIZE_CSS_PX`). Each entry is
    /// `(width, height, context)`. One Major issue is recorded per target
    /// that is below the minimum in either dimension. Non-finite sizes
    /// (`NaN`, `±inf`) are refused. Slice of #7889 / #7904.
    pub fn check_target_size(&mut self, targets: &[(f32, f32, &str)]) {
        if !targets.is_empty() {
            self.measured = true;
        }
        for (width, height, context) in targets {
            let valid = width.is_finite()
                && height.is_finite()
                && *width >= MIN_TARGET_SIZE_CSS_PX
                && *height >= MIN_TARGET_SIZE_CSS_PX;
            if !valid {
                self.add_issue(
                    AccessibilityIssue::new(
                        "2.5.8",
                        format!("Target size {width}x{height} CSS px is below the 24x24 minimum"),
                        Severity::Major,
                    )
                    .with_context(*context)
                    .with_fix("Make the interactive target at least 24x24 CSS px"),
                );
            }
        }
    }

    /// Check a page for exactly one `main` landmark (`<main>` or
    /// `role="main"`). No main landmark is a WCAG 2.4.1 bypass-blocks failure;
    /// more than one is a WCAG 1.3.1 structure failure. Slice of #7889.
    pub fn check_landmarks(&mut self, html: &str) {
        self.measured = true;
        let tags = scan_tags(html);
        let mains = tags
            .iter()
            .filter(|t| !t.closing)
            .filter(|t| {
                t.name.eq_ignore_ascii_case("main")
                    || markup_attr(t.attrs, "role")
                        .is_some_and(|r| r.trim().eq_ignore_ascii_case("main"))
            })
            .count();
        match mains {
            0 => self.add_issue(
                AccessibilityIssue::new("2.4.1", "Page has no main landmark", Severity::Major)
                    .with_fix("Wrap the primary content in a <main> element"),
            ),
            1 => {}
            n => self.add_issue(
                AccessibilityIssue::new(
                    "1.3.1",
                    format!("Page has {n} main landmarks; expected one"),
                    Severity::Major,
                )
                .with_fix("Keep a single <main> element per page"),
            ),
        }
    }

    /// Check that no element sets a positive `tabindex`. A positive value
    /// reorders the tab sequence away from document order (WCAG 2.4.3 focus
    /// order). `0` and `-1` are allowed. One Major issue per offending element.
    /// Slice of #7889.
    pub fn check_focus_order(&mut self, html: &str) {
        self.measured = true;
        let tags = scan_tags(html);
        let mut found = Vec::new();
        for t in tags.iter().filter(|t| !t.closing) {
            let Some(raw) = markup_attr(t.attrs, "tabindex") else {
                continue;
            };
            if raw.trim().parse::<i32>().is_ok_and(|v| v > 0) {
                found.push(
                    AccessibilityIssue::new(
                        "2.4.3",
                        format!("Positive tabindex=\"{}\" breaks focus order", raw.trim()),
                        Severity::Major,
                    )
                    .with_context(format!("<{}>", t.name))
                    .with_fix("Use tabindex=\"0\" or rely on document order"),
                );
            }
        }
        for issue in found {
            self.add_issue(issue);
        }
    }

    /// Check foreground/background pairs against the WCAG 1.4.3 normal-text
    /// floor (`MIN_CONTRAST_NORMAL`). One Major issue is recorded per failing
    /// pair, carrying that pair's context. Slice of #7889.
    pub fn check_contrast(&mut self, pairs: &[(Color, Color, &str)]) {
        if !pairs.is_empty() {
            self.measured = true;
        }
        for (fg, bg, context) in pairs {
            let before = self.contrast.failing_pairs.len();
            self.contrast.add_pair(*fg, *bg, *context);
            if self.contrast.failing_pairs.len() > before {
                self.add_issue(
                    AccessibilityIssue::new(
                        "1.4.3",
                        "Text contrast is below the WCAG AA minimum",
                        Severity::Major,
                    )
                    .with_context(*context)
                    .with_fix("Increase contrast ratio to at least 4.5:1 for normal text"),
                );
            }
        }
    }

    /// Add an issue
    pub fn add_issue(&mut self, issue: AccessibilityIssue) {
        self.measured = true;
        // Deduct points based on severity
        self.score = self
            .score
            .saturating_sub(severity_deduction(issue.severity));
        self.issues.push(issue);
    }
}

fn severity_deduction(severity: Severity) -> u8 {
    match severity {
        Severity::Critical => 30,
        Severity::Major => 20,
        Severity::Minor => 10,
        Severity::Info => 0,
    }
}

fn a11y_score_from_issues(issues: &[AccessibilityIssue]) -> u8 {
    issues.iter().fold(100u8, |score, issue| {
        score.saturating_sub(severity_deduction(issue.severity))
    })
}

type CharIt<'a> = std::iter::Peekable<std::str::CharIndices<'a>>;

fn skip_while(it: &mut CharIt<'_>, f: impl Fn(char) -> bool) {
    while it.next_if(|&(_, c)| f(c)).is_some() {}
}

/// Token starting at byte `start`, ending before whitespace or any char in `stops`.
fn read_token<'a>(text: &'a str, start: usize, it: &mut CharIt<'_>, stops: &str) -> &'a str {
    let mut end = start;
    while let Some((i, c)) = it.next_if(|&(_, c)| !c.is_whitespace() && !stops.contains(c)) {
        end = i + c.len_utf8();
    }
    &text[start..end]
}

fn skip_attr_sep(it: &mut CharIt<'_>) -> bool {
    let mut last_slash = false;
    while let Some((_, c)) = it.next_if(|&(_, c)| c.is_whitespace() || c == '/') {
        last_slash = c == '/';
    }
    last_slash
}

/// Optional `= value` after a name; empty when valueless. A quote opens a
/// quoted value only here, right after `=`.
fn read_attr_value(it: &mut CharIt<'_>) -> String {
    skip_while(it, char::is_whitespace);
    if it.next_if(|&(_, c)| c == '=').is_none() {
        return String::new();
    }
    skip_while(it, char::is_whitespace);
    let mut value = String::new();
    if let Some((_, q)) = it.next_if(|&(_, c)| c == '"' || c == '\'') {
        for (_, c) in it.by_ref() {
            if c == q {
                break;
            }
            value.push(c);
        }
    } else {
        read_unquoted(it, &mut value);
    }
    value
}

/// Unquoted value: runs to whitespace or `>` (apostrophes, quotes, and `/`
/// are ordinary characters per HTML5 §13.2.5.38).
fn read_unquoted(it: &mut CharIt<'_>, value: &mut String) {
    while let Some(&(_, c)) = it.peek() {
        if c.is_whitespace() || c == '>' {
            break;
        }
        value.push(c);
        it.next();
    }
}

/// One step of the attribute tokenizer.
enum AttrStep<'a> {
    Attr(&'a str, String),
    /// Reached the `>` that ends the tag (not consumed); `bool` is whether
    /// a standalone `/` immediately preceded `>`.
    Close(bool),
    /// Ran out of text (an unterminated quote, or no `>`).
    Eof,
}

/// The one attribute tokenizer: name, then `=` and a double-quoted,
/// single-quoted or bare value. Every check reads attributes through it.
fn next_attr<'a>(attrs: &'a str, it: &mut CharIt<'_>) -> AttrStep<'a> {
    loop {
        let last_slash = skip_attr_sep(it);
        let Some(&(start, c)) = it.peek() else {
            return AttrStep::Eof;
        };
        if c == '>' {
            return AttrStep::Close(last_slash);
        }
        let name = read_token(attrs, start, it, "=/>");
        if name.is_empty() {
            it.next(); // stray `=`: guarantee progress
            continue;
        }
        return AttrStep::Attr(name, read_attr_value(it));
    }
}

/// Value of an HTML attribute (empty string when valueless), if present.
/// A name inside another attribute's quoted value never matches.
fn markup_attr(attrs: &str, name: &str) -> Option<String> {
    let mut it = attrs.char_indices().peekable();
    while let AttrStep::Attr(n, v) = next_attr(attrs, &mut it) {
        if n.eq_ignore_ascii_case(name) {
            return Some(v);
        }
    }
    None
}

/// A tag found by `scan_tags`. `attrs` is the text between the name and `>`.
struct Tag<'a> {
    name: String,
    attrs: &'a str,
    text: &'a str,
    start: usize,
    end: usize,
    closing: bool,
    self_closing: bool,
    in_foreign: bool,
}

/// Scan a tag's attributes up to `>`, returning `Some(self_closing)` per HTML5
/// rules (`/` inside an unquoted attribute value is consumed by `read_unquoted`,
/// so `Close(true)` occurs only for a standalone `/` immediately before `>`),
/// or `None` on EOF.
fn scan_tag_attrs(html: &str, it: &mut CharIt<'_>) -> Option<bool> {
    loop {
        match next_attr(html, it) {
            AttrStep::Attr(..) => {}
            AttrStep::Eof => return None,
            AttrStep::Close(last_slash) => return Some(last_slash),
        }
    }
}

/// Read one tag whose `<` is at `start`; `it` is just after the `<`.
fn read_tag<'a>(html: &'a str, start: usize, it: &mut CharIt<'_>) -> Option<Tag<'a>> {
    let closing = it.next_if(|&(_, c)| c == '/').is_some();
    let &(ns, c) = it.peek()?;
    if !c.is_ascii_alphabetic() {
        return None;
    }
    let name = read_token(html, ns, it, "/>").to_ascii_lowercase();
    let attrs_start = it.peek().map_or(html.len(), |&(i, _)| i);
    let self_close = scan_tag_attrs(html, it)?;
    let gt = it.next()?.0;
    let attrs = &html[attrs_start..gt];
    Some(Tag {
        name,
        attrs,
        text: &html[start..=gt],
        start,
        end: gt + 1,
        closing,
        self_closing: !closing && self_close,
        in_foreign: false,
    })
}

fn comment_terminator_len(bytes: &[u8], i: usize) -> Option<usize> {
    if bytes.get(i..i + 3) == Some(b"-->") {
        Some(3)
    } else if bytes.get(i..i + 4) == Some(b"--!>") {
        Some(4)
    } else {
        None
    }
}

/// If `html[start..]` begins an HTML comment (`<!--`), return the byte offset
/// immediately after the comment end per HTML5 §13.2.5.42–50 (`<!-->`, `<!--->`,
/// `-->`, `--!>`, or EOF when unterminated). Single forward scan: O(comment_len)
/// for both `-->` and `--!>` endings.
fn comment_end(html: &str, start: usize) -> Option<usize> {
    let rest = html[start..].strip_prefix("<!--")?;
    let body = start + 4;
    if rest.starts_with('>') {
        return Some(body + 1);
    }
    if rest.starts_with("->") {
        return Some(body + 2);
    }
    let bytes = rest.as_bytes();
    let end = (0..bytes.len())
        .find_map(|i| comment_terminator_len(bytes, i).map(|len| i + len))
        .unwrap_or(bytes.len());
    Some(body + end)
}

fn is_raw_text_close(bytes: &[u8], i: usize, needle: &[u8]) -> bool {
    let end = i + 2 + needle.len();
    end < bytes.len()
        && bytes[i] == b'<'
        && bytes[i + 1] == b'/'
        && bytes[i + 2..end].eq_ignore_ascii_case(needle)
        && matches!(
            bytes[end],
            b'>' | b'/' | b' ' | b'\t' | b'\n' | b'\r' | 0x0c
        )
}

/// Byte offset of the matching end tag for an HTML5 raw-text / RCDATA element
/// (`<script>`, `<style>`, `<textarea>`, `<title>`, `<xmp>`, `<iframe>`,
/// `<noembed>`, `<noframes>`; HTML5 §13.2.5.12–13), or `html.len()` if unclosed.
fn raw_text_end(html: &str, start: usize, tag_name: &str) -> usize {
    let bytes = html.as_bytes();
    let needle = tag_name.as_bytes();
    (start..bytes.len())
        .find(|&i| is_raw_text_close(bytes, i, needle))
        .unwrap_or(html.len())
}

fn skip_until_byte(it: &mut std::iter::Peekable<std::str::CharIndices<'_>>, target: usize) {
    while it.next_if(|&(j, _)| j < target).is_some() {}
}

fn is_raw_text_opener(tag: &Tag<'_>, in_foreign: bool) -> bool {
    !tag.closing
        && !in_foreign
        && matches!(
            tag.name.as_str(),
            "script" | "style" | "textarea" | "title" | "xmp" | "iframe" | "noembed" | "noframes"
        )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ForeignFrame {
    Foreign(&'static str),
    ForeignTemplate,
    HtmlPoint(&'static str),
}

fn foreign_root_name(name: &str) -> Option<&'static str> {
    match name {
        "svg" => Some("svg"),
        "math" => Some("math"),
        _ => None,
    }
}

/// HTML5 §13.2.6.5 HTML / MathML text integration points inside `<svg>`/`<math>`.
const HTML_INTEGRATION_POINTS: &[(&str, &str)] = &[
    ("svg", "foreignobject"),
    ("svg", "desc"),
    ("svg", "title"),
    ("math", "mi"),
    ("math", "mo"),
    ("math", "mn"),
    ("math", "ms"),
    ("math", "mtext"),
    ("math", "annotation-xml"),
];

fn html_integration_point(foreign_ns: &str, name: &str) -> Option<&'static str> {
    HTML_INTEGRATION_POINTS
        .iter()
        .find_map(|&(ns, tag)| (ns == foreign_ns && tag == name).then_some(tag))
}

/// HTML5 §13.2.6.5 "in foreign content" breakout start tags.
const FOREIGN_BREAKOUT_TAGS: &[&str] = &[
    "b",
    "big",
    "blockquote",
    "body",
    "br",
    "center",
    "code",
    "dd",
    "div",
    "dl",
    "dt",
    "em",
    "embed",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "head",
    "hr",
    "i",
    "img",
    "li",
    "listing",
    "menu",
    "meta",
    "nobr",
    "ol",
    "p",
    "pre",
    "ruby",
    "s",
    "small",
    "span",
    "strong",
    "strike",
    "sub",
    "sup",
    "table",
    "tt",
    "u",
    "ul",
    "var",
];

fn is_foreign_breakout(name: &str) -> bool {
    FOREIGN_BREAKOUT_TAGS.contains(&name)
}

fn current_foreign_ns(stack: &[ForeignFrame]) -> Option<&'static str> {
    for frame in stack.iter().rev() {
        match frame {
            ForeignFrame::Foreign(ns) => return Some(ns),
            ForeignFrame::ForeignTemplate => {}
            ForeignFrame::HtmlPoint(_) => return None,
        }
    }
    None
}

fn pop_to_foreign(stack: &mut Vec<ForeignFrame>, target: &str) {
    if let Some(pos) = stack
        .iter()
        .rposition(|f| matches!(f, ForeignFrame::Foreign(ns) if *ns == target))
    {
        stack.truncate(pos);
    }
}

fn track_foreign_close(
    tag: &mut Tag<'_>,
    foreign_stack: &mut Vec<ForeignFrame>,
    template_stacks: &mut Vec<usize>,
) {
    if tag.name == "template" {
        if matches!(foreign_stack.last(), Some(ForeignFrame::ForeignTemplate)) {
            foreign_stack.pop();
            tag.in_foreign = true;
            return;
        }
        if let Some(saved_len) = template_stacks.pop() {
            foreign_stack.truncate(saved_len);
            tag.in_foreign = false;
            return;
        }
    }
    if let Some(root) = foreign_root_name(&tag.name) {
        pop_to_foreign(foreign_stack, root);
    }
    tag.in_foreign = current_foreign_ns(foreign_stack).is_some();
}

fn track_foreign_tag(
    tag: &mut Tag<'_>,
    foreign_stack: &mut Vec<ForeignFrame>,
    template_stacks: &mut Vec<usize>,
    ns: &str,
) {
    if !tag.closing && is_foreign_breakout(&tag.name) {
        while matches!(
            foreign_stack.last(),
            Some(ForeignFrame::Foreign(_) | ForeignFrame::ForeignTemplate)
        ) {
            foreign_stack.pop();
        }
        tag.in_foreign = false;
        return;
    }
    if tag.closing {
        track_foreign_close(tag, foreign_stack, template_stacks);
        return;
    }
    tag.in_foreign = true;
    if tag.self_closing {
        return;
    }
    if tag.name == "template" {
        foreign_stack.push(ForeignFrame::ForeignTemplate);
    } else if let Some(pt) = html_integration_point(ns, &tag.name) {
        foreign_stack.push(ForeignFrame::HtmlPoint(pt));
    } else if let Some(root) = foreign_root_name(&tag.name) {
        foreign_stack.push(ForeignFrame::Foreign(root));
    }
}

fn track_html_tag(
    tag: &mut Tag<'_>,
    foreign_stack: &mut Vec<ForeignFrame>,
    template_stacks: &mut Vec<usize>,
) -> bool {
    if tag.name == "template" {
        if tag.closing {
            if let Some(saved_len) = template_stacks.pop() {
                foreign_stack.truncate(saved_len);
                tag.in_foreign = false;
                return false;
            }
            tag.in_foreign = false;
            return true;
        }
        template_stacks.push(foreign_stack.len());
        tag.in_foreign = false;
        return false;
    }
    if tag.closing {
        if matches!(foreign_stack.last(), Some(ForeignFrame::HtmlPoint(pt)) if *pt == tag.name) {
            foreign_stack.pop();
            tag.in_foreign = false;
        } else if let Some(root) = foreign_root_name(&tag.name) {
            pop_to_foreign(foreign_stack, root);
            tag.in_foreign = current_foreign_ns(foreign_stack).is_some();
        } else {
            tag.in_foreign = false;
        }
        return template_stacks.is_empty();
    }
    tag.in_foreign = false;
    if !tag.self_closing {
        if let Some(root) = foreign_root_name(&tag.name) {
            foreign_stack.push(ForeignFrame::Foreign(root));
        }
    }
    template_stacks.is_empty()
}

/// Update `<template>` and foreign (`<svg>`/`<math>`, including HTML integration
/// points and HTML5 breakout tags) nesting state for `tag`, setting
/// `tag.in_foreign` and returning `true` when `tag` is active (not inside an
/// inert HTML `<template>`).
fn track_tag_context(
    tag: &mut Tag<'_>,
    foreign_stack: &mut Vec<ForeignFrame>,
    template_stacks: &mut Vec<usize>,
) -> bool {
    if let Some(ns) = current_foreign_ns(foreign_stack) {
        let was_in_template = !template_stacks.is_empty();
        track_foreign_tag(tag, foreign_stack, template_stacks, ns);
        return !was_in_template && template_stacks.is_empty();
    }
    track_html_tag(tag, foreign_stack, template_stacks)
}

/// Every active tag in document order. HTML comments (`<!-- ... -->`, `<!-->`,
/// `<!--->`, `--!>`), raw text/RCDATA inside `<script>`, `<style>`, `<textarea>`,
/// `<title>`, `<xmp>`, `<iframe>`, `<noembed>`, and `<noframes>` elements (when
/// in HTML parsing mode), inert HTML `<template>` subtrees, a `<` not followed
/// by a letter (or `/` and a letter), or a tag with no closing `>`, are skipped.
fn scan_tags(html: &str) -> Vec<Tag<'_>> {
    let mut tags = Vec::new();
    let mut foreign_stack = Vec::new();
    let mut template_stacks = Vec::new();
    let mut it = html.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if c != '<' {
            continue;
        }
        if let Some(end_pos) = comment_end(html, i) {
            skip_until_byte(&mut it, end_pos);
            continue;
        }
        let mut probe = it.clone();
        let Some(mut tag) = read_tag(html, i, &mut probe) else {
            continue;
        };
        let active = track_tag_context(&mut tag, &mut foreign_stack, &mut template_stacks);
        let raw_end = is_raw_text_opener(&tag, tag.in_foreign)
            .then(|| raw_text_end(html, tag.end, &tag.name));
        if active {
            tags.push(tag);
        }
        it = probe;
        if let Some(end_pos) = raw_end {
            skip_until_byte(&mut it, end_pos);
        }
    }
    tags
}

/// True when aria-label, aria-labelledby or title gives a non-empty name.
fn markup_named(attrs: &str) -> bool {
    ["aria-label", "aria-labelledby", "title"]
        .iter()
        .any(|a| markup_attr(attrs, a).is_some_and(|v| !v.trim().is_empty()))
}

fn markup_re(pattern: &str) -> Option<regex::Regex> {
    regex::Regex::new(pattern).ok()
}

/// Compile a fixed pattern once per process.
fn cached(
    cell: &'static OnceLock<Option<regex::Regex>>,
    pattern: &str,
) -> Option<&'static regex::Regex> {
    cell.get_or_init(|| markup_re(pattern)).as_ref()
}

/// Decode character references; whitespace-like ones become a space.
fn markup_decode(text: &str) -> String {
    static C: OnceLock<Option<regex::Regex>> = OnceLock::new();
    let Some(re) = cached(&C, r"&(#[xX][0-9a-fA-F]+|#[0-9]+|[a-zA-Z][a-zA-Z0-9]*);") else {
        return text.to_string();
    };
    re.replace_all(text, |c: &regex::Captures| {
        let body = &c[1];
        let ch = if let Some(h) = body.strip_prefix(['#']) {
            let n = h.strip_prefix(['x', 'X']).map_or_else(
                || h.parse::<u32>().ok(),
                |x| u32::from_str_radix(x, 16).ok(),
            );
            n.and_then(char::from_u32).unwrap_or('\u{FFFD}')
        } else if ["nbsp", "ensp", "emsp", "thinsp"].contains(&body) {
            ' '
        } else {
            'x'
        };
        ch.to_string()
    })
    .into_owned()
}

fn skip_markup_at(
    inner: &str,
    i: usize,
    it: &mut std::iter::Peekable<std::str::CharIndices<'_>>,
    foreign_stack: &mut Vec<ForeignFrame>,
    template_stacks: &mut Vec<usize>,
) -> bool {
    if let Some(end_pos) = comment_end(inner, i) {
        skip_until_byte(it, end_pos);
        return true;
    }
    let mut probe = it.clone();
    let Some(mut tag) = read_tag(inner, i, &mut probe) else {
        return false;
    };
    let _ = track_tag_context(&mut tag, foreign_stack, template_stacks);
    let raw_end =
        is_raw_text_opener(&tag, tag.in_foreign).then(|| raw_text_end(inner, tag.end, &tag.name));
    *it = probe;
    if let Some(end_pos) = raw_end {
        skip_until_byte(it, end_pos);
    }
    true
}

/// `inner` with every tag, HTML comment, inert `<template>` subtree, and HTML
/// raw-text element body removed.
fn strip_tags(inner: &str) -> String {
    let mut out = String::with_capacity(inner.len());
    let mut foreign_stack = Vec::new();
    let mut template_stacks = Vec::new();
    let mut it = inner.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if c == '<' && skip_markup_at(inner, i, &mut it, &mut foreign_stack, &mut template_stacks) {
            continue;
        }
        if template_stacks.is_empty() {
            out.push(c);
        }
    }
    out
}

/// True when a descendant tag carries a name (aria-label, title, non-empty alt).
fn markup_inner_named(inner: &str) -> bool {
    scan_tags(inner).iter().any(|t| {
        markup_named(t.attrs) || markup_attr(t.attrs, "alt").is_some_and(|v| !v.trim().is_empty())
    })
}

/// True when control `tags[idx]` is labelled by `<label for>` or sits inside a `<label>`.
fn markup_labelled(tags: &[Tag<'_>], idx: usize) -> bool {
    let last = |closing: bool| {
        tags[..idx]
            .iter()
            .rposition(|t| t.name == "label" && t.closing == closing)
    };
    if last(false) > last(true) {
        return true;
    }
    markup_attr(tags[idx].attrs, "id")
        .filter(|id| !id.is_empty())
        .is_some_and(|id| {
            tags.iter().any(|t| {
                t.name == "label"
                    && !t.closing
                    && markup_attr(t.attrs, "for").is_some_and(|f| f == id)
            })
        })
}

/// axe image-alt exemptions: role=presentation|none, aria-hidden=true.
fn img_exempt(attrs: &str) -> bool {
    let is = |n: &str, vals: &[&str]| {
        markup_attr(attrs, n).is_some_and(|v| vals.contains(&v.trim().to_lowercase().as_str()))
    };
    is("role", &["presentation", "none"]) || is("aria-hidden", &["true"])
}

fn void_issue(tags: &[Tag<'_>], idx: usize) -> Option<AccessibilityIssue> {
    let t = &tags[idx];
    let attrs = t.attrs;
    let kind = markup_attr(attrs, "type")
        .unwrap_or_default()
        .to_lowercase();
    let skip = ["hidden", "submit", "reset", "button", "image"].contains(&kind.as_str());
    let issue = if t.name == "input" && kind == "image" {
        let alt = markup_attr(attrs, "alt").is_some_and(|v| !v.trim().is_empty());
        (!alt && !markup_named(attrs)).then(|| {
            AccessibilityIssue::new("1.1.1", "Image button has no alt text", Severity::Critical)
                .with_fix("Add alt, aria-label or title")
        })
    } else if t.name == "img" {
        (markup_attr(attrs, "alt").is_none() && !markup_named(attrs) && !img_exempt(attrs)).then(
            || {
                AccessibilityIssue::new("1.1.1", "Image has no alt text", Severity::Critical)
                    .with_fix("Add an alt attribute (alt=\"\" if decorative)")
            },
        )
    } else {
        (!(skip && t.name == "input") && !markup_named(attrs) && !markup_labelled(tags, idx)).then(
            || {
                AccessibilityIssue::new("4.1.2", "Form control has no label", Severity::Critical)
                    .with_fix("Add a <label for>, aria-label or aria-labelledby")
            },
        )
    };
    issue.map(|i| i.with_context(t.text.to_string()))
}

fn markup_void_issues(tags: &[Tag<'_>], out: &mut Vec<AccessibilityIssue>) {
    for (idx, t) in tags.iter().enumerate() {
        if !t.closing && ["img", "input", "select", "textarea"].contains(&t.name.as_str()) {
            out.extend(void_issue(tags, idx));
        }
    }
}

fn is_button_or_a(t: &Tag<'_>) -> bool {
    t.name == "button" || t.name == "a"
}

/// Issue for the `<button>`/`<a>` pair `open` .. `close` (None when named).
fn pair_issue(html: &str, open: &Tag<'_>, close: &Tag<'_>) -> Option<AccessibilityIssue> {
    // link-name applies to a[href] only (an <a name> anchor is not a link).
    if open.name == "a" && markup_attr(open.attrs, "href").is_none() {
        return None;
    }
    let inner = &html[open.end..close.start];
    let has_text = !markup_decode(&strip_tags(inner)).trim().is_empty();
    if markup_named(open.attrs) || markup_inner_named(inner) || has_text {
        return None;
    }
    Some(
        AccessibilityIssue::new(
            "4.1.2",
            "Button or link has no accessible name",
            Severity::Critical,
        )
        .with_context(html[open.start..close.end].to_string())
        .with_fix("Add text content or aria-label"),
    )
}

fn markup_name_issues(html: &str, tags: &[Tag<'_>], out: &mut Vec<AccessibilityIssue>) {
    let mut i = 0;
    while i < tags.len() {
        let open = &tags[i];
        let close = (!open.closing && is_button_or_a(open))
            .then(|| {
                tags[i + 1..]
                    .iter()
                    .position(|c| c.closing && is_button_or_a(c))
            })
            .flatten();
        let Some(off) = close else {
            i += 1;
            continue;
        };
        let j = i + 1 + off;
        out.extend(pair_issue(html, open, &tags[j]));
        i = j + 1; // pairs are lazy and do not overlap
    }
}

fn markup_heading_issues(tags: &[Tag<'_>], out: &mut Vec<AccessibilityIssue>) {
    let mut prev = 0u8;
    for t in tags.iter().filter(|t| !t.closing) {
        let level = match t.name.as_bytes() {
            [b'h', d @ b'1'..=b'6'] => d - b'0',
            _ => continue,
        };
        if prev != 0 && level > prev + 1 {
            out.push(
                AccessibilityIssue::new(
                    "1.3.1",
                    format!("Heading level skipped: h{prev} to h{level}"),
                    Severity::Major,
                )
                .with_fix("Do not skip heading levels"),
            );
        }
        prev = level;
    }
}

impl Default for AccessibilityAudit {
    fn default() -> Self {
        Self::new()
    }
}

/// An accessibility issue found during audit
#[derive(Debug, Clone)]
pub struct AccessibilityIssue {
    /// WCAG criterion code (e.g., "1.4.3")
    pub wcag_code: String,
    /// Issue description
    pub description: String,
    /// Severity level
    pub severity: Severity,
    /// Element or context where issue was found
    pub context: Option<String>,
    /// Suggested fix
    pub fix_suggestion: Option<String>,
}

impl AccessibilityIssue {
    /// Create a new accessibility issue
    #[must_use]
    pub fn new(
        wcag_code: impl Into<String>,
        description: impl Into<String>,
        severity: Severity,
    ) -> Self {
        Self {
            wcag_code: wcag_code.into(),
            description: description.into(),
            severity,
            context: None,
            fix_suggestion: None,
        }
    }

    /// Add context
    #[must_use]
    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        self.context = Some(context.into());
        self
    }

    /// Add fix suggestion
    #[must_use]
    pub fn with_fix(mut self, fix: impl Into<String>) -> Self {
        self.fix_suggestion = Some(fix.into());
        self
    }
}

/// Severity level of an accessibility issue
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// Critical - must be fixed
    Critical,
    /// Major - should be fixed
    Major,
    /// Minor - nice to fix
    Minor,
    /// Informational
    Info,
}

/// A keyboard navigation issue
#[derive(Debug, Clone)]
pub struct KeyboardIssue {
    /// Description of the issue
    pub description: String,
    /// Element that has the issue
    pub element: Option<String>,
    /// WCAG criterion
    pub wcag: String,
}

/// Focus indicator configuration
#[derive(Debug, Clone)]
pub struct FocusConfig {
    /// Minimum focus outline width (pixels)
    pub min_outline_width: f32,
    /// Minimum contrast for focus indicator
    pub min_contrast: f32,
}

impl Default for FocusConfig {
    fn default() -> Self {
        Self {
            min_outline_width: 2.0,
            min_contrast: 3.0,
        }
    }
}

/// Accessibility validator for game testing
///
/// Per spec Section 6.3: Validates accessibility compliance
#[derive(Debug, Clone, Default)]
pub struct AccessibilityValidator {
    config: AccessibilityConfig,
}

impl AccessibilityValidator {
    /// Create a new validator with default config
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: AccessibilityConfig::default(),
        }
    }

    /// Create a validator with custom config
    #[must_use]
    pub const fn with_config(config: AccessibilityConfig) -> Self {
        Self { config }
    }

    /// Analyze color contrast
    ///
    /// Per spec: `page.analyze_contrast().await?`
    #[must_use]
    pub fn analyze_contrast(&self, colors: &[(Color, Color, &str)]) -> ContrastAnalysis {
        let mut analysis = ContrastAnalysis::empty();

        for (fg, bg, context) in colors {
            analysis.add_pair(*fg, *bg, *context);
        }

        analysis
    }

    /// Check if reduced motion is respected
    ///
    /// Per spec: "Check motion preferences"
    #[must_use]
    pub fn check_reduced_motion(&self, animations_disabled_when_preferred: bool) -> bool {
        animations_disabled_when_preferred
    }

    /// Validate focus indicators
    ///
    /// # Errors
    ///
    /// Returns error if focus indicator is missing
    pub fn validate_focus(&self, has_focus_visible: bool) -> ProbarResult<()> {
        if has_focus_visible {
            Ok(())
        } else {
            Err(ProbarError::AssertionError {
                message: "Focus indicator missing".to_string(),
            })
        }
    }

    /// Run a full accessibility audit
    #[must_use]
    pub fn audit(
        &self,
        colors: &[(Color, Color, &str)],
        has_focus_indicators: bool,
        respects_reduced_motion: bool,
    ) -> AccessibilityAudit {
        let mut audit = AccessibilityAudit::new();

        // Contrast analysis
        if self.config.check_contrast {
            audit.contrast = self.analyze_contrast(colors);
            if !colors.is_empty() {
                audit.measured = true;
            }
            if !audit.contrast.passes_wcag_aa {
                audit.add_issue(
                    AccessibilityIssue::new(
                        "1.4.3",
                        "Color contrast is insufficient for WCAG AA",
                        Severity::Major,
                    )
                    .with_fix("Increase contrast ratio to at least 4.5:1 for normal text"),
                );
            }
        }

        // Focus indicators
        if self.config.check_focus {
            audit.measured = true;
            if !has_focus_indicators {
                audit.has_focus_indicators = false;
                audit.add_issue(
                    AccessibilityIssue::new(
                        "2.4.7",
                        "Focus indicators are not visible",
                        Severity::Critical,
                    )
                    .with_fix("Add visible focus styles using :focus-visible"),
                );
            }
        }

        // Reduced motion
        if self.config.check_reduced_motion {
            audit.measured = true;
            if !respects_reduced_motion {
                audit.respects_reduced_motion = false;
                audit.add_issue(
                    AccessibilityIssue::new(
                        "2.3.3",
                        "Animations do not respect prefers-reduced-motion",
                        Severity::Major,
                    )
                    .with_fix("Check prefers-reduced-motion media query and disable animations"),
                );
            }
        }

        // Keyboard navigation
        if self.config.check_keyboard {
            audit.measured = true;
        }

        audit
    }
}

/// Flash detection for photosensitivity protection
///
/// Per spec Section 9.3: Protect against seizure-inducing content
#[derive(Debug, Clone)]
pub struct FlashDetector {
    /// Maximum allowed flash rate (Hz)
    pub max_flash_rate: f32,
    /// Maximum red flash intensity
    pub max_red_intensity: f32,
    /// Maximum flash area (percentage of screen)
    pub max_flash_area: f32,
}

impl Default for FlashDetector {
    fn default() -> Self {
        Self {
            max_flash_rate: 3.0, // WCAG 2.3.1: < 3 flashes per second
            max_red_intensity: 0.8,
            max_flash_area: 0.25, // 25% of screen max
        }
    }
}

/// Result of flash detection
#[derive(Debug, Clone)]
pub struct FlashResult {
    /// Detected flash rate (Hz)
    pub flash_rate: f32,
    /// Whether red flash threshold was exceeded
    pub red_flash_exceeded: bool,
    /// Flash area percentage
    pub flash_area: f32,
    /// Whether the content is safe
    pub is_safe: bool,
    /// Warning message if applicable
    pub warning: Option<String>,
}

impl FlashDetector {
    /// Create a new flash detector with default settings
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Analyze frame transition for flashing
    #[must_use]
    pub fn analyze(
        &self,
        luminance_change: f32,
        red_intensity: f32,
        flash_area: f32,
        time_delta_secs: f32,
    ) -> FlashResult {
        // Calculate effective flash rate
        let flash_rate = if luminance_change > 0.1 && time_delta_secs > 0.0 {
            1.0 / time_delta_secs
        } else {
            0.0
        };

        let is_safe = flash_rate <= self.max_flash_rate
            && red_intensity <= self.max_red_intensity
            && flash_area <= self.max_flash_area;

        let warning = if is_safe {
            None
        } else if flash_rate > self.max_flash_rate {
            Some("Flash rate exceeds safe threshold".to_string())
        } else if red_intensity > self.max_red_intensity {
            Some("Red flash intensity exceeds safe threshold".to_string())
        } else {
            Some("Flash area exceeds safe threshold".to_string())
        };

        FlashResult {
            flash_rate,
            red_flash_exceeded: red_intensity > self.max_red_intensity,
            flash_area,
            is_safe,
            warning,
        }
    }
}

/// Outcome of a single weighted SEO audit check (#7556).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeoCheck {
    pub id: &'static str,
    pub weight: u8,
    pub passed: bool,
}

/// Deterministic Lighthouse-equivalent SEO audit result (0-100, #7556).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeoAudit {
    pub checks: Vec<SeoCheck>,
    pub score: u8,
}

impl SeoAudit {
    /// Run all documented SEO checks against `html` and compute the weighted score.
    #[must_use]
    pub fn run(html: &str) -> Self {
        let tags = scan_tags(html);
        let outcomes = [
            seo_title_present(html, &tags),
            meta_content(&tags, "description").is_some_and(|c| {
                (SEO_META_DESC_MIN_LEN..=SEO_META_DESC_MAX_LEN)
                    .contains(&markup_decode(&c).trim().chars().count())
            }),
            tags.iter().filter(|t| !t.closing && t.name == "h1").count() == 1,
            tags.iter()
                .filter(|t| !t.closing && t.name == "html")
                .any(|t| markup_attr(t.attrs, "lang").is_some_and(|v| !v.trim().is_empty())),
            meta_content(&tags, "viewport").is_some_and(|c| viewport_has_valid_width(&c)),
            tags.iter()
                .filter(|t| !t.closing && t.name == "img")
                .all(|t| markup_attr(t.attrs, "alt").is_some() || img_exempt(t.attrs)),
        ];
        let checks: Vec<SeoCheck> = SEO_AUDIT_WEIGHTS
            .iter()
            .zip(outcomes)
            .map(|(&(id, weight), passed)| SeoCheck { id, weight, passed })
            .collect();
        let score = seo_score_from_checks(&checks);
        Self { checks, score }
    }

    /// True when at least one weighted SEO check ran and every check passed.
    #[must_use]
    pub fn passes(&self) -> bool {
        !self.checks.is_empty()
            && self.checks.iter().any(|c| c.weight > 0)
            && self.checks.iter().all(|c| c.passed)
    }
}

fn seo_score_from_checks(checks: &[SeoCheck]) -> u8 {
    let earned: u32 = checks
        .iter()
        .filter(|c| c.passed)
        .map(|c| u32::from(c.weight))
        .sum();
    let total: u32 = checks.iter().map(|c| u32::from(c.weight)).sum();
    if total == 0 {
        return 0;
    }
    u8::try_from(earned * 100 / total).unwrap_or(100)
}

fn viewport_has_valid_width(content: &str) -> bool {
    content.split([',', ';']).any(|part| {
        let Some((key, val)) = part.split_once('=') else {
            return false;
        };
        if !key.trim().eq_ignore_ascii_case("width") {
            return false;
        }
        let val = val.trim();
        val.eq_ignore_ascii_case("device-width")
            || val.parse::<f64>().is_ok_and(|n| n.is_finite() && n > 0.0)
    })
}

/// Weighted accessibility, SEO, and combined category scores (0-100, #7556).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CategoryScores {
    pub accessibility: u8,
    pub seo: u8,
    pub combined: u8,
}

impl CategoryScores {
    /// Combine an `AccessibilityAudit` and `SeoAudit` using the documented category weights.
    ///
    /// An unmeasured `AccessibilityAudit` (no checks or findings recorded) or an empty
    /// `SeoAudit` contributes `0` rather than a default `100`. Category scores are derived
    /// from the recorded `issues` / `checks`, so a stale or forged public `score` field cannot
    /// raise them.
    ///
    /// Trust model: `issues` and `checks` are public `Vec`s and are trusted as recorded. A
    /// caller that clears `issues` or flips `checks[i].passed` is not detected; audits are
    /// meant to be produced by `run` / `check_*` / `audit_html`, not hand-edited.
    #[must_use]
    pub fn from_audits(a11y: &AccessibilityAudit, seo: &SeoAudit) -> Self {
        let accessibility = if a11y.is_measured() {
            a11y_score_from_issues(&a11y.issues).min(a11y.score)
        } else {
            0
        };
        let seo_score = seo_score_from_checks(&seo.checks);
        let num = u16::from(accessibility) * u16::from(ACCESSIBILITY_CATEGORY_WEIGHT)
            + u16::from(seo_score) * u16::from(SEO_CATEGORY_WEIGHT);
        let den = u16::from(ACCESSIBILITY_CATEGORY_WEIGHT) + u16::from(SEO_CATEGORY_WEIGHT);
        Self {
            accessibility,
            seo: seo_score,
            combined: u8::try_from(num / den).unwrap_or(100),
        }
    }

    /// Run HTML accessibility checks (markup, landmarks, focus order) and SEO audit on `html`.
    #[must_use]
    pub fn audit_html(html: &str) -> Self {
        let mut a11y = AccessibilityAudit::new();
        a11y.check_markup(html);
        a11y.check_landmarks(html);
        a11y.check_focus_order(html);
        Self::from_audits(&a11y, &SeoAudit::run(html))
    }
}

fn seo_title_present(html: &str, tags: &[Tag<'_>]) -> bool {
    tags.iter().enumerate().any(|(i, open)| {
        !open.in_foreign
            && !open.closing
            && open.name == "title"
            && tags[i + 1..]
                .iter()
                .find(|c| !c.in_foreign && c.closing && c.name == "title")
                .is_some_and(|close| {
                    !markup_decode(&html[open.end..close.start])
                        .trim()
                        .is_empty()
                })
    })
}

fn meta_content(tags: &[Tag<'_>], name: &str) -> Option<String> {
    tags.iter()
        .filter(|t| !t.closing && t.name == "meta")
        .find_map(|t| {
            let has_name =
                markup_attr(t.attrs, "name").is_some_and(|n| n.trim().eq_ignore_ascii_case(name));
            has_name.then(|| markup_attr(t.attrs, "content")).flatten()
        })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    // ========================================================================
    // EXTREME TDD: Tests for Accessibility validation per Section 6.3
    // ========================================================================

    mod markup_tests {
        use super::*;

        const CLEAN: &str = r#"<h1>T</h1><h2>S</h2><img src="a.png" alt="logo">
            <label for="n">Name</label><input id="n" type="text">
            <label>Mail <input type="email"></label>
            <button>Go</button><a href="/x"><img src="i.png" alt="Home"></a>"#;

        #[test]
        fn markup_clean_fixture_passes() {
            let mut audit = AccessibilityAudit::new();
            audit.check_markup(CLEAN);
            assert!(audit.passes(), "{:?}", audit.issues);
        }

        #[test]
        fn markup_img_without_alt_refused() {
            let mut audit = AccessibilityAudit::new();
            audit.check_markup(r#"<h1>T</h1><img src="a.png">"#);
            assert!(!audit.passes());
            assert!(audit.issues.iter().any(|i| i.wcag_code == "1.1.1"));
        }

        #[test]
        fn markup_unlabelled_control_refused() {
            let mut audit = AccessibilityAudit::new();
            audit.check_markup(r#"<input type="text" id="q">"#);
            assert!(audit.issues.iter().any(|i| i.wcag_code == "4.1.2"));
        }

        #[test]
        fn markup_nameless_button_and_link_refused() {
            let mut audit = AccessibilityAudit::new();
            audit.check_markup(r#"<button> </button><a href="/x"></a>"#);
            assert_eq!(audit.issues.len(), 2);
        }

        #[test]
        fn markup_descendant_name_accepted() {
            let mut audit = AccessibilityAudit::new();
            audit.check_markup(
                r#"<button><svg aria-label="Close"></svg></button>
                <a href="/x"><span aria-label="Home"></span></a>
                <button><img alt="Go"></button>
                <button aria-label="Ok"></button><a href="/y" title="Y"></a>"#,
            );
            assert!(audit.passes(), "{:?}", audit.issues);
        }

        #[test]
        fn markup_valueless_alt_is_decorative_pass() {
            for html in [r#"<img alt src="d.png">"#, r#"<img src="d.png" alt>"#] {
                let mut a = AccessibilityAudit::new();
                a.check_markup(html);
                assert!(a.issues.is_empty(), "{html}");
            }
            let mut bad = AccessibilityAudit::new();
            bad.check_markup(r#"<img src="d.png">"#);
            assert_eq!(bad.issues.len(), 1);
        }

        #[test]
        fn markup_unquoted_type_keeps_trailing_slash_per_html5() {
            // Per HTML5 §13.2.5.38, `/` inside an unquoted value is part of the
            // value: `<input type=image/>` has type="image/" (a text input),
            // whereas `<input type=image />` has type="image" (an image button).
            let mut spaced = AccessibilityAudit::new();
            spaced.check_markup("<input type=image />");
            assert_eq!(spaced.issues.len(), 1);
            assert!(spaced.issues[0].description.contains("Image button"));

            let mut attached = AccessibilityAudit::new();
            attached.check_markup("<input type=image/>");
            assert_eq!(attached.issues.len(), 1);
            assert!(attached.issues[0].description.contains("Form control"));

            let mut hidden_slash = AccessibilityAudit::new();
            hidden_slash.check_markup("<input type=hidden/>");
            assert_eq!(hidden_slash.issues.len(), 1);
            assert!(hidden_slash.issues[0].description.contains("Form control"));
        }

        #[test]
        fn markup_unquoted_value_may_contain_slash() {
            // Mutation: stop unquoted values at any `/` -> `alt` is read as a
            // bare attribute, the missing-alt finding disappears.
            let mut a = AccessibilityAudit::new();
            a.check_markup("<img src=/alt>");
            assert_eq!(a.issues.len(), 1, "{:?}", a.issues);
            assert_eq!(markup_attr("src=/a/b alt=x", "alt").as_deref(), Some("x"));
        }

        #[test]
        fn markup_attr_name_inside_quoted_value_is_not_an_attribute() {
            // Mutation: restore the optional-value regex -> `type` matches the
            // bare word inside the placeholder, hidden input is flagged.
            let mut hidden = AccessibilityAudit::new();
            hidden.check_markup(r#"<input placeholder="Filter by type or name" type="hidden">"#);
            assert!(hidden.issues.is_empty(), "{:?}", hidden.issues);
            // Same mutation: `alt` inside title matches as valueless alt,
            // hiding the missing-alt finding.
            let mut img = AccessibilityAudit::new();
            img.check_markup(r#"<img data-x="see alt text" src="a.png">"#);
            assert_eq!(img.issues.len(), 1, "{:?}", img.issues);
            assert_eq!(
                markup_attr(r#"<x title='a alt b' alt>"#, "alt").as_deref(),
                Some("")
            );
            assert_eq!(markup_attr(r#"alt src"#, "alt").as_deref(), Some(""));
        }

        #[test]
        fn markup_image_input_without_alt_refused() {
            let mut audit = AccessibilityAudit::new();
            audit.check_markup(r#"<input type="image" src="go.png">"#);
            assert_eq!(audit.issues.len(), 1);
            let mut ok = AccessibilityAudit::new();
            ok.check_markup(r#"<input type="image" src="go.png" alt="Go">"#);
            assert!(ok.passes(), "{:?}", ok.issues);
        }

        #[test]
        fn markup_entity_whitespace_is_not_a_name() {
            let mut audit = AccessibilityAudit::new();
            audit.check_markup(r#"<button>&nbsp;</button><a href="/x">&#160;&#x20;</a>"#);
            assert_eq!(audit.issues.len(), 2);
            let mut ok = AccessibilityAudit::new();
            ok.check_markup("<button>Tom &amp; Jerry</button>");
            assert!(ok.passes(), "{:?}", ok.issues);
        }

        #[test]
        fn markup_anchor_without_href_not_a_link() {
            let mut audit = AccessibilityAudit::new();
            audit.check_markup(r#"<a name="top"></a>"#);
            assert!(audit.passes(), "{:?}", audit.issues);
        }

        #[test]
        fn markup_descending_headings_accepted() {
            let mut audit = AccessibilityAudit::new();
            audit.check_markup("<h1>A</h1><h2>B</h2><h3>C</h3><h2>D</h2><h1>E</h1>");
            assert!(audit.passes(), "{:?}", audit.issues);
        }

        #[test]
        fn markup_tokenizer_table_covers_every_reviewed_form() {
            // (html, expected issue count). One tokenizer serves every check, so
            // each form named in a review FAIL is a row here.
            let rows: &[(&str, usize)] = &[
                (r#"<img data-x=it's src="a.png">"#, 1), // unquoted apostrophe
                ("<img data-x=5'>", 1),
                (
                    r#"<img data-x=it's src="a.png"><img src="b.png" alt="B"><p>Don't</p>"#,
                    1,
                ),
                (
                    r#"<img data-x=it's alt="A"><input name="q"><p>Don't</p>"#,
                    1, // the input is not swallowed into the img
                ),
                (r#"<img data-x="a>b" src="y">"#, 1), // > inside quotes
                (r#"<img src="a>b" alt="x">"#, 0),
                (r#"<img data-x='a>b' alt="x">"#, 0),
                (r#"<img-x><img src="y">"#, 1), // hyphenated custom elements
                (r#"<textarea-autosize name="t"></textarea-autosize>"#, 0),
                (r#"<button-group></button-group>"#, 0),
                (r#"<label-row><input name="q"></label-row>"#, 1),
                (r#"<label>Q <input name="q"></label>"#, 0), // wrapping label
                (r#"<label>Q</label><input name="q">"#, 1),
                (r#"<label for="n">N</label><input id="n">"#, 0),
                (r#"<label title="see for=n">Name</label><input id="n">"#, 1),
                (r#"<label data-x="a for=n">Name</label><input id="n">"#, 1),
                (r#"<label data-for="n">N</label><input id="n">"#, 1),
                (r#"<label for="N">N</label><input id="n">"#, 1),
                (r#"<label data-x="a>b" for="n">N</label><input id="n">"#, 0),
                (r#"<label for=n>N</label><input id=n>"#, 0), // bare values
                ("<button>1 < 2 > 0</button>", 0),            // stray `<` is text
                ("<button><b></b></button>", 1),
                ("<button>x", 0),          // unclosed pair: not checked
                (r#"<img alt="oops>"#, 0), // unterminated quote: not a tag
            ];
            for (html, want) in rows {
                let mut a = AccessibilityAudit::new();
                a.check_markup(html);
                assert_eq!(a.issues.len(), *want, "{html}: {:?}", a.issues);
            }
        }

        #[test]
        fn markup_scan_tags_reads_each_form() {
            let t = scan_tags(r#"<A HREF=/x data-q='1>2' b="c>d"/></a ><p>Don't <i"#);
            let got: Vec<_> = t.iter().map(|t| (t.name.as_str(), t.closing)).collect();
            assert_eq!(got, [("a", false), ("a", true), ("p", false)]);
            assert_eq!(markup_attr(t[0].attrs, "data-q").as_deref(), Some("1>2"));
            assert_eq!(markup_attr(t[0].attrs, "href").as_deref(), Some("/x"));
        }

        #[test]
        fn markup_gt_inside_quoted_value_is_not_tag_end() {
            // Mutation: restore `[^>]*` captures -> attrs truncate at the `>`
            // inside the value. Rows 1, 2 and 4 are falsely refused (void and
            // label regexes); the refuse rows below pass falsely under the
            // pair-regex mutation (the truncated inner text `b">` counts as a name).
            for html in [
                r#"<img data-expr="a>b" alt="Logo">"#,
                r#"<input data-x="a>b" aria-label="Search">"#,
                r#"<a data-x="a>b" href="/x">Home</a>"#,
                r#"<label data-x="a>b" for="n">N</label><input id="n">"#,
            ] {
                let mut a = AccessibilityAudit::new();
                a.check_markup(html);
                assert!(a.issues.is_empty(), "{html}: {:?}", a.issues);
            }
            for html in [
                r#"<img data-x="a>b" src="y">"#,
                r#"<a href="/x" data-x="a>b"></a>"#,
                r#"<button data-x="a>b"></button>"#,
            ] {
                let mut bad = AccessibilityAudit::new();
                bad.check_markup(html);
                assert_eq!(bad.issues.len(), 1, "{html}: {:?}", bad.issues);
            }
        }

        #[test]
        fn markup_hyphenated_custom_elements_are_not_builtin_tags() {
            // Mutation: `\b` after the tag name -> `-` is a word boundary and
            // these custom elements are read as img/button/select/textarea.
            for html in [
                r#"<img-comparison-slider class="x"><img slot="first" src="a.jpg" alt="A"></img-comparison-slider>"#,
                r#"<textarea-autosize name="t"></textarea-autosize>"#,
                r#"<select-search name="s"></select-search>"#,
                r#"<button-group class="g"></button-group>"#,
            ] {
                let mut a = AccessibilityAudit::new();
                a.check_markup(html);
                assert!(a.issues.is_empty(), "{html}: {:?}", a.issues);
            }
            let mut bad = AccessibilityAudit::new();
            bad.check_markup(r#"<img-x><img src="y">"#);
            assert_eq!(bad.issues.len(), 1, "{:?}", bad.issues);
        }

        #[test]
        fn markup_label_prefixed_custom_element_does_not_wrap() {
            // Mutation: plain `rfind("<label")` -> `<label-row>` reads as an open label.
            let mut bad = AccessibilityAudit::new();
            bad.check_markup(r#"<label-row><input name="q"></label-row>"#);
            assert_eq!(bad.issues.len(), 1, "{:?}", bad.issues);
            let mut ok = AccessibilityAudit::new();
            ok.check_markup(r#"<label>Q <input name="q"></label>"#);
            assert!(ok.issues.is_empty(), "{:?}", ok.issues);
        }

        #[test]
        fn markup_unquoted_apostrophe_still_matches_tag() {
            // Mutation: bare ATTRS branch `[^'">]` -> tag with `it's` never matches.
            for html in [r#"<img data-x=it's src="a.png">"#, "<img data-x=5'>"] {
                let mut bad = AccessibilityAudit::new();
                bad.check_markup(html);
                assert_eq!(bad.issues.len(), 1, "{html}: {:?}", bad.issues);
            }
        }

        #[test]
        fn markup_unquoted_apostrophe_does_not_span_tags() {
            // Mutation: ATTRS quoted branch without the leading `=` -> the
            // `'` in `it's` runs across `>` to a later apostrophe, the first
            // img is swallowed and 0 issues are reported.
            let mut bad = AccessibilityAudit::new();
            bad.check_markup(
                r#"<img data-x=it's src="a.png"><img src="b.png" alt="B"><p>Don't</p>"#,
            );
            assert_eq!(bad.issues.len(), 1, "{:?}", bad.issues);
            let mut ok = AccessibilityAudit::new();
            ok.check_markup(r#"<img src="a>b" alt="x">"#);
            assert!(ok.issues.is_empty(), "{:?}", ok.issues);
        }

        #[test]
        fn markup_label_for_needs_a_real_for_attribute() {
            // Mutation: `\b` before `for` -> `data-for` labels the control;
            // dropping `(?-i:` -> `for="N"` labels `id="n"`.
            for html in [
                r#"<label data-for="n">N</label><input id="n">"#,
                r#"<label for="N">N</label><input id="n">"#,
            ] {
                let mut a = AccessibilityAudit::new();
                a.check_markup(html);
                assert_eq!(a.issues.len(), 1, "{html}: {:?}", a.issues);
            }
            let mut ok = AccessibilityAudit::new();
            ok.check_markup(r#"<label class="c" for="n">N</label><input id="n">"#);
            assert!(ok.issues.is_empty(), "{:?}", ok.issues);
        }

        #[test]
        fn markup_decorative_images_exempt() {
            // Mutation: drop img_exempt -> the first three rows are refused.
            for html in [
                r#"<img src="d.png" role="presentation">"#,
                r#"<img src="d.png" role='none'>"#,
                r#"<img src="d.png" aria-hidden="true">"#,
            ] {
                let mut a = AccessibilityAudit::new();
                a.check_markup(html);
                assert!(a.issues.is_empty(), "{html}: {:?}", a.issues);
            }
            let mut bad = AccessibilityAudit::new();
            bad.check_markup(r#"<img src="d.png" aria-hidden="false">"#);
            assert_eq!(bad.issues.len(), 1);
        }

        #[test]
        fn markup_skipped_heading_level_refused() {
            let mut audit = AccessibilityAudit::new();
            audit.check_markup("<h1>A</h1><h3>B</h3>");
            assert_eq!(audit.issues.len(), 1);
            assert_eq!(audit.issues[0].wcag_code, "1.3.1");
        }
    }

    mod color_tests {
        use super::*;

        #[test]
        fn test_color_from_hex() {
            let color = Color::from_hex(0x00FF_5500);
            assert_eq!(color.r, 255);
            assert_eq!(color.g, 0x55);
            assert_eq!(color.b, 0);
        }

        #[test]
        fn test_relative_luminance_black() {
            let black = Color::new(0, 0, 0);
            assert!(black.relative_luminance() < 0.01);
        }

        #[test]
        fn test_relative_luminance_white() {
            let white = Color::new(255, 255, 255);
            assert!(white.relative_luminance() > 0.99);
        }

        #[test]
        fn test_contrast_ratio_black_white() {
            let black = Color::new(0, 0, 0);
            let white = Color::new(255, 255, 255);
            let ratio = black.contrast_ratio(&white);
            // Should be exactly 21:1
            assert!((ratio - 21.0).abs() < 0.1);
        }

        #[test]
        fn test_contrast_ratio_same_color() {
            let red = Color::new(255, 0, 0);
            let ratio = red.contrast_ratio(&red);
            // Same color = 1:1 ratio
            assert!((ratio - 1.0).abs() < 0.01);
        }

        #[test]
        fn test_wcag_aa_black_white() {
            let black = Color::new(0, 0, 0);
            let white = Color::new(255, 255, 255);
            assert!(black.meets_wcag_aa_normal(&white));
            assert!(black.meets_wcag_aa_large(&white));
            assert!(black.meets_wcag_aa_ui(&white));
        }

        #[test]
        fn test_wcag_aa_low_contrast() {
            let light_gray = Color::new(200, 200, 200);
            let white = Color::new(255, 255, 255);
            assert!(!light_gray.meets_wcag_aa_normal(&white));
        }
    }

    mod contrast_analysis_tests {
        use super::*;

        #[test]
        fn test_empty_analysis() {
            let analysis = ContrastAnalysis::empty();
            assert_eq!(analysis.pairs_analyzed, 0);
            assert!(analysis.passes_wcag_aa);
        }

        #[test]
        fn test_add_passing_pair() {
            let mut analysis = ContrastAnalysis::empty();
            let black = Color::new(0, 0, 0);
            let white = Color::new(255, 255, 255);
            analysis.add_pair(black, white, "text");
            assert_eq!(analysis.pairs_analyzed, 1);
            assert!(analysis.passes_wcag_aa);
            assert!(analysis.failing_pairs.is_empty());
        }

        #[test]
        fn test_add_failing_pair() {
            let mut analysis = ContrastAnalysis::empty();
            let gray = Color::new(150, 150, 150);
            let white = Color::new(255, 255, 255);
            analysis.add_pair(gray, white, "button");
            assert!(!analysis.passes_wcag_aa);
            assert_eq!(analysis.failing_pairs.len(), 1);
        }

        #[test]
        fn test_min_max_ratio() {
            let mut analysis = ContrastAnalysis::empty();
            let black = Color::new(0, 0, 0);
            let white = Color::new(255, 255, 255);
            let gray = Color::new(128, 128, 128);

            analysis.add_pair(black, white, "high contrast");
            analysis.add_pair(gray, white, "lower contrast");

            assert!(analysis.max_ratio > analysis.min_ratio);
        }
    }

    mod accessibility_issue_tests {
        use super::*;

        #[test]
        fn test_issue_creation() {
            let issue = AccessibilityIssue::new("1.4.3", "Low contrast", Severity::Major);
            assert_eq!(issue.wcag_code, "1.4.3");
            assert!(matches!(issue.severity, Severity::Major));
        }

        #[test]
        fn test_issue_with_context() {
            let issue = AccessibilityIssue::new("2.4.7", "No focus", Severity::Critical)
                .with_context("Submit button");
            assert_eq!(issue.context, Some("Submit button".to_string()));
        }

        #[test]
        fn test_issue_with_fix() {
            let issue = AccessibilityIssue::new("2.3.3", "Animations", Severity::Minor)
                .with_fix("Add reduced motion check");
            assert!(issue.fix_suggestion.is_some());
        }
    }

    mod audit_tests {
        use super::*;

        #[test]
        fn test_new_audit_passes() {
            let audit = AccessibilityAudit::new();
            assert!(audit.passes());
            assert_eq!(audit.score, 100);
        }

        #[test]
        fn test_audit_with_critical_issue() {
            let mut audit = AccessibilityAudit::new();
            audit.add_issue(AccessibilityIssue::new(
                "2.4.7",
                "No focus indicators",
                Severity::Critical,
            ));
            assert_eq!(audit.score, 70); // 100 - 30
            assert!(!audit.passes());
        }

        #[test]
        fn test_audit_with_multiple_issues() {
            let mut audit = AccessibilityAudit::new();
            audit.add_issue(AccessibilityIssue::new(
                "1.4.3",
                "Low contrast",
                Severity::Major,
            ));
            audit.add_issue(AccessibilityIssue::new(
                "2.3.3",
                "No motion",
                Severity::Minor,
            ));
            assert_eq!(audit.score, 70); // 100 - 20 - 10
        }
    }

    mod validator_tests {
        use super::*;

        #[test]
        fn test_validator_new() {
            let validator = AccessibilityValidator::new();
            assert!(validator.config.check_contrast);
            assert!(validator.config.check_focus);
        }

        #[test]
        fn test_analyze_contrast() {
            let validator = AccessibilityValidator::new();
            let black = Color::new(0, 0, 0);
            let white = Color::new(255, 255, 255);

            let analysis = validator.analyze_contrast(&[(black, white, "text")]);
            assert!(analysis.passes_wcag_aa);
        }

        #[test]
        fn test_validate_focus_pass() {
            let validator = AccessibilityValidator::new();
            assert!(validator.validate_focus(true).is_ok());
        }

        #[test]
        fn test_validate_focus_fail() {
            let validator = AccessibilityValidator::new();
            assert!(validator.validate_focus(false).is_err());
        }

        #[test]
        fn test_check_reduced_motion() {
            let validator = AccessibilityValidator::new();
            assert!(validator.check_reduced_motion(true));
            assert!(!validator.check_reduced_motion(false));
        }

        #[test]
        fn test_full_audit_pass() {
            let validator = AccessibilityValidator::new();
            let black = Color::new(0, 0, 0);
            let white = Color::new(255, 255, 255);

            let audit = validator.audit(
                &[(black, white, "text")],
                true, // has focus
                true, // respects reduced motion
            );

            assert!(audit.passes());
            assert_eq!(audit.score, 100);
        }

        #[test]
        fn test_full_audit_fail_contrast() {
            let validator = AccessibilityValidator::new();
            let gray = Color::new(180, 180, 180);
            let white = Color::new(255, 255, 255);

            let audit = validator.audit(&[(gray, white, "text")], true, true);

            assert!(!audit.passes());
            assert!(audit.issues.iter().any(|i| i.wcag_code == "1.4.3"));
        }

        #[test]
        fn test_full_audit_fail_focus() {
            let validator = AccessibilityValidator::new();
            let black = Color::new(0, 0, 0);
            let white = Color::new(255, 255, 255);

            let audit = validator.audit(
                &[(black, white, "text")],
                false, // no focus
                true,
            );

            assert!(!audit.passes());
            assert!(audit.issues.iter().any(|i| i.wcag_code == "2.4.7"));
        }
    }

    mod flash_detector_tests {
        use super::*;

        #[test]
        fn test_flash_detector_default() {
            let detector = FlashDetector::default();
            assert!((detector.max_flash_rate - 3.0).abs() < 0.01);
        }

        #[test]
        fn test_analyze_safe_flash() {
            let detector = FlashDetector::new();
            let result = detector.analyze(0.05, 0.2, 0.1, 0.5);
            assert!(result.is_safe);
            assert!(result.warning.is_none());
        }

        #[test]
        fn test_analyze_high_flash_rate() {
            let detector = FlashDetector::new();
            // 10 flashes per second (1/0.1)
            let result = detector.analyze(0.5, 0.2, 0.1, 0.1);
            assert!(!result.is_safe);
            assert!(result.warning.is_some());
        }

        #[test]
        fn test_analyze_high_red_intensity() {
            let detector = FlashDetector::new();
            let result = detector.analyze(0.1, 0.95, 0.1, 1.0);
            assert!(!result.is_safe);
            assert!(result.red_flash_exceeded);
        }

        #[test]
        fn test_analyze_large_flash_area() {
            let detector = FlashDetector::new();
            let result = detector.analyze(0.1, 0.2, 0.5, 1.0);
            assert!(!result.is_safe);
        }
    }

    mod config_tests {
        use super::*;

        #[test]
        fn test_accessibility_config_default() {
            let config = AccessibilityConfig::default();
            assert!(config.check_contrast);
            assert!(config.check_focus);
            assert!(config.check_reduced_motion);
            assert!(config.check_keyboard);
        }

        #[test]
        fn test_focus_config_default() {
            let config = FocusConfig::default();
            assert!((config.min_outline_width - 2.0).abs() < 0.01);
            assert!((config.min_contrast - 3.0).abs() < 0.01);
        }
    }

    // =========================================================================
    // H₀ EXTREME TDD: Accessibility Tests (Section 6.3 P1)
    // =========================================================================

    mod h0_color_tests {
        use super::*;

        #[test]
        fn h0_a11y_01_color_new() {
            let color = Color::new(128, 64, 32);
            assert_eq!(color.r, 128);
            assert_eq!(color.g, 64);
            assert_eq!(color.b, 32);
        }

        #[test]
        fn h0_a11y_02_color_from_hex_white() {
            let color = Color::from_hex(0xFFFFFF);
            assert_eq!(color.r, 255);
            assert_eq!(color.g, 255);
            assert_eq!(color.b, 255);
        }

        #[test]
        fn h0_a11y_03_color_from_hex_black() {
            let color = Color::from_hex(0x000000);
            assert_eq!(color.r, 0);
            assert_eq!(color.g, 0);
            assert_eq!(color.b, 0);
        }

        #[test]
        fn h0_a11y_04_color_from_hex_red() {
            let color = Color::from_hex(0xFF0000);
            assert_eq!(color.r, 255);
            assert_eq!(color.g, 0);
            assert_eq!(color.b, 0);
        }

        #[test]
        fn h0_a11y_05_color_from_hex_green() {
            let color = Color::from_hex(0x00FF00);
            assert_eq!(color.r, 0);
            assert_eq!(color.g, 255);
            assert_eq!(color.b, 0);
        }

        #[test]
        fn h0_a11y_06_color_from_hex_blue() {
            let color = Color::from_hex(0x0000FF);
            assert_eq!(color.r, 0);
            assert_eq!(color.g, 0);
            assert_eq!(color.b, 255);
        }

        #[test]
        fn h0_a11y_07_color_relative_luminance_black() {
            let black = Color::new(0, 0, 0);
            assert!(black.relative_luminance() < 0.001);
        }

        #[test]
        fn h0_a11y_08_color_relative_luminance_white() {
            let white = Color::new(255, 255, 255);
            assert!(white.relative_luminance() > 0.99);
        }

        #[test]
        fn h0_a11y_09_color_contrast_ratio_max() {
            let black = Color::new(0, 0, 0);
            let white = Color::new(255, 255, 255);
            let ratio = black.contrast_ratio(&white);
            assert!((ratio - 21.0).abs() < 0.5);
        }

        #[test]
        fn h0_a11y_10_color_contrast_ratio_min() {
            let red = Color::new(255, 0, 0);
            let ratio = red.contrast_ratio(&red);
            assert!((ratio - 1.0).abs() < 0.01);
        }
    }

    mod h0_wcag_tests {
        use super::*;

        #[test]
        fn h0_a11y_11_meets_wcag_aa_normal_pass() {
            let black = Color::new(0, 0, 0);
            let white = Color::new(255, 255, 255);
            assert!(black.meets_wcag_aa_normal(&white));
        }

        #[test]
        fn h0_a11y_12_meets_wcag_aa_normal_fail() {
            let light_gray = Color::new(200, 200, 200);
            let white = Color::new(255, 255, 255);
            assert!(!light_gray.meets_wcag_aa_normal(&white));
        }

        #[test]
        fn h0_a11y_13_meets_wcag_aa_large_pass() {
            let gray = Color::new(100, 100, 100);
            let white = Color::new(255, 255, 255);
            assert!(gray.meets_wcag_aa_large(&white));
        }

        #[test]
        fn h0_a11y_14_meets_wcag_aa_ui_pass() {
            let gray = Color::new(100, 100, 100);
            let white = Color::new(255, 255, 255);
            assert!(gray.meets_wcag_aa_ui(&white));
        }

        #[test]
        fn h0_a11y_15_min_contrast_normal_constant() {
            assert!((MIN_CONTRAST_NORMAL - 4.5).abs() < 0.01);
        }

        #[test]
        fn h0_a11y_16_min_contrast_large_constant() {
            assert!((MIN_CONTRAST_LARGE - 3.0).abs() < 0.01);
        }

        #[test]
        fn h0_a11y_17_min_contrast_ui_constant() {
            assert!((MIN_CONTRAST_UI - 3.0).abs() < 0.01);
        }

        #[test]
        fn h0_a11y_18_color_equality() {
            let color1 = Color::new(100, 100, 100);
            let color2 = Color::new(100, 100, 100);
            assert_eq!(color1, color2);
        }

        #[test]
        fn h0_a11y_19_color_clone() {
            let color = Color::new(50, 100, 150);
            let cloned = color;
            assert_eq!(cloned.r, 50);
        }

        #[test]
        fn h0_a11y_20_color_debug() {
            let color = Color::new(128, 128, 128);
            let debug = format!("{:?}", color);
            assert!(debug.contains("Color"));
        }
    }

    mod h0_contrast_analysis_tests {
        use super::*;

        #[test]
        fn h0_a11y_21_contrast_analysis_empty() {
            let analysis = ContrastAnalysis::empty();
            assert_eq!(analysis.pairs_analyzed, 0);
        }

        #[test]
        fn h0_a11y_22_contrast_analysis_passes_wcag_empty() {
            let analysis = ContrastAnalysis::empty();
            assert!(analysis.passes_wcag_aa);
        }

        #[test]
        fn h0_a11y_23_contrast_analysis_add_pair_count() {
            let mut analysis = ContrastAnalysis::empty();
            analysis.add_pair(Color::new(0, 0, 0), Color::new(255, 255, 255), "test");
            assert_eq!(analysis.pairs_analyzed, 1);
        }

        #[test]
        fn h0_a11y_24_contrast_analysis_add_failing_pair() {
            let mut analysis = ContrastAnalysis::empty();
            analysis.add_pair(Color::new(200, 200, 200), Color::new(255, 255, 255), "fail");
            assert!(!analysis.passes_wcag_aa);
        }

        #[test]
        fn h0_a11y_25_contrast_analysis_failing_pairs_list() {
            let mut analysis = ContrastAnalysis::empty();
            analysis.add_pair(Color::new(220, 220, 220), Color::new(255, 255, 255), "low");
            assert_eq!(analysis.failing_pairs.len(), 1);
        }

        #[test]
        fn h0_a11y_26_contrast_analysis_min_ratio() {
            let mut analysis = ContrastAnalysis::empty();
            analysis.add_pair(Color::new(0, 0, 0), Color::new(255, 255, 255), "high");
            assert!(analysis.min_ratio > 20.0);
        }

        #[test]
        fn h0_a11y_27_contrast_analysis_max_ratio() {
            let mut analysis = ContrastAnalysis::empty();
            analysis.add_pair(Color::new(0, 0, 0), Color::new(255, 255, 255), "high");
            assert!(analysis.max_ratio > 20.0);
        }

        #[test]
        fn h0_a11y_28_contrast_analysis_avg_ratio() {
            let mut analysis = ContrastAnalysis::empty();
            analysis.add_pair(Color::new(0, 0, 0), Color::new(255, 255, 255), "high");
            assert!(analysis.avg_ratio > 20.0);
        }

        #[test]
        fn h0_a11y_29_contrast_pair_context() {
            let pair = ContrastPair {
                foreground: Color::new(0, 0, 0),
                background: Color::new(255, 255, 255),
                ratio: 21.0,
                context: "button text".to_string(),
            };
            assert_eq!(pair.context, "button text");
        }

        #[test]
        fn h0_a11y_30_contrast_pair_ratio() {
            let pair = ContrastPair {
                foreground: Color::new(0, 0, 0),
                background: Color::new(255, 255, 255),
                ratio: 21.0,
                context: "test".to_string(),
            };
            assert!((pair.ratio - 21.0).abs() < 0.01);
        }
    }

    mod h0_audit_tests {
        use super::*;

        #[test]
        fn h0_a11y_31_audit_new_score() {
            let audit = AccessibilityAudit::new();
            assert_eq!(audit.score, 100);
        }

        #[test]
        fn h0_a11y_32_audit_new_passes() {
            let audit = AccessibilityAudit::new();
            assert!(audit.passes());
        }

        #[test]
        fn h0_a11y_33_audit_default() {
            let audit = AccessibilityAudit::default();
            assert_eq!(audit.score, 100);
        }

        #[test]
        fn h0_a11y_34_audit_add_critical_issue() {
            let mut audit = AccessibilityAudit::new();
            audit.add_issue(AccessibilityIssue::new(
                "2.4.7",
                "No focus",
                Severity::Critical,
            ));
            assert_eq!(audit.score, 70);
        }

        #[test]
        fn h0_a11y_35_audit_add_major_issue() {
            let mut audit = AccessibilityAudit::new();
            audit.add_issue(AccessibilityIssue::new(
                "1.4.3",
                "Low contrast",
                Severity::Major,
            ));
            assert_eq!(audit.score, 80);
        }

        #[test]
        fn h0_a11y_36_audit_add_minor_issue() {
            let mut audit = AccessibilityAudit::new();
            audit.add_issue(AccessibilityIssue::new("2.3.3", "Motion", Severity::Minor));
            assert_eq!(audit.score, 90);
        }

        #[test]
        fn h0_a11y_37_audit_add_info_issue() {
            let mut audit = AccessibilityAudit::new();
            audit.add_issue(AccessibilityIssue::new("1.1.1", "Info", Severity::Info));
            assert_eq!(audit.score, 100);
        }

        #[test]
        fn h0_a11y_38_audit_has_focus_indicators() {
            let audit = AccessibilityAudit::new();
            assert!(audit.has_focus_indicators);
        }

        #[test]
        fn h0_a11y_39_audit_respects_reduced_motion() {
            let audit = AccessibilityAudit::new();
            assert!(audit.respects_reduced_motion);
        }

        #[test]
        fn h0_a11y_40_audit_keyboard_issues_empty() {
            let audit = AccessibilityAudit::new();
            assert!(audit.keyboard_issues.is_empty());
        }
    }

    mod h0_issue_tests {
        use super::*;

        #[test]
        fn h0_a11y_41_issue_wcag_code() {
            let issue = AccessibilityIssue::new("1.4.3", "test", Severity::Major);
            assert_eq!(issue.wcag_code, "1.4.3");
        }

        #[test]
        fn h0_a11y_42_issue_description() {
            let issue = AccessibilityIssue::new("1.4.3", "Low contrast", Severity::Major);
            assert_eq!(issue.description, "Low contrast");
        }

        #[test]
        fn h0_a11y_43_issue_with_context() {
            let issue = AccessibilityIssue::new("1.4.3", "test", Severity::Major)
                .with_context("Submit button");
            assert_eq!(issue.context, Some("Submit button".to_string()));
        }

        #[test]
        fn h0_a11y_44_issue_with_fix() {
            let issue = AccessibilityIssue::new("1.4.3", "test", Severity::Major)
                .with_fix("Increase contrast");
            assert_eq!(issue.fix_suggestion, Some("Increase contrast".to_string()));
        }

        #[test]
        fn h0_a11y_45_severity_critical() {
            let issue = AccessibilityIssue::new("2.4.7", "test", Severity::Critical);
            assert!(matches!(issue.severity, Severity::Critical));
        }

        #[test]
        fn h0_a11y_46_severity_major() {
            let issue = AccessibilityIssue::new("1.4.3", "test", Severity::Major);
            assert!(matches!(issue.severity, Severity::Major));
        }

        #[test]
        fn h0_a11y_47_severity_minor() {
            let issue = AccessibilityIssue::new("2.3.3", "test", Severity::Minor);
            assert!(matches!(issue.severity, Severity::Minor));
        }

        #[test]
        fn h0_a11y_48_severity_info() {
            let issue = AccessibilityIssue::new("1.1.1", "test", Severity::Info);
            assert!(matches!(issue.severity, Severity::Info));
        }

        #[test]
        fn h0_a11y_49_keyboard_issue_struct() {
            let issue = KeyboardIssue {
                description: "Cannot tab to element".to_string(),
                element: Some("button".to_string()),
                wcag: "2.1.1".to_string(),
            };
            assert_eq!(issue.wcag, "2.1.1");
        }

        #[test]
        fn h0_a11y_50_focus_config_default_values() {
            let config = FocusConfig::default();
            assert!((config.min_outline_width - 2.0).abs() < 0.001);
            assert!((config.min_contrast - 3.0).abs() < 0.001);
        }
    }

    mod h0_flash_detector_tests {
        use super::*;

        #[test]
        fn h0_a11y_51_flash_detector_new() {
            let detector = FlashDetector::new();
            assert!((detector.max_flash_rate - 3.0).abs() < 0.01);
        }

        #[test]
        fn h0_a11y_52_flash_detector_default_rate() {
            let detector = FlashDetector::default();
            assert!((detector.max_flash_rate - 3.0).abs() < 0.01);
        }

        #[test]
        fn h0_a11y_53_flash_detector_default_red_intensity() {
            let detector = FlashDetector::default();
            assert!((detector.max_red_intensity - 0.8).abs() < 0.01);
        }

        #[test]
        fn h0_a11y_54_flash_detector_default_area() {
            let detector = FlashDetector::default();
            assert!((detector.max_flash_area - 0.25).abs() < 0.01);
        }

        #[test]
        fn h0_a11y_55_flash_result_safe() {
            let detector = FlashDetector::new();
            let result = detector.analyze(0.01, 0.1, 0.05, 1.0);
            assert!(result.is_safe);
        }

        #[test]
        fn h0_a11y_56_flash_result_unsafe_rate() {
            let detector = FlashDetector::new();
            let result = detector.analyze(0.2, 0.1, 0.1, 0.05); // 20 Hz
            assert!(!result.is_safe);
        }

        #[test]
        fn h0_a11y_57_flash_result_red_exceeded() {
            let detector = FlashDetector::new();
            let result = detector.analyze(0.1, 0.95, 0.1, 1.0);
            assert!(result.red_flash_exceeded);
        }

        #[test]
        fn h0_a11y_58_flash_result_area() {
            let detector = FlashDetector::new();
            let result = detector.analyze(0.1, 0.1, 0.3, 1.0);
            assert!((result.flash_area - 0.3).abs() < 0.01);
        }

        #[test]
        fn h0_a11y_59_flash_result_warning_present() {
            let detector = FlashDetector::new();
            let result = detector.analyze(0.2, 0.1, 0.1, 0.05);
            assert!(result.warning.is_some());
        }

        #[test]
        fn h0_a11y_60_flash_result_warning_none() {
            let detector = FlashDetector::new();
            let result = detector.analyze(0.01, 0.1, 0.05, 1.0);
            assert!(result.warning.is_none());
        }
    }

    mod h0_validator_tests {
        use super::*;

        #[test]
        fn h0_a11y_61_validator_new() {
            let validator = AccessibilityValidator::new();
            assert!(validator.config.check_contrast);
        }

        #[test]
        fn h0_a11y_62_validator_with_config() {
            let config = AccessibilityConfig {
                check_contrast: false,
                ..Default::default()
            };
            let validator = AccessibilityValidator::with_config(config);
            assert!(!validator.config.check_contrast);
        }

        #[test]
        fn h0_a11y_63_validator_analyze_contrast_pass() {
            let validator = AccessibilityValidator::new();
            let result = validator.analyze_contrast(&[(
                Color::new(0, 0, 0),
                Color::new(255, 255, 255),
                "text",
            )]);
            assert!(result.passes_wcag_aa);
        }

        #[test]
        fn h0_a11y_64_validator_analyze_contrast_fail() {
            let validator = AccessibilityValidator::new();
            let result = validator.analyze_contrast(&[(
                Color::new(200, 200, 200),
                Color::new(255, 255, 255),
                "text",
            )]);
            assert!(!result.passes_wcag_aa);
        }

        #[test]
        fn h0_a11y_65_validator_check_reduced_motion_true() {
            let validator = AccessibilityValidator::new();
            assert!(validator.check_reduced_motion(true));
        }

        #[test]
        fn h0_a11y_66_validator_check_reduced_motion_false() {
            let validator = AccessibilityValidator::new();
            assert!(!validator.check_reduced_motion(false));
        }

        #[test]
        fn h0_a11y_67_validator_validate_focus_pass() {
            let validator = AccessibilityValidator::new();
            assert!(validator.validate_focus(true).is_ok());
        }

        #[test]
        fn h0_a11y_68_validator_validate_focus_fail() {
            let validator = AccessibilityValidator::new();
            assert!(validator.validate_focus(false).is_err());
        }

        #[test]
        fn h0_a11y_69_validator_audit_full_pass() {
            let validator = AccessibilityValidator::new();
            let audit = validator.audit(
                &[(Color::new(0, 0, 0), Color::new(255, 255, 255), "text")],
                true,
                true,
            );
            assert!(audit.passes());
        }

        #[test]
        fn h0_a11y_70_validator_audit_contrast_fail() {
            let validator = AccessibilityValidator::new();
            let audit = validator.audit(
                &[(Color::new(200, 200, 200), Color::new(255, 255, 255), "text")],
                true,
                true,
            );
            assert!(!audit.contrast.passes_wcag_aa);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod target_size_tests {
    use super::*;

    // Planted fixtures for the target-size rule (WCAG 2.5.8 AA, #7904).
    // The minimum interactive target is 24x24 CSS px.

    #[test]
    fn target_clean_fixture_passes() {
        let mut audit = AccessibilityAudit::new();
        audit.check_target_size(&[(44.0, 44.0, "submit button")]);
        assert!(audit.passes());
        assert!(audit.issues.is_empty());
        assert_eq!(audit.score, 100);
    }

    #[test]
    fn target_planted_small_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_target_size(&[(16.0, 16.0, "close icon")]);
        assert!(!audit.passes());
        assert_eq!(audit.issues.len(), 1);
        let issue = &audit.issues[0];
        assert_eq!(issue.wcag_code, "2.5.8");
        assert_eq!(issue.severity, Severity::Major);
        assert_eq!(issue.context.as_deref(), Some("close icon"));
    }

    #[test]
    fn target_one_short_dimension_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_target_size(&[(80.0, 12.0, "tab strip link")]);
        assert_eq!(audit.issues.len(), 1);
        assert_eq!(audit.issues[0].context.as_deref(), Some("tab strip link"));
    }

    #[test]
    fn target_exact_minimum_passes() {
        let mut audit = AccessibilityAudit::new();
        audit.check_target_size(&[(24.0, 24.0, "edge target")]);
        assert!(audit.issues.is_empty());
    }

    #[test]
    fn target_refuses_each_small_and_keeps_clean_ones() {
        let mut audit = AccessibilityAudit::new();
        audit.check_target_size(&[
            (48.0, 48.0, "play"),
            (10.0, 10.0, "dot one"),
            (24.0, 24.0, "menu"),
            (8.0, 30.0, "dot two"),
        ]);
        assert_eq!(audit.issues.len(), 2);
        assert_eq!(audit.score, 60);
    }

    #[test]
    fn target_nan_width_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_target_size(&[(f32::NAN, 48.0, "nan-w")]);
        assert_eq!(audit.issues.len(), 1);
    }

    #[test]
    fn target_nan_height_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_target_size(&[(48.0, f32::NAN, "nan-h")]);
        assert_eq!(audit.issues.len(), 1);
    }

    #[test]
    fn target_infinity_width_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_target_size(&[(f32::INFINITY, 48.0, "inf-w")]);
        assert!(!audit.passes());
        assert_eq!(audit.issues.len(), 1);
        assert_eq!(audit.issues[0].wcag_code, "2.5.8");
        assert_eq!(audit.issues[0].severity, Severity::Major);
        assert_eq!(audit.issues[0].context.as_deref(), Some("inf-w"));
    }

    #[test]
    fn target_infinity_height_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_target_size(&[(48.0, f32::INFINITY, "inf-h")]);
        assert!(!audit.passes());
        assert_eq!(audit.issues.len(), 1);
        assert_eq!(audit.issues[0].wcag_code, "2.5.8");
        assert_eq!(audit.issues[0].severity, Severity::Major);
        assert_eq!(audit.issues[0].context.as_deref(), Some("inf-h"));
    }

    #[test]
    fn target_negative_and_zero_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_target_size(&[(0.0, 48.0, "zero-w"), (-30.0, 48.0, "neg-w")]);
        assert!(!audit.passes());
        assert_eq!(audit.issues.len(), 2);
        assert!(audit.issues.iter().all(|i| i.wcag_code == "2.5.8"));
    }

    #[test]
    fn target_same_input_same_result() {
        let targets = &[(16.0, 16.0, "small"), (32.0, 32.0, "clean")];
        let mut a = AccessibilityAudit::new();
        let mut b = AccessibilityAudit::new();
        a.check_target_size(targets);
        b.check_target_size(targets);
        assert_eq!(a.score, b.score);
        assert_eq!(a.issues.len(), b.issues.len());
    }

    #[test]
    fn target_min_constant_exported_at_crate_root() {
        assert!((crate::MIN_TARGET_SIZE_CSS_PX - 24.0).abs() < f32::EPSILON);
    }
}

#[cfg(test)]
mod landmark_rule_tests {
    use super::*;

    // Planted fixtures for the main-landmark rule (WCAG 2.4.1 / 1.3.1, #7889).

    #[test]
    fn landmark_clean_fixture_passes() {
        let mut audit = AccessibilityAudit::new();
        audit.check_landmarks("<header>H</header><main><h1>T</h1></main><footer>F</footer>");
        assert!(audit.passes(), "{:?}", audit.issues);
        assert!(audit.issues.is_empty());
    }

    #[test]
    fn landmark_role_main_passes() {
        let mut audit = AccessibilityAudit::new();
        audit.check_landmarks(r#"<div role="main"><p>body</p></div>"#);
        assert!(audit.issues.is_empty());
    }

    #[test]
    fn landmark_missing_main_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_landmarks("<div><p>no landmark here</p></div>");
        assert!(!audit.passes());
        assert_eq!(audit.issues.len(), 1);
        assert_eq!(audit.issues[0].wcag_code, "2.4.1");
        assert_eq!(audit.issues[0].severity, Severity::Major);
    }

    #[test]
    fn landmark_closing_main_does_not_count() {
        let mut audit = AccessibilityAudit::new();
        audit.check_landmarks("<p>x</p></main>");
        assert_eq!(audit.issues.len(), 1);
        assert_eq!(audit.issues[0].wcag_code, "2.4.1");
    }

    #[test]
    fn landmark_two_mains_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_landmarks(r#"<main>a</main><div role="main">b</div>"#);
        assert_eq!(audit.issues.len(), 1);
        assert_eq!(audit.issues[0].wcag_code, "1.3.1");
        assert!(audit.issues[0].description.contains("2 main landmarks"));
    }

    #[test]
    fn landmark_same_page_same_result() {
        let html = "<div>no main</div>";
        let mut a = AccessibilityAudit::new();
        let mut b = AccessibilityAudit::new();
        a.check_landmarks(html);
        b.check_landmarks(html);
        assert_eq!(a.score, b.score);
        assert_eq!(a.issues.len(), b.issues.len());
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod contrast_rule_tests {
    use super::*;

    // Planted fixtures for the text-contrast rule (WCAG 1.4.3, #7889).
    // #999999 on white is about 2.85:1, below the 4.5:1 normal-text floor.
    const LIGHT_GREY: Color = Color::new(0x99, 0x99, 0x99);
    const WHITE: Color = Color::new(255, 255, 255);
    const BLACK: Color = Color::new(0, 0, 0);

    #[test]
    fn contrast_clean_fixture_passes() {
        let mut audit = AccessibilityAudit::new();
        audit.check_contrast(&[(BLACK, WHITE, "body text")]);
        assert!(audit.passes());
        assert!(audit.issues.is_empty());
        assert_eq!(audit.score, 100);
    }

    #[test]
    fn contrast_planted_low_ratio_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_contrast(&[(LIGHT_GREY, WHITE, "footer link")]);
        assert!(!audit.passes());
        assert_eq!(audit.issues.len(), 1);
        let issue = &audit.issues[0];
        assert_eq!(issue.wcag_code, "1.4.3");
        assert_eq!(issue.severity, Severity::Major);
        assert_eq!(issue.context.as_deref(), Some("footer link"));
        assert!(!audit.contrast.passes_wcag_aa);
        assert_eq!(audit.contrast.failing_pairs.len(), 1);
    }

    #[test]
    fn contrast_refuses_each_failing_pair_and_keeps_clean_ones() {
        let mut audit = AccessibilityAudit::new();
        audit.check_contrast(&[
            (BLACK, WHITE, "heading"),
            (LIGHT_GREY, WHITE, "caption"),
            (LIGHT_GREY, WHITE, "hint"),
        ]);
        assert_eq!(audit.issues.len(), 2);
        assert_eq!(audit.contrast.pairs_analyzed, 3);
        assert_eq!(audit.score, 60);
    }
}

#[cfg(test)]
mod focus_order_rule_tests {
    use super::*;

    // Planted fixtures for the focus-order rule (WCAG 2.4.3, #7889).

    #[test]
    fn focus_clean_fixture_passes() {
        let mut audit = AccessibilityAudit::new();
        audit.check_focus_order(
            r#"<a href="/x">x</a><div tabindex="0">d</div><p tabindex="-1">p</p>"#,
        );
        assert!(audit.passes(), "{:?}", audit.issues);
        assert!(audit.issues.is_empty());
    }

    #[test]
    fn focus_positive_tabindex_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_focus_order(r#"<button tabindex="3">go</button>"#);
        assert_eq!(audit.issues.len(), 1);
        assert_eq!(audit.issues[0].wcag_code, "2.4.3");
        assert_eq!(audit.issues[0].severity, Severity::Major);
        assert_eq!(audit.issues[0].context.as_deref(), Some("<button>"));
    }

    #[test]
    fn focus_each_positive_element_refused() {
        let mut audit = AccessibilityAudit::new();
        audit.check_focus_order(
            r#"<a tabindex="2">a</a><input tabindex="1"><b tabindex="0">ok</b>"#,
        );
        assert_eq!(audit.issues.len(), 2);
    }

    #[test]
    fn focus_non_numeric_tabindex_ignored() {
        let mut audit = AccessibilityAudit::new();
        audit.check_focus_order(r#"<div tabindex="abc">x</div>"#);
        assert!(audit.issues.is_empty());
    }

    #[test]
    fn focus_same_page_same_result() {
        let html = r#"<a tabindex="5">a</a>"#;
        let mut a = AccessibilityAudit::new();
        let mut b = AccessibilityAudit::new();
        a.check_focus_order(html);
        b.check_focus_order(html);
        assert_eq!(a.score, b.score);
        assert_eq!(a.issues.len(), b.issues.len());
    }
}

#[cfg(test)]
mod seo_and_category_score_tests {
    use super::*;

    const CLEAN: &str = concat!(
        r#"<!doctype html><html lang="en"><head>"#,
        r#"<title>Probar Demo</title>"#,
        r#"<meta name="description" content="A clean test fixture page used to verify deterministic accessibility and SEO scoring in Probar.">"#,
        r#"<meta name="viewport" content="width=device-width, initial-scale=1">"#,
        r#"</head><body><main><h1>Probar</h1><img src="a.png" alt="Logo"></main></body></html>"#,
    );

    #[test]
    fn seo_weights_sum_to_100_and_clean_page_scores_100() {
        let seo_sum: u16 = SEO_AUDIT_WEIGHTS.iter().map(|(_, w)| u16::from(*w)).sum();
        assert_eq!(seo_sum, 100);
        assert_eq!(
            u16::from(ACCESSIBILITY_CATEGORY_WEIGHT) + u16::from(SEO_CATEGORY_WEIGHT),
            100
        );
        let seo = SeoAudit::run(CLEAN);
        assert_eq!(seo.score, 100);
        assert!(seo.passes());
        assert_eq!(seo.checks.len(), SEO_AUDIT_WEIGHTS.len());
        assert_eq!(
            CategoryScores::audit_html(CLEAN),
            CategoryScores {
                accessibility: 100,
                seo: 100,
                combined: 100
            }
        );
    }

    #[test]
    fn seo_planted_failure_of_each_audit_lowers_score() {
        let short = "x".repeat(SEO_META_DESC_MIN_LEN - 1);
        let long = "x".repeat(SEO_META_DESC_MAX_LEN + 1);
        let desc = r#"<meta name="description" content="A clean test fixture page used to verify deterministic accessibility and SEO scoring in Probar.">"#;
        let vp = r#"<meta name="viewport" content="width=device-width, initial-scale=1">"#;
        let cases: Vec<(&str, u8, String)> = vec![
            (
                "title-present",
                20,
                CLEAN.replace("<title>Probar Demo</title>", ""),
            ),
            ("title-present", 20, CLEAN.replace("Probar Demo", "&nbsp;")),
            ("meta-description", 20, CLEAN.replace(desc, "")),
            (
                "meta-description",
                20,
                CLEAN.replace(
                    desc,
                    &format!(r#"<meta name="description" content="{short}">"#),
                ),
            ),
            (
                "meta-description",
                20,
                CLEAN.replace(
                    desc,
                    &format!(r#"<meta name="description" content="{long}">"#),
                ),
            ),
            (
                "single-h1",
                15,
                CLEAN.replace("<h1>Probar</h1>", "<p>No heading</p>"),
            ),
            (
                "single-h1",
                15,
                CLEAN.replace("<h1>Probar</h1>", "<h1>A</h1><h1>B</h1>"),
            ),
            ("html-lang", 15, CLEAN.replace(r#" lang="en""#, "")),
            (
                "html-lang",
                15,
                CLEAN.replace(r#"lang="en""#, r#"lang="  ""#),
            ),
            ("viewport-meta", 15, CLEAN.replace(vp, "")),
            (
                "viewport-meta",
                15,
                CLEAN.replace("width=device-width, ", ""),
            ),
            ("image-alts", 15, CLEAN.replace(r#" alt="Logo""#, "")),
        ];
        for (id, weight, html) in cases {
            let seo = SeoAudit::run(&html);
            assert_eq!(seo.score, 100 - weight, "{id}: {:?}", seo.checks);
            assert!(!seo.passes());
            assert!(seo.checks.iter().any(|c| c.id == id && !c.passed), "{id}");
            assert!(CategoryScores::audit_html(&html).combined < 100, "{id}");
        }
    }

    #[test]
    fn a11y_planted_failure_lowers_combined_score() {
        let no_main = CLEAN
            .replace("<main>", "<div>")
            .replace("</main>", "</div>");
        let cat = CategoryScores::audit_html(&no_main);
        assert_eq!(cat.seo, 100);
        assert!(cat.accessibility < 100 && cat.combined < 100);
        let mut a11y = AccessibilityAudit::new();
        a11y.check_contrast(&[(
            Color::new(0x99, 0x99, 0x99),
            Color::new(255, 255, 255),
            "hint",
        )]);
        let from_audits = CategoryScores::from_audits(&a11y, &SeoAudit::run(CLEAN));
        assert_eq!(from_audits.seo, 100);
        assert!(from_audits.accessibility < 100 && from_audits.combined < 100);
    }

    #[test]
    fn seo_and_combined_same_page_same_score_twice() {
        let partial = CLEAN
            .replace("<title>Probar Demo</title>", "")
            .replace("<main>", "<div>")
            .replace("</main>", "</div>");
        let cases: &[(&str, CategoryScores)] = &[
            (
                CLEAN,
                CategoryScores {
                    accessibility: 100,
                    seo: 100,
                    combined: 100,
                },
            ),
            (
                &partial,
                CategoryScores {
                    accessibility: 80,
                    seo: 80,
                    combined: 80,
                },
            ),
            (
                r#"<div><img src="x.png"></div>"#,
                CategoryScores {
                    accessibility: 50,
                    seo: 0,
                    combined: 25,
                },
            ),
        ];
        for (html, expected) in cases {
            let s1 = SeoAudit::run(html);
            let s2 = SeoAudit::run(html);
            assert_eq!(s1, s2);
            let c1 = CategoryScores::audit_html(html);
            let c2 = CategoryScores::audit_html(html);
            assert_eq!(c1, c2);
            assert_eq!(c1, *expected);
        }
    }

    #[test]
    fn seo_all_failing_scores_zero_and_decorative_img_passes() {
        let bad = SeoAudit::run(r#"<div><img src="x.png"></div>"#);
        assert_eq!(bad.score, 0);
        assert!(!bad.passes());
        let decorative = CLEAN.replace(
            r#"<img src="a.png" alt="Logo">"#,
            r#"<img src="a.png" alt=""><img src="b.png" role="presentation">"#,
        );
        assert_eq!(SeoAudit::run(&decorative).score, 100);
    }

    #[test]
    fn unrun_a11y_audit_does_not_score_100_or_inflate_combined() {
        let bad = SeoAudit::run(r#"<div><img src="x.png"></div>"#);
        assert_eq!(bad.score, 0);
        let unrun = AccessibilityAudit::new();
        let scores = CategoryScores::from_audits(&unrun, &bad);
        assert_eq!(scores.accessibility, 0);
        assert_eq!(scores.seo, 0);
        assert_eq!(scores.combined, 0);

        let clean_seo = SeoAudit::run(CLEAN);
        let half = CategoryScores::from_audits(&unrun, &clean_seo);
        assert_eq!(half.accessibility, 0);
        assert_eq!(half.seo, 100);
        assert_eq!(half.combined, 50);

        // Empty-slice checks measure nothing and must not credit 100.
        let mut empty_checks = AccessibilityAudit::new();
        empty_checks.check_contrast(&[]);
        empty_checks.check_target_size(&[]);
        assert_eq!(CategoryScores::from_audits(&empty_checks, &bad).combined, 0);

        // Validator with all checks disabled measures nothing.
        let disabled = AccessibilityValidator::with_config(AccessibilityConfig {
            check_contrast: false,
            check_focus: false,
            check_reduced_motion: false,
            check_keyboard: false,
            ..Default::default()
        });
        let unmeasured_validator = disabled.audit(&[], true, true);
        assert_eq!(
            CategoryScores::from_audits(&unmeasured_validator, &bad).combined,
            0
        );

        // Once a real check runs and passes, from_audits credits 100.
        let mut measured = AccessibilityAudit::new();
        measured.check_contrast(&[(Color::new(0, 0, 0), Color::new(255, 255, 255), "body")]);
        assert_eq!(
            CategoryScores::from_audits(&measured, &clean_seo),
            CategoryScores {
                accessibility: 100,
                seo: 100,
                combined: 100,
            }
        );

        // Validator with default checks enabled is measured.
        let measured_validator = AccessibilityValidator::new().audit(
            &[(Color::new(0, 0, 0), Color::new(255, 255, 255), "body")],
            true,
            true,
        );
        assert_eq!(
            CategoryScores::from_audits(&measured_validator, &clean_seo),
            CategoryScores {
                accessibility: 100,
                seo: 100,
                combined: 100,
            }
        );

        // An unrun SeoAudit (empty checks) must not pass or credit 100.
        let empty_seo = SeoAudit {
            checks: Vec::new(),
            score: 100,
        };
        assert!(!empty_seo.passes());
        assert_eq!(
            CategoryScores::from_audits(&measured, &empty_seo),
            CategoryScores {
                accessibility: 100,
                seo: 0,
                combined: 50,
            }
        );
    }

    #[test]
    fn commented_out_tags_are_not_credited() {
        let commented_title = CLEAN.replace(
            "<title>Probar Demo</title>",
            "<!--<title>Probar Demo</title>-->",
        );
        let seo = SeoAudit::run(&commented_title);
        assert_eq!(seo.score, 80, "{:?}", seo.checks);
        assert!(seo
            .checks
            .iter()
            .any(|c| c.id == "title-present" && !c.passed));

        let commented_h1 = CLEAN.replace("<h1>Probar</h1>", "<!--<h1>Probar</h1>-->");
        assert!(SeoAudit::run(&commented_h1)
            .checks
            .iter()
            .any(|c| c.id == "single-h1" && !c.passed));

        let commented_main = CLEAN
            .replace("<main>", "<!--<main>-->")
            .replace("</main>", "<!--</main>-->");
        assert!(CategoryScores::audit_html(&commented_main).accessibility < 100);

        let extra_commented = format!(r#"{CLEAN}<!-- <h1>Extra</h1><img src="x.png"> -->"#);
        assert_eq!(
            CategoryScores::audit_html(&extra_commented),
            CategoryScores {
                accessibility: 100,
                seo: 100,
                combined: 100,
            }
        );

        let unterminated = CLEAN.replace(
            "<title>Probar Demo</title>",
            "<!--<title>Probar Demo</title>",
        );
        assert!(SeoAudit::run(&unterminated)
            .checks
            .iter()
            .any(|c| c.id == "title-present" && !c.passed));
    }

    #[test]
    fn html5_comment_end_forms_do_not_hide_live_tags() {
        // HTML5 §13.2.5.42–50: <!-->, <!--->, <!---->, <!----!>, and --!> close comments.
        for html in [
            r#"<!--><img src="x.png">"#,
            r#"<!---><img src="x.png">"#,
            r#"<!----><img src="x.png">"#,
            r#"<!----!><img src="x.png">"#,
            r#"<!-- x --!><img src="x.png"><!-- y -->"#,
        ] {
            let seo = SeoAudit::run(html);
            assert!(
                seo.checks.iter().any(|c| c.id == "image-alts" && !c.passed),
                "image-alts should fail for {html}"
            );
            let mut a11y = AccessibilityAudit::new();
            a11y.check_markup(html);
            assert_eq!(
                a11y.issues.len(),
                1,
                "check_markup should flag missing alt for {html}: {:?}",
                a11y.issues
            );
        }

        // Same check for nameless buttons after abrupt/bang comment closes.
        for html in [
            "<!--><button></button>",
            "<!---><button></button>",
            "<!-- x --!><button></button><!-- y -->",
        ] {
            let mut a11y = AccessibilityAudit::new();
            a11y.check_markup(html);
            assert_eq!(a11y.issues.len(), 1, "{html}: {:?}", a11y.issues);
        }

        // Single dash before `!>` (`<!---!>`) does NOT close an HTML5 comment.
        let mut unclosed = AccessibilityAudit::new();
        unclosed.check_markup(r#"<!---!><img src="x.png">"#);
        assert!(unclosed.issues.is_empty(), "{:?}", unclosed.issues);
    }

    #[test]
    fn comment_opener_inside_attribute_value_does_not_hide_live_tags() {
        // `<!--` inside a quoted attribute value is not a comment (HTML5 tokenizer: attribute
        // value state), so the `<img>` after it is live markup and must still fail.
        for html in [
            r#"<html lang="en"><body><main><p title="<!--"></p><img src="a.png"></main></body></html>"#,
            r#"<p title='<!--'></p><img src="a.png">"#,
            r#"<a href=x title="<!-- --!>"></a><img src="a.png">"#,
        ] {
            let seo = SeoAudit::run(html);
            assert!(
                seo.checks.iter().any(|c| c.id == "image-alts" && !c.passed),
                "image-alts should fail for {html}"
            );
            let mut a11y = AccessibilityAudit::new();
            a11y.check_markup(html);
            assert_eq!(a11y.issues.len(), 1, "{html}: {:?}", a11y.issues);
            assert!(scan_tags(html).iter().any(|t| t.name == "img"), "{html}");
        }
        let scores = CategoryScores::audit_html(
            r#"<html><body><main><p title="<!--"></p><img src="a.png"></main></body></html>"#,
        );
        assert!(scores.accessibility < 100, "{scores:?}");
        assert!(scores.combined < 100, "{scores:?}");
    }

    #[test]
    fn viewport_width_directive_rejects_substrings_and_non_positive_values() {
        let vp = r#"<meta name="viewport" content="width=device-width, initial-scale=1">"#;
        for bad_content in [
            "min-width=0",
            "maximum-width=1",
            "width=0",
            "width=-100",
            "width=NaN",
            "width=inf",
            "width=",
            "width=auto",
        ] {
            let html = CLEAN.replace(
                vp,
                &format!(r#"<meta name="viewport" content="{bad_content}">"#),
            );
            let seo = SeoAudit::run(&html);
            assert_eq!(seo.score, 85, "{bad_content}: {:?}", seo.checks);
            assert!(
                seo.checks
                    .iter()
                    .any(|c| c.id == "viewport-meta" && !c.passed),
                "{bad_content}"
            );
        }

        for good_content in [
            "width=device-width, initial-scale=1",
            "initial-scale=1; WIDTH = 320",
            "width=1024",
        ] {
            let html = CLEAN.replace(
                vp,
                &format!(r#"<meta name="viewport" content="{good_content}">"#),
            );
            let seo = SeoAudit::run(&html);
            assert_eq!(seo.score, 100, "{good_content}: {:?}", seo.checks);
        }
    }

    #[test]
    fn from_audits_ignores_forged_public_score_fields() {
        let mut measured_clean = AccessibilityAudit::new();
        measured_clean.check_contrast(&[(Color::new(0, 0, 0), Color::new(255, 255, 255), "body")]);

        // Forged SeoAudit with failing checks but score set to 100.
        let mut forged_seo = SeoAudit::run(r#"<div><img src="x.png"></div>"#);
        forged_seo.score = 100;
        assert!(!forged_seo.passes());
        let scores = CategoryScores::from_audits(&measured_clean, &forged_seo);
        assert_eq!(scores.seo, 0);
        assert_eq!(scores.combined, 50);

        // Forged AccessibilityAudit with a Critical issue but score raised back to 100.
        let mut forged_a11y = AccessibilityAudit::new();
        forged_a11y.add_issue(AccessibilityIssue::new(
            "2.4.7",
            "No focus",
            Severity::Critical,
        ));
        forged_a11y.score = 100;
        let clean_seo = SeoAudit::run(CLEAN);
        let scores_a11y = CategoryScores::from_audits(&forged_a11y, &clean_seo);
        assert_eq!(scores_a11y.accessibility, 70);
        assert_eq!(scores_a11y.seo, 100);
        assert_eq!(scores_a11y.combined, 85);

        // Zero-weight checks cannot pass or score 100.
        let zero_weight_seo = SeoAudit {
            checks: vec![SeoCheck {
                id: "zero",
                weight: 0,
                passed: true,
            }],
            score: 100,
        };
        assert!(!zero_weight_seo.passes());
        assert_eq!(
            CategoryScores::from_audits(&measured_clean, &zero_weight_seo).seo,
            0
        );

        // All weighted checks passing -> passes() does not rely on a stale score field.
        let mut passing_stale_score = SeoAudit::run(CLEAN);
        passing_stale_score.score = 0;
        assert!(passing_stale_score.passes());
        assert_eq!(
            CategoryScores::from_audits(&measured_clean, &passing_stale_score).seo,
            100
        );
    }

    #[test]
    fn raw_text_script_and_style_comment_openers_do_not_hide_following_markup() {
        let html = r#"<!doctype html><html lang="en"><head>
<script>const marker = "<!--"; const tag = "<title>fake</title>";</script>
<style>/* <!-- unterminated inside style */ .a { color: red; }</style>
<title>Real Page Title</title>
<meta name="description" content="A clean test fixture page used to verify deterministic accessibility and SEO scoring in Probar.">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="canonical" href="https://example.com/">
</head><body><main><h1>Real Heading</h1><img src="missing-alt.png"></main></body></html>"#;

        let mut a11y = AccessibilityAudit::new();
        a11y.check_markup(html);
        assert!(
            a11y.issues.iter().any(|i| i.wcag_code == "1.1.1"),
            "missing-alt <img> after <script>/<style> containing `<!--` must still be audited"
        );
        let seo = SeoAudit::run(html);
        assert!(
            seo.checks
                .iter()
                .find(|c| c.id == "title-present")
                .is_some_and(|c| c.passed),
            "SEO title-present check must see real <title> after <script>/<style>"
        );
        assert!(
            seo.checks
                .iter()
                .find(|c| c.id == "image-alts")
                .is_some_and(|c| !c.passed),
            "SEO image-alts check must still catch missing-alt <img> after <script>/<style>"
        );
        // HTML5 ignores trailing `/` on HTML <script>/<style> (and unquoted URLs ending in `/`),
        // and <textarea> RCDATA must not treat `<!--` as an HTML comment either.
        for raw_case in [
            r#"<script/>var a="<!--";</script><img src="a.png">"#,
            r#"<script data-base=/a/>var a="<!--";</script><img src="a.png">"#,
            r#"<textarea><!--</textarea><img src="a.png">"#,
        ] {
            let mut raw_a11y = AccessibilityAudit::new();
            raw_a11y.check_markup(raw_case);
            assert!(
                raw_a11y.issues.iter().any(|i| i.wcag_code == "1.1.1"),
                "case `{raw_case}` must still audit following <img>"
            );
        }
    }

    #[test]
    fn comment_end_handles_many_standard_and_bang_closed_comments() {
        for (comment, expected_end) in [("<!-- x -->", 10), ("<!-- x --!>", 11)] {
            let mut html = String::with_capacity(comment.len() * 20_000 + 32);
            for _ in 0..20_000 {
                html.push_str(comment);
            }
            html.push_str(r#"<img src="x.png">"#);
            assert_eq!(comment_end(&html, 0), Some(expected_end));
            let tags = scan_tags(&html);
            assert_eq!(tags.len(), 1);
            assert_eq!(tags[0].name, "img");
        }
        // Verify `--!>` earlier than `-->` still closes first.
        let mixed = "<!-- a --!><img src='ok.png'><!-- b -->";
        let mixed_tags = scan_tags(mixed);
        assert_eq!(mixed_tags.len(), 1);
        assert_eq!(mixed_tags[0].name, "img");
    }

    #[test]
    fn check_target_size_marks_measured_for_non_empty_passing_targets() {
        let mut audit = AccessibilityAudit::new();
        assert!(!audit.is_measured());
        audit.check_target_size(&[(44.0, 44.0, "primary-button")]);
        assert!(audit.is_measured());
        assert!(audit.passes());
        assert!(audit.issues.is_empty());
    }

    #[test]
    fn foreign_self_close_title_rcdata_comment_button_and_template_edge_cases() {
        // 1. Foreign (<svg>/<math>) tags are never HTML raw-text/RCDATA: neither
        //    self-closing <style/>/<script/> nor normal <title>/<style> hides markup.
        for svg_case in [
            r#"<svg><style/></svg><img src="x.png">"#,
            r#"<svg><script/></svg><img src="x.png">"#,
            r#"<math><style/></math><img src="x.png">"#,
            r#"<svg><title><img src="x.png"></title></svg>"#,
            r#"<svg><style><!--</style><img src="x.png">-->"#,
        ] {
            let mut a11y = AccessibilityAudit::new();
            a11y.check_markup(svg_case);
            if svg_case.contains("<!--") {
                assert!(
                    a11y.issues.is_empty(),
                    "foreign <svg><style><!--...--> must treat comment as real comment"
                );
            } else {
                assert!(
                    a11y.issues.iter().any(|i| i.wcag_code == "1.1.1"),
                    "foreign tag case `{svg_case}` must not hide <img>"
                );
            }
        }

        // 2. HTML5 raw-text / RCDATA elements (<title>, <xmp>, <iframe>, <noembed>, <noframes>):
        //    `<!--` inside them is literal content, not an HTML comment opener.
        for raw_case in [
            r#"<!doctype html><html lang="en"><head><title><!--</title></head><body><img src="x.png"></body></html>"#,
            r#"<xmp><!--</xmp><img src="x.png">"#,
            r#"<iframe><!--</iframe><img src="x.png">"#,
            r#"<noembed><!--</noembed><img src="x.png">"#,
            r#"<noframes><!--</noframes><img src="x.png">"#,
        ] {
            let mut a11y_raw = AccessibilityAudit::new();
            a11y_raw.check_markup(raw_case);
            assert!(
                a11y_raw.issues.iter().any(|i| i.wcag_code == "1.1.1"),
                "raw-text/RCDATA case `{raw_case}` must not hide following <img>"
            );
        }

        // 3. SVG <title> must not satisfy document SEO title-present.
        let svg_only_title = CLEAN.replace(
            "<title>Probar Demo</title>",
            "<svg><title>icon</title></svg>",
        );
        assert_ne!(
            svg_only_title, CLEAN,
            "fixture must contain <title>Probar Demo</title>"
        );
        let seo_svg = SeoAudit::run(&svg_only_title);
        assert!(
            seo_svg
                .checks
                .iter()
                .find(|c| c.id == "title-present")
                .is_some_and(|c| !c.passed),
            "SVG <title> must not satisfy document title-present"
        );

        // 4. HTML comments inside <button>/<a> do not count as accessible names.
        for empty_btn in [
            "<button><!----></button>",
            r#"<a href="/go"><!-- placeholder --></a>"#,
        ] {
            let mut a11y_btn = AccessibilityAudit::new();
            a11y_btn.check_markup(empty_btn);
            assert!(
                a11y_btn.issues.iter().any(|i| i.wcag_code == "4.1.2"),
                "comment-only `{empty_btn}` must fail accessible-name check"
            );
        }

        // 5. Inert <template> content must not satisfy landmarks or single-h1.
        let template_html = r#"<!doctype html><html lang="en"><head><title>T</title><meta name="description" content="d"><meta name="viewport" content="width=device-width"></head><body><template><main><h1>Inert</h1></main></template></body></html>"#;
        let mut a11y_tpl = AccessibilityAudit::new();
        a11y_tpl.check_landmarks(template_html);
        assert!(
            !a11y_tpl.issues.is_empty(),
            "inert <template><main> must not satisfy main landmark"
        );
        let seo_tpl = SeoAudit::run(template_html);
        assert!(
            seo_tpl
                .checks
                .iter()
                .find(|c| c.id == "single-h1")
                .is_some_and(|c| !c.passed),
            "inert <template><h1> must not satisfy single-h1"
        );
    }

    #[test]
    fn html_integration_points_and_breakout_tags_restore_html_mode() {
        for integration_case in [
            r#"<svg><foreignObject><style>/* <!-- */</style></foreignObject></svg><img src="x.png">"#,
            r#"<svg><desc><style><!--</style><img src="x.png"></desc></svg>"#,
            r#"<math><mtext><style><!--</style><img src="x.png"></mtext></math>"#,
            r#"<math><annotation-xml><style><!--</style><img src="x.png"></annotation-xml></math>"#,
        ] {
            let mut a11y_int = AccessibilityAudit::new();
            a11y_int.check_markup(integration_case);
            assert!(
                a11y_int.issues.iter().any(|i| i.wcag_code == "1.1.1"),
                "HTML integration point `{integration_case}` must not hide <img>"
            );
            let seo_int = SeoAudit::run(integration_case);
            assert!(
                seo_int
                    .checks
                    .iter()
                    .find(|c| c.id == "image-alts")
                    .is_some_and(|c| !c.passed),
                "HTML integration point `{integration_case}` must fail SEO image-alts"
            );
        }

        let breakout_raw = r#"<svg><p><style><!--</style><img src="x.png">"#;
        let mut a11y_bo = AccessibilityAudit::new();
        a11y_bo.check_markup(breakout_raw);
        assert!(
            a11y_bo.issues.iter().any(|i| i.wcag_code == "1.1.1"),
            "breakout <p> after unclosed <svg> must restore HTML raw-text mode"
        );
        let breakout_title = r#"<!doctype html><html lang="en"><head><svg><p>unclosed</p><title>Doc Title</title></head><body><h1>Hi</h1></body></html>"#;
        let seo_bo = SeoAudit::run(breakout_title);
        assert!(
            seo_bo
                .checks
                .iter()
                .find(|c| c.id == "title-present")
                .is_some_and(|c| c.passed),
            "breakout <p> after unclosed <svg> must not mark later document <title> as foreign"
        );

        let foreign_tpl = r#"<svg><template><img src="x.png"></svg>"#;
        let mut a11y_ftpl = AccessibilityAudit::new();
        a11y_ftpl.check_markup(foreign_tpl);
        assert!(
            a11y_ftpl.issues.iter().any(|i| i.wcag_code == "1.1.1"),
            "foreign <svg><template> must not swallow following <img>"
        );
    }

    #[test]
    fn strip_tags_skips_inert_template_and_raw_text_and_keyboard_audit_is_measured() {
        for hidden_name in [
            r#"<a href="/x"><template>Go</template></a>"#,
            r#"<button><template>OK</template></button>"#,
            r#"<button><style>.x{color:red}</style></button>"#,
            r#"<button><script>alert(1)</script></button>"#,
        ] {
            let mut a11y_hn = AccessibilityAudit::new();
            a11y_hn.check_markup(hidden_name);
            assert!(
                a11y_hn.issues.iter().any(|i| i.wcag_code == "4.1.2"),
                "inert/raw-text `{hidden_name}` must fail WCAG 4.1.2"
            );
        }
        let mut a11y_svg_btn = AccessibilityAudit::new();
        a11y_svg_btn.check_markup("<button><svg><title>Close</title></svg></button>");
        assert!(
            a11y_svg_btn.issues.is_empty(),
            "SVG <title> inside <button> should remain an accessible name"
        );

        let kb_only = AccessibilityValidator::with_config(AccessibilityConfig {
            check_contrast: false,
            check_focus: false,
            check_reduced_motion: false,
            check_keyboard: true,
            ..AccessibilityConfig::default()
        });
        let kb_audit = kb_only.audit(&[], true, true);
        assert!(
            kb_audit.is_measured(),
            "keyboard-only audit must be marked measured"
        );
        let kb_scores = CategoryScores::from_audits(&kb_audit, &SeoAudit::run(CLEAN));
        assert_eq!(kb_scores.accessibility, 100);

        let mut manual = AccessibilityAudit::new();
        assert!(!manual.is_measured());
        manual.mark_measured();
        assert!(manual.is_measured());
    }

    #[test]
    fn template_raw_text_and_trailing_slash_edge_cases() {
        // Raw-text elements inside <template> must skip literal "<template>" / "</template>".
        for case in [
            r#"<template><script>var s="<template>";</script></template><img src="x.png">"#,
            r#"<template><script>var s="</template>";</script><h1>inert</h1></template><img src="x.png">"#,
        ] {
            let mut a11y = AccessibilityAudit::new();
            a11y.check_markup(case);
            assert!(
                a11y.issues.iter().any(|i| i.wcag_code == "1.1.1"),
                "raw-text inside <template> must not corrupt template depth: {case}"
            );
        }
        let early_close = r#"<!doctype html><html lang="en"><head><title>T</title><meta name="description" content="d"><meta name="viewport" content="width=device-width"></head><body><template><script>var s="</template>";</script><h1>inert</h1></template></body></html>"#;
        let seo_ec = SeoAudit::run(early_close);
        assert!(
            seo_ec
                .checks
                .iter()
                .find(|c| c.id == "single-h1")
                .is_some_and(|c| !c.passed),
            "literal </template> inside <script> must not close <template> early"
        );

        // HTML ignores trailing '/' on <template/> and unquoted slash attributes <template data-base=/a/>.
        for slash_tpl in [
            r#"<!doctype html><html lang="en"><head><title>T</title><meta name="description" content="d"><meta name="viewport" content="width=device-width"></head><body><template/><h1>inert</h1></template></body></html>"#,
            r#"<!doctype html><html lang="en"><head><title>T</title><meta name="description" content="d"><meta name="viewport" content="width=device-width"></head><body><template data-base=/a/><h1>inert</h1></template></body></html>"#,
        ] {
            let seo_sl = SeoAudit::run(slash_tpl);
            assert!(
                seo_sl
                    .checks
                    .iter()
                    .find(|c| c.id == "single-h1")
                    .is_some_and(|c| !c.passed),
                "HTML <template/> must still open an inert template: {slash_tpl}"
            );
        }

        // Self-closed foreign elements inside <template> must not enter HTML raw-text mode or corrupt depth.
        for foreign_in_tpl in [
            r#"<template><svg><title/></svg></template><img src="x.png">"#,
            r#"<template><svg><style/></svg></template><img src="x.png">"#,
            r#"<template><svg><template/></svg></template><img src="x.png">"#,
            r#"<template><svg></template><img src="x.png">"#,
            r#"<template><svg><path></template><img src="x.png">"#,
            r#"<template><svg><template></template></svg></template><img src="x.png">"#,
        ] {
            let mut a11y_ft = AccessibilityAudit::new();
            a11y_ft.check_markup(foreign_in_tpl);
            assert!(
                a11y_ft.issues.iter().any(|i| i.wcag_code == "1.1.1"),
                "foreign tag inside <template> must not swallow following <img>: {foreign_in_tpl}"
            );
        }
        let unclosed_math_tpl = r#"<!doctype html><html lang="en"><head><title>T</title><meta name="description" content="d"><meta name="viewport" content="width=device-width"></head><body><template><math><mrow></template><h1>Title</h1></body></html>"#;
        assert!(
            SeoAudit::run(unclosed_math_tpl)
                .checks
                .iter()
                .find(|c| c.id == "single-h1")
                .is_some_and(|c| c.passed),
            "unclosed <math> inside <template> must still close on </template>"
        );
        // strip_tags: unclosed <svg> inside <template> closes on </template>, while paired foreign <template></template> stays inert.
        let mut a11y_btn_ok = AccessibilityAudit::new();
        a11y_btn_ok.check_markup("<button><template><svg></template>Go</button>");
        assert!(
            a11y_btn_ok.issues.is_empty(),
            "text after </template> closing unclosed <svg> must remain visible"
        );
        let mut a11y_btn_hidden = AccessibilityAudit::new();
        a11y_btn_hidden.check_markup(
            "<button><template><svg><template></template>Hidden</svg></template></button>",
        );
        assert!(
            a11y_btn_hidden
                .issues
                .iter()
                .any(|i| i.wcag_code == "4.1.2"),
            "inner foreign </template> must not end outer HTML <template>"
        );
    }

    #[test]
    fn self_closing_unquoted_slash_follows_html5_rules() {
        let cases = [
            ("<svg x=/a/>", false),
            ("<div data-path=a/b/>", false),
            ("<img src=/foo/bar/>", false),
            ("<circle r=5/>", false),
            ("<svg x=/>", false),
            ("<svg x=/a//>", false),
            ("<svg / >", false),
            ("</svg/>", false),
            (r#"<svg x="a/"/>"#, true),
            ("<svg x='a/'/>", true),
            ("<svg x=/a/ />", true),
            ("<input value=x />", true),
            ("<svg disabled/>", true),
            ("<svg x=a =/>", true),
            ("<br/>", true),
            ("<svg/>", true),
            ("<svg />", true),
        ];
        for (html, want_self_closing) in cases {
            let tags = scan_tags(html);
            assert_eq!(tags.len(), 1, "expected 1 tag for {html}");
            assert_eq!(
                tags[0].self_closing, want_self_closing,
                "self_closing mismatch for {html}"
            );
        }

        // Unquoted attribute values preserve their trailing `/` per HTML5 §13.2.5.38.
        let circle = scan_tags("<circle r=5/>");
        assert_eq!(markup_attr(circle[0].attrs, "r").as_deref(), Some("5/"));
        let img = scan_tags("<img src=/foo/bar/>");
        assert_eq!(
            markup_attr(img[0].attrs, "src").as_deref(),
            Some("/foo/bar/")
        );

        // `<svg x=/a/>` is NOT self-closing, so `<title>` inside it is foreign,
        // whereas `<svg x="a/"/>` and `<svg/>` ARE self-closing so `<title>` is HTML.
        let open_svg = scan_tags("<svg x=/a/><title>SVG</title></svg>");
        assert!(open_svg.iter().any(|t| t.name == "title" && t.in_foreign));
        for self_closed in [
            r#"<svg x="a/"/><title>Doc</title>"#,
            "<svg/><title>Doc</title>",
        ] {
            let tags = scan_tags(self_closed);
            assert!(
                tags.iter().any(|t| t.name == "title" && !t.in_foreign),
                "title after self-closed svg must be HTML: {self_closed}"
            );
        }
    }

    #[test]
    fn seo_meta_skips_matching_meta_without_content_attribute() {
        let html = concat!(
            r#"<!doctype html><html lang="en"><head>"#,
            r#"<title>Valid Page Title</title>"#,
            r#"<meta name="description">"#,
            r#"<meta name="description" content="A valid 60-character description for SEO audit testing here.">"#,
            r#"<meta name="viewport">"#,
            r#"<meta name="viewport" content="width=device-width, initial-scale=1">"#,
            r#"</head><body><h1>Main Heading</h1></body></html>"#
        );
        let seo = SeoAudit::run(html);
        assert!(
            seo.checks
                .iter()
                .find(|c| c.id == "meta-description")
                .is_some_and(|c| c.passed),
            "meta-description check should use the subsequent meta tag with content"
        );
        assert!(
            seo.checks
                .iter()
                .find(|c| c.id == "viewport-meta")
                .is_some_and(|c| c.passed),
            "viewport-meta check should use the subsequent meta tag with content"
        );
        assert!(seo.passes());
    }
}
