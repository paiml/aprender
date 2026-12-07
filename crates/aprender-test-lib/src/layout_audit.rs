//! Deterministic DOM Layout & Geometry Audit Gate.
//!
//! Catches visual and layout defects deterministically from headless Chrome / CDP
//! DOM geometry snapshots before deploy:
//!
//! - Horizontal page overflow (`scroll_width > client_width + 1.0`)
//! - Interactive controls (including `<input type="range">` sliders) escaping
//!   their containing parent or the viewport
//! - Sibling interactive elements overlapping each other (excluding ancestor /
//!   descendant pairs such as `<label><input></label>`)
//! - Clipped, collapsed (`<= 1px`), or off-screen interactive controls
//! - `<canvas>` elements with zero size or overflowing their parent / viewport
//! - Undersized mobile touch targets (`< 44px` on viewports `<= 480px` wide;
//!   warning by default)
//!
//! The core engine ([`audit_geometry`]) is pure Rust with zero I/O, making it
//! 100% deterministic and trivially unit-testable. [`DOM_GEOMETRY_PROBE_JS`]
//! provides the matching self-contained CDP `Runtime.evaluate` probe that
//! produces the exact [`PageGeometrySnapshot`] JSON shape.

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fmt;

/// Default pixel tolerance for parent and viewport containment checks.
pub const DEFAULT_TOLERANCE_PX: f64 = 1.5;

/// Default minimum intersection area (in CSS px^2) before two sibling
/// interactive controls are flagged as overlapping.
pub const DEFAULT_OVERLAP_AREA_THRESHOLD_PX2: f64 = 4.0;

/// Default minimum touch target dimension (in CSS px) on mobile viewports.
pub const DEFAULT_MIN_MOBILE_TOUCH_PX: f64 = 44.0;

/// Maximum viewport width (in CSS px) considered a mobile viewport for touch
/// target checks.
pub const MOBILE_VIEWPORT_MAX_WIDTH: u32 = 480;

/// Standard 3-viewport responsive audit matrix: Desktop, Tablet, Mobile.
pub const STANDARD_VIEWPORTS: [ViewportSpec; 3] = [
    ViewportSpec::new("Desktop", 1440, 900),
    ViewportSpec::new("Tablet", 768, 1024),
    ViewportSpec::new("Mobile", 375, 812),
];

/// Self-contained CDP `Runtime.evaluate` snippet returning a JSON object with
/// the exact [`PageGeometrySnapshot`] schema.
///
/// - Skips elements hidden via `display: none`, `visibility: hidden`/`collapse`,
///   `opacity: 0`, `[hidden]`, `[inert]`, or `<input type="hidden">`.
/// - Resolves `parent_rect` from the nearest non-inline, non-`contents`
///   containing block ancestor.
/// - Records `node_id` and `ancestor_ids` so nested interactive elements (e.g.
///   `<label><input></label>`) are never false-flagged as sibling overlap.
pub const DOM_GEOMETRY_PROBE_JS: &str = r#"(() => {
  const INTERACTIVE_SELECTOR = [
    'a[href]',
    'button',
    'input:not([type="hidden"])',
    'select',
    'textarea',
    'summary',
    'label',
    '[role="button"]',
    '[role="link"]',
    '[role="slider"]',
    '[role="checkbox"]',
    '[role="radio"]',
    '[role="switch"]',
    '[role="tab"]',
    '[tabindex]:not([tabindex="-1"])',
    'canvas'
  ].join(', ');

  const isVisible = (el) => {
    if (el.closest('[hidden], [inert]')) return false;
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const st = window.getComputedStyle(cur);
      if (st.display === 'none' || st.visibility === 'hidden' || st.visibility === 'collapse') {
        return false;
      }
      if (parseFloat(st.opacity) === 0) {
        return false;
      }
      cur = cur.parentElement;
    }
    return true;
  };

  const toRect = (r) => ({
    x: r.x,
    y: r.y,
    width: r.width,
    height: r.height
  });

  const findContainingBlockRect = (el) => {
    let p = el.parentElement;
    while (p && p !== document.documentElement) {
      const st = window.getComputedStyle(p);
      if (st.display !== 'inline' && st.display !== 'contents') {
        return toRect(p.getBoundingClientRect());
      }
      p = p.parentElement;
    }
    return null;
  };

  const buildSelector = (el) => {
    const tag = el.tagName.toLowerCase();
    if (el.id) return `${tag}#${el.id}`;
    const cls = typeof el.className === 'string'
      ? el.className.trim().split(/\s+/).filter(Boolean).slice(0, 2)
      : [];
    if (cls.length > 0) return `${tag}.${cls.join('.')}`;
    const parent = el.parentElement;
    if (!parent) return tag;
    const sameTag = Array.from(parent.children).filter((c) => c.tagName === el.tagName);
    if (sameTag.length <= 1) return tag;
    return `${tag}:nth-of-type(${sameTag.indexOf(el) + 1})`;
  };

  const nodes = Array.from(document.querySelectorAll(INTERACTIVE_SELECTOR));
  const nodeIds = new WeakMap();
  nodes.forEach((el, idx) => nodeIds.set(el, idx));

  const elements = [];
  nodes.forEach((el, idx) => {
    const visible = isVisible(el);
    if (!visible) return;
    const tag = el.tagName.toLowerCase();
    const isCanvas = tag === 'canvas';
    const inputType = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : null;
    const interactive = !isCanvas;
    const ancestorIds = [];
    let anc = el.parentElement;
    while (anc) {
      if (nodeIds.has(anc)) ancestorIds.push(nodeIds.get(anc));
      anc = anc.parentElement;
    }
    elements.push({
      selector: buildSelector(el),
      tag,
      input_type: inputType,
      rect: toRect(el.getBoundingClientRect()),
      parent_rect: findContainingBlockRect(el),
      visible,
      interactive,
      is_canvas: isCanvas,
      node_id: idx,
      ancestor_ids: ancestorIds
    });
  });

  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const vpName = vw <= 480 ? 'Mobile' : vw < 1024 ? 'Tablet' : 'Desktop';
  const docEl = document.documentElement;
  return {
    url: window.location.href,
    viewport: { name: vpName, width: vw, height: vh },
    scroll_width: docEl ? docEl.scrollWidth : vw,
    client_width: docEl ? docEl.clientWidth : vw,
    elements
  };
})()"#;

/// Named viewport dimensions for responsive layout auditing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewportSpec {
    /// Human-readable label (e.g. `"Desktop"`, `"Tablet"`, `"Mobile"`).
    pub name: Cow<'static, str>,
    /// Viewport width in CSS pixels.
    pub width: u32,
    /// Viewport height in CSS pixels.
    pub height: u32,
}

impl ViewportSpec {
    /// Create a viewport specification with a static name.
    #[must_use]
    pub const fn new(name: &'static str, width: u32, height: u32) -> Self {
        Self {
            name: Cow::Borrowed(name),
            width,
            height,
        }
    }

    /// Create a viewport specification with an owned name.
    #[must_use]
    pub fn named(name: impl Into<String>, width: u32, height: u32) -> Self {
        Self {
            name: Cow::Owned(name.into()),
            width,
            height,
        }
    }

    /// Returns `true` when this viewport is within the mobile width threshold
    /// (`<= 480px`).
    #[must_use]
    pub const fn is_mobile(&self) -> bool {
        self.width <= MOBILE_VIEWPORT_MAX_WIDTH
    }
}

impl fmt::Display for ViewportSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}x{})", self.name, self.width, self.height)
    }
}

/// Axis-aligned bounding rectangle in CSS pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    /// Left edge X coordinate.
    pub x: f64,
    /// Top edge Y coordinate.
    pub y: f64,
    /// Width in CSS pixels.
    pub width: f64,
    /// Height in CSS pixels.
    pub height: f64,
}

impl Rect {
    /// Construct a new rectangle.
    #[must_use]
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Right edge (`x + width`).
    #[must_use]
    pub fn right(&self) -> f64 {
        self.x + self.width
    }

    /// Bottom edge (`y + height`).
    #[must_use]
    pub fn bottom(&self) -> f64 {
        self.y + self.height
    }

    /// Non-negative area in CSS px^2.
    #[must_use]
    pub fn area(&self) -> f64 {
        self.width.max(0.0) * self.height.max(0.0)
    }

    /// Shorter side length (`min(width, height)`).
    #[must_use]
    pub fn min_dim(&self) -> f64 {
        self.width.min(self.height)
    }

    /// Intersection area with `other` in CSS px^2 (`0.0` if disjoint).
    #[must_use]
    pub fn intersection_area(&self, other: &Self) -> f64 {
        let x_overlap = (self.right().min(other.right()) - self.x.max(other.x)).max(0.0);
        let y_overlap = (self.bottom().min(other.bottom()) - self.y.max(other.y)).max(0.0);
        x_overlap * y_overlap
    }

    /// Maximum pixels by which `self` extends outside `container` on any side.
    #[must_use]
    pub fn overflow_beyond(&self, container: &Self) -> f64 {
        let left = (container.x - self.x).max(0.0);
        let right = (self.right() - container.right()).max(0.0);
        let top = (container.y - self.y).max(0.0);
        let bottom = (self.bottom() - container.bottom()).max(0.0);
        left.max(right).max(top).max(bottom)
    }

    /// Maximum horizontal pixels by which `self` extends outside `[0, viewport_w]`.
    #[must_use]
    pub fn horizontal_overflow_beyond_viewport(&self, viewport_w: f64) -> f64 {
        let left = (-self.x).max(0.0);
        let right = (self.right() - viewport_w).max(0.0);
        left.max(right)
    }
}

/// Captured DOM geometry for a single interactive element or `<canvas>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementBox {
    /// CSS-like selector identifying the element in defect reports.
    pub selector: String,
    /// Lowercase HTML tag name (e.g. `"button"`, `"input"`, `"canvas"`).
    pub tag: String,
    /// Optional HTML `type` attribute for `<input>` elements (e.g. `"range"`).
    #[serde(default)]
    pub input_type: Option<String>,
    /// Element bounding box from `getBoundingClientRect()`.
    pub rect: Rect,
    /// Bounding box of the nearest non-inline containing block, if any.
    #[serde(default)]
    pub parent_rect: Option<Rect>,
    /// Whether the element is visibly rendered.
    pub visible: bool,
    /// Whether the element is interactive (clickable, focusable, form control).
    pub interactive: bool,
    /// Whether the element is a `<canvas>`.
    #[serde(default)]
    pub is_canvas: bool,
    /// Optional probe-assigned node identifier used to detect ancestor relations.
    #[serde(default)]
    pub node_id: Option<usize>,
    /// Probe-assigned `node_id`s of ancestor elements also present in the snapshot.
    #[serde(default)]
    pub ancestor_ids: Vec<usize>,
}

impl ElementBox {
    /// Returns `true` if this element is an `<input type="range">` slider.
    #[must_use]
    pub fn is_range_input(&self) -> bool {
        self.tag.eq_ignore_ascii_case("input")
            && self
                .input_type
                .as_deref()
                .is_some_and(|t| t.eq_ignore_ascii_case("range"))
    }
}

/// Complete DOM geometry snapshot for a page at a specific viewport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageGeometrySnapshot {
    /// Page URL at capture time.
    pub url: String,
    /// Viewport dimensions at capture time.
    pub viewport: ViewportSpec,
    /// `document.documentElement.scrollWidth`.
    pub scroll_width: f64,
    /// `document.documentElement.clientWidth`.
    pub client_width: f64,
    /// Captured interactive elements and `<canvas>` nodes.
    pub elements: Vec<ElementBox>,
}

impl PageGeometrySnapshot {
    /// Deserialize a [`PageGeometrySnapshot`] from JSON produced by
    /// [`DOM_GEOMETRY_PROBE_JS`].
    ///
    /// # Errors
    ///
    /// Returns [`ProbarError::Json`] if `json` cannot be parsed into a
    /// [`PageGeometrySnapshot`].
    pub fn from_json(json: &str) -> ProbarResult<Self> {
        Ok(serde_json::from_str(json)?)
    }
}

/// Severity level for a layout defect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DefectSeverity {
    /// Hard-fail defect that blocks deploy/release.
    Error,
    /// Advisory defect; fails the gate only when `fail_on_warnings` is `true`.
    Warning,
}

impl fmt::Display for DefectSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error => write!(f, "ERROR"),
            Self::Warning => write!(f, "WARN"),
        }
    }
}

/// Classification of layout and geometry defects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LayoutDefectKind {
    /// Hard-fail: document `scroll_width` exceeds `client_width + 1.0`.
    PageHorizontalOverflow {
        /// `document.documentElement.scrollWidth`.
        scroll_width: f64,
        /// `document.documentElement.clientWidth`.
        client_width: f64,
    },
    /// Hard-fail: interactive control or `<input type="range">` extends beyond
    /// its containing parent or the viewport width by more than `tolerance_px`.
    ControlEscapesParent {
        /// Selector of the escaping control.
        selector: String,
        /// Maximum overflow in CSS pixels.
        overflow_px: f64,
    },
    /// Hard-fail: two distinct visible sibling interactive elements overlap by
    /// more than `overlap_area_threshold_px2`.
    InteractiveSiblingOverlap {
        /// Selector of the first element.
        selector_a: String,
        /// Selector of the second element.
        selector_b: String,
        /// Intersection area in CSS px^2.
        overlap_area_px2: f64,
    },
    /// Hard-fail: visible interactive element has `width <= 1.0 || height <= 1.0`
    /// or is pushed completely off-screen horizontally.
    ClippedOrZeroSizeControl {
        /// Selector of the clipped or collapsed control.
        selector: String,
        /// Element width in CSS pixels.
        width: f64,
        /// Element height in CSS pixels.
        height: f64,
    },
    /// Hard-fail: visible `<canvas>` has zero/collapsed size or escapes its
    /// parent container or the viewport.
    CanvasOutOfBounds {
        /// Selector of the offending `<canvas>`.
        selector: String,
        /// Overflow in CSS pixels (`0.0` when zero/collapsed size).
        overflow_px: f64,
    },
    /// Warn-only: on mobile viewports (`<= 480px`), an interactive control's
    /// shortest dimension is below `min_mobile_touch_px`.
    SmallTouchTarget {
        /// Selector of the undersized touch target.
        selector: String,
        /// Element width in CSS pixels.
        width: f64,
        /// Element height in CSS pixels.
        height: f64,
    },
}

impl LayoutDefectKind {
    /// Returns the canonical [`DefectSeverity`] for this defect kind.
    #[must_use]
    pub const fn severity(&self) -> DefectSeverity {
        match self {
            Self::SmallTouchTarget { .. } => DefectSeverity::Warning,
            Self::PageHorizontalOverflow { .. }
            | Self::ControlEscapesParent { .. }
            | Self::InteractiveSiblingOverlap { .. }
            | Self::ClippedOrZeroSizeControl { .. }
            | Self::CanvasOutOfBounds { .. } => DefectSeverity::Error,
        }
    }

    /// Formats a human-readable diagnostic description of the defect.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::PageHorizontalOverflow {
                scroll_width,
                client_width,
            } => format!(
                "page horizontal overflow: scrollWidth={scroll_width:.1}px > clientWidth={client_width:.1}px"
            ),
            Self::ControlEscapesParent {
                selector,
                overflow_px,
            } => format!("control `{selector}` escapes parent/viewport by {overflow_px:.1}px"),
            Self::InteractiveSiblingOverlap {
                selector_a,
                selector_b,
                overlap_area_px2,
            } => format!(
                "interactive siblings `{selector_a}` and `{selector_b}` overlap by {overlap_area_px2:.1}px^2"
            ),
            Self::ClippedOrZeroSizeControl {
                selector,
                width,
                height,
            } => format!(
                "control `{selector}` is clipped or zero-size ({width:.1}x{height:.1}px)"
            ),
            Self::CanvasOutOfBounds {
                selector,
                overflow_px,
            } => {
                if *overflow_px <= 0.0 {
                    format!("canvas `{selector}` has collapsed/zero dimensions")
                } else {
                    format!("canvas `{selector}` overflows parent/viewport by {overflow_px:.1}px")
                }
            }
            Self::SmallTouchTarget {
                selector,
                width,
                height,
            } => format!(
                "mobile touch target `{selector}` is {width:.1}x{height:.1}px (< recommended minimum)"
            ),
        }
    }
}

/// A single layout defect discovered by [`audit_geometry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutDefect {
    /// Severity level (`Error` or `Warning`).
    pub severity: DefectSeverity,
    /// Structured defect payload.
    pub kind: LayoutDefectKind,
    /// Human-readable description.
    pub message: String,
}

impl LayoutDefect {
    /// Construct a [`LayoutDefect`] from a [`LayoutDefectKind`].
    #[must_use]
    pub fn new(kind: LayoutDefectKind) -> Self {
        let severity = kind.severity();
        let message = kind.describe();
        Self {
            severity,
            kind,
            message,
        }
    }
}

impl fmt::Display for LayoutDefect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.severity, self.message)
    }
}

/// Configuration thresholds for [`audit_geometry`] and [`DomGeometryGate`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayoutAuditConfig {
    /// Pixel tolerance for parent and viewport containment checks (default: `1.5`).
    pub tolerance_px: f64,
    /// Minimum intersection area in CSS px^2 to flag sibling overlap (default: `4.0`).
    pub overlap_area_threshold_px2: f64,
    /// Minimum touch target dimension on mobile viewports `<= 480px` (default: `44.0`).
    pub min_mobile_touch_px: f64,
    /// When `true`, warnings also cause [`LayoutAuditReport::passed`] to return `false`.
    pub fail_on_warnings: bool,
}

impl Default for LayoutAuditConfig {
    fn default() -> Self {
        Self {
            tolerance_px: DEFAULT_TOLERANCE_PX,
            overlap_area_threshold_px2: DEFAULT_OVERLAP_AREA_THRESHOLD_PX2,
            min_mobile_touch_px: DEFAULT_MIN_MOBILE_TOUCH_PX,
            fail_on_warnings: false,
        }
    }
}

/// Result of running [`audit_geometry`] on a single [`PageGeometrySnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutAuditReport {
    /// Audited page URL.
    pub url: String,
    /// Audited viewport.
    pub viewport: ViewportSpec,
    /// All detected defects (errors and warnings).
    pub defects: Vec<LayoutDefect>,
    /// Whether warnings fail the gate for this report.
    #[serde(default)]
    pub fail_on_warnings: bool,
}

impl LayoutAuditReport {
    /// Returns all hard-fail (`DefectSeverity::Error`) defects.
    #[must_use]
    pub fn errors(&self) -> Vec<&LayoutDefect> {
        self.defects
            .iter()
            .filter(|d| d.severity == DefectSeverity::Error)
            .collect()
    }

    /// Returns all warn-only (`DefectSeverity::Warning`) defects.
    #[must_use]
    pub fn warnings(&self) -> Vec<&LayoutDefect> {
        self.defects
            .iter()
            .filter(|d| d.severity == DefectSeverity::Warning)
            .collect()
    }

    /// Returns `true` when there are zero errors (and zero warnings if
    /// `fail_on_warnings` is enabled).
    #[must_use]
    pub fn passed(&self) -> bool {
        let no_errors = self.errors().is_empty();
        if self.fail_on_warnings {
            no_errors && self.warnings().is_empty()
        } else {
            no_errors
        }
    }

    /// Returns `Ok(())` when the audit passed, or [`ProbarError::AssertionFailed`]
    /// containing [`Self::format_summary`] otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`ProbarError::AssertionFailed`] if [`Self::passed`] is `false`.
    pub fn assert_passed(&self) -> ProbarResult<()> {
        if self.passed() {
            Ok(())
        } else {
            Err(ProbarError::AssertionFailed {
                message: self.format_summary(),
            })
        }
    }

    /// Formats a multi-line human-readable summary of the audit outcome.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let status = if self.passed() { "PASS" } else { "FAIL" };
        let error_count = self.errors().len();
        let warning_count = self.warnings().len();
        let mut lines = Vec::with_capacity(self.defects.len() + 1);
        lines.push(format!(
            "LayoutAudit [{status}] {} @ {} ({error_count} error(s), {warning_count} warning(s))",
            self.url, self.viewport
        ));
        for defect in &self.defects {
            lines.push(format!("  - {defect}"));
        }
        lines.join("\n")
    }
}

/// Reusable DOM geometry gate wrapping [`LayoutAuditConfig`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DomGeometryGate {
    /// Active audit configuration.
    pub config: LayoutAuditConfig,
}

impl DomGeometryGate {
    /// Create a gate with the given configuration.
    #[must_use]
    pub const fn new(config: LayoutAuditConfig) -> Self {
        Self { config }
    }

    /// Audit a [`PageGeometrySnapshot`] against this gate's configuration.
    #[must_use]
    pub fn audit(&self, snapshot: &PageGeometrySnapshot) -> LayoutAuditReport {
        audit_geometry(snapshot, &self.config)
    }

    /// Parse a JSON snapshot from [`DOM_GEOMETRY_PROBE_JS`] and audit it.
    ///
    /// # Errors
    ///
    /// Returns [`ProbarError::Json`] if `json` cannot be deserialized.
    pub fn audit_json(&self, json: &str) -> ProbarResult<LayoutAuditReport> {
        let snapshot = PageGeometrySnapshot::from_json(json)?;
        Ok(self.audit(&snapshot))
    }
}

/// Convenience alias for [`DomGeometryGate`].
pub type LayoutAudit = DomGeometryGate;

/// Pure, deterministic DOM geometry audit engine.
///
/// Inspects `snapshot` against `cfg` and returns a [`LayoutAuditReport`]
/// containing every detected defect across all 6 defect categories.
#[must_use]
pub fn audit_geometry(
    snapshot: &PageGeometrySnapshot,
    cfg: &LayoutAuditConfig,
) -> LayoutAuditReport {
    let mut defects = Vec::new();
    check_page_horizontal_overflow(snapshot, &mut defects);

    for elem in &snapshot.elements {
        check_element_geometry(elem, &snapshot.viewport, cfg, &mut defects);
    }

    check_interactive_sibling_overlaps(
        &snapshot.elements,
        cfg.overlap_area_threshold_px2,
        &mut defects,
    );

    LayoutAuditReport {
        url: snapshot.url.clone(),
        viewport: snapshot.viewport.clone(),
        defects,
        fail_on_warnings: cfg.fail_on_warnings,
    }
}

fn check_page_horizontal_overflow(
    snapshot: &PageGeometrySnapshot,
    defects: &mut Vec<LayoutDefect>,
) {
    if snapshot.scroll_width > snapshot.client_width + 1.0 {
        defects.push(LayoutDefect::new(
            LayoutDefectKind::PageHorizontalOverflow {
                scroll_width: snapshot.scroll_width,
                client_width: snapshot.client_width,
            },
        ));
    }
}

fn check_element_geometry(
    elem: &ElementBox,
    viewport: &ViewportSpec,
    cfg: &LayoutAuditConfig,
    defects: &mut Vec<LayoutDefect>,
) {
    if !elem.visible {
        return;
    }
    let viewport_w = f64::from(viewport.width);

    if elem.is_canvas {
        check_canvas_bounds(elem, viewport_w, cfg.tolerance_px, defects);
    }

    if elem.interactive || elem.is_range_input() {
        check_clipped_or_zero_size(elem, viewport_w, defects);
        check_control_escapes_parent(elem, viewport_w, cfg.tolerance_px, defects);
        check_mobile_touch_target(elem, viewport, cfg.min_mobile_touch_px, defects);
    }
}

fn check_canvas_bounds(
    elem: &ElementBox,
    viewport_w: f64,
    tolerance_px: f64,
    defects: &mut Vec<LayoutDefect>,
) {
    if elem.rect.width <= 1.0 || elem.rect.height <= 1.0 {
        defects.push(LayoutDefect::new(LayoutDefectKind::CanvasOutOfBounds {
            selector: elem.selector.clone(),
            overflow_px: 0.0,
        }));
        return;
    }

    let parent_overflow = elem
        .parent_rect
        .map_or(0.0, |parent| elem.rect.overflow_beyond(&parent));
    let vp_overflow = elem.rect.horizontal_overflow_beyond_viewport(viewport_w);
    let overflow_px = parent_overflow.max(vp_overflow);

    if overflow_px > tolerance_px {
        defects.push(LayoutDefect::new(LayoutDefectKind::CanvasOutOfBounds {
            selector: elem.selector.clone(),
            overflow_px,
        }));
    }
}

fn check_clipped_or_zero_size(elem: &ElementBox, viewport_w: f64, defects: &mut Vec<LayoutDefect>) {
    let collapsed = elem.rect.width <= 1.0 || elem.rect.height <= 1.0;
    let off_screen = elem.rect.right() <= 0.0 || elem.rect.x >= viewport_w;
    if collapsed || off_screen {
        defects.push(LayoutDefect::new(
            LayoutDefectKind::ClippedOrZeroSizeControl {
                selector: elem.selector.clone(),
                width: elem.rect.width,
                height: elem.rect.height,
            },
        ));
    }
}

fn check_control_escapes_parent(
    elem: &ElementBox,
    viewport_w: f64,
    tolerance_px: f64,
    defects: &mut Vec<LayoutDefect>,
) {
    let parent_overflow = elem
        .parent_rect
        .map_or(0.0, |parent| elem.rect.overflow_beyond(&parent));
    let vp_overflow = elem.rect.horizontal_overflow_beyond_viewport(viewport_w);
    let overflow_px = parent_overflow.max(vp_overflow);

    if overflow_px > tolerance_px {
        defects.push(LayoutDefect::new(LayoutDefectKind::ControlEscapesParent {
            selector: elem.selector.clone(),
            overflow_px,
        }));
    }
}

fn check_mobile_touch_target(
    elem: &ElementBox,
    viewport: &ViewportSpec,
    min_mobile_touch_px: f64,
    defects: &mut Vec<LayoutDefect>,
) {
    if !viewport.is_mobile() {
        return;
    }
    if elem.rect.width > 1.0 && elem.rect.height > 1.0 && elem.rect.min_dim() < min_mobile_touch_px
    {
        defects.push(LayoutDefect::new(LayoutDefectKind::SmallTouchTarget {
            selector: elem.selector.clone(),
            width: elem.rect.width,
            height: elem.rect.height,
        }));
    }
}

fn are_ancestor_descendant(a: &ElementBox, b: &ElementBox) -> bool {
    let a_is_ancestor = a.node_id.is_some_and(|id| b.ancestor_ids.contains(&id));
    let b_is_ancestor = b.node_id.is_some_and(|id| a.ancestor_ids.contains(&id));
    a_is_ancestor || b_is_ancestor
}

fn check_interactive_sibling_overlaps(
    elements: &[ElementBox],
    threshold_px2: f64,
    defects: &mut Vec<LayoutDefect>,
) {
    let visible_interactive: Vec<&ElementBox> = elements
        .iter()
        .filter(|e| e.visible && (e.interactive || e.is_range_input()) && e.rect.area() > 0.0)
        .collect();

    for (idx, a) in visible_interactive.iter().enumerate() {
        for b in visible_interactive.iter().skip(idx + 1) {
            if are_ancestor_descendant(a, b) {
                continue;
            }
            let area = a.rect.intersection_area(&b.rect);
            if area > threshold_px2 {
                defects.push(LayoutDefect::new(
                    LayoutDefectKind::InteractiveSiblingOverlap {
                        selector_a: a.selector.clone(),
                        selector_b: b.selector.clone(),
                        overlap_area_px2: area,
                    },
                ));
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn make_button(selector: &str, rect: Rect, parent_rect: Option<Rect>) -> ElementBox {
        ElementBox {
            selector: selector.to_string(),
            tag: "button".to_string(),
            input_type: None,
            rect,
            parent_rect,
            visible: true,
            interactive: true,
            is_canvas: false,
            node_id: None,
            ancestor_ids: Vec::new(),
        }
    }

    fn make_range_slider(selector: &str, rect: Rect, parent_rect: Option<Rect>) -> ElementBox {
        ElementBox {
            selector: selector.to_string(),
            tag: "input".to_string(),
            input_type: Some("range".to_string()),
            rect,
            parent_rect,
            visible: true,
            interactive: true,
            is_canvas: false,
            node_id: None,
            ancestor_ids: Vec::new(),
        }
    }

    fn make_canvas(selector: &str, rect: Rect, parent_rect: Option<Rect>) -> ElementBox {
        ElementBox {
            selector: selector.to_string(),
            tag: "canvas".to_string(),
            input_type: None,
            rect,
            parent_rect,
            visible: true,
            interactive: false,
            is_canvas: true,
            node_id: None,
            ancestor_ids: Vec::new(),
        }
    }

    fn clean_snapshot(viewport: ViewportSpec) -> PageGeometrySnapshot {
        let vp_w = f64::from(viewport.width);
        let container = Rect::new(16.0, 16.0, vp_w - 32.0, 400.0);
        PageGeometrySnapshot {
            url: "https://example.test/demo".to_string(),
            viewport,
            scroll_width: vp_w,
            client_width: vp_w,
            elements: vec![
                make_button(
                    "button#play",
                    Rect::new(24.0, 24.0, 120.0, 48.0),
                    Some(container),
                ),
                make_range_slider(
                    "input#gain",
                    Rect::new(24.0, 96.0, vp_w - 64.0, 44.0),
                    Some(container),
                ),
                make_canvas(
                    "canvas#viz",
                    Rect::new(24.0, 160.0, vp_w - 64.0, 200.0),
                    Some(container),
                ),
            ],
        }
    }

    #[test]
    fn test_standard_viewports_pass_clean_layout() {
        let cfg = LayoutAuditConfig::default();
        assert_eq!(STANDARD_VIEWPORTS.len(), 3);
        assert_eq!(
            STANDARD_VIEWPORTS[0],
            ViewportSpec::new("Desktop", 1440, 900)
        );
        assert_eq!(
            STANDARD_VIEWPORTS[1],
            ViewportSpec::new("Tablet", 768, 1024)
        );
        assert_eq!(STANDARD_VIEWPORTS[2], ViewportSpec::new("Mobile", 375, 812));

        for vp in &STANDARD_VIEWPORTS {
            let snap = clean_snapshot(vp.clone());
            let report = audit_geometry(&snap, &cfg);
            assert!(
                report.passed(),
                "expected clean pass on {vp}, got:\n{}",
                report.format_summary()
            );
            assert!(report.errors().is_empty());
            assert!(report.warnings().is_empty());
            assert!(report.assert_passed().is_ok());
            assert!(report.format_summary().contains("PASS"));
        }
    }

    #[test]
    fn test_page_horizontal_overflow_hard_fails() {
        let mut snap = clean_snapshot(STANDARD_VIEWPORTS[2].clone());
        snap.scroll_width = 420.0;
        snap.client_width = 375.0;

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(!report.passed());
        assert_eq!(report.errors().len(), 1);
        assert!(matches!(
            report.errors()[0].kind,
            LayoutDefectKind::PageHorizontalOverflow {
                scroll_width,
                client_width
            } if (scroll_width - 420.0).abs() < f64::EPSILON
                && (client_width - 375.0).abs() < f64::EPSILON
        ));
        assert!(report.assert_passed().is_err());
        assert!(report.format_summary().contains("FAIL"));
    }

    #[test]
    fn test_range_slider_escaping_parent_hard_fails() {
        let vp = STANDARD_VIEWPORTS[2].clone();
        let parent = Rect::new(16.0, 16.0, 300.0, 120.0);
        // Slider extends 40px past parent's right edge (16 + 300 = 316, slider right = 356)
        let slider = make_range_slider(
            "input#freq-slider",
            Rect::new(24.0, 40.0, 332.0, 44.0),
            Some(parent),
        );
        let snap = PageGeometrySnapshot {
            url: "https://example.test/synth".to_string(),
            viewport: vp,
            scroll_width: 375.0,
            client_width: 375.0,
            elements: vec![slider],
        };

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(!report.passed());
        assert_eq!(report.errors().len(), 1);
        assert!(matches!(
            &report.errors()[0].kind,
            LayoutDefectKind::ControlEscapesParent {
                selector,
                overflow_px
            } if selector == "input#freq-slider" && (*overflow_px - 40.0).abs() < 0.01
        ));
    }

    #[test]
    fn test_control_within_tolerance_does_not_fail() {
        let vp = STANDARD_VIEWPORTS[0].clone();
        let parent = Rect::new(10.0, 10.0, 200.0, 80.0);
        // Overflows right edge by 1.0px (<= 1.5px default tolerance)
        let btn = make_button(
            "button#ok",
            Rect::new(11.0, 20.0, 200.0, 48.0),
            Some(parent),
        );
        let snap = PageGeometrySnapshot {
            url: "https://example.test/tol".to_string(),
            viewport: vp,
            scroll_width: 1440.0,
            client_width: 1440.0,
            elements: vec![btn],
        };

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(report.passed());
    }

    #[test]
    fn test_interactive_sibling_overlap_hard_fails() {
        let vp = STANDARD_VIEWPORTS[0].clone();
        let parent = Rect::new(0.0, 0.0, 600.0, 200.0);
        let btn_a = make_button(
            "button#save",
            Rect::new(20.0, 20.0, 100.0, 48.0),
            Some(parent),
        );
        // Overlaps btn_a by 20x48 = 960 px^2
        let btn_b = make_button(
            "button#cancel",
            Rect::new(100.0, 20.0, 100.0, 48.0),
            Some(parent),
        );
        let snap = PageGeometrySnapshot {
            url: "https://example.test/form".to_string(),
            viewport: vp,
            scroll_width: 1440.0,
            client_width: 1440.0,
            elements: vec![btn_a, btn_b],
        };

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(!report.passed());
        assert_eq!(report.errors().len(), 1);
        assert!(matches!(
            &report.errors()[0].kind,
            LayoutDefectKind::InteractiveSiblingOverlap {
                selector_a,
                selector_b,
                overlap_area_px2
            } if selector_a == "button#save"
                && selector_b == "button#cancel"
                && (*overlap_area_px2 - 960.0).abs() < 0.01
        ));
    }

    #[test]
    fn test_ancestor_descendant_overlap_is_not_false_positive() {
        let vp = STANDARD_VIEWPORTS[0].clone();
        let parent = Rect::new(0.0, 0.0, 600.0, 200.0);
        let label = ElementBox {
            selector: "label#gain-label".to_string(),
            tag: "label".to_string(),
            input_type: None,
            rect: Rect::new(20.0, 20.0, 220.0, 48.0),
            parent_rect: Some(parent),
            visible: true,
            interactive: true,
            is_canvas: false,
            node_id: Some(10),
            ancestor_ids: Vec::new(),
        };
        let input = ElementBox {
            selector: "input#gain".to_string(),
            tag: "input".to_string(),
            input_type: Some("range".to_string()),
            rect: Rect::new(80.0, 24.0, 150.0, 40.0),
            parent_rect: Some(label.rect),
            visible: true,
            interactive: true,
            is_canvas: false,
            node_id: Some(11),
            ancestor_ids: vec![10],
        };
        let snap = PageGeometrySnapshot {
            url: "https://example.test/nested".to_string(),
            viewport: vp,
            scroll_width: 1440.0,
            client_width: 1440.0,
            elements: vec![label, input],
        };

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(
            report.passed(),
            "nested label/input must not trigger sibling overlap: {}",
            report.format_summary()
        );
    }

    #[test]
    fn test_clipped_or_zero_size_control_hard_fails() {
        let vp = STANDARD_VIEWPORTS[0].clone();
        let parent = Rect::new(0.0, 0.0, 1440.0, 900.0);
        let zero_btn = make_button(
            "button#collapsed",
            Rect::new(50.0, 50.0, 0.0, 44.0),
            Some(parent),
        );
        let offscreen_btn = make_button(
            "button#offscreen",
            Rect::new(1500.0, 50.0, 80.0, 44.0),
            None,
        );
        let snap = PageGeometrySnapshot {
            url: "https://example.test/clipped".to_string(),
            viewport: vp,
            scroll_width: 1440.0,
            client_width: 1440.0,
            elements: vec![zero_btn, offscreen_btn],
        };

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(!report.passed());
        let clipped: Vec<_> = report
            .errors()
            .into_iter()
            .filter(|d| matches!(d.kind, LayoutDefectKind::ClippedOrZeroSizeControl { .. }))
            .collect();
        assert_eq!(clipped.len(), 2);
    }

    #[test]
    fn test_canvas_zero_size_and_overflow_hard_fail() {
        let vp = STANDARD_VIEWPORTS[1].clone();
        let parent = Rect::new(16.0, 16.0, 400.0, 300.0);
        let zero_canvas = make_canvas(
            "canvas#empty",
            Rect::new(20.0, 20.0, 0.0, 0.0),
            Some(parent),
        );
        let wide_canvas = make_canvas(
            "canvas#wide",
            Rect::new(20.0, 40.0, 500.0, 200.0),
            Some(parent),
        );
        let snap = PageGeometrySnapshot {
            url: "https://example.test/canvas".to_string(),
            viewport: vp,
            scroll_width: 768.0,
            client_width: 768.0,
            elements: vec![zero_canvas, wide_canvas],
        };

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(!report.passed());
        let canvas_errs: Vec<_> = report
            .errors()
            .into_iter()
            .filter(|d| matches!(d.kind, LayoutDefectKind::CanvasOutOfBounds { .. }))
            .collect();
        assert_eq!(canvas_errs.len(), 2);
    }

    #[test]
    fn test_small_touch_target_warns_only_on_mobile_by_default() {
        let small_btn = make_button(
            "button#tiny",
            Rect::new(20.0, 20.0, 32.0, 28.0),
            Some(Rect::new(0.0, 0.0, 375.0, 200.0)),
        );

        // Mobile: produces warning, passes when fail_on_warnings = false
        let mobile_snap = PageGeometrySnapshot {
            url: "https://example.test/mobile".to_string(),
            viewport: STANDARD_VIEWPORTS[2].clone(),
            scroll_width: 375.0,
            client_width: 375.0,
            elements: vec![small_btn.clone()],
        };
        let default_report = audit_geometry(&mobile_snap, &LayoutAuditConfig::default());
        assert!(default_report.passed());
        assert!(default_report.errors().is_empty());
        assert_eq!(default_report.warnings().len(), 1);
        assert!(matches!(
            &default_report.warnings()[0].kind,
            LayoutDefectKind::SmallTouchTarget { selector, .. } if selector == "button#tiny"
        ));

        // Mobile with fail_on_warnings = true: fails
        let strict_cfg = LayoutAuditConfig {
            fail_on_warnings: true,
            ..LayoutAuditConfig::default()
        };
        let strict_report = audit_geometry(&mobile_snap, &strict_cfg);
        assert!(!strict_report.passed());

        // Desktop: does NOT warn
        let desktop_snap = PageGeometrySnapshot {
            url: "https://example.test/desktop".to_string(),
            viewport: STANDARD_VIEWPORTS[0].clone(),
            scroll_width: 1440.0,
            client_width: 1440.0,
            elements: vec![small_btn],
        };
        let desktop_report = audit_geometry(&desktop_snap, &LayoutAuditConfig::default());
        assert!(desktop_report.passed());
        assert!(desktop_report.warnings().is_empty());
    }

    #[test]
    fn test_invisible_elements_are_ignored() {
        let mut hidden = make_button(
            "button#hidden",
            Rect::new(0.0, 0.0, 0.0, 0.0),
            Some(Rect::new(0.0, 0.0, 100.0, 100.0)),
        );
        hidden.visible = false;
        let snap = PageGeometrySnapshot {
            url: "https://example.test/hidden".to_string(),
            viewport: STANDARD_VIEWPORTS[2].clone(),
            scroll_width: 375.0,
            client_width: 375.0,
            elements: vec![hidden],
        };

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(report.passed());
        assert!(report.defects.is_empty());
    }

    #[test]
    fn test_json_deserialization_and_gate_audit_json() {
        let json = r#"{
            "url": "https://noahgift.com/demo",
            "viewport": { "name": "Mobile", "width": 375, "height": 812 },
            "scroll_width": 375.0,
            "client_width": 375.0,
            "elements": [
                {
                    "selector": "input#rate",
                    "tag": "input",
                    "input_type": "range",
                    "rect": { "x": 16.0, "y": 100.0, "width": 380.0, "height": 44.0 },
                    "parent_rect": { "x": 16.0, "y": 80.0, "width": 343.0, "height": 100.0 },
                    "visible": true,
                    "interactive": true,
                    "is_canvas": false,
                    "node_id": 0,
                    "ancestor_ids": []
                }
            ]
        }"#;

        let gate = DomGeometryGate::default();
        let report = gate.audit_json(json).expect("valid snapshot JSON");
        assert!(!report.passed());
        assert_eq!(report.url, "https://noahgift.com/demo");
        assert_eq!(report.viewport, ViewportSpec::named("Mobile", 375, 812));
        assert_eq!(report.errors().len(), 1);
        assert!(matches!(
            &report.errors()[0].kind,
            LayoutDefectKind::ControlEscapesParent { selector, .. } if selector == "input#rate"
        ));
    }

    #[test]
    fn test_dom_geometry_probe_js_is_self_contained_iife() {
        assert!(DOM_GEOMETRY_PROBE_JS.starts_with("(() => {"));
        assert!(DOM_GEOMETRY_PROBE_JS.ends_with("})()"));
        assert!(DOM_GEOMETRY_PROBE_JS.contains("scroll_width"));
        assert!(DOM_GEOMETRY_PROBE_JS.contains("client_width"));
        assert!(DOM_GEOMETRY_PROBE_JS.contains("parent_rect"));
        assert!(DOM_GEOMETRY_PROBE_JS.contains("ancestor_ids"));
        assert!(DOM_GEOMETRY_PROBE_JS.contains("is_canvas"));
    }
}
