//! Deterministic DOM Layout & Geometry Audit Gate.
//!
//! Catches visual and layout defects deterministically from headless Chrome / CDP
//! DOM geometry snapshots before deploy:
//!
//! - Horizontal page overflow (`scroll_width > client_width + 1.0`)
//! - Interactive controls (including `<input type="range">` sliders) escaping
//!   their containing parent or the viewport
//! - Sibling interactive elements overlapping each other (excluding ancestor /
//!   descendant pairs, `<label for="X">` + `#X`, `pointer-events: none`,
//!   `fixed`/`sticky` overlays over normal flow, and subpixel hairline touches)
//! - Clipped, collapsed (`<= 1px`), or off-screen interactive controls
//!   (excluding `display: contents` and `.sr-only` / visually-hidden elements)
//! - `<canvas>` elements with zero size or overflowing their parent / viewport
//! - Non-finite (`NaN` / `+/-inf`) geometry values (fail-closed)
//! - Undersized mobile touch targets (`< 44px` on viewports `<= 480px` wide;
//!   warning by default, exempting inline `<label>` and inline prose `<a>`)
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
/// - Skips elements hidden via `display: none`, `opacity: 0`, `[hidden]`,
///   `[inert]`, closed `<details>` (outside its direct `<summary>`), collapsed
///   `max-height: 0; overflow: hidden` ancestors, `input[type="hidden" i]`, or
///   `visibility: hidden`/`collapse` on the element itself (preserving CSS
///   `visibility: visible` overrides on descendants).
/// - Resolves containing blocks per CSS positioning rules (`fixed` -> viewport,
///   `absolute` -> nearest non-`static` ancestor, normal flow -> nearest
///   non-`inline`/non-`contents` block, skipping `body`/`documentElement`) and
///   records `parent_scrollable_x`/`parent_scrollable_y`.
/// - Records `position`, `display`, `pointer_events_none`, `html_for`,
///   `elem_id`, `is_sr_only`, `node_id`, `ancestor_ids`, and page `scroll_x`/
///   `scroll_y`.
pub const DOM_GEOMETRY_PROBE_JS: &str = r#"(() => {
  const INTERACTIVE_SELECTOR = [
    'a[href]',
    'button',
    'input:not([type="hidden" i])',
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
    '[tabindex]:not([tabindex^="-"])',
    'canvas'
  ].join(', ');

  const isScrollable = (ov) => ov === 'auto' || ov === 'scroll';
  const isClippingOverflow = (ov) =>
    ov === 'hidden' || ov === 'clip' || ov === 'auto' || ov === 'scroll';

  const isVisible = (el, selfSt) => {
    if (el.closest('[hidden], [inert]')) return false;
    if (selfSt.visibility === 'hidden' || selfSt.visibility === 'collapse') {
      return false;
    }
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const st = cur === el ? selfSt : window.getComputedStyle(cur);
      if (st.display === 'none' || parseFloat(st.opacity) === 0) {
        return false;
      }
      if (
        (st.overflow === 'hidden' || st.overflowY === 'hidden') &&
        parseFloat(st.maxHeight) === 0
      ) {
        return false;
      }
      if (cur !== el && cur.tagName === 'DETAILS' && !cur.open) {
        const directSummary = Array.from(cur.children).find((c) => c.tagName === 'SUMMARY');
        if (!directSummary || !directSummary.contains(el)) {
          return false;
        }
      }
      cur = cur.parentElement;
    }
    return true;
  };

  const isSrOnly = (st, r) => {
    const clipZero = /^rect\(\s*0(?:px)?\s*,?\s*0(?:px)?\s*,?\s*0(?:px)?\s*,?\s*0(?:px)?\s*\)$/i.test(
      st.clip || ''
    );
    const clipInset = /inset\(\s*50%\s*\)/i.test(st.clipPath || '');
    return (clipZero || clipInset) && r.width <= 1.5 && r.height <= 1.5;
  };

  const toRect = (r) => ({
    x: r.x,
    y: r.y,
    width: r.width,
    height: r.height
  });

  const findContainingBlock = (el, selfSt) => {
    if (selfSt.position === 'fixed') {
      return { rect: null, scrollableX: false, scrollableY: false };
    }
    const needPositioned = selfSt.position === 'absolute';
    let cbRect = null;
    let scrollableX = false;
    let scrollableY = false;
    let p = el.parentElement;
    while (p && p !== document.body && p !== document.documentElement) {
      const st = window.getComputedStyle(p);
      if (cbRect === null) {
        const matches = needPositioned
          ? st.position !== 'static'
          : st.display !== 'inline' && st.display !== 'contents';
        if (matches) {
          cbRect = toRect(p.getBoundingClientRect());
        }
      }
      scrollableX = scrollableX || isScrollable(st.overflowX);
      scrollableY = scrollableY || isScrollable(st.overflowY);
      if (st.position === 'fixed') break;
      p = p.parentElement;
    }
    return { rect: cbRect, scrollableX, scrollableY };
  };

  const resolveEffectiveLayer = (el, selfSt) => {
    let effPos = selfSt.position || 'static';
    let effZ = null;
    let seenSticky = false;
    let cur = el;
    while (cur && cur !== document.body && cur !== document.documentElement) {
      const st = cur === el ? selfSt : window.getComputedStyle(cur);
      const pos = st.position || 'static';
      const z = parseInt(st.zIndex, 10);
      const parsedZ = Number.isFinite(z) ? z : null;
      if (pos === 'fixed') {
        effPos = 'fixed';
        effZ = parsedZ;
        break;
      }
      if (pos === 'sticky') {
        if (!seenSticky || parsedZ !== null) {
          effZ = parsedZ;
        }
        effPos = 'sticky';
        seenSticky = true;
      } else if (!seenSticky && effZ === null && pos !== 'static') {
        effZ = parsedZ;
      }
      cur = cur.parentElement;
    }
    return { position: effPos, zIndex: effZ };
  };

  const computeClippedRect = (el, selfSt, rawRect) => {
    if (selfSt.position === 'fixed') {
      return toRect(rawRect);
    }
    let left = rawRect.left;
    let top = rawRect.top;
    let right = rawRect.right;
    let bottom = rawRect.bottom;
    let reachedCb = selfSt.position !== 'absolute';
    let p = el.parentElement;
    while (p && p !== document.body && p !== document.documentElement) {
      const st = window.getComputedStyle(p);
      if (!reachedCb) {
        if (st.position !== 'static') {
          reachedCb = true;
        } else {
          p = p.parentElement;
          continue;
        }
      }
      const clipX = isClippingOverflow(st.overflowX) || isClippingOverflow(st.overflow);
      const clipY = isClippingOverflow(st.overflowY) || isClippingOverflow(st.overflow);
      if (clipX || clipY) {
        const pr = p.getBoundingClientRect();
        if (clipX) {
          left = Math.max(left, pr.left);
          right = Math.min(right, pr.right);
        }
        if (clipY) {
          top = Math.max(top, pr.top);
          bottom = Math.min(bottom, pr.bottom);
        }
        if (right <= left || bottom <= top) {
          return { x: 0, y: 0, width: 0, height: 0 };
        }
      }
      if (st.position === 'fixed') break;
      p = p.parentElement;
    }
    return {
      x: left,
      y: top,
      width: Math.max(0, right - left),
      height: Math.max(0, bottom - top)
    };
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
    const selfSt = window.getComputedStyle(el);
    if (!isVisible(el, selfSt)) return;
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
    const rawRect = el.getBoundingClientRect();
    const clipRect = computeClippedRect(el, selfSt, rawRect);
    const rect = toRect(rawRect);
    const cb = findContainingBlock(el, selfSt);
    const layer = resolveEffectiveLayer(el, selfSt);
    elements.push({
      selector: buildSelector(el),
      tag,
      input_type: inputType,
      rect,
      clip_rect: clipRect,
      parent_rect: cb.rect,
      visible: true,
      interactive,
      is_canvas: isCanvas,
      node_id: idx,
      ancestor_ids: ancestorIds,
      position: layer.position,
      display: selfSt.display || '',
      pointer_events_none: selfSt.pointerEvents === 'none',
      parent_scrollable_x: cb.scrollableX,
      parent_scrollable_y: cb.scrollableY,
      html_for: tag === 'label' ? (el.getAttribute('for') || null) : null,
      elem_id: el.id ? el.id : null,
      is_sr_only: isSrOnly(selfSt, rawRect),
      z_index: layer.zIndex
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
    scroll_x: window.scrollX || 0,
    scroll_y: window.scrollY || 0,
    elements
  };
})()"#;

fn default_position() -> String {
    "static".to_string()
}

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

    /// Returns `true` if all four coordinates/dimensions and derived
    /// `right()` / `bottom()` edges are finite numbers.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.right().is_finite()
            && self.bottom().is_finite()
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

    /// Linear overlap `(width, height)` with `other` (`(0.0, 0.0)` if disjoint).
    #[must_use]
    pub fn overlap_dims(&self, other: &Self) -> (f64, f64) {
        let w = (self.right().min(other.right()) - self.x.max(other.x)).max(0.0);
        let h = (self.bottom().min(other.bottom()) - self.y.max(other.y)).max(0.0);
        (w, h)
    }

    /// Intersection area with `other` in CSS px^2 (`0.0` if disjoint).
    #[must_use]
    pub fn intersection_area(&self, other: &Self) -> f64 {
        let (w, h) = self.overlap_dims(other);
        w * h
    }

    /// Maximum horizontal pixels by which `self` extends outside `container`.
    #[must_use]
    pub fn horizontal_overflow_beyond(&self, container: &Self) -> f64 {
        let left = (container.x - self.x).max(0.0);
        let right = (self.right() - container.right()).max(0.0);
        left.max(right)
    }

    /// Maximum vertical pixels by which `self` extends outside `container`.
    #[must_use]
    pub fn vertical_overflow_beyond(&self, container: &Self) -> f64 {
        let top = (container.y - self.y).max(0.0);
        let bottom = (self.bottom() - container.bottom()).max(0.0);
        top.max(bottom)
    }

    /// Maximum pixels by which `self` extends outside `container` on any side.
    #[must_use]
    pub fn overflow_beyond(&self, container: &Self) -> f64 {
        self.horizontal_overflow_beyond(container)
            .max(self.vertical_overflow_beyond(container))
    }

    /// Maximum overflow outside `container`, skipping axes where the container
    /// is scrollable (or has zero height on the vertical axis).
    #[must_use]
    pub fn overflow_beyond_respecting_scroll(
        &self,
        container: &Self,
        scrollable_x: bool,
        scrollable_y: bool,
    ) -> f64 {
        let horiz = if scrollable_x {
            0.0
        } else {
            self.horizontal_overflow_beyond(container)
        };
        let vert = if scrollable_y || container.height <= 0.0 {
            0.0
        } else {
            self.vertical_overflow_beyond(container)
        };
        horiz.max(vert)
    }

    /// Maximum horizontal pixels by which `self` extends outside `[0, client_w]`
    /// after shifting by `scroll_x`.
    #[must_use]
    pub fn horizontal_overflow_beyond_viewport(&self, client_w: f64, scroll_x: f64) -> f64 {
        let doc_x = self.x + scroll_x;
        let doc_right = self.right() + scroll_x;
        let left = (-doc_x).max(0.0);
        let right = (doc_right - client_w).max(0.0);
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
    /// Element bounding box intersected with all overflow-clipping ancestors, if captured.
    #[serde(default)]
    pub clip_rect: Option<Rect>,
    /// Bounding box of the CSS containing block, if any.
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
    /// Computed CSS `position` (`static`, `relative`, `absolute`, `fixed`, `sticky`).
    #[serde(default = "default_position")]
    pub position: String,
    /// Computed CSS `display` (e.g. `inline`, `block`, `flex`, `contents`).
    #[serde(default)]
    pub display: String,
    /// Whether computed `pointer-events` is `none`.
    #[serde(default)]
    pub pointer_events_none: bool,
    /// Whether the containing block has `overflow-x: auto|scroll`.
    #[serde(default)]
    pub parent_scrollable_x: bool,
    /// Whether the containing block has `overflow-y: auto|scroll`.
    #[serde(default)]
    pub parent_scrollable_y: bool,
    /// `for` attribute on `<label>` elements, if present.
    #[serde(default)]
    pub html_for: Option<String>,
    /// DOM `id` attribute on the element, if present.
    #[serde(default)]
    pub elem_id: Option<String>,
    /// Whether the element is visually hidden for screen readers (`.sr-only`).
    #[serde(default)]
    pub is_sr_only: bool,
    /// Parsed integer CSS `z-index`, if explicitly set.
    #[serde(default)]
    pub z_index: Option<i32>,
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

    /// Returns `true` if `position` is `fixed`.
    #[must_use]
    pub fn is_fixed(&self) -> bool {
        self.position.eq_ignore_ascii_case("fixed")
    }

    /// Returns `true` if `position` is `fixed` or `sticky`.
    #[must_use]
    pub fn is_fixed_or_sticky(&self) -> bool {
        self.is_fixed() || self.position.eq_ignore_ascii_case("sticky")
    }

    /// Returns the effective rectangle used for sibling overlap detection
    /// (`clip_rect` if present, otherwise `rect`).
    #[must_use]
    pub fn effective_overlap_rect(&self) -> Rect {
        self.clip_rect.unwrap_or(self.rect)
    }

    /// Returns `true` if `position` is normal flow (`static`, `relative`, or unset).
    #[must_use]
    pub fn is_normal_flow(&self) -> bool {
        self.position.is_empty()
            || self.position.eq_ignore_ascii_case("static")
            || self.position.eq_ignore_ascii_case("relative")
    }

    /// Returns `true` if `display` is `inline`.
    #[must_use]
    pub fn is_inline_display(&self) -> bool {
        self.display.eq_ignore_ascii_case("inline")
    }

    /// Returns `true` if `display` is `contents`.
    #[must_use]
    pub fn is_display_contents(&self) -> bool {
        self.display.eq_ignore_ascii_case("contents")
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
    /// Horizontal window scroll offset (`window.scrollX`).
    #[serde(default)]
    pub scroll_x: f64,
    /// Vertical window scroll offset (`window.scrollY`).
    #[serde(default)]
    pub scroll_y: f64,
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

    /// Deserialize a [`PageGeometrySnapshot`] from a [`serde_json::Value`]
    /// returned by CDP `Runtime.evaluate`.
    ///
    /// # Errors
    ///
    /// Returns [`ProbarError::Json`] if `value` does not match the
    /// [`PageGeometrySnapshot`] schema.
    pub fn from_value(value: serde_json::Value) -> ProbarResult<Self> {
        Ok(serde_json::from_value(value)?)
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
    /// more than `tolerance_px` on both axes and `overlap_area_threshold_px2`.
    InteractiveSiblingOverlap {
        /// Selector of the first element.
        selector_a: String,
        /// Selector of the second element.
        selector_b: String,
        /// Intersection area in CSS px^2.
        overlap_area_px2: f64,
    },
    /// Hard-fail: visible interactive element has `width <= 1.0 || height <= 1.0`,
    /// is pushed off-screen horizontally, or is top-clipped at `scroll_y == 0`.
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
    /// Hard-fail: non-finite (`NaN` / `+/-inf`) or invalid zero viewport geometry.
    NonFiniteGeometry {
        /// Subject (snapshot field, config, viewport, or element selector).
        subject: String,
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
            | Self::CanvasOutOfBounds { .. }
            | Self::NonFiniteGeometry { .. } => DefectSeverity::Error,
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
            Self::NonFiniteGeometry { subject } => {
                format!("non-finite or invalid geometry on `{subject}`")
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

    /// Parse a [`serde_json::Value`] snapshot from CDP `Runtime.evaluate` and
    /// audit it.
    ///
    /// # Errors
    ///
    /// Returns [`ProbarError::Json`] if `value` does not match
    /// [`PageGeometrySnapshot`].
    pub fn audit_value(&self, value: serde_json::Value) -> ProbarResult<LayoutAuditReport> {
        let snapshot = PageGeometrySnapshot::from_value(value)?;
        Ok(self.audit(&snapshot))
    }
}

/// Convenience alias for [`DomGeometryGate`].
pub type LayoutAudit = DomGeometryGate;

/// Pure, deterministic DOM geometry audit engine.
///
/// Inspects `snapshot` against `cfg` and returns a [`LayoutAuditReport`]
/// containing every detected defect. Fails closed on any non-finite (`NaN` /
/// `+/-inf`) geometry values.
#[must_use]
pub fn audit_geometry(
    snapshot: &PageGeometrySnapshot,
    cfg: &LayoutAuditConfig,
) -> LayoutAuditReport {
    let mut defects = Vec::new();
    let header_valid = validate_header_and_config(snapshot, cfg, &mut defects);

    if header_valid {
        check_page_horizontal_overflow(snapshot, &mut defects);
        let client_w = effective_client_width(snapshot);
        for elem in &snapshot.elements {
            check_element_geometry(elem, snapshot, client_w, cfg, &mut defects);
        }
        check_interactive_sibling_overlaps(&snapshot.elements, cfg, &mut defects);
    }

    LayoutAuditReport {
        url: snapshot.url.clone(),
        viewport: snapshot.viewport.clone(),
        defects,
        fail_on_warnings: cfg.fail_on_warnings,
    }
}

fn validate_header_and_config(
    snapshot: &PageGeometrySnapshot,
    cfg: &LayoutAuditConfig,
    defects: &mut Vec<LayoutDefect>,
) -> bool {
    let mut ok = true;
    let config_ok = cfg.tolerance_px.is_finite()
        && cfg.tolerance_px >= 0.0
        && cfg.overlap_area_threshold_px2.is_finite()
        && cfg.overlap_area_threshold_px2 >= 0.0
        && cfg.min_mobile_touch_px.is_finite()
        && cfg.min_mobile_touch_px >= 0.0;
    if !config_ok {
        defects.push(LayoutDefect::new(LayoutDefectKind::NonFiniteGeometry {
            subject: "config".to_string(),
        }));
        ok = false;
    }
    if snapshot.viewport.width == 0 || snapshot.viewport.height == 0 {
        defects.push(LayoutDefect::new(LayoutDefectKind::NonFiniteGeometry {
            subject: format!("viewport ({})", snapshot.viewport),
        }));
        ok = false;
    }
    let page_nums_ok = snapshot.scroll_width.is_finite()
        && snapshot.scroll_width >= 0.0
        && snapshot.client_width.is_finite()
        && snapshot.client_width >= 0.0
        && snapshot.scroll_x.is_finite()
        && snapshot.scroll_y.is_finite();
    if !page_nums_ok {
        defects.push(LayoutDefect::new(LayoutDefectKind::NonFiniteGeometry {
            subject: "snapshot".to_string(),
        }));
        ok = false;
    }
    ok
}

fn effective_client_width(snapshot: &PageGeometrySnapshot) -> f64 {
    if snapshot.client_width > 0.0 {
        snapshot.client_width
    } else {
        f64::from(snapshot.viewport.width)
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

fn check_element_finite(elem: &ElementBox, defects: &mut Vec<LayoutDefect>) -> bool {
    if !elem.rect.is_finite() {
        defects.push(LayoutDefect::new(LayoutDefectKind::NonFiniteGeometry {
            subject: elem.selector.clone(),
        }));
        return false;
    }
    if elem.parent_rect.is_some_and(|p| !p.is_finite()) {
        defects.push(LayoutDefect::new(LayoutDefectKind::NonFiniteGeometry {
            subject: format!("{}.parent_rect", elem.selector),
        }));
        return false;
    }
    if elem.clip_rect.is_some_and(|c| !c.is_finite()) {
        defects.push(LayoutDefect::new(LayoutDefectKind::NonFiniteGeometry {
            subject: format!("{}.clip_rect", elem.selector),
        }));
        return false;
    }
    true
}

fn check_element_geometry(
    elem: &ElementBox,
    snapshot: &PageGeometrySnapshot,
    client_w: f64,
    cfg: &LayoutAuditConfig,
    defects: &mut Vec<LayoutDefect>,
) {
    if !elem.visible || !check_element_finite(elem, defects) {
        return;
    }

    if elem.is_canvas {
        check_canvas_bounds(
            elem,
            client_w,
            snapshot.scroll_x,
            snapshot.scroll_y,
            cfg.tolerance_px,
            defects,
        );
    }

    if elem.interactive || elem.is_range_input() {
        check_clipped_or_zero_size(
            elem,
            client_w,
            snapshot.scroll_x,
            snapshot.scroll_y,
            defects,
        );
        check_control_escapes_parent(elem, client_w, snapshot.scroll_x, cfg.tolerance_px, defects);
        check_mobile_touch_target(elem, &snapshot.viewport, cfg.min_mobile_touch_px, defects);
    }
}

fn effective_scroll_x(elem: &ElementBox, scroll_x: f64) -> f64 {
    if elem.is_fixed() {
        0.0
    } else {
        scroll_x
    }
}

fn check_canvas_bounds(
    elem: &ElementBox,
    client_w: f64,
    scroll_x: f64,
    scroll_y: f64,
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

    let top_clipped = elem.parent_rect.is_none()
        && (elem.is_fixed() || scroll_y.abs() <= f64::EPSILON)
        && elem.rect.bottom() <= 0.0;
    if top_clipped {
        defects.push(LayoutDefect::new(LayoutDefectKind::CanvasOutOfBounds {
            selector: elem.selector.clone(),
            overflow_px: -elem.rect.bottom(),
        }));
        return;
    }

    let overflow_px = compute_containment_overflow(elem, client_w, scroll_x);
    if overflow_px > tolerance_px {
        defects.push(LayoutDefect::new(LayoutDefectKind::CanvasOutOfBounds {
            selector: elem.selector.clone(),
            overflow_px,
        }));
    }
}

fn check_clipped_or_zero_size(
    elem: &ElementBox,
    client_w: f64,
    scroll_x: f64,
    scroll_y: f64,
    defects: &mut Vec<LayoutDefect>,
) {
    if elem.is_sr_only || elem.is_display_contents() {
        return;
    }
    let eff_scroll_x = effective_scroll_x(elem, scroll_x);
    let collapsed = elem.rect.width <= 1.0 || elem.rect.height <= 1.0;
    let doc_x = elem.rect.x + eff_scroll_x;
    let doc_right = elem.rect.right() + eff_scroll_x;
    let horiz_off_screen = !elem.parent_scrollable_x && (doc_right <= 0.0 || doc_x >= client_w);
    let top_clipped = (elem.is_fixed() || scroll_y.abs() <= f64::EPSILON)
        && !elem.parent_scrollable_y
        && elem.rect.bottom() <= 0.0;
    if collapsed || horiz_off_screen || top_clipped {
        defects.push(LayoutDefect::new(
            LayoutDefectKind::ClippedOrZeroSizeControl {
                selector: elem.selector.clone(),
                width: elem.rect.width,
                height: elem.rect.height,
            },
        ));
    }
}

fn compute_containment_overflow(elem: &ElementBox, client_w: f64, scroll_x: f64) -> f64 {
    let parent_overflow = elem.parent_rect.map_or(0.0, |parent| {
        elem.rect.overflow_beyond_respecting_scroll(
            &parent,
            elem.parent_scrollable_x,
            elem.parent_scrollable_y,
        )
    });
    let vp_overflow = if elem.parent_scrollable_x {
        0.0
    } else {
        elem.rect
            .horizontal_overflow_beyond_viewport(client_w, effective_scroll_x(elem, scroll_x))
    };
    parent_overflow.max(vp_overflow)
}

fn check_control_escapes_parent(
    elem: &ElementBox,
    client_w: f64,
    scroll_x: f64,
    tolerance_px: f64,
    defects: &mut Vec<LayoutDefect>,
) {
    if elem.is_sr_only || elem.is_display_contents() {
        return;
    }
    let overflow_px = compute_containment_overflow(elem, client_w, scroll_x);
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
    if !viewport.is_mobile() || elem.is_sr_only || elem.is_display_contents() {
        return;
    }
    let is_exempt_inline = elem.is_inline_display()
        && (elem.tag.eq_ignore_ascii_case("a") || elem.tag.eq_ignore_ascii_case("label"));
    if is_exempt_inline {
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

fn are_associated_label_control(a: &ElementBox, b: &ElementBox) -> bool {
    let a_for_b = a.tag.eq_ignore_ascii_case("label")
        && a.html_for
            .as_deref()
            .is_some_and(|f| !f.is_empty() && b.elem_id.as_deref() == Some(f));
    let b_for_a = b.tag.eq_ignore_ascii_case("label")
        && b.html_for
            .as_deref()
            .is_some_and(|f| !f.is_empty() && a.elem_id.as_deref() == Some(f));
    a_for_b || b_for_a
}

fn is_overlay_over_normal_flow(a: &ElementBox, b: &ElementBox) -> bool {
    let one_pinned_one_not = a.is_fixed_or_sticky() != b.is_fixed_or_sticky();
    let distinct_fixed_layers = a.is_fixed() && b.is_fixed() && a.z_index != b.z_index;
    one_pinned_one_not || distinct_fixed_layers
}

fn should_skip_overlap_pair(a: &ElementBox, b: &ElementBox) -> bool {
    are_ancestor_descendant(a, b)
        || are_associated_label_control(a, b)
        || is_overlay_over_normal_flow(a, b)
}

fn is_overlap_candidate(elem: &ElementBox) -> bool {
    let active_interactive = elem.interactive || elem.is_range_input();
    let renderable = elem.visible
        && !elem.pointer_events_none
        && !elem.is_sr_only
        && !elem.is_display_contents();
    let overlap_rect = elem.effective_overlap_rect();
    renderable && active_interactive && overlap_rect.is_finite() && overlap_rect.area() > 0.0
}

fn detect_sibling_overlap(
    a: &ElementBox,
    b: &ElementBox,
    cfg: &LayoutAuditConfig,
) -> Option<LayoutDefect> {
    if should_skip_overlap_pair(a, b) {
        return None;
    }
    let (overlap_w, overlap_h) = a
        .effective_overlap_rect()
        .overlap_dims(&b.effective_overlap_rect());
    let area = overlap_w * overlap_h;
    if overlap_w > cfg.tolerance_px
        && overlap_h > cfg.tolerance_px
        && area > cfg.overlap_area_threshold_px2
    {
        return Some(LayoutDefect::new(
            LayoutDefectKind::InteractiveSiblingOverlap {
                selector_a: a.selector.clone(),
                selector_b: b.selector.clone(),
                overlap_area_px2: area,
            },
        ));
    }
    None
}

fn check_interactive_sibling_overlaps(
    elements: &[ElementBox],
    cfg: &LayoutAuditConfig,
    defects: &mut Vec<LayoutDefect>,
) {
    let candidates: Vec<&ElementBox> = elements
        .iter()
        .filter(|e| is_overlap_candidate(e))
        .collect();

    for (idx, a) in candidates.iter().enumerate() {
        for b in candidates.iter().skip(idx + 1) {
            if let Some(defect) = detect_sibling_overlap(a, b, cfg) {
                defects.push(defect);
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn make_element(
        selector: &str,
        tag: &str,
        rect: Rect,
        parent_rect: Option<Rect>,
    ) -> ElementBox {
        ElementBox {
            selector: selector.to_string(),
            tag: tag.to_string(),
            input_type: None,
            rect,
            clip_rect: None,
            parent_rect,
            visible: true,
            interactive: tag != "canvas",
            is_canvas: tag == "canvas",
            node_id: None,
            ancestor_ids: Vec::new(),
            position: "static".to_string(),
            display: "block".to_string(),
            pointer_events_none: false,
            parent_scrollable_x: false,
            parent_scrollable_y: false,
            html_for: None,
            elem_id: None,
            is_sr_only: false,
            z_index: None,
        }
    }

    fn make_button(selector: &str, rect: Rect, parent_rect: Option<Rect>) -> ElementBox {
        make_element(selector, "button", rect, parent_rect)
    }

    fn make_range_slider(selector: &str, rect: Rect, parent_rect: Option<Rect>) -> ElementBox {
        let mut elem = make_element(selector, "input", rect, parent_rect);
        elem.input_type = Some("range".to_string());
        elem
    }

    fn make_canvas(selector: &str, rect: Rect, parent_rect: Option<Rect>) -> ElementBox {
        make_element(selector, "canvas", rect, parent_rect)
    }

    fn make_snapshot(viewport: ViewportSpec, elements: Vec<ElementBox>) -> PageGeometrySnapshot {
        let vp_w = f64::from(viewport.width);
        PageGeometrySnapshot {
            url: "https://example.test/demo".to_string(),
            viewport,
            scroll_width: vp_w,
            client_width: vp_w,
            scroll_x: 0.0,
            scroll_y: 0.0,
            elements,
        }
    }

    fn clean_snapshot(viewport: ViewportSpec) -> PageGeometrySnapshot {
        let vp_w = f64::from(viewport.width);
        let container = Rect::new(16.0, 16.0, vp_w - 32.0, 400.0);
        make_snapshot(
            viewport,
            vec![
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
        )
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
        let parent = Rect::new(16.0, 16.0, 300.0, 120.0);
        let slider = make_range_slider(
            "input#freq-slider",
            Rect::new(24.0, 40.0, 332.0, 44.0),
            Some(parent),
        );
        let snap = make_snapshot(STANDARD_VIEWPORTS[2].clone(), vec![slider]);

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
        let parent = Rect::new(10.0, 10.0, 200.0, 80.0);
        let btn = make_button(
            "button#ok",
            Rect::new(11.0, 20.0, 200.0, 48.0),
            Some(parent),
        );
        let snap = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![btn]);

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(report.passed());
    }

    #[test]
    fn test_scrollable_parent_axis_exempts_containment() {
        let parent = Rect::new(16.0, 16.0, 300.0, 100.0);
        // Vertically scrollable container: child extends below bottom -> allowed
        let mut v_btn = make_button(
            "button#below-fold",
            Rect::new(24.0, 140.0, 120.0, 48.0),
            Some(parent),
        );
        v_btn.parent_scrollable_y = true;

        // Horizontally scrollable container: child extends past right -> allowed
        let mut h_btn = make_button(
            "button#carousel-item",
            Rect::new(400.0, 24.0, 120.0, 48.0),
            Some(parent),
        );
        h_btn.parent_scrollable_x = true;

        let snap = make_snapshot(STANDARD_VIEWPORTS[2].clone(), vec![v_btn, h_btn]);
        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(
            report.passed(),
            "scrollable parent axes should not false-fail: {}",
            report.format_summary()
        );
    }

    #[test]
    fn test_client_width_used_for_viewport_overflow_and_scroll_x_offscreen() {
        // client_width (1425) < viewport.width (1440) due to 15px scrollbar
        let mut snap = make_snapshot(
            STANDARD_VIEWPORTS[0].clone(),
            vec![make_button(
                "button#under-scrollbar",
                Rect::new(1350.0, 20.0, 85.0, 48.0),
                None,
            )],
        );
        snap.client_width = 1425.0;
        snap.scroll_width = 1425.0;

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(!report.passed());
        assert!(matches!(
            &report.errors()[0].kind,
            LayoutDefectKind::ControlEscapesParent {
                selector,
                overflow_px
            } if selector == "button#under-scrollbar" && (*overflow_px - 10.0).abs() < 0.01
        ));

        // Element scrolled off-left of viewport while scroll_x = 200 -> doc_x = 120 (on-screen!)
        let mut scrolled = make_snapshot(
            STANDARD_VIEWPORTS[0].clone(),
            vec![make_button(
                "button#scrolled-in-doc",
                Rect::new(-80.0, 20.0, 120.0, 48.0),
                None,
            )],
        );
        scrolled.scroll_x = 200.0;
        let scrolled_report = audit_geometry(&scrolled, &LayoutAuditConfig::default());
        assert!(
            scrolled_report.passed(),
            "doc-space position is on-screen when scroll_x=200: {}",
            scrolled_report.format_summary()
        );
    }

    #[test]
    fn test_vertical_top_clip_at_scroll_y_zero() {
        let top_clipped = make_button(
            "button#above-top",
            Rect::new(20.0, -60.0, 120.0, 48.0),
            None,
        );
        let snap = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![top_clipped.clone()]);
        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(!report.passed());
        assert!(matches!(
            &report.errors()[0].kind,
            LayoutDefectKind::ClippedOrZeroSizeControl { selector, .. }
                if selector == "button#above-top"
        ));

        // When user has scrolled down (scroll_y > 0), elements above viewport are normal
        let mut scrolled_y = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![top_clipped]);
        scrolled_y.scroll_y = 300.0;
        let report_scrolled = audit_geometry(&scrolled_y, &LayoutAuditConfig::default());
        assert!(report_scrolled.passed());
    }

    #[test]
    fn test_interactive_sibling_overlap_hard_fails() {
        let parent = Rect::new(0.0, 0.0, 600.0, 200.0);
        let btn_a = make_button(
            "button#save",
            Rect::new(20.0, 20.0, 100.0, 48.0),
            Some(parent),
        );
        let btn_b = make_button(
            "button#cancel",
            Rect::new(100.0, 20.0, 100.0, 48.0),
            Some(parent),
        );
        let snap = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![btn_a, btn_b]);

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
    fn test_subpixel_hairline_overlap_does_not_false_fail() {
        let parent = Rect::new(0.0, 0.0, 600.0, 400.0);
        // 0.02px horizontal touch over 343px height => area 6.86 > 4.0, but width 0.02 <= 1.5
        let btn_a = make_button(
            "button#left",
            Rect::new(20.0, 20.0, 100.0, 343.0),
            Some(parent),
        );
        let btn_b = make_button(
            "button#right",
            Rect::new(119.98, 20.0, 100.0, 343.0),
            Some(parent),
        );
        let snap = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![btn_a, btn_b]);

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(
            report.passed(),
            "subpixel hairline touch must not trigger overlap: {}",
            report.format_summary()
        );
    }

    #[test]
    fn test_overlap_exemptions_label_for_pointer_events_and_fixed_overlay() {
        let parent = Rect::new(0.0, 0.0, 600.0, 200.0);

        // 1. <label for="vol"> overlapping <input id="vol">
        let mut label = make_element(
            "label#vol-lbl",
            "label",
            Rect::new(20.0, 20.0, 200.0, 48.0),
            Some(parent),
        );
        label.html_for = Some("vol".to_string());
        let mut input = make_range_slider(
            "input#vol",
            Rect::new(40.0, 24.0, 160.0, 40.0),
            Some(parent),
        );
        input.elem_id = Some("vol".to_string());

        // 2. pointer-events: none element overlapping a button
        let mut ghost = make_button(
            "button#ghost",
            Rect::new(260.0, 20.0, 100.0, 48.0),
            Some(parent),
        );
        ghost.pointer_events_none = true;
        let real_btn = make_button(
            "button#real",
            Rect::new(270.0, 20.0, 100.0, 48.0),
            Some(parent),
        );

        // 3. fixed/sticky nav overlapping normal-flow button
        let mut sticky_nav = make_button(
            "button#sticky-cta",
            Rect::new(420.0, 20.0, 100.0, 48.0),
            None,
        );
        sticky_nav.position = "sticky".to_string();
        let flow_btn = make_button(
            "button#flow",
            Rect::new(430.0, 20.0, 100.0, 48.0),
            Some(parent),
        );

        let snap = make_snapshot(
            STANDARD_VIEWPORTS[0].clone(),
            vec![label, input, ghost, real_btn, sticky_nav, flow_btn],
        );
        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(
            report.passed(),
            "exempt overlap pairs must pass: {}",
            report.format_summary()
        );
    }

    #[test]
    fn test_ancestor_descendant_overlap_is_not_false_positive() {
        let parent = Rect::new(0.0, 0.0, 600.0, 200.0);
        let mut label = make_element(
            "label#gain-label",
            "label",
            Rect::new(20.0, 20.0, 220.0, 48.0),
            Some(parent),
        );
        label.node_id = Some(10);
        let mut input = make_range_slider(
            "input#gain",
            Rect::new(80.0, 24.0, 150.0, 40.0),
            Some(label.rect),
        );
        input.node_id = Some(11);
        input.ancestor_ids = vec![10];

        let snap = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![label, input]);
        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(
            report.passed(),
            "nested label/input must not trigger sibling overlap: {}",
            report.format_summary()
        );
    }

    #[test]
    fn test_clipped_or_zero_size_control_and_sr_only_exemption() {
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
        let mut sr_only = make_button("a.sr-only", Rect::new(0.0, 0.0, 1.0, 1.0), Some(parent));
        sr_only.is_sr_only = true;
        let mut contents_el = make_button(
            "button#contents",
            Rect::new(0.0, 0.0, 0.0, 0.0),
            Some(parent),
        );
        contents_el.display = "contents".to_string();

        let snap = make_snapshot(
            STANDARD_VIEWPORTS[0].clone(),
            vec![zero_btn, offscreen_btn, sr_only, contents_el],
        );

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
        let snap = make_snapshot(
            STANDARD_VIEWPORTS[1].clone(),
            vec![zero_canvas, wide_canvas],
        );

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
    fn test_small_touch_target_warns_only_on_mobile_and_exempts_inline_links() {
        let container = Rect::new(0.0, 0.0, 375.0, 200.0);
        let small_btn = make_button(
            "button#tiny",
            Rect::new(20.0, 20.0, 32.0, 28.0),
            Some(container),
        );
        let mut inline_link = make_element(
            "a.prose-link",
            "a",
            Rect::new(20.0, 80.0, 80.0, 18.0),
            Some(container),
        );
        inline_link.display = "inline".to_string();
        let mut inline_label = make_element(
            "label.inline-lbl",
            "label",
            Rect::new(120.0, 80.0, 60.0, 18.0),
            Some(container),
        );
        inline_label.display = "inline".to_string();

        // Mobile: only small_btn warns; inline <a> and inline <label> are exempt
        let mobile_snap = make_snapshot(
            STANDARD_VIEWPORTS[2].clone(),
            vec![small_btn.clone(), inline_link, inline_label],
        );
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
        assert!(!audit_geometry(&mobile_snap, &strict_cfg).passed());

        // Desktop: does NOT warn
        let desktop_snap = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![small_btn]);
        let desktop_report = audit_geometry(&desktop_snap, &LayoutAuditConfig::default());
        assert!(desktop_report.passed());
        assert!(desktop_report.warnings().is_empty());
    }

    #[test]
    fn test_nan_and_non_finite_geometry_fail_closed() {
        // NaN in snapshot scroll_width
        let mut nan_snap = clean_snapshot(STANDARD_VIEWPORTS[0].clone());
        nan_snap.scroll_width = f64::NAN;
        let r1 = audit_geometry(&nan_snap, &LayoutAuditConfig::default());
        assert!(!r1.passed());
        assert!(matches!(
            &r1.errors()[0].kind,
            LayoutDefectKind::NonFiniteGeometry { subject } if subject == "snapshot"
        ));

        // NaN in element rect
        let nan_btn = make_button("button#nan", Rect::new(f64::NAN, 10.0, 100.0, 48.0), None);
        let elem_snap = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![nan_btn]);
        let r2 = audit_geometry(&elem_snap, &LayoutAuditConfig::default());
        assert!(!r2.passed());
        assert!(matches!(
            &r2.errors()[0].kind,
            LayoutDefectKind::NonFiniteGeometry { subject } if subject == "button#nan"
        ));

        // Infinite config threshold
        let inf_cfg = LayoutAuditConfig {
            tolerance_px: f64::INFINITY,
            ..LayoutAuditConfig::default()
        };
        let r3 = audit_geometry(&clean_snapshot(STANDARD_VIEWPORTS[0].clone()), &inf_cfg);
        assert!(!r3.passed());
        assert!(matches!(
            &r3.errors()[0].kind,
            LayoutDefectKind::NonFiniteGeometry { subject } if subject == "config"
        ));
    }

    #[test]
    fn test_invisible_elements_are_ignored() {
        let mut hidden = make_button(
            "button#hidden",
            Rect::new(0.0, 0.0, 0.0, 0.0),
            Some(Rect::new(0.0, 0.0, 100.0, 100.0)),
        );
        hidden.visible = false;
        let snap = make_snapshot(STANDARD_VIEWPORTS[2].clone(), vec![hidden]);

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(report.passed());
        assert!(report.defects.is_empty());
    }

    #[test]
    fn test_json_and_value_deserialization_via_gate() {
        let json = r#"{
            "url": "https://noahgift.com/demo",
            "viewport": { "name": "Mobile", "width": 375, "height": 812 },
            "scroll_width": 375.0,
            "client_width": 375.0,
            "scroll_x": 0.0,
            "scroll_y": 0.0,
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
        let report_json = gate.audit_json(json).expect("valid snapshot JSON");
        assert!(!report_json.passed());
        assert_eq!(report_json.url, "https://noahgift.com/demo");
        assert_eq!(
            report_json.viewport,
            ViewportSpec::named("Mobile", 375, 812)
        );
        assert_eq!(report_json.errors().len(), 1);
        assert!(matches!(
            &report_json.errors()[0].kind,
            LayoutDefectKind::ControlEscapesParent { selector, .. } if selector == "input#rate"
        ));

        let val: serde_json::Value = serde_json::from_str(json).expect("valid JSON value");
        let report_val = gate.audit_value(val).expect("valid snapshot Value");
        assert_eq!(report_json, report_val);
    }

    #[test]
    fn test_dom_geometry_probe_js_contains_required_css_rules() {
        assert!(DOM_GEOMETRY_PROBE_JS.starts_with("(() => {"));
        assert!(DOM_GEOMETRY_PROBE_JS.ends_with("})()"));
        for needle in [
            r#"input:not([type="hidden" i])"#,
            r#"[tabindex]:not([tabindex^="-"])"#,
            "scroll_width",
            "client_width",
            "scroll_x",
            "scroll_y",
            "parent_rect",
            "parent_scrollable_x",
            "parent_scrollable_y",
            "ancestor_ids",
            "pointer_events_none",
            "html_for",
            "elem_id",
            "is_sr_only",
            "is_canvas",
            "clip_rect",
            "computeClippedRect",
            "resolveEffectiveLayer",
            "z_index",
            "document.body",
            "DETAILS",
            "maxHeight",
        ] {
            assert!(
                DOM_GEOMETRY_PROBE_JS.contains(needle),
                "probe JS missing required token: {needle}"
            );
        }
    }

    #[test]
    fn test_clip_rect_prevents_false_overlap_from_scrolled_panel() {
        let panel = Rect::new(0.0, 0.0, 200.0, 200.0);
        // Raw rect extends past panel right edge to x=260, overlapping outside button at x=220,
        // but panel clips it to width=180 (right=200), so visible clip_rect is disjoint!
        let mut inside_btn = make_button(
            "button#scrolled-panel-item",
            Rect::new(140.0, 20.0, 120.0, 48.0),
            Some(panel),
        );
        inside_btn.parent_scrollable_x = true;
        inside_btn.clip_rect = Some(Rect::new(140.0, 20.0, 60.0, 48.0));

        let outside_btn = make_button("button#outside", Rect::new(220.0, 20.0, 100.0, 48.0), None);
        let snap = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![inside_btn, outside_btn]);
        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(
            report.passed(),
            "clipped scrollport item must not false-overlap outside button: {}",
            report.format_summary()
        );
    }

    #[test]
    fn test_fixed_element_scroll_invariance_and_top_clip() {
        // Fixed button at viewport x=1320 (fits in 1440), even when page scroll_x=500 -> PASS
        let mut fixed_ok = make_button(
            "button#fixed-fab",
            Rect::new(1320.0, 20.0, 100.0, 48.0),
            None,
        );
        fixed_ok.position = "fixed".to_string();
        let mut snap_ok = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![fixed_ok]);
        snap_ok.scroll_x = 500.0;
        snap_ok.scroll_y = 600.0;
        let report_ok = audit_geometry(&snap_ok, &LayoutAuditConfig::default());
        assert!(
            report_ok.passed(),
            "fixed element must ignore scroll_x: {}",
            report_ok.format_summary()
        );

        // Fixed button pushed above top (bottom <= 0) must fail EVEN when scroll_y > 0
        let mut fixed_top_clipped = make_button(
            "button#fixed-off-top",
            Rect::new(20.0, -60.0, 100.0, 48.0),
            None,
        );
        fixed_top_clipped.position = "fixed".to_string();
        let mut snap_bad = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![fixed_top_clipped]);
        snap_bad.scroll_y = 400.0;
        let report_bad = audit_geometry(&snap_bad, &LayoutAuditConfig::default());
        assert!(!report_bad.passed());
        assert!(matches!(
            &report_bad.errors()[0].kind,
            LayoutDefectKind::ClippedOrZeroSizeControl { selector, .. }
                if selector == "button#fixed-off-top"
        ));
    }

    #[test]
    fn test_fixed_vs_absolute_and_distinct_z_index_fixed_overlays_exempt() {
        let parent = Rect::new(0.0, 0.0, 600.0, 200.0);
        // fixed navbar vs absolute badge -> exempt
        let mut fixed_nav = make_button("button#nav", Rect::new(20.0, 20.0, 120.0, 48.0), None);
        fixed_nav.position = "fixed".to_string();
        fixed_nav.z_index = Some(10);

        let mut abs_badge = make_button(
            "button#badge",
            Rect::new(40.0, 24.0, 80.0, 44.0),
            Some(parent),
        );
        abs_badge.position = "absolute".to_string();

        // fixed modal (z-index 100) over fixed navbar (z-index 10) -> exempt
        let mut fixed_modal = make_button(
            "button#modal-close",
            Rect::new(30.0, 20.0, 100.0, 48.0),
            None,
        );
        fixed_modal.position = "fixed".to_string();
        fixed_modal.z_index = Some(100);

        let snap = make_snapshot(
            STANDARD_VIEWPORTS[0].clone(),
            vec![fixed_nav, abs_badge, fixed_modal],
        );
        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(
            report.passed(),
            "fixed vs absolute and distinct-z fixed overlays must be exempt: {}",
            report.format_summary()
        );
    }

    #[test]
    fn test_top_clipped_canvas_hard_fails() {
        // Normal top-level canvas above top at scroll_y = 0
        let clipped_canvas = make_canvas(
            "canvas#top-clip",
            Rect::new(20.0, -250.0, 400.0, 200.0),
            None,
        );
        let snap = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![clipped_canvas.clone()]);
        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(!report.passed());
        assert!(matches!(
            &report.errors()[0].kind,
            LayoutDefectKind::CanvasOutOfBounds {
                selector,
                overflow_px
            } if selector == "canvas#top-clip" && (*overflow_px - 50.0).abs() < 0.01
        ));

        // Same normal canvas when scroll_y > 0 is legitimately scrolled past
        let mut scrolled = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![clipped_canvas]);
        scrolled.scroll_y = 400.0;
        assert!(audit_geometry(&scrolled, &LayoutAuditConfig::default()).passed());

        // Fixed canvas above top fails even when scroll_y > 0
        let mut fixed_canvas = make_canvas(
            "canvas#fixed-clip",
            Rect::new(20.0, -250.0, 400.0, 200.0),
            None,
        );
        fixed_canvas.position = "fixed".to_string();
        let mut fixed_scrolled = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![fixed_canvas]);
        fixed_scrolled.scroll_y = 400.0;
        assert!(!audit_geometry(&fixed_scrolled, &LayoutAuditConfig::default()).passed());
    }

    #[test]
    fn test_zero_clip_rect_slider_still_fails_parent_escape_without_false_overlap() {
        let parent = Rect::new(0.0, 0.0, 200.0, 100.0);
        // Slider pushed completely outside a non-scrollable overflow:hidden parent:
        // clip_rect collapses to 0x0, raw rect overlaps outside button at x=240.
        let mut clipped_slider = make_range_slider(
            "input#clipped-slider",
            Rect::new(220.0, 20.0, 140.0, 44.0),
            Some(parent),
        );
        clipped_slider.clip_rect = Some(Rect::new(0.0, 0.0, 0.0, 0.0));

        let outside_btn = make_button(
            "button#outside-sibling",
            Rect::new(240.0, 20.0, 100.0, 48.0),
            None,
        );
        let snap = make_snapshot(
            STANDARD_VIEWPORTS[0].clone(),
            vec![clipped_slider, outside_btn],
        );

        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(!report.passed());
        // Must catch ControlEscapesParent, and must NOT false-flag InteractiveSiblingOverlap
        assert!(report.errors().iter().any(|d| matches!(
            &d.kind,
            LayoutDefectKind::ControlEscapesParent { selector, .. }
                if selector == "input#clipped-slider"
        )));
        assert!(!report
            .errors()
            .iter()
            .any(|d| matches!(d.kind, LayoutDefectKind::InteractiveSiblingOverlap { .. })));
    }

    #[test]
    fn test_inherited_fixed_sticky_wrapper_buttons_with_z_index() {
        let parent = Rect::new(0.0, 0.0, 1440.0, 64.0);
        // Child button inside a fixed navbar (inherits position="fixed", z_index=20)
        let mut nav_child = make_button(
            "button#nav-menu",
            Rect::new(20.0, 8.0, 100.0, 48.0),
            Some(parent),
        );
        nav_child.position = "fixed".to_string();
        nav_child.z_index = Some(20);

        // Child button inside a fixed modal (inherits position="fixed", z_index=100)
        let mut modal_child =
            make_button("button#modal-ok", Rect::new(30.0, 8.0, 100.0, 48.0), None);
        modal_child.position = "fixed".to_string();
        modal_child.z_index = Some(100);

        // Normal-flow button behind both
        let flow_btn = make_button(
            "button#page-cta",
            Rect::new(25.0, 8.0, 120.0, 48.0),
            Some(Rect::new(0.0, 0.0, 1440.0, 400.0)),
        );

        let snap = make_snapshot(
            STANDARD_VIEWPORTS[0].clone(),
            vec![nav_child, modal_child, flow_btn],
        );
        let report = audit_geometry(&snap, &LayoutAuditConfig::default());
        assert!(
            report.passed(),
            "inherited fixed/z-index wrapper buttons must not false-overlap: {}",
            report.format_summary()
        );
    }

    #[test]
    fn test_resolve_effective_layer_governs_fixed_z_index_and_detects_same_layer() {
        let start = DOM_GEOMETRY_PROBE_JS
            .find("const resolveEffectiveLayer =")
            .expect("resolveEffectiveLayer in probe JS");
        let end = DOM_GEOMETRY_PROBE_JS[start..]
            .find("const computeClippedRect =")
            .expect("computeClippedRect after resolveEffectiveLayer");
        let fn_src = &DOM_GEOMETRY_PROBE_JS[start..start + end];
        assert!(
            !fn_src.contains("if (effZ === null && pos !== 'static')"),
            "resolveEffectiveLayer must not latch effZ on inner non-static child before fixed/sticky ancestor"
        );
        assert!(
            fn_src.contains("effPos = 'fixed';") && fn_src.contains("effZ = parsedZ;"),
            "resolveEffectiveLayer must override effZ from fixed/sticky stacking context"
        );

        // Two overlapping buttons inside the same fixed layer (even with auto z-index) must fail.
        let mut btn_a = make_button("button#modal-a", Rect::new(20.0, 20.0, 100.0, 48.0), None);
        btn_a.position = "fixed".to_string();
        let mut btn_b = make_button("button#modal-b", Rect::new(40.0, 24.0, 100.0, 48.0), None);
        btn_b.position = "fixed".to_string();
        let same_layer = make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![btn_a, btn_b]);
        let same_report = audit_geometry(&same_layer, &LayoutAuditConfig::default());
        assert!(
            !same_report.passed(),
            "overlapping buttons in same fixed layer must fail"
        );
        assert!(same_report
            .errors()
            .iter()
            .any(|d| matches!(d.kind, LayoutDefectKind::InteractiveSiblingOverlap { .. })));
    }

    #[test]
    fn test_rect_overflow_edges_and_negative_config_or_page_dims_fail_closed() {
        // Finite x/width or y/height whose sum overflows f64 to +inf.
        for (sel, rect) in [
            ("button#overflow-right", Rect::new(1e308, 0.0, 1e308, 48.0)),
            ("button#overflow-bottom", Rect::new(0.0, 1e308, 48.0, 1e308)),
        ] {
            let btn = make_button(sel, rect, None);
            let r = audit_geometry(
                &make_snapshot(STANDARD_VIEWPORTS[0].clone(), vec![btn]),
                &LayoutAuditConfig::default(),
            );
            assert!(!r.passed());
            assert!(matches!(
                &r.errors()[0].kind,
                LayoutDefectKind::NonFiniteGeometry { subject } if subject == sel
            ));
        }

        // Negative page scroll_width / client_width must fail as NonFiniteGeometry("snapshot").
        for (scroll_w, client_w) in [(0.0, -10.0), (-1.0, 1440.0)] {
            let mut bad_snap = clean_snapshot(STANDARD_VIEWPORTS[0].clone());
            bad_snap.scroll_width = scroll_w;
            bad_snap.client_width = client_w;
            let r = audit_geometry(&bad_snap, &LayoutAuditConfig::default());
            assert!(!r.passed());
            assert!(matches!(
                &r.errors()[0].kind,
                LayoutDefectKind::NonFiniteGeometry { subject } if subject == "snapshot"
            ));
        }

        // Negative config thresholds must fail as NonFiniteGeometry("config").
        for bad_cfg in [
            LayoutAuditConfig {
                tolerance_px: -0.5,
                ..LayoutAuditConfig::default()
            },
            LayoutAuditConfig {
                overlap_area_threshold_px2: -1.0,
                ..LayoutAuditConfig::default()
            },
            LayoutAuditConfig {
                min_mobile_touch_px: -10.0,
                ..LayoutAuditConfig::default()
            },
        ] {
            let r_cfg = audit_geometry(&clean_snapshot(STANDARD_VIEWPORTS[0].clone()), &bad_cfg);
            assert!(!r_cfg.passed());
            assert!(matches!(
                &r_cfg.errors()[0].kind,
                LayoutDefectKind::NonFiniteGeometry { subject } if subject == "config"
            ));
        }
    }
}
