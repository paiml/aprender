//! Histogram widget: binned counts on a linear or log scale, with a brush.
//!
//! The brush is a data range (a value interval). It maps to pixels and back
//! through the histogram's laid-out bounds, so a pointer position selects a
//! value range and a value range draws a band at its pixels.

use presentar_core::{
    widget::{AccessibleRole, LayoutResult},
    Brick, BrickAssertion, BrickBudget, BrickVerification, Canvas, Color, Constraints, Event, Rect,
    Size, TypeId, Widget,
};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::fmt;
use std::time::Duration;

/// Preferred size in pixels.
const PREFERRED_WIDTH: f32 = 200.0;
const PREFERRED_HEIGHT: f32 = 100.0;

/// How values map onto bins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Scale {
    /// Equal-width bins in value space.
    #[default]
    Linear,
    /// Equal-width bins in log10 space; values must be positive.
    Log,
}

impl Scale {
    /// Coordinate of a value in this scale's linear space, or `None` when the
    /// value is not finite or, on a log scale, not positive.
    fn coordinate(self, value: f64) -> Option<f64> {
        if !value.is_finite() {
            return None;
        }
        match self {
            Self::Linear => Some(value),
            Self::Log => (value > 0.0).then(|| value.log10()),
        }
    }

    /// Inverse of [`Scale::coordinate`].
    fn value_at(self, coordinate: f64) -> f64 {
        match self {
            Self::Linear => coordinate,
            Self::Log => 10f64.powf(coordinate),
        }
    }

    /// Map a value to its fraction of `domain`, where `0.0` is the low end
    /// and `1.0` the high end. Not clamped. `None` for a non-finite value, a
    /// non-positive value on a log scale, or an invalid domain.
    #[must_use]
    pub fn to_fraction(self, value: f64, domain: (f64, f64)) -> Option<f64> {
        if !valid_domain(self, domain) {
            return None;
        }
        let x = self.coordinate(value)?;
        let lo = self.coordinate(domain.0)?;
        let hi = self.coordinate(domain.1)?;
        Some(fraction_between(x, lo, hi))
    }

    /// Map a fraction of `domain` back to a value. For `t` in `0.0..=1.0` the
    /// value is clamped into `domain`, so a round-trip that overflows (on a
    /// log scale `log10(f64::MAX)` rounds up and `10^x` becomes infinite)
    /// still lands on the domain end. Outside that range, `None` for a
    /// result that is not finite. `None` also for a non-finite fraction or
    /// an invalid domain.
    #[must_use]
    pub fn from_fraction(self, t: f64, domain: (f64, f64)) -> Option<f64> {
        if !valid_domain(self, domain) || !t.is_finite() {
            return None;
        }
        let lo = self.coordinate(domain.0)?;
        let hi = self.coordinate(domain.1)?;
        let value = self.value_at(point_between(t, lo, hi));
        let value = if (0.0..=1.0).contains(&t) {
            value.clamp(domain.0, domain.1)
        } else {
            value
        };
        value.is_finite().then_some(value)
    }
}

/// A domain is valid when both ends are finite, the high end is above the
/// low end, and a log domain starts above zero. The span itself may exceed
/// `f64::MAX`; the fraction maths handles that. The two ends must also stay
/// distinct after the scale maps them: on a log scale `1e100` and
/// `1e100 + 1e86` differ, but their `log10` values are equal.
fn valid_domain(scale: Scale, domain: (f64, f64)) -> bool {
    let (lo, hi) = domain;
    lo.is_finite()
        && hi.is_finite()
        && hi > lo
        && (scale != Scale::Log || lo > 0.0)
        && matches!((scale.coordinate(lo), scale.coordinate(hi)), (Some(a), Some(b)) if b > a)
}

/// Check brick assertions against a measured render. `render` runs once and
/// is timed; `MaxLatencyMs(n)` passes only when the render took at most `n` ms.
/// Any other assertion has no measurement here, so it is reported as failed.
pub(crate) fn verify_measured(
    assertions: &[BrickAssertion],
    render: impl FnOnce(),
) -> BrickVerification {
    let start = std::time::Instant::now();
    render();
    let elapsed = start.elapsed();
    let mut passed = Vec::new();
    let mut failed = Vec::new();
    for assertion in assertions {
        match assertion {
            BrickAssertion::MaxLatencyMs(ms)
                if elapsed <= Duration::from_millis(u64::from(*ms)) =>
            {
                passed.push(assertion.clone());
            }
            BrickAssertion::MaxLatencyMs(ms) => failed.push((
                assertion.clone(),
                format!(
                    "render took {:.3} ms, over the {ms} ms budget",
                    elapsed.as_secs_f64() * 1000.0
                ),
            )),
            _ => failed.push((assertion.clone(), "no measurement here".into())),
        }
    }
    BrickVerification {
        passed,
        failed,
        verification_time: elapsed,
    }
}

/// Fraction of `x` between `lo` and `hi`. When `hi - lo` overflows, the
/// operands are halved first so the result stays finite.
fn fraction_between(x: f64, lo: f64, hi: f64) -> f64 {
    let diff = x - lo;
    let width = hi - lo;
    if diff.is_finite() && width.is_finite() {
        diff / width
    } else {
        (x * 0.5 - lo * 0.5) / (hi * 0.5 - lo * 0.5)
    }
}

/// Point at fraction `t` between `lo` and `hi`. When `hi - lo` overflows, it
/// interpolates with weights instead, which cannot overflow for `t` in 0..=1.
fn point_between(t: f64, lo: f64, hi: f64) -> f64 {
    let width = hi - lo;
    if width.is_finite() {
        lo + t * width
    } else {
        lo * (1.0 - t) + hi * t
    }
}

/// Errors from building a histogram or setting its brush.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistogramError {
    /// The bin count was zero.
    ZeroBins,
    /// A data value was NaN or infinite.
    NonFiniteValue {
        /// Position of the value in the input slice
        index: usize,
    },
    /// A data value was not positive on a log scale.
    NonPositiveValue {
        /// Position of the value in the input slice
        index: usize,
    },
    /// A brush bound was NaN or infinite.
    NonFiniteBrush,
    /// A brush bound was not positive on a log scale.
    NonPositiveBrush,
}

impl fmt::Display for HistogramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroBins => write!(f, "histogram needs at least one bin"),
            Self::NonFiniteValue { index } => write!(f, "value at index {index} is not finite"),
            Self::NonPositiveValue { index } => {
                write!(f, "value at index {index} is not positive on a log scale")
            }
            Self::NonFiniteBrush => write!(f, "brush bounds must be finite"),
            Self::NonPositiveBrush => write!(f, "brush bounds must be positive on a log scale"),
        }
    }
}

impl std::error::Error for HistogramError {}

/// A brush: a closed data range `[lo, hi]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Brush {
    lo: f64,
    hi: f64,
}

impl Brush {
    /// Build a brush from two values, in either order. `None` if either is
    /// not finite.
    #[must_use]
    pub fn new(a: f64, b: f64) -> Option<Self> {
        (a.is_finite() && b.is_finite()).then(|| Self {
            lo: a.min(b),
            hi: a.max(b),
        })
    }

    /// Low end of the range.
    #[must_use]
    pub const fn lo(&self) -> f64 {
        self.lo
    }

    /// High end of the range.
    #[must_use]
    pub const fn hi(&self) -> f64 {
        self.hi
    }

    /// Whether `value` lies in the range, both ends included.
    #[must_use]
    pub fn contains(&self, value: f64) -> bool {
        value >= self.lo && value <= self.hi
    }
}

/// Histogram of binned counts with an optional brush.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Histogram {
    /// Count per bin, low to high
    counts: Vec<u64>,
    /// Value range covered by the bins; `None` when there was no data
    domain: Option<(f64, f64)>,
    /// Bin scale
    scale: Scale,
    /// Selected data range
    brush: Option<Brush>,
    /// Bar fill
    fill_color: Color,
    /// Brush band fill
    brush_color: Color,
    /// Accessible name
    accessible_name_value: Option<String>,
    /// Test ID
    test_id_value: Option<String>,
    /// Current layout bounds
    #[serde(skip)]
    bounds: Rect,
}

impl Histogram {
    /// Bin `values` into `bins` equal-width bins on `scale`.
    ///
    /// Empty input gives all-zero counts and no domain. Input where every
    /// value is equal puts all of them in the bin that holds that value (found
    /// from its fraction of the domain), over a finite, valid domain padded by
    /// half a unit (linear, more at huge magnitudes) or half a decade (log).
    ///
    /// # Errors
    /// `ZeroBins` if `bins` is zero, `NonFiniteValue` for a NaN or infinite
    /// value, `NonPositiveValue` for a value `<= 0` on a log scale. The index
    /// is the first offending value.
    pub fn from_values(values: &[f64], bins: usize, scale: Scale) -> Result<Self, HistogramError> {
        if bins == 0 {
            return Err(HistogramError::ZeroBins);
        }
        let mut histogram = Self {
            counts: vec![0; bins],
            domain: None,
            scale,
            brush: None,
            fill_color: Color::new(0.13, 0.59, 0.95, 1.0),
            brush_color: Color::new(1.0, 0.76, 0.03, 0.35),
            accessible_name_value: None,
            test_id_value: None,
            bounds: Rect::default(),
        };
        let Some((lo, hi)) = data_extent(values, scale)? else {
            return Ok(histogram);
        };
        if lo == hi || !valid_domain(scale, (lo, hi)) {
            histogram.domain = Some(padded(lo, scale));
            if let Some(index) = histogram.bin_holding(lo) {
                histogram.counts[index] = values.len() as u64;
            }
            return Ok(histogram);
        }
        let domain = (lo, hi);
        histogram.domain = Some(domain);
        for &value in values {
            if let Some(t) = scale.to_fraction(value, domain) {
                let index = ((t * bins as f64).floor() as usize).min(bins - 1);
                histogram.counts[index] += 1;
            }
        }
        Ok(histogram)
    }

    /// Set the brush to the data range between `a` and `b` (either order).
    ///
    /// # Errors
    /// `NonFiniteBrush` if either bound is NaN or infinite; `NonPositiveBrush`
    /// if the scale is log and the low bound is `<= 0`.
    pub fn set_brush(&mut self, a: f64, b: f64) -> Result<(), HistogramError> {
        let brush = Brush::new(a, b).ok_or(HistogramError::NonFiniteBrush)?;
        if self.scale == Scale::Log && brush.lo() <= 0.0 {
            return Err(HistogramError::NonPositiveBrush);
        }
        self.brush = Some(brush);
        Ok(())
    }

    /// Remove the brush.
    pub const fn clear_brush(&mut self) {
        self.brush = None;
    }

    /// The current brush, if any.
    #[must_use]
    pub const fn brush(&self) -> Option<Brush> {
        self.brush
    }

    /// Set the brush from two pixel positions, using the laid-out bounds.
    /// Returns the brush, or `None` (leaving the brush unchanged) when either
    /// position cannot be mapped to a value.
    pub fn brush_from_pixels(&mut self, x0: f32, x1: f32) -> Option<Brush> {
        let a = self.pixel_to_value(x0)?;
        let b = self.pixel_to_value(x1)?;
        let brush = Brush::new(a, b)?;
        self.brush = Some(brush);
        Some(brush)
    }

    /// Pixel x of a value, clamped to the plot's span. `None` when there is no
    /// domain, no width, or the value cannot be placed on the scale.
    #[must_use]
    pub fn value_to_pixel(&self, value: f64) -> Option<f32> {
        let domain = self.domain?;
        let width = self.bounds.width;
        if !width.is_finite() || width <= 0.0 || !self.bounds.x.is_finite() {
            return None;
        }
        let t = self.scale.to_fraction(value, domain)?.clamp(0.0, 1.0);
        Some(self.bounds.x + t as f32 * width)
    }

    /// Value at a pixel x, clamped to the plot's span. `None` when there is no
    /// domain, no width, or `x` is not finite.
    #[must_use]
    pub fn pixel_to_value(&self, x: f32) -> Option<f64> {
        let domain = self.domain?;
        let width = self.bounds.width;
        if !x.is_finite() || !width.is_finite() || width <= 0.0 || !self.bounds.x.is_finite() {
            return None;
        }
        let t = (f64::from(x) - f64::from(self.bounds.x)) / f64::from(width);
        self.scale.from_fraction(t.clamp(0.0, 1.0), domain)
    }

    /// Count per bin, low to high.
    #[must_use]
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    /// Number of bins.
    #[must_use]
    pub fn bin_count(&self) -> usize {
        self.counts.len()
    }

    /// Total count over all bins, saturating at `u64::MAX`.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.counts
            .iter()
            .fold(0u64, |acc, &c| acc.saturating_add(c))
    }

    /// Value range covered by the bins, or `None` when there was no data.
    #[must_use]
    pub const fn domain(&self) -> Option<(f64, f64)> {
        self.domain
    }

    /// The bin scale.
    #[must_use]
    pub const fn scale(&self) -> Scale {
        self.scale
    }

    /// Value range of one bin, or `None` for an out-of-range index or no data.
    #[must_use]
    pub fn bin_range(&self, index: usize) -> Option<(f64, f64)> {
        let domain = self.domain?;
        let count = self.counts.len();
        if index >= count {
            return None;
        }
        // The outer ends are the domain itself, so a value at either end is
        // contained exactly; interior edges are shared by neighbouring bins.
        let lo = if index == 0 {
            domain.0
        } else {
            self.scale
                .from_fraction(index as f64 / count as f64, domain)?
        };
        let hi = if index + 1 == count {
            domain.1
        } else {
            self.scale
                .from_fraction((index + 1) as f64 / count as f64, domain)?
        };
        Some((lo, hi))
    }

    /// The bin whose range holds `value`, found from the value's fraction of
    /// the domain. Edges are rounded, so the fraction can land one bin off;
    /// the index is then corrected until the bin's range holds the value.
    fn bin_holding(&self, value: f64) -> Option<usize> {
        let domain = self.domain?;
        let count = self.counts.len();
        let t = self.scale.to_fraction(value, domain)?;
        let mut index = ((t * count as f64).floor() as usize).min(count - 1);
        while index + 1 < count && self.bin_range(index)?.1 < value {
            index += 1;
        }
        while index > 0 && self.bin_range(index)?.0 > value {
            index -= 1;
        }
        Some(index)
    }

    /// Set the accessible name.
    #[must_use]
    pub fn accessible_name(mut self, name: impl Into<String>) -> Self {
        self.accessible_name_value = Some(name.into());
        self
    }

    /// Set the test ID.
    #[must_use]
    pub fn test_id(mut self, id: impl Into<String>) -> Self {
        self.test_id_value = Some(id.into());
        self
    }
}

/// Smallest and largest value, or `None` for empty input. Rejects the first
/// value that is not finite, or not positive on a log scale.
fn data_extent(values: &[f64], scale: Scale) -> Result<Option<(f64, f64)>, HistogramError> {
    let mut extent: Option<(f64, f64)> = None;
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(HistogramError::NonFiniteValue { index });
        }
        if scale.coordinate(value).is_none() {
            return Err(HistogramError::NonPositiveValue { index });
        }
        extent = Some(match extent {
            None => (value, value),
            Some((lo, hi)) => (lo.min(value), hi.max(value)),
        });
    }
    Ok(extent)
}

/// Domain around a single value, always finite and strictly increasing.
///
/// Linear: half a unit each side, or four ulps of the value where half a unit
/// is below that (large magnitudes). Log: half a decade each side. Ends are
/// clamped to the finite range, so `f64::MAX` stays representable.
fn padded(value: f64, scale: Scale) -> (f64, f64) {
    match scale {
        Scale::Linear => {
            let pad = (value.abs() * 4.0 * f64::EPSILON).max(0.5);
            ((value - pad).max(f64::MIN), (value + pad).min(f64::MAX))
        }
        Scale::Log => {
            let half_decade = 10f64.sqrt();
            let lo = value / half_decade;
            // A subnormal value can underflow the low end to zero, which a
            // log domain forbids; the value itself is then the low end.
            let lo = if lo > 0.0 { lo } else { value };
            (lo, (value * half_decade).min(f64::MAX))
        }
    }
}

impl Widget for Histogram {
    fn type_id(&self) -> TypeId {
        TypeId::of::<Self>()
    }

    fn measure(&self, constraints: Constraints) -> Size {
        constraints.constrain(Size::new(PREFERRED_WIDTH, PREFERRED_HEIGHT))
    }

    fn layout(&mut self, bounds: Rect) -> LayoutResult {
        self.bounds = bounds;
        LayoutResult {
            size: bounds.size(),
        }
    }

    fn paint(&self, canvas: &mut dyn Canvas) {
        let b = self.bounds;
        let max = self.counts.iter().copied().max().unwrap_or(0);
        if max > 0 {
            let bar_width = b.width / self.counts.len() as f32;
            for (index, &count) in self.counts.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let height = b.height * (count as f32 / max as f32);
                let x = b.x + index as f32 * bar_width;
                let bar = Rect::new(x, b.y + b.height - height, bar_width, height);
                canvas.fill_rect(bar, self.fill_color);
            }
        }
        if let Some(brush) = self.brush {
            if let (Some(left), Some(right)) = (
                self.value_to_pixel(brush.lo()),
                self.value_to_pixel(brush.hi()),
            ) {
                canvas.fill_rect(
                    Rect::new(left, b.y, right - left, b.height),
                    self.brush_color,
                );
            }
        }
    }

    fn event(&mut self, _event: &Event) -> Option<Box<dyn Any + Send>> {
        // Brush gestures are driven by the caller through brush_from_pixels
        None
    }

    fn children(&self) -> &[Box<dyn Widget>] {
        &[]
    }

    fn children_mut(&mut self) -> &mut [Box<dyn Widget>] {
        &mut []
    }

    fn is_interactive(&self) -> bool {
        false
    }

    fn is_focusable(&self) -> bool {
        false
    }

    fn accessible_name(&self) -> Option<&str> {
        self.accessible_name_value.as_deref()
    }

    fn accessible_role(&self) -> AccessibleRole {
        AccessibleRole::Generic
    }

    fn test_id(&self) -> Option<&str> {
        self.test_id_value.as_deref()
    }
}

// PROBAR-SPEC-009: Brick Architecture
impl Brick for Histogram {
    fn brick_name(&self) -> &'static str {
        "Histogram"
    }

    fn assertions(&self) -> &[BrickAssertion] {
        &[BrickAssertion::MaxLatencyMs(16)]
    }

    fn budget(&self) -> BrickBudget {
        BrickBudget::uniform(16)
    }

    fn verify(&self) -> BrickVerification {
        verify_measured(self.assertions(), || {
            let _ = self.to_html();
            let _ = self.to_css();
        })
    }

    fn to_html(&self) -> String {
        r#"<div class="brick-histogram"></div>"#.to_string()
    }

    fn to_css(&self) -> String {
        ".brick-histogram { display: block; }".to_string()
    }

    fn test_id(&self) -> Option<&str> {
        self.test_id_value.as_deref()
    }
}

#[cfg(test)]
#[path = "histogram_tests.rs"]
mod tests;
