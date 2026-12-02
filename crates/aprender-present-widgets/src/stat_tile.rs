//! Stat tile widget: a labelled headline number with an optional change.

use presentar_core::{
    widget::{AccessibleRole, LayoutResult},
    Brick, BrickAssertion, BrickBudget, BrickVerification, Canvas, Color, Constraints, Event,
    Point, Rect, Size, TextStyle, TypeId, Widget,
};
use serde::{Deserialize, Serialize};
use std::any::Any;

/// Text shown in place of a value that is not finite.
const ABSENT_TEXT: &str = "n/a";

/// Preferred tile size in pixels.
const PREFERRED_WIDTH: f32 = 120.0;
const PREFERRED_HEIGHT: f32 = 64.0;

/// Inner padding in pixels.
const PADDING: f32 = 8.0;

/// Largest decimal precision a tile will format with. Beyond this, extra
/// digits are noise for an `f64` and an absurd request must not cost memory.
pub const MAX_PRECISION: usize = 15;

/// Deserialize `precision` through the same clamp the builder applies, so a
/// serialized tile cannot carry a precision the builder would refuse.
fn deserialize_precision<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let places = usize::deserialize(deserializer)?;
    Ok(places.min(MAX_PRECISION))
}

/// Stat tile: a label, a headline value and an optional change.
///
/// A value or delta that is not finite is stored as absent and shown as
/// `n/a` (value) or not shown (delta). Nothing panics on bad input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatTile {
    /// Label drawn above the value
    label: String,
    /// Headline value; `None` when the input was not finite
    value: Option<f64>,
    /// Decimal places for the value and delta
    #[serde(deserialize_with = "deserialize_precision")]
    precision: usize,
    /// Change since the previous value; `None` when absent
    delta: Option<f64>,
    /// Background fill
    background: Color,
    /// Text colour
    text_color: Color,
    /// Accessible name
    accessible_name_value: Option<String>,
    /// Test ID
    test_id_value: Option<String>,
    /// Current layout bounds
    #[serde(skip)]
    bounds: Rect,
}

impl StatTile {
    /// Create a tile with a label and a headline value.
    #[must_use]
    pub fn new(label: impl Into<String>, value: f64) -> Self {
        Self {
            label: label.into(),
            value: finite(value),
            precision: 2,
            delta: None,
            background: Color::new(0.97, 0.97, 0.97, 1.0),
            text_color: Color::BLACK,
            accessible_name_value: None,
            test_id_value: None,
            bounds: Rect::default(),
        }
    }

    /// Set the number of decimal places, clamped to [`MAX_PRECISION`].
    #[must_use]
    pub const fn precision(mut self, places: usize) -> Self {
        self.precision = if places > MAX_PRECISION {
            MAX_PRECISION
        } else {
            places
        };
        self
    }

    /// The number of decimal places in use.
    #[must_use]
    pub const fn get_precision(&self) -> usize {
        self.precision
    }

    /// Set the change since the previous value (non-finite clears it).
    #[must_use]
    pub fn delta(mut self, change: f64) -> Self {
        self.delta = finite(change);
        self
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

    /// The label.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The headline value, or `None` when it was not finite.
    #[must_use]
    pub const fn get_value(&self) -> Option<f64> {
        self.value
    }

    /// The change, or `None` when absent.
    #[must_use]
    pub const fn get_delta(&self) -> Option<f64> {
        self.delta
    }

    /// The value as shown: fixed precision, or `n/a`.
    #[must_use]
    pub fn value_text(&self) -> String {
        self.value.map_or_else(
            || ABSENT_TEXT.to_string(),
            |v| format!("{v:.prec$}", prec = self.precision),
        )
    }

    /// The change as shown with an explicit sign, or `None` when absent.
    #[must_use]
    pub fn delta_text(&self) -> Option<String> {
        self.delta
            .map(|d| format!("{d:+.prec$}", prec = self.precision))
    }
}

/// `Some(v)` when `v` is finite, otherwise `None`.
fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

impl Widget for StatTile {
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
        canvas.fill_rect(b, self.background);

        let label_style = TextStyle {
            size: 12.0,
            color: self.text_color,
            ..TextStyle::default()
        };
        canvas.draw_text(
            &self.label,
            Point::new(b.x + PADDING, b.y + PADDING),
            &label_style,
        );

        let value_style = TextStyle {
            size: 24.0,
            color: self.text_color,
            ..TextStyle::default()
        };
        canvas.draw_text(
            &self.value_text(),
            Point::new(b.x + PADDING, b.y + PADDING + 16.0),
            &value_style,
        );

        if let Some(delta) = self.delta_text() {
            canvas.draw_text(
                &delta,
                Point::new(b.x + PADDING, b.y + PADDING + 44.0),
                &label_style,
            );
        }
    }

    fn event(&mut self, _event: &Event) -> Option<Box<dyn Any + Send>> {
        // Stat tiles do not handle events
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
impl Brick for StatTile {
    fn brick_name(&self) -> &'static str {
        "StatTile"
    }

    fn assertions(&self) -> &[BrickAssertion] {
        &[BrickAssertion::MaxLatencyMs(16)]
    }

    fn budget(&self) -> BrickBudget {
        BrickBudget::uniform(16)
    }

    fn verify(&self) -> BrickVerification {
        crate::histogram::verify_measured(self.assertions(), || {
            let _ = self.to_html();
            let _ = self.to_css();
        })
    }

    fn to_html(&self) -> String {
        r#"<div class="brick-stattile"></div>"#.to_string()
    }

    fn to_css(&self) -> String {
        ".brick-stattile { display: block; }".to_string()
    }

    fn test_id(&self) -> Option<&str> {
        self.test_id_value.as_deref()
    }
}

#[cfg(test)]
#[path = "stat_tile_tests.rs"]
mod tests;
