//! Anti-clickjacking occlusion & visibility verification (`BR-007`).
//!
//! Before dispatching `Input.dispatchMouseEvent` at a target's box center, verifies
//! visibility, non-zero opacity/dimensions, viewport containment, and that
//! `DOM.getNodeForLocation(center) == expected_backend_node_id`.

use crate::BrowserError;
use aprender_cdp::BackendNodeId;
use serde::{Deserialize, Serialize};

/// Axis-aligned bounding box derived from `DOM.getBoxModel`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoxModel {
    /// Left X coordinate in CSS pixels.
    pub x: f64,
    /// Top Y coordinate in CSS pixels.
    pub y: f64,
    /// Width in CSS pixels.
    pub width: f64,
    /// Height in CSS pixels.
    pub height: f64,
}

impl BoxModel {
    /// Center point `(cx, cy)` of the box.
    #[must_use]
    pub fn center(&self) -> (f64, f64) {
        (self.x + self.width * 0.5, self.y + self.height * 0.5)
    }
}

/// Active viewport rectangle (CSS pixels).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Viewport {
    /// Viewport width in CSS pixels.
    pub width: f64,
    /// Viewport height in CSS pixels.
    pub height: f64,
}

/// Verify a click target is visible, non-zero, within the viewport, and unoccluded.
///
/// Returns `Ok((cx, cy))` click coordinates or `Err(BrowserError::Occluded(_))`.
pub fn verify_clickable_target(
    box_model: BoxModel,
    hit_node_id: Option<BackendNodeId>,
    expected_backend_node_id: BackendNodeId,
    viewport: Viewport,
    opacity: f64,
    visible: bool,
) -> Result<(f64, f64), BrowserError> {
    if !visible {
        return Err(BrowserError::Occluded(
            "target element is not visible".to_string(),
        ));
    }
    if !opacity.is_finite() || opacity <= 0.0 {
        return Err(BrowserError::Occluded(format!(
            "target opacity must be finite and > 0 (got {opacity})"
        )));
    }
    if !box_model.x.is_finite()
        || !box_model.y.is_finite()
        || !box_model.width.is_finite()
        || !box_model.height.is_finite()
        || box_model.width <= 0.0
        || box_model.height <= 0.0
    {
        return Err(BrowserError::Occluded(
            "target box has non-positive or non-finite dimensions".to_string(),
        ));
    }
    let (cx, cy) = box_model.center();
    if cx < 0.0 || cy < 0.0 || cx > viewport.width || cy > viewport.height {
        return Err(BrowserError::Occluded(format!(
            "target center ({cx:.1}, {cy:.1}) lies outside viewport ({:.1}x{:.1})",
            viewport.width, viewport.height
        )));
    }
    match hit_node_id {
        Some(actual) if actual == expected_backend_node_id => Ok((cx, cy)),
        Some(actual) => Err(BrowserError::Occluded(format!(
            "DOM.getNodeForLocation({cx:.1}, {cy:.1}) hit backendNodeId={} instead of expected {}",
            actual.0, expected_backend_node_id.0
        ))),
        None => Err(BrowserError::Occluded(format!(
            "DOM.getNodeForLocation({cx:.1}, {cy:.1}) returned no node for expected {}",
            expected_backend_node_id.0
        ))),
    }
}
