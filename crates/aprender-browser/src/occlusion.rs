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

/// Minimum computed CSS opacity required to consider a target visibly clickable
/// (blocks near-zero invisible clickjacking overlays such as `opacity: 0.001`).
pub const MIN_CLICKABLE_OPACITY: f64 = 0.05;

fn validate_visibility_and_opacity(visible: bool, opacity: f64) -> Result<(), BrowserError> {
    if !visible {
        return Err(BrowserError::Occluded(
            "target element is not visible".to_string(),
        ));
    }
    if !opacity.is_finite() || !(MIN_CLICKABLE_OPACITY..=1.0).contains(&opacity) {
        return Err(BrowserError::Occluded(format!(
            "target opacity must be finite and in [{MIN_CLICKABLE_OPACITY}, 1.0] (got {opacity})"
        )));
    }
    Ok(())
}

fn validate_geometry(box_model: BoxModel, viewport: Viewport) -> Result<(f64, f64), BrowserError> {
    let vp_ok = viewport.width.is_finite()
        && viewport.height.is_finite()
        && viewport.width > 0.0
        && viewport.height > 0.0;
    if !vp_ok {
        return Err(BrowserError::Occluded(format!(
            "viewport dimensions must be finite and > 0 (got {}x{})",
            viewport.width, viewport.height
        )));
    }
    let box_ok = box_model.x.is_finite()
        && box_model.y.is_finite()
        && box_model.width.is_finite()
        && box_model.height.is_finite()
        && box_model.width > 0.0
        && box_model.height > 0.0;
    if !box_ok {
        return Err(BrowserError::Occluded(
            "target box has non-positive or non-finite dimensions".to_string(),
        ));
    }
    let (cx, cy) = box_model.center();
    let in_bounds = cx.is_finite()
        && cy.is_finite()
        && (0.0..=viewport.width).contains(&cx)
        && (0.0..=viewport.height).contains(&cy);
    if !in_bounds {
        return Err(BrowserError::Occluded(format!(
            "target center ({cx:.1}, {cy:.1}) lies outside viewport ({:.1}x{:.1})",
            viewport.width, viewport.height
        )));
    }
    Ok((cx, cy))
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
    validate_visibility_and_opacity(visible, opacity)?;
    let (cx, cy) = validate_geometry(box_model, viewport)?;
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
