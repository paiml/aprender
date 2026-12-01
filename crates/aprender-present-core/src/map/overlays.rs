//! Named map overlays (MAP-6): point and line geometry with a per-overlay visibility switch.
//!
//! Overlays keep insertion order. `draw_list` flattens the visible overlays into draw
//! primitives in that order, so toggling one overlay removes exactly its entries and leaves
//! the rest of the list untouched.

use super::{check_point, MapError};

/// Geometry of one overlay.
#[derive(Debug, Clone, PartialEq)]
pub enum Geometry {
    /// Independent points, each drawn as one marker.
    Points(Vec<(f64, f64)>),
    /// One polyline through at least two points.
    Line(Vec<(f64, f64)>),
}

/// One primitive in the draw list.
#[derive(Debug, Clone, PartialEq)]
pub enum Draw {
    /// A single marker of the named overlay.
    Point {
        /// Name of the owning overlay.
        overlay: String,
        /// Marker position.
        at: (f64, f64),
    },
    /// A polyline of the named overlay.
    Line {
        /// Name of the owning overlay.
        overlay: String,
        /// Vertices of the polyline.
        path: Vec<(f64, f64)>,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct Entry {
    name: String,
    geometry: Geometry,
    visible: bool,
}

/// Insertion-ordered set of named overlays with per-overlay visibility.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OverlaySet {
    entries: Vec<Entry>,
}

impl OverlaySet {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a visible overlay. Refuses an empty or duplicate name, a non-finite or out-of-range
    /// coordinate, and a line with fewer than two points. A refused add leaves the set unchanged.
    pub fn add(&mut self, name: &str, geometry: Geometry) -> Result<(), MapError> {
        if name.is_empty() {
            return Err(MapError::Malformed("overlay name"));
        }
        if self.entries.iter().any(|e| e.name == name) {
            return Err(MapError::Malformed("overlay name (duplicate)"));
        }
        match &geometry {
            Geometry::Points(points) => check_all(points)?,
            Geometry::Line(points) => {
                if points.len() < 2 {
                    return Err(MapError::OutOfRange("overlay line point count"));
                }
                check_all(points)?;
            }
        }
        self.entries.push(Entry {
            name: name.to_string(),
            geometry,
            visible: true,
        });
        Ok(())
    }

    /// Flips the visibility of the named overlay and returns the new value. Refuses an unknown
    /// name.
    pub fn toggle(&mut self, name: &str) -> Result<bool, MapError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.name == name)
            .ok_or(MapError::Malformed("overlay name (unknown)"))?;
        entry.visible = !entry.visible;
        Ok(entry.visible)
    }

    /// Visibility of the named overlay, or `None` when it is unknown.
    pub fn is_visible(&self, name: &str) -> Option<bool> {
        self.entries
            .iter()
            .find(|e| e.name == name)
            .map(|e| e.visible)
    }

    /// Draw primitives of the visible overlays, in insertion order.
    pub fn draw_list(&self) -> Vec<Draw> {
        let mut out = Vec::new();
        for entry in self.entries.iter().filter(|e| e.visible) {
            match &entry.geometry {
                Geometry::Points(points) => out.extend(points.iter().map(|&at| Draw::Point {
                    overlay: entry.name.clone(),
                    at,
                })),
                Geometry::Line(path) => out.push(Draw::Line {
                    overlay: entry.name.clone(),
                    path: path.clone(),
                }),
            }
        }
        out
    }
}

/// Fails unless every point is finite and within the map coordinate range.
fn check_all(points: &[(f64, f64)]) -> Result<(), MapError> {
    points
        .iter()
        .try_for_each(|&p| check_point(p, "overlay point"))
}

#[cfg(test)]
#[path = "overlays_tests.rs"]
mod tests;
