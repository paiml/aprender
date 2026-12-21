//! Screen-space 3D HUD label projection with deterministic AABB collision avoidance.

use alloc::vec::Vec;

use crate::camera::Camera3D;
use crate::raycast::Node3d;

/// Screen-space HUD label placement projected from a [`Node3d`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudLabel {
    pub idx: usize,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub depth: f32,
}

impl HudLabel {
    #[inline]
    fn overlaps(&self, other: &Self) -> bool {
        self.x < other.x + other.width
            && self.x + self.width > other.x
            && self.y < other.y + other.height
            && self.y + self.height > other.y
    }
}

fn project_candidate(
    camera: &Camera3D,
    idx: usize,
    node: &Node3d,
    width: f32,
    height: f32,
) -> Option<HudLabel> {
    let trimmed = node.label.trim();
    if trimmed.is_empty() {
        return None;
    }
    let [sx, sy, depth] = camera.project(node.pos, width, height)?;
    let label_w = (trimmed.chars().count().min(32) as f32) * 7.0 + 8.0;
    let label_h = 16.0;
    let x = sx - label_w * 0.5;
    let y = sy - label_h * 0.5;
    let in_bounds = x + label_w >= 0.0 && x <= width && y + label_h >= 0.0 && y <= height;
    in_bounds.then_some(HudLabel {
        idx,
        x,
        y,
        width: label_w,
        height: label_h,
        depth,
    })
}

/// Project 3D node labels into screen space, sorting front-to-back and rejecting overlaps.
///
/// Non-finite or non-positive viewport dimensions, `max_labels == 0`, empty/whitespace
/// labels, behind-camera nodes, and out-of-viewport labels are skipped deterministically.
#[must_use]
pub fn project_hud_labels(
    camera: &Camera3D,
    nodes: &[Node3d],
    width: f32,
    height: f32,
    max_labels: usize,
) -> Vec<HudLabel> {
    let valid_viewport = width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0;
    if max_labels == 0 || !valid_viewport {
        return Vec::new();
    }
    let mut candidates: Vec<HudLabel> = nodes
        .iter()
        .enumerate()
        .filter_map(|(idx, node)| project_candidate(camera, idx, node, width, height))
        .collect();
    candidates.sort_by(|a, b| a.depth.total_cmp(&b.depth).then_with(|| a.idx.cmp(&b.idx)));

    let mut accepted: Vec<HudLabel> = Vec::with_capacity(max_labels.min(candidates.len()));
    for cand in candidates {
        if accepted.len() < max_labels && !accepted.iter().any(|p| p.overlaps(&cand)) {
            accepted.push(cand);
        }
    }
    accepted
}
