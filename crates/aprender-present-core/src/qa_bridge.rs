//! Pure-Rust, browser-dep-free QA Bridge primitives (`APR-PROFILE-WASM-MVU-001`).
use crate::trace_monitor::TraceMonitorApp;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Exhaustive interactive/inspectable role for a [`HitNode`] (Tier 1 Poka-Yoke).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HitRole {
    Button,
    Slider,
    Tab,
    Canvas,
    Readout,
}
/// CSS-pixel bounding box (`x, y` top-left, positive `w, h`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CssRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}
impl CssRect {
    #[must_use]
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let f = [self.x, self.y, self.w, self.h]
            .iter()
            .all(|v| v.is_finite());
        f && self.w > 0.0 && self.h > 0.0
    }
    /// Half-open containment `[x, x + w) x [y, y + h)`.
    #[must_use]
    pub fn contains(&self, px: f32, py: f32) -> bool {
        let in_x = px >= self.x && px < self.x + self.w;
        let in_y = py >= self.y && py < self.y + self.h;
        self.is_valid() && px.is_finite() && py.is_finite() && in_x && in_y
    }
    /// Strict AABB overlap (touching edges do NOT overlap).
    #[must_use]
    pub fn overlaps(&self, o: &Self) -> bool {
        let ox = self.x < o.x + o.w && o.x < self.x + self.w;
        let oy = self.y < o.y + o.h && o.y < self.y + self.h;
        self.is_valid() && o.is_valid() && ox && oy
    }
}
/// Hit-testable UI node exported to `window.__QA_BRIDGE__` / Probar CDP gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HitNode {
    pub id: String,
    pub role: HitRole,
    pub rect: CssRect,
    pub z: i32,
    pub enabled: bool,
}
/// Top-most (`max z`, ties broken by last painted) enabled node containing `(x, y)`.
#[must_use]
pub fn hit_test(nodes: &[HitNode], x: f32, y: f32) -> Option<&HitNode> {
    let mut best: Option<&HitNode> = None;
    for n in nodes {
        if n.enabled && n.rect.contains(x, y) && best.is_none_or(|b| n.z >= b.z) {
            best = Some(n);
        }
    }
    best
}
/// Pairs `(a.id, b.id)` of enabled nodes sharing the same `z` whose rects strictly overlap.
#[must_use]
pub fn detect_same_z_overlaps(nodes: &[HitNode]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (i, a) in nodes.iter().enumerate() {
        for b in nodes[i + 1..].iter().filter(|_| a.enabled) {
            if b.enabled && a.z == b.z && a.rect.overlaps(&b.rect) {
                out.push((a.id.clone(), b.id.clone()));
            }
        }
    }
    out
}
/// Deterministic QA state snapshot (`-0.0 -> +0.0`, `non_finite_count`, BLAKE3 `state_hash`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateSnapshot {
    pub frame: u64,
    pub readouts: BTreeMap<String, f64>,
    pub non_finite_count: usize,
    pub state_hash: String,
}
impl StateSnapshot {
    #[must_use]
    pub fn new(frame: u64, raw_readouts: BTreeMap<String, f64>) -> Self {
        let (mut readouts, mut non_finite_count) = (BTreeMap::new(), 0usize);
        let mut h = blake3::Hasher::new();
        h.update(&frame.to_le_bytes());
        for (k, v) in raw_readouts {
            let clean = if !v.is_finite() {
                non_finite_count += 1;
                0.0
            } else if v == 0.0 {
                0.0
            } else {
                v
            };
            h.update(&(k.len() as u64).to_le_bytes());
            h.update(k.as_bytes());
            h.update(&clean.to_bits().to_le_bytes());
            readouts.insert(k, clean);
        }
        h.update(&(non_finite_count as u64).to_le_bytes());
        let state_hash = h.finalize().to_hex().to_string();
        Self {
            frame,
            readouts,
            non_finite_count,
            state_hash,
        }
    }
}
/// Host trait implemented by MVU apps to expose hit-test geometry and deterministic state snapshots.
pub trait QaAppHost {
    fn qa_hit_nodes(&self) -> Vec<HitNode>;
    fn qa_snapshot(&self, frame: u64) -> StateSnapshot;
}
fn mk_node(id: impl Into<String>, role: HitRole, rect: CssRect, z: i32) -> HitNode {
    HitNode {
        id: id.into(),
        role,
        rect,
        z,
        enabled: true,
    }
}
impl QaAppHost for TraceMonitorApp {
    fn qa_hit_nodes(&self) -> Vec<HitNode> {
        let mut nodes = vec![
            mk_node(
                "qa-pause",
                HitRole::Button,
                CssRect::new(12.0, 6.0, 80.0, 24.0),
                10,
            ),
            mk_node(
                "qa-reset",
                HitRole::Button,
                CssRect::new(100.0, 6.0, 80.0, 24.0),
                10,
            ),
        ];
        for (i, f) in self.frames().iter().enumerate() {
            let r = CssRect::new(12.0, 48.0 + (i as f32) * 16.0, 200.0, 14.0);
            let id = format!("qa-brick-{i}-{}", f.brick_name);
            nodes.push(mk_node(id, HitRole::Readout, r, 0));
        }
        nodes
    }
    fn qa_snapshot(&self, frame: u64) -> StateSnapshot {
        let mut r = BTreeMap::new();
        r.insert("frame_count".into(), self.frames().len() as f64);
        r.insert("paused".into(), f64::from(u8::from(self.paused())));
        if let Some(last) = self.frames().back() {
            r.insert("latest_ms".into(), f64::from(last.brick_ms));
            r.insert("latest_tok_s".into(), f64::from(last.tok_s));
        }
        StateSnapshot::new(frame, r)
    }
}
#[cfg(test)]
#[path = "qa_bridge_tests.rs"]
mod tests;
