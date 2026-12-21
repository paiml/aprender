//! Pure-Rust, browser-dep-free QA Bridge primitives (`APR-PROFILE-WASM-MVU-001`).
use crate::trace_monitor::TraceMonitorApp;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HitRole {
    Button,
    Slider,
    Tab,
    Canvas,
    Readout,
}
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
        let f =
            self.x.is_finite() && self.y.is_finite() && self.w.is_finite() && self.h.is_finite();
        f && self.w > 0.0 && self.h > 0.0
    }
    #[must_use]
    pub fn contains(&self, px: f32, py: f32) -> bool {
        self.is_valid()
            && px >= self.x
            && px < self.x + self.w
            && py >= self.y
            && py < self.y + self.h
    }
    #[must_use]
    pub fn overlaps(&self, o: &Self) -> bool {
        let ox = self.x < o.x + o.w && o.x < self.x + self.w;
        let oy = self.y < o.y + o.h && o.y < self.y + self.h;
        self.is_valid() && o.is_valid() && ox && oy
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HitNode {
    pub id: String,
    pub role: HitRole,
    pub rect: CssRect,
    pub z: i32,
    pub enabled: bool,
}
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
pub fn detect_same_z_overlaps(nodes: &[HitNode]) -> Result<Vec<(String, String)>, String> {
    if let Some(bad) = nodes.iter().find(|n| n.enabled && !n.rect.is_valid()) {
        return Err(format!("invalid rect on enabled node {}", bad.id));
    }
    let mut out = Vec::new();
    for (i, a) in nodes.iter().enumerate() {
        for b in nodes[i + 1..].iter().filter(|_| a.enabled) {
            if b.enabled && a.z == b.z && a.rect.overlaps(&b.rect) {
                out.push((a.id.clone(), b.id.clone()));
            }
        }
    }
    Ok(out)
}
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
            let clean = if v.is_finite() {
                v + 0.0
            } else {
                non_finite_count += 1;
                0.0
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
pub trait QaAppHost {
    fn qa_hit_nodes(&self) -> Vec<HitNode>;
    fn qa_snapshot(&self, frame: u64) -> StateSnapshot;
}
pub fn export_qa_report_json(
    host: &impl QaAppHost,
    frame: u64,
    p: (f32, f32),
) -> Result<(String, String), String> {
    let (nodes, snap, (px, py)) = (host.qa_hit_nodes(), host.qa_snapshot(frame), p);
    if !px.is_finite() || !py.is_finite() {
        return Err("non-finite probe".into());
    }
    let overlaps = detect_same_z_overlaps(&nodes)?;
    let first = hit_test(&nodes, px, py).map(|n| n.id.as_str());
    let sj = serde_json::to_string(&snap).map_err(|e| e.to_string())?;
    let nj = serde_json::to_string(&nodes).map_err(|e| e.to_string())?;
    let oj = serde_json::to_string(&overlaps).map_err(|e| e.to_string())?;
    let fj = serde_json::to_string(&first).map_err(|e| e.to_string())?;
    let json = format!(
        r#"{{"snapshot":{sj},"hit_nodes":{nj},"same_z_overlaps":{oj},"first_hit_id":{fj},"probe":[{px:?},{py:?}]}}"#
    );
    let (sh, nl, ol) = (&snap.state_hash, nodes.len(), overlaps.len());
    Ok((json, format!("qa_hash={sh} nodes={nl} overlaps={ol}")))
}
impl QaAppHost for TraceMonitorApp {
    fn qa_hit_nodes(&self) -> Vec<HitNode> {
        let mk = |id: String, role, rect, z| HitNode {
            id,
            role,
            rect,
            z,
            enabled: true,
        };
        let (b, r) = (HitRole::Button, CssRect::new);
        let mut nodes = vec![
            mk("qa-pause".into(), b, r(12.0, 6.0, 80.0, 24.0), 10),
            mk("qa-reset".into(), b, r(100.0, 6.0, 80.0, 24.0), 10),
        ];
        for (i, f) in self.frames().iter().enumerate() {
            let id = format!("qa-brick-{i}-{}", f.brick_name);
            let rect = r(12.0, 48.0 + (i as f32) * 16.0, 200.0, 14.0);
            nodes.push(mk(id, HitRole::Readout, rect, 0));
        }
        nodes
    }
    fn qa_snapshot(&self, frame: u64) -> StateSnapshot {
        let mut r = BTreeMap::from([
            ("frame_count".into(), self.frames().len() as f64),
            ("paused".into(), f64::from(u8::from(self.paused()))),
        ]);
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
