//! Renderer-agnostic scene draw-list for 2D/3D primitives, HUD telemetry, and contract badge.

use crate::contracts::ContractStatus;
use crate::engine::SimEngine;
use crate::manifest::{BodyShape, SimKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Renderer-agnostic 2D/3D draw primitive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DrawPrimitive {
    /// Filled circle at `[x, y]` with `radius`.
    Circle {
        /// Identifier.
        id: String,
        /// Center `[x, y]` in world units.
        pos: [f64; 2],
        /// Circle radius.
        radius: f64,
        /// CSS hex fill color.
        color: String,
    },
    /// Filled axis-aligned rectangle centered at `[x, y]` with `[width, height]`.
    Rect {
        /// Identifier.
        id: String,
        /// Center `[x, y]` in world units.
        pos: [f64; 2],
        /// `[width, height]` in world units.
        size: [f64; 2],
        /// CSS hex fill color.
        color: String,
    },
    /// Polyline / trajectory trace in 2D or 3D (`[x, y, z]`).
    Polyline3D {
        /// Identifier.
        id: String,
        /// Ordered `[x, y, z]` vertices.
        points: Vec<[f64; 3]>,
        /// CSS hex stroke color.
        color: String,
    },
}

/// Overall contract badge for the Studio HUD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ContractBadge {
    /// Every evaluated contract passed.
    Ok,
    /// One or more contracts were falsified.
    Falsified,
}

/// Complete renderer-agnostic frame emitted by `build_scene_frame`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneFrame {
    /// Manifest identifier.
    pub id: String,
    /// Manifest title.
    pub title: String,
    /// Current step index.
    pub step: u64,
    /// Current simulation time in nanoseconds.
    pub t_ns: u64,
    /// World viewport bounds `[x_min, x_max, y_min, y_max]`.
    pub viewport: [f64; 4],
    /// Draw primitives for Canvas2D or WebGL2 consumption.
    pub primitives: Vec<DrawPrimitive>,
    /// Key-value HUD telemetry.
    pub hud: BTreeMap<String, f64>,
    /// Overall contract badge (`OK` or `FALSIFIED`).
    pub contract_badge: ContractBadge,
    /// Per-contract status details.
    pub contracts: Vec<ContractStatus>,
}

/// Build a renderer-agnostic `SceneFrame` from the current engine state.
#[must_use]
pub fn build_scene_frame(engine: &SimEngine) -> SceneFrame {
    let manifest = engine.manifest();
    let mut primitives = Vec::new();
    let mut hud = BTreeMap::new();

    let viewport = match manifest.kind {
        SimKind::Game => {
            for b in engine.bodies() {
                match b.shape {
                    BodyShape::Circle => primitives.push(DrawPrimitive::Circle {
                        id: b.id.clone(),
                        pos: b.pos,
                        radius: b.radius,
                        color: "#38bdf8".to_string(),
                    }),
                    BodyShape::Rect => primitives.push(DrawPrimitive::Rect {
                        id: b.id.clone(),
                        pos: b.pos,
                        size: b.size,
                        color: "#f8fafc".to_string(),
                    }),
                }
                hud.insert(format!("{}.speed", b.id), b.speed());
            }
            for (side, &score) in engine.scores() {
                hud.insert(format!("score.{side}"), score as f64);
            }
            manifest
                .arena
                .as_ref()
                .map_or([0.0, 1.0, 0.0, 1.0], |a| a.bounds)
        }
        SimKind::Simulation => {
            for (k, &v) in engine.state() {
                hud.insert(k.clone(), v);
            }
            let y = engine.state().get("y").copied().unwrap_or(0.0);
            let x = engine.time_secs();
            primitives.push(DrawPrimitive::Circle {
                id: manifest.id.clone(),
                pos: [x, y],
                radius: 0.02,
                color: "#fb923c".to_string(),
            });
            [0.0, x.max(10.0), 0.0, y.max(100.0)]
        }
    };

    let report = engine.last_contracts();
    let contract_badge = if report.all_ok() {
        ContractBadge::Ok
    } else {
        ContractBadge::Falsified
    };

    SceneFrame {
        id: manifest.id.clone(),
        title: manifest.title.clone(),
        step: engine.step_count(),
        t_ns: engine.time_ns(),
        viewport,
        primitives,
        hud,
        contract_badge,
        contracts: report.statuses.clone(),
    }
}
