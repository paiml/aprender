//! Adapter boundary between `simular_yaml` (PR 1) and the Maya WASM Studio.
//!
//! TODO(rebase-pr1): implement `StudioEngine` for `simular_yaml::StudioRunner`
//! once `crates/aprender-simulate-yaml` lands on `main`. Keeping this boundary
//! trait allows all Maya camera, gizmo, URL codec, Canvas2D, WebGL2, and DOM
//! studio code to be developed and tested independently prior to rebase.

/// Visual primitive geometry for a rendered entity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PrimitiveKind {
    /// 2D circle with radius in world units.
    Circle { radius: f64 },
    /// 2D axis-aligned/rotated rectangle with width and height.
    Rect { width: f64, height: f64 },
    /// 3D box with half-extents `[hx, hy, hz]`.
    Box3D { half_extents: [f64; 3] },
    /// 3D sphere with radius in world units.
    Sphere { radius: f64 },
}

/// Renderable entity snapshot emitted by the simulation/game engine.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneEntity {
    pub id: String,
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    pub rot: [f64; 3],
    pub scale: [f64; 3],
    pub kind: PrimitiveKind,
    pub color: [f32; 4],
}

/// Live contract verification status displayed in the viewport badge.
#[derive(Debug, Clone, PartialEq)]
pub enum ContractStatus {
    /// All parameter and runtime invariants passed.
    Ok,
    /// At least one invariant failed.
    Falsified { id: String, residual: f64 },
}

/// Parameter metadata exposed in the Maya Channel Box.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterMeta {
    pub name: String,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub unit: String,
}

/// Immutable per-frame scene snapshot consumed by Canvas2D and WebGL2.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneSnapshot {
    /// `2` for 2D Canvas2D arenas, `3` for 3D WebGL2 scenes.
    pub dimensions: u8,
    pub time_s: f64,
    pub step: u64,
    /// World AABB `[min_x, max_x, min_y, max_y, min_z, max_z]`.
    pub bounds: [f64; 6],
    pub entities: Vec<SceneEntity>,
    pub contract: ContractStatus,
    pub parameters: Vec<ParameterMeta>,
}

/// Engine interface wired to `dom_studio.rs`.
///
/// TODO(rebase-pr1): replace `StubStudioEngine` instantiation in `dom_studio.rs`
/// with the `simular_yaml` engine backed by compiled JSON/binary IR.
pub trait StudioEngine {
    fn snapshot(&self) -> SceneSnapshot;
    fn step(&mut self, substeps: u32);
    fn reset(&mut self);
    fn set_param(&mut self, key: &str, value: f64) -> bool;
    fn apply_preset(&mut self, id: &str) -> bool;
    fn repair(&mut self) -> Result<(), String>;
    fn apply_entity_transform(
        &mut self,
        id: &str,
        pos: [f64; 3],
        rot: [f64; 3],
        scale: [f64; 3],
        as_initial: bool,
    ) -> bool;
    fn export_yaml(&self) -> String;
}

/// Lightweight deterministic stub engine used before PR 1 rebase and in tests.
#[derive(Debug, Clone)]
pub struct StubStudioEngine {
    dimensions: u8,
    time_s: f64,
    step: u64,
    initial_pos: [f64; 3],
    pos: [f64; 3],
    rot: [f64; 3],
    scale: [f64; 3],
    speed: f64,
    restitution: f64,
}

impl StubStudioEngine {
    /// Create a new stub engine for 2D (`dimensions == 2`) or 3D (`3`).
    #[must_use]
    pub fn new(dimensions: u8) -> Self {
        let dims = if dimensions == 3 { 3 } else { 2 };
        Self {
            dimensions: dims,
            time_s: 0.0,
            step: 0,
            initial_pos: [0.5, 0.3, 0.0],
            pos: [0.5, 0.3, 0.0],
            rot: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            speed: 0.65,
            restitution: 1.0,
        }
    }

    fn contract_status(&self) -> ContractStatus {
        if self.restitution > 1.0 {
            ContractStatus::Falsified {
                id: String::from("restitution_non_amplifying"),
                residual: self.restitution - 1.0,
            }
        } else {
            ContractStatus::Ok
        }
    }
}

impl StudioEngine for StubStudioEngine {
    fn snapshot(&self) -> SceneSnapshot {
        let kind = if self.dimensions == 3 {
            PrimitiveKind::Box3D {
                half_extents: [0.15, 0.15, 0.15],
            }
        } else {
            PrimitiveKind::Circle { radius: 0.04 }
        };
        SceneSnapshot {
            dimensions: self.dimensions,
            time_s: self.time_s,
            step: self.step,
            bounds: [0.0, 1.0, 0.0, 0.6, -0.5, 0.5],
            entities: vec![SceneEntity {
                id: String::from("body_0"),
                pos: self.pos,
                vel: [self.speed, 0.0, 0.0],
                rot: self.rot,
                scale: self.scale,
                kind,
                color: [0.22, 0.74, 0.97, 1.0],
            }],
            contract: self.contract_status(),
            parameters: vec![
                ParameterMeta {
                    name: String::from("speed"),
                    value: self.speed,
                    min: 0.1,
                    max: 2.0,
                    unit: String::from("m/s"),
                },
                ParameterMeta {
                    name: String::from("restitution"),
                    value: self.restitution,
                    min: 0.5,
                    max: 1.0,
                    unit: String::from("1"),
                },
            ],
        }
    }

    fn step(&mut self, substeps: u32) {
        let dt = 1.0 / 60.0;
        for _ in 0..substeps {
            self.step = self.step.saturating_add(1);
            self.time_s += dt;
            self.pos[0] = (self.pos[0] + self.speed * dt * 0.1) % 1.0;
        }
    }

    fn reset(&mut self) {
        self.time_s = 0.0;
        self.step = 0;
        self.pos = self.initial_pos;
    }

    fn set_param(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        match key {
            "speed" => {
                self.speed = value;
                true
            }
            "restitution" => {
                self.restitution = value;
                true
            }
            _ => false,
        }
    }

    fn apply_preset(&mut self, id: &str) -> bool {
        match id {
            "default" => {
                self.speed = 0.65;
                self.restitution = 1.0;
                self.reset();
                true
            }
            "fast" => {
                self.speed = 1.5;
                self.restitution = 0.95;
                self.reset();
                true
            }
            _ => false,
        }
    }

    fn repair(&mut self) -> Result<(), String> {
        self.speed = self.speed.clamp(0.1, 2.0);
        self.restitution = self.restitution.clamp(0.5, 1.0);
        Ok(())
    }

    fn apply_entity_transform(
        &mut self,
        id: &str,
        pos: [f64; 3],
        rot: [f64; 3],
        scale: [f64; 3],
        as_initial: bool,
    ) -> bool {
        if id != "body_0" {
            return false;
        }
        self.pos = pos;
        self.rot = rot;
        self.scale = scale;
        if as_initial {
            self.initial_pos = pos;
        }
        true
    }

    fn export_yaml(&self) -> String {
        format!(
            "sim_version: \"1.0\"\nparameters:\n  speed: {{ value: {} }}\n  restitution: {{ value: {} }}\n",
            self.speed, self.restitution
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_engine_lifecycle_and_contract_repair() {
        let mut engine = StubStudioEngine::new(2);
        let snap0 = engine.snapshot();
        assert_eq!(snap0.dimensions, 2);
        assert_eq!(snap0.contract, ContractStatus::Ok);
        assert_eq!(snap0.entities.len(), 1);

        engine.step(3);
        let snap1 = engine.snapshot();
        assert_eq!(snap1.step, 3);
        assert!(snap1.time_s > 0.0);

        assert!(engine.set_param("restitution", 1.25));
        assert!(!engine.set_param("restitution", f64::NAN));
        assert!(!engine.set_param("unknown", 1.0));
        assert!(matches!(
            engine.snapshot().contract,
            ContractStatus::Falsified { .. }
        ));

        assert!(engine.repair().is_ok());
        assert_eq!(engine.snapshot().contract, ContractStatus::Ok);

        assert!(engine.apply_preset("fast"));
        assert!(!engine.apply_preset("missing"));
        assert!(engine.apply_preset("default"));

        assert!(engine.apply_entity_transform(
            "body_0",
            [0.2, 0.4, 0.0],
            [0.0, 0.0, 0.5],
            [1.2, 1.2, 1.0],
            true,
        ));
        assert!(!engine.apply_entity_transform("other", [0.0; 3], [0.0; 3], [1.0; 3], false,));
        engine.step(2);
        engine.reset();
        assert_eq!(engine.snapshot().entities[0].pos, [0.2, 0.4, 0.0]);
        assert!(engine.export_yaml().contains("sim_version: \"1.0\""));
    }

    #[test]
    fn stub_engine_3d_mode() {
        let mut engine = StubStudioEngine::new(3);
        let snap = engine.snapshot();
        assert_eq!(snap.dimensions, 3);
        assert!(matches!(snap.entities[0].kind, PrimitiveKind::Box3D { .. }));
        assert!(engine.set_param("speed", 1.1));
        assert!(engine.apply_entity_transform(
            "body_0",
            [0.1, 0.2, 0.3],
            [0.0; 3],
            [1.0; 3],
            false,
        ));
        engine.reset();
        assert_eq!(engine.snapshot().entities[0].pos, [0.5, 0.3, 0.0]);
    }
}
