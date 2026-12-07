//! Adapter boundary between `simular_yaml` (`aprender-simulate-yaml`) and the Maya WASM Studio.
//!
//! Wraps `simular_yaml::SimManifest`, `SimEngine`, `repair_parameters`,
//! `encode_url_params`, `apply_url_params`, and `build_scene_frame` with zero
//! `serde-saphyr` overhead on `wasm32`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use simular_yaml::{
    apply_url_params as yaml_apply_url_params, build_scene_frame,
    encode_url_params as yaml_encode_url_params, repair_parameters, ContractMode,
    ContractStatus as YamlContractStatus, DrawPrimitive, PlayerInput, SimEngine, SimManifest,
};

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

type TransformTuple = ([f64; 3], [f64; 3], [f64; 3]);

/// Real `simular_yaml` Studio engine adapter for WASM and native tests.
pub struct SimYamlStudioEngine {
    manifest: SimManifest,
    defaults: BTreeMap<String, f64>,
    engine: SimEngine,
    live_overrides: BTreeMap<String, TransformTuple>,
}

impl SimYamlStudioEngine {
    /// Parse a compiled JSON `SimManifest` and initialize `SimEngine` in `Studio` mode.
    pub fn from_json_str(json: &str) -> Result<Self, String> {
        let manifest = SimManifest::from_json_str(json).map_err(|e| e.to_string())?;
        Self::from_manifest(manifest)
    }

    /// Construct from a validated `SimManifest`.
    pub fn from_manifest(manifest: SimManifest) -> Result<Self, String> {
        let defaults: BTreeMap<String, f64> = manifest
            .parameters
            .iter()
            .map(|(k, spec)| (k.clone(), spec.value))
            .collect();
        let engine =
            SimEngine::new(manifest.clone(), ContractMode::Studio).map_err(|e| e.to_string())?;
        Ok(Self {
            manifest,
            defaults,
            engine,
            live_overrides: BTreeMap::new(),
        })
    }

    /// Encode modified parameters relative to defaults via `simular_yaml::encode_url_params`.
    #[must_use]
    pub fn encode_url_params(&self) -> String {
        yaml_encode_url_params(&self.manifest, &self.defaults)
    }

    /// Apply `#p=` URL parameter overrides via `simular_yaml::apply_url_params` and rebuild engine.
    pub fn apply_url_params(&mut self, fragment: &str) -> Result<usize, String> {
        let applied =
            yaml_apply_url_params(&mut self.manifest, fragment).map_err(|e| e.to_string())?;
        self.rebuild_engine()?;
        Ok(applied)
    }

    fn rebuild_engine(&mut self) -> Result<(), String> {
        let next = SimEngine::new(self.manifest.clone(), ContractMode::Studio)
            .map_err(|e| e.to_string())?;
        self.engine = next;
        Ok(())
    }

    fn dimensions(&self) -> u8 {
        self.manifest
            .arena
            .as_ref()
            .map_or(2, |a| if a.dimensions == 3 { 3 } else { 2 })
    }
}

impl StudioEngine for SimYamlStudioEngine {
    fn snapshot(&self) -> SceneSnapshot {
        let frame = build_scene_frame(&self.engine);
        let dims = self.dimensions();
        let mut entities: Vec<SceneEntity> = Vec::with_capacity(frame.primitives.len());

        for prim in &frame.primitives {
            if let Some(mut ent) = primitive_to_entity(prim, dims) {
                if let Some(&(pos, rot, scale)) = self.live_overrides.get(&ent.id) {
                    ent.pos = pos;
                    ent.rot = rot;
                    ent.scale = scale;
                }
                entities.push(ent);
            }
        }

        let contract = match frame.contracts.iter().find(|c| !c.is_ok()) {
            Some(YamlContractStatus::Falsified { id, residual, .. }) => ContractStatus::Falsified {
                id: id.clone(),
                residual: *residual,
            },
            _ => ContractStatus::Ok,
        };

        let parameters = self
            .manifest
            .parameters
            .iter()
            .map(|(name, spec)| ParameterMeta {
                name: name.clone(),
                value: spec.value,
                min: spec.min,
                max: spec.max,
                unit: spec.unit.clone(),
            })
            .collect();

        SceneSnapshot {
            dimensions: dims,
            time_s: self.engine.time_secs(),
            step: frame.step,
            bounds: [
                frame.viewport[0],
                frame.viewport[1],
                frame.viewport[2],
                frame.viewport[3],
                -0.5,
                0.5,
            ],
            entities,
            contract,
            parameters,
        }
    }

    fn step(&mut self, substeps: u32) {
        for _ in 0..substeps {
            if self.engine.step_once(PlayerInput::default()).is_err() {
                break;
            }
        }
    }

    fn reset(&mut self) {
        self.live_overrides.clear();
        let _ = self.rebuild_engine();
    }

    fn set_param(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let Some(spec) = self.manifest.parameters.get_mut(key) else {
            return false;
        };
        spec.value = value;
        self.rebuild_engine().is_ok()
    }

    fn apply_preset(&mut self, id: &str) -> bool {
        if self.manifest.apply_preset(id).is_err() {
            return false;
        }
        self.live_overrides.clear();
        self.rebuild_engine().is_ok()
    }

    fn repair(&mut self) -> Result<(), String> {
        let _ = repair_parameters(&mut self.manifest).map_err(|e| e.to_string())?;
        self.rebuild_engine()
    }

    fn apply_entity_transform(
        &mut self,
        id: &str,
        pos: [f64; 3],
        rot: [f64; 3],
        scale: [f64; 3],
        as_initial: bool,
    ) -> bool {
        if as_initial {
            if let Some(body) = self.manifest.bodies.iter_mut().find(|b| b.id == id) {
                body.pos = [pos[0], pos[1]];
                let _ = self.rebuild_engine();
            }
        }
        self.live_overrides
            .insert(id.to_string(), (pos, rot, scale));
        true
    }

    fn export_yaml(&self) -> String {
        let mut out = format!(
            "sim_version: \"{}\"\nid: \"{}\"\ntitle: \"{}\"\nparameters:\n",
            self.manifest.sim_version, self.manifest.id, self.manifest.title
        );
        for (name, spec) in &self.manifest.parameters {
            let _ = writeln!(
                out,
                "  {name}: {{ value: {}, min: {}, max: {}, unit: \"{}\" }}",
                spec.value, spec.min, spec.max, spec.unit
            );
        }
        out
    }
}

fn primitive_to_entity(prim: &DrawPrimitive, dims: u8) -> Option<SceneEntity> {
    match prim {
        DrawPrimitive::Circle {
            id,
            pos,
            radius,
            color,
        } => {
            let kind = if dims == 3 {
                PrimitiveKind::Sphere { radius: *radius }
            } else {
                PrimitiveKind::Circle { radius: *radius }
            };
            Some(SceneEntity {
                id: id.clone(),
                pos: [pos[0], pos[1], 0.0],
                vel: [0.0; 3],
                rot: [0.0; 3],
                scale: [1.0; 3],
                kind,
                color: parse_hex_color(color),
            })
        }
        DrawPrimitive::Rect {
            id,
            pos,
            size,
            color,
        } => {
            let kind = if dims == 3 {
                PrimitiveKind::Box3D {
                    half_extents: [size[0] * 0.5, size[1] * 0.5, 0.05],
                }
            } else {
                PrimitiveKind::Rect {
                    width: size[0],
                    height: size[1],
                }
            };
            Some(SceneEntity {
                id: id.clone(),
                pos: [pos[0], pos[1], 0.0],
                vel: [0.0; 3],
                rot: [0.0; 3],
                scale: [1.0; 3],
                kind,
                color: parse_hex_color(color),
            })
        }
        DrawPrimitive::Polyline3D { .. } => None,
    }
}

fn parse_hex_color(hex: &str) -> [f32; 4] {
    let trimmed = hex.strip_prefix('#').unwrap_or(hex);
    if trimmed.len() == 6 {
        let r = u8::from_str_radix(&trimmed[0..2], 16).unwrap_or(200);
        let g = u8::from_str_radix(&trimmed[2..4], 16).unwrap_or(200);
        let b = u8::from_str_radix(&trimmed[4..6], 16).unwrap_or(200);
        return [
            f32::from(r) / 255.0,
            f32::from(g) / 255.0,
            f32::from(b) / 255.0,
            1.0,
        ];
    }
    [0.22, 0.74, 0.97, 1.0]
}

/// Lightweight deterministic stub engine used as fallback when no spec JSON is embedded.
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
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    const ROCKET_YAML: &str =
        include_str!("../../aprender-simulate-yaml/examples/staged-rocket.sim.yaml");
    const PONG_YAML: &str =
        include_str!("../../aprender-simulate-yaml/examples/pong-arena.game.yaml");

    #[test]
    fn real_staged_rocket_json_lifecycle_repair_and_url() {
        let manifest = SimManifest::from_yaml_str(ROCKET_YAML).expect("parse staged-rocket yaml");
        let json = manifest.to_json_string().expect("serialize rocket json");
        let mut studio = SimYamlStudioEngine::from_json_str(&json).expect("init rocket studio");

        let s0 = studio.snapshot();
        assert_eq!(s0.dimensions, 2);
        assert_eq!(s0.contract, ContractStatus::Ok);
        assert!(!s0.entities.is_empty());

        studio.step(5);
        assert_eq!(studio.snapshot().step, 5);
        assert!(studio.snapshot().time_s > 0.0);

        // Falsify stage1_mass_ratio by setting mf_1 > m0_1, then repair.
        assert!(studio.set_param("mf_1", 15000.0));
        assert!(matches!(
            studio.snapshot().contract,
            ContractStatus::Falsified { .. }
        ));
        assert!(studio.repair().is_ok());
        assert_eq!(studio.snapshot().contract, ContractStatus::Ok);

        // Preset + URL roundtrip.
        assert!(studio.apply_preset("vacuum_tsiolkovsky"));
        assert!(!studio.apply_preset("nonexistent"));
        let frag = studio.encode_url_params();
        assert!(frag.contains("g0=0"));
        assert_eq!(studio.apply_url_params("#p=g0=9.8").expect("apply url"), 1);

        // Export & reset.
        let exported = studio.export_yaml();
        assert!(exported.contains("staged-rocket"));
        studio.reset();
        assert_eq!(studio.snapshot().step, 0);
    }

    #[test]
    fn real_pong_arena_json_lifecycle_and_gizmo_transform() {
        let manifest = SimManifest::from_yaml_str(PONG_YAML).expect("parse pong yaml");
        let json = manifest.to_json_string().expect("serialize pong json");
        let mut studio = SimYamlStudioEngine::from_json_str(&json).expect("init pong studio");

        let s0 = studio.snapshot();
        assert_eq!(s0.dimensions, 2);
        assert_eq!(s0.contract, ContractStatus::Ok);
        assert_eq!(s0.entities.len(), 3);

        studio.step(10);
        assert_eq!(studio.snapshot().step, 10);

        // Gizmo transform edit at t=0 (as_initial = true) mutates manifest body pos.
        assert!(studio.apply_entity_transform("ball", [0.25, 0.45, 0.0], [0.0; 3], [1.0; 3], true,));
        let snap_after = studio.snapshot();
        let ball = snap_after
            .entities
            .iter()
            .find(|e| e.id == "ball")
            .expect("ball entity");
        assert_eq!(ball.pos, [0.25, 0.45, 0.0]);

        // Falsify restitution_non_amplifying and repair.
        assert!(studio.set_param("restitution", 1.5));
        assert!(matches!(
            studio.snapshot().contract,
            ContractStatus::Falsified { .. }
        ));
        assert!(studio.repair().is_ok());
        assert_eq!(studio.snapshot().contract, ContractStatus::Ok);

        // Invalid param and invalid JSON rejected cleanly.
        assert!(!studio.set_param("restitution", f64::NAN));
        assert!(!studio.set_param("unknown_key", 1.0));
        assert!(SimYamlStudioEngine::from_json_str("{not json").is_err());
        assert_eq!(parse_hex_color("bad"), [0.22, 0.74, 0.97, 1.0]);
    }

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
