//! Zero-`serde`, zero-`sha2` binary-IR adapter between `simular_yaml` and the Maya WASM Studio.
//!
//! Uses `simular_yaml::SimRuntimeIr` directly so `wasm32` builds pull in zero
//! `serde`, zero `serde_json`, zero `sha2`, zero `thiserror`, and zero `core::fmt::float`.

use simular_yaml::binary_ir::{
    decode_base64_lean, decode_binary_ir, BinaryBody, BinaryContractStatus, BinaryParam,
    BinaryWall, ExprOp, SimRuntimeIr,
};

use crate::url_codec::push_f64_trim;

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

type RotScale = ([f64; 3], [f64; 3]);

/// Real `simular_yaml` binary-IR Studio engine adapter (zero `serde`/`sha2` on `wasm32`).
#[derive(Debug, Clone)]
pub struct SimYamlStudioEngine {
    rt: SimRuntimeIr,
    live_overrides: Vec<(String, RotScale)>,
    base_yaml: Option<String>,
}

impl SimYamlStudioEngine {
    /// Decode compact `.simbin` binary IR bytes.
    pub fn from_binary_ir(bytes: &[u8]) -> Result<Self, &'static str> {
        let rt = decode_binary_ir(bytes)?;
        Ok(Self {
            rt,
            live_overrides: Vec::new(),
            base_yaml: None,
        })
    }

    /// Decode base64-encoded `.simbin` binary IR payload.
    pub fn from_binary_ir_base64(b64: &str) -> Result<Self, &'static str> {
        let bytes = decode_base64_lean(b64)?;
        Self::from_binary_ir(&bytes)
    }

    /// Attach the original YAML source so `export_yaml()` emits a complete valid document.
    pub fn set_base_yaml(&mut self, yaml: String) {
        self.base_yaml = Some(yaml);
    }

    /// Lightweight built-in demo runtime used when no `data-sim-bin` attribute is embedded.
    #[must_use]
    pub fn default_demo(dimensions: u8) -> Self {
        let dims = if dimensions == 3 { 3 } else { 2 };
        let mut rt = SimRuntimeIr {
            id: String::from("demo"),
            title: String::from("Maya Studio Demo"),
            kind: 1,
            dimensions: dims,
            integrator_method: 1,
            dt_ns: 16_666_667,
            max_substeps: 8,
            exact_event_clamping: false,
            bounds: [0.0, 1.0, 0.0, 0.6],
            params: vec![
                BinaryParam {
                    name: String::from("speed"),
                    value: 0.65,
                    default_value: 0.65,
                    min: 0.1,
                    max: 2.0,
                    unit: String::from("m/s"),
                },
                BinaryParam {
                    name: String::from("restitution"),
                    value: 1.0,
                    default_value: 1.0,
                    min: 0.5,
                    max: 1.0,
                    unit: String::from("1"),
                },
            ],
            presets: Vec::new(),
            contracts: Vec::new(),
            state_inits: Vec::new(),
            state_names: Vec::new(),
            derived_exprs: Vec::new(),
            deriv_exprs: Vec::new(),
            events: Vec::new(),
            state_vals: Vec::new(),
            derived_vals: Vec::new(),
            bodies: vec![BinaryBody {
                id: String::from("body_0"),
                shape: u8::from(dims == 3),
                radius: 0.04,
                size: [0.3, 0.3],
                init_pos: [0.5, 0.3],
                init_vel: [0.65, 0.0],
                pos: [0.5, 0.3],
                vel: [0.65, 0.0],
                init_vel_exprs: [vec![ExprOp::LoadSlot(0)], vec![ExprOp::PushConst(0.0)]],
                axis_lock: 0,
            }],
            walls: vec![
                BinaryWall {
                    side: 0,
                    response: 0,
                    restitution: 1.0,
                    award_score: None,
                    reset_entity: None,
                },
                BinaryWall {
                    side: 1,
                    response: 0,
                    restitution: 1.0,
                    award_score: None,
                    reset_entity: None,
                },
                BinaryWall {
                    side: 2,
                    response: 0,
                    restitution: 1.0,
                    award_score: None,
                    reset_entity: None,
                },
                BinaryWall {
                    side: 3,
                    response: 0,
                    restitution: 1.0,
                    award_score: None,
                    reset_entity: None,
                },
            ],
            collisions: Vec::new(),
            controls: Vec::new(),
            ai_brain: None,
            scores: Vec::new(),
            step: 0,
            tunneled: false,
            contract_status: BinaryContractStatus::Ok,
            repair_order: Vec::new(),
        };
        rt.reset();
        Self {
            rt,
            live_overrides: Vec::new(),
            base_yaml: None,
        }
    }

    fn find_override(&self, id: &str) -> Option<RotScale> {
        self.live_overrides
            .iter()
            .find(|(k, _)| k == id)
            .map(|(_, tf)| *tf)
    }

    fn set_override(&mut self, id: &str, tf: RotScale) {
        if let Some((_, dst)) = self.live_overrides.iter_mut().find(|(k, _)| k == id) {
            *dst = tf;
        } else {
            self.live_overrides.push((String::from(id), tf));
        }
    }
}

impl StudioEngine for SimYamlStudioEngine {
    fn snapshot(&self) -> SceneSnapshot {
        let scene = self.rt.scene();
        let dims = scene.dimensions;
        let mut entities = Vec::new();

        if self.rt.kind == 1 {
            for b in &self.rt.bodies {
                let kind = body_primitive(b, dims);
                let (rot, scale) = self.find_override(&b.id).unwrap_or(([0.0; 3], [1.0; 3]));
                let pos = [b.pos[0], b.pos[1], 0.0];
                let color = if b.shape == 0 {
                    [0.22, 0.74, 0.97, 1.0]
                } else {
                    [0.97, 0.98, 0.99, 1.0]
                };
                entities.push(SceneEntity {
                    id: b.id.clone(),
                    pos,
                    vel: [b.vel[0], b.vel[1], 0.0],
                    rot,
                    scale,
                    kind,
                    color,
                });
            }
        } else {
            let y = self
                .rt
                .state_names
                .iter()
                .position(|n| n == "y")
                .and_then(|i| self.rt.state_vals.get(i).copied())
                .unwrap_or(0.0);
            let (rot, scale) = self
                .find_override(&self.rt.id)
                .unwrap_or(([0.0; 3], [1.0; 3]));
            let pos = [scene.time_s, y, 0.0];
            entities.push(SceneEntity {
                id: self.rt.id.clone(),
                pos,
                vel: [0.0; 3],
                rot,
                scale,
                kind: PrimitiveKind::Circle { radius: 0.02 },
                color: [0.98, 0.57, 0.24, 1.0],
            });
        }

        let contract = match scene.contract {
            BinaryContractStatus::Ok => ContractStatus::Ok,
            BinaryContractStatus::Falsified { id } => {
                ContractStatus::Falsified { id, residual: 1.0 }
            }
        };

        let parameters = self
            .rt
            .params
            .iter()
            .map(|p| ParameterMeta {
                name: p.name.clone(),
                value: p.value,
                min: p.min,
                max: p.max,
                unit: p.unit.clone(),
            })
            .collect();

        SceneSnapshot {
            dimensions: dims,
            time_s: scene.time_s,
            step: scene.step,
            bounds: [
                scene.bounds[0],
                scene.bounds[1],
                scene.bounds[2],
                scene.bounds[3],
                -0.5,
                0.5,
            ],
            entities,
            contract,
            parameters,
        }
    }

    fn step(&mut self, substeps: u32) {
        self.rt.step_n(substeps);
    }

    fn reset(&mut self) {
        self.live_overrides.clear();
        self.rt.reset();
    }

    fn set_param(&mut self, key: &str, value: f64) -> bool {
        self.rt.set_param(key, value)
    }

    fn apply_preset(&mut self, id: &str) -> bool {
        self.live_overrides.clear();
        self.rt.apply_preset(id)
    }

    fn repair(&mut self) -> Result<(), String> {
        self.rt.repair().map_err(String::from)
    }

    fn apply_entity_transform(
        &mut self,
        id: &str,
        pos: [f64; 3],
        rot: [f64; 3],
        scale: [f64; 3],
        as_initial: bool,
    ) -> bool {
        if self.rt.kind == 1 {
            if !self.rt.set_body_pos(id, [pos[0], pos[1]], as_initial) {
                return false;
            }
        } else {
            if id != self.rt.id {
                return false;
            }
            if let Some(y_idx) = self.rt.state_names.iter().position(|n| n == "y") {
                if let Some(dst) = self.rt.state_vals.get_mut(y_idx) {
                    *dst = pos[1];
                }
            }
        }
        self.set_override(id, (rot, scale));
        true
    }

    fn export_yaml(&self) -> String {
        if let Some(base) = &self.base_yaml {
            return patch_yaml_params(base, &self.rt.params);
        }
        let mut out = String::with_capacity(256);
        out.push_str("sim_version: \"1.0\"\nkind: ");
        out.push_str(if self.rt.kind == 0 {
            "simulation"
        } else {
            "game"
        });
        out.push_str("\nid: \"");
        out.push_str(&self.rt.id);
        out.push_str("\"\ntitle: \"");
        out.push_str(&self.rt.title);
        out.push_str("\"\nparameters:\n");
        for p in &self.rt.params {
            out.push_str("  ");
            out.push_str(&p.name);
            out.push_str(": { value: ");
            push_f64_trim(&mut out, p.value);
            out.push_str(", min: ");
            push_f64_trim(&mut out, p.min);
            out.push_str(", max: ");
            push_f64_trim(&mut out, p.max);
            out.push_str(", unit: \"");
            out.push_str(&p.unit);
            out.push_str("\" }\n");
        }
        out
    }
}

fn patch_yaml_params(base: &str, params: &[BinaryParam]) -> String {
    let mut out = String::with_capacity(base.len() + 64);
    for line in base.lines() {
        let trimmed = line.trim_start();
        let mut replaced = false;
        for p in params {
            if let Some(rest) = trimmed.strip_prefix(&p.name) {
                if rest.starts_with(':') && line.contains("value:") {
                    out.push_str("  ");
                    out.push_str(&p.name);
                    out.push_str(": { value: ");
                    push_f64_trim(&mut out, p.value);
                    out.push_str(", min: ");
                    push_f64_trim(&mut out, p.min);
                    out.push_str(", max: ");
                    push_f64_trim(&mut out, p.max);
                    out.push_str(", unit: \"");
                    out.push_str(&p.unit);
                    out.push_str("\" }\n");
                    replaced = true;
                    break;
                }
            }
        }
        if !replaced {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn body_primitive(b: &BinaryBody, dims: u8) -> PrimitiveKind {
    if b.shape == 0 {
        if dims == 3 {
            PrimitiveKind::Sphere { radius: b.radius }
        } else {
            PrimitiveKind::Circle { radius: b.radius }
        }
    } else if dims == 3 {
        PrimitiveKind::Box3D {
            half_extents: [b.size[0] * 0.5, b.size[1] * 0.5, 0.05],
        }
    } else {
        PrimitiveKind::Rect {
            width: b.size[0],
            height: b.size[1],
        }
    }
}

/// Lightweight deterministic stub engine retained for native tests.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct StubStudioEngine {
    inner: SimYamlStudioEngine,
}

#[cfg(not(target_arch = "wasm32"))]
impl StubStudioEngine {
    /// Create a new stub engine for 2D (`dimensions == 2`) or 3D (`3`).
    #[must_use]
    pub fn new(dimensions: u8) -> Self {
        Self {
            inner: SimYamlStudioEngine::default_demo(dimensions),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl StudioEngine for StubStudioEngine {
    fn snapshot(&self) -> SceneSnapshot {
        self.inner.snapshot()
    }
    fn step(&mut self, substeps: u32) {
        self.inner.step(substeps);
    }
    fn reset(&mut self) {
        self.inner.reset();
    }
    fn set_param(&mut self, key: &str, value: f64) -> bool {
        self.inner.set_param(key, value)
    }
    fn apply_preset(&mut self, id: &str) -> bool {
        self.inner.apply_preset(id)
    }
    fn repair(&mut self) -> Result<(), String> {
        self.inner.repair()
    }
    fn apply_entity_transform(
        &mut self,
        id: &str,
        pos: [f64; 3],
        rot: [f64; 3],
        scale: [f64; 3],
        as_initial: bool,
    ) -> bool {
        self.inner
            .apply_entity_transform(id, pos, rot, scale, as_initial)
    }
    fn export_yaml(&self) -> String {
        self.inner.export_yaml()
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use simular_yaml::{encode_base64, encode_binary_ir, SimManifest};

    const ROCKET_YAML: &str =
        include_str!("../../aprender-simulate-yaml/examples/staged-rocket.sim.yaml");
    const PONG_YAML: &str =
        include_str!("../../aprender-simulate-yaml/examples/pong-arena.game.yaml");

    #[test]
    fn real_staged_rocket_binary_ir_lifecycle_and_repair() {
        let manifest = SimManifest::from_yaml_str(ROCKET_YAML).expect("parse staged-rocket yaml");
        let bin = encode_binary_ir(&manifest).expect("encode rocket binary IR");
        let b64 = encode_base64(&bin);
        let mut studio =
            SimYamlStudioEngine::from_binary_ir_base64(&b64).expect("decode rocket studio");

        let s0 = studio.snapshot();
        assert_eq!(s0.dimensions, 2);
        assert_eq!(s0.contract, ContractStatus::Ok);
        assert!(!s0.entities.is_empty());

        studio.step(5);
        assert_eq!(studio.snapshot().step, 5);
        assert!(studio.snapshot().time_s > 0.0);

        assert!(studio.set_param("mf_1", 15000.0));
        assert!(matches!(
            studio.snapshot().contract,
            ContractStatus::Falsified { .. }
        ));
        assert!(studio.repair().is_ok());
        assert_eq!(studio.snapshot().contract, ContractStatus::Ok);

        assert!(studio.apply_preset("vacuum_tsiolkovsky"));
        assert!(!studio.apply_preset("nonexistent"));

        let exported = studio.export_yaml();
        assert!(exported.contains("staged-rocket"));
        studio.reset();
        assert_eq!(studio.snapshot().step, 0);
    }

    #[test]
    fn real_pong_arena_binary_ir_lifecycle_and_gizmo_transform() {
        let manifest = SimManifest::from_yaml_str(PONG_YAML).expect("parse pong yaml");
        let bin = encode_binary_ir(&manifest).expect("encode pong binary IR");
        let mut studio = SimYamlStudioEngine::from_binary_ir(&bin).expect("decode pong studio");

        let s0 = studio.snapshot();
        assert_eq!(s0.dimensions, 2);
        assert_eq!(s0.contract, ContractStatus::Ok);
        assert_eq!(s0.entities.len(), 3);

        studio.step(10);
        assert_eq!(studio.snapshot().step, 10);

        // Live perturbation at t > 0 (as_initial = false) moves ball in physics
        // AND subsequent step() advances it (never frozen!).
        assert!(studio.apply_entity_transform(
            "ball",
            [0.40, 0.35, 0.0],
            [0.0; 3],
            [1.0; 3],
            false
        ));
        let pos_perturbed = studio
            .snapshot()
            .entities
            .iter()
            .find(|e| e.id == "ball")
            .expect("ball")
            .pos;
        assert_eq!(pos_perturbed, [0.40, 0.35, 0.0]);
        studio.step(5);
        let pos_after_step = studio
            .snapshot()
            .entities
            .iter()
            .find(|e| e.id == "ball")
            .expect("ball")
            .pos;
        assert_ne!(pos_after_step, pos_perturbed);

        // Unknown entity ID returns false.
        assert!(!studio.apply_entity_transform(
            "missing",
            [0.1, 0.2, 0.0],
            [0.0; 3],
            [1.0; 3],
            false
        ));

        assert!(studio.apply_entity_transform("ball", [0.25, 0.45, 0.0], [0.0; 3], [1.0; 3], true,));
        let snap_after = studio.snapshot();
        let ball = snap_after
            .entities
            .iter()
            .find(|e| e.id == "ball")
            .expect("ball entity");
        assert_eq!(ball.pos, [0.25, 0.45, 0.0]);

        assert!(studio.set_param("restitution", 1.5));
        assert!(matches!(
            studio.snapshot().contract,
            ContractStatus::Falsified { .. }
        ));
        assert!(studio.repair().is_ok());
        assert_eq!(studio.snapshot().contract, ContractStatus::Ok);

        assert!(!studio.set_param("restitution", f64::NAN));
        assert!(!studio.set_param("unknown_key", 1.0));
        assert!(SimYamlStudioEngine::from_binary_ir(b"BAD").is_err());
    }

    #[test]
    fn stub_demo_2d_and_3d_modes() {
        let mut e2 = StubStudioEngine::new(2);
        assert_eq!(e2.snapshot().dimensions, 2);
        e2.step(2);
        assert_eq!(e2.snapshot().step, 2);
        assert!(e2.set_param("speed", 1.2));
        assert!(e2.repair().is_ok());
        assert!(e2.export_yaml().contains("sim_version: \"1.0\""));

        let mut e3 = StubStudioEngine::new(3);
        let snap3 = e3.snapshot();
        assert_eq!(snap3.dimensions, 3);
        assert!(matches!(
            snap3.entities[0].kind,
            PrimitiveKind::Box3D { .. }
        ));
        assert!(e3.apply_entity_transform("body_0", [0.1, 0.2, 0.3], [0.0; 3], [1.0; 3], false,));
        e3.reset();
        assert_eq!(e3.snapshot().entities[0].pos, [0.5, 0.3, 0.0]);
    }
}
