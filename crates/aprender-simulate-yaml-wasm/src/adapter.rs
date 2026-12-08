//! Zero-`serde`, zero-`sha2` binary-IR adapter between `simular_yaml` and the Maya WASM Studio.
//!
//! Uses `simular_yaml::SimRuntimeIr` directly so `wasm32` builds pull in zero
//! `serde`, zero `serde_json`, zero `sha2`, zero `thiserror`, and zero `core::fmt::float`.

use simular_yaml::binary_ir::{
    decode_base64_lean, decode_binary_ir, BinaryBody, BinaryContractStatus, BinaryParam,
    BinaryWall, ExprOp, SimRuntimeIr,
};

use crate::url_codec::{parse_decimal_f64, push_f64_yaml};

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

    /// Load the page's embedded spec. With no spec, the built-in demo is used.
    /// With a spec that fails to decode, the demo is still mounted so the page
    /// is usable, but the decode error is returned so the caller can show it
    /// instead of passing the demo off as the requested simulation.
    #[must_use]
    pub fn load_embedded(spec_b64: Option<&str>, dims: u8) -> (Self, Option<&'static str>) {
        match spec_b64.map(Self::from_binary_ir_base64) {
            None => (Self::default_demo(dims), None),
            Some(Ok(engine)) => (engine, None),
            Some(Err(msg)) => (Self::default_demo(dims), Some(msg)),
        }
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
        // Only a preset that exists resets the scene, so only then are the
        // gizmo overrides dropped.
        let applied = self.rt.apply_preset(id);
        if applied {
            self.live_overrides.clear();
        }
        applied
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
        // Refuse NaN/Inf before touching anything: they would reach physics
        // state (pos) or renderer state (rot, scale).
        if !pos.iter().chain(&rot).chain(&scale).all(|v| v.is_finite()) {
            return false;
        }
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
        if let Some(patched) = self
            .base_yaml
            .as_deref()
            .and_then(|base| patch_yaml_params(base, &self.rt.params))
        {
            return patched;
        }
        // Every string comes from the decoded `.simbin`, which may be
        // untrusted, so each one is written as an escaped double-quoted
        // scalar (keys included).
        let mut out = String::with_capacity(256);
        out.push_str("sim_version: \"1.0\"\nkind: ");
        out.push_str(if self.rt.kind == 0 {
            "simulation"
        } else {
            "game"
        });
        out.push_str("\nid: ");
        push_yaml_quoted(&mut out, &self.rt.id);
        out.push_str("\ntitle: ");
        push_yaml_quoted(&mut out, &self.rt.title);
        out.push_str("\nparameters:\n");
        for p in &self.rt.params {
            out.push_str("  ");
            push_yaml_quoted(&mut out, &p.name);
            out.push_str(": { value: ");
            push_f64_yaml(&mut out, p.value);
            out.push_str(", min: ");
            push_f64_yaml(&mut out, p.min);
            out.push_str(", max: ");
            push_f64_yaml(&mut out, p.max);
            out.push_str(", unit: ");
            push_yaml_quoted(&mut out, &p.unit);
            out.push_str(" }\n");
        }
        out
    }
}

/// Append `s` as a YAML double-quoted scalar. `"` and `\` are escaped, and
/// control characters (newline, tab, C0/C1, DEL) use escape sequences so the
/// value cannot end the scalar or start a new key.
fn push_yaml_quoted(out: &mut String, s: &str) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let b = c as u32; // C0/C1/DEL: all <= 0x9F
                out.push_str("\\x");
                out.push(HEX[(b >> 4) as usize & 0xF] as char);
                out.push(HEX[b as usize & 0xF] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Rewrite only the `value:` scalar of each parameter in the top-level
/// `parameters:` block of `base`. Every other byte is kept: alignment,
/// min/max/unit, comments, line endings, and same-named keys in other
/// sections. Handles flow form (`name: { value: 1.0, ... }`) and block form
/// (`name:` then an indented `value: 1.0` line).
///
/// Returns `None` unless every runtime parameter's value was patched exactly
/// once; the caller then exports a generated document rather than a base
/// that would silently keep stale values.
fn patch_yaml_params(base: &str, params: &[BinaryParam]) -> Option<String> {
    let mut out = String::with_capacity(base.len() + 64);
    let mut patched = vec![0_u8; params.len()];
    let mut cursor = ParamsCursor::default();
    for line in base.split_inclusive('\n') {
        let content = line.trim_end_matches(['\n', '\r']);
        let trimmed = content.trim_start();
        let target = if trimmed.is_empty() || trimmed.starts_with('#') {
            None
        } else {
            cursor.target(content.len() - trimmed.len(), trimmed, params)
        };
        match target.and_then(|i| replace_value_scalar(line, params[i].value).map(|l| (i, l))) {
            Some((i, new_line)) => {
                patched[i] = patched[i].saturating_add(1);
                out.push_str(&new_line);
            }
            None => out.push_str(line),
        }
    }
    patched.iter().all(|&n| n == 1).then_some(out)
}

/// Where a line sits relative to the top-level `parameters:` block.
#[derive(Default)]
struct ParamsCursor {
    in_params: bool,
    key_indent: Option<usize>,
    child_indent: Option<usize>,
    current: Option<usize>,
}

impl ParamsCursor {
    /// The index of the parameter whose `value:` may be on this non-blank,
    /// non-comment line: the parameter's own line (flow form) or its direct
    /// children (block form).
    fn target(&mut self, indent: usize, trimmed: &str, params: &[BinaryParam]) -> Option<usize> {
        if indent == 0 {
            *self = Self {
                in_params: yaml_key(trimmed) == Some("parameters"),
                ..Self::default()
            };
            return None;
        }
        if !self.in_params {
            return None;
        }
        let ki = *self.key_indent.get_or_insert(indent);
        if indent == ki {
            self.current = yaml_key(trimmed).and_then(|k| params.iter().position(|p| p.name == k));
            self.child_indent = None;
            return self.current;
        }
        let is_child = indent > ki && indent == *self.child_indent.get_or_insert(indent);
        self.current.filter(|_| is_child)
    }
}

/// The mapping key at the start of `trimmed` (`key:` or `"key":`), if any.
fn yaml_key(trimmed: &str) -> Option<&str> {
    let (key, _) = trimmed.split_once(':')?;
    let key = key.trim_end();
    let key = key
        .strip_prefix('"')
        .and_then(|k| k.strip_suffix('"'))
        .unwrap_or(key);
    (!key.is_empty()).then_some(key)
}

/// Byte offset just past the first `value:` key in `b`. A key position is
/// the start of the line or right after `{`, `,` or blank, so
/// `default_value:` does not match; quoted text is skipped and a comment
/// ends the search.
fn find_value_key(b: &[u8]) -> Option<usize> {
    let mut i = 0;
    while let Some(&c) = b.get(i) {
        let after_blank = i == 0 || b[i - 1].is_ascii_whitespace();
        let key_pos = after_blank || matches!(b[i - 1], b'{' | b',');
        if c == b'"' || c == b'\'' {
            i = closing_quote(b, i);
        } else if c == b'#' && after_blank {
            return None;
        } else if key_pos && b[i..].starts_with(b"value:") {
            return Some(i + "value:".len());
        }
        i += 1;
    }
    None
}

/// Index of the quote that closes the one at `open`, or `b.len()`. Inside
/// double quotes a backslash escapes the next byte.
fn closing_quote(b: &[u8], open: usize) -> usize {
    let q = b[open];
    let mut i = open + 1;
    while let Some(&c) = b.get(i) {
        if c == q {
            return i;
        }
        i += if q == b'"' && c == b'\\' { 2 } else { 1 };
    }
    b.len()
}

/// Replace the numeric scalar after the first `value:` key in `line`.
fn replace_value_scalar(line: &str, value: f64) -> Option<String> {
    let b = line.as_bytes();
    let start = find_value_key(b)?;
    let tok_start = start
        + b[start..]
            .iter()
            .take_while(|c| matches!(c, b' ' | b'\t'))
            .count();
    let tok_end = tok_start
        + b[tok_start..]
            .iter()
            .take_while(|c| !matches!(c, b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n'))
            .count();
    let old = parse_decimal_f64(&line[tok_start..tok_end])?;
    // Unchanged values keep their original spelling (`3000.0` stays `3000.0`).
    if (old - value).abs() <= 4.0 * f64::EPSILON * value.abs() {
        return Some(String::from(line));
    }
    let mut out = String::with_capacity(line.len() + 8);
    out.push_str(&line[..tok_start]);
    push_f64_yaml(&mut out, value);
    out.push_str(&line[tok_end..]);
    Some(out)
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

    fn pong_studio() -> SimYamlStudioEngine {
        let manifest = SimManifest::from_yaml_str(PONG_YAML).expect("parse pong yaml");
        let bin = encode_binary_ir(&manifest).expect("encode pong binary IR");
        SimYamlStudioEngine::from_binary_ir(&bin).expect("decode pong studio")
    }

    fn rocket_studio() -> SimYamlStudioEngine {
        let manifest = SimManifest::from_yaml_str(ROCKET_YAML).expect("parse rocket yaml");
        let bin = encode_binary_ir(&manifest).expect("encode rocket binary IR");
        SimYamlStudioEngine::from_binary_ir(&bin).expect("decode rocket studio")
    }

    fn entity(studio: &SimYamlStudioEngine, id: &str) -> SceneEntity {
        studio
            .snapshot()
            .entities
            .into_iter()
            .find(|e| e.id == id)
            .expect("entity present")
    }

    /// A failed preset lookup must not discard gizmo rot/scale overrides.
    #[test]
    fn apply_preset_unknown_id_keeps_overrides() {
        let mut studio = pong_studio();
        assert!(studio.apply_entity_transform(
            "ball",
            [0.4, 0.3, 0.0],
            [0.5, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            false
        ));
        assert!(!studio.apply_preset("nonexistent"));
        let ball = entity(&studio, "ball");
        assert_eq!(ball.rot, [0.5, 0.0, 0.0]);
        assert_eq!(ball.scale, [2.0, 2.0, 2.0]);
    }

    /// NaN/Inf in any of pos/rot/scale is refused before any state changes,
    /// for both the game (body) path and the simulation (state `y`) path.
    #[test]
    fn apply_entity_transform_rejects_non_finite() {
        let mut studio = pong_studio();
        let before = entity(&studio, "ball");
        for (pos, rot, scale) in [
            ([f64::NAN, 0.3, 0.0], [0.0; 3], [1.0; 3]),
            ([0.4, 0.3, 0.0], [f64::INFINITY, 0.0, 0.0], [1.0; 3]),
            ([0.4, 0.3, 0.0], [0.0; 3], [1.0, f64::NAN, 1.0]),
        ] {
            assert!(!studio.apply_entity_transform("ball", pos, rot, scale, false));
            assert_eq!(entity(&studio, "ball"), before);
        }

        let mut rocket = rocket_studio();
        let id = rocket.rt.id.clone();
        let y_before = entity(&rocket, &id).pos[1];
        assert!(!rocket.apply_entity_transform(
            &id,
            [0.0, f64::NAN, 0.0],
            [0.0; 3],
            [1.0; 3],
            true
        ));
        assert_eq!(entity(&rocket, &id).pos[1], y_before);
    }

    /// `export_yaml` (no base) must emit valid YAML for hostile id/title/unit
    /// strings, and the document must reload with the same strings.
    #[test]
    fn export_yaml_escapes_strings_and_reloads() {
        let mut studio = rocket_studio();
        let hostile_title = "Rocket \"Heavy\"\nid: injected\\ \t\u{7}";
        studio.rt.title = String::from(hostile_title);
        studio.rt.params[0].unit = String::from("m\"/s\nmin: 0");
        studio.rt.id = String::from("a\"b");
        let doc = studio.export_yaml();
        assert!(doc.contains("\nid: \"a\\\"b\"\n"), "{doc}");
        assert!(
            doc.contains("\ntitle: \"Rocket \\\"Heavy\\\"\\nid: injected\\\\ \\t\\x07\"\n"),
            "{doc}"
        );

        // Reload: the exported header + parameters, then the rocket's other
        // sections. A valid id is restored first because the manifest
        // validator checks its format.
        studio.rt.id = String::from("staged-rocket");
        let doc = studio.export_yaml();
        let integ = ROCKET_YAML.find("integrator:").expect("integrator");
        let params = ROCKET_YAML.find("parameters:").expect("parameters");
        let state = ROCKET_YAML.find("state:").expect("state");
        let full = format!(
            "{doc}seed: 42\n{}{}",
            &ROCKET_YAML[integ..params],
            &ROCKET_YAML[state..]
        );
        let reloaded = SimManifest::from_yaml_str(&full).expect("exported YAML reloads");
        assert_eq!(reloaded.title, hostile_title);
        let first = &studio.rt.params[0];
        assert_eq!(reloaded.parameters[&first.name].unit, "m\"/s\nmin: 0");
        assert_eq!(reloaded.parameters[&first.name].value, first.value);
    }

    /// With a base YAML attached, only the `value:` scalar of each parameter
    /// inside the top-level `parameters:` block changes; every other byte
    /// (alignment, min/max/unit, other sections) is kept.
    #[test]
    fn export_yaml_patches_base_values_in_place() {
        let mut studio = rocket_studio();
        studio.set_base_yaml(String::from(ROCKET_YAML));
        assert!(studio.set_param("ve1", 3500.0));
        let doc = studio.export_yaml();
        let changed: Vec<(&str, &str)> = ROCKET_YAML
            .lines()
            .zip(doc.lines())
            .filter(|(a, b)| a != b)
            .collect();
        assert_eq!(
            changed,
            vec![(
                "  ve1:     { value: 3000.0, min: 1500.0, max: 4500.0, unit: \"m/s\" }",
                "  ve1:     { value: 3500, min: 1500.0, max: 4500.0, unit: \"m/s\" }"
            )]
        );
        assert_eq!(doc.lines().count(), ROCKET_YAML.lines().count());
        let reloaded = SimManifest::from_yaml_str(&doc).expect("patched YAML reloads");
        assert_eq!(reloaded.parameters["ve1"].value, 3500.0);
    }

    #[test]
    fn export_yaml_patch_is_scoped_to_parameters_block() {
        let base = "\
sim_version: \"1.0\"
extra:
  speed: { value: 9.0 }   # same key, other section: untouched
parameters:
  speed: { default_value: 7.0, value: 0.65, min: 0.1, max: 2.0, unit: \"value: x\" }
  restitution:
    value: 1.0   # block form, comment kept
    min: 0.5
later:
  restitution: { value: 3.0 }
";
        let mut studio = SimYamlStudioEngine::default_demo(2);
        studio.set_base_yaml(String::from(base));
        assert!(studio.set_param("speed", 1.25));
        assert!(studio.set_param("restitution", 0.75));
        let doc = studio.export_yaml();
        let want = base
            .replace("value: 0.65,", "value: 1.25,")
            .replace("value: 1.0   #", "value: 0.75   #");
        assert_eq!(doc, want);
    }

    /// If the base YAML does not carry every runtime parameter, a patched
    /// export would silently keep stale values, so the generated document
    /// is emitted instead.
    #[test]
    fn export_yaml_falls_back_when_base_lacks_a_parameter() {
        let mut studio = SimYamlStudioEngine::default_demo(2);
        studio.set_base_yaml(String::from(
            "parameters:\n  speed: { value: 0.65, min: 0.1, max: 2.0 }\n",
        ));
        let doc = studio.export_yaml();
        assert!(doc.starts_with("sim_version: \"1.0\"\n"), "{doc}");
        assert!(doc.contains("\"restitution\": { value: 1,"), "{doc}");
    }

    /// Sub-1e-6 scientific parameters (e.g. G = 6.674e-11, eps = 1e-7) must
    /// round-trip to the exact same `f64` through both generated and patched
    /// YAML export, never rounding to `0`.
    #[test]
    fn export_yaml_preserves_small_scientific_parameters_and_reloads() {
        let mut studio = rocket_studio();
        studio.rt.params[0].value = 6.674e-11;
        studio.rt.params[0].min = 1e-12;
        studio.rt.params[0].max = 1e-9;
        let doc = studio.export_yaml();
        assert!(doc.contains("value: 6.674e-11,"), "{doc}");
        assert!(doc.contains("min: 1e-12,"), "{doc}");
        assert!(doc.contains("max: 1e-9,"), "{doc}");

        let integ = ROCKET_YAML.find("integrator:").expect("integrator");
        let params = ROCKET_YAML.find("parameters:").expect("parameters");
        let state = ROCKET_YAML.find("state:").expect("state");
        let full = format!(
            "{doc}seed: 42\n{}{}",
            &ROCKET_YAML[integ..params],
            &ROCKET_YAML[state..]
        );
        let reloaded = SimManifest::from_yaml_str(&full).expect("small-param YAML reloads");
        let name = &studio.rt.params[0].name;
        assert_eq!(reloaded.parameters[name].value, 6.674e-11);
        assert_eq!(reloaded.parameters[name].min, 1e-12);
        assert_eq!(reloaded.parameters[name].max, 1e-9);

        // Base-YAML patch path (`replace_value_scalar`) also preserves small magnitudes.
        let mut patched_studio = rocket_studio();
        patched_studio.set_base_yaml(String::from(ROCKET_YAML));
        assert!(patched_studio.set_param("ve1", 6.674e-11));
        assert!(patched_studio.set_param("g0", 1e-7));
        let patched = patched_studio.export_yaml();
        assert!(patched.contains("value: 6.674e-11,"), "{patched}");
        assert!(patched.contains("value: 1e-7,"), "{patched}");
        let reloaded_patched =
            SimManifest::from_yaml_str(&patched).expect("patched small-param YAML reloads");
        assert_eq!(reloaded_patched.parameters["ve1"].value, 6.674e-11);
        assert_eq!(reloaded_patched.parameters["g0"].value, 1e-7);
    }

    /// A corrupt embedded spec still mounts the demo, but reports why.
    #[test]
    fn load_embedded_reports_decode_errors() {
        let (_, err) = SimYamlStudioEngine::load_embedded(None, 2);
        assert_eq!(err, None);
        let (demo, err) = SimYamlStudioEngine::load_embedded(Some("@@@@"), 3);
        assert_eq!(err, Some("invalid base64 character"));
        assert_eq!(demo.snapshot().dimensions, 3);
        let pong = SimManifest::from_yaml_str(PONG_YAML).expect("pong yaml");
        let b64 = encode_base64(&encode_binary_ir(&pong).expect("encode"));
        let (real, err) = SimYamlStudioEngine::load_embedded(Some(&b64), 2);
        assert_eq!(err, None);
        assert_eq!(real.snapshot().entities.len(), 3);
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
