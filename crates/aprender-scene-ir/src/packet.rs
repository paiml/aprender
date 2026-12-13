//! Immutable `ScenePacketRef` IR, its reusable `ScenePacketArena`, and the packet validator.
//!
//! The arena keeps its `Vec` capacities across [`ScenePacketArena::clear`], so a frame whose
//! contents fit the capacity reserved by [`ScenePacketArena::with_capacity`] (or by earlier
//! frames) appends without allocating. A frame that outgrows it allocates like any `Vec`.
//!
//! Field-level rules written on the types below (ranges, floors, indexes) are enforced by
//! [`ScenePacketRef::validate`]; constructing the plain-data structs does not check them.

use alloc::vec::Vec;
use core::fmt;

use crate::color::{rect_is_valid, BroadcastSafeZones};
use crate::scene::SceneKind;
use crate::time::{CueAnchor, Rational};
use crate::version::{scene_ir_version, SceneIrVersion};

/// Packet item class named by a [`PacketError::Invalid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketItem {
    /// The packet header.
    Header,
    /// The camera rig.
    Camera,
    /// An entry of `instances_3d`.
    Instance3d,
    /// An entry of `lights`.
    Light,
    /// An entry of `instances_2d`.
    Instance2d,
    /// An entry of `path_batches`.
    PathBatch,
    /// An entry of `text_runs`.
    TextRun,
    /// An entry of `hud_layer`.
    HudItem,
}

/// Asset category in `ScenePacketRef::asset_table`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetKind {
    /// 3D mesh `.glb` asset referenced by `Instance3d::mesh_id`.
    Mesh,
    /// PBR material `.glb` asset referenced by `Instance3d::material_id`.
    Material,
}

/// Maps one mesh or material ID to its 32-byte `.glb` SHA-256 digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssetDigestEntry {
    /// Mesh or material asset class.
    pub kind: AssetKind,
    /// Asset identifier (`mesh_id` or `material_id`).
    pub id: u32,
    /// 32-byte `.glb` SHA-256 digest computed by the producer (must not be all zero).
    pub glb_sha256: [u8; 32],
}

/// Errors from arena appends and from [`ScenePacketRef::validate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketError {
    /// An offset, length or index would not fit the `u32` fields of the IR.
    IndexOverflow,
    /// Item `index` of class `item` breaks `rule`.
    Invalid {
        /// Item class.
        item: PacketItem,
        /// Index within its slice (`0` for header and camera).
        index: usize,
        /// The rule that failed (stable text, used by tests).
        rule: &'static str,
    },
    /// Asset lookup or table entry `id` of `kind` at `index` breaks `rule`.
    Asset {
        /// Mesh or material asset class.
        kind: AssetKind,
        /// Unresolved or offending asset identifier (`mesh_id` or `material_id`).
        id: u32,
        /// Index within `asset_table` or `instances_3d`.
        index: usize,
        /// The rule that failed (stable text, used by tests).
        rule: &'static str,
    },
}

impl fmt::Display for PacketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndexOverflow => f.write_str("packet index exceeds u32"),
            Self::Invalid { item, index, rule } => write!(f, "{item:?}[{index}]: {rule}"),
            Self::Asset {
                kind,
                id,
                index,
                rule,
            } => write!(f, "{kind:?}({id})[{index}]: {rule}"),
        }
    }
}

/// Linear Rec.709 / sRGB RGBA color (premultiplied when used in compositing).
///
/// [`ScenePacketRef::validate`] requires finite, non-negative channels and alpha in `[0, 1]`.
/// Stage C colors (2D instances, path batches, text runs, HUD items) are composited
/// post-tone-map with the premultiplied [`crate::raster::over_linear`], so for them it also
/// requires each of `r`, `g`, `b` to be `<= a`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RgbaLinear {
    /// Red channel in linear light.
    pub r: f32,
    /// Green channel in linear light.
    pub g: f32,
    /// Blue channel in linear light.
    pub b: f32,
    /// Alpha channel in `[0.0, 1.0]`.
    pub a: f32,
}

impl RgbaLinear {
    /// Construct a linear RGBA color.
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    /// Construct an opaque linear RGBA color from `[r, g, b]`.
    pub const fn opaque(rgb: [f32; 3]) -> Self {
        Self {
            r: rgb[0],
            g: rgb[1],
            b: rgb[2],
            a: 1.0,
        }
    }
}

/// Axis-aligned 2D rectangle in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect2d {
    /// Left X coordinate in pixels.
    pub x: f32,
    /// Top Y coordinate in pixels.
    pub y: f32,
    /// Width in pixels.
    pub w: f32,
    /// Height in pixels.
    pub h: f32,
}

impl Rect2d {
    /// Construct a 2D rectangle.
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    /// Right edge (`x + w`).
    pub const fn right(self) -> f32 {
        self.x + self.w
    }

    /// Bottom edge (`y + h`).
    pub const fn bottom(self) -> f32 {
        self.y + self.h
    }
}

/// Frame header stamped on every extracted `ScenePacketRef`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketHeader {
    /// Zero-based frame index.
    pub frame_index: u64,
    /// Presentation timestamp in 90 kHz ticks.
    pub pts_90k: u64,
    /// Render target width in pixels.
    pub width: u32,
    /// Render target height in pixels.
    pub height: u32,
    /// Scene domain kind.
    pub kind: SceneKind,
    /// Deterministic 32-byte canonical simulation state digest.
    pub state_hash: [u8; 32],
    /// Frame clock rate; `pts_90k` must follow from `frame_index` and this rate.
    pub fps: Rational,
    /// Seed the simulation was stepped with.
    pub seed: u64,
    /// 32-byte simulation digest, computed by the producer. This crate carries it and checks
    /// only that it is set (not all zero); it does not compute it.
    pub sim_sha: [u8; 32],
    /// 32-byte scene digest (scene recipe plus event tape), computed by the producer. Checked
    /// only for being set (not all zero).
    pub scene_sha: [u8; 32],
    /// Scene IR schema version (semver plus schema hash), checked by [`ScenePacketRef::validate`].
    pub scene_ir_version: SceneIrVersion,
}

/// Header-field rule: the first broken rule, or `None` when the header is sound.
fn header_rule(h: &PacketHeader) -> Option<&'static str> {
    let expected = scene_ir_version();
    if h.scene_ir_version.schema_hash != expected.schema_hash
        || h.scene_ir_version.semver != expected.semver
    {
        return Some("unknown scene_ir_version");
    }
    if h.sim_sha == [0; 32] {
        return Some("sim_sha not set");
    }
    if h.scene_sha == [0; 32] {
        return Some("scene_sha not set");
    }
    match CueAnchor::Frame(h.frame_index).pts_90k(h.fps.num(), h.fps.den(), None) {
        Ok(pts) if pts == h.pts_90k => None,
        Ok(_) => Some("pts_90k does not follow from frame_index and fps"),
        Err(_) => Some("frame clock overflows u64"),
    }
}

/// Maximum allowed magnitude (`2^16`) of any camera-relative `f32` coordinate in a packet.
pub const MAX_CAMERA_RELATIVE_COORD: f32 = 65_536.0;

/// Subtract `camera_eye` from `world` in `f64` before casting to camera-relative `f32`.
#[must_use]
pub fn camera_relative_point(world: [f64; 3], camera_eye: [f64; 3]) -> [f32; 3] {
    [
        (world[0] - camera_eye[0]) as f32,
        (world[1] - camera_eye[1]) as f32,
        (world[2] - camera_eye[2]) as f32,
    ]
}

/// Convert a column-major 4x4 world transform to camera-relative `f32`, subtracting
/// `camera_eye` from translation indices `12..=14` in `f64` before casting to `f32`.
#[must_use]
pub fn camera_relative_transform(world: [f64; 16], camera_eye: [f64; 3]) -> [f32; 16] {
    let mut out = [0.0_f32; 16];
    for i in 0..16 {
        out[i] = match i {
            12 => (world[12] - camera_eye[0]) as f32,
            13 => (world[13] - camera_eye[1]) as f32,
            14 => (world[14] - camera_eye[2]) as f32,
            _ => world[i] as f32,
        };
    }
    out
}

/// Perspective or orthographic camera rig for Stage A 3D rendering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraRig {
    /// Camera-relative eye position (typically `[0.0, 0.0, 0.0]`, magnitude `<= 65536.0`).
    pub eye: [f32; 3],
    /// Camera-relative look-at target position (magnitude `<= 65536.0`).
    pub target: [f32; 3],
    /// Camera up vector (magnitude `<= 65536.0`).
    pub up: [f32; 3],
    /// Vertical field of view in radians; must be in `(0, pi)`.
    pub fov_y_rad: f32,
    /// Near clipping plane distance; must be finite and `> 0.0`.
    pub near: f32,
    /// Far clipping plane distance; must be finite and `> near`.
    pub far: f32,
    /// Zoom factor; must be finite and `> 0.0`.
    pub zoom: f32,
}

impl CameraRig {
    /// Construct a camera-relative `CameraRig` from world-space `f64` `eye` and `target`.
    /// Subtracting `eye` in `f64` before casting to `f32` sets `eye` to `[0.0, 0.0, 0.0]`.
    #[must_use]
    pub fn from_world(eye_world: [f64; 3], target_world: [f64; 3], base: Self) -> Self {
        Self {
            eye: camera_relative_point(eye_world, eye_world),
            target: camera_relative_point(target_world, eye_world),
            ..base
        }
    }
}

impl Default for CameraRig {
    fn default() -> Self {
        Self {
            eye: [0.0, 2.0, 5.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_rad: core::f32::consts::FRAC_PI_4, // 45 degrees
            near: 0.1,
            far: 1000.0,
            zoom: 1.0,
        }
    }
}

/// Identifier selecting a studio lighting preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LightingRigId(pub u16);

impl LightingRigId {
    /// Neutral flat UI lighting (no 3D shading).
    pub const FLAT_UI: Self = Self(0);
    /// Single-key studio lighting rig.
    pub const STUDIO_KEY: Self = Self(1);
    /// Classic three-point key/fill/rim studio rig.
    pub const THREE_POINT: Self = Self(2);
}

/// Instanced 3D PBR draw item (Stage A linear HDR).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Instance3d {
    /// Mesh asset index.
    pub mesh_id: u32,
    /// Material asset index.
    pub material_id: u32,
    /// Column-major 4x4 model-to-world transform.
    pub transform: [f32; 16],
    /// Linear base albedo color.
    pub base_color: RgbaLinear,
    /// Metallic factor in `[0.0, 1.0]`.
    pub metallic: f32,
    /// Perceptual roughness in `[0.04, 1.0]`.
    pub roughness: f32,
}

impl Instance3d {
    /// Set `transform` from a world-space `f64` matrix by subtracting `camera_eye` in `f64`
    /// before casting to camera-relative `f32`.
    #[must_use]
    pub fn from_world_transform(mut self, world: [f64; 16], camera_eye: [f64; 3]) -> Self {
        self.transform = camera_relative_transform(world, camera_eye);
        self
    }
}

/// Analytical light source kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightKind {
    /// Infinite directional light.
    Directional,
    /// Isotropic point light.
    Point,
    /// Cone spotlight.
    Spot,
}

/// Scene light source (Stage A linear HDR).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Light {
    /// Light source type.
    pub kind: LightKind,
    /// World-space position (unused for directional lights).
    pub position: [f32; 3],
    /// World-space direction; must be finite and non-zero (it need not be unit length,
    /// renderers normalize it).
    pub direction: [f32; 3],
    /// Linear emission color.
    pub color: RgbaLinear,
    /// Radiant intensity multiplier; must be finite and `>= 0.0`.
    pub intensity: f32,
}

impl Light {
    /// Set `position` from a world-space `f64` coordinate by subtracting `camera_eye` in `f64`
    /// before casting to camera-relative `f32`.
    #[must_use]
    pub fn from_world_position(mut self, world: [f64; 3], camera_eye: [f64; 3]) -> Self {
        self.position = camera_relative_point(world, camera_eye);
        self
    }
}

/// 2D primitive shape kind (Stage C post-tone-map UI).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape2d {
    /// Axis-aligned filled rectangle.
    Rect,
    /// Rounded rectangle with corner radius in pixels.
    RoundedRect {
        /// Corner radius in pixels; must be finite and `>= 0.0`.
        radius: f32,
    },
    /// Filled ellipse/circle inscribed in `rect`.
    Circle,
    /// Stroked line segment from `(rect.x, rect.y)` to `(x2, y2)`.
    Line {
        /// End X coordinate in pixels.
        x2: f32,
        /// End Y coordinate in pixels.
        y2: f32,
        /// Stroke width in pixels; must meet [`BroadcastSafeZones::min_stroke_px`].
        stroke_px: f32,
    },
}

/// Instanced 2D UI primitive (Stage C post-tone-map).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Instance2d {
    /// Bounding rectangle in pixel coordinates.
    pub rect: Rect2d,
    /// Primitive shape variant.
    pub shape: Shape2d,
    /// Linear premultiplied color; each of `r`, `g`, `b` must be `<= a`.
    pub color: RgbaLinear,
    /// Draw order (higher draws on top).
    pub z_order: i16,
}

/// Vector path command stored in flat `ScenePacketArena::path_ops`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathOp {
    /// Move current pen position.
    MoveTo(f32, f32),
    /// Line segment to `(x, y)`.
    LineTo(f32, f32),
    /// Quadratic Bezier curve to `(x, y)` via control point `(cx, cy)`.
    QuadTo(f32, f32, f32, f32),
    /// Close the current subpath.
    Close,
}

/// Indexed vector path batch referencing `ScenePacketRef::path_ops`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathBatch {
    /// Starting index into `path_ops`.
    pub start_op: u32,
    /// Number of operations in this batch.
    pub op_count: u32,
    /// Stroke width in pixels; must meet [`BroadcastSafeZones::min_stroke_px`].
    pub stroke_px: f32,
    /// Stroke linear premultiplied color; each of `r`, `g`, `b` must be `<= a`.
    pub stroke_color: RgbaLinear,
    /// Optional fill linear premultiplied color; each of `r`, `g`, `b` must be `<= a`.
    pub fill_color: Option<RgbaLinear>,
}

/// Indexed UTF-8 text run referencing `ScenePacketRef::text_bytes`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextRun {
    /// Baseline left X coordinate in pixels.
    pub x: f32,
    /// Baseline Y coordinate in pixels.
    pub y: f32,
    /// Font size in pixels; must meet [`BroadcastSafeZones::min_text_px`].
    pub size_px: f32,
    /// Text linear premultiplied color; each of `r`, `g`, `b` must be `<= a`.
    pub color: RgbaLinear,
    /// `true` for monospace telemetry font, `false` for body sans.
    pub monospace: bool,
    /// Byte offset into `ScenePacketRef::text_bytes`.
    pub text_offset: u32,
    /// Byte length in `ScenePacketRef::text_bytes`.
    pub text_len: u32,
}

/// Broadcast-safe HUD overlay card (Stage C post-tone-map).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudItem {
    /// HUD card rectangle in pixel coordinates; must lie inside title-safe and above the
    /// bottom player reserve.
    pub rect: Rect2d,
    /// Background fill linear premultiplied color; each of `r`, `g`, `b` must be `<= a`.
    pub bg_color: RgbaLinear,
    /// Border stroke linear premultiplied color; each of `r`, `g`, `b` must be `<= a`.
    pub border_color: RgbaLinear,
    /// Border stroke width in pixels: `0.0` (no border) or at least
    /// [`BroadcastSafeZones::min_stroke_px`].
    pub border_px: f32,
    /// Optional index into `ScenePacketRef::text_runs`; must be in range.
    pub label_run: Option<u32>,
}

/// Reusable arena backing `ScenePacketRef`; capacity survives [`Self::clear`].
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ScenePacketArena {
    /// Flat 3D PBR instances.
    pub instances_3d: Vec<Instance3d>,
    /// Asset digest table mapping `mesh_id` and `material_id` to `.glb` SHA-256 digests.
    pub asset_table: Vec<AssetDigestEntry>,
    /// Flat scene lights.
    pub lights: Vec<Light>,
    /// Flat 2D UI instances.
    pub instances_2d: Vec<Instance2d>,
    /// Flat vector path operations.
    pub path_ops: Vec<PathOp>,
    /// Flat vector path batches.
    pub path_batches: Vec<PathBatch>,
    /// Packed UTF-8 text storage for all `text_runs`.
    pub text_bytes: Vec<u8>,
    /// Flat text runs.
    pub text_runs: Vec<TextRun>,
    /// Glyph box per text run (the TextManifest), in the same order as `text_runs`.
    pub text_boxes: Vec<Rect2d>,
    /// Flat HUD overlay items.
    pub hud_layer: Vec<HudItem>,
}

impl ScenePacketArena {
    /// Create an empty arena.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocate arena capacities. Frames that stay within them append without allocating.
    pub fn with_capacity(
        instances_3d: usize,
        lights: usize,
        instances_2d: usize,
        path_ops: usize,
        text_bytes: usize,
        hud_items: usize,
    ) -> Self {
        Self {
            instances_3d: Vec::with_capacity(instances_3d),
            asset_table: Vec::with_capacity(instances_3d * 2 + 2),
            lights: Vec::with_capacity(lights),
            instances_2d: Vec::with_capacity(instances_2d),
            path_ops: Vec::with_capacity(path_ops),
            path_batches: Vec::with_capacity(path_ops / 4 + 1),
            text_bytes: Vec::with_capacity(text_bytes),
            text_runs: Vec::with_capacity(hud_items + 8),
            text_boxes: Vec::with_capacity(hud_items + 8),
            hud_layer: Vec::with_capacity(hud_items),
        }
    }

    /// Clear all frame buffers while retaining allocated capacities.
    pub fn clear(&mut self) {
        self.instances_3d.clear();
        self.asset_table.clear();
        self.lights.clear();
        self.instances_2d.clear();
        self.path_ops.clear();
        self.path_batches.clear();
        self.text_bytes.clear();
        self.text_runs.clear();
        self.text_boxes.clear();
        self.hud_layer.clear();
    }

    /// Append an asset digest entry mapping `id` of `kind` to its `.glb` SHA-256 digest.
    pub fn push_asset(&mut self, kind: AssetKind, id: u32, glb_sha256: [u8; 32]) {
        self.asset_table.push(AssetDigestEntry {
            kind,
            id,
            glb_sha256,
        });
    }

    /// Append the glyph box of the next text run. Box `n` belongs to run `n`; the validator
    /// refuses a run without a box and a box without a run.
    pub fn push_text_box(&mut self, rect: Rect2d) {
        self.text_boxes.push(rect);
    }

    /// Append a UTF-8 text run and return its index in `text_runs`.
    ///
    /// # Errors
    ///
    /// [`PacketError::IndexOverflow`] if the byte offset, the end offset or the run index would
    /// not fit `u32`; the arena is left unchanged.
    pub fn push_text_run(
        &mut self,
        x: f32,
        y: f32,
        size_px: f32,
        color: RgbaLinear,
        monospace: bool,
        text: &str,
    ) -> Result<u32, PacketError> {
        let run = TextRun {
            x,
            y,
            size_px,
            color,
            monospace,
            text_offset: 0,
            text_len: 0,
        };
        self.push_text_run_at(self.text_bytes.len(), self.text_runs.len(), run, text)
    }

    /// [`Self::push_text_run`] with the current `text_bytes` and `text_runs` lengths passed in,
    /// so a test can drive the `u32` bound check without allocating 4 GiB. Every caller outside
    /// tests passes the arena's real lengths. The check runs before any mutation.
    pub(crate) fn push_text_run_at(
        &mut self,
        bytes_len: usize,
        runs_len: usize,
        mut run: TextRun,
        text: &str,
    ) -> Result<u32, PacketError> {
        let span = append_span(bytes_len, text.len(), runs_len)?;
        run.text_offset = span.offset;
        run.text_len = span.len;
        self.text_bytes.extend_from_slice(text.as_bytes());
        self.text_runs.push(run);
        Ok(span.index)
    }

    /// Append a vector path batch from a slice of `PathOp`s and return its index.
    ///
    /// # Errors
    ///
    /// [`PacketError::IndexOverflow`] if the op offset, the end offset or the batch index would
    /// not fit `u32`; the arena is left unchanged.
    pub fn push_path_batch(
        &mut self,
        ops: &[PathOp],
        stroke_px: f32,
        stroke_color: RgbaLinear,
        fill_color: Option<RgbaLinear>,
    ) -> Result<u32, PacketError> {
        let batch = PathBatch {
            start_op: 0,
            op_count: 0,
            stroke_px,
            stroke_color,
            fill_color,
        };
        self.push_path_batch_at(self.path_ops.len(), self.path_batches.len(), batch, ops)
    }

    /// [`Self::push_path_batch`] with the current `path_ops` and `path_batches` lengths passed
    /// in, so a test can drive the `u32` bound check without allocating. Every caller outside
    /// tests passes the arena's real lengths. The check runs before any mutation.
    pub(crate) fn push_path_batch_at(
        &mut self,
        ops_len: usize,
        batches_len: usize,
        mut batch: PathBatch,
        ops: &[PathOp],
    ) -> Result<u32, PacketError> {
        let span = append_span(ops_len, ops.len(), batches_len)?;
        batch.start_op = span.offset;
        batch.op_count = span.len;
        self.path_ops.extend_from_slice(ops);
        self.path_batches.push(batch);
        Ok(span.index)
    }

    /// Finalize an immutable borrowed `ScenePacketRef` from the arena's current buffers.
    pub fn finish(
        &self,
        header: PacketHeader,
        camera: CameraRig,
        lighting_rig: LightingRigId,
    ) -> ScenePacketRef<'_> {
        ScenePacketRef {
            header,
            camera,
            lighting_rig,
            instances_3d: &self.instances_3d,
            asset_table: &self.asset_table,
            lights: &self.lights,
            instances_2d: &self.instances_2d,
            path_ops: &self.path_ops,
            path_batches: &self.path_batches,
            text_bytes: &self.text_bytes,
            text_runs: &self.text_runs,
            text_boxes: &self.text_boxes,
            hud_layer: &self.hud_layer,
        }
    }
}

/// Immutable borrowed scene packet handed from a scene to a renderer.
#[derive(Debug, Clone, Copy)]
pub struct ScenePacketRef<'a> {
    /// Frame metadata header.
    pub header: PacketHeader,
    /// Active 3D camera rig.
    pub camera: CameraRig,
    /// Selected studio lighting rig preset.
    pub lighting_rig: LightingRigId,
    /// Stage A 3D PBR instances.
    pub instances_3d: &'a [Instance3d],
    /// Asset table mapping `mesh_id` and `material_id` to `.glb` SHA-256 digests.
    pub asset_table: &'a [AssetDigestEntry],
    /// Stage A scene lights.
    pub lights: &'a [Light],
    /// Stage C 2D UI instances.
    pub instances_2d: &'a [Instance2d],
    /// Flat path operations referenced by `path_batches`.
    pub path_ops: &'a [PathOp],
    /// Stage C vector path batches.
    pub path_batches: &'a [PathBatch],
    /// Packed UTF-8 text buffer referenced by `text_runs`.
    pub text_bytes: &'a [u8],
    /// Stage C text runs.
    pub text_runs: &'a [TextRun],
    /// Glyph box per text run, same order as `text_runs`.
    pub text_boxes: &'a [Rect2d],
    /// Stage C broadcast-safe HUD layer.
    pub hud_layer: &'a [HudItem],
}

impl<'a> ScenePacketRef<'a> {
    /// Resolve a `TextRun` back to its borrowed UTF-8 `&str`.
    pub fn text_str(&self, run: &TextRun) -> Option<&'a str> {
        let start = run.text_offset as usize;
        let end = start.checked_add(run.text_len as usize)?;
        let slice = self.text_bytes.get(start..end)?;
        core::str::from_utf8(slice).ok()
    }

    /// Resolve an asset `id` of `kind` through `asset_table` to its unique non-zero `.glb` SHA-256 digest.
    pub fn resolve_asset(&self, kind: AssetKind, id: u32) -> Result<[u8; 32], PacketError> {
        let mut found: Option<(usize, [u8; 32])> = None;
        for (index, entry) in self.asset_table.iter().enumerate() {
            if entry.kind == kind && entry.id == id {
                if found.is_some() {
                    return Err(asset_err(kind, id, index, "duplicate asset id"));
                }
                found = Some((index, entry.glb_sha256));
            }
        }
        let rule = if kind == AssetKind::Mesh {
            "unresolved mesh_id"
        } else {
            "unresolved material_id"
        };
        let (index, digest) = found.ok_or(asset_err(kind, id, 0, rule))?;
        (digest != [0; 32])
            .then_some(digest)
            .ok_or_else(|| asset_err(kind, id, index, "glb_sha256 not set"))
    }

    /// Resolve `mesh_id` through `asset_table` to its `.glb` SHA-256 digest.
    pub fn resolve_mesh(&self, mesh_id: u32) -> Result<[u8; 32], PacketError> {
        self.resolve_asset(AssetKind::Mesh, mesh_id)
    }

    /// Resolve `material_id` through `asset_table` to its `.glb` SHA-256 digest.
    pub fn resolve_material(&self, material_id: u32) -> Result<[u8; 32], PacketError> {
        self.resolve_asset(AssetKind::Material, material_id)
    }

    /// Resolve a `PathBatch` back to its slice of `PathOp`s.
    pub fn batch_ops(&self, batch: &PathBatch) -> Option<&'a [PathOp]> {
        let start = batch.start_op as usize;
        let end = start.checked_add(batch.op_count as usize)?;
        self.path_ops.get(start..end)
    }

    /// Check every rule written on the packet's types against the target `zones`.
    ///
    /// Header resolution must equal `zones`; `sim_sha` and `scene_sha` must be set (not all
    /// zero); `pts_90k` must equal the frame clock's PTS for `frame_index` at `fps`. Colors: finite, non-negative RGB, alpha in
    /// `[0, 1]`; Stage C colors (2D instances, path batches, text runs, HUD items) are also
    /// premultiplied, each RGB channel `<= alpha`. Camera: finite vectors, non-zero `up`,
    /// `eye != target`, `fov_y_rad` in `(0, pi)`, `0 < near < far`, finite `zoom > 0`. 3D instances: finite transform, metallic
    /// in `[0, 1]`, roughness in `[0.04, 1]`. Lights: finite position, finite non-zero
    /// direction, finite intensity `>= 0`. 2D instances: valid rect, finite non-negative radius,
    /// finite line end and stroke floor. Path batches: in-range ops with finite coordinates,
    /// stroke floor. Text runs: in-range UTF-8, finite position, size floor. HUD items: inside
    /// title-safe and above the bottom reserve, border `0` or at the stroke floor, in-range
    /// label.
    ///
    /// # Errors
    ///
    /// The first [`PacketError::Invalid`] found, in the order listed above.
    pub fn validate(&self, zones: &BroadcastSafeZones) -> Result<(), PacketError> {
        if self.header.width != zones.width() || self.header.height != zones.height() {
            return Err(PacketError::Invalid {
                item: PacketItem::Header,
                index: 0,
                rule: "resolution differs from safe zones",
            });
        }
        if let Some(rule) = header_rule(&self.header) {
            return Err(PacketError::Invalid {
                item: PacketItem::Header,
                index: 0,
                rule,
            });
        }
        first_invalid(
            PacketItem::Camera,
            core::slice::from_ref(&self.camera),
            camera_rule,
        )?;
        first_invalid(PacketItem::Instance3d, self.instances_3d, instance_3d_rule)?;
        self.validate_assets()?;
        first_invalid(PacketItem::Light, self.lights, light_rule)?;
        first_invalid(PacketItem::Instance2d, self.instances_2d, |i| {
            instance_2d_rule(i, zones)
        })?;
        first_invalid(PacketItem::PathBatch, self.path_batches, |b| {
            self.path_batch_rule(b, zones)
        })?;
        first_invalid(PacketItem::TextRun, self.text_runs, |r| {
            self.text_run_rule(r, zones)
        })?;
        self.validate_text_boxes()?;
        first_invalid(PacketItem::HudItem, self.hud_layer, |h| {
            self.hud_rule(h, zones)
        })
    }

    /// Asset table rule: non-zero digests, unique `(kind, id)`, and every `Instance3d` resolves.
    fn validate_assets(&self) -> Result<(), PacketError> {
        for e in self.asset_table {
            self.resolve_asset(e.kind, e.id)?;
        }
        for (index, inst) in self.instances_3d.iter().enumerate() {
            for (kind, id) in [
                (AssetKind::Mesh, inst.mesh_id),
                (AssetKind::Material, inst.material_id),
            ] {
                if let Err(PacketError::Asset { rule, .. }) = self.resolve_asset(kind, id) {
                    return Err(asset_err(kind, id, index, rule));
                }
            }
        }
        Ok(())
    }

    /// TextManifest rule: one box per run, each finite with width and height above zero.
    /// A run without a box, or a box past the last run, is refused by index.
    fn validate_text_boxes(&self) -> Result<(), PacketError> {
        for index in 0..self.text_runs.len() {
            let rule = match self.text_boxes.get(index) {
                None => "no glyph box for run",
                Some(b) if !text_box_is_valid(*b) => "glyph box not finite or not positive",
                Some(_) => continue,
            };
            return Err(PacketError::Invalid {
                item: PacketItem::TextRun,
                index,
                rule,
            });
        }
        if self.text_boxes.len() > self.text_runs.len() {
            return Err(PacketError::Invalid {
                item: PacketItem::TextRun,
                index: self.text_runs.len(),
                rule: "glyph box without a text run",
            });
        }
        Ok(())
    }

    fn path_batch_rule(&self, b: &PathBatch, z: &BroadcastSafeZones) -> Option<&'static str> {
        let Some(ops) = self.batch_ops(b) else {
            return Some("op range out of bounds");
        };
        if !ops.iter().all(path_op_is_finite) {
            return Some("non-finite path coordinate");
        }
        if !z.validate_stroke_px(b.stroke_px) {
            return Some("stroke below 4:2:0 floor");
        }
        stage_c_color_rule(b.stroke_color).or_else(|| b.fill_color.and_then(stage_c_color_rule))
    }

    fn text_run_rule(&self, r: &TextRun, z: &BroadcastSafeZones) -> Option<&'static str> {
        if self.text_str(r).is_none() {
            return Some("text range out of bounds or not UTF-8");
        }
        if !r.x.is_finite() || !r.y.is_finite() {
            return Some("non-finite position");
        }
        if !z.validate_text_px(r.size_px, r.monospace) {
            return Some("text below size floor");
        }
        stage_c_color_rule(r.color)
    }

    fn hud_rule(&self, h: &HudItem, z: &BroadcastSafeZones) -> Option<&'static str> {
        if !z.contains_title(h.rect) {
            return Some("outside title-safe");
        }
        if !z.respects_bottom_reserve(h.rect) {
            return Some("inside bottom player reserve");
        }
        if !(h.border_px == 0.0 || z.validate_stroke_px(h.border_px)) {
            return Some("border below 4:2:0 floor");
        }
        if let Some(rule) =
            stage_c_color_rule(h.bg_color).or_else(|| stage_c_color_rule(h.border_color))
        {
            return Some(rule);
        }
        if let Some(label) = h.label_run {
            if usize::try_from(label)
                .ok()
                .is_none_or(|l| l >= self.text_runs.len())
            {
                return Some("label_run out of range");
            }
        }
        None
    }
}

#[inline]
pub(crate) const fn asset_err(
    kind: AssetKind,
    id: u32,
    index: usize,
    rule: &'static str,
) -> PacketError {
    PacketError::Asset {
        kind,
        id,
        index,
        rule,
    }
}

/// The first element of `items` that breaks a rule, as [`PacketError::Invalid`].
fn first_invalid<T>(
    item: PacketItem,
    items: &[T],
    rule: impl Fn(&T) -> Option<&'static str>,
) -> Result<(), PacketError> {
    match items
        .iter()
        .enumerate()
        .find_map(|(i, t)| rule(t).map(|r| (i, r)))
    {
        Some((index, rule)) => Err(PacketError::Invalid { item, index, rule }),
        None => Ok(()),
    }
}

#[inline]
pub(crate) fn to_u32(n: usize) -> Result<u32, PacketError> {
    u32::try_from(n).map_err(|_| PacketError::IndexOverflow)
}

/// `u32` offsets for appending `add` elements to a flat buffer holding `cur` elements, plus
/// one record at position `count` of the list that indexes the buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AppendSpan {
    /// Start offset of the appended elements (`cur`).
    pub(crate) offset: u32,
    /// Number of appended elements (`add`).
    pub(crate) len: u32,
    /// Index of the new record (`count`).
    pub(crate) index: u32,
}

/// The bound check shared by the arena appends.
///
/// # Errors
///
/// [`PacketError::IndexOverflow`] if `cur`, `add`, `cur + add` or `count` does not fit `u32`.
pub(crate) fn append_span(cur: usize, add: usize, count: usize) -> Result<AppendSpan, PacketError> {
    let offset = to_u32(cur)?;
    let len = to_u32(add)?;
    offset.checked_add(len).ok_or(PacketError::IndexOverflow)?;
    let index = to_u32(count)?;
    Ok(AppendSpan { offset, len, index })
}

#[inline]
fn color_is_valid(c: RgbaLinear) -> bool {
    [c.r, c.g, c.b].iter().all(|v| v.is_finite() && *v >= 0.0) && (0.0..=1.0).contains(&c.a)
}

/// The rule a Stage C color breaks, if any: `"invalid color"` when it fails
/// [`color_is_valid`], `"non-premultiplied color"` when a channel of `r`, `g`, `b` exceeds `a`.
///
/// A straight color such as `(1, 1, 1, 0.5)` is not premultiplied: [`crate::raster::over_linear`]
/// would add the full `1.0` on top of half the destination, over-brightening the composite.
#[inline]
pub(crate) fn stage_c_color_rule(c: RgbaLinear) -> Option<&'static str> {
    if !color_is_valid(c) {
        Some("invalid color")
    } else if c.r > c.a || c.g > c.a || c.b > c.a {
        Some("non-premultiplied color")
    } else {
        None
    }
}

/// A glyph box is usable when all four fields are finite and its width and height are above zero.
#[inline]
fn text_box_is_valid(b: Rect2d) -> bool {
    b.x.is_finite()
        && b.y.is_finite()
        && b.w.is_finite()
        && b.h.is_finite()
        && b.w > 0.0
        && b.h > 0.0
}

#[inline]
fn vec3_finite(v: [f32; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

#[inline]
fn vec3_nonzero(v: [f32; 3]) -> bool {
    v.iter().any(|c| *c != 0.0)
}

fn path_op_is_finite(op: &PathOp) -> bool {
    match *op {
        PathOp::MoveTo(x, y) | PathOp::LineTo(x, y) => x.is_finite() && y.is_finite(),
        PathOp::QuadTo(cx, cy, x, y) => [cx, cy, x, y].iter().all(|v| v.is_finite()),
        PathOp::Close => true,
    }
}

#[inline]
fn coords_within_bound(coords: &[f32]) -> bool {
    coords
        .iter()
        .all(|v| (-MAX_CAMERA_RELATIVE_COORD..=MAX_CAMERA_RELATIVE_COORD).contains(v))
}

#[inline]
fn camera_vec_rule(c: &CameraRig) -> Option<&'static str> {
    let vecs = [c.eye, c.target, c.up];
    if !vecs.iter().all(|v| vec3_finite(*v)) {
        Some("non-finite camera vector")
    } else if !vecs.iter().all(|v| coords_within_bound(v)) {
        Some("camera-relative coordinate exceeds 65536")
    } else {
        None
    }
}

fn camera_rule(c: &CameraRig) -> Option<&'static str> {
    if let Some(rule) = camera_vec_rule(c) {
        return Some(rule);
    }
    if !vec3_nonzero(c.up) {
        return Some("zero up vector");
    }
    if c.eye == c.target {
        return Some("eye equals target");
    }
    if !(c.fov_y_rad > 0.0 && c.fov_y_rad < core::f32::consts::PI) {
        return Some("fov_y_rad outside (0, pi)");
    }
    if !(c.near.is_finite() && c.far.is_finite() && c.near > 0.0 && c.far > c.near) {
        return Some("near/far not 0 < near < far");
    }
    if !(c.zoom.is_finite() && c.zoom > 0.0) {
        return Some("zoom not finite and > 0");
    }
    None
}

fn instance_3d_rule(i: &Instance3d) -> Option<&'static str> {
    if !i.transform.iter().all(|v| v.is_finite()) {
        return Some("non-finite transform");
    }
    if !coords_within_bound(&i.transform) {
        return Some("camera-relative coordinate exceeds 65536");
    }
    if !color_is_valid(i.base_color) {
        return Some("invalid color");
    }
    if !(0.0..=1.0).contains(&i.metallic) {
        return Some("metallic outside [0, 1]");
    }
    if !(0.04..=1.0).contains(&i.roughness) {
        return Some("roughness outside [0.04, 1]");
    }
    None
}

fn light_rule(l: &Light) -> Option<&'static str> {
    if !vec3_finite(l.position) {
        return Some("non-finite position");
    }
    if !coords_within_bound(&l.position) {
        return Some("camera-relative coordinate exceeds 65536");
    }
    if !vec3_finite(l.direction) || !vec3_nonzero(l.direction) {
        return Some("direction not finite and non-zero");
    }
    if !(l.intensity.is_finite() && l.intensity >= 0.0) {
        return Some("intensity not finite and >= 0");
    }
    if !color_is_valid(l.color) {
        return Some("invalid color");
    }
    None
}

fn instance_2d_rule(i: &Instance2d, z: &BroadcastSafeZones) -> Option<&'static str> {
    if !rect_is_valid(i.rect) {
        return Some("invalid rect");
    }
    if let Some(rule) = shape_2d_rule(i.shape, z) {
        return Some(rule);
    }
    stage_c_color_rule(i.color)
}

fn shape_2d_rule(shape: Shape2d, z: &BroadcastSafeZones) -> Option<&'static str> {
    match shape {
        Shape2d::Rect | Shape2d::Circle => None,
        Shape2d::RoundedRect { radius } => {
            (!(radius.is_finite() && radius >= 0.0)).then_some("radius not finite and >= 0")
        }
        Shape2d::Line { x2, y2, stroke_px } => {
            if !x2.is_finite() || !y2.is_finite() {
                Some("non-finite line end")
            } else if !z.validate_stroke_px(stroke_px) {
                Some("stroke below 4:2:0 floor")
            } else {
                None
            }
        }
    }
}
