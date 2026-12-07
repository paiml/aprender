//! Immutable, zero-allocation-per-frame `ScenePacket` IR and `ScenePacketArena`.

use alloc::vec::Vec;

use crate::scene::SceneKind;

/// Linear Rec.709 / sRGB RGBA color (premultiplied when used in compositing).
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
}

/// Perspective or orthographic camera rig for Stage A 3D rendering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraRig {
    /// Camera world-space eye position.
    pub eye: [f32; 3],
    /// Camera look-at target position.
    pub target: [f32; 3],
    /// Camera up vector.
    pub up: [f32; 3],
    /// Vertical field of view in radians.
    pub fov_y_rad: f32,
    /// Near clipping plane distance.
    pub near: f32,
    /// Far clipping plane distance.
    pub far: f32,
    /// Positive zoom factor (`> 0.0`).
    pub zoom: f32,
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
    /// Normalized world-space direction.
    pub direction: [f32; 3],
    /// Linear emission color.
    pub color: RgbaLinear,
    /// Radiant intensity multiplier.
    pub intensity: f32,
}

/// 2D primitive shape kind (Stage C post-tone-map UI).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape2d {
    /// Axis-aligned filled rectangle.
    Rect,
    /// Rounded rectangle with corner radius in pixels.
    RoundedRect {
        /// Corner radius in pixels.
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
        /// Stroke width in pixels (must satisfy 4:2:0 floor).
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
    /// Linear premultiplied color.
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
    /// Stroke width in pixels.
    pub stroke_px: f32,
    /// Stroke linear color.
    pub stroke_color: RgbaLinear,
    /// Optional fill linear color.
    pub fill_color: Option<RgbaLinear>,
}

/// Indexed UTF-8 text run referencing `ScenePacketRef::text_bytes`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextRun {
    /// Baseline left X coordinate in pixels.
    pub x: f32,
    /// Baseline Y coordinate in pixels.
    pub y: f32,
    /// Font size in pixels.
    pub size_px: f32,
    /// Text linear color.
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
    /// HUD card rectangle in pixel coordinates.
    pub rect: Rect2d,
    /// Background fill linear color.
    pub bg_color: RgbaLinear,
    /// Border stroke linear color.
    pub border_color: RgbaLinear,
    /// Border stroke width in pixels.
    pub border_px: f32,
    /// Optional index into `ScenePacketRef::text_runs`.
    pub label_run: Option<u32>,
}

/// Reusable, pre-allocated arena backing `ScenePacketRef` with zero per-frame heap allocations.
#[derive(Debug, Default, Clone)]
pub struct ScenePacketArena {
    /// Flat 3D PBR instances.
    pub instances_3d: Vec<Instance3d>,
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
    /// Flat HUD overlay items.
    pub hud_layer: Vec<HudItem>,
}

impl ScenePacketArena {
    /// Create an empty arena.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocate arena capacities so steady-state frame extraction performs zero allocations.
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
            lights: Vec::with_capacity(lights),
            instances_2d: Vec::with_capacity(instances_2d),
            path_ops: Vec::with_capacity(path_ops),
            path_batches: Vec::with_capacity(path_ops / 4 + 1),
            text_bytes: Vec::with_capacity(text_bytes),
            text_runs: Vec::with_capacity(hud_items + 8),
            hud_layer: Vec::with_capacity(hud_items),
        }
    }

    /// Clear all frame buffers while retaining allocated capacities.
    pub fn clear(&mut self) {
        self.instances_3d.clear();
        self.lights.clear();
        self.instances_2d.clear();
        self.path_ops.clear();
        self.path_batches.clear();
        self.text_bytes.clear();
        self.text_runs.clear();
        self.hud_layer.clear();
    }

    /// Append a UTF-8 text run and return its index in `text_runs`.
    pub fn push_text_run(
        &mut self,
        x: f32,
        y: f32,
        size_px: f32,
        color: RgbaLinear,
        monospace: bool,
        text: &str,
    ) -> u32 {
        let text_offset = self.text_bytes.len() as u32;
        self.text_bytes.extend_from_slice(text.as_bytes());
        let text_len = text.len() as u32;
        let idx = self.text_runs.len() as u32;
        self.text_runs.push(TextRun {
            x,
            y,
            size_px,
            color,
            monospace,
            text_offset,
            text_len,
        });
        idx
    }

    /// Append a vector path batch from a slice of `PathOp`s and return its index.
    pub fn push_path_batch(
        &mut self,
        ops: &[PathOp],
        stroke_px: f32,
        stroke_color: RgbaLinear,
        fill_color: Option<RgbaLinear>,
    ) -> u32 {
        let start_op = self.path_ops.len() as u32;
        self.path_ops.extend_from_slice(ops);
        let op_count = ops.len() as u32;
        let idx = self.path_batches.len() as u32;
        self.path_batches.push(PathBatch {
            start_op,
            op_count,
            stroke_px,
            stroke_color,
            fill_color,
        });
        idx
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
            lights: &self.lights,
            instances_2d: &self.instances_2d,
            path_ops: &self.path_ops,
            path_batches: &self.path_batches,
            text_bytes: &self.text_bytes,
            text_runs: &self.text_runs,
            hud_layer: &self.hud_layer,
        }
    }
}

/// Immutable borrowed scene packet consumed by any `RenderDelegate`.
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

    /// Resolve a `PathBatch` back to its slice of `PathOp`s.
    pub fn batch_ops(&self, batch: &PathBatch) -> Option<&'a [PathOp]> {
        let start = batch.start_op as usize;
        let end = start.checked_add(batch.op_count as usize)?;
        self.path_ops.get(start..end)
    }
}
