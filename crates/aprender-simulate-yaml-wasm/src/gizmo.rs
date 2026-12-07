//! Classic Maya Q/W/E/R Gizmos, Mobile Interaction Pill, Dual-Mode Editing, and Undo Stack.
//!
//! Pure-Rust, zero `unwrap()`, `libm`-deterministic math for both 2D and 3D
//! gizmo hit-testing and direct manipulation.

use crate::maya_camera::{canon_zero, clamp_f64, dot3, Ray3D};

/// Fixed ring capacity for the `Ctrl+Z` undo stack.
pub const UNDO_CAPACITY: usize = 64;
/// Minimum positive scale clamp during `R` (Scale) drag.
pub const MIN_SCALE: f64 = 0.05;
/// Maximum positive scale clamp during `R` (Scale) drag.
pub const MAX_SCALE: f64 = 100.0;

/// Maya transform tool mode (`Q` Select, `W` Translate, `E` Rotate, `R` Scale).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoMode {
    Select,
    Translate,
    Rotate,
    Scale,
}

impl GizmoMode {
    /// Map keyboard hotkey or `data-sim-gizmo` token to a `GizmoMode`.
    #[must_use]
    pub fn from_hotkey(key: &str) -> Option<Self> {
        match key {
            "q" | "Q" | "select" => Some(Self::Select),
            "w" | "W" | "translate" => Some(Self::Translate),
            "e" | "E" | "rotate" => Some(Self::Rotate),
            "r" | "R" | "scale" => Some(Self::Scale),
            _ => None,
        }
    }

    /// Canonical lowercase attribute value for `data-sim-gizmo`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Select => "select",
            Self::Translate => "translate",
            Self::Rotate => "rotate",
            Self::Scale => "scale",
        }
    }
}

/// Active gizmo handle axis or plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoAxis {
    None,
    X,
    Y,
    Z,
    XY,
}

impl GizmoAxis {
    /// Unit direction vector for single-axis handles.
    #[must_use]
    pub fn unit_dir(self) -> Option<[f64; 3]> {
        match self {
            Self::X => Some([1.0, 0.0, 0.0]),
            Self::Y => Some([0.0, 1.0, 0.0]),
            Self::Z => Some([0.0, 0.0, 1.0]),
            Self::None | Self::XY => None,
        }
    }
}

/// Mobile / touch toolbar pill toggle (`Play | Orbit | Gizmo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionMode {
    Play,
    Orbit,
    Gizmo,
}

impl InteractionMode {
    /// Parse `data-sim-mode` attribute value.
    #[must_use]
    pub fn from_token(token: &str) -> Option<Self> {
        match token {
            "play" => Some(Self::Play),
            "orbit" => Some(Self::Orbit),
            "gizmo" => Some(Self::Gizmo),
            _ => None,
        }
    }

    /// Canonical lowercase attribute value for `data-sim-mode`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Play => "play",
            Self::Orbit => "orbit",
            Self::Gizmo => "gizmo",
        }
    }
}

/// Whether a gizmo edit mutates initial state (`t = 0`) or live state (`t > 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditTarget {
    InitialT0,
    LivePerturb,
}

impl EditTarget {
    /// Select edit target from current simulation time `time_s`.
    #[must_use]
    pub fn for_time(time_s: f64) -> Self {
        if time_s <= 0.0 {
            Self::InitialT0
        } else {
            Self::LivePerturb
        }
    }
}

/// Entity transform edited by Q/W/E/R gizmos.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform3D {
    pub pos: [f64; 3],
    pub rot: [f64; 3],
    pub scale: [f64; 3],
}

impl Default for Transform3D {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            rot: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

/// Recorded transform edit for `Ctrl+Z` undo.
#[derive(Debug, Clone, PartialEq)]
pub struct UndoEntry {
    pub entity_id: String,
    pub before: Transform3D,
    pub after: Transform3D,
    pub target: EditTarget,
}

/// Fixed-capacity (`64`) undo stack for gizmo edits.
#[derive(Debug, Clone, Default)]
pub struct UndoStack {
    entries: Vec<UndoEntry>,
}

impl UndoStack {
    /// Create an empty undo stack.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Push an edit, evicting the oldest entry if capacity (`64`) is reached.
    pub fn push(&mut self, entry: UndoEntry) {
        if self.entries.len() >= UNDO_CAPACITY {
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }

    /// Pop the most recent edit (`Ctrl+Z`).
    pub fn undo(&mut self) -> Option<UndoEntry> {
        self.entries.pop()
    }

    /// Promote the latest live perturbation to `InitialT0` (**Set as Initial (t=0)**).
    /// Returns `(entity_id, transform)` if a live entry was promoted.
    pub fn set_as_initial(&mut self) -> Option<(String, Transform3D)> {
        let last = self.entries.last_mut()?;
        last.target = EditTarget::InitialT0;
        Some((last.entity_id.clone(), last.after))
    }

    /// Number of stored undo entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if no undo entries exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clear all undo history.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Hit-test a 2D gizmo in world space.
#[must_use]
pub fn hit_test_2d(
    cursor_world: [f64; 2],
    origin: [f64; 2],
    handle_len: f64,
    mode: GizmoMode,
) -> GizmoAxis {
    let len = handle_len.max(1e-4);
    let dx = cursor_world[0] - origin[0];
    let dy = cursor_world[1] - origin[1];
    let dist = libm::sqrt(dx * dx + dy * dy);
    let tol = len * 0.22;

    match mode {
        GizmoMode::Select => {
            if dist <= len * 0.5 {
                GizmoAxis::XY
            } else {
                GizmoAxis::None
            }
        }
        GizmoMode::Rotate => {
            if (dist - len).abs() <= tol {
                GizmoAxis::Z
            } else {
                GizmoAxis::None
            }
        }
        GizmoMode::Translate | GizmoMode::Scale => hit_test_2d_axes(dx, dy, len, tol),
    }
}

fn hit_test_2d_axes(dx: f64, dy: f64, len: f64, tol: f64) -> GizmoAxis {
    let box_max = len * 0.35;
    if dx >= 0.0 && dx <= box_max && dy >= 0.0 && dy <= box_max {
        return GizmoAxis::XY;
    }
    if dx >= 0.0 && dx <= len + tol && dy.abs() <= tol {
        return GizmoAxis::X;
    }
    if dy >= 0.0 && dy <= len + tol && dx.abs() <= tol {
        return GizmoAxis::Y;
    }
    GizmoAxis::None
}

/// Apply a 2D gizmo drag from `start_world` to `cur_world`.
#[must_use]
pub fn drag_2d(
    mode: GizmoMode,
    axis: GizmoAxis,
    start_tf: Transform3D,
    start_world: [f64; 2],
    cur_world: [f64; 2],
) -> Transform3D {
    let dx = cur_world[0] - start_world[0];
    let dy = cur_world[1] - start_world[1];
    let mut out = start_tf;

    match mode {
        GizmoMode::Select => {}
        GizmoMode::Translate => apply_translate_2d(&mut out, axis, dx, dy),
        GizmoMode::Rotate => {
            if axis != GizmoAxis::None {
                let a0 = libm::atan2(
                    start_world[1] - start_tf.pos[1],
                    start_world[0] - start_tf.pos[0],
                );
                let a1 = libm::atan2(
                    cur_world[1] - start_tf.pos[1],
                    cur_world[0] - start_tf.pos[0],
                );
                out.rot[2] = canon_zero(start_tf.rot[2] + (a1 - a0));
            }
        }
        GizmoMode::Scale => apply_scale_2d(&mut out, axis, start_tf, dx, dy),
    }
    out
}

fn apply_translate_2d(out: &mut Transform3D, axis: GizmoAxis, dx: f64, dy: f64) {
    match axis {
        GizmoAxis::X => out.pos[0] = canon_zero(out.pos[0] + dx),
        GizmoAxis::Y => out.pos[1] = canon_zero(out.pos[1] + dy),
        GizmoAxis::XY => {
            out.pos[0] = canon_zero(out.pos[0] + dx);
            out.pos[1] = canon_zero(out.pos[1] + dy);
        }
        GizmoAxis::None | GizmoAxis::Z => {}
    }
}

fn apply_scale_2d(out: &mut Transform3D, axis: GizmoAxis, start_tf: Transform3D, dx: f64, dy: f64) {
    match axis {
        GizmoAxis::X => {
            out.scale[0] = canon_zero(clamp_f64(
                start_tf.scale[0] * (1.0 + dx),
                MIN_SCALE,
                MAX_SCALE,
            ));
        }
        GizmoAxis::Y => {
            out.scale[1] = canon_zero(clamp_f64(
                start_tf.scale[1] * (1.0 + dy),
                MIN_SCALE,
                MAX_SCALE,
            ));
        }
        GizmoAxis::XY => {
            let factor = 1.0 + f64::midpoint(dx, dy);
            out.scale[0] = canon_zero(clamp_f64(start_tf.scale[0] * factor, MIN_SCALE, MAX_SCALE));
            out.scale[1] = canon_zero(clamp_f64(start_tf.scale[1] * factor, MIN_SCALE, MAX_SCALE));
        }
        GizmoAxis::None | GizmoAxis::Z => {}
    }
}

/// Closest parameter `t` along axis `(origin + t * axis_dir)` to `ray`,
/// returning `Some((axis_t, dist_sq))` if ray and axis are not parallel.
#[must_use]
pub fn ray_axis_closest_t(ray: &Ray3D, origin: [f64; 3], axis_dir: [f64; 3]) -> Option<(f64, f64)> {
    let w0 = [
        ray.origin[0] - origin[0],
        ray.origin[1] - origin[1],
        ray.origin[2] - origin[2],
    ];
    let a = dot3(ray.dir, ray.dir);
    let b = dot3(ray.dir, axis_dir);
    let c = dot3(axis_dir, axis_dir);
    let d = dot3(ray.dir, w0);
    let e = dot3(axis_dir, w0);
    #[allow(clippy::suspicious_operation_groupings)]
    let denom = a * c - b * b;
    if denom.abs() <= 1e-10 {
        return None;
    }
    let ray_s = (b * e - c * d) / denom;
    let axis_t = (a * e - b * d) / denom;
    let mut dist_sq = 0.0;
    for i in 0..3 {
        let pr = ray.origin[i] + ray.dir[i] * ray_s;
        let pa = origin[i] + axis_dir[i] * axis_t;
        let diff = pr - pa;
        dist_sq += diff * diff;
    }
    Some((canon_zero(axis_t), canon_zero(dist_sq)))
}

/// Intersect `ray` with plane `(plane_origin, plane_normal)`.
#[must_use]
pub fn ray_plane_intersect(
    ray: &Ray3D,
    plane_origin: [f64; 3],
    plane_normal: [f64; 3],
) -> Option<[f64; 3]> {
    let denom = dot3(ray.dir, plane_normal);
    if denom.abs() <= 1e-10 {
        return None;
    }
    let diff = [
        plane_origin[0] - ray.origin[0],
        plane_origin[1] - ray.origin[1],
        plane_origin[2] - ray.origin[2],
    ];
    let t = dot3(diff, plane_normal) / denom;
    if t < 0.0 {
        return None;
    }
    Some([
        canon_zero(ray.origin[0] + ray.dir[0] * t),
        canon_zero(ray.origin[1] + ray.dir[1] * t),
        canon_zero(ray.origin[2] + ray.dir[2] * t),
    ])
}

/// Hit-test a 3D RGB axis gizmo in world space.
#[must_use]
pub fn hit_test_3d(ray: &Ray3D, origin: [f64; 3], handle_len: f64, mode: GizmoMode) -> GizmoAxis {
    if mode == GizmoMode::Select {
        return GizmoAxis::None;
    }
    let len = handle_len.max(1e-4);
    let tol_sq = (len * 0.18) * (len * 0.18);
    let candidates = [
        (GizmoAxis::X, [1.0, 0.0, 0.0]),
        (GizmoAxis::Y, [0.0, 1.0, 0.0]),
        (GizmoAxis::Z, [0.0, 0.0, 1.0]),
    ];

    let mut best_axis = GizmoAxis::None;
    let mut best_dist_sq = tol_sq;
    for (axis, dir) in candidates {
        if let Some((t, dist_sq)) = ray_axis_closest_t(ray, origin, dir) {
            if t >= 0.0 && t <= len * 1.15 && dist_sq < best_dist_sq {
                best_dist_sq = dist_sq;
                best_axis = axis;
            }
        }
    }
    best_axis
}

/// Apply a 3D gizmo drag between `start_ray` and `cur_ray`.
#[must_use]
pub fn drag_3d(
    mode: GizmoMode,
    axis: GizmoAxis,
    start_tf: Transform3D,
    start_ray: &Ray3D,
    cur_ray: &Ray3D,
) -> Transform3D {
    let Some(dir) = axis.unit_dir() else {
        return start_tf;
    };
    let Some((t0, _)) = ray_axis_closest_t(start_ray, start_tf.pos, dir) else {
        return start_tf;
    };
    let Some((t1, _)) = ray_axis_closest_t(cur_ray, start_tf.pos, dir) else {
        return start_tf;
    };
    let delta = t1 - t0;
    let idx = axis_index(axis);
    let mut out = start_tf;
    match mode {
        GizmoMode::Select => {}
        GizmoMode::Translate => {
            out.pos[idx] = canon_zero(start_tf.pos[idx] + delta);
        }
        GizmoMode::Rotate => {
            out.rot[idx] = canon_zero(start_tf.rot[idx] + delta * 1.5);
        }
        GizmoMode::Scale => {
            let scaled = clamp_f64(start_tf.scale[idx] * (1.0 + delta), MIN_SCALE, MAX_SCALE);
            out.scale[idx] = canon_zero(scaled);
        }
    }
    out
}

fn axis_index(axis: GizmoAxis) -> usize {
    match axis {
        GizmoAxis::X => 0,
        GizmoAxis::Y => 1,
        GizmoAxis::Z | GizmoAxis::None | GizmoAxis::XY => 2,
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn hotkey_and_mode_parsing() {
        assert_eq!(GizmoMode::from_hotkey("q"), Some(GizmoMode::Select));
        assert_eq!(GizmoMode::from_hotkey("W"), Some(GizmoMode::Translate));
        assert_eq!(GizmoMode::from_hotkey("e"), Some(GizmoMode::Rotate));
        assert_eq!(GizmoMode::from_hotkey("R"), Some(GizmoMode::Scale));
        assert_eq!(GizmoMode::from_hotkey("x"), None);
        assert_eq!(GizmoMode::Select.as_str(), "select");
        assert_eq!(GizmoMode::Translate.as_str(), "translate");
        assert_eq!(GizmoMode::Rotate.as_str(), "rotate");
        assert_eq!(GizmoMode::Scale.as_str(), "scale");

        assert_eq!(
            InteractionMode::from_token("play"),
            Some(InteractionMode::Play)
        );
        assert_eq!(
            InteractionMode::from_token("orbit"),
            Some(InteractionMode::Orbit)
        );
        assert_eq!(
            InteractionMode::from_token("gizmo"),
            Some(InteractionMode::Gizmo)
        );
        assert_eq!(InteractionMode::from_token("other"), None);
        assert_eq!(InteractionMode::Play.as_str(), "play");
        assert_eq!(InteractionMode::Orbit.as_str(), "orbit");
        assert_eq!(InteractionMode::Gizmo.as_str(), "gizmo");

        assert_eq!(EditTarget::for_time(0.0), EditTarget::InitialT0);
        assert_eq!(EditTarget::for_time(0.5), EditTarget::LivePerturb);
        assert_eq!(GizmoAxis::None.unit_dir(), None);
        assert_eq!(GizmoAxis::XY.unit_dir(), None);
    }

    #[test]
    fn undo_stack_capacity_undo_and_set_as_initial() {
        let mut stack = UndoStack::new();
        assert!(stack.is_empty());
        assert_eq!(stack.set_as_initial(), None);

        for i in 0..(UNDO_CAPACITY + 5) {
            let mut after = Transform3D::default();
            after.pos[0] = i as f64;
            stack.push(UndoEntry {
                entity_id: String::from("ball"),
                before: Transform3D::default(),
                after,
                target: EditTarget::LivePerturb,
            });
        }
        assert_eq!(stack.len(), UNDO_CAPACITY);

        let promoted = stack
            .set_as_initial()
            .expect("stack has latest entry to promote");
        assert_eq!(promoted.0, "ball");
        assert_eq!(promoted.1.pos[0], (UNDO_CAPACITY + 4) as f64);

        let popped = stack.undo().expect("undo returns promoted entry");
        assert_eq!(popped.target, EditTarget::InitialT0);

        stack.clear();
        assert!(stack.is_empty());
        assert!(stack.undo().is_none());
    }

    #[test]
    fn hit_test_and_drag_2d_all_modes() {
        let origin = [1.0, 2.0];
        assert_eq!(
            hit_test_2d([1.1, 2.1], origin, 1.0, GizmoMode::Select),
            GizmoAxis::XY
        );
        assert_eq!(
            hit_test_2d([5.0, 5.0], origin, 1.0, GizmoMode::Select),
            GizmoAxis::None
        );
        assert_eq!(
            hit_test_2d([2.0, 2.0], origin, 1.0, GizmoMode::Rotate),
            GizmoAxis::Z
        );
        assert_eq!(
            hit_test_2d([1.0, 2.0], origin, 1.0, GizmoMode::Rotate),
            GizmoAxis::None
        );
        assert_eq!(
            hit_test_2d([1.1, 2.1], origin, 1.0, GizmoMode::Translate),
            GizmoAxis::XY
        );
        assert_eq!(
            hit_test_2d([1.8, 2.0], origin, 1.0, GizmoMode::Translate),
            GizmoAxis::X
        );
        assert_eq!(
            hit_test_2d([1.0, 2.8], origin, 1.0, GizmoMode::Translate),
            GizmoAxis::Y
        );
        assert_eq!(
            hit_test_2d([3.0, 3.0], origin, 1.0, GizmoMode::Scale),
            GizmoAxis::None
        );

        let tf = Transform3D {
            pos: [1.0, 2.0, 0.0],
            rot: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        };
        assert_eq!(
            drag_2d(GizmoMode::Select, GizmoAxis::XY, tf, [1.0, 2.0], [2.0, 3.0]),
            tf
        );
        let tx = drag_2d(
            GizmoMode::Translate,
            GizmoAxis::X,
            tf,
            [1.0, 2.0],
            [1.5, 2.9],
        );
        assert_eq!(tx.pos, [1.5, 2.0, 0.0]);
        let ty = drag_2d(
            GizmoMode::Translate,
            GizmoAxis::Y,
            tf,
            [1.0, 2.0],
            [1.5, 2.9],
        );
        assert_eq!(ty.pos, [1.0, 2.9, 0.0]);
        let txy = drag_2d(
            GizmoMode::Translate,
            GizmoAxis::XY,
            tf,
            [1.0, 2.0],
            [1.5, 2.5],
        );
        assert_eq!(txy.pos, [1.5, 2.5, 0.0]);
        assert_eq!(
            drag_2d(
                GizmoMode::Translate,
                GizmoAxis::None,
                tf,
                [1.0, 2.0],
                [2.0, 3.0]
            ),
            tf
        );

        let rot = drag_2d(GizmoMode::Rotate, GizmoAxis::Z, tf, [2.0, 2.0], [1.0, 3.0]);
        assert!((rot.rot[2] - core::f64::consts::FRAC_PI_2).abs() < 1e-9);
        assert_eq!(
            drag_2d(
                GizmoMode::Rotate,
                GizmoAxis::None,
                tf,
                [2.0, 2.0],
                [1.0, 3.0]
            ),
            tf
        );

        let sx = drag_2d(GizmoMode::Scale, GizmoAxis::X, tf, [1.0, 2.0], [1.5, 2.0]);
        assert!((sx.scale[0] - 1.5).abs() < 1e-9);
        let sy = drag_2d(GizmoMode::Scale, GizmoAxis::Y, tf, [1.0, 2.0], [1.0, 0.0]);
        assert_eq!(sy.scale[1], MIN_SCALE);
        let sxy = drag_2d(GizmoMode::Scale, GizmoAxis::XY, tf, [1.0, 2.0], [2.0, 3.0]);
        assert!((sxy.scale[0] - 2.0).abs() < 1e-9);
        assert!((sxy.scale[1] - 2.0).abs() < 1e-9);
        assert_eq!(
            drag_2d(GizmoMode::Scale, GizmoAxis::Z, tf, [1.0, 2.0], [2.0, 3.0]),
            tf
        );
    }

    #[test]
    fn hit_test_ray_plane_and_drag_3d() {
        let ray_x = Ray3D {
            origin: [0.5, 0.0, 5.0],
            dir: [0.0, 0.0, -1.0],
        };
        let ray_x2 = Ray3D {
            origin: [1.2, 0.0, 5.0],
            dir: [0.0, 0.0, -1.0],
        };
        let parallel = Ray3D {
            origin: [0.0, 1.0, 0.0],
            dir: [1.0, 0.0, 0.0],
        };
        assert_eq!(
            ray_axis_closest_t(&parallel, [0.0; 3], [1.0, 0.0, 0.0]),
            None
        );
        assert_eq!(
            ray_plane_intersect(&parallel, [0.0; 3], [0.0, 1.0, 0.0]),
            None
        );
        let behind = Ray3D {
            origin: [0.0, 0.0, -5.0],
            dir: [0.0, 0.0, -1.0],
        };
        assert_eq!(
            ray_plane_intersect(&behind, [0.0; 3], [0.0, 0.0, 1.0]),
            None
        );
        let hit_p = ray_plane_intersect(&ray_x, [0.0; 3], [0.0, 0.0, 1.0]).expect("plane hit");
        assert_eq!(hit_p, [0.5, 0.0, 0.0]);

        assert_eq!(
            hit_test_3d(&ray_x, [0.0; 3], 1.0, GizmoMode::Select),
            GizmoAxis::None
        );
        assert_eq!(
            hit_test_3d(&ray_x, [0.0; 3], 1.0, GizmoMode::Translate),
            GizmoAxis::X
        );

        let tf = Transform3D::default();
        assert_eq!(
            drag_3d(GizmoMode::Translate, GizmoAxis::None, tf, &ray_x, &ray_x2),
            tf
        );
        assert_eq!(
            drag_3d(GizmoMode::Translate, GizmoAxis::X, tf, &parallel, &ray_x2),
            tf
        );
        assert_eq!(
            drag_3d(GizmoMode::Translate, GizmoAxis::X, tf, &ray_x, &parallel),
            tf
        );
        assert_eq!(
            drag_3d(GizmoMode::Select, GizmoAxis::X, tf, &ray_x, &ray_x2),
            tf
        );

        let moved = drag_3d(GizmoMode::Translate, GizmoAxis::X, tf, &ray_x, &ray_x2);
        assert!((moved.pos[0] - 0.7).abs() < 1e-9);
        let rotated = drag_3d(GizmoMode::Rotate, GizmoAxis::Y, tf, &ray_x, &ray_x2);
        assert_eq!(rotated.rot[1], 0.0);
        let scaled = drag_3d(GizmoMode::Scale, GizmoAxis::X, tf, &ray_x, &ray_x2);
        assert!((scaled.scale[0] - 1.7).abs() < 1e-9);
        assert_eq!(axis_index(GizmoAxis::Z), 2);
    }
}
