//! Pure-Rust Classic Maya 2D & 3D Viewport Cameras (`libm`-deterministic).
//!
//! Supports:
//! - **2D Camera (`Camera2D`)**: `Alt+MMB` pan, wheel / `Alt+RMB` zoom-around-cursor,
//!   `F` frame bounds, exact `screen_to_world` / `world_to_screen`.
//! - **3D Camera (`Camera3D`)**: `Alt+LMB` tumble, `Alt+MMB` track pan,
//!   `Alt+RMB`/wheel dolly, `F` frame AABB, `1/2/3` orthographic/perspective snap,
//!   WebGL2 column-major view/projection matrices, and `screen_to_ray` picking.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4};

/// Minimum allowed 2D camera zoom factor (pixels per world unit).
pub const MIN_ZOOM_2D: f64 = 0.05;
/// Maximum allowed 2D camera zoom factor.
pub const MAX_ZOOM_2D: f64 = 10_000.0;
/// Minimum 3D orbit distance from target.
pub const MIN_DIST_3D: f64 = 0.05;
/// Maximum 3D orbit distance from target.
pub const MAX_DIST_3D: f64 = 10_000.0;
/// Pitch clamp margin away from exact poles (±π/2).
pub const PITCH_POLE_EPS: f64 = 0.02;
/// Default 3D vertical field of view in radians (45°).
pub const DEFAULT_FOV_Y_RAD: f64 = FRAC_PI_4;

/// Panic-free float clamp (avoids pulling `core::fmt::float` Grisu/Dragon tables into `wasm32`).
#[inline]
#[must_use]
pub fn clamp_f64(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}

/// Canonicalize `-0.0` to `+0.0` for cross-platform bit determinism.
#[inline]
#[must_use]
pub fn canon_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

/// Standard Maya camera view presets (`1` Front, `2` Side, `3` Top, `0` Perspective).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrthoView {
    Front,
    Side,
    Top,
    Perspective,
}

impl OrthoView {
    /// Parse a desktop hotkey or `data-sim-view` string into an `OrthoView`.
    #[must_use]
    pub fn from_token(token: &str) -> Option<Self> {
        match token {
            "1" | "front" => Some(Self::Front),
            "2" | "side" => Some(Self::Side),
            "3" | "top" => Some(Self::Top),
            "0" | "perspective" | "persp" => Some(Self::Perspective),
            _ => None,
        }
    }
}

/// 3D picking ray in world space (`dir` is unit length).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray3D {
    pub origin: [f64; 3],
    pub dir: [f64; 3],
}

/// 2D Maya viewport camera.
///
/// World coordinates `(wx, wy)` map to screen pixels `(sx, sy)` with Y-up in
/// world space and Y-down in Canvas2D screen space:
/// `sx = vw * 0.5 + (wx - pan_x) * zoom`
/// `sy = vh * 0.5 - (wy - pan_y) * zoom`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera2D {
    pub pan_x: f64,
    pub pan_y: f64,
    pub zoom: f64,
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            pan_x: 0.5,
            pan_y: 0.3,
            zoom: 400.0,
        }
    }
}

impl Camera2D {
    /// Construct a `Camera2D`, clamping zoom to `[MIN_ZOOM_2D, MAX_ZOOM_2D]`.
    #[must_use]
    pub fn new(pan_x: f64, pan_y: f64, zoom: f64) -> Self {
        let clamped_zoom = if zoom.is_finite() {
            clamp_f64(zoom, MIN_ZOOM_2D, MAX_ZOOM_2D)
        } else {
            Self::default().zoom
        };
        Self {
            pan_x: canon_zero(if pan_x.is_finite() { pan_x } else { 0.0 }),
            pan_y: canon_zero(if pan_y.is_finite() { pan_y } else { 0.0 }),
            zoom: canon_zero(clamped_zoom),
        }
    }

    /// Convert screen pixel coordinates `(sx, sy)` to world coordinates `[wx, wy]`.
    #[must_use]
    pub fn screen_to_world(&self, sx: f64, sy: f64, vw: f64, vh: f64) -> [f64; 2] {
        let inv = 1.0 / self.zoom.max(MIN_ZOOM_2D);
        let wx = self.pan_x + (sx - vw * 0.5) * inv;
        let wy = self.pan_y - (sy - vh * 0.5) * inv;
        [canon_zero(wx), canon_zero(wy)]
    }

    /// Convert world coordinates `(wx, wy)` to screen pixel coordinates `[sx, sy]`.
    #[must_use]
    pub fn world_to_screen(&self, wx: f64, wy: f64, vw: f64, vh: f64) -> [f64; 2] {
        let sx = vw * 0.5 + (wx - self.pan_x) * self.zoom;
        let sy = vh * 0.5 - (wy - self.pan_y) * self.zoom;
        [canon_zero(sx), canon_zero(sy)]
    }

    /// Pan camera by screen-space pointer delta `(dx, dy)` (`Alt+MMB` or 2-finger drag).
    pub fn pan_by_screen(&mut self, dx: f64, dy: f64) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let inv = 1.0 / self.zoom.max(MIN_ZOOM_2D);
        self.pan_x = canon_zero(self.pan_x - dx * inv);
        self.pan_y = canon_zero(self.pan_y + dy * inv);
    }

    /// Zoom around cursor screen position `(sx, sy)` so the world point under
    /// the cursor stays stationary.
    pub fn zoom_around_cursor(&mut self, factor: f64, sx: f64, sy: f64, vw: f64, vh: f64) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let before = self.screen_to_world(sx, sy, vw, vh);
        self.zoom = canon_zero(clamp_f64(self.zoom * factor, MIN_ZOOM_2D, MAX_ZOOM_2D));
        let after = self.screen_to_world(sx, sy, vw, vh);
        self.pan_x = canon_zero(self.pan_x + (before[0] - after[0]));
        self.pan_y = canon_zero(self.pan_y + (before[1] - after[1]));
    }

    /// Frame a 2D world bounding box `[min_x, max_x, min_y, max_y]` in viewport `[vw, vh]`
    /// with fractional padding (`0.1` = 10% margin).
    pub fn frame_bounds(&mut self, bounds: [f64; 4], viewport: [f64; 2], padding: f64) {
        let [min_x, max_x, min_y, max_y] = bounds;
        let [vw, vh] = viewport;
        let span_x = (max_x - min_x).abs().max(1e-6);
        let span_y = (max_y - min_y).abs().max(1e-6);
        let pad = (1.0 - clamp_f64(padding, 0.0, 0.45) * 2.0).max(0.1);
        let zx = (vw.max(1.0) * pad) / span_x;
        let zy = (vh.max(1.0) * pad) / span_y;
        self.pan_x = canon_zero(f64::midpoint(min_x, max_x));
        self.pan_y = canon_zero(f64::midpoint(min_y, max_y));
        self.zoom = canon_zero(clamp_f64(zx.min(zy), MIN_ZOOM_2D, MAX_ZOOM_2D));
    }
}

/// 3D Classic Maya orbit/tumble/track/dolly camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera3D {
    pub yaw: f64,
    pub pitch: f64,
    pub dist: f64,
    pub target: [f64; 3],
    pub fov_y_rad: f64,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            yaw: FRAC_PI_4,
            pitch: 0.45,
            dist: 3.0,
            target: [0.0, 0.0, 0.0],
            fov_y_rad: DEFAULT_FOV_Y_RAD,
        }
    }
}

impl Camera3D {
    /// Construct a `Camera3D` with clamped pitch and positive distance.
    #[must_use]
    pub fn new(yaw: f64, pitch: f64, dist: f64, target: [f64; 3]) -> Self {
        let max_pitch = FRAC_PI_2 - PITCH_POLE_EPS;
        let safe_yaw = if yaw.is_finite() { yaw } else { 0.0 };
        let safe_pitch = if pitch.is_finite() {
            clamp_f64(pitch, -max_pitch, max_pitch)
        } else {
            0.0
        };
        let safe_dist = if dist.is_finite() {
            clamp_f64(dist, MIN_DIST_3D, MAX_DIST_3D)
        } else {
            Self::default().dist
        };
        let safe_target = [
            canon_zero(if target[0].is_finite() {
                target[0]
            } else {
                0.0
            }),
            canon_zero(if target[1].is_finite() {
                target[1]
            } else {
                0.0
            }),
            canon_zero(if target[2].is_finite() {
                target[2]
            } else {
                0.0
            }),
        ];
        Self {
            yaw: canon_zero(safe_yaw),
            pitch: canon_zero(safe_pitch),
            dist: canon_zero(safe_dist),
            target: safe_target,
            fov_y_rad: DEFAULT_FOV_Y_RAD,
        }
    }

    /// Maya `Alt+LMB` tumble (orbit around target). `dx`/`dy` are pixel deltas.
    pub fn tumble(&mut self, dx: f64, dy: f64) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let sensitivity = 0.008;
        let max_pitch = FRAC_PI_2 - PITCH_POLE_EPS;
        self.yaw = canon_zero(self.yaw - dx * sensitivity);
        self.pitch = canon_zero(clamp_f64(
            self.pitch + dy * sensitivity,
            -max_pitch,
            max_pitch,
        ));
    }

    /// Maya `Alt+MMB` track/pan along camera right and up basis vectors.
    pub fn track_pan(&mut self, dx: f64, dy: f64) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let (right, up, _) = self.basis();
        let scale = self.dist * 0.002;
        for i in 0..3 {
            self.target[i] =
                canon_zero(self.target[i] - right[i] * dx * scale + up[i] * dy * scale);
        }
    }

    /// Maya `Alt+RMB` or scroll-wheel dolly (positive `delta` zooms out).
    pub fn dolly(&mut self, delta: f64) {
        if !delta.is_finite() {
            return;
        }
        let factor = libm::exp(delta * 0.002);
        self.dist = canon_zero(clamp_f64(self.dist * factor, MIN_DIST_3D, MAX_DIST_3D));
    }

    /// Maya `F` hotkey: frame an axis-aligned bounding box in world space.
    pub fn frame_aabb(&mut self, min: [f64; 3], max: [f64; 3]) {
        let cx = f64::midpoint(min[0], max[0]);
        let cy = f64::midpoint(min[1], max[1]);
        let cz = f64::midpoint(min[2], max[2]);
        let hx = (max[0] - min[0]) * 0.5;
        let hy = (max[1] - min[1]) * 0.5;
        let hz = (max[2] - min[2]) * 0.5;
        let radius = libm::sqrt(hx * hx + hy * hy + hz * hz).max(0.05);
        let half_fov = (self.fov_y_rad * 0.5).max(0.1);
        let fit_dist = (radius / libm::sin(half_fov)) * 1.15;
        self.target = [canon_zero(cx), canon_zero(cy), canon_zero(cz)];
        self.dist = canon_zero(clamp_f64(fit_dist, MIN_DIST_3D, MAX_DIST_3D));
    }

    /// Maya `1/2/3/0` hotkey: snap camera orientation to Front, Side, Top, or Perspective.
    pub fn snap_view(&mut self, view: OrthoView) {
        match view {
            OrthoView::Front => {
                self.yaw = 0.0;
                self.pitch = 0.0;
            }
            OrthoView::Side => {
                self.yaw = FRAC_PI_2;
                self.pitch = 0.0;
            }
            OrthoView::Top => {
                self.yaw = 0.0;
                self.pitch = FRAC_PI_2 - PITCH_POLE_EPS;
            }
            OrthoView::Perspective => {
                self.yaw = FRAC_PI_4;
                self.pitch = 0.45;
            }
        }
    }

    /// Compute camera eye position in world space.
    #[must_use]
    pub fn eye_position(&self) -> [f64; 3] {
        let cp = libm::cos(self.pitch);
        let sp = libm::sin(self.pitch);
        let cy = libm::cos(self.yaw);
        let sy = libm::sin(self.yaw);
        [
            canon_zero(self.target[0] + self.dist * cp * sy),
            canon_zero(self.target[1] + self.dist * sp),
            canon_zero(self.target[2] + self.dist * cp * cy),
        ]
    }

    /// Orthonormal camera basis `(right, up, forward)` in world space, where
    /// `forward` points from eye toward `target`.
    #[must_use]
    pub fn basis(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let eye = self.eye_position();
        let fwd = normalize3([
            self.target[0] - eye[0],
            self.target[1] - eye[1],
            self.target[2] - eye[2],
        ]);
        let world_up = [0.0, 1.0, 0.0];
        let right = normalize3(cross3(fwd, world_up));
        let up = cross3(right, fwd);
        (right, up, fwd)
    }

    /// Column-major 4x4 WebGL2 look-at view matrix.
    #[must_use]
    pub fn view_matrix(&self) -> [f32; 16] {
        let eye = self.eye_position();
        let (r, u, f) = self.basis();
        [
            r[0] as f32,
            u[0] as f32,
            -f[0] as f32,
            0.0,
            r[1] as f32,
            u[1] as f32,
            -f[1] as f32,
            0.0,
            r[2] as f32,
            u[2] as f32,
            -f[2] as f32,
            0.0,
            -dot3(r, eye) as f32,
            -dot3(u, eye) as f32,
            dot3(f, eye) as f32,
            1.0,
        ]
    }

    /// Column-major 4x4 WebGL2 perspective projection matrix.
    #[must_use]
    pub fn projection_matrix(&self, aspect: f64, near: f64, far: f64) -> [f32; 16] {
        let safe_aspect = if aspect.is_finite() && aspect > 0.01 {
            aspect
        } else {
            1.0
        };
        let n = near.max(1e-4);
        let f = far.max(n + 1.0);
        let f_scale = 1.0 / libm::tan(self.fov_y_rad * 0.5);
        let nf = 1.0 / (n - f);
        [
            (f_scale / safe_aspect) as f32,
            0.0,
            0.0,
            0.0,
            0.0,
            f_scale as f32,
            0.0,
            0.0,
            0.0,
            0.0,
            ((f + n) * nf) as f32,
            -1.0,
            0.0,
            0.0,
            (2.0 * f * n * nf) as f32,
            0.0,
        ]
    }

    /// Column-major combined `projection * view` matrix for WebGL2 shaders.
    #[must_use]
    pub fn view_projection_matrix(&self, aspect: f64, near: f64, far: f64) -> [f32; 16] {
        let p = self.projection_matrix(aspect, near, far);
        let v = self.view_matrix();
        mul_mat4_col_major(&p, &v)
    }

    /// Construct a world-space picking ray through screen pixel `(sx, sy)`.
    #[must_use]
    pub fn screen_to_ray(&self, sx: f64, sy: f64, vw: f64, vh: f64) -> Ray3D {
        let safe_w = vw.max(1.0);
        let safe_h = vh.max(1.0);
        let ndc_x = (2.0 * sx / safe_w) - 1.0;
        let ndc_y = 1.0 - (2.0 * sy / safe_h);
        let aspect = safe_w / safe_h;
        let tan_half = libm::tan(self.fov_y_rad * 0.5);
        let (right, up, fwd) = self.basis();
        let dx = fwd[0] + right[0] * (ndc_x * aspect * tan_half) + up[0] * (ndc_y * tan_half);
        let dy = fwd[1] + right[1] * (ndc_x * aspect * tan_half) + up[1] * (ndc_y * tan_half);
        let dz = fwd[2] + right[2] * (ndc_x * aspect * tan_half) + up[2] * (ndc_y * tan_half);
        Ray3D {
            origin: self.eye_position(),
            dir: normalize3([dx, dy, dz]),
        }
    }
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = libm::sqrt(dot3(v, v));
    if len <= 1e-12 {
        [0.0, 0.0, 1.0]
    } else {
        [
            canon_zero(v[0] / len),
            canon_zero(v[1] / len),
            canon_zero(v[2] / len),
        ]
    }
}

fn mul_mat4_col_major(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0_f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0_f32;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = sum;
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn canon_zero_clears_negative_zero() {
        assert!(!canon_zero(-0.0).is_sign_negative());
        assert_eq!(canon_zero(2.5), 2.5);
    }

    #[test]
    fn ortho_view_token_parsing() {
        assert_eq!(OrthoView::from_token("1"), Some(OrthoView::Front));
        assert_eq!(OrthoView::from_token("front"), Some(OrthoView::Front));
        assert_eq!(OrthoView::from_token("2"), Some(OrthoView::Side));
        assert_eq!(OrthoView::from_token("side"), Some(OrthoView::Side));
        assert_eq!(OrthoView::from_token("3"), Some(OrthoView::Top));
        assert_eq!(OrthoView::from_token("top"), Some(OrthoView::Top));
        assert_eq!(OrthoView::from_token("0"), Some(OrthoView::Perspective));
        assert_eq!(OrthoView::from_token("persp"), Some(OrthoView::Perspective));
        assert_eq!(OrthoView::from_token("unknown"), None);
    }

    #[test]
    fn camera2d_roundtrip_pan_zoom_and_frame() {
        let mut cam = Camera2D::new(f64::NAN, f64::INFINITY, f64::NAN);
        assert_eq!(cam.pan_x, 0.0);
        assert_eq!(cam.pan_y, 0.0);
        assert_eq!(cam.zoom, Camera2D::default().zoom);

        cam = Camera2D::new(1.0, 2.0, 200.0);
        let s = cam.world_to_screen(1.5, 2.25, 800.0, 600.0);
        let w = cam.screen_to_world(s[0], s[1], 800.0, 600.0);
        assert!(approx(w[0], 1.5, 1e-9));
        assert!(approx(w[1], 2.25, 1e-9));

        // Zoom around cursor keeps world coordinate under cursor fixed.
        let cursor = (620.0, 180.0);
        let before = cam.screen_to_world(cursor.0, cursor.1, 800.0, 600.0);
        cam.zoom_around_cursor(1.5, cursor.0, cursor.1, 800.0, 600.0);
        let after = cam.screen_to_world(cursor.0, cursor.1, 800.0, 600.0);
        assert!(approx(before[0], after[0], 1e-9));
        assert!(approx(before[1], after[1], 1e-9));

        // Invalid zoom & pan inputs are no-ops.
        let snapshot = cam;
        cam.zoom_around_cursor(-1.0, 0.0, 0.0, 800.0, 600.0);
        cam.pan_by_screen(f64::NAN, 10.0);
        assert_eq!(cam, snapshot);

        cam.pan_by_screen(100.0, -50.0);
        assert!(cam.pan_x < snapshot.pan_x);
        assert!(cam.pan_y < snapshot.pan_y);

        cam.frame_bounds([0.0, 2.0, 0.0, 1.0], [800.0, 600.0], 0.1);
        assert!(approx(cam.pan_x, 1.0, 1e-9));
        assert!(approx(cam.pan_y, 0.5, 1e-9));
        assert!(cam.zoom > 0.0);
    }

    #[test]
    fn camera3d_tumble_pan_dolly_frame_and_snap() {
        let mut cam = Camera3D::new(
            f64::NAN,
            f64::INFINITY,
            f64::NAN,
            [f64::NAN, f64::INFINITY, 1.0],
        );
        assert_eq!(cam.yaw, 0.0);
        assert_eq!(cam.pitch, 0.0);
        assert_eq!(cam.target, [0.0, 0.0, 1.0]);

        cam = Camera3D::default();
        let before = cam;
        cam.tumble(f64::NAN, 1.0);
        cam.track_pan(1.0, f64::INFINITY);
        cam.dolly(f64::NAN);
        assert_eq!(cam, before);

        cam.tumble(100.0, 50.0);
        assert!(cam.yaw < before.yaw);
        assert!(cam.pitch > before.pitch);

        cam.track_pan(20.0, 15.0);
        assert_ne!(cam.target, before.target);

        let d0 = cam.dist;
        cam.dolly(100.0);
        assert!(cam.dist > d0);
        cam.dolly(-200.0);
        assert!(cam.dist < d0);

        cam.frame_aabb([-1.0, -1.0, -1.0], [3.0, 1.0, 1.0]);
        assert!(approx(cam.target[0], 1.0, 1e-9));
        assert!(cam.dist > 2.0);

        cam.snap_view(OrthoView::Front);
        assert_eq!(cam.yaw, 0.0);
        assert_eq!(cam.pitch, 0.0);
        cam.snap_view(OrthoView::Side);
        assert!(approx(cam.yaw, FRAC_PI_2, 1e-9));
        cam.snap_view(OrthoView::Top);
        assert!(approx(cam.pitch, FRAC_PI_2 - PITCH_POLE_EPS, 1e-9));
        cam.snap_view(OrthoView::Perspective);
        assert!(cam.pitch > 0.4);
    }

    #[test]
    fn camera3d_matrices_and_raycast() {
        let mut cam = Camera3D::new(0.0, 0.0, 5.0, [0.0, 0.0, 0.0]);
        let eye = cam.eye_position();
        assert!(approx(eye[0], 0.0, 1e-9));
        assert!(approx(eye[1], 0.0, 1e-9));
        assert!(approx(eye[2], 5.0, 1e-9));

        // Center ray points straight along -Z toward target.
        let center_ray = cam.screen_to_ray(400.0, 300.0, 800.0, 600.0);
        assert!(approx(center_ray.dir[0], 0.0, 1e-9));
        assert!(approx(center_ray.dir[1], 0.0, 1e-9));
        assert!(approx(center_ray.dir[2], -1.0, 1e-9));

        // Top-right ray has positive X and positive Y components.
        let tr_ray = cam.screen_to_ray(800.0, 0.0, 800.0, 600.0);
        assert!(tr_ray.dir[0] > 0.0);
        assert!(tr_ray.dir[1] > 0.0);
        assert!(tr_ray.dir[2] < 0.0);

        let vp = cam.view_projection_matrix(800.0 / 600.0, 0.1, 100.0);
        assert!(vp.iter().all(|v| v.is_finite()));

        // Fallback aspect when non-positive.
        let p_bad = cam.projection_matrix(-1.0, 0.1, 100.0);
        assert!(p_bad[0].is_finite() && p_bad[0] > 0.0);

        // Degenerate normalize3 returns +Z unit vector.
        assert_eq!(normalize3([0.0, 0.0, 0.0]), [0.0, 0.0, 1.0]);

        // Ensure mut usage is clean.
        cam.snap_view(OrthoView::Front);
        assert_eq!(cam.eye_position()[2], 5.0);
    }
}
