//! Inductive finite-state perspective 3D camera (`contracts/present-scene3d-v1.yaml`).

use crate::math::{cos_f32, sin_f32, sqrt_f32, tan_f32};
use core::f32::consts::FRAC_PI_4;

/// Perspective 3D orbit/pan/zoom camera shared identically by WebGPU, WebGL2, and Canvas2D.
///
/// Inductive invariant: every mutation (`orbit`, `pan`, `zoom`, `reset`, `set_target`)
/// ignores non-finite inputs and clamps `pitch` to `[-1.45, 1.45]` and `distance` to `[0.6, 25.0]`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera3D {
    target: [f32; 3],
    yaw: f32,
    pitch: f32,
    distance: f32,
    fov_y_rad: f32,
    near: f32,
    far: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            target: [0.0, 0.0, 0.0],
            yaw: 0.65,
            pitch: 0.35,
            distance: 4.2,
            fov_y_rad: FRAC_PI_4,
            near: 0.05,
            far: 100.0,
        }
    }
}

impl Camera3D {
    /// Reset camera to its canonical default viewpoint.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Current look-at target in world coordinates.
    #[must_use]
    pub const fn target(&self) -> [f32; 3] {
        self.target
    }

    /// Current yaw angle in radians.
    #[must_use]
    pub const fn yaw(&self) -> f32 {
        self.yaw
    }

    /// Current pitch angle in radians (clamped to `[-1.45, 1.45]`).
    #[must_use]
    pub const fn pitch(&self) -> f32 {
        self.pitch
    }

    /// Current distance from target (clamped to `[0.6, 25.0]`).
    #[must_use]
    pub const fn distance(&self) -> f32 {
        self.distance
    }

    /// Near clipping plane distance.
    #[must_use]
    pub const fn near(&self) -> f32 {
        self.near
    }

    /// Far clipping plane distance.
    #[must_use]
    pub const fn far(&self) -> f32 {
        self.far
    }

    /// Set target if all 3 coordinates are finite (non-finite input is a no-op).
    pub fn set_target(&mut self, target: [f32; 3]) {
        if target[0].is_finite() && target[1].is_finite() && target[2].is_finite() {
            self.target = target;
        }
    }

    /// Set distance if finite (clamped to `[0.6, 25.0]`; non-finite input is a no-op).
    pub fn set_distance(&mut self, distance: f32) {
        if distance.is_finite() {
            self.distance = distance.clamp(0.6, 25.0);
        }
    }

    /// Orbit camera around `target` by `(delta_yaw, delta_pitch)`.
    /// Non-finite inputs are no-ops.
    pub fn orbit(&mut self, delta_yaw: f32, delta_pitch: f32) {
        if !delta_yaw.is_finite() || !delta_pitch.is_finite() {
            return;
        }
        let next_yaw = self.yaw + delta_yaw;
        let next_pitch = (self.pitch + delta_pitch).clamp(-1.45, 1.45);
        if next_yaw.is_finite() && next_pitch.is_finite() {
            self.yaw = next_yaw;
            self.pitch = next_pitch;
        }
    }

    /// Pan camera target in view-plane `(dx, dy)`. Non-finite inputs are no-ops.
    pub fn pan(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let right = [cos_f32(self.yaw), 0.0, -sin_f32(self.yaw)];
        let next = [
            self.target[0] + right[0] * dx,
            self.target[1] + dy,
            self.target[2] + right[2] * dx,
        ];
        if next[0].is_finite() && next[1].is_finite() && next[2].is_finite() {
            self.target = next;
        }
    }

    /// Zoom camera distance (clamped to `[0.6, 25.0]`). Non-finite or non-positive factors are no-ops.
    pub fn zoom(&mut self, factor: f32) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let next = (self.distance * factor).clamp(0.6, 25.0);
        if next.is_finite() {
            self.distance = next;
        }
    }

    /// World-space camera eye position.
    #[must_use]
    pub fn eye(&self) -> [f32; 3] {
        let cp = cos_f32(self.pitch);
        [
            self.target[0] + self.distance * cp * sin_f32(self.yaw),
            self.target[1] + self.distance * sin_f32(self.pitch),
            self.target[2] + self.distance * cp * cos_f32(self.yaw),
        ]
    }

    /// Compute orthonormal camera basis vectors `(right, up, forward)` in world space.
    #[must_use]
    pub fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let eye = self.eye();
        let fwd = normalize([
            self.target[0] - eye[0],
            self.target[1] - eye[1],
            self.target[2] - eye[2],
        ]);
        let right = normalize(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        (right, up, fwd)
    }

    /// Build a column-major perspective `view_proj` matrix matching `project()` and WGSL `mat4x4<f32>`.
    #[must_use]
    pub fn view_proj(&self, aspect: f32) -> [[f32; 4]; 4] {
        let eye = self.eye();
        let (r, u, f) = self.basis();
        let f_cot = 1.0 / tan_f32(0.5 * self.fov_y_rad);
        let asp = if aspect.is_finite() {
            aspect.clamp(0.1, 10.0)
        } else {
            1.0
        };
        let nf = self.far - self.near;
        let a = self.far / nf;
        let b = -(self.far * self.near) / nf;

        let tx = -dot(r, eye);
        let ty = -dot(u, eye);
        let tz = -dot(f, eye);

        [
            [r[0] * f_cot / asp, u[0] * f_cot, f[0] * a, f[0]],
            [r[1] * f_cot / asp, u[1] * f_cot, f[1] * a, f[1]],
            [r[2] * f_cot / asp, u[2] * f_cot, f[2] * a, f[2]],
            [tx * f_cot / asp, ty * f_cot, tz * a + b, tz],
        ]
    }

    /// Project a 3D world point to screen pixels `(x, y, depth)` (returns `None` if behind near plane or non-finite).
    #[must_use]
    pub fn project(&self, p: [f32; 3], width: f32, height: f32) -> Option<[f32; 3]> {
        if !p[0].is_finite()
            || !p[1].is_finite()
            || !p[2].is_finite()
            || !width.is_finite()
            || !height.is_finite()
            || width <= 0.0
            || height <= 0.0
        {
            return None;
        }
        let eye = self.eye();
        let (right, up, fwd) = self.basis();
        let rel = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
        let z = dot(rel, fwd);
        if !z.is_finite() || z <= self.near || z >= self.far {
            return None;
        }
        let x = dot(rel, right);
        let y = dot(rel, up);
        let f = 1.0 / tan_f32(0.5 * self.fov_y_rad);
        let aspect = (width / height.max(1.0)).clamp(0.1, 10.0);
        let ndc_x = (x * f / aspect) / z;
        let ndc_y = (y * f) / z;
        let sx = (ndc_x * 0.5 + 0.5) * width;
        let sy = (0.5 - ndc_y * 0.5) * height;
        if sx.is_finite() && sy.is_finite() {
            Some([sx, sy, z])
        } else {
            None
        }
    }

    /// Build a world-space ray `(origin, direction)` passing through screen pixel `(sx, sy)`.
    #[must_use]
    pub fn screen_ray(&self, sx: f32, sy: f32, width: f32, height: f32) -> ([f32; 3], [f32; 3]) {
        let eye = self.eye();
        let (right, up, fwd) = self.basis();
        if !sx.is_finite() || !sy.is_finite() || !width.is_finite() || !height.is_finite() {
            return (eye, [0.0, 0.0, 0.0]);
        }
        let w = width.max(1.0);
        let h = height.max(1.0);
        let ndc_x = (sx / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (sy / h) * 2.0;
        let tan_half = tan_f32(0.5 * self.fov_y_rad);
        let aspect = (w / h).clamp(0.1, 10.0);
        let dir = normalize([
            fwd[0] + right[0] * (ndc_x * aspect * tan_half) + up[0] * (ndc_y * tan_half),
            fwd[1] + right[1] * (ndc_x * aspect * tan_half) + up[1] * (ndc_y * tan_half),
            fwd[2] + right[2] * (ndc_x * aspect * tan_half) + up[2] * (ndc_y * tan_half),
        ]);
        (eye, dir)
    }
}

#[inline]
pub(crate) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = sqrt_f32(dot(v, v)).max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_projection_finite_under_nan_inf() {
        let mut cam = Camera3D::default();
        let before = cam;
        cam.orbit(f32::NAN, 0.5);
        cam.orbit(0.5, f32::INFINITY);
        cam.pan(f32::NEG_INFINITY, 1.0);
        cam.zoom(f32::NAN);
        cam.zoom(-2.0);
        cam.zoom(0.0);
        cam.set_target([f32::NAN, 0.0, 0.0]);
        assert_eq!(cam, before, "non-finite mutations must be no-ops");

        cam.orbit(0.3, 10.0);
        assert!((cam.pitch() - 1.45).abs() < 1e-6);
        cam.zoom(0.01);
        assert!((cam.distance() - 0.6).abs() < 1e-6);
        cam.zoom(1000.0);
        assert!((cam.distance() - 25.0).abs() < 1e-6);

        let vp = cam.view_proj(16.0 / 9.0);
        assert!(vp.iter().flatten().all(|v| v.is_finite()));
        let vp_nan = cam.view_proj(f32::NAN);
        assert!(vp_nan.iter().flatten().all(|v| v.is_finite()));

        assert!(cam.project([f32::NAN, 0.0, 0.0], 800.0, 600.0).is_none());
        let p = cam.project([0.0, 0.0, 0.0], 800.0, 600.0);
        assert!(p.is_some_and(|v| v.iter().all(|c| c.is_finite())));
        cam.reset();
        assert_eq!(cam, Camera3D::default());
    }
}
