//! Pure-Rust 3D camera math for orbital visualization.
//!
//! Provides column-major 4x4 transformation matrices (`Mat4`), a spherical
//! orbit camera (`OrbitCamera3D`) with pole-clamped pitch and bounded zoom,
//! and an `f64` AU-normalized camera-relative projection helper that subtracts
//! the camera eye position in double precision before downcasting to `f32`
//! for GPU/WebGL upload.
//!
//! # Coordinate Convention
//!
//! - Right-handed coordinate system (`+Y` up, `-Z` forward in view space).
//! - Column-major `[f32; 16]` matrix storage matching OpenGL / WebGL / WGSL.
//! - OpenGL / WebGL normalized device coordinates (`z ∈ [-1, 1]`).
//! - World positions in orbital mechanics are stored in meters (`f64`) and
//!   normalized to Astronomical Units (`AU`) before camera-relative `f64`
//!   subtraction, eliminating `f32` jitter at outer-solar-system distances.

use crate::orbit::units::AU;
use serde::{Deserialize, Serialize};

/// Maximum absolute pitch angle (radians), clamped away from ±π/2 poles
/// to prevent gimbal lock in `look_at_rh`.
pub const MAX_PITCH_RAD: f64 = std::f64::consts::FRAC_PI_2 - 0.01;

/// Default minimum orbit distance in AU.
pub const DEFAULT_MIN_DISTANCE_AU: f64 = 0.05;

/// Default maximum orbit distance in AU.
pub const DEFAULT_MAX_DISTANCE_AU: f64 = 100.0;

/// Column-major 4x4 single-precision matrix (`[f32; 16]`) suitable for
/// direct upload to WebGL / WebGPU uniform buffers.
///
/// Element `(row, col)` is stored at index `col * 4 + row`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Mat4(pub [f32; 16]);

impl Mat4 {
    /// 4x4 multiplicative identity matrix.
    pub const IDENTITY: Self = Self([
        1.0, 0.0, 0.0, 0.0, // col 0
        0.0, 1.0, 0.0, 0.0, // col 1
        0.0, 0.0, 1.0, 0.0, // col 2
        0.0, 0.0, 0.0, 1.0, // col 3
    ]);

    /// Borrow the underlying column-major `[f32; 16]` array.
    #[must_use]
    pub const fn as_array(&self) -> &[f32; 16] {
        &self.0
    }

    /// Return the underlying column-major `[f32; 16]` array by value.
    #[must_use]
    pub const fn to_array(self) -> [f32; 16] {
        self.0
    }

    /// Access matrix element at `(row, col)`.
    #[must_use]
    pub const fn get(&self, row: usize, col: usize) -> f32 {
        self.0[col * 4 + row]
    }

    /// Multiply two column-major 4x4 matrices (`self * rhs`).
    #[must_use]
    pub fn mul_mat4(&self, rhs: &Self) -> Self {
        let mut out = [0.0_f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                let mut sum = 0.0_f32;
                for k in 0..4 {
                    sum += self.0[k * 4 + row] * rhs.0[col * 4 + k];
                }
                out[col * 4 + row] = sum;
            }
        }
        Self(out)
    }

    /// Multiply this matrix by a 4D column vector (`self * v`).
    #[must_use]
    pub fn mul_vec4(&self, v: [f32; 4]) -> [f32; 4] {
        let mut out = [0.0_f32; 4];
        for row in 0..4 {
            out[row] = self.0[row] * v[0]
                + self.0[4 + row] * v[1]
                + self.0[8 + row] * v[2]
                + self.0[12 + row] * v[3];
        }
        out
    }

    /// Construct a right-handed perspective projection matrix mapping the view
    /// frustum to OpenGL / WebGL NDC (`x, y, z ∈ [-1, 1]`).
    ///
    /// Invalid or degenerate parameters are safely clamped rather than panicking:
    /// - `fov_y_rad` is clamped to `[0.01, π - 0.01]`
    /// - `aspect` is clamped to `>= 1e-4`
    /// - `near` is clamped to `>= 1e-6`
    /// - `far` is clamped to `>= near + 1e-3`
    #[must_use]
    pub fn perspective_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Self {
        let fov = if fov_y_rad.is_finite() {
            fov_y_rad.clamp(0.01, std::f32::consts::PI - 0.01)
        } else {
            std::f32::consts::FRAC_PI_4
        };
        let aspect = if aspect.is_finite() && aspect > 1e-4 {
            aspect
        } else {
            1.0
        };
        let near = if near.is_finite() && near > 1e-6 {
            near
        } else {
            1e-3
        };
        let far = if far.is_finite() && far > near + 1e-3 {
            far
        } else {
            near + 1000.0
        };

        let f = 1.0 / (fov * 0.5).tan();
        let inv_range = 1.0 / (near - far);

        Self([
            f / aspect,
            0.0,
            0.0,
            0.0, // col 0
            0.0,
            f,
            0.0,
            0.0, // col 1
            0.0,
            0.0,
            (far + near) * inv_range,
            -1.0, // col 2
            0.0,
            0.0,
            (2.0 * far * near) * inv_range,
            0.0, // col 3
        ])
    }

    /// Construct a right-handed `look_at` view matrix computed in `f64` for
    /// numerical orthogonality and cast to column-major `f32`.
    ///
    /// If `eye == target` or `up` is parallel to the view direction, falls back
    /// to a valid orthonormal basis without producing NaN or panicking.
    #[must_use]
    pub fn look_at_rh(eye: [f64; 3], target: [f64; 3], up: [f64; 3]) -> Self {
        let f_raw = sub3(target, eye);
        let f = normalize3(f_raw).unwrap_or([0.0, 0.0, -1.0]);

        let s_raw = cross3(f, up);
        let s = normalize3(s_raw).unwrap_or_else(|| {
            // Up is parallel to view direction; choose an orthogonal fallback axis.
            let fallback_up = if f[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            };
            normalize3(cross3(f, fallback_up)).unwrap_or([1.0, 0.0, 0.0])
        });
        let u = cross3(s, f);

        let tx = -dot3(s, eye);
        let ty = -dot3(u, eye);
        let tz = dot3(f, eye);

        Self([
            s[0] as f32,
            u[0] as f32,
            (-f[0]) as f32,
            0.0, // col 0
            s[1] as f32,
            u[1] as f32,
            (-f[1]) as f32,
            0.0, // col 1
            s[2] as f32,
            u[2] as f32,
            (-f[2]) as f32,
            0.0, // col 2
            tx as f32,
            ty as f32,
            tz as f32,
            1.0, // col 3
        ])
    }
}

/// Spherical 3D orbit camera operating in AU coordinates (`f64`).
///
/// The camera orbits around `target_au` at spherical coordinates
/// `(distance_au, yaw, pitch)` with `pitch` clamped away from the ±π/2 poles
/// and `distance_au` clamped to `[min_distance_au, max_distance_au]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbitCamera3D {
    /// Look-at target position in AU.
    pub target_au: [f64; 3],
    /// Azimuth angle around the `+Y` axis (radians).
    pub yaw: f64,
    /// Elevation angle above the XZ plane (radians), clamped to `[-MAX_PITCH_RAD, MAX_PITCH_RAD]`.
    pub pitch: f64,
    /// Distance from target in AU, clamped to `[min_distance_au, max_distance_au]`.
    pub distance_au: f64,
    /// Minimum allowed orbit distance in AU.
    pub min_distance_au: f64,
    /// Maximum allowed orbit distance in AU.
    pub max_distance_au: f64,
    /// Vertical field of view in radians.
    pub fov_y_rad: f32,
    /// Near clipping plane in AU.
    pub near: f32,
    /// Far clipping plane in AU.
    pub far: f32,
}

impl Default for OrbitCamera3D {
    fn default() -> Self {
        Self {
            target_au: [0.0, 0.0, 0.0],
            yaw: 0.0,
            pitch: 0.45,
            distance_au: 3.0,
            min_distance_au: DEFAULT_MIN_DISTANCE_AU,
            max_distance_au: DEFAULT_MAX_DISTANCE_AU,
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            near: 0.001,
            far: 500.0,
        }
    }
}

impl OrbitCamera3D {
    /// Create a new spherical orbit camera with clamped pitch and distance.
    #[must_use]
    pub fn new(target_au: [f64; 3], yaw: f64, pitch: f64, distance_au: f64) -> Self {
        let mut cam = Self {
            target_au,
            yaw: if yaw.is_finite() { yaw } else { 0.0 },
            pitch: 0.0,
            distance_au: 3.0,
            ..Self::default()
        };
        cam.set_pitch(pitch);
        cam.set_distance_au(distance_au);
        cam
    }

    /// Set pitch angle (radians), clamped strictly away from ±π/2 poles.
    pub fn set_pitch(&mut self, pitch: f64) {
        if pitch.is_finite() {
            self.pitch = pitch.clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        }
    }

    /// Set orbit distance in AU, clamped to `[min_distance_au, max_distance_au]`.
    pub fn set_distance_au(&mut self, distance_au: f64) {
        if distance_au.is_finite() {
            let lo = self.min_distance_au.max(1e-6);
            let hi = self.max_distance_au.max(lo);
            self.distance_au = distance_au.clamp(lo, hi);
        }
    }

    /// Set look-at target in AU (ignores non-finite coordinates).
    pub fn set_target_au(&mut self, target_au: [f64; 3]) {
        if target_au.iter().all(|v| v.is_finite()) {
            self.target_au = target_au;
        }
    }

    /// Orbit camera by `(delta_yaw, delta_pitch)` in radians.
    ///
    /// Pitch is clamped to `[-MAX_PITCH_RAD, MAX_PITCH_RAD]` so the camera
    /// never reaches the ±π/2 poles.
    pub fn orbit(&mut self, delta_yaw: f64, delta_pitch: f64) {
        if delta_yaw.is_finite() {
            self.yaw = (self.yaw + delta_yaw).rem_euclid(std::f64::consts::TAU);
        }
        if delta_pitch.is_finite() {
            self.pitch = (self.pitch + delta_pitch).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        }
    }

    /// Multiplicatively zoom the camera (`factor < 1.0` zooms in, `factor > 1.0` zooms out),
    /// clamping the resulting distance to `[min_distance_au, max_distance_au]`.
    pub fn zoom(&mut self, factor: f64) {
        if factor.is_finite() && factor > 0.0 {
            self.set_distance_au(self.distance_au * factor);
        }
    }

    /// Compute the camera eye position in AU (`f64`).
    #[must_use]
    pub fn eye_position_au(&self) -> [f64; 3] {
        let cos_p = self.pitch.cos();
        let sin_p = self.pitch.sin();
        let cos_y = self.yaw.cos();
        let sin_y = self.yaw.sin();

        [
            self.target_au[0] + self.distance_au * cos_p * cos_y,
            self.target_au[1] + self.distance_au * sin_p,
            self.target_au[2] + self.distance_au * cos_p * sin_y,
        ]
    }

    /// Compute the right-handed view matrix in AU space.
    #[must_use]
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye_position_au(), self.target_au, [0.0, 1.0, 0.0])
    }

    /// Compute the camera-relative view matrix (eye translated to the origin).
    ///
    /// Pair this with [`Self::au_camera_relative_f32`] so large world offsets
    /// cancel in `f64` before GPU `f32` vertex transformation.
    #[must_use]
    pub fn view_matrix_camera_relative(&self) -> Mat4 {
        let eye = self.eye_position_au();
        let rel_target = sub3(self.target_au, eye);
        Mat4::look_at_rh([0.0, 0.0, 0.0], rel_target, [0.0, 1.0, 0.0])
    }

    /// Compute the right-handed perspective projection matrix for the given
    /// viewport aspect ratio (`width / height`).
    #[must_use]
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y_rad, aspect, self.near, self.far)
    }

    /// Compute the combined `projection * view` matrix in AU space.
    #[must_use]
    pub fn view_projection_matrix(&self, aspect: f32) -> Mat4 {
        let proj = self.projection_matrix(aspect);
        let view = self.view_matrix();
        proj.mul_mat4(&view)
    }

    /// Convert a world-space position in meters (`f64`) to a camera-relative
    /// AU offset cast to `[f32; 3]` for jitter-free GPU upload.
    ///
    /// Performs both the `1 / AU` normalization and the `pos_au - eye_au`
    /// subtraction in `f64` before casting to `f32`.
    #[must_use]
    pub fn au_camera_relative_f32(&self, world_pos_meters: (f64, f64, f64)) -> [f32; 3] {
        let eye_au = self.eye_position_au();
        let rx = world_pos_meters.0 / AU - eye_au[0];
        let ry = world_pos_meters.1 / AU - eye_au[1];
        let rz = world_pos_meters.2 / AU - eye_au[2];
        [rx as f32, ry as f32, rz as f32]
    }

    /// Project a world-space position in meters (`f64`) to OpenGL/WebGL
    /// normalized device coordinates (`[-1, 1]^3`) using the `f64` AU
    /// camera-relative path.
    ///
    /// Returns `None` if the point lies on or behind the camera plane (`w <= 0`).
    #[must_use]
    pub fn project_point_ndc(
        &self,
        world_pos_meters: (f64, f64, f64),
        aspect: f32,
    ) -> Option<[f32; 3]> {
        let rel = self.au_camera_relative_f32(world_pos_meters);
        let vp_rel = self
            .projection_matrix(aspect)
            .mul_mat4(&self.view_matrix_camera_relative());
        let clip = vp_rel.mul_vec4([rel[0], rel[1], rel[2], 1.0]);
        if !clip[3].is_finite() || clip[3] <= 0.0 {
            return None;
        }
        let inv_w = 1.0 / clip[3];
        Some([clip[0] * inv_w, clip[1] * inv_w, clip[2] * inv_w])
    }
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len_sq = dot3(v, v);
    if !len_sq.is_finite() || len_sq <= f64::EPSILON * f64::EPSILON {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mat4_identity_mul() {
        let m = Mat4::perspective_rh(std::f32::consts::FRAC_PI_4, 16.0 / 9.0, 0.1, 100.0);
        let left = Mat4::IDENTITY.mul_mat4(&m);
        let right = m.mul_mat4(&Mat4::IDENTITY);
        for i in 0..16 {
            assert!((left.0[i] - m.0[i]).abs() < 1e-6);
            assert!((right.0[i] - m.0[i]).abs() < 1e-6);
        }

        let v = [1.5_f32, -2.25, 3.75, 1.0];
        assert_eq!(Mat4::IDENTITY.mul_vec4(v), v);
    }

    #[test]
    fn test_view_matrix_rotation_orthogonality_and_det() {
        let cam = OrbitCamera3D::new([0.25, -0.5, 0.75], 1.1, 0.6, 4.5);
        let view = cam.view_matrix();

        // Extract upper-left 3x3 rotation matrix R (column-major)
        let mut r = [[0.0_f64; 3]; 3];
        for row in 0..3 {
            for col in 0..3 {
                r[row][col] = f64::from(view.get(row, col));
            }
        }

        // Verify R^T * R == I
        for i in 0..3 {
            for j in 0..3 {
                let mut dot = 0.0;
                for k in 0..3 {
                    dot += r[k][i] * r[k][j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-5,
                    "R^T R [{i},{j}] = {dot}, expected {expected}"
                );
            }
        }

        // Verify det(R) == +1 (proper right-handed rotation)
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        assert!((det - 1.0).abs() < 1e-5, "det(R) = {det}, expected +1");

        // Eye position transforms to origin in view space
        let eye = cam.eye_position_au();
        let eye_view = view.mul_vec4([eye[0] as f32, eye[1] as f32, eye[2] as f32, 1.0]);
        assert!(eye_view[0].abs() < 1e-5);
        assert!(eye_view[1].abs() < 1e-5);
        assert!(eye_view[2].abs() < 1e-5);
        assert!((eye_view[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_perspective_frustum_bounds() {
        let fov = std::f32::consts::FRAC_PI_2; // 90 deg -> tan(45 deg) = 1.0
        let aspect = 2.0_f32;
        let near = 0.5_f32;
        let far = 100.0_f32;
        let proj = Mat4::perspective_rh(fov, aspect, near, far);

        // Center of near plane -> NDC (0, 0, -1)
        let c_near = proj.mul_vec4([0.0, 0.0, -near, 1.0]);
        assert!((c_near[0] / c_near[3]).abs() < 1e-6);
        assert!((c_near[1] / c_near[3]).abs() < 1e-6);
        assert!((c_near[2] / c_near[3] + 1.0).abs() < 1e-5);

        // Center of far plane -> NDC (0, 0, +1)
        let c_far = proj.mul_vec4([0.0, 0.0, -far, 1.0]);
        assert!((c_far[0] / c_far[3]).abs() < 1e-6);
        assert!((c_far[1] / c_far[3]).abs() < 1e-6);
        assert!((c_far[2] / c_far[3] - 1.0).abs() < 1e-5);

        // Top-right corner at z = -1.0 (half-height = 1.0, half-width = aspect = 2.0) -> NDC (+1, +1)
        let corner = proj.mul_vec4([aspect, 1.0, -1.0, 1.0]);
        assert!((corner[0] / corner[3] - 1.0).abs() < 1e-5);
        assert!((corner[1] / corner[3] - 1.0).abs() < 1e-5);

        // Bottom-left corner at z = -1.0 -> NDC (-1, -1)
        let bl = proj.mul_vec4([-aspect, -1.0, -1.0, 1.0]);
        assert!((bl[0] / bl[3] + 1.0).abs() < 1e-5);
        assert!((bl[1] / bl[3] + 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_orbit_pitch_clamped_away_from_poles() {
        let mut cam = OrbitCamera3D::default();

        // Push far past north pole
        cam.orbit(0.0, 10.0);
        assert!(cam.pitch <= MAX_PITCH_RAD);
        assert!(cam.pitch < std::f64::consts::FRAC_PI_2);

        // Push far past south pole
        cam.orbit(0.0, -20.0);
        assert!(cam.pitch >= -MAX_PITCH_RAD);
        assert!(cam.pitch > -std::f64::consts::FRAC_PI_2);

        // View matrix remains finite and non-degenerate at pole clamp
        let view = cam.view_matrix();
        assert!(view.as_array().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_zoom_clamping() {
        let mut cam = OrbitCamera3D::default();

        // Zoom way in -> clamped to min_distance_au
        cam.zoom(1e-9);
        assert!((cam.distance_au - cam.min_distance_au).abs() < 1e-12);

        // Zoom way out -> clamped to max_distance_au
        cam.zoom(1e9);
        assert!((cam.distance_au - cam.max_distance_au).abs() < 1e-12);

        // Non-positive and NaN factors are ignored safely
        let before = cam.distance_au;
        cam.zoom(0.0);
        cam.zoom(-2.0);
        cam.zoom(f64::NAN);
        assert!((cam.distance_au - before).abs() < 1e-12);
    }

    #[test]
    fn test_au_camera_relative_precision_at_outer_solar_system() {
        // Two spacecraft 10 km apart orbiting near Pluto at 40 AU from the Sun.
        let base_x_m = 40.0 * AU;
        let sep_m = 10_000.0; // 10 km
        let pos_a = (base_x_m, 0.0, 0.0);
        let pos_b = (base_x_m + sep_m, 0.0, 0.0);

        // Camera focused right next to spacecraft A (distance 0.05 AU)
        let cam = OrbitCamera3D::new([40.0, 0.0, 0.0], 0.0, 0.0, 0.05);

        let rel_a = cam.au_camera_relative_f32(pos_a);
        let rel_b = cam.au_camera_relative_f32(pos_b);

        // Measured separation in meters from f32 camera-relative coordinates
        let measured_sep_m = f64::from(rel_b[0] - rel_a[0]) * AU;
        let rel_err = (measured_sep_m - sep_m).abs() / sep_m;
        assert!(
            rel_err < 1e-2,
            "Camera-relative AU precision degraded: measured {measured_sep_m} m vs {sep_m} m (rel err {rel_err})"
        );

        // Verify naive f32 conversion of raw meters completely collapses 10 km at 40 AU
        // (40 AU ≈ 6e12 m; f32 ULP at 6e12 is ~5.2e5 m >> 10 km, so the difference rounds to 0).
        let naive_diff_m = (pos_b.0 as f32) - (pos_a.0 as f32);
        assert!(
            (f64::from(naive_diff_m) - sep_m).abs() >= sep_m,
            "Expected naive f32 meters to collapse 10 km precision at 40 AU (got {naive_diff_m})"
        );
    }

    #[test]
    fn test_project_point_ndc_target_maps_to_center() {
        let cam = OrbitCamera3D::new([1.0, 0.0, 0.0], 0.4, 0.3, 2.0);
        let target_meters = (AU, 0.0, 0.0);
        let ndc = cam
            .project_point_ndc(target_meters, 16.0 / 9.0)
            .expect("target should be in front of camera");

        assert!(ndc[0].abs() < 1e-4, "target NDC x = {}", ndc[0]);
        assert!(ndc[1].abs() < 1e-4, "target NDC y = {}", ndc[1]);
        assert!(ndc[2] > -1.0 && ndc[2] < 1.0, "target NDC z = {}", ndc[2]);

        // A point behind the camera returns None
        let eye = cam.eye_position_au();
        let behind = (
            (eye[0] + (eye[0] - 1.0)) * AU,
            (eye[1] + eye[1]) * AU,
            (eye[2] + eye[2]) * AU,
        );
        assert!(cam.project_point_ndc(behind, 16.0 / 9.0).is_none());
    }
}
