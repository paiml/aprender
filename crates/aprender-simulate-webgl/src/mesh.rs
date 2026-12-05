//! Pure-Rust geometry generators for WebGL2 orbital rendering.
//!
//! - [`generate_uv_sphere`]: Unit-radius UV-sphere mesh with outward normals
//!   for instanced celestial body rendering.
//! - [`TrailRing`]: Fixed-capacity ring buffer of `f64` meter-space positions
//!   (kept in double precision until camera-relative subtraction).
//! - [`build_trail_ribbon`]: Camera-facing triangle-strip ribbon builder for
//!   orbital trails (avoids `gl.lineWidth > 1`, which is unsupported on most
//!   WebGL2 / ANGLE / Metal backends).

use std::f32::consts::{PI, TAU};

/// Stride in `f32` elements per sphere vertex: `[px, py, pz, nx, ny, nz]`.
pub const SPHERE_VERTEX_FLOATS: usize = 6;

/// Stride in `f32` elements per trail ribbon vertex: `[px, py, pz, r, g, b, alpha]`.
pub const TRAIL_VERTEX_FLOATS: usize = 7;

/// Interleaved unit-sphere mesh (`[px, py, pz, nx, ny, nz]` + `u16` triangle indices).
#[derive(Debug, Clone, PartialEq)]
pub struct SphereMesh {
    /// Interleaved vertex buffer (`vertex_count * 6` floats).
    pub vertices: Vec<f32>,
    /// Triangle index buffer (`triangle_count * 3` indices).
    pub indices: Vec<u16>,
}

impl SphereMesh {
    /// Number of vertices in the mesh.
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.vertices.len() / SPHERE_VERTEX_FLOATS
    }

    /// Number of triangles in the mesh.
    #[must_use]
    pub const fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Generate a unit-radius UV-sphere mesh with outward normals.
///
/// `rings` (latitude stacks) is clamped to `[4, 64]` and `sectors` (longitude
/// slices) is clamped to `[6, 128]` so vertex indices always fit safely in
/// `u16` (`(64 + 1) * (128 + 1) = 8385 <= 65535`).
#[must_use]
pub fn generate_uv_sphere(rings: u16, sectors: u16) -> SphereMesh {
    let rings = rings.clamp(4, 64);
    let sectors = sectors.clamp(6, 128);

    let ring_count = usize::from(rings);
    let sector_count = usize::from(sectors);

    let mut vertices =
        Vec::with_capacity((ring_count + 1) * (sector_count + 1) * SPHERE_VERTEX_FLOATS);
    let mut indices = Vec::with_capacity(ring_count * sector_count * 6);

    for r in 0..=ring_count {
        let v = (r as f32) / (ring_count as f32);
        let phi = v * PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();

        for s in 0..=sector_count {
            let u = (s as f32) / (sector_count as f32);
            let theta = u * TAU;
            let sin_theta = theta.sin();
            let cos_theta = theta.cos();

            let x = sin_phi * cos_theta;
            let y = cos_phi;
            let z = sin_phi * sin_theta;

            // Unit sphere: position == outward normal.
            vertices.extend_from_slice(&[x, y, z, x, y, z]);
        }
    }

    let stride = (sector_count + 1) as u16;
    for r in 0..rings {
        for s in 0..sectors {
            let i0 = r * stride + s;
            let i1 = (r + 1) * stride + s;
            let i2 = i0 + 1;
            let i3 = i1 + 1;

            // Counter-clockwise outward winding.
            indices.extend_from_slice(&[i0, i2, i1, i2, i3, i1]);
        }
    }

    SphereMesh { vertices, indices }
}

/// Fixed-capacity ring buffer storing an orbiting body's historical positions
/// in world-space meters (`f64`).
#[derive(Debug, Clone)]
pub struct TrailRing {
    points: Vec<(f64, f64, f64)>,
    capacity: usize,
    head: usize,
    len: usize,
}

impl TrailRing {
    /// Create a new trail ring with the given maximum number of points (at least 2).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(2);
        Self {
            points: vec![(0.0, 0.0, 0.0); cap],
            capacity: cap,
            head: 0,
            len: 0,
        }
    }

    /// Push a world-space meter position if all coordinates are finite.
    pub fn push(&mut self, pos_m: (f64, f64, f64)) {
        if !(pos_m.0.is_finite() && pos_m.1.is_finite() && pos_m.2.is_finite()) {
            return;
        }
        let idx = (self.head + self.len) % self.capacity;
        self.points[idx] = pos_m;
        if self.len < self.capacity {
            self.len += 1;
        } else {
            self.head = (self.head + 1) % self.capacity;
        }
    }

    /// Clear all recorded trail points.
    pub const fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Number of stored points.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the ring contains no points.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum number of points retained.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Iterate over stored points from oldest (tail) to newest (head).
    pub fn iter_oldest_to_newest(&self) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
        (0..self.len).map(move |i| self.points[(self.head + i) % self.capacity])
    }
}

/// Triangle-strip vertex data for a single orbital trail ribbon.
///
/// Vertex layout: `[px, py, pz, r, g, b, alpha]` (7 floats per vertex),
/// rendered with `WebGl2RenderingContext::TRIANGLE_STRIP`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrailMesh {
    /// Interleaved triangle-strip vertices (`vertex_count * 7` floats).
    pub vertices: Vec<f32>,
}

impl TrailMesh {
    /// Number of vertices in the triangle strip.
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.vertices.len() / TRAIL_VERTEX_FLOATS
    }

    /// Whether the trail has enough vertices to draw at least one triangle.
    #[must_use]
    pub const fn is_drawable(&self) -> bool {
        self.vertex_count() >= 4
    }
}

fn dedupe_finite_points(points_rel: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let mut clean: Vec<[f32; 3]> = Vec::with_capacity(points_rel.len());
    for &p in points_rel {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            continue;
        }
        if let Some(&prev) = clean.last() {
            let d = sub_f32(p, prev);
            if dot_f32(d, d) <= 1e-12 {
                continue;
            }
        }
        clean.push(p);
    }
    clean
}

fn compute_ribbon_side(
    clean: &[[f32; 3]],
    i: usize,
    fwd: [f32; 3],
    last_side: [f32; 3],
) -> [f32; 3] {
    let n = clean.len();
    let tangent = if i == 0 {
        sub_f32(clean[1], clean[0])
    } else if i + 1 == n {
        sub_f32(clean[n - 1], clean[n - 2])
    } else {
        sub_f32(clean[i + 1], clean[i - 1])
    };

    normalize_f32(cross_f32(tangent, fwd))
        .or_else(|| {
            let fallback_axis = if fwd[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            normalize_f32(cross_f32(tangent, fallback_axis))
        })
        .unwrap_or(last_side)
}

/// Build a camera-facing triangle-strip ribbon from camera-relative AU points
/// ordered oldest-to-newest.
///
/// - `points_rel`: Camera-relative AU positions (`[f32; 3]`), oldest -> newest.
/// - `color`: RGB color in `[0.0, 1.0]`.
/// - `half_width`: Half-width of the ribbon in AU (clamped to `>= 1e-5`).
/// - `camera_forward`: Unit vector pointing from camera eye toward look-at target.
///
/// Adjacent coincident points are skipped so tangents never divide by zero.
/// Returns an empty `TrailMesh` if fewer than 2 distinct points remain.
#[must_use]
pub fn build_trail_ribbon(
    points_rel: &[[f32; 3]],
    color: [f32; 3],
    half_width: f32,
    camera_forward: [f32; 3],
) -> TrailMesh {
    if points_rel.len() < 2 {
        return TrailMesh {
            vertices: Vec::new(),
        };
    }

    let hw = if half_width.is_finite() && half_width > 1e-5 {
        half_width
    } else {
        1e-5
    };
    let fwd = normalize_f32(camera_forward).unwrap_or([0.0, 0.0, -1.0]);
    let clean = dedupe_finite_points(points_rel);
    if clean.len() < 2 {
        return TrailMesh {
            vertices: Vec::new(),
        };
    }

    let n = clean.len();
    let mut vertices = Vec::with_capacity(n * 2 * TRAIL_VERTEX_FLOATS);
    let mut last_side = [1.0_f32, 0.0, 0.0];

    for (i, &p) in clean.iter().enumerate() {
        let side = compute_ribbon_side(&clean, i, fwd, last_side);
        last_side = side;

        // Smooth fade from tail (0.05) to head (0.85) with subtle width taper.
        let t = (i as f32) / ((n - 1) as f32);
        let alpha = 0.05 + 0.80 * t * t;
        let w = hw * (0.35 + 0.65 * t);

        let left = [p[0] - side[0] * w, p[1] - side[1] * w, p[2] - side[2] * w];
        let right = [p[0] + side[0] * w, p[1] + side[1] * w, p[2] + side[2] * w];

        vertices.extend_from_slice(&[
            left[0], left[1], left[2], color[0], color[1], color[2], alpha,
        ]);
        vertices.extend_from_slice(&[
            right[0], right[1], right[2], color[0], color[1], color[2], alpha,
        ]);
    }

    TrailMesh { vertices }
}

#[inline]
const fn sub_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
const fn dot_f32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
const fn cross_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize_f32(v: [f32; 3]) -> Option<[f32; 3]> {
    let len_sq = dot_f32(v, v);
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uv_sphere_has_unit_radius_and_valid_indices() {
        let mesh = generate_uv_sphere(16, 24);
        assert_eq!(mesh.vertex_count(), 17 * 25);
        assert_eq!(mesh.triangle_count(), 16 * 24 * 2);

        let vcount = mesh.vertex_count();
        for &idx in &mesh.indices {
            assert!(
                usize::from(idx) < vcount,
                "index {idx} out of bounds for {vcount} vertices"
            );
        }

        for chunk in mesh.vertices.chunks_exact(SPHERE_VERTEX_FLOATS) {
            let p_len = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
            let n_len = (chunk[3] * chunk[3] + chunk[4] * chunk[4] + chunk[5] * chunk[5]).sqrt();
            assert!((p_len - 1.0).abs() < 1e-5, "non-unit vertex: {p_len}");
            assert!((n_len - 1.0).abs() < 1e-5, "non-unit normal: {n_len}");
        }
    }

    #[test]
    fn uv_sphere_clamps_extreme_subdivisions() {
        let tiny = generate_uv_sphere(0, 1);
        assert_eq!(tiny.vertex_count(), 5 * 7);
        let huge = generate_uv_sphere(500, 500);
        assert_eq!(huge.vertex_count(), 65 * 129);
    }

    #[test]
    fn trail_ring_wraps_oldest_to_newest() {
        let mut ring = TrailRing::new(3);
        assert!(ring.is_empty());
        ring.push((1.0, 0.0, 0.0));
        ring.push((2.0, 0.0, 0.0));
        ring.push((3.0, 0.0, 0.0));
        ring.push((4.0, 0.0, 0.0));
        assert_eq!(ring.len(), 3);

        let pts: Vec<_> = ring.iter_oldest_to_newest().collect();
        assert_eq!(pts, vec![(2.0, 0.0, 0.0), (3.0, 0.0, 0.0), (4.0, 0.0, 0.0)]);

        // Non-finite inputs are ignored.
        ring.push((f64::NAN, 0.0, 0.0));
        assert_eq!(ring.len(), 3);
    }

    #[test]
    fn trail_ribbon_builds_triangle_strip_without_nans() {
        let pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
        let ribbon = build_trail_ribbon(&pts, [0.2, 0.6, 1.0], 0.02, [0.0, 0.0, -1.0]);
        assert!(ribbon.is_drawable());
        assert_eq!(ribbon.vertex_count(), 6);
        assert!(ribbon.vertices.iter().all(|v| v.is_finite()));

        // Alpha increases monotonically from tail to head.
        let tail_alpha = ribbon.vertices[6];
        let head_alpha = ribbon.vertices[ribbon.vertices.len() - 1];
        assert!(head_alpha > tail_alpha);
    }

    #[test]
    fn trail_ribbon_handles_degenerate_and_duplicate_points() {
        let empty = build_trail_ribbon(&[], [1.0, 1.0, 1.0], 0.01, [0.0, 0.0, -1.0]);
        assert!(!empty.is_drawable());

        let dupes = build_trail_ribbon(
            &[[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
            [1.0, 1.0, 1.0],
            0.01,
            [0.0, 0.0, -1.0],
        );
        assert!(!dupes.is_drawable());

        // Tangent parallel to camera forward still produces finite ribbon.
        let parallel = build_trail_ribbon(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
            [1.0, 0.5, 0.0],
            0.01,
            [0.0, 0.0, -1.0],
        );
        assert!(parallel.is_drawable());
        assert!(parallel.vertices.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn uv_sphere_triangles_have_outward_ccw_winding() {
        let mesh = generate_uv_sphere(12, 18);
        let mut checked = 0_usize;

        for tri in mesh.indices.chunks_exact(3) {
            let v = |idx: u16| -> [f32; 3] {
                let base = usize::from(idx) * SPHERE_VERTEX_FLOATS;
                [
                    mesh.vertices[base],
                    mesh.vertices[base + 1],
                    mesh.vertices[base + 2],
                ]
            };
            let p0 = v(tri[0]);
            let p1 = v(tri[1]);
            let p2 = v(tri[2]);
            let face_normal = cross_f32(sub_f32(p1, p0), sub_f32(p2, p0));
            let area_sq = dot_f32(face_normal, face_normal);
            if area_sq <= 1e-12 {
                // Skip degenerate pole cap triangles.
                continue;
            }
            let centroid = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            let outward = dot_f32(face_normal, centroid);
            assert!(
                outward > 0.0,
                "triangle {tri:?} wound inward: dot(face_normal, centroid) = {outward}"
            );
            checked += 1;
        }
        assert!(checked > 0);
    }

    #[test]
    fn trail_ring_capacity_and_clear() {
        let tiny = TrailRing::new(0);
        assert_eq!(tiny.capacity(), 2);

        let mut ring = TrailRing::new(4);
        assert_eq!(ring.capacity(), 4);
        ring.push((1.0, 2.0, 3.0));
        ring.push((4.0, 5.0, 6.0));
        assert_eq!(ring.len(), 2);

        ring.clear();
        assert!(ring.is_empty());
        assert_eq!(ring.len(), 0);
        assert_eq!(ring.iter_oldest_to_newest().count(), 0);
    }

    #[test]
    fn trail_ribbon_handles_vertical_fwd_last_side_and_bad_half_width() {
        // Vertical camera forward (|fwd.y| >= 0.9) exercises the [1, 0, 0] fallback axis.
        let vertical = build_trail_ribbon(
            &[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [0.4, 0.8, 1.0],
            0.02,
            [0.0, 1.0, 0.0],
        );
        assert!(vertical.is_drawable());
        assert!(vertical.vertices.iter().all(|v| v.is_finite()));

        // Zero-length tangent falls back to `last_side`.
        let fallback_side = compute_ribbon_side(
            &[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            0,
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        );
        assert_eq!(fallback_side, [0.0, 1.0, 0.0]);

        // Small, negative, and NaN half_width clamp safely to 1e-5.
        for bad_hw in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            let mesh = build_trail_ribbon(
                &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                [1.0, 1.0, 1.0],
                bad_hw,
                [0.0, 0.0, -1.0],
            );
            assert!(mesh.is_drawable());
            assert!(mesh.vertices.iter().all(|v| v.is_finite()));
        }
    }
}
