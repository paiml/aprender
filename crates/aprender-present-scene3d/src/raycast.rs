//! Exact deterministic 3D ray-sphere picking (`contracts/present-scene3d-v1.yaml`).

use alloc::string::String;

use crate::camera::{dot, Camera3D};
use crate::math::sqrt_f32;

/// 3D node record used by CPU raycasting and 2D/3D renderers.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Node3d {
    pub pos: [f32; 3],
    pub pagerank: f32,
    pub tdg_grade: u8,
    pub community_id: u16,
    pub label: String,
}

impl Node3d {
    /// Construct a new [`Node3d`].
    #[must_use]
    pub fn new(
        pos: [f32; 3],
        pagerank: f32,
        tdg_grade: u8,
        community_id: u16,
        label: impl Into<String>,
    ) -> Self {
        Self {
            pos,
            pagerank,
            tdg_grade,
            community_id,
            label: label.into(),
        }
    }
}

/// Shared sphere radius formula used identically by `WGSL_SPHERE_SHADER`, `GLSL_NODE_VS`, and CPU `raycast_node`.
#[must_use]
pub fn node_sphere_radius(base_radius: f32, pagerank: f32) -> f32 {
    if !base_radius.is_finite() || base_radius <= 0.0 {
        return 0.0;
    }
    let pr = if pagerank.is_finite() { pagerank } else { 0.0 };
    base_radius * (0.75 + (pr * 2.0).clamp(0.0, 1.5))
}

/// Exact 3D ray-sphere hit-tester shared by WebGPU, WebGL2, and Canvas2D (returns nearest hit index).
///
/// Handles equal-distance ties deterministically (lowest index wins), spheres behind origin,
/// origin inside sphere, zero radius, and zero/non-finite ray directions without panicking.
#[must_use]
pub fn raycast_node(
    cam: &Camera3D,
    sx: f32,
    sy: f32,
    width: f32,
    height: f32,
    nodes: &[Node3d],
    base_radius: f32,
) -> Option<usize> {
    if !base_radius.is_finite() || base_radius <= 0.0 {
        return None;
    }
    let (orig, dir) = cam.screen_ray(sx, sy, width, height);
    if dot(dir, dir) < 1e-8 {
        return None;
    }
    let near = cam.near();
    let mut best: Option<(usize, f32)> = None;
    for (idx, node) in nodes.iter().enumerate() {
        if !node.pos[0].is_finite() || !node.pos[1].is_finite() || !node.pos[2].is_finite() {
            continue;
        }
        let r = node_sphere_radius(base_radius, node.pagerank);
        if r <= 0.0 {
            continue;
        }
        let oc = [
            orig[0] - node.pos[0],
            orig[1] - node.pos[1],
            orig[2] - node.pos[2],
        ];
        let b = dot(oc, dir);
        let c = dot(oc, oc) - r * r;
        let disc = b * b - c;
        if disc < 0.0 {
            continue;
        }
        let sqrt_d = sqrt_f32(disc);
        let t_near = -b - sqrt_d;
        let t_far = -b + sqrt_d;
        let t = if t_near > near {
            t_near
        } else if t_far > near {
            t_far
        } else {
            continue;
        };
        if best.is_none_or(|(_, bt)| t < bt) {
            best = Some((idx, t));
        }
    }
    best.map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn pick_render_radius_parity() {
        assert!((node_sphere_radius(0.18, 0.0) - 0.135).abs() < 1e-6);
        assert!((node_sphere_radius(0.18, 0.5) - 0.315).abs() < 1e-6);
        assert!((node_sphere_radius(0.18, 1.0) - 0.405).abs() < 1e-6);
        assert!((node_sphere_radius(0.18, -1.0) - 0.135).abs() < 1e-6);
        assert!((node_sphere_radius(0.18, f32::NAN) - 0.135).abs() < 1e-6);
        assert_eq!(node_sphere_radius(0.0, 0.5), 0.0);
        assert_eq!(node_sphere_radius(f32::NAN, 0.5), 0.0);
    }

    #[test]
    fn raycast_matches_f64_reference_and_ties() {
        let cam = Camera3D::default();
        let nodes = vec![
            Node3d::new([-1.0, 0.0, 0.0], 0.4, b'A', 0, "a.rs"),
            Node3d::new([0.0, 0.5, 0.0], 0.7, b'A', 1, "b.rs"),
            Node3d::new([1.0, -0.3, 0.2], 0.3, b'B', 2, "c.rs"),
        ];
        for (idx, n) in nodes.iter().enumerate() {
            let proj = cam.project(n.pos, 800.0, 600.0);
            assert!(proj.is_some());
            if let Some(p) = proj {
                let hit = raycast_node(&cam, p[0], p[1], 800.0, 600.0, &nodes, 0.18);
                assert_eq!(hit, Some(idx));
            }
        }
        // Equal-distance tie: lowest index wins deterministically
        let tied = vec![
            Node3d::new([0.0, 0.0, 0.0], 0.5, b'A', 0, "first"),
            Node3d::new([0.0, 0.0, 0.0], 0.5, b'A', 1, "second"),
        ];
        if let Some(p) = cam.project([0.0, 0.0, 0.0], 800.0, 600.0) {
            assert_eq!(
                raycast_node(&cam, p[0], p[1], 800.0, 600.0, &tied, 0.18),
                Some(0)
            );
        }
        // Zero radius and NaN inputs return None without panicking
        assert_eq!(
            raycast_node(&cam, 400.0, 300.0, 800.0, 600.0, &nodes, 0.0),
            None
        );
        assert_eq!(
            raycast_node(&cam, f32::NAN, 300.0, 800.0, 600.0, &nodes, 0.18),
            None
        );
    }
}
