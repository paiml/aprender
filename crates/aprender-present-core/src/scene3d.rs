//! Pure-Rust 3D scene graph math, deterministic O(N) orbital constellation & scoped-subtree
//! layout, perspective projection, front-to-back picking, and Canvas2D label sanitization.
//!
//! Designed for zero-allocation-per-frame WASM rendering via `aprender-present-lib`'s
//! `Scene3dBackend` (WebGL2 phosphor-glow + Canvas2D fallback).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::TAU;

/// Progressive 3D rendering tier selected at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RendererTier {
    /// Hardware WebGPU renderer.
    WebGpu,
    /// Hardware WebGL2 additive phosphor-glow renderer.
    WebGl2,
    /// Software/2D Canvas painter's-algorithm fallback.
    Canvas2d,
    /// Accessible HTML static table fallback.
    StaticReport,
}

impl RendererTier {
    /// Short telemetry badge label for UI status pills.
    #[must_use]
    pub const fn pill_label(self) -> &'static str {
        match self {
            Self::WebGpu => "tier: webgpu",
            Self::WebGl2 => "tier: webgl2",
            Self::Canvas2d => "tier: canvas2d",
            Self::StaticReport => "tier: static",
        }
    }
}

/// 3D vector in world or camera space.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    /// Construct a new 3D vector.
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Component-wise addition.
    #[must_use]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    /// Component-wise subtraction.
    #[must_use]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    /// Dot product.
    #[must_use]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    /// Linear interpolation between `self` and `o`.
    #[must_use]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        Self::new(
            self.x + (o.x - self.x) * t,
            self.y + (o.y - self.y) * t,
            self.z + (o.z - self.z) * t,
        )
    }

    /// Euclidean length.
    #[must_use]
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
}

/// Domain-agnostic input descriptor for 3D hierarchical orbital layout.
#[derive(Debug, Clone, Copy)]
pub struct Scene3dNodeInput<'a> {
    /// Unique node identifier.
    pub id: &'a str,
    /// Optional parent node identifier.
    pub parent_id: Option<&'a str>,
    /// Hierarchy tier (`0` = top-level root/destination, `2` = course, `4` = lesson, `5` = leaf).
    pub tier: u8,
    /// Sort priority (higher sorts earlier within siblings, e.g. risk score).
    pub priority: u16,
}

/// Positioned node in 3D world space.
#[derive(Debug, Clone, Copy)]
pub struct LayoutNode3d {
    /// Original slice index.
    pub idx: usize,
    /// 3D world position.
    pub pos: Vec3,
    /// Base sphere radius in world units.
    pub base_radius: f32,
}

/// Screen-space projected node sorted back-to-front by `cam_z`.
#[derive(Debug, Clone, Copy)]
pub struct ProjectedNode3d {
    /// Original slice index.
    pub idx: usize,
    /// Screen X coordinate in CSS pixels.
    pub sx: f32,
    /// Screen Y coordinate in CSS pixels.
    pub sy: f32,
    /// Camera-space forward depth.
    pub cam_z: f32,
    /// Projected screen radius in pixels.
    pub radius_px: f32,
}

/// Spherical orbit camera with target pan and vertical FOV.
#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_rad: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::default(),
            yaw: 0.52,
            pitch: 0.34,
            distance: 760.0,
            fov_y_rad: 0.82,
        }
    }
}

/// Smooth cubic-ease fly-to camera transition (snaps immediately under reduced motion).
#[derive(Debug, Clone, Copy)]
pub struct FlyToAnim {
    pub from_target: Vec3,
    pub to_target: Vec3,
    pub from_dist: f32,
    pub to_dist: f32,
    pub elapsed_ms: f32,
    pub duration_ms: f32,
}

/// Deterministic Fibonacci-sphere unit direction for index `i` of `count` (golden angle).
fn fibonacci_dir(i: usize, count: usize) -> Vec3 {
    if count <= 1 {
        return Vec3::new(0.0, -1.0, 0.0);
    }
    let golden = 2.399_963_2_f32;
    let t = (i as f32 + 0.5) / (count as f32);
    let y = 1.0 - 2.0 * t;
    let r = (1.0 - y * y).max(0.0).sqrt();
    let theta = golden * (i as f32);
    Vec3::new(r * theta.cos(), y, r * theta.sin())
}

/// Deterministic O(N) 3D Clustered Orbital Constellation layout.
///
/// Automatically detects single-root scoped subtrees (`roots.len() == 1 && root.tier >= 2`)
/// and centers them at the world origin with expanded shell radii for focused inspection.
#[must_use]
pub fn compute_orbital_tree_layout(nodes: &[Scene3dNodeInput<'_>]) -> Vec<LayoutNode3d> {
    let n = nodes.len();
    if n == 0 {
        return Vec::new();
    }
    let id_map: HashMap<&str, usize> = nodes.iter().enumerate().map(|(i, nd)| (nd.id, i)).collect();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roots: Vec<usize> = Vec::new();
    for (i, nd) in nodes.iter().enumerate() {
        match nd.parent_id.and_then(|p| id_map.get(p).copied()) {
            Some(pi) => children[pi].push(i),
            None => roots.push(i),
        }
    }
    for kids in &mut children {
        kids.sort_by(|&a, &b| {
            nodes[b]
                .priority
                .cmp(&nodes[a].priority)
                .then_with(|| nodes[a].id.cmp(nodes[b].id))
        });
    }
    roots.sort_by(|&a, &b| nodes[a].id.cmp(nodes[b].id));

    let is_scoped = roots.len() == 1 && nodes[roots[0]].tier >= 2;
    let mut out: Vec<LayoutNode3d> = (0..n)
        .map(|idx| LayoutNode3d {
            idx,
            pos: Vec3::default(),
            base_radius: node_base_radius(nodes[idx].tier, is_scoped),
        })
        .collect();

    if is_scoped {
        place_children_scoped(roots[0], nodes, &children, &mut out);
        center_layout_at_origin(&mut out);
        return out;
    }

    let r_count = roots.len().max(1);
    for (ri, &root) in roots.iter().enumerate() {
        let ang = TAU * (ri as f32) / (r_count as f32);
        let r_dest = if r_count == 1 { 0.0 } else { 220.0 };
        out[root].pos = Vec3::new(r_dest * ang.cos(), 180.0, r_dest * ang.sin());
        place_children_global(root, nodes, &children, &mut out);
    }
    out
}

fn node_base_radius(tier: u8, is_scoped: bool) -> f32 {
    if is_scoped {
        match tier {
            2 => 16.0,
            3 => 12.0,
            4 => 14.0,
            _ => 6.8,
        }
    } else {
        match tier {
            0 => 18.0,
            1 => 14.0,
            2 => 11.0,
            3 => 7.5,
            4 => 6.0,
            _ => 4.2,
        }
    }
}

fn place_children_scoped(
    root: usize,
    nodes: &[Scene3dNodeInput<'_>],
    children: &[Vec<usize>],
    out: &mut [LayoutNode3d],
) {
    let mut stack = vec![root];
    while let Some(u) = stack.pop() {
        let ppos = out[u].pos;
        let kids = &children[u];
        let klen = kids.len();
        for (i, &c) in kids.iter().enumerate() {
            let dir = fibonacci_dir(i, klen);
            let offset = match nodes[c].tier {
                3 => ring_offset(i, klen, 92.0, -44.0, -36.0),
                4 => ring_offset(i, klen, 66.0, -34.0, -30.0),
                _ => {
                    let shell = 78.0 + ((i % 3) as f32) * 28.0;
                    Vec3::new(dir.x * shell, dir.y * shell, dir.z * shell)
                }
            };
            out[c].pos = ppos.add(offset);
            stack.push(c);
        }
    }
}

fn ring_offset(i: usize, klen: usize, radius: f32, single_y: f32, multi_y: f32) -> Vec3 {
    if klen <= 1 {
        Vec3::new(0.0, single_y, 0.0)
    } else {
        let ang = TAU * (i as f32) / (klen as f32);
        Vec3::new(radius * ang.cos(), multi_y, radius * ang.sin())
    }
}

fn place_children_global(
    root: usize,
    nodes: &[Scene3dNodeInput<'_>],
    children: &[Vec<usize>],
    out: &mut [LayoutNode3d],
) {
    let mut stack = vec![root];
    while let Some(u) = stack.pop() {
        let ppos = out[u].pos;
        let kids = &children[u];
        let klen = kids.len();
        for (i, &c) in kids.iter().enumerate() {
            let dir = fibonacci_dir(i, klen);
            let offset = match nodes[c].tier {
                1 => {
                    let ang = TAU * (i as f32) / (klen.max(1) as f32);
                    let r = if klen <= 1 { 0.0 } else { 58.0 };
                    Vec3::new(r * ang.cos(), -65.0, r * ang.sin())
                }
                2 => {
                    let ang = TAU * (i as f32) / (klen.max(1) as f32) + 0.35;
                    let r = 105.0 + (i % 3) as f32 * 38.0;
                    let y_off = -90.0 - ((i % 4) as f32) * 32.0;
                    Vec3::new(r * ang.cos(), y_off, r * ang.sin())
                }
                3 => Vec3::new(dir.x * 42.0, -34.0 + dir.y * 16.0, dir.z * 42.0),
                4 => Vec3::new(dir.x * 32.0, -28.0 + dir.y * 14.0, dir.z * 32.0),
                _ => {
                    let shell = 28.0 + ((i % 3) as f32) * 14.0;
                    Vec3::new(dir.x * shell, dir.y * shell, dir.z * shell)
                }
            };
            out[c].pos = ppos.add(offset);
            stack.push(c);
        }
    }
}

fn center_layout_at_origin(out: &mut [LayoutNode3d]) {
    if out.is_empty() {
        return;
    }
    let inv = 1.0 / (out.len() as f32);
    let mut sum = Vec3::default();
    for ln in out.iter() {
        sum = sum.add(ln.pos);
    }
    let centroid = Vec3::new(sum.x * inv, sum.y * inv, sum.z * inv);
    for ln in out.iter_mut() {
        ln.pos = ln.pos.sub(centroid);
    }
}

/// Compute optimal default orbit camera framing for global or scoped layouts.
#[must_use]
pub fn fit_camera_for_layout(layout: &[LayoutNode3d], scoped: bool) -> OrbitCamera {
    let mut cam = OrbitCamera::default();
    if !scoped || layout.is_empty() {
        return cam;
    }
    let max_r = layout
        .iter()
        .map(|ln| ln.pos.length() + ln.base_radius)
        .fold(60.0f32, f32::max);
    let dist = (max_r / (cam.fov_y_rad * 0.5).tan().max(0.1)) * 1.35;
    cam.distance = dist.clamp(240.0, 520.0);
    cam
}

/// Project 3D layout nodes into screen space and sort back-to-front by `cam_z`.
#[must_use]
pub fn project_scene(
    layout: &[LayoutNode3d],
    cam: &OrbitCamera,
    width: f32,
    height: f32,
) -> Vec<ProjectedNode3d> {
    let cp = cam.pitch.cos();
    let sp = cam.pitch.sin();
    let cy = cam.yaw.cos();
    let sy = cam.yaw.sin();
    let eye = Vec3::new(
        cam.target.x + cam.distance * cp * sy,
        cam.target.y + cam.distance * sp,
        cam.target.z + cam.distance * cp * cy,
    );
    let forward = Vec3::new(-cp * sy, -sp, -cp * cy);
    let right = Vec3::new(cy, 0.0, -sy);
    let up = Vec3::new(-sp * sy, cp, -sp * cy);
    let focal = (height * 0.5) / (cam.fov_y_rad * 0.5).tan().max(0.01);

    let mut proj = Vec::with_capacity(layout.len());
    for ln in layout {
        let rel = ln.pos.sub(eye);
        let cz = rel.dot(forward);
        if cz <= 12.0 {
            continue;
        }
        let cx = rel.dot(right);
        let cy_cam = rel.dot(up);
        let sx = width * 0.5 + cx * focal / cz;
        let sy_scr = height * 0.5 - cy_cam * focal / cz;
        let r_px = (ln.base_radius * focal / cz).clamp(3.2, 30.0);
        proj.push(ProjectedNode3d {
            idx: ln.idx,
            sx,
            sy: sy_scr,
            cam_z: cz,
            radius_px: r_px,
        });
    }
    proj.sort_by(|a, b| b.cam_z.total_cmp(&a.cam_z));
    proj
}

/// Front-to-back picking against painter-sorted projected nodes.
#[must_use]
pub fn pick_node(projected: &[ProjectedNode3d], px: f32, py: f32) -> Option<usize> {
    for p in projected.iter().rev() {
        let dx = px - p.sx;
        let dy = py - p.sy;
        let hit = p.radius_px + 7.0;
        if dx * dx + dy * dy <= hit * hit {
            return Some(p.idx);
        }
    }
    None
}

/// Step camera fly-to animation; snaps in 1 frame when `reduced_motion == true`.
pub fn step_fly_to(
    cam: &mut OrbitCamera,
    anim: &mut Option<FlyToAnim>,
    dt_ms: f32,
    reduced_motion: bool,
) {
    let Some(a) = anim.as_mut() else {
        return;
    };
    if reduced_motion || a.duration_ms <= 0.0 {
        cam.target = a.to_target;
        cam.distance = a.to_dist;
        *anim = None;
        return;
    }
    a.elapsed_ms += dt_ms.max(0.0);
    let t = (a.elapsed_ms / a.duration_ms).clamp(0.0, 1.0);
    let eased = 1.0 - (1.0 - t).powi(3);
    cam.target = a.from_target.lerp(a.to_target, eased);
    cam.distance = a.from_dist + (a.to_dist - a.from_dist) * eased;
    if t >= 1.0 {
        *anim = None;
    }
}

/// Pure-Rust Canvas2D label sanitizer: strips C0/C1 controls, Unicode BiDi overrides,
/// and zero-width characters; truncates to at most 48 characters.
#[must_use]
pub fn sanitize_canvas_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(48));
    let mut count = 0usize;
    for ch in raw.chars() {
        let code = ch as u32;
        let is_ctrl = ch.is_control();
        let is_bidi = matches!(code, 0x202A..=0x202E | 0x2066..=0x2069 | 0x200B..=0x200F | 0xFEFF);
        if is_ctrl || is_bidi {
            continue;
        }
        if count >= 47 {
            out.push('…');
            break;
        }
        out.push(ch);
        count += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbital_layout_projection_picking_and_scoped_fit() {
        let inputs = [
            Scene3dNodeInput {
                id: "dest:coursera",
                parent_id: None,
                tier: 0,
                priority: 700,
            },
            Scene3dNodeInput {
                id: "course:paiml-sandbox",
                parent_id: Some("dest:coursera"),
                tier: 2,
                priority: 500,
            },
        ];
        let layout = compute_orbital_tree_layout(&inputs);
        assert_eq!(layout.len(), 2);
        assert!(layout[0].pos.y > layout[1].pos.y);

        let cam = OrbitCamera::default();
        let proj = project_scene(&layout, &cam, 1080.0, 680.0);
        assert_eq!(proj.len(), 2);
        assert_eq!(pick_node(&proj, proj[1].sx, proj[1].sy), Some(proj[1].idx));

        // Scoped single-root subtree centers at origin and auto-fits closer than global 760
        let scoped_inputs = [
            Scene3dNodeInput {
                id: "course:paiml-sandbox",
                parent_id: None,
                tier: 2,
                priority: 0,
            },
            Scene3dNodeInput {
                id: "asset:paiml-sandbox:m01",
                parent_id: Some("course:paiml-sandbox"),
                tier: 5,
                priority: 0,
            },
        ];
        let scoped_layout = compute_orbital_tree_layout(&scoped_inputs);
        let fit = fit_camera_for_layout(&scoped_layout, true);
        assert!(fit.distance < 760.0 && fit.distance >= 240.0);
    }

    #[test]
    fn fly_to_reduced_motion_and_label_sanitizer() {
        let mut cam = OrbitCamera::default();
        let mut anim = Some(FlyToAnim {
            from_target: cam.target,
            to_target: Vec3::new(10.0, 20.0, 30.0),
            from_dist: cam.distance,
            to_dist: 300.0,
            elapsed_ms: 0.0,
            duration_ms: 420.0,
        });
        step_fly_to(&mut cam, &mut anim, 16.0, true);
        assert!(anim.is_none());
        assert!((cam.distance - 300.0).abs() < 1e-3);

        let clean = sanitize_canvas_label("bad\u{202E}\x00\x1btitle");
        assert_eq!(clean, "badtitle");
    }
}
