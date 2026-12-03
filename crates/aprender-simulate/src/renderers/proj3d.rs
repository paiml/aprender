//! Perspective projection for the CPU reference 3D rasterizer (SIM3D P2).
//!
//! The camera sits at the origin and looks down +z. Only `+`, `-`, `*` and `/` are used, with
//! no `sin`, `cos` or `sqrt`, because those are not bit-exact across hosts.

use crate::engine::state::Vec3;

/// Pinhole camera at the origin looking down +z, with a `width x height` viewport.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera3 {
    /// Focal length in pixels.
    pub focal: f64,
    /// Viewport width in pixels.
    pub width: f64,
    /// Viewport height in pixels.
    pub height: f64,
}

/// Projects `p` to `(px, py, depth)` in pixels. `None` when `p.z <= 0`, or when any input is
/// not finite.
#[must_use]
pub fn project_point(cam: &Camera3, p: Vec3) -> Option<(f64, f64, f64)> {
    let finite = [cam.focal, cam.width, cam.height, p.x, p.y, p.z]
        .iter()
        .all(|v| v.is_finite());
    if !finite || p.z <= 0.0 {
        return None;
    }
    let px = cam.width / 2.0 + cam.focal * p.x / p.z;
    let py = cam.height / 2.0 - cam.focal * p.y / p.z;
    Some((px, py, p.z))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cam() -> Camera3 {
        Camera3 {
            focal: 100.0,
            width: 200.0,
            height: 100.0,
        }
    }

    #[test]
    fn project_point_pins_literals() {
        assert_eq!(
            project_point(&cam(), Vec3::new(1.0, 2.0, 10.0)),
            Some((110.0, 30.0, 10.0))
        );
        assert_eq!(project_point(&cam(), Vec3::new(0.0, 0.0, 0.0)), None);
        assert_eq!(project_point(&cam(), Vec3::new(1.0, 1.0, -5.0)), None);
        assert_eq!(project_point(&cam(), Vec3::new(f64::NAN, 0.0, 1.0)), None);
    }

    #[test]
    fn origin_axis_projects_to_the_viewport_centre() {
        assert_eq!(
            project_point(&cam(), Vec3::new(0.0, 0.0, 4.0)),
            Some((100.0, 50.0, 4.0))
        );
    }

    #[test]
    fn non_finite_camera_or_point_is_refused() {
        let bad_focal = Camera3 {
            focal: f64::INFINITY,
            ..cam()
        };
        assert_eq!(project_point(&bad_focal, Vec3::new(0.0, 0.0, 1.0)), None);
        assert_eq!(project_point(&cam(), Vec3::new(0.0, f64::NAN, 1.0)), None);
        assert_eq!(
            project_point(&cam(), Vec3::new(0.0, 0.0, f64::INFINITY)),
            None
        );
    }
}
