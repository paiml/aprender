//! Headless minimap for the map runtime (MAP-6, PMAT-7651).
//!
//! The minimap draws the whole mapped world at one uniform fit scale, anchored so that the world
//! minimum sits at minimap pixel (0, 0). `viewport_rect` gives the main camera's visible world box
//! in minimap pixels, and `world_at` inverts the fit so a click can recentre the camera. Drawing
//! is out of scope.

use super::{camera::Camera2D, check_coord, check_point, check_scale, cull::Bounds, MapError};

/// A minimap of a world box at a fixed pixel size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Minimap {
    world: Bounds,
    scale: f64,
}

impl Minimap {
    /// Fits `world` into `size_px` at one uniform scale, `min(w / world_w, h / world_h)`, anchored
    /// at minimap pixel (0, 0). Refuses a zero-area world, a size that is not finite and positive
    /// or beyond `MAX_COORD`, and a fit scale that is not finite and positive.
    pub fn new(world: Bounds, size_px: (f64, f64)) -> Result<Self, MapError> {
        let (wmin, wmax) = (world.min(), world.max());
        let ww = check_scale(wmax.0 - wmin.0, "world width")?;
        let wh = check_scale(wmax.1 - wmin.1, "world height")?;
        let sw = check_size(size_px.0, "minimap width")?;
        let sh = check_size(size_px.1, "minimap height")?;
        let scale = check_scale((sw / ww).min(sh / wh), "minimap scale")?;
        Ok(Self { world, scale })
    }

    /// The camera's visible world box, clamped to the mapped world, in minimap pixels. Each corner
    /// is clamped on each axis, so a camera wholly outside the world yields a zero-area box on the
    /// nearest world edge.
    pub fn viewport_rect(&self, cam: &Camera2D) -> Result<Bounds, MapError> {
        let (wmin, wmax) = (self.world.min(), self.world.max());
        let lo = clamp_to(cam.world_at((0.0, 0.0)), wmin, wmax);
        let hi = clamp_to(cam.world_at(cam.viewport()), wmin, wmax);
        Bounds::new(self.to_px(lo), self.to_px(hi))
    }

    /// World point under a minimap pixel: the inverse of the fit. Refuses a non-finite point, and a result that is non-finite or beyond `MAX_COORD`
    /// (a tiny fit scale amplifies the pixel).
    pub fn world_at(&self, p: (f64, f64)) -> Result<(f64, f64), MapError> {
        check_point(p, "minimap point")?;
        let wmin = self.world.min();
        let w = (wmin.0 + p.0 / self.scale, wmin.1 + p.1 / self.scale);
        check_point(w, "minimap world point")?;
        Ok(w)
    }

    /// Minimap pixel of a world point under the fit.
    fn to_px(self, w: (f64, f64)) -> (f64, f64) {
        let wmin = self.world.min();
        ((w.0 - wmin.0) * self.scale, (w.1 - wmin.1) * self.scale)
    }
}

/// Returns `v` when it is finite, strictly positive and within `MAX_COORD`.
fn check_size(v: f64, what: &'static str) -> Result<f64, MapError> {
    let v = check_scale(v, what)?;
    check_coord(v, what)?;
    Ok(v)
}

/// Clamps each axis of `p` into the box `[lo, hi]`.
fn clamp_to(p: (f64, f64), lo: (f64, f64), hi: (f64, f64)) -> (f64, f64) {
    (p.0.clamp(lo.0, hi.0), p.1.clamp(lo.1, hi.1))
}

#[cfg(test)]
#[path = "minimap_tests.rs"]
mod tests;
