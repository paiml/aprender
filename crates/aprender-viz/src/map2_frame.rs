//! MAP-2 smoke frame: the target-neutral half of the browser smoke (APR-MAP-001 row MAP-2,
//! PMAT-7510).
//!
//! `render_smoke_frame` projects one fixed lon/lat square with Mercator and fills it with the
//! even-odd polygon fill. The wasm export in `wasm_map2` puts the same frame on a canvas, and
//! `scripts/check_map2_smoke.sh` reads its pixels back from a headless Chrome screenshot. The
//! native test pins the same pixel table, so the expected colours are checked on every run.
//!
//! This is a test export for one projected polygon. It is not a plotting API.

use crate::color::Rgba;
use crate::error::{Error, Result};
use crate::framebuffer::Framebuffer;
use crate::geo::{fill_polygon_even_odd, Mercator, Projection};

/// Frame side in pixels. The smoke page shows this square at 1:1.
pub const MAP2_SIDE: u32 = 256;

/// Pixels per projected unit (the Mercator radius is 1).
pub const MAP2_SCALE: f64 = 280.0;

/// Fill colour of the smoke polygon. The smoke script expects exactly this value.
pub const MAP2_FILL: Rgba = Rgba::rgb(31, 119, 180);

/// Background. Pixels outside the polygon must hold exactly this value.
pub const MAP2_BACKGROUND: Rgba = Rgba::WHITE;

fn frame_err(e: impl std::fmt::Display) -> Error {
    Error::Rendering(e.to_string())
}

/// The one projected ring: a lon/lat square of 20 degrees either side of (0, 0), mapped by
/// Mercator and then into frame pixels with y pointing down.
///
/// # Errors
///
/// Returns an error if the projection refuses a corner.
pub fn smoke_rings() -> Result<Vec<Vec<(f64, f64)>>> {
    let proj = Mercator::new(0.0, 1.0).map_err(frame_err)?;
    let half = f64::from(MAP2_SIDE) / 2.0;
    let corners = [(-20.0, -20.0), (20.0, -20.0), (20.0, 20.0), (-20.0, 20.0)];
    let mut ring = Vec::with_capacity(corners.len());
    for (lon, lat) in corners {
        let (x, y) = proj.forward(lon, lat).map_err(frame_err)?;
        ring.push((half + x * MAP2_SCALE, half - y * MAP2_SCALE));
    }
    Ok(vec![ring])
}

/// Render the smoke frame: the background, then the one projected polygon.
///
/// # Errors
///
/// Returns an error if the projection or the fill refuses its input.
pub fn render_smoke_frame() -> Result<Framebuffer> {
    let mut fb = Framebuffer::new(MAP2_SIDE, MAP2_SIDE)?;
    fb.clear(MAP2_BACKGROUND);
    fill_polygon_even_odd(&mut fb, &smoke_rings()?, MAP2_FILL).map_err(frame_err)?;
    Ok(fb)
}

#[cfg(test)]
#[path = "map2_frame_tests.rs"]
mod map2_frame_tests;
