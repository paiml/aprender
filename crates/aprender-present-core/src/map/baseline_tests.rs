//! Headless 10,530-cell baseline (APR-MAP-001 MAP-5, row #7513, issue #7513).
//!
//! A 117 x 90 pointy-top grid is driven through the camera, the culling, the level-of-detail
//! tier and the layer-cache scheduler for one fixed pan/zoom script. Visible-cell counts are
//! checked against a brute-force oracle that projects each cell through `screen_at`, which is a
//! different computation from the box test `visible_indices` uses. Render counts are asserted
//! exactly. Wall-clock time is not measured here: the spec records it as a baseline only.

use super::*;

/// Columns of the headless grid.
const COLS: u32 = 117;
/// Rows of the headless grid.
const ROWS: u32 = 90;
const VIEWPORT: (f64, f64) = (800.0, 600.0);
const START: (f64, f64) = (50.0, 40.0);
const START_SCALE: f64 = 10.0;
/// Zoom anchor, the screen centre of the viewport.
const ANCHOR: (f64, f64) = (400.0, 300.0);

/// Pointy-top hex cells of radius 1 world unit, row-major. Odd rows are shifted half a column.
fn grid() -> Vec<Bounds> {
    let sqrt3 = 3f64.sqrt();
    let half_w = sqrt3 / 2.0;
    let mut cells = Vec::with_capacity((COLS * ROWS) as usize);
    for row in 0..ROWS {
        let shift = if row % 2 == 1 { 0.5 } else { 0.0 };
        for col in 0..COLS {
            let cx = sqrt3 * (f64::from(col) + shift);
            let cy = 1.5 * f64::from(row);
            let min = (cx - half_w, cy - 1.0);
            let max = (cx + half_w, cy + 1.0);
            cells.push(Bounds::new(min, max).expect("cell box"));
        }
    }
    cells
}

/// Brute force: a cell is drawn when its projected box meets the viewport in screen pixels.
fn oracle_visible(camera: &Camera2D, cells: &[Bounds]) -> Vec<usize> {
    let scale = camera.scale();
    let half_w_px = 3f64.sqrt() / 2.0 * scale;
    let half_h_px = scale;
    let (vw, vh) = VIEWPORT;
    cells
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            let (min, max) = (b.min(), b.max());
            let centre = ((min.0 + max.0) / 2.0, (min.1 + max.1) / 2.0);
            let (sx, sy) = camera.screen_at(centre);
            sx + half_w_px >= 0.0
                && sx - half_w_px <= vw
                && sy + half_h_px >= 0.0
                && sy - half_h_px <= vh
        })
        .map(|(i, _)| i)
        .collect()
}

/// Asserts the culled set equals the oracle, and returns how many cells the frame draws.
fn drawn_cells(camera: &Camera2D, cells: &[Bounds]) -> usize {
    let culled = visible_indices(camera, cells, 0.0).expect("cull");
    assert_eq!(
        culled,
        oracle_visible(camera, cells),
        "cull disagrees with the oracle"
    );
    culled.len()
}

#[test]
fn baseline_grid_has_10530_cells() {
    assert_eq!(grid().len(), 10_530);
}

/// One frame of the script: the event, the renders it caused, the cells drawn after it, and the
/// level-of-detail tier of the hex radius (`scale` pixels per world unit, radius 1).
struct Frame {
    renders: Renders,
    drawn: usize,
    tier: LodTier,
}

#[test]
fn baseline_counts_are_exact_for_the_fixed_script() {
    let cells = grid();
    let camera = Camera2D::new(START, START_SCALE, VIEWPORT).expect("camera");
    let (mut layers, first) = Layers::new(camera, None);
    assert_eq!(
        first.renders,
        Renders {
            base: 1,
            lens: 0,
            overlay: 1
        }
    );
    assert_eq!(drawn_cells(layers.camera(), &cells), 1974, "start frame");

    // Each step: (event, expected renders, expected cells drawn, expected LOD tier).
    let steps: [(Event, Renders, usize, LodTier); 6] = [
        // A pan of 100 px stays inside the 160 px cache margin: the static layers are reused.
        (
            Event::Pan {
                dx_px: 100.0,
                dy_px: 0.0,
            },
            Renders {
                base: 0,
                lens: 0,
                overlay: 0,
            },
            1974,
            LodTier::Mid,
        ),
        // 200 px from the cached raster: base and overlay repaint once each, no lens.
        (
            Event::Pan {
                dx_px: 100.0,
                dy_px: 0.0,
            },
            Renders {
                base: 1,
                lens: 0,
                overlay: 1,
            },
            1722,
            LodTier::Mid,
        ),
        // Back to 150 px from the raster: inside the margin again.
        (
            Event::Pan {
                dx_px: -50.0,
                dy_px: 0.0,
            },
            Renders {
                base: 0,
                lens: 0,
                overlay: 0,
            },
            1848,
            LodTier::Mid,
        ),
        // Zoom motion moves the camera and renders nothing.
        (
            Event::ZoomMotion {
                anchor: ANCHOR,
                scale: 16.0,
            },
            Renders {
                base: 0,
                lens: 0,
                overlay: 0,
            },
            780,
            LodTier::Mid,
        ),
        (
            Event::ZoomMotion {
                anchor: ANCHOR,
                scale: 24.0,
            },
            Renders {
                base: 0,
                lens: 0,
                overlay: 0,
            },
            360,
            LodTier::Near,
        ),
        // The settle paints each uncovered layer exactly once.
        (
            Event::ZoomSettle,
            Renders {
                base: 1,
                lens: 0,
                overlay: 1,
            },
            360,
            LodTier::Near,
        ),
    ];
    let mut frames = Vec::with_capacity(steps.len());
    let mut tier_changes = 0;
    let mut last_tier = LodTier::Mid;
    for (event, want_renders, want_drawn, want_tier) in steps {
        let out = layers.handle(event).expect("handle");
        let frame = Frame {
            renders: out.renders,
            drawn: drawn_cells(layers.camera(), &cells),
            tier: tier_for_radius(layers.camera().scale()).expect("tier"),
        };
        assert_eq!(frame.renders, want_renders, "renders after {event:?}");
        assert_eq!(frame.drawn, want_drawn, "cells drawn after {event:?}");
        assert_eq!(frame.tier, want_tier, "LOD tier after {event:?}");
        if frame.tier != last_tier {
            tier_changes += 1;
            last_tier = frame.tier;
        }
        frames.push(frame);
    }
    assert_eq!(frames.len(), 6);
    assert_eq!(
        tier_changes, 1,
        "the zoom crosses exactly one LOD boundary (22 px)"
    );
    assert!(!layers.is_moving(), "the settle ends the zoom");
}
