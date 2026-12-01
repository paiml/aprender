//! Scatter and legend brushing for the map lab (APR-MAP-001 MAP-7, PMAT-7770).
//!
//! Target-neutral: pure functions from lens columns and pixel boxes to cell ids and draw
//! commands. The scatter plots one point per cell, x = the active lens value, y = a second lens
//! value, both in `[0, 1]`, with y growing upwards. The legend is the histogram of the active
//! lens over `LEGEND_DOMAIN`. The browser glue only reads pointers and paints the commands.

use std::collections::BTreeSet;

use super::histogram::{Brush, Histogram, HISTOGRAM_BINS};
use super::lens::{Lens, Scale};
use super::{check_finite, check_point, check_scale, EntityId, MapError};
use crate::draw::{BoxStyle, DrawCommand};
use crate::{Color, CornerRadius, Rect};

/// Value domain of the legend, and of both scatter axes.
pub const LEGEND_DOMAIN: (f64, f64) = (0.0, 1.0);

/// Colour of a scatter point inside the highlight range.
const LIT: [f32; 3] = [0.95, 0.85, 0.20];
/// Colour of a scatter point outside the highlight range.
const DIM: [f32; 3] = [0.10, 0.20, 0.60];
/// Colour of a legend bar.
const BAR: [f32; 3] = [0.55, 0.55, 0.55];
/// Side of a scatter mark in pixels.
const MARK_PX: f64 = 3.0;

/// Pixel position of one cell on a `size` scatter: x grows right, y grows up from the bottom.
///
/// Refuses a non-finite value and a size that is not finite and strictly positive.
pub fn scatter_point(x: f32, y: f32, size: (f64, f64)) -> Result<(f64, f64), MapError> {
    let (w, h) = (
        check_scale(size.0, "width")?,
        check_scale(size.1, "height")?,
    );
    check_finite(f64::from(x), "value")?;
    check_finite(f64::from(y), "value")?;
    Ok((f64::from(x) * w, h - f64::from(y) * h))
}

/// Ids of the cells whose scatter point lies inside the box with corners `a` and `b`, both
/// edges included. The corners may come in either order.
///
/// `xs` and `ys` are parallel. Refuses unequal lengths and a non-finite corner.
pub fn rect_cells(
    xs: &[f32],
    ys: &[f32],
    size: (f64, f64),
    a: (f64, f64),
    b: (f64, f64),
) -> Result<BTreeSet<EntityId>, MapError> {
    if xs.len() != ys.len() {
        return Err(MapError::LengthMismatch);
    }
    check_point(a, "brush start")?;
    check_point(b, "brush end")?;
    let (x0, x1) = (a.0.min(b.0), a.0.max(b.0));
    let (y0, y1) = (a.1.min(b.1), a.1.max(b.1));
    let mut hits = BTreeSet::new();
    for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
        let (px, py) = scatter_point(x, y, size)?;
        let Ok(id) = EntityId::try_from(i) else {
            continue;
        };
        if (x0..=x1).contains(&px) && (y0..=y1).contains(&py) {
            hits.insert(id);
        }
    }
    Ok(hits)
}

/// The value range under two legend x positions, in pixels from the left edge of a legend
/// `width` pixels wide. The positions may come in either order; positions outside the legend
/// clamp to its ends.
pub fn legend_range(width: f64, x0: f64, x1: f64) -> Result<(f64, f64), MapError> {
    let width = check_scale(width, "legend width")?;
    check_finite(x0, "legend position")?;
    check_finite(x1, "legend position")?;
    let (lo_px, hi_px) = (x0.min(x1), x0.max(x1));
    let (dlo, dhi) = LEGEND_DOMAIN;
    let at = |px: f64| dlo + (px / width).clamp(0.0, 1.0) * (dhi - dlo);
    Ok((at(lo_px), at(hi_px)))
}

/// Ids of the cells whose value lies in `[lo, hi]`, both bounds included. A NaN value is never
/// selected. Refuses a non-finite bound and `lo > hi`.
pub fn range_cells(values: &[f32], lo: f64, hi: f64) -> Result<BTreeSet<EntityId>, MapError> {
    let brush = Brush::new(lo, hi)?;
    Ok(values
        .iter()
        .enumerate()
        .filter(|(_, &v)| brush.contains(f64::from(v)))
        .filter_map(|(i, _)| EntityId::try_from(i).ok())
        .collect())
}

/// One square mark per cell at its scatter point: lit when the cell id is in `lit`.
///
/// Refuses unequal lengths and the same bad values and sizes as [`scatter_point`].
pub fn scatter_commands(
    xs: &[f32],
    ys: &[f32],
    size: (f64, f64),
    lit: &BTreeSet<EntityId>,
) -> Result<Vec<DrawCommand>, MapError> {
    if xs.len() != ys.len() {
        return Err(MapError::LengthMismatch);
    }
    let mut out = Vec::with_capacity(xs.len());
    for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
        let (px, py) = scatter_point(x, y, size)?;
        let is_lit = EntityId::try_from(i).is_ok_and(|id| lit.contains(&id));
        let rgb = if is_lit { LIT } else { DIM };
        out.push(DrawCommand::Rect {
            bounds: Rect::new(
                (px - MARK_PX / 2.0) as f32,
                (py - MARK_PX / 2.0) as f32,
                MARK_PX as f32,
                MARK_PX as f32,
            ),
            radius: CornerRadius::ZERO,
            style: BoxStyle::fill(Color::rgb(rgb[0], rgb[1], rgb[2])),
        });
    }
    Ok(out)
}

/// One bar per histogram bin of `values` over `LEGEND_DOMAIN`, on a `size` legend. The tallest
/// bar fills the height.
///
/// Refuses a size that is not finite and strictly positive, and a value domain the lens refuses.
pub fn legend_commands(values: &[f32], size: (f64, f64)) -> Result<Vec<DrawCommand>, MapError> {
    let (w, h) = (
        check_scale(size.0, "legend width")?,
        check_scale(size.1, "legend height")?,
    );
    let column = values.iter().map(|&v| Some(f64::from(v))).collect();
    let lens = Lens::new(0, "legend", Scale::Linear, LEGEND_DOMAIN, column)?;
    let hist = Histogram::of(&lens, HISTOGRAM_BINS)?;
    let tallest = hist.counts().iter().copied().max().unwrap_or(0).max(1);
    let bar_w = w / HISTOGRAM_BINS as f64;
    Ok(hist
        .counts()
        .iter()
        .enumerate()
        .map(|(i, &count)| {
            let bar_h = h * f64::from(count) / f64::from(tallest);
            DrawCommand::Rect {
                bounds: Rect::new(
                    (i as f64 * bar_w) as f32,
                    (h - bar_h) as f32,
                    bar_w as f32,
                    bar_h as f32,
                ),
                radius: CornerRadius::ZERO,
                style: BoxStyle::fill(Color::rgb(BAR[0], BAR[1], BAR[2])),
            }
        })
        .collect())
}

#[cfg(test)]
#[path = "brush_scatter_tests.rs"]
mod tests;
