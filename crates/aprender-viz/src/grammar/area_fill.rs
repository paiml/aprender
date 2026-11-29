//! PMAT-7507: the solid fill under an area series on a palette theme.
//!
//! The points of a series are sorted by pixel x (stable, so ties keep their order). Every pixel
//! column from the first point's column up to the last point's column is blended once, from the
//! top edge down to the baseline. The top edge of a column is the straight line through the two
//! points on either side of it, evaluated at the column's own x and clamped to that segment. A
//! point whose x or y has no finite pixel is dropped before the sort, so the points either side of
//! it are joined directly: the fill and the top line both bridge over it.

use crate::color::Rgba;
use crate::framebuffer::Framebuffer;

/// One point of an area series: its data value and its pixel position, both finite.
#[derive(Clone, Copy, Debug)]
pub(super) struct Point {
    pub(super) xv: f32,
    pub(super) yv: f32,
    pub(super) xp: f32,
    pub(super) yp: f32,
}

/// The pixel rectangle a fill is drawn into: columns `x0..x1` and rows `y0..y1`, half-open. It is a
/// panel's rectangle cut to the canvas, so no fill reaches the axis margin or a neighbouring panel.
#[derive(Clone, Copy, Debug)]
pub(super) struct Clip {
    x0: i64,
    x1: i64,
    y0: i64,
    y1: i64,
}

impl Clip {
    /// The pixel rectangle `(x, y, w, h)`, cut to the canvas of `fb`.
    pub(super) fn new(fb: &Framebuffer, (x, y, w, h): (u32, u32, u32, u32)) -> Self {
        let (x, y) = (i64::from(x), i64::from(y));
        Self {
            x0: x,
            x1: (x + i64::from(w)).min(i64::from(fb.width())),
            y0: y,
            y1: (y + i64::from(h)).min(i64::from(fb.height())),
        }
    }
}

/// The points of `xs` and `ys` whose x and y both map to a finite pixel, sorted by pixel x.
pub(super) fn points(
    xs: &[f32],
    ys: &[f32],
    px: impl Fn(f32) -> Option<f32>,
    py: impl Fn(f32) -> Option<f32>,
) -> Vec<Point> {
    let mut pts: Vec<Point> = xs
        .iter()
        .zip(ys)
        .filter_map(|(&xv, &yv)| Some(Point { xv, yv, xp: px(xv)?, yp: py(yv)? }))
        .collect();
    pts.sort_by(|a, b| a.xp.total_cmp(&b.xp));
    pts
}

/// Blend the columns of the series, each once, from its top edge down to `baseline`, inside `clip`.
pub(super) fn fill(fb: &mut Framebuffer, pts: &[Point], baseline: f32, colour: Rgba, clip: Clip) {
    for pair in pts.windows(2) {
        fill_span(fb, &pair[0], &pair[1], baseline, colour, clip);
    }
    if let Some(last) = pts.last() {
        fill_column(fb, column(last.xp), f64::from(last.yp), baseline, colour, clip);
    }
}

/// The slice of one point on a palette theme: its column from its top down to `baseline`, inside
/// `clip`, then its own pixel again at full opacity. A one-row category series is drawn so.
pub(super) fn slice(fb: &mut Framebuffer, pt: &Point, baseline: f32, colour: Rgba, clip: Clip) {
    let c = column(pt.xp);
    fill_column(fb, c, f64::from(pt.yp), baseline, colour, clip);
    let top = column(pt.yp);
    if (clip.x0..clip.x1).contains(&c) && (clip.y0..clip.y1).contains(&top) {
        let opaque = Rgba::new(colour.r, colour.g, colour.b, 255);
        fb.blend_pixel(c as u32, top as u32, opaque);
    }
}

/// The column of pixel x `x`, truncated as the slices of `render_area` truncate theirs.
fn column(x: f32) -> i64 {
    x as i64
}

/// The columns from `a`'s up to, not including, `b`'s. Each takes the top edge of the segment at
/// its own column. Consecutive spans share no column, so no column is blended twice.
fn fill_span(fb: &mut Framebuffer, a: &Point, b: &Point, baseline: f32, colour: Rgba, clip: Clip) {
    let (first, end) = (column(a.xp), column(b.xp));
    for c in first.max(clip.x0)..end.min(clip.x1) {
        fill_column(fb, c, top_edge(a, b, c), baseline, colour, clip);
    }
}

/// The top edge at column `c` of the segment from `a` to `b`: linear in pixel x, clamped to the
/// segment. The span that calls this has `a.xp < b.xp`, so the division is over a positive width.
fn top_edge(a: &Point, b: &Point, c: i64) -> f64 {
    let (x0, x1) = (f64::from(a.xp), f64::from(b.xp));
    let t = ((c as f64 - x0) / (x1 - x0)).clamp(0.0, 1.0);
    let (y0, y1) = (f64::from(a.yp), f64::from(b.yp));
    y0 + t * (y1 - y0)
}

/// Blend column `c` from `edge` down to `baseline`, on the rows of `clip` only. A column outside
/// `clip` is not walked at all, so an extreme edge costs no more than the clipped height.
fn fill_column(fb: &mut Framebuffer, c: i64, edge: f64, baseline: f32, colour: Rgba, clip: Clip) {
    if !(clip.x0..clip.x1).contains(&c) {
        return;
    }
    let base = f64::from(baseline);
    let first = (edge.min(base) as i64).max(clip.y0);
    let last = (edge.max(base) as i64).min(clip.y1 - 1);
    for row in first..=last {
        fb.blend_pixel(c as u32, row as u32, colour);
    }
}
