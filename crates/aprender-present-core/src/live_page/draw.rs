//! Browser-free drawing of a live page into `DrawCommand`s.

use super::{finite, ms, view::number, Page, Source, Token, Totals, STRIP_LEN};
use crate::{widget::TextStyle, Color, DrawCommand, Point, Rect, StrokeStyle};

const ROW_H: f32 = 16.0;

type Col = (usize, (usize, f64), (usize, f64));

fn drawable(v: Option<f64>, log: bool) -> Option<f64> {
    let x = finite(v)?;
    (!log).then_some(x).or_else(|| (x > 0.0).then(|| x.ln()))
}

fn flush_stretch(pts: &mut Vec<Point>, color: Color, out: &mut Vec<DrawCommand>) {
    let points = std::mem::take(pts);
    match points.len() {
        0 => {}
        1 => out.push(DrawCommand::filled_circle(points[0], 1.5, color)),
        _ => out.push(DrawCommand::Path {
            points,
            closed: false,
            style: StrokeStyle {
                color,
                width: 1.0,
                ..StrokeStyle::default()
            },
        }),
    }
}

/// One point for a column whose smallest and largest value are the same sample, else both
/// in the order they occurred.
fn push_column(col: Option<Col>, area: Rect, range: (f64, f64), pts: &mut Vec<Point>) {
    let Some((c, (lo_i, lo), (hi_i, hi))) = col else {
        return;
    };
    let (bottom, span) = (range.0 * 0.5, range.1 * 0.5 - range.0 * 0.5);
    let ys = if lo_i <= hi_i { [lo, hi] } else { [hi, lo] };
    for &v in &ys[..=usize::from(lo_i != hi_i)] {
        let t = if span == 0.0 {
            0.5
        } else {
            (v * 0.5 - bottom) / span
        };
        let y = area.y + ((1.0 - t) * f64::from(area.height)) as f32;
        pts.push(Point::new(area.x + c as f32, y));
    }
}

/// Draw one series into `area`, breaking the line at every unmeasured value.
pub fn curve(values: &[Option<f64>], area: Rect, log: bool, color: Color) -> Vec<DrawCommand> {
    let edges = [area.x, area.y, area.x + area.width, area.y + area.height];
    if !edges.into_iter().all(f32::is_finite) || area.width < 0.0 || area.height < 0.0 {
        return Vec::new();
    }
    let mut iter = values.iter().filter_map(|&v| drawable(v, log));
    let Some(first) = iter.next() else {
        return Vec::new();
    };
    let (lo, hi) = iter.fold((first, first), |(a, b), v| (a.min(v), b.max(v)));
    let cols = area.width.floor().max(1.0) as usize;
    let denom = (values.len() - 1).max(1) as u128;
    let (mut out, mut pts, mut col) = (Vec::new(), Vec::new(), None::<Col>);
    let seq = values.iter().copied().enumerate();
    for (i, raw) in seq.chain([(values.len(), None)]) {
        let Some(v) = drawable(raw, log) else {
            push_column(col.take(), area, (lo, hi), &mut pts);
            flush_stretch(&mut pts, color, &mut out);
            continue;
        };
        let c = (i as u128 * (cols - 1) as u128 / denom) as usize;
        match &mut col {
            Some((cur, min, max)) if *cur == c => {
                *min = if v < min.1 { (i, v) } else { *min };
                *max = if v > max.1 { (i, v) } else { *max };
            }
            slot => push_column(slot.replace((c, (i, v), (i, v))), area, (lo, hi), &mut pts),
        }
    }
    out
}

fn text(content: String, x: f32, y: f32) -> DrawCommand {
    DrawCommand::Text {
        content,
        position: Point::new(x, y),
        style: TextStyle::default(),
    }
}

fn max_positive(values: impl Iterator<Item = Option<f64>>) -> f64 {
    values.filter_map(finite).fold(0.0, f64::max)
}

fn token_value(t: &Token, part: Option<&str>) -> Option<f64> {
    match part {
        None => finite(t.wall_ms),
        Some(p) => finite(t.parts.iter().find(|(k, _)| k == p)?.1),
    }
}

impl Page {
    /// Draw the page as `DrawCommand`s for the given canvas size.
    pub fn draw(&self, width: f32, height: f32) -> Vec<DrawCommand> {
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return Vec::new();
        }
        match self.shown().meta.as_ref().map(|m| m.source) {
            Some(Source::Board) => self.draw_board(width, height),
            Some(Source::Profile) => self.draw_profile(width, height),
            None => Vec::new(),
        }
    }

    fn draw_board(&self, width: f32, height: f32) -> Vec<DrawCommand> {
        let (half, chosen) = (height * 0.5, self.chosen());
        let label_h = ROW_H.min(half);
        let mut out = Vec::new();
        let mut add = |name, cur, y, color, get: fn(&super::Point) -> Option<f64>| {
            out.push(text(format!("{name} {}", number(cur)), 4.0, y));
            if let Some((_, h)) = chosen {
                let vals: Vec<_> = h.points.iter().map(get).collect();
                let area = Rect::new(0.0, y + label_h, width, half - label_h);
                out.extend(curve(&vals, area, self.log_scale, color));
            }
        };
        let (loss, lr) = chosen.map_or((None, None), |(r, _)| (r.loss, r.lr));
        add("loss", loss, 0.0, Color::BLUE, |p| p.loss);
        add("lr", lr, half, Color::GREEN, |p| p.lr);
        out
    }

    fn draw_profile(&self, width: f32, height: f32) -> Vec<DrawCommand> {
        let (totals, part) = (self.shown().current_totals(), self.part.as_deref());
        let mut rows = Vec::new();
        if let Some(t) = totals {
            for (k, v) in &t.parts {
                rows.push((k.as_str(), *v, part == Some(k.as_str())));
            }
        }
        let unacc = totals.and_then(Totals::unaccounted);
        rows.push(("unaccounted", unacc, false));
        rows.push(("wall", totals.and_then(|t| t.wall_ms), false));
        let max = max_positive(rows.iter().map(|(_, v, _)| *v));
        let mut out = Vec::new();
        for (idx, &(name, raw, chosen)) in rows.iter().enumerate() {
            let y = idx as f32 * ROW_H;
            out.push(text(format!("{name} {}", ms(raw)), 4.0, y));
            if let Some(v) = finite(raw).filter(|&x| x > 0.0 && max > 0.0) {
                let bar_w = ((v / max) * f64::from(width * 0.6)) as f32;
                let rect = Rect::new(width * 0.4, y + 2.0, bar_w, ROW_H - 4.0);
                let color = if chosen { Color::RED } else { Color::BLUE };
                out.push(DrawCommand::filled_rect(rect, color));
            }
        }
        self.draw_strip(width, height, &mut out);
        out
    }

    fn draw_strip(&self, width: f32, height: f32, out: &mut Vec<DrawCommand>) {
        let (strip, part) = (&self.shown().strip, self.part.as_deref());
        let shown = strip.iter().skip(strip.len().saturating_sub(STRIP_LEN));
        let vals: Vec<_> = shown.map(|t| token_value(t, part)).collect();
        let strip_h = 48.0_f32.min(height);
        let last = ms(vals.last().copied().flatten());
        let hdr = format!("last {} {last}", part.unwrap_or("token"));
        out.push(text(hdr, 4.0, (height - strip_h - ROW_H).max(0.0)));
        let max = max_positive(vals.iter().copied());
        let slot_w = width / STRIP_LEN as f32;
        let color = part.map_or(Color::BLUE, |_| Color::RED);
        for (i, &val) in vals.iter().enumerate() {
            if let Some(v) = val.filter(|&x| x > 0.0 && max > 0.0) {
                let x = (STRIP_LEN - vals.len() + i) as f32 * slot_w;
                let bar_h = ((v / max) * f64::from(strip_h)) as f32;
                let rect = Rect::new(x, height - bar_h, slot_w, bar_h);
                out.push(DrawCommand::filled_rect(rect, color));
            }
        }
    }
}
