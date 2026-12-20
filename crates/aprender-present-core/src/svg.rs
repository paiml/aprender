//! Pure-Rust deterministic `SvgCanvas` (zero DOM deps, FNV-1a digest, fail-closed).

use crate::draw::{BoxStyle, DrawCommand};
use crate::Color;
use std::fmt::{self, Write as _};

/// Error returned when rendering `DrawCommand`s to SVG fails closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvgError {
    /// Non-finite or negative viewport dimensions.
    InvalidDimensions,
    /// Unsupported `DrawCommand` variant (no silent drops).
    UnsupportedCommand(&'static str),
}

impl fmt::Display for SvgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => f.write_str("invalid SVG viewport dimensions"),
            Self::UnsupportedCommand(n) => write!(f, "unsupported DrawCommand::{n} in SVG"),
        }
    }
}

impl std::error::Error for SvgError {}

/// Pure-Rust SVG renderer producing deterministic XML-escaped SVG + 64-bit FNV-1a digest.
pub struct SvgCanvas;

impl SvgCanvas {
    /// Standard 64-bit FNV-1a digest over `bytes`.
    #[must_use]
    pub fn fnv1a_64(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    /// Render `cmds` to deterministic SVG and its 64-bit FNV-1a digest.
    pub fn render_with_digest(
        cmds: &[DrawCommand],
        w: f32,
        h: f32,
    ) -> Result<(String, u64), SvgError> {
        if !w.is_finite() || !h.is_finite() || w < 0.0 || h < 0.0 {
            return Err(SvgError::InvalidDimensions);
        }
        let (w, h) = (w + 0.0, h + 0.0);
        let mut out = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2}" height="{h:.2}" viewBox="0 0 {w:.2} {h:.2}">"#
        );
        for cmd in cmds {
            emit(cmd, &mut out)?;
        }
        out.push_str("</svg>");
        let digest = Self::fnv1a_64(out.as_bytes());
        Ok((out, digest))
    }
}

fn rgba(c: Color) -> String {
    let u = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let (r, g, b, a) = (u(c.r), u(c.g), u(c.b), c.a.clamp(0.0, 1.0) + 0.0);
    format!("rgba({r},{g},{b},{a:.3})")
}

fn box_attrs(s: &BoxStyle, o: &mut String) {
    match s.fill {
        Some(c) => _ = write!(o, r#" fill="{}""#, rgba(c)),
        None => o.push_str(r#" fill="none""#),
    }
    if let Some(st) = &s.stroke {
        let (c, w) = (rgba(st.color), st.width + 0.0);
        _ = write!(o, r#" stroke="{c}" stroke-width="{w:.2}""#);
    }
}

fn emit(cmd: &DrawCommand, o: &mut String) -> Result<(), SvgError> {
    use DrawCommand::{Arc, Circle, Clip, Fill, Group, Image, Opacity, Path, Rect, Text};
    match cmd {
        Rect {
            bounds: b,
            radius: r,
            style: s,
        } => {
            let [x, y, w, h] = [b.x, b.y, b.width, b.height].map(|v| v + 0.0);
            _ = write!(
                o,
                r#"<rect x="{x:.2}" y="{y:.2}" width="{w:.2}" height="{h:.2}""#
            );
            if r.top_left > 0.0 {
                _ = write!(o, r#" rx="{:.2}""#, r.top_left + 0.0);
            }
            box_attrs(s, o);
            o.push_str("/>");
        }
        Circle {
            center: c,
            radius: r,
            style: s,
        } => {
            let [cx, cy, r] = [c.x, c.y, *r].map(|v| v + 0.0);
            _ = write!(o, r#"<circle cx="{cx:.2}" cy="{cy:.2}" r="{r:.2}""#);
            box_attrs(s, o);
            o.push_str("/>");
        }
        Path {
            points,
            closed,
            style,
        } if !points.is_empty() => {
            o.push_str(r#"<path d=""#);
            for (i, p) in points.iter().enumerate() {
                let (op, x, y) = (if i == 0 { 'M' } else { 'L' }, p.x + 0.0, p.y + 0.0);
                _ = write!(o, "{op}{x:.2} {y:.2} ");
            }
            if *closed {
                o.push('Z');
            }
            let (c, w) = (rgba(style.color), style.width + 0.0);
            _ = write!(o, r#"" fill="none" stroke="{c}" stroke-width="{w:.2}"/>"#);
        }
        Path { .. } => {}
        Arc {
            center: c,
            radius: r,
            start_angle: a0,
            end_angle: a1,
            color,
        } => {
            let [cx, cy, r] = [c.x, c.y, *r].map(|v| v + 0.0);
            let [x1, y1] = [cx + r * a0.cos(), cy + r * a0.sin()].map(|v| v + 0.0);
            let [x2, y2] = [cx + r * a1.cos(), cy + r * a1.sin()].map(|v| v + 0.0);
            let lg = u8::from((a1 - a0).abs() > std::f32::consts::PI);
            let col = rgba(*color);
            _ = write!(
                o,
                r#"<path d="M{cx:.2} {cy:.2} L{x1:.2} {y1:.2} A{r:.2} {r:.2} 0 {lg} 1 {x2:.2} {y2:.2} Z" fill="{col}"/>"#
            );
        }
        Text {
            content,
            position: p,
            style: s,
        } => {
            let (x, y, sz, c) = (p.x + 0.0, p.y + 0.0, s.size + 0.0, rgba(s.color));
            let t = content
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('"', "&quot;")
                .replace('\'', "&apos;");
            _ = write!(
                o,
                r#"<text x="{x:.2}" y="{y:.2}" font-size="{sz:.2}" fill="{c}">{t}</text>"#
            );
        }
        Fill { .. } => return Err(SvgError::UnsupportedCommand("Fill")),
        Image { .. } => return Err(SvgError::UnsupportedCommand("Image")),
        Group { .. } => return Err(SvgError::UnsupportedCommand("Group")),
        Clip { .. } => return Err(SvgError::UnsupportedCommand("Clip")),
        Opacity { .. } => return Err(SvgError::UnsupportedCommand("Opacity")),
    }
    Ok(())
}

#[cfg(test)]
#[path = "svg_tests.rs"]
mod tests;
