//! Pure-Rust deterministic `SvgCanvas` (zero DOM deps, FNV-1a digest, fail-closed).
use crate::draw::{BoxStyle, DrawCommand};
use crate::Color;
use std::fmt::{self, Write as _};
/// Error returned when rendering `DrawCommand`s to SVG fails closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvgError {
    /// Non-finite, zero/negative viewport, non-finite coordinate/channel, or empty path.
    InvalidValue(&'static str),
    /// Unsupported `DrawCommand` variant (no silent drops).
    UnsupportedCommand(&'static str),
}
impl fmt::Display for SvgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidValue(w) => write!(f, "invalid SVG {w}"),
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
        if !(w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0) {
            return Err(SvgError::InvalidValue("viewport"));
        }
        let (w, h) = (f2(w)?, f2(h)?);
        let mut o = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2}" height="{h:.2}" viewBox="0 0 {w:.2} {h:.2}">"#
        );
        for cmd in cmds {
            emit(cmd, &mut o)?;
        }
        o.push_str("</svg>");
        Ok((o.clone(), Self::fnv1a_64(o.as_bytes())))
    }
}
fn f2(v: f32) -> Result<f32, SvgError> {
    if !v.is_finite() {
        return Err(SvgError::InvalidValue("coordinate"));
    }
    Ok(((v * 100.0).round() / 100.0) + 0.0)
}
fn rgba(c: Color) -> Result<String, SvgError> {
    if !(c.r.is_finite() && c.g.is_finite() && c.b.is_finite() && c.a.is_finite()) {
        return Err(SvgError::InvalidValue("color"));
    }
    let u = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let a = ((c.a.clamp(0.0, 1.0) * 1000.0).round() / 1000.0) + 0.0;
    Ok(format!("rgba({},{},{},{a:.3})", u(c.r), u(c.g), u(c.b)))
}
fn box_attrs(s: &BoxStyle, o: &mut String) -> Result<(), SvgError> {
    match s.fill {
        Some(c) => _ = write!(o, r#" fill="{}""#, rgba(c)?),
        None => o.push_str(r#" fill="none""#),
    }
    if let Some(st) = &s.stroke {
        let (c, w) = (rgba(st.color)?, f2(st.width)?);
        _ = write!(o, r#" stroke="{c}" stroke-width="{w:.2}""#);
    }
    o.push_str("/>");
    Ok(())
}
fn emit_path(
    pts: &[crate::Point],
    closed: bool,
    style: &crate::draw::StrokeStyle,
    o: &mut String,
) -> Result<(), SvgError> {
    if pts.is_empty() {
        return Err(SvgError::InvalidValue("empty path"));
    }
    o.push_str(r#"<path d=""#);
    for (i, p) in pts.iter().enumerate() {
        let (op, x, y) = (if i == 0 { 'M' } else { 'L' }, f2(p.x)?, f2(p.y)?);
        _ = write!(o, "{op}{x:.2} {y:.2} ");
    }
    let (z, c, w) = (
        if closed { "Z" } else { "" },
        rgba(style.color)?,
        f2(style.width)?,
    );
    _ = write!(
        o,
        r#"{z}" fill="none" stroke="{c}" stroke-width="{w:.2}"/>"#
    );
    Ok(())
}

fn emit(cmd: &DrawCommand, o: &mut String) -> Result<(), SvgError> {
    use DrawCommand::{Arc, Circle, Clip, Fill, Group, Image, Opacity, Path, Rect, Text};
    match cmd {
        Rect {
            bounds: b,
            radius: r,
            style: s,
        } => {
            let (x, y, w, h) = (f2(b.x)?, f2(b.y)?, f2(b.width)?, f2(b.height)?);
            o.push_str(&format!(
                r#"<rect x="{x:.2}" y="{y:.2}" width="{w:.2}" height="{h:.2}""#
            ));
            if r.top_left > 0.0 {
                _ = write!(o, r#" rx="{:.2}""#, f2(r.top_left)?);
            }
            box_attrs(s, o)?;
        }
        Circle {
            center: c,
            radius: r,
            style: s,
        } => {
            let (cx, cy, r) = (f2(c.x)?, f2(c.y)?, f2(*r)?);
            _ = write!(o, r#"<circle cx="{cx:.2}" cy="{cy:.2}" r="{r:.2}""#);
            box_attrs(s, o)?;
        }
        Path {
            points,
            closed,
            style,
        } => emit_path(points, *closed, style, o)?,
        Arc {
            center: c,
            radius: r,
            start_angle: a0,
            end_angle: a1,
            color,
        } => {
            if !(a0.is_finite() && a1.is_finite()) {
                return Err(SvgError::InvalidValue("angle"));
            }
            let (cx, cy, r) = (f2(c.x)?, f2(c.y)?, f2(*r)?);
            let (x1, y1) = (f2(cx + r * a0.cos())?, f2(cy + r * a0.sin())?);
            let (x2, y2) = (f2(cx + r * a1.cos())?, f2(cy + r * a1.sin())?);
            let lg = u8::from((a1 - a0).abs() > std::f32::consts::PI);
            let col = rgba(*color)?;
            o.push_str(&format!(r#"<path d="M{cx:.2} {cy:.2} L{x1:.2} {y1:.2} A{r:.2} {r:.2} 0 {lg} 1 {x2:.2} {y2:.2} Z" fill="{col}"/>"#));
        }
        Text {
            content,
            position: p,
            style: s,
        } => {
            let (x, y, sz, c) = (f2(p.x)?, f2(p.y)?, f2(s.size)?, rgba(s.color)?);
            let t = content
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('"', "&quot;")
                .replace('\'', "&apos;");
            o.push_str(&format!(
                r#"<text x="{x:.2}" y="{y:.2}" font-size="{sz:.2}" fill="{c}">{t}</text>"#
            ));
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
