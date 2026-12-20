//! Pure-Rust deterministic `SvgCanvas` (zero DOM deps, FNV-1a digest, fail-closed).
use crate::draw::{BoxStyle, DrawCommand, LineCap, LineJoin, StrokeStyle};
use crate::widget::{FontStyle, FontWeight};
use crate::{Color, CornerRadius, Point, Rect};
use std::fmt::{self, Write as _};
use SvgError::{InvalidValue as Inv, UnsupportedCommand as Uns};
type R<T> = Result<T, SvgError>;
/// Error returned when rendering `DrawCommand`s to SVG fails closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvgError {
    /// Invalid viewport, non-finite/negative dimension, control char, or empty path.
    InvalidValue(&'static str),
    /// Unsupported `DrawCommand` variant or style field (no silent drops).
    UnsupportedCommand(&'static str),
}
impl fmt::Display for SvgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Inv(w) => write!(f, "invalid SVG {w}"),
            Uns(n) => write!(f, "unsupported {n} in SVG"),
        }
    }
}
impl std::error::Error for SvgError {}
/// Pure-Rust SVG renderer producing deterministic XML-escaped SVG + 64-bit FNV-1a digest.
pub struct SvgCanvas;
impl SvgCanvas {
    /// Standard 64-bit FNV-1a digest over `bytes`.
    #[must_use]
    pub fn fnv1a_64(b: &[u8]) -> u64 {
        let f = |h: u64, &x: &u8| (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
        b.iter().fold(0xcbf2_9ce4_8422_2325, f)
    }
    /// Render `cmds` to deterministic SVG and its 64-bit FNV-1a digest.
    pub fn render_with_digest(cmds: &[DrawCommand], w: f32, h: f32) -> R<(String, u64)> {
        let (w, h) = (dim(w, true, "viewport")?, dim(h, true, "viewport")?);
        let mut o = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2}" height="{h:.2}" viewBox="0 0 {w:.2} {h:.2}">"#
        );
        cmds.iter().try_for_each(|cmd| emit(cmd, &mut o))?;
        o.push_str("</svg>");
        let d = Self::fnv1a_64(o.as_bytes());
        Ok((o, d))
    }
}
fn f2(v: f64) -> R<f64> {
    let r = (v * 100.0).round() / 100.0 + 0.0;
    r.is_finite().then_some(r).ok_or(Inv("coordinate"))
}
fn dim(v: f32, p: bool, w: &'static str) -> R<f64> {
    let r = f2(v.into()).map_err(|_| Inv(w))?;
    chk((!p && v == 0.0) || (v > 0.0 && r > 0.0), Inv(w)).map(|()| r)
}
fn chk(ok: bool, e: SvgError) -> R<()> {
    ok.then_some(()).ok_or(e)
}
fn rgba(c: Color) -> R<String> {
    let ok = [c.r, c.g, c.b, c.a].into_iter().all(f32::is_finite);
    chk(ok, Inv("color"))?;
    let u = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let a = ((f64::from(c.a.clamp(0.0, 1.0)) * 1000.0).round() / 1000.0) + 0.0;
    Ok(format!("rgba({},{},{},{a:.3})", u(c.r), u(c.g), u(c.b)))
}
fn stroke(st: &StrokeStyle) -> R<(String, f64)> {
    let ok = st.dash.is_empty() && st.cap == LineCap::Butt && st.join == LineJoin::Miter;
    chk(ok, Uns("StrokeStyle"))?;
    Ok((rgba(st.color)?, dim(st.width, false, "stroke-width")?))
}
fn box_attrs(s: &BoxStyle, o: &mut String) -> R<()> {
    chk(s.shadow.is_none(), Uns("BoxStyle.shadow"))?;
    let fill = s.fill.map_or_else(|| Ok("none".into()), rgba)?;
    _ = write!(o, r#" fill="{fill}""#);
    if let Some((c, w)) = s.stroke.as_ref().map(stroke).transpose()? {
        _ = write!(o, r#" stroke="{c}" stroke-width="{w:.2}""#);
    }
    o.push_str("/>");
    Ok(())
}
fn emit_rect(b: Rect, r: CornerRadius, s: &BoxStyle, o: &mut String) -> R<()> {
    let (x, y) = (f2(b.x.into())?, f2(b.y.into())?);
    let (w, h) = (dim(b.width, false, "rect")?, dim(b.height, false, "rect")?);
    let tl = dim(r.top_left, false, "radius")?;
    for rv in [r.top_right, r.bottom_right, r.bottom_left] {
        let ok = dim(rv, false, "radius")? == tl && rv == r.top_left;
        chk(ok, Uns("non-uniform CornerRadius"))?;
    }
    let m = format!(r#"<rect x="{x:.2}" y="{y:.2}" width="{w:.2}" height="{h:.2}""#);
    o.push_str(&m);
    (tl > 0.0).then(|| write!(o, r#" rx="{tl:.2}""#));
    box_attrs(s, o)
}
fn emit_path(pts: &[Point], cl: bool, st: &StrokeStyle, o: &mut String) -> R<()> {
    chk(!pts.is_empty(), Inv("empty path"))?;
    let (c, w) = stroke(st)?;
    o.push_str(r#"<path d=""#);
    for (i, p) in pts.iter().enumerate() {
        let op = if i == 0 { 'M' } else { 'L' };
        _ = write!(o, "{op}{:.2} {:.2} ", f2(p.x.into())?, f2(p.y.into())?);
    }
    o.push_str(if cl { "Z" } else { "" });
    _ = write!(o, r#"" fill="none" stroke="{c}" stroke-width="{w:.2}"/>"#);
    Ok(())
}
fn bad_ch(c: char) -> bool {
    (c < ' ' && !matches!(c, '\t' | '\n' | '\r')) || matches!(c, '\u{FFFE}' | '\u{FFFF}')
}
fn emit(cmd: &DrawCommand, o: &mut String) -> R<()> {
    use DrawCommand::{
        Arc, Circle, Clip, Fill, Group, Image, ImageData, Opacity, Path, Rect, Text,
    };
    match cmd {
        Rect {
            bounds: b,
            radius: r,
            style: s,
        } => emit_rect(*b, *r, s, o),
        Circle {
            center: c,
            radius: r,
            style: s,
        } => {
            let (cx, cy, r) = (f2(c.x.into())?, f2(c.y.into())?, dim(*r, false, "radius")?);
            _ = write!(o, r#"<circle cx="{cx:.2}" cy="{cy:.2}" r="{r:.2}""#);
            box_attrs(s, o)
        }
        Path {
            points: p,
            closed: c,
            style: s,
        } => emit_path(p, *c, s, o),
        Arc {
            center: c,
            radius: r,
            start_angle: a0,
            end_angle: a1,
            color,
        } => {
            chk(a0.is_finite() && a1.is_finite(), Inv("angle"))?;
            let (cx, cy, r) = (f2(c.x.into())?, f2(c.y.into())?, dim(*r, false, "radius")?);
            let (a0, a1) = (f64::from(*a0), f64::from(*a1));
            let d = a1 - a0;
            chk(d.abs() < std::f64::consts::TAU, Inv("arc-span"))?;
            let (x1, y1) = (f2(cx + r * a0.cos())?, f2(cy + r * a0.sin())?);
            let (x2, y2) = (f2(cx + r * a1.cos())?, f2(cy + r * a1.sin())?);
            chk((x1, y1) != (x2, y2), Inv("arc-span"))?;
            let (lg, sw) = (u8::from(d.abs() > std::f64::consts::PI), u8::from(d >= 0.0));
            let col = rgba(*color)?;
            o.push_str(&format!(r#"<path d="M{cx:.2} {cy:.2} L{x1:.2} {y1:.2} A{r:.2} {r:.2} 0 {lg} {sw} {x2:.2} {y2:.2} Z" fill="{col}"/>"#));
            Ok(())
        }
        Text {
            content,
            position: p,
            style: s,
        } => {
            let z = dim(s.size, true, "font-size")?;
            let ok = s.weight == FontWeight::Normal && s.style == FontStyle::Normal;
            chk(ok, Uns("TextStyle"))?;
            chk(!content.chars().any(bad_ch), Inv("control-char"))?;
            let (x, y, c) = (f2(p.x.into())?, f2(p.y.into())?, rgba(s.color)?);
            let t = content.replace('&', "&amp;").replace('<', "&lt;");
            let t = t.replace('>', "&gt;").replace('"', "&quot;");
            let t = t.replace('\'', "&apos;");
            let m =
                format!(r#"<text x="{x:.2}" y="{y:.2}" font-size="{z:.2}" fill="{c}">{t}</text>"#);
            o.push_str(&m);
            Ok(())
        }
        Fill { .. } => Err(Uns("DrawCommand::Fill")),
        Image { .. } => Err(Uns("DrawCommand::Image")),
        ImageData { .. } => Err(Uns("DrawCommand::ImageData")),
        Group { .. } => Err(Uns("DrawCommand::Group")),
        Clip { .. } => Err(Uns("DrawCommand::Clip")),
        Opacity { .. } => Err(Uns("DrawCommand::Opacity")),
    }
}
#[cfg(test)]
#[path = "svg_tests.rs"]
mod tests;
