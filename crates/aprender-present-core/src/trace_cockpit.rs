//! Pure-Rust MVU Trace Cockpit renderer (`render_trace_cockpit`).

use crate::{
    draw::DrawCommand, trace_monitor::TraceMonitorApp, widget::TextStyle, Canvas, Color, Point,
    RecordingCanvas, Rect,
};

pub const COCKPIT_LEFT_PAD: f32 = 12.0;
pub const COCKPIT_MIN_WIDTH: f32 = 320.0;
pub const COCKPIT_MIN_HEIGHT: f32 = 200.0;
pub const MAX_VISIBLE_BARS: usize = 8;

/// Active rendering tier displayed in the cockpit top bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderTier {
    WebGpu,
    WebGl2,
    Canvas2d,
}

impl RenderTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WebGpu => "webgpu",
            Self::WebGl2 => "webgl2",
            Self::Canvas2d => "canvas2d",
        }
    }
}

/// Optional side-by-side `apr` vs `llama.cpp` throughput comparison.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompareSummary {
    pub apr_tps: f32,
    pub llama_tps: f32,
    pub parity_match: bool,
}

impl CompareSummary {
    #[must_use]
    pub fn speed_ratio(&self) -> f32 {
        let ok = self.apr_tps.is_finite()
            && self.llama_tps.is_finite()
            && self.apr_tps >= 0.0
            && self.llama_tps > 0.0;
        if ok {
            self.apr_tps / self.llama_tps
        } else {
            0.0
        }
    }
}

/// Viewport and telemetry configuration for [`render_trace_cockpit`].
#[derive(Debug, Clone, PartialEq)]
pub struct CockpitConfig {
    pub width: f32,
    pub height: f32,
    pub tier: RenderTier,
    pub fallback_reason: Option<String>,
    pub compare: Option<CompareSummary>,
}

fn clean_ms(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

/// Render MVU trace cockpit panels into deterministic [`DrawCommand`]s.
pub fn render_trace_cockpit(
    app: &TraceMonitorApp,
    cfg: &CockpitConfig,
) -> Result<Vec<DrawCommand>, String> {
    let w = cfg.width;
    let h = cfg.height;
    let ok = w.is_finite() && h.is_finite() && w >= COCKPIT_MIN_WIDTH && h >= COCKPIT_MIN_HEIGHT;
    if !ok {
        return Err(format!("invalid cockpit viewport {w}x{h}"));
    }
    let mut c = RecordingCanvas::new();
    let s = TextStyle::default();
    let pad = COCKPIT_LEFT_PAD;
    c.fill_rect(Rect::new(0.0, 0.0, w, h), Color::rgb(0.05, 0.07, 0.11));
    c.fill_rect(Rect::new(0.0, 0.0, w, 36.0), Color::rgb(0.09, 0.12, 0.19));

    let st = if app.paused() { "PAUSED" } else { "LIVE" };
    let tier = cfg.tier.as_str();
    let hdr = match cfg.fallback_reason.as_deref() {
        Some(r) if !r.is_empty() => format!("tier:{tier} ({r}) | {st}"),
        _ => format!("tier:{tier} | {st}"),
    };
    c.draw_text(&hdr, Point::new(pad, 22.0), &s);
    if let Some(cmp) = cfg.compare {
        let p = if cmp.parity_match { "MATCH" } else { "DIVERGE" };
        let t = format!(
            "apr:{:.1} llama:{:.1} ({:.2}x {p})",
            cmp.apr_tps,
            cmp.llama_tps,
            cmp.speed_ratio()
        );
        c.draw_text(&t, Point::new(w * 0.5, 22.0), &s);
    }

    let bars: Vec<_> = app.frames().iter().take(MAX_VISIBLE_BARS).collect();
    let max_ms = bars
        .iter()
        .map(|f| clean_ms(f.brick_ms))
        .fold(1.0, f32::max);
    let max_w = w * 0.5 - pad * 2.0;
    for (idx, f) in bars.iter().enumerate() {
        let y = 48.0 + (idx as f32) * 16.0;
        let ms = clean_ms(f.brick_ms);
        let bw = ((ms / max_ms) * max_w).max(2.0);
        let col = if app.selected_brick() == Some(idx) {
            Color::rgb(0.22, 0.74, 0.97)
        } else {
            Color::rgb(0.20, 0.36, 0.56)
        };
        c.fill_rect(Rect::new(pad, y, bw, 12.0), col);
        let lbl = format!("{} {:.1}ms", f.brick_name, ms);
        c.draw_text(&lbl, Point::new(pad, y + 10.0), &s);
    }

    let sx = w * 0.5 + pad;
    let sel = app.selected_brick().and_then(|i| app.frames().get(i));
    let det = sel.map_or_else(
        || "selected: none".to_string(),
        |f| format!("selected: {} ({:.1}ms)", f.brick_name, clean_ms(f.brick_ms)),
    );
    c.draw_text(&det, Point::new(sx, 60.0), &s);
    c.draw_text(
        "cmd: apr profile --web --port 8787",
        Point::new(sx, 78.0),
        &s,
    );

    let strip = app.frames().back().map_or_else(
        || "tok/s:0.0 alloc:0 h2d:0 sync:0".to_string(),
        |f| {
            format!(
                "tok/s:{:.1} alloc:{} h2d:{} sync:{}",
                f.tok_s, f.alloc_count, f.h2d_count, f.sync_count
            )
        },
    );
    c.draw_text(&strip, Point::new(pad, h - 8.0), &s);
    Ok(c.commands().to_vec())
}

#[cfg(test)]
#[path = "trace_cockpit_tests.rs"]
mod tests;
