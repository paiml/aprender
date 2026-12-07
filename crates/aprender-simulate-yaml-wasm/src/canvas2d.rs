//! Ultra-lean Canvas2D Maya viewport renderer (`render-2d` feature, `<= 45 KB` gz).
//!
//! Renders world grid, arena bounds, `Circle`/`Rect` primitives, 2D `Q/W/E/R`
//! gizmo handles (X red, Y green, XY cyan, Rotate ring), and top-right
//! `OK` / `FALSIFIED` contract badge.

use core::f64::consts::TAU;

use wasm_bindgen::JsValue;
use web_sys::CanvasRenderingContext2d;

use crate::adapter::{ContractStatus, PrimitiveKind, SceneEntity, SceneSnapshot};
use crate::gizmo::{GizmoAxis, GizmoMode};
use crate::maya_camera::{clamp_f64, Camera2D};
use crate::url_codec::push_u64;

/// Canvas2D viewport renderer bound to an HTML canvas 2D context.
pub struct Canvas2DRenderer {
    ctx: CanvasRenderingContext2d,
}

impl Canvas2DRenderer {
    /// Wrap an existing `CanvasRenderingContext2d`.
    #[must_use]
    pub fn new(ctx: CanvasRenderingContext2d) -> Self {
        Self { ctx }
    }

    /// Render a single frame of the scene, grid, gizmo, and contract badge.
    pub fn render(
        &self,
        scene: &SceneSnapshot,
        cam: &Camera2D,
        viewport: [f64; 2],
        selected_id: Option<&str>,
        gizmo_mode: GizmoMode,
        active_axis: GizmoAxis,
    ) {
        let [vw, vh] = viewport;
        self.clear_background(vw, vh);
        self.draw_grid(scene, cam, vw, vh);
        for entity in &scene.entities {
            let is_sel = selected_id == Some(entity.id.as_str());
            self.draw_entity(entity, cam, vw, vh, is_sel);
            if is_sel {
                self.draw_gizmo_2d(entity.pos, cam, vw, vh, gizmo_mode, active_axis);
            }
        }
        self.draw_contract_badge(&scene.contract, vw);
    }

    fn clear_background(&self, vw: f64, vh: f64) {
        self.ctx.set_fill_style_str("#0f172a");
        self.ctx.fill_rect(0.0, 0.0, vw, vh);
    }

    fn draw_grid(&self, scene: &SceneSnapshot, cam: &Camera2D, vw: f64, vh: f64) {
        let [min_x, max_x, min_y, max_y, _, _] = scene.bounds;
        let tl = cam.world_to_screen(min_x, max_y, vw, vh);
        let br = cam.world_to_screen(max_x, min_y, vw, vh);

        self.ctx.set_stroke_style_str("#1e293b");
        self.ctx.set_line_width(1.0);
        let steps = 10;
        for i in 1..steps {
            let frac = f64::from(i) / f64::from(steps);
            let gx = tl[0] + (br[0] - tl[0]) * frac;
            let gy = tl[1] + (br[1] - tl[1]) * frac;
            self.stroke_segment(gx, tl[1], gx, br[1]);
            self.stroke_segment(tl[0], gy, br[0], gy);
        }

        self.ctx.set_stroke_style_str("#475569");
        self.ctx.set_line_width(1.5);
        self.ctx
            .stroke_rect(tl[0], tl[1], br[0] - tl[0], br[1] - tl[1]);
    }

    fn draw_entity(&self, entity: &SceneEntity, cam: &Camera2D, vw: f64, vh: f64, selected: bool) {
        let sc = cam.world_to_screen(entity.pos[0], entity.pos[1], vw, vh);
        let color = rgba_css(entity.color);
        self.ctx.set_fill_style_str(&color);
        self.ctx.save();
        let _ = self.ctx.translate(sc[0], sc[1]);
        let _ = self.ctx.rotate(-entity.rot[2]);

        match entity.kind {
            PrimitiveKind::Circle { radius } | PrimitiveKind::Sphere { radius } => {
                let r = (radius * entity.scale[0] * cam.zoom).max(2.0);
                self.ctx.begin_path();
                let _ = self.ctx.arc(0.0, 0.0, r, 0.0, TAU);
                self.ctx.fill();
                if selected {
                    self.ctx.set_stroke_style_str("#f8fafc");
                    self.ctx.set_line_width(2.0);
                    self.ctx.stroke();
                }
            }
            PrimitiveKind::Rect { width, height } => {
                let w = (width * entity.scale[0] * cam.zoom).max(2.0);
                let h = (height * entity.scale[1] * cam.zoom).max(2.0);
                self.ctx.fill_rect(-w * 0.5, -h * 0.5, w, h);
                if selected {
                    self.ctx.set_stroke_style_str("#f8fafc");
                    self.ctx.set_line_width(2.0);
                    self.ctx.stroke_rect(-w * 0.5, -h * 0.5, w, h);
                }
            }
            PrimitiveKind::Box3D { half_extents } => {
                let w = (half_extents[0] * 2.0 * entity.scale[0] * cam.zoom).max(2.0);
                let h = (half_extents[1] * 2.0 * entity.scale[1] * cam.zoom).max(2.0);
                self.ctx.fill_rect(-w * 0.5, -h * 0.5, w, h);
            }
        }
        self.ctx.restore();
    }

    fn draw_gizmo_2d(
        &self,
        pos: [f64; 3],
        cam: &Camera2D,
        vw: f64,
        vh: f64,
        mode: GizmoMode,
        active: GizmoAxis,
    ) {
        if mode == GizmoMode::Select {
            return;
        }
        let o = cam.world_to_screen(pos[0], pos[1], vw, vh);
        let len = 48.0;

        if mode == GizmoMode::Rotate {
            let stroke = if active == GizmoAxis::Z {
                "#facc15"
            } else {
                "#38bdf8"
            };
            self.ctx.set_stroke_style_str(stroke);
            self.ctx.set_line_width(2.5);
            self.ctx.begin_path();
            let _ = self.ctx.arc(o[0], o[1], len, 0.0, TAU);
            self.ctx.stroke();
            return;
        }

        // X axis (red / yellow when active)
        self.ctx.set_stroke_style_str(if active == GizmoAxis::X {
            "#facc15"
        } else {
            "#ef4444"
        });
        self.ctx.set_line_width(2.5);
        self.stroke_segment(o[0], o[1], o[0] + len, o[1]);

        // Y axis (green / yellow when active)
        self.ctx.set_stroke_style_str(if active == GizmoAxis::Y {
            "#facc15"
        } else {
            "#22c55e"
        });
        self.stroke_segment(o[0], o[1], o[0], o[1] - len);

        // XY plane handle square
        self.ctx.set_fill_style_str(if active == GizmoAxis::XY {
            "rgba(250,204,21,0.55)"
        } else {
            "rgba(56,189,248,0.35)"
        });
        self.ctx.fill_rect(o[0] + 4.0, o[1] - 18.0, 14.0, 14.0);
    }

    fn draw_contract_badge(&self, status: &ContractStatus, vw: f64) {
        let (bg, label) = match status {
            ContractStatus::Ok => ("#16a34a", "CONTRACT: OK"),
            ContractStatus::Falsified { .. } => ("#dc2626", "CONTRACT: FALSIFIED"),
        };
        let badge_w = 152.0;
        let x = (vw - badge_w - 12.0).max(8.0);
        self.ctx.set_fill_style_str(bg);
        self.ctx.fill_rect(x, 12.0, badge_w, 24.0);
        self.ctx.set_fill_style_str("#ffffff");
        self.ctx.set_font("bold 11px monospace");
        let _ = self.ctx.fill_text(label, x + 10.0, 28.0);
    }

    fn stroke_segment(&self, x0: f64, y0: f64, x1: f64, y1: f64) {
        self.ctx.begin_path();
        self.ctx.move_to(x0, y0);
        self.ctx.line_to(x1, y1);
        self.ctx.stroke();
    }
}

fn rgba_css(c: [f32; 4]) -> String {
    let r = u64::from((clamp_f64(f64::from(c[0]), 0.0, 1.0) * 255.0) as u8);
    let g = u64::from((clamp_f64(f64::from(c[1]), 0.0, 1.0) * 255.0) as u8);
    let b = u64::from((clamp_f64(f64::from(c[2]), 0.0, 1.0) * 255.0) as u8);
    let _ = JsValue::NULL;
    let mut out = String::with_capacity(20);
    out.push_str("rgb(");
    push_u64(&mut out, r);
    out.push(',');
    push_u64(&mut out, g);
    out.push(',');
    push_u64(&mut out, b);
    out.push(')');
    out
}
