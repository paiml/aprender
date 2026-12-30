use super::*;
use crate::mvu::MvuApp;
use crate::svg::SvgCanvas;
use crate::trace_monitor::{BrickTraceFrame, TraceMsg};

fn sample_frame(
    name: &str,
    ms: f32,
    tok_s: f32,
    alloc: u64,
    h2d: u64,
    sync: u64,
) -> BrickTraceFrame {
    BrickTraceFrame {
        brick_name: name.to_string(),
        brick_ms: ms,
        alloc_count: alloc,
        h2d_count: h2d,
        sync_count: sync,
        tok_s,
    }
}

fn base_cfg() -> CockpitConfig {
    CockpitConfig {
        width: 640.0,
        height: 240.0,
        tier: RenderTier::WebGpu,
        fallback_reason: None,
        compare: None,
    }
}

#[test]
fn render_tier_and_compare_speed_ratio_boundaries() {
    assert_eq!(COCKPIT_LEFT_PAD, 12.0);
    assert_eq!(COCKPIT_MIN_WIDTH, 320.0);
    assert_eq!(COCKPIT_MIN_HEIGHT, 200.0);
    assert_eq!(MAX_VISIBLE_BARS, 8);
    assert_eq!(RenderTier::WebGpu.as_str(), "webgpu");
    assert_eq!(RenderTier::WebGl2.as_str(), "webgl2");
    assert_eq!(RenderTier::Canvas2d.as_str(), "canvas2d");

    let valid = CompareSummary {
        apr_tps: 150.0,
        llama_tps: 100.0,
        parity_match: true,
    };
    assert!((valid.speed_ratio() - 1.5).abs() < 1e-6);

    let sub_one_apr = CompareSummary {
        apr_tps: 0.5,
        llama_tps: 50.0,
        parity_match: true,
    };
    assert!((sub_one_apr.speed_ratio() - 0.01).abs() < 1e-6);

    let sub_one_llama = CompareSummary {
        apr_tps: 1.0,
        llama_tps: 0.5,
        parity_match: true,
    };
    assert!((sub_one_llama.speed_ratio() - 2.0).abs() < 1e-6);

    let zero_apr = CompareSummary {
        apr_tps: 0.0,
        llama_tps: 50.0,
        parity_match: true,
    };
    assert_eq!(zero_apr.speed_ratio().to_bits(), 0.0_f32.to_bits());

    let neg_zero_apr = CompareSummary {
        apr_tps: -0.0,
        llama_tps: 50.0,
        parity_match: true,
    };
    assert_eq!(neg_zero_apr.speed_ratio().to_bits(), 0.0_f32.to_bits());
    assert_eq!(format!("{:.2}x", neg_zero_apr.speed_ratio()), "0.00x");

    for bad in [
        CompareSummary {
            apr_tps: -1.0,
            llama_tps: 50.0,
            parity_match: false,
        },
        CompareSummary {
            apr_tps: 50.0,
            llama_tps: 0.0,
            parity_match: false,
        },
        CompareSummary {
            apr_tps: 50.0,
            llama_tps: -1.0,
            parity_match: false,
        },
        CompareSummary {
            apr_tps: f32::NAN,
            llama_tps: 50.0,
            parity_match: false,
        },
        CompareSummary {
            apr_tps: f32::INFINITY,
            llama_tps: 50.0,
            parity_match: false,
        },
        CompareSummary {
            apr_tps: f32::NEG_INFINITY,
            llama_tps: 50.0,
            parity_match: false,
        },
        CompareSummary {
            apr_tps: 50.0,
            llama_tps: f32::INFINITY,
            parity_match: false,
        },
        CompareSummary {
            apr_tps: f32::MAX,
            llama_tps: f32::MIN_POSITIVE,
            parity_match: true,
        },
        CompareSummary {
            apr_tps: 1e20,
            llama_tps: 1e-20,
            parity_match: true,
        },
    ] {
        assert_eq!(bad.speed_ratio().to_bits(), 0.0_f32.to_bits());
    }
}

#[test]
fn non_finite_and_negative_compare_and_tok_s_sanitize_to_zero() {
    let mut app = TraceMonitorApp::new(8);
    for (bad_tok_s, cmp, expected_cmp) in [
        (
            f32::NAN,
            CompareSummary {
                apr_tps: f32::NAN,
                llama_tps: f32::INFINITY,
                parity_match: false,
            },
            "apr:0.0 llama:0.0 (0.00x DIVERGE)",
        ),
        (
            f32::INFINITY,
            CompareSummary {
                apr_tps: -0.0,
                llama_tps: -1.0,
                parity_match: false,
            },
            "apr:0.0 llama:0.0 (0.00x DIVERGE)",
        ),
        (
            f32::NEG_INFINITY,
            CompareSummary {
                apr_tps: f32::NEG_INFINITY,
                llama_tps: -0.0,
                parity_match: true,
            },
            "apr:0.0 llama:0.0 (0.00x MATCH)",
        ),
        (
            -0.0,
            CompareSummary {
                apr_tps: 1e20,
                llama_tps: 1e-20,
                parity_match: true,
            },
            "apr:100000002004087734272.0 llama:0.0 (0.00x MATCH)",
        ),
        (
            -5.0,
            CompareSummary {
                apr_tps: 100.0,
                llama_tps: f32::NAN,
                parity_match: false,
            },
            "apr:100.0 llama:0.0 (0.00x DIVERGE)",
        ),
    ] {
        app.update(TraceMsg::Sample(sample_frame(
            "bad", 1.0, bad_tok_s, 1, 2, 3,
        )));
        let mut cfg = base_cfg();
        cfg.compare = Some(cmp);
        let cmds = render_trace_cockpit(&app, &cfg).expect("sanitized valid");
        let texts: Vec<&str> = cmds
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Text { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            texts.contains(&expected_cmp),
            "expected {expected_cmp:?} in {texts:?}"
        );
        assert!(
            texts.contains(&"tok/s:0.0 alloc:1 h2d:2 sync:3"),
            "expected sanitized tok/s in {texts:?}"
        );
        assert!(
            texts
                .iter()
                .all(|t| !t.contains("NaN") && !t.contains("inf") && !t.contains("-0.0")),
            "unsanitized float leaked in {texts:?}"
        );
    }
}

#[test]
fn viewport_validation_enforces_exact_minimums_and_finiteness() {
    let app = TraceMonitorApp::new(8);
    let mut exact = base_cfg();
    exact.width = 320.0;
    exact.height = 200.0;
    assert!(render_trace_cockpit(&app, &exact).is_ok());

    for (w, h) in [
        (319.9, 200.0),
        (320.0, 199.9),
        (f32::NAN, 240.0),
        (f32::INFINITY, 240.0),
        (640.0, f32::NAN),
        (640.0, f32::INFINITY),
    ] {
        let mut cfg = base_cfg();
        cfg.width = w;
        cfg.height = h;
        let err = render_trace_cockpit(&app, &cfg).expect_err("invalid viewport");
        assert_eq!(err, format!("invalid cockpit viewport {w}x{h}"));
    }
}

#[test]
fn empty_cockpit_honors_left_padding_and_fallback_formatting() {
    let app = TraceMonitorApp::new(8);
    let mut cfg = base_cfg();
    cfg.tier = RenderTier::WebGl2;
    cfg.fallback_reason = Some(String::new());
    let cmds = render_trace_cockpit(&app, &cfg).expect("valid");

    let texts: Vec<(f32, f32, &str)> = cmds
        .iter()
        .filter_map(|cmd| match cmd {
            DrawCommand::Text {
                content, position, ..
            } => Some((position.x, position.y, content.as_str())),
            _ => None,
        })
        .collect();
    assert!(texts.iter().all(|(x, _, _)| *x >= COCKPIT_LEFT_PAD));
    assert_eq!(texts[0], (12.0, 22.0, "tier:webgl2 | LIVE"));
    assert_eq!(texts[1], (332.0, 60.0, "selected: none"));
    assert_eq!(
        texts[2],
        (332.0, 78.0, "cmd: apr profile --web --port 8787")
    );
    assert_eq!(texts[3], (12.0, 232.0, "tok/s:0.0 alloc:0 h2d:0 sync:0"));

    cfg.tier = RenderTier::Canvas2d;
    for (reason, expected) in [
        ("no webgpu", "tier:canvas2d (no webgpu) | LIVE"),
        ("x", "tier:canvas2d (x) | LIVE"),
        (" ", "tier:canvas2d ( ) | LIVE"),
    ] {
        cfg.fallback_reason = Some(reason.to_string());
        let cmds2 = render_trace_cockpit(&app, &cfg).expect("valid");
        let first_text = cmds2.iter().find_map(|c| match c {
            DrawCommand::Text { content, .. } => Some(content.as_str()),
            _ => None,
        });
        assert_eq!(first_text, Some(expected));
    }
}

#[test]
fn populated_cockpit_caps_bars_highlights_selection_and_renders_svg() {
    let mut app = TraceMonitorApp::new(16);
    app.update(TraceMsg::Sample(sample_frame("qsa", 2.0, 120.0, 1, 2, 3)));
    app.update(TraceMsg::Sample(sample_frame("moe", 4.0, 145.5, 4, 5, 6)));
    app.update(TraceMsg::Sample(sample_frame("zero", 0.0, 145.5, 4, 5, 6)));
    app.update(TraceMsg::Sample(sample_frame(
        "nan",
        f32::NAN,
        145.5,
        4,
        5,
        6,
    )));
    for i in 4..10 {
        // 9th frame (index 8) has 8.0ms > 4.0ms; must NOT inflate max_ms of the 8 visible bars.
        let ms = if i == 8 { 8.0 } else { 1.0 };
        app.update(TraceMsg::Sample(sample_frame(
            &format!("b{i}"),
            ms,
            150.0,
            7,
            8,
            9,
        )));
    }
    app.update(TraceMsg::SelectBrick(1));
    app.update(TraceMsg::TogglePause);

    let mut cfg = base_cfg();
    cfg.compare = Some(CompareSummary {
        apr_tps: 150.0,
        llama_tps: 120.0,
        parity_match: true,
    });
    let cmds = render_trace_cockpit(&app, &cfg).expect("valid");

    let all_rects: Vec<(Rect, Color)> = cmds
        .iter()
        .filter_map(|cmd| match cmd {
            DrawCommand::Rect { bounds, style, .. } => Some((*bounds, style.fill?)),
            _ => None,
        })
        .collect();
    assert_eq!(
        all_rects[0],
        (
            Rect::new(0.0, 0.0, 640.0, 240.0),
            Color::rgb(0.05, 0.07, 0.11)
        )
    );
    assert_eq!(
        all_rects[1],
        (
            Rect::new(0.0, 0.0, 640.0, 36.0),
            Color::rgb(0.09, 0.12, 0.19)
        )
    );

    let bars: Vec<(Rect, Color)> = all_rects.into_iter().filter(|(r, _)| r.x >= 12.0).collect();
    assert_eq!(bars.len(), 8);
    assert!(bars.iter().all(|(r, _)| r.height == 12.0));
    assert_eq!(bars[0].0.y, 48.0);
    assert_eq!(bars[1].0.y, 64.0);
    assert!((bars[1].0.width - 296.0).abs() < 1e-3);
    assert!((bars[0].0.width - 148.0).abs() < 1e-3);
    assert_eq!(bars[2].0.width, 2.0);
    assert_eq!(bars[3].0.width, 2.0);
    assert_eq!(bars[1].1, Color::rgb(0.22, 0.74, 0.97));
    assert_eq!(bars[0].1, Color::rgb(0.20, 0.36, 0.56));

    let all_text: Vec<&str> = cmds
        .iter()
        .filter_map(|c| match c {
            DrawCommand::Text { content, .. } => Some(content.as_str()),
            _ => None,
        })
        .collect();
    assert!(all_text.contains(&"tier:webgpu | PAUSED"));
    assert!(all_text.contains(&"apr:150.0 llama:120.0 (1.25x MATCH)"));
    assert!(all_text.contains(&"selected: moe (4.0ms)"));
    assert!(all_text.contains(&"tok/s:150.0 alloc:7 h2d:8 sync:9"));
    assert!(cmds.iter().any(|c| matches!(
        c,
        DrawCommand::Text { content, position, .. }
            if content == "apr:150.0 llama:120.0 (1.25x MATCH)"
                && position.x == 320.0
                && position.y == 22.0
    )));
    assert!(cmds.iter().any(|c| matches!(
        c,
        DrawCommand::Text { content, position, .. }
            if content == "qsa 2.0ms" && position.x == 12.0 && position.y == 58.0
    )));
    assert!(cmds.iter().any(|c| matches!(
        c,
        DrawCommand::Text { content, position, .. }
            if content == "moe 4.0ms" && position.x == 12.0 && position.y == 74.0
    )));

    cfg.compare = Some(CompareSummary {
        apr_tps: 80.0,
        llama_tps: 100.0,
        parity_match: false,
    });
    let div_cmds = render_trace_cockpit(&app, &cfg).expect("valid");
    assert!(div_cmds.iter().any(|c| matches!(
        c,
        DrawCommand::Text { content, .. } if content == "apr:80.0 llama:100.0 (0.80x DIVERGE)"
    )));

    let mut zero_only = TraceMonitorApp::new(4);
    zero_only.update(TraceMsg::Sample(sample_frame("idle", 0.0, 0.0, 0, 0, 0)));
    zero_only.update(TraceMsg::Sample(sample_frame("negz", -0.0, 0.0, 0, 0, 0)));
    zero_only.update(TraceMsg::Sample(sample_frame("neg", -3.0, 0.0, 0, 0, 0)));
    zero_only.update(TraceMsg::Sample(sample_frame(
        "inf",
        f32::INFINITY,
        0.0,
        0,
        0,
        0,
    )));
    zero_only.update(TraceMsg::SelectBrick(3));
    let zero_cmds = render_trace_cockpit(&zero_only, &base_cfg()).expect("zero-only valid");
    let zero_bars: Vec<f32> = zero_cmds
        .iter()
        .filter_map(|cmd| match cmd {
            DrawCommand::Rect { bounds, .. } if bounds.x >= COCKPIT_LEFT_PAD => Some(bounds.width),
            _ => None,
        })
        .collect();
    assert_eq!(zero_bars, vec![2.0, 2.0, 2.0, 2.0]);
    let zero_texts: Vec<&str> = zero_cmds
        .iter()
        .filter_map(|c| match c {
            DrawCommand::Text { content, .. } => Some(content.as_str()),
            _ => None,
        })
        .collect();
    assert!(zero_texts.contains(&"idle 0.0ms"));
    assert!(zero_texts.contains(&"negz 0.0ms"));
    assert!(zero_texts.contains(&"neg 0.0ms"));
    assert!(zero_texts.contains(&"inf 0.0ms"));
    assert!(zero_texts.contains(&"selected: inf (0.0ms)"));

    // Pin clean_ms inside max_ms fold: [4.0, INFINITY] must scale 4.0 to full 296.0 (not 2.0).
    let mut mixed_inf = TraceMonitorApp::new(4);
    mixed_inf.update(TraceMsg::Sample(sample_frame("ok", 4.0, 10.0, 0, 0, 0)));
    mixed_inf.update(TraceMsg::Sample(sample_frame(
        "inf",
        f32::INFINITY,
        10.0,
        0,
        0,
        0,
    )));
    let mixed_cmds = render_trace_cockpit(&mixed_inf, &base_cfg()).expect("mixed inf valid");
    let mixed_w: Vec<f32> = mixed_cmds
        .iter()
        .filter_map(|cmd| match cmd {
            DrawCommand::Rect { bounds, .. } if bounds.x >= 12.0 => Some(bounds.width),
            _ => None,
        })
        .collect();
    assert_eq!(mixed_w, vec![296.0, 2.0]);

    // Pin .fold(1.0, f32::max): brick_ms = 0.5 scales against 1.0 floor (0.5 * 296 = 148.0).
    let mut sub_one = TraceMonitorApp::new(4);
    sub_one.update(TraceMsg::Sample(sample_frame("half", 0.5, 10.0, 0, 0, 0)));
    let sub_cmds = render_trace_cockpit(&sub_one, &base_cfg()).expect("sub-1ms valid");
    let sub_w: Vec<f32> = sub_cmds
        .iter()
        .filter_map(|cmd| match cmd {
            DrawCommand::Rect { bounds, .. } if bounds.x >= 12.0 => Some(bounds.width),
            _ => None,
        })
        .collect();
    assert_eq!(sub_w, vec![148.0]);

    let (svg, digest) = SvgCanvas::render_with_digest(&cmds, cfg.width, cfg.height).expect("svg");
    assert!(svg.contains("<svg "));
    assert_ne!(digest, 0);
}

#[test]
fn second_viewport_800x300_scales_geometry_dynamically() {
    let mut app = TraceMonitorApp::new(8);
    app.update(TraceMsg::Sample(sample_frame("qsa", 2.0, 120.0, 1, 2, 3)));
    app.update(TraceMsg::Sample(sample_frame("moe", 4.0, 150.0, 7, 8, 9)));
    app.update(TraceMsg::SelectBrick(1));
    let mut wide_cfg = base_cfg();
    wide_cfg.width = 800.0;
    wide_cfg.height = 300.0;
    wide_cfg.compare = Some(CompareSummary {
        apr_tps: 150.0,
        llama_tps: 120.0,
        parity_match: true,
    });
    let wide_cmds = render_trace_cockpit(&app, &wide_cfg).expect("wide valid");
    assert!(wide_cmds.iter().any(|c| matches!(
        c,
        DrawCommand::Rect { bounds, .. }
            if bounds.x == 12.0 && bounds.y == 64.0 && (bounds.width - 376.0).abs() < 1e-3
    )));
    assert!(wide_cmds.iter().any(|c| matches!(
        c,
        DrawCommand::Text { content, position, .. }
            if content == "apr:150.0 llama:120.0 (1.25x MATCH)"
                && position.x == 400.0
                && position.y == 22.0
    )));
    assert!(wide_cmds.iter().any(|c| matches!(
        c,
        DrawCommand::Text { content, position, .. }
            if content == "selected: moe (4.0ms)" && position.x == 412.0 && position.y == 60.0
    )));
    assert!(wide_cmds.iter().any(|c| matches!(
        c,
        DrawCommand::Text { content, position, .. }
            if content == "tok/s:150.0 alloc:7 h2d:8 sync:9"
                && position.x == 12.0
                && position.y == 292.0
    )));
}
