use super::*;
use crate::{Color, DrawCommand, Point as GPoint, Rect};
use proptest::prelude::*;
use std::collections::BTreeMap;

fn meta_event(source: Source, build: &str) -> Event {
    Event::Meta(Meta {
        source,
        demo: false,
        model: "m".into(),
        backend: "b".into(),
        build: build.into(),
    })
}

fn token_event(n: u64, wall_ms: Option<f64>, parts: &[(&str, Option<f64>)]) -> Event {
    Event::Token {
        build: "x".into(),
        token: Token {
            n,
            wall_ms,
            parts: parts.iter().map(|(k, v)| ((*k).into(), *v)).collect(),
            clock: None,
        },
    }
}

fn drawn_points(cmds: &[DrawCommand]) -> Vec<GPoint> {
    let mut pts = Vec::new();
    for cmd in cmds {
        match cmd {
            DrawCommand::Path { points, .. } => pts.extend_from_slice(points),
            DrawCommand::Circle { center, .. } => pts.push(*center),
            _ => {}
        }
    }
    pts
}

#[test]
fn curve_decimates_10000_values_and_keeps_extrema() {
    let area = Rect::new(10.0, 20.0, 100.0, 80.0);
    let mut values: Vec<Option<f64>> = (0..10_000)
        .map(|i| Some((i as f64 * 0.13).sin() * 10.0))
        .collect();
    values[3_456] = Some(-100.0);
    values[7_891] = Some(250.0);

    let cmds = curve(&values, area, false, Color::BLUE);
    assert_eq!(cmds.len(), 1);
    let DrawCommand::Path {
        points,
        closed,
        style,
    } = &cmds[0]
    else {
        panic!("expected a single Path");
    };
    assert!(!closed);
    assert_eq!(style.width, 1.0);
    assert_eq!(style.color, Color::BLUE);

    let mut per_col: BTreeMap<i32, usize> = BTreeMap::new();
    for p in points {
        assert!(p.x >= area.x && p.x <= area.x + area.width);
        assert!(p.y >= area.y && p.y <= area.y + area.height);
        *per_col.entry((p.x - area.x).round() as i32).or_insert(0) += 1;
    }
    assert!(!per_col.is_empty());
    assert!(per_col.values().all(|&count| count <= 2));

    let bottom = area.y + area.height;
    let top = area.y;
    let min_col = (3_456_usize * 99 / 9_999) as f32;
    let max_col = (7_891_usize * 99 / 9_999) as f32;
    assert!(points
        .iter()
        .any(|p| (p.x - (area.x + min_col)).abs() < 1e-4 && (p.y - bottom).abs() < 1e-4));
    assert!(points
        .iter()
        .any(|p| (p.x - (area.x + max_col)).abs() < 1e-4 && (p.y - top).abs() < 1e-4));

    // Order of min and max within a single column matches occurrence order.
    let unit = Rect::new(0.0, 0.0, 1.0, 100.0);
    let low_then_high = drawn_points(&curve(
        &[Some(5.0), Some(1.0), Some(9.0)],
        unit,
        false,
        Color::BLUE,
    ));
    assert_eq!(
        low_then_high,
        vec![GPoint::new(0.0, 100.0), GPoint::new(0.0, 0.0)]
    );
    let high_then_low = drawn_points(&curve(
        &[Some(5.0), Some(9.0), Some(1.0)],
        unit,
        false,
        Color::BLUE,
    ));
    assert_eq!(
        high_then_low,
        vec![GPoint::new(0.0, 0.0), GPoint::new(0.0, 100.0)]
    );
}

#[test]
fn curve_gaps_log_single_point_equal_and_empty() {
    let area = Rect::new(0.0, 10.0, 100.0, 40.0);
    let vals = [
        Some(1.0),
        Some(2.0),
        Some(f64::NAN),
        Some(3.0),
        Some(4.0),
        Some(f64::INFINITY),
        Some(5.0),
        Some(6.0),
        None,
        Some(7.0),
        Some(8.0),
        Some(f64::NEG_INFINITY),
        Some(9.0),
        Some(10.0),
    ];
    let cmds = curve(&vals, area, false, Color::BLUE);
    assert_eq!(cmds.len(), 5);
    let gap_cols: Vec<f32> = [2_usize, 5, 8, 11]
        .into_iter()
        .map(|i| (i * 99 / (vals.len() - 1)) as f32)
        .collect();
    for cmd in &cmds {
        let DrawCommand::Path { points, closed, .. } = cmd else {
            panic!("expected Path for each 2-point stretch");
        };
        assert!(!closed);
        assert_eq!(points.len(), 2);
        for p in points {
            assert!(!gap_cols.iter().any(|&gx| (p.x - gx).abs() < 1e-4));
        }
    }

    let log_vals = [
        Some(1.0),
        Some(10.0),
        Some(0.0),
        Some(100.0),
        Some(1_000.0),
        Some(-5.0),
        Some(10.0),
        Some(100.0),
    ];
    let log_cmds = curve(&log_vals, area, true, Color::GREEN);
    assert_eq!(log_cmds.len(), 3);
    let log_gaps: Vec<f32> = [2_usize, 5]
        .into_iter()
        .map(|i| (i * 99 / (log_vals.len() - 1)) as f32)
        .collect();
    for p in drawn_points(&log_cmds) {
        assert!(!log_gaps.iter().any(|&gx| (p.x - gx).abs() < 1e-4));
    }

    // Single point renders as a filled circle of radius 1.5 at the vertical midpoint.
    let single = curve(&[None, Some(42.0), None], area, false, Color::RED);
    assert_eq!(single.len(), 1);
    let DrawCommand::Circle {
        center,
        radius,
        style,
    } = &single[0]
    else {
        panic!("expected Circle for single-point stretch");
    };
    assert_eq!(*radius, 1.5);
    assert_eq!(style.fill, Some(Color::RED));
    assert!((center.y - (area.y + area.height * 0.5)).abs() < 1e-4);

    // Equal values sit in the vertical middle.
    let equal = curve(&[Some(5.0), Some(5.0), Some(5.0)], area, false, Color::BLUE);
    assert_eq!(equal.len(), 1);
    let eq_pts = drawn_points(&equal);
    assert_eq!(eq_pts.len(), 3);
    for p in eq_pts {
        assert!((p.y - (area.y + area.height * 0.5)).abs() < 1e-4);
    }

    // Empty or all-gap inputs draw nothing.
    assert!(curve(&[], area, false, Color::BLUE).is_empty());
    let all_gaps = [None, Some(f64::NAN), Some(f64::INFINITY)];
    assert!(curve(&all_gaps, area, false, Color::BLUE).is_empty());
    assert!(curve(&[Some(0.0), Some(-3.0)], area, true, Color::BLUE).is_empty());
}

fn arb_curve_val() -> impl Strategy<Value = Option<f64>> {
    prop_oneof![
        3 => (-1e6_f64..1e6_f64).prop_map(Some),
        1 => Just(None),
        1 => Just(Some(f64::NAN)),
        1 => Just(Some(f64::INFINITY)),
        1 => Just(Some(0.0)),
    ]
}

proptest! {
    #[test]
    fn prop_curve_bounds_y_and_point_count(
        vals in prop::collection::vec(arb_curve_val(), 0..200),
        width in 1.0_f32..400.0_f32,
        log in any::<bool>(),
    ) {
        let area = Rect::new(5.0, 12.0, width, 80.0);
        let cmds = curve(&vals, area, log, Color::BLUE);
        let drawable_count = vals
            .iter()
            .filter(|v| match v {
                Some(x) if x.is_finite() => !log || *x > 0.0,
                _ => false,
            })
            .count();
        let pts = drawn_points(&cmds);
        prop_assert!(pts.len() <= 2 * drawable_count);
        for p in &pts {
            prop_assert!(p.x >= area.x && p.x <= area.x + area.width);
            prop_assert!(p.y >= area.y && p.y <= area.y + area.height);
        }
    }
}

fn row_texts(cmds: &[DrawCommand]) -> Vec<(&str, f32)> {
    cmds.iter()
        .filter_map(|cmd| match cmd {
            DrawCommand::Text {
                content, position, ..
            } if !content.starts_with("last ") => Some((content.as_str(), position.y)),
            _ => None,
        })
        .collect()
}

fn row_rects(cmds: &[DrawCommand], bar_x: f32) -> Vec<(Rect, Option<Color>)> {
    cmds.iter()
        .filter_map(|cmd| match cmd {
            DrawCommand::Rect { bounds, style, .. }
                if (bounds.x - bar_x).abs() < 1e-3 && bounds.y < 200.0 =>
            {
                Some((*bounds, style.fill))
            }
            _ => None,
        })
        .collect()
}

fn parse_ms_row(line: &str) -> (&str, f64) {
    let (name, rest) = line.split_once(' ').expect("name and time");
    let num = rest.strip_suffix(" ms").expect("ms suffix");
    (name, num.parse::<f64>().expect("f64 ms"))
}

#[test]
fn profile_draw_rows_report_none_part_and_chosen_color() {
    let mut page = Page::default();
    page.apply(0, &meta_event(Source::Profile, "x"));

    // No totals yet: only unaccounted and wall not measured, no bar rects.
    let no_totals = page.draw(600.0, 300.0);
    let empty_rows: Vec<&str> = row_texts(&no_totals).into_iter().map(|(s, _)| s).collect();
    assert_eq!(
        empty_rows,
        vec!["unaccounted not measured", "wall not measured"]
    );
    assert!(row_rects(&no_totals, 240.0).is_empty());

    // After tokens: parsed parts + unaccounted == wall within 0.05 * rows.
    page.apply(
        1,
        &token_event(
            1,
            Some(12.44),
            &[
                ("attention", Some(5.14)),
                ("ffn", Some(4.94)),
                ("norm", Some(1.14)),
            ],
        ),
    );
    page.apply(
        2,
        &token_event(
            2,
            Some(10.64),
            &[
                ("ffn", Some(4.14)),
                ("attention", Some(3.94)),
                ("norm", Some(0.94)),
            ],
        ),
    );
    let tok_cmds = page.draw(600.0, 300.0);
    let tok_rows = row_texts(&tok_cmds);
    let parsed: Vec<(&str, f64)> = tok_rows.iter().map(|(s, _)| parse_ms_row(s)).collect();
    let wall = parsed
        .iter()
        .find_map(|&(k, v)| (k == "wall").then_some(v))
        .expect("wall row");
    let parts_plus_unacc: f64 = parsed
        .iter()
        .filter(|&&(k, _)| k != "wall")
        .map(|&(_, v)| v)
        .sum();
    assert!((parts_plus_unacc - wall).abs() <= 0.05 * parsed.len() as f64);

    // Chosen part has a different bar colour than the other rows.
    page.part = Some("ffn".into());
    let chosen_cmds = page.draw(600.0, 300.0);
    let rects = row_rects(&chosen_cmds, 240.0);
    assert_eq!(rects.len(), 5);
    let attn_color = rects[0].1.expect("attention fill");
    let ffn_color = rects[1].1.expect("ffn fill");
    let wall_color = rects[4].1.expect("wall fill");
    assert_ne!(ffn_color, attn_color);
    assert_ne!(ffn_color, wall_color);
    assert!((rects[4].0.width - 360.0).abs() < 1e-3);

    // After a Report event, rows show the report's exact numbers.
    page.apply(
        3,
        &Event::Report {
            build: "x".into(),
            totals: Totals {
                tokens: Some(32),
                wall_ms: Some(397.0),
                parts: vec![
                    ("attention".into(), Some(163.0)),
                    ("ffn".into(), Some(157.0)),
                ],
            },
        },
    );
    let rep_cmds = page.draw(600.0, 300.0);
    let rep_rows: Vec<&str> = row_texts(&rep_cmds).into_iter().map(|(s, _)| s).collect();
    assert_eq!(
        rep_rows,
        vec![
            "attention 163.0 ms",
            "ffn 157.0 ms",
            "unaccounted 77.0 ms",
            "wall 397.0 ms",
        ]
    );

    // A None part renders "name not measured" and emits no bar rect.
    page.apply(
        4,
        &Event::Report {
            build: "x".into(),
            totals: Totals {
                tokens: Some(10),
                wall_ms: Some(100.0),
                parts: vec![("attention".into(), Some(40.0)), ("ffn".into(), None)],
            },
        },
    );
    let null_cmds = page.draw(600.0, 300.0);
    let null_rows: Vec<&str> = row_texts(&null_cmds).into_iter().map(|(s, _)| s).collect();
    assert_eq!(
        null_rows,
        vec![
            "attention 40.0 ms",
            "ffn not measured",
            "unaccounted not measured",
            "wall 100.0 ms",
        ]
    );
    let null_rects = row_rects(&null_cmds, 240.0);
    assert_eq!(null_rects.len(), 2);
    assert!(null_rects[0].0.y < 16.0);
    assert!(null_rects[1].0.y >= 48.0 && null_rects[1].0.y < 64.0);
}

fn strip_bars(cmds: &[DrawCommand], height: f32) -> Vec<Rect> {
    cmds.iter()
        .filter_map(|cmd| match cmd {
            DrawCommand::Rect { bounds, .. }
                if bounds.y >= height - 48.0 - 1e-3
                    && ((bounds.y + bounds.height) - height).abs() < 1e-3 =>
            {
                Some(*bounds)
            }
            _ => None,
        })
        .collect()
}

fn strip_label(cmds: &[DrawCommand]) -> &str {
    cmds.iter()
        .find_map(|cmd| match cmd {
            DrawCommand::Text { content, .. } if content.starts_with("last ") => {
                Some(content.as_str())
            }
            _ => None,
        })
        .expect("strip label")
}

#[test]
fn profile_strip_slots_order_and_missing_wall() {
    let width = 600.0;
    let height = 300.0;
    let slot_w = width / STRIP_LEN as f32;

    // With 3 tokens they sit at the right end (slots 117, 118, 119).
    let mut page = Page::default();
    page.apply(0, &meta_event(Source::Profile, "x"));
    page.apply(1, &token_event(1, Some(10.0), &[("ffn", Some(4.0))]));
    page.apply(2, &token_event(2, Some(20.0), &[]));
    page.apply(3, &token_event(3, Some(40.0), &[("ffn", Some(8.0))]));
    let cmds3 = page.draw(width, height);
    let bars3 = strip_bars(&cmds3, height);
    assert_eq!(bars3.len(), 3);
    assert!((bars3[0].x - 117.0 * slot_w).abs() < 1e-3);
    assert!((bars3[1].x - 118.0 * slot_w).abs() < 1e-3);
    assert!((bars3[2].x - 119.0 * slot_w).abs() < 1e-3);
    assert!((bars3[2].height - 48.0).abs() < 1e-3);
    assert_eq!(strip_label(&cmds3), "last token 40.0 ms");

    // Chosen part uses that part's ms and drops tokens lacking that part.
    page.part = Some("ffn".into());
    let part_cmds = page.draw(width, height);
    let part_bars = strip_bars(&part_cmds, height);
    assert_eq!(part_bars.len(), 2);
    assert!((part_bars[0].x - 117.0 * slot_w).abs() < 1e-3);
    assert!((part_bars[1].x - 119.0 * slot_w).abs() < 1e-3);
    assert_eq!(strip_label(&part_cmds), "last ffn 8.0 ms");
    page.part = None;

    // After 130 tokens: 120 strip bars, rightmost belongs to newest token.
    for n in 4..=129 {
        page.apply(n, &token_event(n, Some(10.0), &[]));
    }
    page.apply(130, &token_event(130, Some(50.0), &[]));
    let cmds130 = page.draw(width, height);
    let bars130 = strip_bars(&cmds130, height);
    assert_eq!(bars130.len(), STRIP_LEN);
    let rightmost = bars130
        .iter()
        .max_by(|a, b| a.x.total_cmp(&b.x))
        .expect("rightmost bar");
    assert!((rightmost.x - 119.0 * slot_w).abs() < 1e-3);
    assert!((rightmost.height - 48.0).abs() < 1e-3);
    assert!((bars130[0].height - 48.0 * 0.2).abs() < 1e-3);
    assert_eq!(strip_label(&cmds130), "last token 50.0 ms");

    // A token with wall None gets no bar and label says "last token not measured".
    let mut missing = Page::default();
    missing.apply(0, &meta_event(Source::Profile, "x"));
    missing.apply(1, &token_event(1, None, &[]));
    let miss_cmds = missing.draw(width, height);
    assert!(strip_bars(&miss_cmds, height).is_empty());
    assert_eq!(strip_label(&miss_cmds), "last token not measured");
}

#[test]
fn board_draw_texts_paths_log_scale_and_empty_guards() {
    let mut page = Page::default();
    assert!(page.draw(400.0, 200.0).is_empty());

    page.apply(0, &meta_event(Source::Board, "x"));
    assert!(page.draw(0.0, 200.0).is_empty());
    assert!(page.draw(-10.0, 200.0).is_empty());
    assert!(page.draw(f32::NAN, 200.0).is_empty());
    assert!(page.draw(400.0, 0.0).is_empty());
    assert!(page.draw(400.0, f32::INFINITY).is_empty());

    // No run yet: just the two "not measured" texts.
    let no_run = page.draw(400.0, 200.0);
    assert_eq!(no_run.len(), 2);
    let no_run_texts: Vec<&str> = no_run
        .iter()
        .filter_map(|c| match c {
            DrawCommand::Text { content, .. } => Some(content.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(no_run_texts, vec!["loss not measured", "lr not measured"]);

    page.apply(
        1,
        &Event::Run(Run {
            run: "r1".into(),
            name: "r1".into(),
            status: "running".into(),
            loss: Some(100.0),
            lr: Some(0.000_01),
            ..Run::default()
        }),
    );
    for (id, (loss, lr)) in [(2, (1.0, 1e-3)), (3, (10.0, 1e-4)), (4, (100.0, 1e-5))] {
        page.apply(
            id,
            &Event::Point {
                run: "r1".into(),
                point: Point {
                    step: Some(id),
                    loss: Some(loss),
                    lr: Some(lr),
                    grad_norm: None,
                },
            },
        );
    }

    let lin_cmds = page.draw(400.0, 200.0);
    let texts: Vec<&str> = lin_cmds
        .iter()
        .filter_map(|c| match c {
            DrawCommand::Text { content, .. } => Some(content.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(texts, vec!["loss 100", "lr 0.00001"]);
    let lin_paths: Vec<&[GPoint]> = lin_cmds
        .iter()
        .filter_map(|c| match c {
            DrawCommand::Path { points, .. } => Some(points.as_slice()),
            _ => None,
        })
        .collect();
    assert_eq!(lin_paths.len(), 2);
    assert_eq!(lin_paths[0].len(), 3);
    assert_eq!(lin_paths[1].len(), 3);
    let mid_y_linear = lin_paths[0][1].y;

    page.log_scale = true;
    let log_cmds = page.draw(400.0, 200.0);
    let log_paths: Vec<&[GPoint]> = log_cmds
        .iter()
        .filter_map(|c| match c {
            DrawCommand::Path { points, .. } => Some(points.as_slice()),
            _ => None,
        })
        .collect();
    assert_eq!(log_paths.len(), 2);
    let mid_y_log = log_paths[0][1].y;
    assert!((mid_y_linear - mid_y_log).abs() > 10.0);
    assert!(mid_y_log < mid_y_linear);
}
