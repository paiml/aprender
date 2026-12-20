use super::*;
use crate::draw::{FillRule, LineCap, LineJoin, Sampling, Shadow, StrokeStyle, Transform2D};
use crate::widget::{FontStyle, FontWeight};
use crate::{CornerRadius, Point, Rect, TextStyle};

#[test]
fn fnv1a_64_matches_standard_test_vectors() {
    assert_eq!(SvgCanvas::fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(SvgCanvas::fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);
}

#[test]
fn invalid_dimensions_fail_closed_for_zero_negative_and_non_finite() {
    let bad = [
        (0.0, 100.0),
        (100.0, 0.0),
        (0.004, 100.0),
        (100.0, 0.004),
        (-1.0, 100.0),
        (100.0, -1.0),
        (f32::NAN, 100.0),
        (100.0, f32::NAN),
        (f32::INFINITY, 100.0),
        (100.0, f32::INFINITY),
    ];
    for (w, h) in bad {
        assert_eq!(
            SvgCanvas::render_with_digest(&[], w, h),
            Err(SvgError::InvalidValue("viewport")),
            "expected InvalidValue(viewport) for ({w}, {h})"
        );
    }
    assert_eq!(
        SvgError::InvalidValue("viewport").to_string(),
        "invalid SVG viewport"
    );
}

#[test]
fn non_finite_and_negative_dimensions_fail_closed() {
    let bad_cmds = [
        (
            DrawCommand::filled_rect(Rect::new(f32::NAN, 0.0, 10.0, 10.0), Color::BLACK),
            "coordinate",
        ),
        (
            DrawCommand::filled_rect(Rect::new(0.0, 0.0, -1.0, 10.0), Color::BLACK),
            "rect",
        ),
        (
            DrawCommand::filled_rect(Rect::new(0.0, 0.0, 10.0, -0.004), Color::BLACK),
            "rect",
        ),
        (
            DrawCommand::filled_rect(Rect::new(0.0, 0.0, 0.004, 10.0), Color::BLACK),
            "rect",
        ),
        (
            DrawCommand::rounded_rect(Rect::new(0.0, 0.0, 10.0, 10.0), 0.004, Color::BLACK),
            "radius",
        ),
        (
            DrawCommand::Path {
                points: vec![Point::new(0.0, 0.0)],
                closed: false,
                style: StrokeStyle {
                    width: 0.004,
                    ..StrokeStyle::default()
                },
            },
            "stroke-width",
        ),
        (
            DrawCommand::filled_circle(Point::new(f32::NAN, 5.0), 5.0, Color::RED),
            "coordinate",
        ),
        (
            DrawCommand::filled_circle(Point::new(5.0, 5.0), -1.0, Color::RED),
            "radius",
        ),
        (
            DrawCommand::Path {
                points: vec![Point::new(0.0, f32::INFINITY)],
                closed: false,
                style: StrokeStyle::default(),
            },
            "coordinate",
        ),
        (
            DrawCommand::Path {
                points: vec![Point::new(0.0, 0.0)],
                closed: false,
                style: StrokeStyle {
                    width: -0.004,
                    ..StrokeStyle::default()
                },
            },
            "stroke-width",
        ),
        (
            DrawCommand::Arc {
                center: Point::new(10.0, 10.0),
                radius: 5.0,
                start_angle: f32::NAN,
                end_angle: 1.0,
                color: Color::BLUE,
            },
            "angle",
        ),
        (
            DrawCommand::Arc {
                center: Point::new(10.0, 10.0),
                radius: -2.0,
                start_angle: 0.0,
                end_angle: 1.0,
                color: Color::BLUE,
            },
            "radius",
        ),
        (
            DrawCommand::Arc {
                center: Point::new(10.0, 10.0),
                radius: 5.0,
                start_angle: 0.0,
                end_angle: std::f32::consts::TAU,
                color: Color::BLUE,
            },
            "arc-span",
        ),
        (
            DrawCommand::Arc {
                center: Point::new(10.0, 10.0),
                radius: 5.0,
                start_angle: std::f32::consts::TAU,
                end_angle: 0.0,
                color: Color::BLUE,
            },
            "arc-span",
        ),
        (
            DrawCommand::Arc {
                center: Point::new(10.0, 10.0),
                radius: 5.0,
                start_angle: 0.0,
                end_angle: f32::from_bits(std::f32::consts::TAU.to_bits() - 1),
                color: Color::BLUE,
            },
            "arc-span",
        ),
        (
            DrawCommand::Arc {
                center: Point::new(0.0, 0.0),
                radius: 10.0,
                start_angle: 0.0,
                end_angle: std::f32::consts::TAU - 1e-4,
                color: Color::BLUE,
            },
            "arc-span",
        ),
        (
            DrawCommand::Arc {
                center: Point::new(0.0, 0.0),
                radius: 10.0,
                start_angle: 0.0,
                end_angle: 0.0,
                color: Color::BLUE,
            },
            "arc-span",
        ),
        (
            DrawCommand::Arc {
                center: Point::new(0.0, 0.0),
                radius: 5.0,
                start_angle: 0.0,
                end_angle: 3.0 * std::f32::consts::PI,
                color: Color::BLUE,
            },
            "arc-span",
        ),
        (
            DrawCommand::Text {
                content: "x".to_string(),
                position: Point::new(0.0, f32::NEG_INFINITY),
                style: TextStyle::default(),
            },
            "coordinate",
        ),
        (
            DrawCommand::Text {
                content: "x".to_string(),
                position: Point::new(0.0, 0.0),
                style: TextStyle {
                    size: 0.0,
                    ..TextStyle::default()
                },
            },
            "font-size",
        ),
        (
            DrawCommand::Text {
                content: "x".to_string(),
                position: Point::new(0.0, 0.0),
                style: TextStyle {
                    size: 0.004,
                    ..TextStyle::default()
                },
            },
            "font-size",
        ),
        (
            DrawCommand::Text {
                content: "a\x00b".to_string(),
                position: Point::new(0.0, 0.0),
                style: TextStyle::default(),
            },
            "control-char",
        ),
        (
            DrawCommand::Text {
                content: "bell\x07".to_string(),
                position: Point::new(0.0, 0.0),
                style: TextStyle::default(),
            },
            "control-char",
        ),
        (
            DrawCommand::Text {
                content: "a\u{FFFE}b".to_string(),
                position: Point::new(0.0, 0.0),
                style: TextStyle::default(),
            },
            "control-char",
        ),
        (
            DrawCommand::Text {
                content: "a\u{FFFF}b".to_string(),
                position: Point::new(0.0, 0.0),
                style: TextStyle::default(),
            },
            "control-char",
        ),
        (
            DrawCommand::filled_rect(
                Rect::new(0.0, 0.0, 10.0, 10.0),
                Color::rgba(f32::NAN, 0.0, 0.0, 1.0),
            ),
            "color",
        ),
    ];
    for (cmd, kind) in bad_cmds {
        assert_eq!(
            SvgCanvas::render_with_digest(&[cmd], 100.0, 100.0),
            Err(SvgError::InvalidValue(kind))
        );
    }
}

#[test]
fn large_f32_coordinates_do_not_overflow_to_inf() {
    let cmds = [DrawCommand::filled_rect(
        Rect::new(3.5e37, 0.0, 10.0, 10.0),
        Color::BLACK,
    )];
    let (svg, _) = SvgCanvas::render_with_digest(&cmds, 100.0, 100.0).expect("finite f64");
    assert!(!svg.contains("inf"), "overflowed to inf: {svg}");
    assert!(!svg.contains("NaN"), "overflowed to NaN: {svg}");
}

#[test]
fn unsupported_commands_and_style_fields_fail_closed_with_zero_silent_drops() {
    let empty_path = DrawCommand::Path {
        points: Vec::new(),
        closed: false,
        style: StrokeStyle::default(),
    };
    assert_eq!(
        SvgCanvas::render_with_digest(&[empty_path], 100.0, 100.0),
        Err(SvgError::InvalidValue("empty path"))
    );

    let cases = [
        (
            DrawCommand::Rect {
                bounds: Rect::new(0.0, 0.0, 10.0, 10.0),
                radius: CornerRadius {
                    top_left: 4.0,
                    top_right: 0.0,
                    bottom_right: 0.0,
                    bottom_left: 0.0,
                },
                style: BoxStyle::fill(Color::BLACK),
            },
            "non-uniform CornerRadius",
        ),
        (
            DrawCommand::Rect {
                bounds: Rect::new(0.0, 0.0, 10.0, 10.0),
                radius: CornerRadius {
                    top_left: 4.0,
                    top_right: 4.004,
                    bottom_right: 4.0,
                    bottom_left: 4.0,
                },
                style: BoxStyle::fill(Color::BLACK),
            },
            "non-uniform CornerRadius",
        ),
        (
            DrawCommand::Rect {
                bounds: Rect::new(0.0, 0.0, 10.0, 10.0),
                radius: CornerRadius::ZERO,
                style: BoxStyle::fill(Color::BLACK).with_shadow(Shadow::default()),
            },
            "BoxStyle.shadow",
        ),
        (
            DrawCommand::Path {
                points: vec![Point::new(0.0, 0.0), Point::new(5.0, 5.0)],
                closed: false,
                style: StrokeStyle {
                    dash: vec![2.0, 2.0],
                    ..StrokeStyle::default()
                },
            },
            "StrokeStyle",
        ),
        (
            DrawCommand::Path {
                points: vec![Point::new(0.0, 0.0), Point::new(5.0, 5.0)],
                closed: false,
                style: StrokeStyle {
                    cap: LineCap::Round,
                    join: LineJoin::Round,
                    ..StrokeStyle::default()
                },
            },
            "StrokeStyle",
        ),
        (
            DrawCommand::Text {
                content: "b".to_string(),
                position: Point::new(0.0, 0.0),
                style: TextStyle {
                    weight: FontWeight::Bold,
                    style: FontStyle::Italic,
                    ..TextStyle::default()
                },
            },
            "TextStyle",
        ),
        (
            DrawCommand::Fill {
                path: 0,
                color: Color::BLACK,
                rule: FillRule::NonZero,
            },
            "DrawCommand::Fill",
        ),
        (
            DrawCommand::Image {
                tensor: 1,
                bounds: Rect::new(0.0, 0.0, 10.0, 10.0),
                sampling: Sampling::Bilinear,
            },
            "DrawCommand::Image",
        ),
        (
            DrawCommand::image_data(Rect::new(0.0, 0.0, 1.0, 1.0), 1, 1, vec![0, 0, 0, 255])
                .expect("1x1"),
            "DrawCommand::ImageData",
        ),
        (
            DrawCommand::Group {
                children: Vec::new(),
                transform: Transform2D::identity(),
            },
            "DrawCommand::Group",
        ),
        (
            DrawCommand::Clip {
                bounds: Rect::new(0.0, 0.0, 10.0, 10.0),
                child: Box::new(DrawCommand::filled_rect(
                    Rect::new(0.0, 0.0, 5.0, 5.0),
                    Color::BLACK,
                )),
            },
            "DrawCommand::Clip",
        ),
        (
            DrawCommand::Opacity {
                alpha: 0.5,
                child: Box::new(DrawCommand::filled_rect(
                    Rect::new(0.0, 0.0, 5.0, 5.0),
                    Color::BLACK,
                )),
            },
            "DrawCommand::Opacity",
        ),
    ];
    for (cmd, name) in cases {
        assert_eq!(
            SvgCanvas::render_with_digest(&[cmd], 100.0, 100.0),
            Err(SvgError::UnsupportedCommand(name))
        );
        assert_eq!(
            SvgError::UnsupportedCommand(name).to_string(),
            format!("unsupported {name} in SVG")
        );
    }
}

#[test]
fn text_command_renders_escaped_xml_and_kills_silent_drop() {
    let cmds = vec![DrawCommand::Text {
        content: "<script>\"a\" & 'b'</script>".to_string(),
        position: Point::new(12.0, 24.0),
        style: TextStyle {
            size: 14.0,
            color: Color::WHITE,
            ..TextStyle::default()
        },
    }];
    let (svg, digest) = SvgCanvas::render_with_digest(&cmds, 200.0, 80.0).expect("valid SVG");
    assert!(
        svg.contains(
            "<text x=\"12.00\" y=\"24.00\" font-size=\"14.00\" fill=\"rgba(255,255,255,1.000)\">\
             &lt;script&gt;&quot;a&quot; &amp; &apos;b&apos;&lt;/script&gt;</text>"
        ),
        "missing escaped <text>: {svg}"
    );
    assert!(!svg.contains("<script>"));
    assert_eq!(digest, SvgCanvas::fnv1a_64(svg.as_bytes()));
    let (empty_svg, empty_digest) = SvgCanvas::render_with_digest(&[], 200.0, 80.0).unwrap();
    assert_ne!(svg, empty_svg);
    assert_ne!(digest, empty_digest);
}

#[test]
fn negative_zero_and_sub_cent_values_never_leak_across_all_variants() {
    let neg_alpha = Color::rgba(0.0, 0.0, 0.0, -0.0);
    let cmds = vec![
        DrawCommand::Rect {
            bounds: Rect::new(-0.004, -0.0, 50.0, 30.0),
            radius: CornerRadius::uniform(4.0),
            style: BoxStyle {
                fill: Some(neg_alpha),
                stroke: Some(StrokeStyle {
                    color: Color::BLACK,
                    width: -0.0,
                    ..StrokeStyle::default()
                }),
                shadow: None,
            },
        },
        DrawCommand::Circle {
            center: Point::new(-0.004, -0.0),
            radius: -0.0,
            style: BoxStyle::stroke(StrokeStyle::default()),
        },
        DrawCommand::Path {
            points: vec![Point::new(-0.004, -0.0), Point::new(10.0, 20.0)],
            closed: true,
            style: StrokeStyle {
                color: Color::BLACK,
                width: -0.0,
                ..StrokeStyle::default()
            },
        },
        DrawCommand::Arc {
            center: Point::new(-0.0, -0.004),
            radius: 15.0,
            start_angle: 0.0,
            end_angle: 4.0,
            color: Color::BLUE,
        },
        DrawCommand::Text {
            content: "ok".to_string(),
            position: Point::new(-0.004, -0.0),
            style: TextStyle {
                size: 12.0,
                color: neg_alpha,
                ..TextStyle::default()
            },
        },
    ];
    let (svg1, d1) = SvgCanvas::render_with_digest(&cmds, 120.0, 80.0).expect("render 1");
    let (svg2, d2) = SvgCanvas::render_with_digest(&cmds, 120.0, 80.0).expect("render 2");
    assert_eq!(svg1, svg2);
    assert_eq!(d1, d2);
    assert!(svg1.starts_with(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="120.00" height="80.00" viewBox="0 0 120.00 80.00">"#
    ));
    assert!(svg1.ends_with("</svg>"));
    assert!(!svg1.contains("-0.00"), "negative zero leaked: {svg1}");
    assert!(!svg1.contains("-0.000"), "negative alpha leaked: {svg1}");
    assert!(
        svg1.contains("<rect x=\"0.00\" y=\"0.00\" width=\"50.00\" height=\"30.00\" rx=\"4.00\"")
    );
    assert!(svg1.contains("<circle cx=\"0.00\" cy=\"0.00\" r=\"0.00\" fill=\"none\""));
    assert!(svg1.contains("<path d=\"M0.00 0.00 L10.00 20.00 Z\""));
    assert!(svg1.contains("A15.00 15.00 0 1 1"));
    assert!(svg1.contains("<text x=\"0.00\" y=\"0.00\" font-size=\"12.00\""));
}

#[test]
fn reversed_arc_sets_counter_clockwise_sweep_flag_zero() {
    let cmds = [DrawCommand::Arc {
        center: Point::new(50.0, 50.0),
        radius: 20.0,
        start_angle: std::f32::consts::FRAC_PI_2,
        end_angle: 0.0,
        color: Color::RED,
    }];
    let (svg, _) = SvgCanvas::render_with_digest(&cmds, 100.0, 100.0).expect("reversed arc");
    assert!(
        svg.contains("A20.00 20.00 0 0 0 70.00 50.00 Z"),
        "expected sweep-flag 0 for reversed arc: {svg}"
    );
}
