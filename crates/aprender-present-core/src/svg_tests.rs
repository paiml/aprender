use super::*;
use crate::draw::{FillRule, Sampling, StrokeStyle, Transform2D};
use crate::{CornerRadius, Point, Rect, TextStyle};

#[test]
fn fnv1a_64_matches_standard_test_vectors() {
    assert_eq!(SvgCanvas::fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(SvgCanvas::fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);
}

#[test]
fn invalid_dimensions_fail_closed() {
    assert_eq!(
        SvgCanvas::render_with_digest(&[], -1.0, 100.0),
        Err(SvgError::InvalidDimensions)
    );
    assert_eq!(
        SvgCanvas::render_with_digest(&[], 100.0, f32::NAN),
        Err(SvgError::InvalidDimensions)
    );
    assert_eq!(
        SvgCanvas::render_with_digest(&[], f32::INFINITY, 100.0),
        Err(SvgError::InvalidDimensions)
    );
    assert_eq!(
        SvgError::InvalidDimensions.to_string(),
        "invalid SVG viewport dimensions"
    );
}

#[test]
fn unsupported_commands_fail_closed_with_zero_silent_drops() {
    let cases = [
        (
            DrawCommand::Fill {
                path: 0,
                color: Color::BLACK,
                rule: FillRule::NonZero,
            },
            "Fill",
        ),
        (
            DrawCommand::Image {
                tensor: 1,
                bounds: Rect::new(0.0, 0.0, 10.0, 10.0),
                sampling: Sampling::Bilinear,
            },
            "Image",
        ),
        (
            DrawCommand::Group {
                children: Vec::new(),
                transform: Transform2D::identity(),
            },
            "Group",
        ),
        (
            DrawCommand::Clip {
                bounds: Rect::new(0.0, 0.0, 10.0, 10.0),
                child: Box::new(DrawCommand::filled_rect(
                    Rect::new(0.0, 0.0, 5.0, 5.0),
                    Color::BLACK,
                )),
            },
            "Clip",
        ),
        (
            DrawCommand::Opacity {
                alpha: 0.5,
                child: Box::new(DrawCommand::filled_rect(
                    Rect::new(0.0, 0.0, 5.0, 5.0),
                    Color::BLACK,
                )),
            },
            "Opacity",
        ),
    ];
    for (cmd, name) in cases {
        assert_eq!(
            SvgCanvas::render_with_digest(&[cmd], 100.0, 100.0),
            Err(SvgError::UnsupportedCommand(name))
        );
        assert_eq!(
            SvgError::UnsupportedCommand(name).to_string(),
            format!("unsupported DrawCommand::{name} in SVG")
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
fn all_supported_draw_commands_are_deterministic_and_byte_identical() {
    let cmds = vec![
        DrawCommand::Rect {
            bounds: Rect::new(-0.0, 2.0, 50.0, 30.0),
            radius: CornerRadius::uniform(4.0),
            style: BoxStyle {
                fill: Some(Color::RED),
                stroke: Some(StrokeStyle {
                    color: Color::BLACK,
                    width: 2.0,
                    ..StrokeStyle::default()
                }),
                shadow: None,
            },
        },
        DrawCommand::Circle {
            center: Point::new(25.0, 25.0),
            radius: 10.0,
            style: BoxStyle::stroke(StrokeStyle::default()),
        },
        DrawCommand::Path {
            points: vec![Point::new(0.0, 0.0), Point::new(10.0, 20.0)],
            closed: true,
            style: StrokeStyle::default(),
        },
        DrawCommand::Path {
            points: Vec::new(),
            closed: false,
            style: StrokeStyle::default(),
        },
        DrawCommand::Arc {
            center: Point::new(40.0, 40.0),
            radius: 15.0,
            start_angle: 0.0,
            end_angle: 4.0,
            color: Color::BLUE,
        },
    ];
    let (svg1, d1) = SvgCanvas::render_with_digest(&cmds, 120.0, 80.0).expect("render 1");
    let (svg2, d2) = SvgCanvas::render_with_digest(&cmds, 120.0, 80.0).expect("render 2");
    assert_eq!(svg1, svg2);
    assert_eq!(d1, d2);
    assert!(
        !svg1.contains("-0.00"),
        "negative zero must be normalized: {svg1}"
    );
    assert!(
        svg1.contains("<rect x=\"0.00\" y=\"2.00\" width=\"50.00\" height=\"30.00\" rx=\"4.00\"")
    );
    assert!(svg1.contains("<circle cx=\"25.00\" cy=\"25.00\" r=\"10.00\" fill=\"none\""));
    assert!(svg1.contains("<path d=\"M0.00 0.00 L10.00 20.00 Z\""));
    assert!(svg1.contains("A15.00 15.00 0 1 1"));
}
