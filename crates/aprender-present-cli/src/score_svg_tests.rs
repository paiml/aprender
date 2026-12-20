use super::*;

#[test]
fn render_score_svg_emits_svg_and_fails_closed_on_nan() {
    let score = QualityScore {
        overall: 85.0,
        grade: "A".to_string(),
        structural: 22.0,
        performance: 20.0,
        accessibility: 23.0,
        data: 20.0,
        documentation: 18.0,
        consistency: 20.0,
    };
    let (svg, digest) = render_score_svg(&score).expect("valid score svg");
    assert!(svg.starts_with("<svg ") && svg.ends_with("</svg>"));
    assert!(svg.contains("width=\"85.00\""));
    assert_eq!(
        digest,
        presentar_core::svg::SvgCanvas::fnv1a_64(svg.as_bytes())
    );

    let nan_score = QualityScore {
        overall: f64::NAN,
        ..score
    };
    assert!(render_score_svg(&nan_score).is_err());
}
