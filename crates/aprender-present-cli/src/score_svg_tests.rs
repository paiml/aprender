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
    assert!(svg.starts_with(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="100.00" height="24.00" viewBox="0 0 100.00 24.00">"#
    ));
    assert!(svg.ends_with("</svg>"));
    assert!(svg.contains(r#"width="100.00" height="24.00" fill="rgba(255,255,255,1.000)""#));
    assert!(svg.contains(r#"width="85.00" height="24.00" fill="rgba(0,255,0,1.000)""#));
    assert!(svg.contains(r#"fill="rgba(0,0,0,1.000)">85.0/100 (A)</text>"#));
    assert_eq!(
        digest,
        presentar_core::svg::SvgCanvas::fnv1a_64(svg.as_bytes())
    );

    let full = QualityScore {
        overall: 100.0,
        grade: "A+".to_string(),
        structural: 25.0,
        performance: 20.0,
        accessibility: 20.0,
        data: 15.0,
        documentation: 10.0,
        consistency: 10.0,
    };
    let (full_svg, _) = render_score_svg(&full).expect("100 score svg");
    assert!(full_svg.contains(r#"width="100.00" height="24.00" fill="rgba(0,255,0,1.000)""#));
    assert!(full_svg.contains(">100.0/100 (A+)</text>"));

    let nan_score = QualityScore {
        overall: f64::NAN,
        ..score
    };
    assert!(render_score_svg(&nan_score).is_err());
    assert!(render_score_ppm(&nan_score).is_err());
}

#[test]
fn render_score_ppm_emits_valid_p3_and_rejects_out_of_range() {
    let mk = |overall: f64| QualityScore {
        overall,
        grade: "A".to_string(),
        structural: 20.0,
        performance: 20.0,
        accessibility: 20.0,
        data: 15.0,
        documentation: 10.0,
        consistency: 10.0,
    };
    let ppm = render_score_ppm(&mk(85.0)).expect("85 ppm");
    let lines: Vec<&str> = ppm.lines().collect();
    assert_eq!(lines[0], "P3");
    assert_eq!(lines[1], "100 24");
    assert_eq!(lines[2], "255");
    assert_eq!(lines.len(), 3 + 100 * 24);
    assert_eq!(lines[3], "0 255 0");
    assert_eq!(lines[3 + 84], "0 255 0");
    assert_eq!(lines[3 + 85], "255 255 255");
    assert_eq!(lines[3 + 99], "255 255 255");

    let zero = render_score_ppm(&mk(0.0)).expect("0 ppm");
    assert!(zero.lines().skip(3).all(|l| l == "255 255 255"));
    let full = render_score_ppm(&mk(100.0)).expect("100 ppm");
    assert!(full.lines().skip(3).all(|l| l == "0 255 0"));

    assert!(render_score_ppm(&mk(-0.1)).is_err());
    assert!(render_score_ppm(&mk(100.1)).is_err());
    assert!(render_score_ppm(&mk(f64::INFINITY)).is_err());
}
