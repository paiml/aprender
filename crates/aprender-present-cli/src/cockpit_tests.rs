use super::*;

#[test]
fn render_score_cockpit_svg_pins_parity_50_boundary() {
    let m = presentar_yaml::Manifest::from_yaml(
        "presentar: \"1.0\"\nname: \"B\"\nversion: \"1.0.0\"\nlayout:\n  type: stack\n  sections: []\n",
    )
    .expect("manifest");
    let make_score = |overall: f64| QualityScore {
        overall,
        grade: "C".to_string(),
        structural: 0.0,
        performance: 20.0,
        accessibility: 0.0,
        data: 0.0,
        documentation: 0.0,
        consistency: 0.0,
    };
    let (svg_low, _) = render_score_cockpit_svg(&m, &make_score(49.9)).expect("49.9");
    assert!(svg_low.contains("apr:20.0 llama:20.0 (1.00x DIVERGE)"));
    let (svg_eq, _) = render_score_cockpit_svg(&m, &make_score(50.0)).expect("50.0");
    assert!(svg_eq.contains("apr:20.0 llama:20.0 (1.00x MATCH)"));
}
