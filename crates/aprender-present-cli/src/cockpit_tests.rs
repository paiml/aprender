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
    let (svg_low, _) = render_score_cockpit_svg(&m, &make_score(49.99)).expect("49.99");
    assert!(svg_low.contains("apr:20.0 llama:20.0 (1.00x DIVERGE)"));
    let below_50 = f64::from_bits(50.0_f64.to_bits() - 1);
    let (svg_ulp, _) = render_score_cockpit_svg(&m, &make_score(below_50)).expect("50.0-1ulp");
    assert!(svg_ulp.contains("apr:20.0 llama:20.0 (1.00x DIVERGE)"));
    let (svg_eq, _) = render_score_cockpit_svg(&m, &make_score(50.0)).expect("50.0");
    assert!(svg_eq.contains("apr:20.0 llama:20.0 (1.00x MATCH)"));
    assert_eq!(
        format_fnv1a(0x0000_0000_0000_00ab),
        "fnv1a=00000000000000ab"
    );
}
