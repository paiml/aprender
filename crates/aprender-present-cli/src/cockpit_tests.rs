use super::*;

#[test]
fn render_score_cockpit_svg_omits_compare_and_pads_fnv1a() {
    let m = presentar_yaml::Manifest::from_yaml(
        "presentar: \"1.0\"\nname: \"B\"\nversion: \"1.0.0\"\nlayout:\n  type: stack\n  sections: []\n",
    )
    .expect("manifest");
    let score = QualityScore {
        overall: 49.99,
        grade: "C".to_string(),
        structural: 0.0,
        performance: 20.0,
        accessibility: 0.0,
        data: 0.0,
        documentation: 0.0,
        consistency: 0.0,
    };
    let (svg, _) = render_score_cockpit_svg(&m, &score).expect("cockpit svg");
    assert!(svg.contains("tier:canvas2d (cli-svg) | LIVE"));
    assert!(!svg.contains("llama:"));
    assert_eq!(
        format_fnv1a(0x0000_0000_0000_00ab),
        "fnv1a=00000000000000ab"
    );
}
