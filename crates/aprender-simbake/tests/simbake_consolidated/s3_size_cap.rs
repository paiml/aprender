//! SIMBAKE S3 (§4.3, §5.2, R11, D52, #8441): measure S2 exact-tier sizes
//! (with and without `const-f64`), enforce the default R11 byte size cap, and
//! verify SB-5 (`lanes = 0` partition) and SB-6 (`file_bytes <= cap_bytes`).

use aprender_simbake::sim::{
    parse_sim_fcpxml_with_max_bytes, verify_s3_facts, write_with_options, WriteOptions,
    DEFAULT_MAX_BYTES,
};
use aprender_simbake::{bake_digest, parse_sim_fcpxml, sim::write};

const PERSP_XML: &str = include_str!("../fixtures/sim-synthetic/perspective.fcpxml");
const ORTHO_XML: &str = include_str!("../fixtures/sim-synthetic/orthographic.fcpxml");
const PERSP_DIGEST: &str =
    include_str!("../fixtures/sim-synthetic/expected-bake-digest-perspective.txt");
const ORTHO_DIGEST: &str =
    include_str!("../fixtures/sim-synthetic/expected-bake-digest-orthographic.txt");

#[test]
fn s3_measures_s2_fixture_sizes_with_and_without_const_f64() {
    let persp = parse_sim_fcpxml(PERSP_XML).expect("parse perspective");
    let ortho = parse_sim_fcpxml(ORTHO_XML).expect("parse orthographic");

    let persp_const = write_with_options(&persp, WriteOptions::default()).expect("write persp");
    let ortho_const = write_with_options(&ortho, WriteOptions::default()).expect("write ortho");
    assert_eq!(persp_const.len(), 28_123);
    assert_eq!(ortho_const.len(), 28_127);
    assert!(persp_const.contains("const-f64:"));
    assert!(ortho_const.contains("const-f64:"));

    let raw_opts = WriteOptions {
        max_bytes: DEFAULT_MAX_BYTES,
        allow_const: false,
    };
    let persp_raw = write_with_options(&persp, raw_opts).expect("write persp raw");
    let ortho_raw = write_with_options(&ortho, raw_opts).expect("write ortho raw");
    assert_eq!(persp_raw.len(), 40_211);
    assert_eq!(ortho_raw.len(), 40_215);
    assert!(!persp_raw.contains("const-f64:"));
    assert!(persp_raw.contains("b64le-f64:"));

    // Uncompressed b64le-f64 round-trips to the exact same model and OPSD1 digest.
    let parsed_raw = parse_sim_fcpxml(&persp_raw).expect("parse raw persp");
    assert_eq!(parsed_raw, persp);
    assert_eq!(
        bake_digest(&parsed_raw).expect("persp digest"),
        PERSP_DIGEST.trim()
    );
    let parsed_ortho_raw = parse_sim_fcpxml(&ortho_raw).expect("parse raw ortho");
    assert_eq!(parsed_ortho_raw, ortho);
    assert_eq!(
        bake_digest(&parsed_ortho_raw).expect("ortho digest"),
        ORTHO_DIGEST.trim()
    );

    // R11 default cap: 4 MiB, strictly inside S0R's measured 5 MB Resolve import envelope.
    assert_eq!(DEFAULT_MAX_BYTES, 4 * 1024 * 1024);
    assert!(DEFAULT_MAX_BYTES <= 5 * 1000 * 1000);
}

#[test]
fn s3_sb5_and_sb6_pass_on_clean_s2_fixtures_with_lanes_zero() {
    let f_p = verify_s3_facts(PERSP_XML, DEFAULT_MAX_BYTES).expect("persp facts");
    assert!(f_p.sb5_ok());
    assert!(f_p.sb6_ok());
    assert_eq!(f_p.entities, 6);
    assert_eq!(f_p.in_lanes, 0);
    assert_eq!(f_p.in_overflow, 6);
    assert_eq!(f_p.in_both, 0);
    assert_eq!(f_p.file_bytes, 28_123);
    assert_eq!(f_p.cap_bytes, DEFAULT_MAX_BYTES);

    let f_o = verify_s3_facts(ORTHO_XML, DEFAULT_MAX_BYTES).expect("ortho facts");
    assert!(f_o.sb5_ok());
    assert!(f_o.sb6_ok());
    assert_eq!(f_o.file_bytes, 28_127);
}

#[test]
fn s3_sb6_goes_red_on_over_cap_file() {
    let persp = parse_sim_fcpxml(PERSP_XML).expect("parse persp");
    let exact_cap = PERSP_XML.len();

    // Exact boundary passes; 1 byte over fails closed with R11 (over_cap).
    assert!(parse_sim_fcpxml_with_max_bytes(PERSP_XML, exact_cap).is_ok());
    assert!(verify_s3_facts(PERSP_XML, exact_cap).is_ok());
    let under_opts = WriteOptions {
        max_bytes: exact_cap,
        allow_const: true,
    };
    assert!(write_with_options(&persp, under_opts).is_ok());

    let over_cap = exact_cap - 1;
    let err_read = parse_sim_fcpxml_with_max_bytes(PERSP_XML, over_cap).expect_err("over cap read");
    assert_eq!(err_read.rule, "R11");
    assert!(err_read.detail.starts_with("over_cap:"));

    let err_facts = verify_s3_facts(PERSP_XML, over_cap).expect_err("over cap facts");
    assert_eq!(err_facts.rule, "R11");

    let over_opts = WriteOptions {
        max_bytes: over_cap,
        allow_const: true,
    };
    let err_write = write_with_options(&persp, over_opts).expect_err("over cap write");
    assert_eq!(err_write.rule, "R11");

    // Realistic default-cap (> 4 MiB) over-cap check (RK-4 / SB-6).
    let mut big = persp;
    big.entities.truncate(1);
    let frames = 30_000_usize;
    big.base.frames = u64::try_from(frames).expect("frames fit u64");
    big.entities[0].despawn = u32::try_from(frames).expect("frames fit u32");
    big.entities[0].state.clear();
    for ch in &mut big.camera {
        let v = ch[0];
        ch.resize(frames, v);
    }
    // Vary 14 channels across 30,000 frames: 14 * 30,000 * 8 * 4/3 = ~4.48 MB (> 4 MiB).
    for (idx, ch) in big.entities[0].channels.iter_mut().enumerate() {
        let base = ch[0];
        if idx < 14 {
            *ch = (0..frames).map(|f| base + (f as f64) * 1e-3).collect();
        } else {
            ch.resize(frames, base);
        }
    }

    let err_default = write(&big).expect_err("exceeds DEFAULT_MAX_BYTES");
    assert_eq!(err_default.rule, "R11");
    assert!(err_default.detail.starts_with("over_cap:"));

    let wide_opts = WriteOptions {
        max_bytes: 8 * 1024 * 1024,
        allow_const: true,
    };
    let big_xml = write_with_options(&big, wide_opts).expect("writes under wider cap");
    assert!(big_xml.len() > DEFAULT_MAX_BYTES);
    let err_default_read = parse_sim_fcpxml(&big_xml).expect_err("default read refuses over-cap");
    assert_eq!(err_default_read.rule, "R11");
}

#[test]
fn s3_sb5_goes_red_on_lanes_and_overflow_partition_breaches() {
    let bad_lanes = PERSP_XML.replace(
        "<md key=\"org.paiml.sim.lanes\" value=\"0\"/>",
        "<md key=\"org.paiml.sim.lanes\" value=\"1\"/>",
    );
    assert_eq!(
        verify_s3_facts(&bad_lanes, DEFAULT_MAX_BYTES)
            .expect_err("lanes != 0")
            .rule,
        "D52"
    );

    let bad_dup = PERSP_XML.replace(
        "value=\"e0_sphere,e2_cyl,e3_plane,e5_label,e4_poly,e1_box\"",
        "value=\"e0_sphere,e0_sphere,e3_plane,e5_label,e4_poly,e1_box\"",
    );
    assert_eq!(
        verify_s3_facts(&bad_dup, DEFAULT_MAX_BYTES)
            .expect_err("duplicate overflow id")
            .rule,
        "R12"
    );

    let bad_unlisted = PERSP_XML.replace(
        "</metadata>",
        "<md key=\"org.paiml.sim.e.e9_rogue.kind\" value=\"sphere\"/></metadata>",
    );
    assert_eq!(
        verify_s3_facts(&bad_unlisted, DEFAULT_MAX_BYTES)
            .expect_err("entity outside overflow")
            .rule,
        "R7"
    );

    let bad_empty = PERSP_XML.replace(
        "value=\"e0_sphere,e2_cyl,e3_plane,e5_label,e4_poly,e1_box\"",
        "value=\"\"",
    );
    assert_eq!(
        verify_s3_facts(&bad_empty, DEFAULT_MAX_BYTES)
            .expect_err("empty overflow")
            .rule,
        "R12"
    );
}
