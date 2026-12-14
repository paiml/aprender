//! SIMBAKE shape rules SB-1..SB-13 (SIMBAKE-001 §5.2): one planted mutant per rule.
//!
//! Each mutant is refused with the code that origin/main actually emits for it. The
//! reader and baker emit no `SB-*` code except SB-2 (bake continuity); every other
//! shape surfaces as an R-, D-, F- code, and each test names that code and where it
//! is raised. Rules with no enforcement on origin/main are not tested here:
//! SB-3 (thinned tracks, portable tier deferred by D52), SB-4 (no invariant API on
//! `Bakeable`), SB-9 and SB-10 (no `--repro` stage in this crate), and the
//! `derived_from_fcpxml_sha256` part of SB-13 (it lives in a facts file). SB-8 is not
//! in the §5.2 table.

use aprender_simbake::{
    bake_sim, parse_sim_fcpxml, parse_sim_fcpxml_with_max_bytes, verify_s3_facts, Bakeable, Body,
    Rational, Refusal, SimProject,
};

const PERSP_XML: &str = include_str!("fixtures/sim-synthetic/perspective.fcpxml");

/// Replaces the whole `<md key="KEY" value="..."/>` element for `key`.
fn md_span(xml: &str, key: &str) -> std::ops::Range<usize> {
    let open = format!("<md key=\"{key}\" value=\"");
    let start = xml.find(&open).expect("fixture holds the key");
    let end = start + xml[start..].find("\"/>").expect("element closes") + "\"/>".len();
    start..end
}

fn with_md_value(xml: &str, key: &str, value: &str) -> String {
    let mut out = xml.to_string();
    let elem = format!("<md key=\"{key}\" value=\"{value}\"/>");
    out.replace_range(md_span(xml, key), &elem);
    out
}

fn without_md(xml: &str, key: &str) -> String {
    let mut out = xml.to_string();
    out.replace_range(md_span(xml, key), "");
    out
}

fn reader_refusal(xml: &str) -> Refusal {
    parse_sim_fcpxml(xml).expect_err("mutant must be refused")
}

fn fps() -> Rational {
    Rational { num: 60, den: 1 }
}

/// A `Bakeable` that replays a fixed script: frame `f` is the snapshot after `f` steps.
struct Scripted {
    script: Vec<Vec<Body>>,
    cur: usize,
    dt_now: f64,
    dt_after_first_step: f64,
}

impl Scripted {
    fn new(script: Vec<Vec<Body>>, dt: f64, dt_after_first_step: f64) -> Self {
        Self {
            script,
            cur: 0,
            dt_now: dt,
            dt_after_first_step,
        }
    }
}

impl Bakeable for Scripted {
    fn dt(&self) -> f64 {
        self.dt_now
    }

    fn step(&mut self) -> Result<(), String> {
        self.cur += 1;
        if self.cur == 1 {
            self.dt_now = self.dt_after_first_step;
        }
        Ok(())
    }

    fn snapshot(&self) -> ([f64; 3], [f64; 4], Vec<Body>) {
        let bodies = self.script.get(self.cur).cloned().unwrap_or_default();
        ([0.0; 3], [0.0, 0.0, 0.0, 1.0], bodies)
    }

    fn identity(&self) -> [String; 6] {
        let sha = "a".repeat(64);
        [
            "aprender-simulate".into(),
            sha.clone(),
            "scripted".into(),
            "7".into(),
            sha,
            "m".into(),
        ]
    }
}

fn body(id: &str, kind: &'static str) -> Body {
    (id.to_string(), kind, [0.0; 3], 1.0, [1.0; 4])
}

fn bake(sim: &mut Scripted, frames: u64, k: u32) -> Result<(SimProject, String, String), Refusal> {
    bake_sim(sim, "sb-shapes", fps(), frames, k, ("perspective", 45.0))
}

#[test]
fn unmutated_fixture_and_clean_bake_are_accepted() {
    parse_sim_fcpxml(PERSP_XML).expect("the fixture reads");
    let script = vec![vec![body("a", "sphere")], vec![body("a", "sphere")]];
    let mut sim = Scripted::new(script, 1.0, 1.0);
    let (_, xml, _) = bake(&mut sim, 2, 1).expect("a clean bake is accepted");
    parse_sim_fcpxml(&xml).expect("the baked file reads back");
}

/// SB-1 `k`, `dt_positive`: the reader refuses `k = 0` and `dt = 0` as R6, and the
/// baker refuses the same values as R6 before it takes any step.
#[test]
fn sb1_k_and_dt_refused_as_r6() {
    for (key, value) in [("org.paiml.sim.k", "0"), ("org.paiml.sim.dt", "0")] {
        let xml = with_md_value(PERSP_XML, key, value);
        assert_eq!(reader_refusal(&xml).rule, "R6", "reader {key}={value}");
    }
    let script = vec![vec![body("a", "sphere")]];
    let mut zero_k = Scripted::new(script.clone(), 1.0, 1.0);
    assert_eq!(bake(&mut zero_k, 1, 0).expect_err("k = 0").rule, "R6");
    let mut zero_dt = Scripted::new(script, 0.0, 0.0);
    assert_eq!(bake(&mut zero_dt, 1, 1).expect_err("dt = 0").rule, "R6");
}

/// SB-1 `dt_constant`: enforced only by the baker, which refuses a `dt` that changes
/// after a step as F-5. The reader sees one `dt` header and cannot judge this.
#[test]
fn sb1_dt_that_changes_during_the_bake_refused_as_f5() {
    let script = vec![vec![body("a", "sphere")], vec![body("a", "sphere")]];
    let mut sim = Scripted::new(script, 1.0, 1.5);
    assert_eq!(bake(&mut sim, 2, 1).expect_err("adaptive dt").rule, "F-5");
}

/// SB-2 `id_reuse` and `kind_changes`: the baker refuses an entity whose kind changes,
/// or whose id reappears after a gap, as SB-2 (the only SB code the crate emits).
#[test]
fn sb2_kind_change_and_id_gap_refused_as_sb2() {
    let kind = vec![vec![body("a", "sphere")], vec![body("a", "box")]];
    let mut kind_change = Scripted::new(kind, 1.0, 1.0);
    assert_eq!(bake(&mut kind_change, 2, 1).expect_err("kind").rule, "SB-2");

    let gap = vec![vec![body("a", "sphere")], vec![], vec![body("a", "sphere")]];
    let mut id_gap = Scripted::new(gap, 1.0, 1.0);
    assert_eq!(bake(&mut id_gap, 3, 1).expect_err("gap").rule, "SB-2");
}

/// SB-5 partition: `lanes` must be 0 (D52); an entity missing from `lane_overflow`
/// leaves its keys unread (R7); an id listed twice breaks the sum (R12 `entity`).
#[test]
fn sb5_partition_mutants_refused() {
    let lanes = with_md_value(PERSP_XML, "org.paiml.sim.lanes", "1");
    assert_eq!(reader_refusal(&lanes).rule, "D52");

    let missing = with_md_value(
        PERSP_XML,
        "org.paiml.sim.lane_overflow",
        "e0_sphere,e2_cyl,e3_plane,e5_label,e4_poly",
    );
    assert_eq!(reader_refusal(&missing).rule, "R7");

    let dup = with_md_value(
        PERSP_XML,
        "org.paiml.sim.lane_overflow",
        "e0_sphere,e0_sphere,e3_plane,e5_label,e4_poly,e1_box",
    );
    let r = reader_refusal(&dup);
    assert_eq!((r.rule, r.detail.as_str()), ("R12", "entity"));
}

/// SB-5 facts: `verify_s3_facts` hard-codes `in_lanes = 0` and `in_overflow = entities`,
/// so `sb5_ok` is true for every accepted file. It measures nothing beyond the reader.
#[test]
fn sb5_facts_are_accepted_on_the_clean_fixture() {
    let facts = verify_s3_facts(PERSP_XML, PERSP_XML.len()).expect("clean");
    assert!(facts.sb5_ok());
    assert_eq!(facts.entities, 6);
}

/// SB-6 `file_bytes <= cap_bytes`: one byte over the cap is refused as R11, and the
/// file at exactly the cap is accepted.
#[test]
fn sb6_file_over_cap_refused_as_r11() {
    let len = PERSP_XML.len();
    let over = parse_sim_fcpxml_with_max_bytes(PERSP_XML, len - 1).expect_err("one byte over");
    assert_eq!(over.rule, "R11");
    assert_eq!(
        verify_s3_facts(PERSP_XML, len - 1)
            .expect_err("facts over cap")
            .rule,
        "R11"
    );

    let facts = verify_s3_facts(PERSP_XML, len).expect("at the cap");
    assert!(facts.sb6_ok());
    assert_eq!(facts.file_bytes, len);
}

/// SB-7 `unknown_vocab`: a key outside the closed vocabulary is refused as R7, whether
/// it sits in the sim header, an entity, or the base header.
#[test]
fn sb7_key_outside_the_vocabulary_refused_as_r7() {
    let inserted = [
        "<md key=\"org.paiml.sim.rogue_key\" value=\"1\"/>",
        "<md key=\"org.paiml.sim.e.e1_box.pos.w\" value=\"1\"/>",
        "<md key=\"org.paiml.project.bogus\" value=\"1\"/>",
    ];
    for md in inserted {
        let xml = PERSP_XML.replacen("</metadata>", &format!("{md}</metadata>"), 1);
        assert_ne!(xml, PERSP_XML, "the edit must change the file");
        assert_eq!(reader_refusal(&xml).rule, "R7", "{md}");
    }
}

/// SB-11 `sha_header` = `sha_recomputed`: a wrong header sha on a numeric channel, a
/// polyline, label text or string state is refused as R12 `sha`; so is a payload that
/// changes under an unchanged header sha.
#[test]
fn sb11_array_sha_mismatch_refused_as_r12_sha() {
    let zeros = "0".repeat(64);
    for key in [
        "org.paiml.sim.e.e0_sphere.pos.x.sha256",
        "org.paiml.sim.e.e4_poly.pts.sha256",
        "org.paiml.sim.e.e5_label.text.sha256",
        "org.paiml.sim.e.e0_sphere.state.inv_tag.sha256",
    ] {
        let xml = with_md_value(PERSP_XML, key, &zeros);
        let r = reader_refusal(&xml);
        assert_eq!((r.rule, r.detail.as_str()), ("R12", "sha"), "{key}");
    }
}

/// SB-12 `profile_version`: a version the reader does not read is refused as R13.
/// The shape allows `"1"` as well, but the reader accepts only `"1-draft"`, so `"1"`
/// is not tested as accepted here.
#[test]
fn sb12_profile_version_refused_as_r13() {
    let xml = with_md_value(PERSP_XML, "org.paiml.project.profile_version", "2-draft");
    assert_eq!(reader_refusal(&xml).rule, "R13");
}

/// SB-13 provenance (`sim_sha`, `params_sha256`, `seed`): a malformed value is refused
/// as R12 `hdr`, and a missing one as R12 (missing key).
#[test]
fn sb13_provenance_mutants_refused_as_r12() {
    let bad_values = [
        with_md_value(PERSP_XML, "org.paiml.sim.sim_sha", "not-a-sha"),
        with_md_value(PERSP_XML, "org.paiml.sim.params_sha256", "not-a-sha"),
        with_md_value(PERSP_XML, "org.paiml.sim.seed", "bad-seed"),
    ];
    for xml in &bad_values {
        let r = reader_refusal(xml);
        assert_eq!((r.rule, r.detail.as_str()), ("R12", "hdr"));
    }
    for key in [
        "org.paiml.sim.sim_sha",
        "org.paiml.sim.params_sha256",
        "org.paiml.sim.seed",
    ] {
        assert_eq!(
            reader_refusal(&without_md(PERSP_XML, key)).rule,
            "R12",
            "{key}"
        );
    }
}
