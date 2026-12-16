use aprender_simbake::{bake_digest, parse_sim_fcpxml, SimProject};

const FIX: &str = include_str!("../fixtures/sim-skeleton/project.fcpxml");
const EXPECTED: &str = include_str!("../fixtures/sim-skeleton/expected-bake-digest.txt");

#[test]
fn opsd1_matches_independent_known_answer() {
    let p = parse_sim_fcpxml(FIX).expect("valid fixture");
    assert_eq!(p.bake_digest().expect("digest"), EXPECTED.trim());
    assert_eq!(bake_digest(&p).expect("fn digest"), EXPECTED.trim());
}

#[test]
fn opsd1_excludes_provenance_keys() {
    let mut p = parse_sim_fcpxml(FIX).expect("valid fixture");
    let sha = "b".repeat(64);
    for (k, v) in [
        ("sim.crate", "other-crate"),
        ("sim_sha", sha.as_str()),
        ("sim.model", "other-model"),
        ("seed", "999"),
        ("params_sha256", sha.as_str()),
        ("tape_sha256", sha.as_str()),
        ("aprender_simbake_version", "9.9.9"),
        ("scene_ir_version", "9.9.9"),
        ("bake_host", "aarch64-macos"),
    ] {
        p.meta.insert(k.into(), v.into());
    }
    assert_eq!(
        p.bake_digest().expect("provenance ignored"),
        EXPECTED.trim()
    );
}

#[test]
fn opsd1_tracks_semantic_header_camera_entity_and_refuses_invalid() {
    for edit in [
        (|q: &mut SimProject| {
            q.meta.insert("dt".into(), "2".into());
        }) as fn(&mut SimProject),
        |q| {
            q.meta.insert("k".into(), "2".into());
        },
        |q| {
            q.meta
                .insert("camera.projection".into(), "orthographic".into());
        },
        |q| {
            q.meta.insert("shading".into(), "unlit".into());
        },
        |q| q.camera[2].fill(6.0),
        |q| q.entities[0].channels[0].fill(1.0),
        |q| {
            q.base.frames = 30;
            q.entities[0].despawn = 30;
            q.camera.iter_mut().for_each(|c| c.truncate(30));
            q.entities[0]
                .channels
                .iter_mut()
                .for_each(|c| c.truncate(30));
        },
    ] {
        let mut q = parse_sim_fcpxml(FIX).expect("valid");
        edit(&mut q);
        assert_ne!(q.bake_digest().expect("semantic change"), EXPECTED.trim());
    }
    let mut bad = parse_sim_fcpxml(FIX).expect("valid");
    bad.camera[0][0] = f64::NAN;
    assert_eq!(bad.bake_digest().expect_err("nan").rule, "R-write");
    let mut bad_ent = parse_sim_fcpxml(FIX).expect("valid");
    bad_ent.entities[0].channels[0][0] = f64::INFINITY;
    assert_eq!(bad_ent.bake_digest().expect_err("inf").rule, "R-write");
    let mut bad_lanes = parse_sim_fcpxml(FIX).expect("valid");
    bad_lanes.lanes = 1;
    assert_eq!(bad_lanes.bake_digest().expect_err("lanes").rule, "D52");
    let mut bad_frames = parse_sim_fcpxml(FIX).expect("valid");
    bad_frames.base.frames = u64::from(u32::MAX) + 1;
    assert_eq!(bad_frames.bake_digest().expect_err("frames").rule, "R12");
}
