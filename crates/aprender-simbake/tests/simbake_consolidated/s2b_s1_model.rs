//! SIMBAKE S2b-1 tests: multi-entity model, StateTrack, pts, text, writer, OPSD1 digest, S1 compat.
use aprender_simbake::blob::sha256_hex;
use aprender_simbake::model::{BaseProject, Captions, ProjectKind, Rational};
use aprender_simbake::sim::{write, SimEntity, SimProject, StateTrack};
use aprender_simbake::{bake_digest, parse_sim_fcpxml};
use std::collections::BTreeMap;

fn base_p(id: &str, frames: u64) -> BaseProject {
    BaseProject {
        kind: ProjectKind::Sim,
        id: id.into(),
        fps: Rational { num: 60, den: 1 },
        frames,
        assets: vec![],
        lanes: vec![],
        markers: vec![],
        captions: Captions::None,
    }
}

fn const_ch(len: usize, val: f64) -> Vec<Vec<f64>> {
    let mut ch = vec![vec![0.0; len]; 17];
    ch[6..14].iter_mut().for_each(|c| c.fill(1.0));
    ch[0].fill(val);
    ch
}

fn s2b_project(proj: &str, lens: f64) -> SimProject {
    let s = "a".repeat(64);
    let meta: BTreeMap<String, String> = [
        ("sim.crate", "aprender-simulate"),
        ("sim_sha", s.as_str()),
        ("sim.model", "s2b1-synthetic"),
        ("seed", "7"),
        ("params_sha256", s.as_str()),
        ("dt", "1"),
        ("k", "1"),
        ("time_scale", "60"),
        ("units", "m"),
        ("handedness", "right"),
        ("up", "+y"),
        ("camera.projection", proj),
        ("shading", "{\"model\":\"lambert-1\"}"),
        ("aprender_simbake_version", "0.76.1"),
        ("scene_ir_version", "0.76.1"),
        ("bake_host", "x86_64-linux"),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v.into()))
    .collect();
    let _ = meta.get("dt");
    let mut cam = vec![vec![0.0; 12]; 10];
    cam[2].fill(5.0);
    cam[6].fill(1.0);
    cam[7].fill(lens);
    cam[8].fill(0.25);
    cam[9].fill(100.0);

    let mut sph = const_ch(12, 0.0);
    sph[0] = (0..12).map(|i| f64::from(i) * 0.25).collect();
    let mut st = BTreeMap::new();
    st.insert("inv_lhs".into(), StateTrack::Numeric(vec![1.0; 12]));
    st.insert("inv_rhs".into(), StateTrack::Numeric(vec![1.0; 12]));
    st.insert("inv_tag".into(), StateTrack::Text(vec!["ok".into(); 12]));

    let pts = (0..10)
        .map(|i| vec![[f64::from(i) * 0.1, 0.0, 0.0], [1.0, 0.5, 0.0]])
        .collect();
    let text = (0..12)
        .map(|i| if i < 6 { "phase-a" } else { "phase-b" }.into())
        .collect();

    SimProject {
        base: base_p(&format!("s2b1-{proj}"), 12),
        lanes: 0,
        meta,
        camera: cam,
        entities: vec![
            SimEntity {
                id: "e0_sphere".into(),
                kind: "sphere".into(),
                look: "sphere".into(),
                shading: "lambert-1".into(),
                spawn: 0,
                despawn: 12,
                channels: sph,
                pts: None,
                text: None,
                state: st,
            },
            SimEntity {
                id: "e1_box".into(),
                kind: "box".into(),
                look: "box".into(),
                shading: "lambert-1".into(),
                spawn: 2,
                despawn: 10,
                channels: const_ch(8, 1.5),
                pts: None,
                text: None,
                state: BTreeMap::new(),
            },
            SimEntity {
                id: "e4_poly".into(),
                kind: "polyline".into(),
                look: "polyline".into(),
                shading: "unlit".into(),
                spawn: 1,
                despawn: 11,
                channels: const_ch(10, 0.0),
                pts: Some(pts),
                text: None,
                state: BTreeMap::new(),
            },
            SimEntity {
                id: "e5_label".into(),
                kind: "label".into(),
                look: "label".into(),
                shading: "unlit".into(),
                spawn: 0,
                despawn: 12,
                channels: const_ch(12, 0.0),
                pts: None,
                text: Some(text),
                state: BTreeMap::new(),
            },
        ],
    }
}

#[test]
fn s2b1_write_encodes_const_b64_pts_text_state_and_sorted_overflow() {
    let p = s2b_project("perspective", 45.0);
    let xml = write(&p).expect("write");
    assert!(xml.contains("const-f64:"));
    assert!(xml.contains("b64le-f64:"));
    assert!(
        xml.contains("org.paiml.sim.lane_overflow\" value=\"e0_sphere,e5_label,e4_poly,e1_box\"")
    );
    assert!(xml.contains("org.paiml.sim.e.e4_poly.pts.sha256"));
    assert!(xml.contains("org.paiml.sim.e.e5_label.text"));
    assert!(xml.contains("org.paiml.sim.e.e0_sphere.state.inv_lhs"));
    assert!(xml.contains("org.paiml.sim.e.e0_sphere.state.inv_tag"));

    // Verify refusal guards on invalid state/pts/text/lifetime.
    let mut bad = p.clone();
    bad.entities[2].pts = None;
    assert_eq!(write(&bad).expect_err("poly missing pts").rule, "R7");
    let mut bad_txt = p.clone();
    bad_txt.entities[3].text.as_mut().expect("t").pop();
    assert_eq!(write(&bad_txt).expect_err("short text").rule, "R12");
    let mut bad_sk = p.clone();
    bad_sk.entities[0]
        .state
        .insert("BadKey".into(), StateTrack::Numeric(vec![0.0; 12]));
    assert_eq!(write(&bad_sk).expect_err("bad state key").rule, "R7");
    let mut bad_dup = p;
    let dup = bad_dup.entities[0].clone();
    bad_dup.entities.push(dup);
    assert_eq!(write(&bad_dup).expect_err("dup id").rule, "R12");
}

#[test]
fn s2b1_opsd1_tracks_all_channels_pts_text_state_and_projection() {
    let persp = s2b_project("perspective", 45.0);
    let ortho = s2b_project("orthographic", 12.0);
    let d_p = bake_digest(&persp).expect("persp");
    let d_o = bake_digest(&ortho).expect("ortho");
    assert_eq!(d_p.len(), 64);
    assert_ne!(d_p, d_o);

    // Mutating each S2b element changes OPSD1.
    let mut m_pos = persp.clone();
    m_pos.entities[0].channels[0][5] += 1.0;
    assert_ne!(bake_digest(&m_pos).expect("d"), d_p);

    let mut m_pts = persp.clone();
    m_pts.entities[2].pts.as_mut().expect("p")[0][0][0] += 0.5;
    assert_ne!(bake_digest(&m_pts).expect("d"), d_p);

    let mut m_txt = persp.clone();
    m_txt.entities[3].text.as_mut().expect("t")[6] = "phase-c".into();
    assert_ne!(bake_digest(&m_txt).expect("d"), d_p);

    let mut m_st = persp.clone();
    m_st.entities[0]
        .state
        .insert("inv_rhs".into(), StateTrack::Numeric(vec![2.0; 12]));
    assert_ne!(bake_digest(&m_st).expect("d"), d_p);

    // Entity list order must NOT change OPSD1 (digest sorts by id bytes).
    let mut reordered = persp.clone();
    reordered.entities.reverse();
    assert_eq!(bake_digest(&reordered).expect("d"), d_p);
}

#[test]
fn s2b1_parse_sim_fcpxml_s1_compat_multi_entity_const_f64() {
    let mut p = s2b_project("perspective", 45.0);
    // Keep only const-f64 entities without pts/text/state for S1 reader compat slice.
    p.entities[0].channels[0].fill(0.0);
    p.entities[0].state.clear();
    p.entities.truncate(2);
    let xml = write(&p).expect("write");
    let parsed = parse_sim_fcpxml(&xml).expect("parse s1 compat");
    assert_eq!(parsed, p);
    assert_eq!(sha256_hex(xml.as_bytes()).len(), 64);
}

#[test]
fn s2b1_parse_sim_fcpxml_refuses_despawn_exceeding_frames_without_oom() {
    let mut p = s2b_project("perspective", 45.0);
    p.entities[0].channels[0].fill(0.0);
    p.entities[0].state.clear();
    p.entities.truncate(1);
    let xml = write(&p).expect("write");

    let bad_despawn = xml.replace(
        "org.paiml.sim.e.e0_sphere.despawn\" value=\"12\"",
        "org.paiml.sim.e.e0_sphere.despawn\" value=\"4294967295\"",
    );
    assert_ne!(bad_despawn, xml);
    assert_eq!(
        parse_sim_fcpxml(&bad_despawn)
            .expect_err("despawn > frames must fail without OOM")
            .rule,
        "R12"
    );

    let huge_frames = xml
        .replace(
            "org.paiml.project.frames\" value=\"12\"",
            "org.paiml.project.frames\" value=\"4294967295\"",
        )
        .replace("duration=\"12/60s\"", "duration=\"4294967295/60s\"");
    assert_ne!(huge_frames, xml);
    assert_eq!(
        parse_sim_fcpxml(&huge_frames)
            .expect_err("unbounded frames must fail without OOM")
            .rule,
        "R12"
    );
}
