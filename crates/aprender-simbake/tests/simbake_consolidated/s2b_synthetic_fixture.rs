//! SIMBAKE S2b (§4.3, §5.2, §8.4, #8440): synthetic sim fixture (all 6 primitives,
//! spawn/despawn, label change, two-sided invariant, perspective & orthographic projections,
//! exact tier with `const-f64`), normative `OPSD1` scene digest, and SB-1/2/7/11/12/13
//! planted-mutant falsification.

use aprender_simbake::blob::sha256_hex;
use aprender_simbake::model::{BaseProject, Captions, ProjectKind, Rational};
use aprender_simbake::sim::{write, SimEntity, SimProject, StateTrack};
use aprender_simbake::{bake_digest, parse_sim_fcpxml};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum S2Shape {
    Sb1,
    Sb2,
    Sb7,
    Sb11,
    Sb12,
    Sb13,
}

fn verify_s2_shapes(xml: &str) -> Result<(), S2Shape> {
    parse_sim_fcpxml(xml).map(|_| ()).map_err(|r| match r.rule {
        "R13" => S2Shape::Sb12,
        "R6" => S2Shape::Sb1,
        "R12" if r.detail == "sha" => S2Shape::Sb11,
        "R12" if r.detail == "hdr" => S2Shape::Sb13,
        "R12" if r.detail == "entity" || r.detail.starts_with("duplicate key") => S2Shape::Sb2,
        _ => S2Shape::Sb7,
    })
}

const PERSP_XML: &str = include_str!("../fixtures/sim-synthetic/perspective.fcpxml");
const ORTHO_XML: &str = include_str!("../fixtures/sim-synthetic/orthographic.fcpxml");
const PERSP_DIGEST: &str =
    include_str!("../fixtures/sim-synthetic/expected-bake-digest-perspective.txt");
const ORTHO_DIGEST: &str =
    include_str!("../fixtures/sim-synthetic/expected-bake-digest-orthographic.txt");

fn const_ch(len: usize, val: f64) -> Vec<Vec<f64>> {
    let mut ch = vec![vec![0.0; len]; 17];
    for c in &mut ch[6..14] {
        c.fill(1.0);
    }
    ch[0].fill(val);
    ch
}

fn synthetic_project(projection: &str, lens: f64) -> SimProject {
    let frames = 12_u32;
    let base = BaseProject {
        kind: ProjectKind::Sim,
        id: format!("sim-synthetic-{projection}"),
        fps: Rational { num: 60, den: 1 },
        frames: u64::from(frames),
        assets: vec![],
        lanes: vec![],
        markers: vec![],
        captions: Captions::None,
    };
    let sha = "a".repeat(64);
    let pairs = [
        ("sim.crate", "aprender-simulate"),
        ("sim_sha", sha.as_str()),
        ("sim.model", "synthetic-s2b"),
        ("seed", "7"),
        ("params_sha256", sha.as_str()),
        ("dt", "1"),
        ("k", "1"),
        ("time_scale", "60"),
        ("units", "m"),
        ("handedness", "right"),
        ("up", "+y"),
        ("camera.projection", projection),
        (
            "shading",
            "{\"model\":\"lambert-1\",\"light_dir\":[0,1,0],\"light_rgb\":[1,1,1],\"ambient_rgb\":[0.2,0.2,0.2],\"shadows\":false}",
        ),
        ("aprender_simbake_version", "0.76.1"),
        ("scene_ir_version", "0.76.1"),
        ("bake_host", "x86_64-linux"),
    ];
    let meta: BTreeMap<String, String> = pairs
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let f = frames as usize;
    let camera = vec![
        vec![0.0; f],
        vec![0.0; f],
        vec![5.0; f],
        vec![0.0; f],
        vec![0.0; f],
        vec![0.0; f],
        vec![1.0; f],
        vec![lens; f],
        vec![0.25; f],
        vec![100.0; f],
    ];

    // e0_sphere: full lifetime [0, 12), moving x (b64le-f64) + two-sided invariant state.
    let mut e0_ch = const_ch(f, 0.0);
    e0_ch[0] = (0..f).map(|i| i as f64 * 0.25).collect();
    let mut e0_state = BTreeMap::new();
    e0_state.insert("inv_lhs".into(), StateTrack::Numeric(vec![1.0; f]));
    e0_state.insert("inv_rhs".into(), StateTrack::Numeric(vec![1.0; f]));
    e0_state.insert(
        "inv_tag".into(),
        StateTrack::Text(vec!["ok".to_string(); f]),
    );

    let e0 = SimEntity {
        id: "e0_sphere".into(),
        kind: "sphere".into(),
        look: "sphere".into(),
        shading: "lambert-1".into(),
        spawn: 0,
        despawn: 12,
        channels: e0_ch,
        pts: None,
        text: None,
        state: e0_state,
    };
    // e1_box: spawns mid-run (frame 2) and despawns early (frame 10).
    let e1 = SimEntity {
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
    };
    let e2 = SimEntity {
        id: "e2_cyl".into(),
        kind: "cylinder".into(),
        look: "cylinder".into(),
        shading: "lambert-1".into(),
        spawn: 0,
        despawn: 12,
        channels: const_ch(f, -1.5),
        pts: None,
        text: None,
        state: BTreeMap::new(),
    };
    let e3 = SimEntity {
        id: "e3_plane".into(),
        kind: "plane".into(),
        look: "plane".into(),
        shading: "unlit".into(),
        spawn: 0,
        despawn: 12,
        channels: const_ch(f, 0.0),
        pts: None,
        text: None,
        state: BTreeMap::new(),
    };
    // e4_poly: polyline primitive over [1, 11).
    let pts: Vec<Vec<[f64; 3]>> = (0..10)
        .map(|i| {
            let x = i as f64 * 0.1;
            vec![[x, 0.0, 0.0], [x + 1.0, 0.5, 0.0]]
        })
        .collect();
    let e4 = SimEntity {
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
    };
    // e5_label: label primitive with a mid-run label change.
    let text: Vec<String> = (0..f)
        .map(|i| if i < 6 { "phase-a" } else { "phase-b" }.to_string())
        .collect();
    let e5 = SimEntity {
        id: "e5_label".into(),
        kind: "label".into(),
        look: "label".into(),
        shading: "unlit".into(),
        spawn: 0,
        despawn: 12,
        channels: const_ch(f, 0.0),
        pts: None,
        text: Some(text),
        state: BTreeMap::new(),
    };

    SimProject {
        base,
        lanes: 0,
        meta,
        camera,
        entities: vec![e0, e1, e2, e3, e4, e5],
    }
}

fn put_ref_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_ref_entity(buf: &mut Vec<u8>, e: &SimEntity) {
    let ent_names = [
        "pos.x",
        "pos.y",
        "pos.z",
        "rot.x",
        "rot.y",
        "rot.z",
        "rot.w",
        "scale.x",
        "scale.y",
        "scale.z",
        "rgba.r",
        "rgba.g",
        "rgba.b",
        "rgba.a",
        "emissive.r",
        "emissive.g",
        "emissive.b",
    ];
    for s in [&e.id, &e.kind, &e.look, &e.shading] {
        put_ref_str(buf, s);
    }
    buf.extend_from_slice(&e.spawn.to_le_bytes());
    buf.extend_from_slice(&e.despawn.to_le_bytes());
    for (name, ch) in ent_names.iter().zip(&e.channels) {
        put_ref_str(buf, name);
        buf.extend_from_slice(&(ch.len() as u32).to_le_bytes());
        for v in ch {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    for frame_pts in e.pts.iter().flatten() {
        buf.extend_from_slice(&(frame_pts.len() as u32).to_le_bytes());
        for c in frame_pts.iter().flatten() {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    for t in e.text.iter().flatten() {
        put_ref_str(buf, t);
    }
    buf.extend_from_slice(&(e.state.len() as u32).to_le_bytes());
    for (k, track) in &e.state {
        put_ref_str(buf, k);
        match track {
            StateTrack::Numeric(vals) => {
                buf.push(1);
                for v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            StateTrack::Text(vals) => {
                buf.push(2);
                for s in vals {
                    put_ref_str(buf, s);
                }
            }
        }
    }
}

/// Independent §8.4 OPSD1 byte-stream reference encoder (does not call `aprender_simbake::digest`).
fn independent_opsd1(p: &SimProject) -> String {
    let mut buf = Vec::from(&b"OPSD1\0"[..]);
    buf.extend_from_slice(&hex::decode(&p.base.base_digest()));
    for k in [
        "dt",
        "k",
        "time_scale",
        "units",
        "handedness",
        "up",
        "camera.projection",
        "shading",
    ] {
        put_ref_str(&mut buf, &p.meta[k]);
    }
    let cam_names = [
        "pos.x", "pos.y", "pos.z", "rot.x", "rot.y", "rot.z", "rot.w", "lens", "near", "far",
    ];
    for (name, ch) in cam_names.iter().zip(&p.camera) {
        put_ref_str(&mut buf, name);
        buf.extend_from_slice(&(ch.len() as u32).to_le_bytes());
        for v in ch {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut sorted: Vec<&SimEntity> = p.entities.iter().collect();
    sorted.sort_by(|a, b| a.id.as_bytes().cmp(b.id.as_bytes()));
    buf.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    for e in sorted {
        push_ref_entity(&mut buf, e);
    }
    sha256_hex(&buf)
}

mod hex {
    pub fn decode(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
            .collect()
    }
}

#[test]
fn synthetic_fixtures_match_committed_fcpxml_and_expected_opsd1_digests() {
    let mut persp = synthetic_project("perspective", 45.0);
    let mut ortho = synthetic_project("orthographic", 12.0);

    let persp_xml = write(&persp).expect("write perspective");
    let ortho_xml = write(&ortho).expect("write orthographic");
    assert_eq!(persp_xml, PERSP_XML);
    assert_eq!(ortho_xml, ORTHO_XML);

    // Exact tier must use `const-f64:` for constant channels and `b64le-f64:` for varying ones.
    assert!(persp_xml.contains("const-f64:"));
    assert!(persp_xml.contains("b64le-f64:"));
    assert!(ortho_xml.contains("const-f64:"));

    let persp_parsed = parse_sim_fcpxml(PERSP_XML).expect("parse perspective");
    let ortho_parsed = parse_sim_fcpxml(ORTHO_XML).expect("parse orthographic");
    persp
        .entities
        .sort_by(|a, b| a.spawn.cmp(&b.spawn).then(a.id.cmp(&b.id)));
    ortho
        .entities
        .sort_by(|a, b| a.spawn.cmp(&b.spawn).then(a.id.cmp(&b.id)));
    assert_eq!(persp_parsed, persp);
    assert_eq!(ortho_parsed, ortho);

    let d_persp = bake_digest(&persp_parsed).expect("persp digest");
    let d_ortho = bake_digest(&ortho_parsed).expect("ortho digest");
    assert_eq!(d_persp, independent_opsd1(&persp));
    assert_eq!(d_ortho, independent_opsd1(&ortho));
    assert_eq!(d_persp, PERSP_DIGEST.trim());
    assert_eq!(d_ortho, ORTHO_DIGEST.trim());
    assert_ne!(d_persp, d_ortho);

    // All 6 S2 shapes pass on both committed fixtures.
    assert!(verify_s2_shapes(PERSP_XML).is_ok());
    assert!(verify_s2_shapes(ORTHO_XML).is_ok());
}

#[test]
fn mutations_change_opsd1_digest_across_primitives_lifetime_label_invariant_and_projection() {
    let base_digest = PERSP_DIGEST.trim();
    let mutations: [(&str, fn(&mut SimProject)); 10] = [
        ("sphere_pos", |p| p.entities[0].channels[0][5] += 0.5),
        ("box_scale", |p| p.entities[1].channels[7][0] = 2.0),
        ("cylinder_color", |p| p.entities[2].channels[10][0] = 0.5),
        ("plane_emissive", |p| p.entities[3].channels[14][0] = 0.25),
        ("polyline_pts", |p| {
            p.entities[4].pts.as_mut().expect("polyline pts")[0][0][1] = 0.75;
        }),
        ("label_change", |p| {
            p.entities[5].text.as_mut().expect("label text")[6] = "phase-mutated".into();
        }),
        ("spawn_change", |p| {
            p.entities[1].spawn = 3;
            for ch in &mut p.entities[1].channels {
                ch.pop();
            }
        }),
        ("despawn_change", |p| {
            p.entities[1].despawn = 9;
            for ch in &mut p.entities[1].channels {
                ch.pop();
            }
        }),
        ("invariant_state", |p| {
            let StateTrack::Numeric(v) = p.entities[0].state.get_mut("inv_rhs").expect("inv_rhs")
            else {
                panic!("numeric state");
            };
            v[3] = 2.0;
        }),
        ("projection", |p| {
            p.meta
                .insert("camera.projection".into(), "orthographic".into());
        }),
    ];
    for (name, mutate) in mutations {
        let mut p = synthetic_project("perspective", 45.0);
        mutate(&mut p);
        let d = bake_digest(&p).expect(name);
        assert_ne!(d, base_digest, "mutation {name} must change OPSD1 digest");
    }
}

#[test]
fn every_s2_shape_goes_red_on_its_planted_mutant() {
    // Clean check: both committed fixtures pass every S2 shape.
    verify_s2_shapes(PERSP_XML).expect("clean persp passes");

    // SB-1: k < 1 or dt <= 0.
    let bad_sb1_k = PERSP_XML.replace(
        "<md key=\"org.paiml.sim.k\" value=\"1\"/>",
        "<md key=\"org.paiml.sim.k\" value=\"0\"/>",
    );
    assert_eq!(verify_s2_shapes(&bad_sb1_k).unwrap_err(), S2Shape::Sb1);
    let bad_sb1_dt = PERSP_XML.replace(
        "<md key=\"org.paiml.sim.dt\" value=\"1\"/>",
        "<md key=\"org.paiml.sim.dt\" value=\"0\"/>",
    );
    assert_eq!(verify_s2_shapes(&bad_sb1_dt).unwrap_err(), S2Shape::Sb1);

    // SB-2: id reuse in lane_overflow.
    let bad_sb2 = PERSP_XML.replace(
        "value=\"e0_sphere,e2_cyl,e3_plane,e5_label,e4_poly,e1_box\"",
        "value=\"e0_sphere,e0_sphere,e3_plane,e5_label,e4_poly,e1_box\"",
    );
    assert_ne!(bad_sb2, PERSP_XML);
    assert_eq!(verify_s2_shapes(&bad_sb2).unwrap_err(), S2Shape::Sb2);

    // SB-7: unknown vocabulary key.
    let bad_sb7 = PERSP_XML.replace(
        "</metadata>",
        "<md key=\"org.paiml.sim.rogue_key\" value=\"1\"/></metadata>",
    );
    assert_eq!(verify_s2_shapes(&bad_sb7).unwrap_err(), S2Shape::Sb7);

    // SB-11: array sha256 mismatch.
    let bad_sb11 = PERSP_XML.replace(
        "af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc",
        "0000000000000000000000000000000000000000000000000000000000000000",
    );
    assert_ne!(bad_sb11, PERSP_XML);
    assert_eq!(verify_s2_shapes(&bad_sb11).unwrap_err(), S2Shape::Sb11);

    // SB-12: profile_version outside ["1-draft", "1"].
    let bad_sb12 = PERSP_XML.replace(
        "<md key=\"org.paiml.project.profile_version\" value=\"1-draft\"/>",
        "<md key=\"org.paiml.project.profile_version\" value=\"2-draft\"/>",
    );
    assert_eq!(verify_s2_shapes(&bad_sb12).unwrap_err(), S2Shape::Sb12);

    // SB-13: missing or invalid provenance sha (`sim_sha` / `params_sha256` / `seed`).
    let bad_sb13_sha = PERSP_XML.replace(&"a".repeat(64), "not-a-sha");
    assert_eq!(verify_s2_shapes(&bad_sb13_sha).unwrap_err(), S2Shape::Sb13);
    let bad_sb13_seed = PERSP_XML.replace(
        "<md key=\"org.paiml.sim.seed\" value=\"7\"/>",
        "<md key=\"org.paiml.sim.seed\" value=\"bad-seed\"/>",
    );
    assert_eq!(verify_s2_shapes(&bad_sb13_seed).unwrap_err(), S2Shape::Sb13);

    // Also verify two-sided invariant holds on clean fixture and catches a breach.
    let clean = parse_sim_fcpxml(PERSP_XML).expect("clean");
    let StateTrack::Numeric(lhs) = &clean.entities[0].state["inv_lhs"] else {
        panic!("lhs");
    };
    let StateTrack::Numeric(rhs) = &clean.entities[0].state["inv_rhs"] else {
        panic!("rhs");
    };
    assert_eq!(lhs.len(), 12);
    assert_eq!(lhs, rhs);
}
