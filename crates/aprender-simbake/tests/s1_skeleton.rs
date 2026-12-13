use aprender_simbake::blob::sha256_hex;
use aprender_simbake::{
    parse_sim_fcpxml, sim::write, BaseProject, Captions, ProjectKind, Rational, SimEntity,
    SimProject,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use std::collections::BTreeMap;

const FIX: &str = include_str!("fixtures/sim-skeleton/project.fcpxml");
const HDR: &str = "sim.crate sim_sha sim.model seed params_sha256 dt k time_scale units handedness up camera.projection shading aprender_simbake_version scene_ir_version bake_host";

fn sample_sim() -> SimProject {
    let (s, mut ch) = ("a".repeat(64), vec![vec![0.0; 60]; 17]);
    ch[6..14].iter_mut().for_each(|c| c.fill(1.0));
    let vs = format!("aprender-simulate|{s}|static-sphere|1|{s}|1|1|60|m|right|+y|perspective|{{\"model\":\"lambert-1\",\"light_dir\":[0,1,0],\"light_rgb\":[1,1,1],\"ambient_rgb\":[0.2,0.2,0.2],\"shadows\":false}}|0.76.1|0.76.1|x86_64-linux");
    let b = BaseProject {
        kind: ProjectKind::Sim,
        id: "sim-skeleton".into(),
        fps: Rational { num: 60, den: 1 },
        frames: 60,
        assets: vec![],
        lanes: vec![],
        markers: vec![],
        captions: Captions::None,
    };
    let meta = HDR
        .split(' ')
        .zip(vs.split('|'))
        .map(|(k, v)| (k.into(), v.into()))
        .collect();
    SimProject {
        base: b,
        lanes: 0,
        meta,
        camera: vec![
            vec![0.0; 60],
            vec![0.0; 60],
            vec![5.0; 60],
            vec![0.0; 60],
            vec![0.0; 60],
            vec![0.0; 60],
            vec![1.0; 60],
            vec![45.0; 60],
            vec![0.25; 60],
            vec![100.0; 60],
        ],
        entities: vec![SimEntity {
            id: "body".into(),
            kind: "sphere".into(),
            look: "sphere".into(),
            shading: "lambert-1".into(),
            spawn: 0,
            despawn: 60,
            channels: ch,
            pts: None,
            text: None,
            state: BTreeMap::new(),
        }],
    }
}

#[test]
fn writer_fixture_and_refusals() {
    let mut p = sample_sim();
    let xml = write(&p).expect("ok");
    assert_eq!(xml, FIX);
    assert!(xml.find("<spine>").expect("sp") < xml.find("<metadata>").expect("md"));
    p.camera[0][0] = f64::NAN;
    assert_eq!(write(&p).expect_err("nan").rule, "R-write");
    p.meta.insert("bogus".into(), "1".into());
    assert_eq!(write(&p).expect_err("r7").rule, "R7");
    p.lanes = 1;
    assert_eq!(write(&p).expect_err("d52").rule, "D52");
}

#[test]
fn reader_round_trip_f8a_and_refusals() {
    let parsed = parse_sim_fcpxml(FIX).expect("parse fixture");
    assert_eq!(parsed, sample_sim());
    assert_eq!(write(&parsed).expect("rewrite"), FIX);
    let mut pt = sample_sim();
    pt.meta.insert("tape_sha256".into(), "b".repeat(64));
    let xt = write(&pt).expect("write tape");
    assert_eq!(parse_sim_fcpxml(&xt).expect("read tape"), pt);
    let z0_sha = "af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc";
    let rep = |bytes: &[u8]| {
        let v = format!("const-f64:{}", B64.encode(bytes));
        FIX.replacen("const-f64:AAAAAAAAAAA=", &v, 1)
            .replacen(z0_sha, &sha256_hex(bytes), 1)
    };
    let err = |x: &str| parse_sim_fcpxml(x).expect_err(x).rule;
    for (a, b, rule) in [
        ("lanes\" value=\"0", "lanes\" value=\"1", "D52"),
        ("lanes\" value=\"0", "lanes\" value=\"x", "R12"),
        ("</spine>", "<clip/></spine>", "D52"),
        ("</spine>", "<gap/></spine>", "D52"),
        ("</spine>", "<keyframe time=\"0s\"/></spine>", "D52"),
        ("</metadata>", "<keyframe time=\"0s\"/></metadata>", "D52"),
        ("<gap ", "<gap><keyframe time=\"0s\"/></gap><bad ", "D52"),
        ("<gap ", "<gap><clip/></gap><bad ", "D52"),
        ("</spine>", "<md key=\"k\" value=\"1\"/></spine>", "R12"),
        ("0s\" duration=\"60/60s", "0s\" duration=\"30/60s", "F-8a"),
        ("r1\" duration=\"60/60s", "r1\" duration=\"30/60s", "F-8a"),
        ("<gap", "<notgap", "R12"),
        ("spawn\" value=\"0", "spawn\" value=\"x", "R12"),
        ("despawn\" value=\"60", "despawn\" value=\"x", "R12"),
        ("const-f64:", "b64le-f64:", "R12"),
        ("a7ca1349", "00000000", "R12"),
        ("\"body\"", "\"\"", "R12"),
        ("\"body\"", "\"body,body\"", "R12"),
        (
            "</metadata>",
            "<md key=\"org.paiml.sim.z\" value=\"1\"/></metadata>",
            "R7",
        ),
        ("sequence", "badseq", "R12"),
        ("spine", "bad", "R12"),
    ] {
        assert_eq!(err(&FIX.replace(a, b)), rule);
    }
    for (xml, rule) in [
        (rep(&[0_u8; 4]), "R12"),
        (rep(&f64::NAN.to_le_bytes()), "R-write"),
        ("<fcpxml".into(), "R12"),
    ] {
        assert_eq!(err(&xml), rule);
    }
}
