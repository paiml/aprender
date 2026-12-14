//! SIMBAKE S4a (§2.2, §4.5, F-5, SB-1, SB-2): `Bakeable` trait and deterministic baker tests.

use aprender_simbake::bake::{bake_sim, Bakeable, Body, MAX_BAKE_FRAMES};
use aprender_simbake::fcpxml;
use aprender_simbake::model::{BaseProject, Captions, ProjectKind, Rational, Refusal};
use aprender_simbake::sim::{verify_s3_facts, write, SimEntity, SimProject, DEFAULT_MAX_BYTES};
use aprender_simbake::{bake_digest, parse_sim_fcpxml};
use std::collections::BTreeMap;

struct StepSim {
    step_idx: u64,
    dt_seq: Vec<f64>,
    drop_on_frame: Option<u64>,
    flip_kind_on_frame: Option<u64>,
    fail_on_step: Option<u64>,
}

impl StepSim {
    fn fixed(dt: f64) -> Self {
        Self {
            step_idx: 0,
            dt_seq: vec![dt],
            drop_on_frame: None,
            flip_kind_on_frame: None,
            fail_on_step: None,
        }
    }
}

impl Bakeable for StepSim {
    fn dt(&self) -> f64 {
        let idx = usize::try_from(self.step_idx).unwrap_or(0);
        *self.dt_seq.get(idx).unwrap_or(&self.dt_seq[0])
    }

    fn step(&mut self) -> Result<(), String> {
        if self.fail_on_step == Some(self.step_idx) {
            return Err(format!("injected failure at step {}", self.step_idx));
        }
        self.step_idx += 1;
        Ok(())
    }

    fn snapshot(&self) -> ([f64; 3], [f64; 4], Vec<Body>) {
        if self.drop_on_frame == Some(self.step_idx) {
            return ([0.0, 0.0, 5.0], [0.0, 0.0, 0.0, 1.0], vec![]);
        }
        let kind = if self.flip_kind_on_frame == Some(self.step_idx) {
            "box"
        } else {
            "sphere"
        };
        (
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 0.0, 1.0],
            vec![(
                "orbiter".into(),
                kind,
                [self.step_idx as f64 * 0.1 + 0.123456789, -0.987654321, 0.0],
                1.0,
                [0.2, 0.6, 1.0, 1.0],
            )],
        )
    }

    fn identity(&self) -> [String; 6] {
        let sha = "a".repeat(64);
        ["aprender-simbake-test", &sha, "step-sim", "7", &sha, "m"].map(str::to_string)
    }
}

#[test]
fn bake_sim_is_byte_identical_and_round_trips() {
    let mut sim_a = StepSim::fixed(1.0);
    let mut sim_b = StepSim::fixed(1.0);
    let fps = Rational { num: 24, den: 1 };
    let proj = ("perspective", 45.0);

    let (_, xml_a, dig_a) = bake_sim(&mut sim_a, "step-sim-bake", fps, 6, 2, proj).expect("bake a");
    let (_, xml_b, dig_b) = bake_sim(&mut sim_b, "step-sim-bake", fps, 6, 2, proj).expect("bake b");

    assert_eq!(xml_a, xml_b);
    assert_eq!(dig_a, dig_b);
    assert_eq!(dig_a.len(), 64);

    let parsed = parse_sim_fcpxml(&xml_a).expect("round-trip");
    assert_eq!(bake_digest(&parsed).expect("digest"), dig_a);
    let facts = verify_s3_facts(&xml_a, DEFAULT_MAX_BYTES).expect("s3 facts");
    assert!(facts.sb5_ok());
    assert!(facts.sb6_ok());

    let bad = xml_a.replace(
        "value=\"lambert-1\"",
        "value=\"const-f64:/home/example/.ssh/id_rsa\"",
    );
    assert_eq!(
        parse_sim_fcpxml(&bad).expect_err("path refused").rule,
        "F-16"
    );

    for bad_val in [
        "const-f64:/etc/passwd",
        "const-f64:/etc/passwdA",
        "const-f64:/usr/bin/env",
        "b64le-f64:/etc/passwd",
        "b64le-f64:/etc/passwdA",
    ] {
        let injected = xml_a.replace("value=\"lambert-1\"", &format!("value=\"{bad_val}\""));
        assert_ne!(injected, xml_a);
        assert_eq!(
            parse_sim_fcpxml(&injected)
                .expect_err("no-dot rooted path refused")
                .rule,
            "F-16",
            "expected F-16 for {bad_val}"
        );
    }
}

#[test]
fn bake_sim_refuses_adaptive_dt_non_positive_dt_zero_k_and_sb2_breaches() {
    let fps = Rational { num: 24, den: 1 };
    let proj = ("perspective", 45.0);

    let mut adaptive = StepSim {
        step_idx: 0,
        dt_seq: vec![1.0, 1.0, 0.5, 1.0],
        drop_on_frame: None,
        flip_kind_on_frame: None,
        fail_on_step: None,
    };
    let err: Refusal =
        bake_sim(&mut adaptive, "step-sim-bake", fps, 5, 1, proj).expect_err("adaptive dt refused");
    assert_eq!(err.rule, "F-5");

    for bad_dt in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut s = StepSim::fixed(bad_dt);
        assert_eq!(
            bake_sim(&mut s, "step-sim-bake", fps, 4, 1, proj)
                .expect_err("bad dt")
                .rule,
            "R6"
        );
    }

    let mut s = StepSim::fixed(1.0);
    assert_eq!(
        bake_sim(&mut s, "step-sim-bake", fps, 4, 0, proj)
            .expect_err("k=0")
            .rule,
        "R6"
    );
    assert_eq!(
        bake_sim(&mut s, "step-sim-bake", fps, 0, 1, proj)
            .expect_err("frames=0")
            .rule,
        "R6"
    );
    assert_eq!(
        bake_sim(&mut s, "step-sim-bake", fps, MAX_BAKE_FRAMES + 1, 1, proj)
            .expect_err("frames > MAX_BAKE_FRAMES")
            .rule,
        "R12"
    );
    assert_eq!(
        bake_sim(
            &mut s,
            "step-sim-bake",
            fps,
            u64::from(u32::MAX) + 1,
            1,
            proj
        )
        .expect_err("frames > u32::MAX")
        .rule,
        "R12"
    );

    let mut failing = StepSim {
        fail_on_step: Some(1),
        ..StepSim::fixed(1.0)
    };
    let err = bake_sim(&mut failing, "step-sim-bake", fps, 4, 1, proj)
        .expect_err("failing step must refuse");
    assert_eq!(err.rule, "R6");
    assert!(err.detail.contains("injected failure at step 1"));

    let mut reuse = StepSim {
        step_idx: 0,
        dt_seq: vec![1.0],
        drop_on_frame: Some(1),
        flip_kind_on_frame: None,
        fail_on_step: None,
    };
    assert_eq!(
        bake_sim(&mut reuse, "step-sim-bake", fps, 4, 1, proj)
            .expect_err("id reuse")
            .rule,
        "SB-2"
    );

    let mut kind_flip = StepSim {
        step_idx: 0,
        dt_seq: vec![1.0],
        drop_on_frame: None,
        flip_kind_on_frame: Some(2),
        fail_on_step: None,
    };
    assert_eq!(
        bake_sim(&mut kind_flip, "step-sim-bake", fps, 4, 1, proj)
            .expect_err("kind flip")
            .rule,
        "SB-2"
    );
}

#[test]
fn sim_b64_and_pts_with_plus_and_slash_round_trip_cleanly() {
    let sha = "a".repeat(64);
    let meta: BTreeMap<String, String> = [
        ("sim.crate", "aprender-simbake-test"),
        ("sim_sha", &sha),
        ("sim.model", "b64-plus-slash"),
        ("seed", "1"),
        ("params_sha256", &sha),
        ("dt", "1"),
        ("k", "1"),
        ("time_scale", "24"),
        ("units", "m"),
        ("handedness", "right"),
        ("up", "+y"),
        ("camera.projection", "perspective"),
        ("shading", "{\"model\":\"lambert-1\"}"),
        ("aprender_simbake_version", "0.76.1"),
        ("scene_ir_version", "0.76.1"),
        ("bake_host", "x86_64-linux"),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v.into()))
    .collect();
    let mut cam = vec![vec![0.0; 2]; 10];
    cam[7].fill(45.0);
    cam[8].fill(0.1);
    cam[9].fill(100.0);

    // Bytes [0xFB, 0xF0, 0x00] encode to "+/AA" in base64, which triggers has_absolute_ref
    // unless is_sim_b64_md validates and exempts canonical b64le-f64: and .pts payloads.
    let mut ch = vec![vec![0.0; 2]; 17];
    ch[0] = vec![
        f64::from_bits(0x3FF0_0000_0000_F0FB),
        f64::from_bits(0x3FF0_0000_0000_F0FC),
    ];
    ch[6].fill(1.0);
    let pts = vec![
        vec![[f64::from_bits(0x3FF0_0000_F0FB_0000), 0.0, 0.0]],
        vec![[1.0, 0.0, 0.0]],
    ];
    let project = SimProject {
        base: BaseProject {
            kind: ProjectKind::Sim,
            id: "plus-slash-b64".into(),
            fps: Rational { num: 24, den: 1 },
            frames: 2,
            assets: vec![],
            lanes: vec![],
            markers: vec![],
            captions: Captions::None,
        },
        lanes: 0,
        meta,
        camera: cam,
        entities: vec![SimEntity {
            id: "poly".into(),
            kind: "polyline".into(),
            look: "polyline".into(),
            shading: "unlit".into(),
            spawn: 0,
            despawn: 2,
            channels: ch,
            pts: Some(pts),
            text: None,
            state: BTreeMap::new(),
        }],
    };

    let xml = write(&project).expect("write");
    assert!(xml.contains("value=\"b64le-f64:+/"));
    let pts_line = xml
        .lines()
        .find(|l| l.contains("org.paiml.sim.e.poly.pts\""))
        .expect("pts md line");
    assert!(pts_line.contains("+/"));

    assert_eq!(
        fcpxml::read(&xml)
            .expect_err("base reader checks F-16 before R7")
            .rule,
        "R7"
    );
    let parsed = parse_sim_fcpxml(&xml).expect("b64le-f64 and pts with +/ must round-trip");
    assert_eq!(parsed, project);
    assert_eq!(
        bake_digest(&parsed).expect("digest"),
        bake_digest(&project).expect("digest")
    );

    let bad_pts = xml.replacen(
        "org.paiml.sim.e.poly.pts\" value=\"",
        "org.paiml.sim.e.poly.pts\" value=\"/etc/passwd\" data-old=\"",
        1,
    );
    assert_eq!(
        parse_sim_fcpxml(&bad_pts)
            .expect_err("rooted path in .pts refused")
            .rule,
        "F-16"
    );
}

#[test]
fn bake_sim_refuses_newlines_without_shifting_header_metadata() {
    let fps = Rational { num: 24, den: 1 };
    let mut sim = StepSim::fixed(1.0);
    for bad_proj in [
        "perspective\n{\"model\":\"lambert-1\"}",
        "perspective\r{\"model\":\"lambert-1\"}",
    ] {
        let err = bake_sim(&mut sim, "step-sim-nl-proj", fps, 2, 1, (bad_proj, 45.0))
            .expect_err("newline in camera.projection must be refused");
        assert_eq!(err.rule, "R7");
    }

    struct NewlineIdSim {
        inner: StepSim,
        model: &'static str,
    }
    impl Bakeable for NewlineIdSim {
        fn dt(&self) -> f64 {
            self.inner.dt()
        }
        fn step(&mut self) -> Result<(), String> {
            self.inner.step()
        }
        fn snapshot(&self) -> ([f64; 3], [f64; 4], Vec<Body>) {
            self.inner.snapshot()
        }
        fn identity(&self) -> [String; 6] {
            let mut id = self.inner.identity();
            id[2] = self.model.into();
            id
        }
    }

    for bad_model in ["step-sim\ninjected", "step-sim\rinjected"] {
        let mut nl_id = NewlineIdSim {
            inner: StepSim::fixed(1.0),
            model: bad_model,
        };
        let err = bake_sim(
            &mut nl_id,
            "step-sim-nl-id",
            fps,
            2,
            1,
            ("perspective", 45.0),
        )
        .expect_err("newline in identity metadata must be refused");
        assert_eq!(err.rule, "R12");
    }
}
