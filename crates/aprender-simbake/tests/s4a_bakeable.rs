//! SIMBAKE S4a (§2.2, §4.5, F-5, SB-1, SB-2): `Bakeable` trait and deterministic baker tests.

use aprender_simbake::bake::{bake_sim, Bakeable, Body};
use aprender_simbake::model::{Rational, Refusal};
use aprender_simbake::sim::{verify_s3_facts, DEFAULT_MAX_BYTES};
use aprender_simbake::{bake_digest, parse_sim_fcpxml};

struct StepSim {
    step_idx: u64,
    dt_seq: Vec<f64>,
    drop_on_frame: Option<u64>,
    flip_kind_on_frame: Option<u64>,
}

impl StepSim {
    fn fixed(dt: f64) -> Self {
        Self {
            step_idx: 0,
            dt_seq: vec![dt],
            drop_on_frame: None,
            flip_kind_on_frame: None,
        }
    }
}

impl Bakeable for StepSim {
    fn dt(&self) -> f64 {
        let idx = usize::try_from(self.step_idx).unwrap_or(0);
        *self.dt_seq.get(idx).unwrap_or(&self.dt_seq[0])
    }

    fn step(&mut self) {
        self.step_idx += 1;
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
        "value=\"const-f64:/home/noah/.ssh/id_rsa\"",
    );
    assert_eq!(
        parse_sim_fcpxml(&bad).expect_err("path refused").rule,
        "F-16"
    );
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

    let mut reuse = StepSim {
        step_idx: 0,
        dt_seq: vec![1.0],
        drop_on_frame: Some(1),
        flip_kind_on_frame: None,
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
    };
    assert_eq!(
        bake_sim(&mut kind_flip, "step-sim-bake", fps, 4, 1, proj)
            .expect_err("kind flip")
            .rule,
        "SB-2"
    );
}
