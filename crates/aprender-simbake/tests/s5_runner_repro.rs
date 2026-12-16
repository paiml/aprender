//! SIMBAKE S5 (`#8444`) falsification tests: F-3 repeatability (`--repro`), F-4 seed sensitivity,
//! and request validation refusals.

use aprender_simbake::repro::BakeCliRequest;
use aprender_simbake::runner::run_bake_cli_request;

fn base_req(seed: u64, repro: bool) -> BakeCliRequest {
    BakeCliRequest {
        sim_id: "orbital-s5".into(),
        seed,
        fps_num: 30,
        fps_den: 1,
        frames: 15,
        repro,
        tape_sha256: None,
    }
}

#[test]
fn f3_two_bakes_with_same_seed_produce_identical_digests_and_repro_passes() {
    let r1 = run_bake_cli_request(&base_req(1, true)).expect("bake 1");
    let r2 = run_bake_cli_request(&base_req(1, false)).expect("bake 2");
    assert!(r1.repro_verified);
    assert!(!r2.repro_verified);
    assert_eq!(r1.scene_sha, r2.scene_sha);
    assert_eq!(r1.fcpxml, r2.fcpxml);
    assert_eq!(r1.canonical_digest, r2.canonical_digest);
}

#[test]
fn f4_seeds_1_and_2_produce_distinct_scene_and_canonical_digests() {
    let r1 = run_bake_cli_request(&base_req(1, false)).expect("seed 1");
    let r2 = run_bake_cli_request(&base_req(2, false)).expect("seed 2");
    assert_ne!(r1.scene_sha, r2.scene_sha);
    assert_ne!(r1.canonical_digest, r2.canonical_digest);
    assert_ne!(r1.fcpxml, r2.fcpxml);
}

#[test]
fn refuses_invalid_request_parameters() {
    let mut bad_frames = base_req(1, false);
    bad_frames.frames = 0;
    assert!(run_bake_cli_request(&bad_frames).is_err());

    let mut bad_fps = base_req(1, false);
    bad_fps.fps_den = 0;
    assert!(run_bake_cli_request(&bad_fps).is_err());

    let mut bad_tape = base_req(1, false);
    bad_tape.tape_sha256 = Some("NOT-HEX".into());
    assert!(run_bake_cli_request(&bad_tape).is_err());
}
