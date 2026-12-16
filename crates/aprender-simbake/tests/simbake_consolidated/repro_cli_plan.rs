use aprender_simbake::{canonical_bake_digest, verify_repro, BakeCliRequest};

fn sample_request(seed: u64) -> BakeCliRequest {
    BakeCliRequest {
        sim_id: "pendulum-01".to_string(),
        seed,
        fps_num: 60,
        fps_den: 1,
        frames: 120,
        repro: true,
        tape_sha256: Some("a".repeat(64)),
    }
}

#[test]
fn f3_repeatability_identical_inputs_match() {
    let req = sample_request(42);
    assert!(req.validate().is_ok());

    let payload = b"canonical-sim-payload-v1";
    let d1 = canonical_bake_digest(&req, payload);
    let d2 = canonical_bake_digest(&req, payload);

    assert_eq!(d1.len(), 64);
    assert_eq!(d1, d2);
    assert_eq!(verify_repro(&d1, &d2), Ok(()));
}

#[test]
fn f4_seed_sensitivity_distinct_digests_fail_verify() {
    let req1 = sample_request(1);
    let req2 = sample_request(2);
    let payload = b"canonical-sim-payload-v1";

    let d1 = canonical_bake_digest(&req1, payload);
    let d2 = canonical_bake_digest(&req2, payload);

    assert_ne!(d1, d2);
    let err = verify_repro(&d1, &d2).expect_err("different seeds must fail verify_repro");
    assert!(err.contains(&d1));
    assert!(err.contains(&d2));
}

#[test]
fn validation_refuses_invalid_requests() {
    let mut empty_id = sample_request(1);
    empty_id.sim_id = "   ".to_string();
    assert!(empty_id.validate().is_err());

    let mut zero_frames = sample_request(1);
    zero_frames.frames = 0;
    assert!(zero_frames.validate().is_err());

    let mut zero_fps_den = sample_request(1);
    zero_fps_den.fps_den = 0;
    assert!(zero_fps_den.validate().is_err());

    let mut zero_fps_num = sample_request(1);
    zero_fps_num.fps_num = 0;
    assert!(zero_fps_num.validate().is_err());

    let mut bad_len_sha = sample_request(1);
    bad_len_sha.tape_sha256 = Some("abcd".to_string());
    assert!(bad_len_sha.validate().is_err());

    let mut uppercase_sha = sample_request(1);
    uppercase_sha.tape_sha256 = Some("A".repeat(64));
    assert!(uppercase_sha.validate().is_err());

    let mut no_sha = sample_request(1);
    no_sha.tape_sha256 = None;
    assert!(no_sha.validate().is_ok());
}
