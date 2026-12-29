//! Integration tests for `apr sim bake` (`SIMBAKE S5`, `#8444`, F-3 & F-4).

#![cfg(feature = "bake")]

use clap::Parser;
use simular::cli::{run_cli, Cli};
use std::process::ExitCode;

#[test]
fn sim_bake_repro_writes_fcpxml_and_receipt_with_f3_f4_invariants() {
    let dir1 = tempfile::tempdir().expect("tempdir 1");
    let dir2 = tempfile::tempdir().expect("tempdir 2");
    let dir3 = tempfile::tempdir().expect("tempdir 3");

    let run = |out: &std::path::Path, seed: &str| {
        let cli = Cli::try_parse_from([
            "aprender-simulate",
            "bake",
            "--sim",
            "orbit",
            "--frames",
            "6",
            "--fps",
            "24",
            "--seed",
            seed,
            "--repro",
            "--json",
            "--out",
            out.to_str().expect("utf8 path"),
        ])
        .expect("parse bake");
        run_cli(cli)
    };

    assert_eq!(run(dir1.path(), "42"), ExitCode::SUCCESS);
    assert_eq!(run(dir2.path(), "42"), ExitCode::SUCCESS);
    assert_eq!(run(dir3.path(), "99"), ExitCode::SUCCESS);

    let xml1 = std::fs::read_to_string(dir1.path().join("project.fcpxml")).expect("xml1");
    let xml2 = std::fs::read_to_string(dir2.path().join("project.fcpxml")).expect("xml2");
    let xml3 = std::fs::read_to_string(dir3.path().join("project.fcpxml")).expect("xml3");
    assert_eq!(xml1, xml2, "F-3: same seed must yield identical FCPXML");
    assert_ne!(xml1, xml3, "F-4: different seed must alter baked FCPXML");

    let r1: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir1.path().join("bake-receipt.json")).expect("r1"),
    )
    .expect("json r1");
    assert_eq!(r1["schema"], "sim-bake-v1");
    assert_eq!(r1["repro_verified"], true);
}

#[test]
fn sim_bake_refuses_zero_frames_or_zero_fps() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bad_frames = Cli::try_parse_from([
        "aprender-simulate",
        "bake",
        "--frames",
        "0",
        "--out",
        dir.path().to_str().expect("utf8"),
    ])
    .expect("parse");
    assert_eq!(run_cli(bad_frames), ExitCode::FAILURE);

    let bad_fps = Cli::try_parse_from([
        "aprender-simulate",
        "bake",
        "--fps",
        "0",
        "--out",
        dir.path().to_str().expect("utf8"),
    ])
    .expect("parse");
    assert_eq!(run_cli(bad_fps), ExitCode::FAILURE);
}

#[test]
fn sim_bake_refuses_an_unknown_sim_and_writes_glb_on_request() {
    let bake = |out: &std::path::Path, sim: &str| {
        let out = out.to_str().expect("utf8");
        let args = [
            "aprender-simulate",
            "bake",
            "--sim",
            sim,
            "--glb",
            "--out",
            out,
        ];
        run_cli(Cli::try_parse_from(args).expect("parse"))
    };
    let dir = tempfile::tempdir().expect("tempdir");
    assert_eq!(bake(dir.path(), "banana"), ExitCode::FAILURE);
    let left = std::fs::read_dir(dir.path()).expect("dir").count();
    assert_eq!(left, 0, "a refused bake must write nothing");

    assert_eq!(bake(dir.path(), "kepler"), ExitCode::SUCCESS);
    let glb = std::fs::read(dir.path().join("scene.glb")).expect("glb");
    assert_eq!(&glb[..4], b"glTF");
    let receipt = std::fs::read_to_string(dir.path().join("bake-receipt.json")).expect("receipt");
    let r: serde_json::Value = serde_json::from_str(&receipt).expect("json");
    assert_eq!(r["glb_sha256"], aprender_simbake::blob::sha256_hex(&glb));
    assert_eq!(r["seed_used"], false);
}
