//! `apr sim bake` CLI handler (`SIMBAKE S5`, `#8444`).

use std::path::Path;
use std::process::ExitCode;

#[cfg(feature = "bake")]
#[derive(Debug, serde::Serialize)]
struct BakeReceipt<'a> {
    schema: &'static str,
    sim_id: &'a str,
    seed: u64,
    frames: u64,
    fps_num: u32,
    fps_den: u32,
    repro_verified: bool,
    scene_sha: &'a str,
    canonical_digest: &'a str,
}

#[cfg(feature = "bake")]
#[allow(clippy::too_many_arguments)]
#[must_use = "the ExitCode must be returned from main"]
pub(super) fn run_bake(
    sim: &str,
    out_dir: &Path,
    frames: u64,
    fps_num: u32,
    fps_den: u32,
    seed: u64,
    repro: bool,
    json: bool,
) -> ExitCode {
    use aprender_simbake::repro::BakeCliRequest;
    use aprender_simbake::runner::run_bake_cli_request;

    let req = BakeCliRequest {
        sim_id: sim.to_string(),
        seed,
        fps_num,
        fps_den,
        frames,
        repro,
        tape_sha256: None,
    };
    let outcome = match run_bake_cli_request(&req) {
        Ok(o) => o,
        Err(refusal) => {
            eprintln!("sim bake refused [{}]: {}", refusal.rule, refusal.detail);
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = std::fs::create_dir_all(out_dir) {
        eprintln!("sim bake failed to create {}: {e}", out_dir.display());
        return ExitCode::FAILURE;
    }
    let fcpxml_path = out_dir.join("project.fcpxml");
    if let Err(e) = std::fs::write(&fcpxml_path, outcome.fcpxml.as_bytes()) {
        eprintln!("sim bake failed to write {}: {e}", fcpxml_path.display());
        return ExitCode::FAILURE;
    }
    let receipt = BakeReceipt {
        schema: "sim-bake-v1",
        sim_id: sim,
        seed,
        frames,
        fps_num,
        fps_den,
        repro_verified: outcome.repro_verified,
        scene_sha: &outcome.scene_sha,
        canonical_digest: &outcome.canonical_digest,
    };
    let receipt_json = match serde_json::to_string_pretty(&receipt) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("sim bake failed to serialize receipt: {e}");
            return ExitCode::FAILURE;
        }
    };
    let receipt_path = out_dir.join("bake-receipt.json");
    if let Err(e) = std::fs::write(&receipt_path, receipt_json.as_bytes()) {
        eprintln!("sim bake failed to write {}: {e}", receipt_path.display());
        return ExitCode::FAILURE;
    }
    if json {
        println!("{receipt_json}");
    } else {
        println!(
            "sim bake ok: {} (frames={frames}, seed={seed}, repro={}, digest={})",
            fcpxml_path.display(),
            outcome.repro_verified,
            outcome.canonical_digest
        );
    }
    ExitCode::SUCCESS
}

#[cfg(not(feature = "bake"))]
#[allow(clippy::too_many_arguments)]
#[must_use = "the ExitCode must be returned from main"]
pub(super) fn run_bake(
    _sim: &str,
    _out_dir: &Path,
    _frames: u64,
    _fps_num: u32,
    _fps_den: u32,
    _seed: u64,
    _repro: bool,
    _json: bool,
) -> ExitCode {
    eprintln!("sim bake requires the `bake` feature");
    ExitCode::FAILURE
}
