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
    /// False when the simulation has no random part, so `seed` changed nothing.
    seed_used: bool,
    /// Digest of `scene.glb`, absent without `--glb`.
    #[serde(skip_serializing_if = "Option::is_none")]
    glb_sha256: Option<String>,
    /// What the baked project holds that `scene.glb` cannot.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    glb_lossy: Vec<String>,
}

#[cfg(feature = "bake")]
fn save(dir: &Path, name: &str, bytes: &[u8]) -> Result<std::path::PathBuf, String> {
    let path = dir.join(name);
    std::fs::write(&path, bytes).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    Ok(path)
}

/// Bakes `req` into `out_dir` and returns the receipt JSON and a one-line summary.
#[cfg(feature = "bake")]
fn bake_to_dir(
    req: &aprender_simbake::repro::BakeCliRequest,
    out_dir: &Path,
    glb: bool,
) -> Result<(String, String), String> {
    let refused =
        |r: aprender_simbake::Refusal| -> String { format!("refused [{}]: {}", r.rule, r.detail) };
    // Everything is built before anything is written, so a refusal leaves no partial output.
    let outcome = super::bake_sims::run(req).map_err(refused)?;
    let glb_out = glb
        .then(|| aprender_simbake::glb::write(&outcome.project))
        .transpose()
        .map_err(refused)?;
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;
    let fcpxml_path = save(out_dir, "project.fcpxml", outcome.fcpxml.as_bytes())?;
    if let Some(g) = &glb_out {
        save(out_dir, "scene.glb", &g.bytes)?;
    }
    let receipt = BakeReceipt {
        schema: "sim-bake-v1",
        sim_id: &req.sim_id,
        seed: req.seed,
        frames: req.frames,
        fps_num: req.fps_num,
        fps_den: req.fps_den,
        repro_verified: outcome.repro_verified,
        scene_sha: &outcome.scene_sha,
        canonical_digest: &outcome.canonical_digest,
        seed_used: outcome
            .project
            .meta
            .get("seed")
            .is_some_and(|s| s != "none"),
        glb_sha256: glb_out
            .as_ref()
            .map(|g| aprender_simbake::blob::sha256_hex(&g.bytes)),
        glb_lossy: glb_out.map(|g| g.lossy).unwrap_or_default(),
    };
    let receipt_json = serde_json::to_string_pretty(&receipt)
        .map_err(|e| format!("failed to serialize receipt: {e}"))?;
    save(out_dir, "bake-receipt.json", receipt_json.as_bytes())?;
    let summary = format!(
        "sim bake ok: {} (frames={}, seed={}, repro={}, digest={})",
        fcpxml_path.display(),
        req.frames,
        req.seed,
        outcome.repro_verified,
        outcome.canonical_digest
    );
    Ok((receipt_json, summary))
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
    glb: bool,
    json: bool,
) -> ExitCode {
    let req = aprender_simbake::repro::BakeCliRequest {
        sim_id: sim.to_string(),
        seed,
        fps_num,
        fps_den,
        frames,
        repro,
        tape_sha256: None,
    };
    match bake_to_dir(&req, out_dir, glb) {
        Ok((receipt, summary)) => {
            println!("{}", if json { receipt } else { summary });
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("sim bake {e}");
            ExitCode::FAILURE
        }
    }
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
    _glb: bool,
    _json: bool,
) -> ExitCode {
    eprintln!("sim bake requires the `bake` feature");
    ExitCode::FAILURE
}
