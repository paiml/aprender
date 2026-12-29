//! `apr sim bake` CLI handler (`SIMBAKE S5`, `#8444`, `#10018`).

use std::path::Path;
use std::process::ExitCode;

/// CAD import options for `apr sim bake --input`.
pub(super) struct CadImportArgs<'a> {
    pub format: &'a str,
    pub layout: &'a str,
    pub expand_qty: bool,
    pub units: &'a str,
    pub up: &'a str,
    pub chord_tol: f64,
    pub angle_tol: f64,
}

/// CAD animation & camera motion options for `apr sim bake --input`.
pub(super) struct CadMotionArgs<'a> {
    pub motion: &'a str,
    pub clip: Option<&'a str>,
    pub no_loop: bool,
    pub clip_frames: bool,
    pub root_velocity: Option<&'a str>,
    pub camera_follow: bool,
}

/// Parsed CLI parameters for `apr sim bake`.
pub(super) struct BakeArgs<'a> {
    pub sim: &'a str,
    pub input: Option<&'a Path>,
    pub import: CadImportArgs<'a>,
    pub motion: CadMotionArgs<'a>,
    pub out_dir: &'a Path,
    pub frames: u64,
    pub fps_num: u32,
    pub fps_den: u32,
    pub seed: u64,
    pub repro: bool,
    pub glb: bool,
    pub json: bool,
}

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
    /// Digest of `scene.glb`, absent when no `scene.glb` is written.
    #[serde(skip_serializing_if = "Option::is_none")]
    glb_sha256: Option<String>,
    /// What the baked project holds that `scene.glb` cannot.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    glb_lossy: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_sha256: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    entities: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mesh_assets: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scene_glb: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    clip_name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    clip_duration_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    animated_entities: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    static_entities: Option<usize>,
}

#[cfg(feature = "bake")]
#[must_use = "the ExitCode must be returned from main"]
pub(super) fn run_bake(args: &BakeArgs<'_>) -> ExitCode {
    if let Some(input_path) = args.input {
        return run_cad_bake(args, input_path);
    }
    run_procedural_bake(args)
}

#[cfg(feature = "bake")]
fn run_procedural_bake(args: &BakeArgs<'_>) -> ExitCode {
    use aprender_simbake::repro::BakeCliRequest;

    let req = BakeCliRequest {
        sim_id: args.sim.to_string(),
        seed: args.seed,
        fps_num: args.fps_num,
        fps_den: args.fps_den,
        frames: args.frames,
        repro: args.repro,
        tape_sha256: None,
    };
    let outcome = match super::bake_sims::run(&req) {
        Ok(o) => o,
        Err(refusal) => return fail_refusal(&refusal),
    };
    // Built before anything is written, so a refusal leaves no partial output.
    let glb_out = match args
        .glb
        .then(|| aprender_simbake::glb::write(&outcome.project))
    {
        None => None,
        Some(Ok(g)) => Some(g),
        Some(Err(refusal)) => return fail_refusal(&refusal),
    };
    if let Some(g) = &glb_out {
        if let Err(e) = std::fs::create_dir_all(args.out_dir) {
            eprintln!("sim bake failed to create {}: {e}", args.out_dir.display());
            return ExitCode::FAILURE;
        }
        let glb_path = args.out_dir.join("scene.glb");
        if let Err(e) = std::fs::write(&glb_path, &g.bytes) {
            eprintln!("sim bake failed to write {}: {e}", glb_path.display());
            return ExitCode::FAILURE;
        }
    }
    let receipt = BakeReceipt {
        schema: "sim-bake-v1",
        sim_id: args.sim,
        seed: args.seed,
        frames: args.frames,
        fps_num: args.fps_num,
        fps_den: args.fps_den,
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
        input_sha256: None,
        entities: None,
        mesh_assets: None,
        scene_glb: None,
        clip_name: None,
        clip_duration_s: None,
        animated_entities: None,
        static_entities: None,
    };
    write_outputs_and_report(args, outcome.fcpxml.as_bytes(), &receipt)
}

#[cfg(feature = "bake")]
fn run_cad_bake(args: &BakeArgs<'_>, input_path: &Path) -> ExitCode {
    use aprender_simbake::runner::run_cad_bake_request;

    let req = match build_cad_cli_request(args, input_path) {
        Ok(r) => r,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };
    let outcome = match run_cad_bake_request(&req) {
        Ok(o) => o,
        Err(r) => return fail_refusal(&r),
    };
    if let Err(msg) = write_cad_glb_outputs(args.out_dir, &outcome.asset_glbs, &outcome.scene_glb) {
        eprintln!("{msg}");
        return ExitCode::FAILURE;
    }

    let receipt = BakeReceipt {
        schema: "sim-bake-v1",
        sim_id: &outcome.project.base.id,
        seed: args.seed,
        frames: outcome.frames,
        fps_num: args.fps_num,
        fps_den: args.fps_den,
        repro_verified: outcome.repro_verified,
        scene_sha: &outcome.scene_sha,
        canonical_digest: &outcome.canonical_digest,
        seed_used: false,
        glb_sha256: Some(aprender_simbake::blob::sha256_hex(&outcome.scene_glb)),
        glb_lossy: Vec::new(),
        input_sha256: Some(&outcome.input_sha256),
        entities: Some(outcome.project.entities.len()),
        mesh_assets: Some(outcome.asset_glbs.len()),
        scene_glb: Some("scene.glb"),
        clip_name: outcome.clip_name.as_deref(),
        clip_duration_s: outcome.clip_duration_s,
        animated_entities: Some(outcome.animated_entities),
        static_entities: Some(outcome.static_entities),
    };
    write_outputs_and_report(args, outcome.fcpxml.as_bytes(), &receipt)
}

#[cfg(feature = "bake")]
fn build_cad_cli_request(
    args: &BakeArgs<'_>,
    input_path: &Path,
) -> Result<aprender_simbake::runner::CadCliRequest, String> {
    use aprender_simbake::cad::{
        ArchiveLayout, CadFormat, ImportOptions, MotionMode, UnitsOverride, UpAxis,
    };
    use aprender_simbake::runner::CadCliRequest;

    let fmt_ref =
        |r: aprender_simbake::Refusal| format!("sim bake refused [{}]: {}", r.rule, r.detail);
    let input_bytes = std::fs::read(input_path)
        .map_err(|e| format!("sim bake failed to read {}: {e}", input_path.display()))?;
    let format = CadFormat::parse(args.import.format).map_err(fmt_ref)?;
    let units = UnitsOverride::parse(args.import.units).map_err(fmt_ref)?;
    let up = UpAxis::parse(args.import.up).map_err(fmt_ref)?;
    let layout = ArchiveLayout::parse(args.import.layout).map_err(fmt_ref)?;
    let motion = MotionMode::parse(args.motion.motion).map_err(fmt_ref)?;
    if !args.import.chord_tol.is_finite() || args.import.chord_tol <= 0.0 {
        return Err("sim bake refused [CAD-INVALID]: --chord-tol must be finite and > 0".into());
    }
    if !args.import.angle_tol.is_finite() || args.import.angle_tol <= 0.0 {
        return Err("sim bake refused [CAD-INVALID]: --angle-tol must be finite and > 0".into());
    }
    let root_velocity = args
        .motion
        .root_velocity
        .map(parse_vec3_csv)
        .transpose()
        .map_err(|msg| format!("sim bake refused [CAD-FORMAT]: {msg}"))?;
    let input_name = input_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("input")
        .to_string();

    Ok(CadCliRequest {
        input_name,
        input_bytes,
        import: ImportOptions {
            format,
            units,
            up,
            layout,
            expand_qty: args.import.expand_qty,
            chord_tol_mm: args.import.chord_tol,
            angle_tol_deg: args.import.angle_tol,
        },
        fps_num: args.fps_num,
        fps_den: args.fps_den,
        frames: args.frames,
        clip_frames: args.motion.clip_frames,
        motion,
        clip: args.motion.clip.map(str::to_string),
        no_loop: args.motion.no_loop,
        root_velocity,
        camera_follow: args.motion.camera_follow,
        repro: args.repro,
    })
}

#[cfg(feature = "bake")]
fn write_cad_glb_outputs(
    out_dir: &Path,
    asset_glbs: &[aprender_simbake::cad::DeduplicatedGlb],
    scene_glb: &[u8],
) -> Result<(), String> {
    let assets_dir = out_dir.join("assets");
    std::fs::create_dir_all(&assets_dir)
        .map_err(|e| format!("sim bake failed to create {}: {e}", assets_dir.display()))?;
    for glb in asset_glbs {
        let dst = out_dir.join(&glb.rel_path);
        std::fs::write(&dst, &glb.bytes)
            .map_err(|e| format!("sim bake failed to write {}: {e}", dst.display()))?;
    }
    let scene_glb_path = out_dir.join("scene.glb");
    std::fs::write(&scene_glb_path, scene_glb)
        .map_err(|e| format!("sim bake failed to write {}: {e}", scene_glb_path.display()))
}

#[cfg(feature = "bake")]
fn fail_refusal(r: &aprender_simbake::Refusal) -> ExitCode {
    eprintln!("sim bake refused [{}]: {}", r.rule, r.detail);
    ExitCode::FAILURE
}

#[cfg(feature = "bake")]
fn parse_vec3_csv(s: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("invalid --root-velocity '{s}': expected vx,vy,vz"));
    }
    let mut out = [0.0; 3];
    for (slot, tok) in out.iter_mut().zip(parts) {
        let v: f64 = tok
            .trim()
            .parse()
            .map_err(|_| format!("invalid float '{tok}' in --root-velocity"))?;
        if !v.is_finite() {
            return Err("non-finite value in --root-velocity".into());
        }
        *slot = v;
    }
    Ok(out)
}

#[cfg(feature = "bake")]
fn write_outputs_and_report(
    args: &BakeArgs<'_>,
    fcpxml_bytes: &[u8],
    receipt: &BakeReceipt<'_>,
) -> ExitCode {
    if let Err(e) = std::fs::create_dir_all(args.out_dir) {
        eprintln!("sim bake failed to create {}: {e}", args.out_dir.display());
        return ExitCode::FAILURE;
    }
    let fcpxml_path = args.out_dir.join("project.fcpxml");
    if let Err(e) = std::fs::write(&fcpxml_path, fcpxml_bytes) {
        eprintln!("sim bake failed to write {}: {e}", fcpxml_path.display());
        return ExitCode::FAILURE;
    }
    let receipt_json = match serde_json::to_string_pretty(receipt) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("sim bake failed to serialize receipt: {e}");
            return ExitCode::FAILURE;
        }
    };
    let receipt_path = args.out_dir.join("bake-receipt.json");
    if let Err(e) = std::fs::write(&receipt_path, receipt_json.as_bytes()) {
        eprintln!("sim bake failed to write {}: {e}", receipt_path.display());
        return ExitCode::FAILURE;
    }
    if args.json {
        println!("{receipt_json}");
    } else {
        println!(
            "sim bake ok: {} (frames={}, seed={}, repro={}, digest={})",
            fcpxml_path.display(),
            receipt.frames,
            receipt.seed,
            receipt.repro_verified,
            receipt.canonical_digest
        );
    }
    ExitCode::SUCCESS
}

#[cfg(not(feature = "bake"))]
#[must_use = "the ExitCode must be returned from main"]
pub(super) fn run_bake(_args: &BakeArgs<'_>) -> ExitCode {
    eprintln!("sim bake requires the `bake` feature");
    ExitCode::FAILURE
}
