//! Deterministic seeded `apr sim bake` + `--repro` execution runner (`#8444`, F-3 & F-4).

use crate::bake::{bake_sim, Bakeable, Body};
use crate::model::{refuse, Rational, Refusal};
use crate::repro::{canonical_bake_digest, verify_repro, BakeCliRequest};
use crate::SimProject;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Deterministic 2-body seeded orbital simulation implementing [`Bakeable`] for `apr sim bake`.
#[derive(Debug, Clone)]
pub struct SeededOrbitSim {
    sim_id: String,
    seed: u64,
    dt: f64,
    step_idx: u64,
    angle: f64,
    omega: f64,
}

impl SeededOrbitSim {
    /// Creates a deterministic seeded simulator whose initial phase & angular rate depend on `seed`.
    #[must_use]
    pub fn new(sim_id: impl Into<String>, seed: u64, dt: f64) -> Self {
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let phase =
            ((z & 0xffff_ffff) as f64) / (f64::from(u32::MAX) + 1.0) * std::f64::consts::TAU;
        let omega = 0.5 + (((z >> 32) & 0xffff) as f64) / 65536.0;
        Self {
            sim_id: sim_id.into(),
            seed,
            dt,
            step_idx: 0,
            angle: phase,
            omega,
        }
    }
}

impl Bakeable for SeededOrbitSim {
    fn dt(&self) -> f64 {
        self.dt
    }

    fn step(&mut self) -> Result<(), String> {
        self.step_idx += 1;
        self.angle += self.omega * self.dt;
        Ok(())
    }

    fn snapshot(&self) -> ([f64; 3], [f64; 4], Vec<Body>) {
        let cam_pos = [0.0, 2.0, 5.0];
        let cam_rot = [0.0, 0.0, 0.0, 1.0];
        let (s, c) = self.angle.sin_cos();
        let bodies = vec![
            (
                "sun".into(),
                "sphere",
                [0.0, 0.0, 0.0],
                0.25,
                [1.0, 0.9, 0.3, 1.0],
            ),
            (
                "orbiter".into(),
                "sphere",
                [c, 0.0, s],
                0.08,
                [0.2, 0.6, 1.0, 0.0],
            ),
        ];
        (cam_pos, cam_rot, bodies)
    }

    fn identity(&self) -> [String; 6] {
        let sim_sha = sha256_hex(b"aprender-simbake::SeededOrbitSim::v1");
        let params_sha = sha256_hex(
            format!("id={};seed={};dt={:.17e}", self.sim_id, self.seed, self.dt).as_bytes(),
        );
        [
            "aprender-simbake".into(),
            sim_sha,
            self.sim_id.clone(),
            self.seed.to_string(),
            params_sha,
            "AU".into(),
        ]
    }
}

/// Output of executing a validated [`BakeCliRequest`].
#[derive(Debug, Clone)]
pub struct BakeCliOutcome {
    pub project: SimProject,
    pub fcpxml: String,
    pub scene_sha: String,
    pub canonical_digest: String,
    pub repro_verified: bool,
}

/// Bakes any [`Bakeable`] for `req`. `make` must build a fresh simulation on each call: with
/// `req.repro` it is called twice, and both bakes must agree (F-3, via [`verify_repro`]).
///
/// # Errors
/// Returns [`Refusal`] for an invalid request, a refused bake, or a repeat that differs.
pub fn run_bake_with<B: Bakeable>(
    req: &BakeCliRequest,
    k: u32,
    proj: (&str, f64),
    mut make: impl FnMut() -> Result<B, Refusal>,
) -> Result<BakeCliOutcome, Refusal> {
    req.validate().map_err(|e| Refusal {
        rule: "SB-CLI".into(),
        detail: e,
    })?;
    let fps = Rational {
        num: req.fps_num,
        den: req.fps_den,
    };
    let mut bake = || bake_sim(&mut make()?, &req.sim_id, fps, req.frames, k, proj);
    let (project, fcpxml, scene_sha) = bake()?;
    let canonical_digest = canonical_bake_digest(req, fcpxml.as_bytes());
    if req.repro {
        let (_, fcpxml2, scene_sha2) = bake()?;
        let digest2 = canonical_bake_digest(req, fcpxml2.as_bytes());
        verify_repro(&canonical_digest, &digest2).map_err(|e| Refusal {
            rule: "F-3".into(),
            detail: e,
        })?;
        if scene_sha != scene_sha2 {
            return refuse(
                "F-3",
                format!("scene_sha mismatch: {scene_sha} != {scene_sha2}"),
            );
        }
    }
    Ok(BakeCliOutcome {
        project,
        fcpxml,
        scene_sha,
        canonical_digest,
        repro_verified: req.repro,
    })
}

/// Bakes the built-in [`SeededOrbitSim`]. `req.sim_id` is only a label here: a caller that lets a
/// person name a simulation must map the name itself and call [`run_bake_with`].
///
/// # Errors
/// As [`run_bake_with`].
pub fn run_bake_cli_request(req: &BakeCliRequest) -> Result<BakeCliOutcome, Refusal> {
    let dt = f64::from(req.fps_den) / f64::from(req.fps_num);
    run_bake_with(req, 1, ("perspective", 45.0), || {
        Ok(SeededOrbitSim::new(req.sim_id.clone(), req.seed, dt))
    })
}

/// CLI request parameters for `apr sim bake --input <path>` (`#10018`).
#[cfg(feature = "cad")]
#[derive(Debug, Clone)]
pub struct CadCliRequest {
    pub input_name: String,
    pub input_bytes: Vec<u8>,
    pub import: crate::cad::ImportOptions,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frames: u64,
    pub clip_frames: bool,
    pub motion: crate::cad::MotionMode,
    pub clip: Option<String>,
    pub no_loop: bool,
    pub root_velocity: Option<[f64; 3]>,
    pub camera_follow: bool,
    pub repro: bool,
}

/// Output of executing a validated [`CadCliRequest`].
#[cfg(feature = "cad")]
#[derive(Debug, Clone)]
pub struct CadCliOutcome {
    pub project: SimProject,
    pub fcpxml: String,
    pub scene_sha: String,
    pub canonical_digest: String,
    pub repro_verified: bool,
    pub input_sha256: String,
    pub frames: u64,
    pub scene_glb: Vec<u8>,
    pub asset_glbs: Vec<crate::cad::DeduplicatedGlb>,
    pub clip_name: Option<String>,
    pub clip_duration_s: Option<f64>,
    pub animated_entities: usize,
    pub static_entities: usize,
}

#[cfg(feature = "cad")]
fn cad_params_tag(req: &CadCliRequest) -> String {
    format!(
        "fmt={:?};units={:?};up={:?};layout={:?};qty={};chord={:.6};ang={:.6};motion={:?};clip={:?};noloop={};cf={};rv={:?};camf={}",
        req.import.format,
        req.import.units,
        req.import.up,
        req.import.layout,
        req.import.expand_qty,
        req.import.chord_tol_mm,
        req.import.angle_tol_deg,
        req.motion,
        req.clip,
        req.no_loop,
        req.clip_frames,
        req.root_velocity,
        req.camera_follow,
    )
}

#[cfg(feature = "cad")]
fn run_cad_once(
    req: &CadCliRequest,
    input_sha256: &str,
    params_tag: &str,
) -> Result<(crate::cad::bake_input::CadBakeOutput, String), Refusal> {
    let (scene, glbs) =
        crate::cad::import_cad_bytes(&req.input_name, &req.input_bytes, &req.import)?;
    let bake_opts = crate::cad::bake_input::CadBakeOptions {
        fps: Rational {
            num: req.fps_num,
            den: req.fps_den,
        },
        frames: req.frames,
        motion: req.motion,
        clip: req.clip.clone(),
        no_loop: req.no_loop,
        clip_frames: req.clip_frames,
        root_velocity: req.root_velocity,
        camera_follow: req.camera_follow,
        input_sha256: input_sha256.to_string(),
        params_tag: params_tag.to_string(),
    };
    let out = crate::cad::bake_input::bake_cad_scene(&scene, glbs, &bake_opts)?;
    let asset_refs: Vec<(&str, &[u8])> = out
        .asset_glbs
        .iter()
        .map(|g| (g.rel_path.as_str(), g.bytes.as_slice()))
        .collect();
    let digest = crate::repro::canonical_cad_bake_digest(
        input_sha256,
        req.fps_num,
        req.fps_den,
        out.frames,
        params_tag,
        &asset_refs,
        &out.scene_glb,
        out.fcpxml.as_bytes(),
    );
    Ok((out, digest))
}

/// Executes a CAD/glTF `--input` bake request, running a second independent parse+bake when
/// `req.repro` is set and enforcing F-3 bit-exact determinism across `.fcpxml`, `scene.glb`, and
/// all deduplicated `.glb` assets.
#[cfg(feature = "cad")]
pub fn run_cad_bake_request(req: &CadCliRequest) -> Result<CadCliOutcome, Refusal> {
    if !req.clip_frames && req.frames == 0 {
        return refuse("SB-CLI", "frames must be greater than 0");
    }
    if req.fps_num == 0 || req.fps_den == 0 {
        return refuse("SB-CLI", "fps numerator and denominator must be non-zero");
    }
    if !req.import.chord_tol_mm.is_finite() || req.import.chord_tol_mm <= 0.0 {
        return refuse("CAD-INVALID", "chord_tol_mm must be finite and > 0");
    }
    if !req.import.angle_tol_deg.is_finite() || req.import.angle_tol_deg <= 0.0 {
        return refuse("CAD-INVALID", "angle_tol_deg must be finite and > 0");
    }
    let input_sha256 = sha256_hex(&req.input_bytes);
    let params_tag = cad_params_tag(req);
    let (out1, digest1) = run_cad_once(req, &input_sha256, &params_tag)?;

    let mut repro_verified = false;
    if req.repro {
        let (out2, digest2) = run_cad_once(req, &input_sha256, &params_tag)?;
        verify_repro(&digest1, &digest2).map_err(|e| Refusal {
            rule: "F-3",
            detail: e,
        })?;
        if out1.scene_sha != out2.scene_sha {
            return refuse(
                "F-3",
                format!(
                    "scene_sha mismatch: {} != {}",
                    out1.scene_sha, out2.scene_sha
                ),
            );
        }
        repro_verified = true;
    }

    Ok(CadCliOutcome {
        project: out1.project,
        fcpxml: out1.fcpxml,
        scene_sha: out1.scene_sha,
        canonical_digest: digest1,
        repro_verified,
        input_sha256,
        frames: out1.frames,
        scene_glb: out1.scene_glb,
        asset_glbs: out1.asset_glbs,
        clip_name: out1.clip_name,
        clip_duration_s: out1.clip_duration_s,
        animated_entities: out1.animated_entities,
        static_entities: out1.static_entities,
    })
}
