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
