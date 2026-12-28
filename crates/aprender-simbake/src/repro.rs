//! Deterministic `apr sim bake` request validation and `--repro` digest verifier.

use sha2::{Digest, Sha256};
use std::fmt::Write as _;

/// CLI request parameters for `apr sim bake`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BakeCliRequest {
    pub sim_id: String,
    pub seed: u64,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frames: u64,
    pub repro: bool,
    pub tape_sha256: Option<String>,
}

impl BakeCliRequest {
    /// Validate request fields before running a deterministic bake.
    pub fn validate(&self) -> Result<(), String> {
        if self.sim_id.trim().is_empty() {
            return Err("sim_id must not be empty".to_string());
        }
        if self.frames == 0 {
            return Err("frames must be greater than 0".to_string());
        }
        if self.fps_num == 0 || self.fps_den == 0 {
            return Err(format!(
                "unsupported fps {}/{}: numerator and denominator must be non-zero",
                self.fps_num, self.fps_den
            ));
        }
        if let Some(sha) = &self.tape_sha256 {
            let valid =
                sha.len() == 64 && sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
            if !valid {
                return Err(format!(
                    "malformed tape_sha256 '{sha}': expected 64 lowercase hex characters"
                ));
            }
        }
        Ok(())
    }
}

/// Compute a deterministic SHA-256 hex digest over the canonical bake request and payload.
pub fn canonical_bake_digest(req: &BakeCliRequest, payload: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(b"SIMBAKE-REPRO-1\0");
    h.update((req.sim_id.len() as u64).to_le_bytes());
    h.update(req.sim_id.as_bytes());
    h.update(req.seed.to_le_bytes());
    h.update(req.fps_num.to_le_bytes());
    h.update(req.fps_den.to_le_bytes());
    h.update(req.frames.to_le_bytes());
    match &req.tape_sha256 {
        Some(sha) => {
            h.update([1u8]);
            h.update((sha.len() as u64).to_le_bytes());
            h.update(sha.as_bytes());
        }
        None => h.update([0u8]),
    }
    h.update((payload.len() as u64).to_le_bytes());
    h.update(payload);

    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Enforce F-3 repeatability: two identical bakes must produce equal digests.
pub fn verify_repro(first_digest: &str, second_digest: &str) -> Result<(), String> {
    if first_digest == second_digest {
        Ok(())
    } else {
        Err(format!(
            "repro digest mismatch: first={first_digest} second={second_digest}"
        ))
    }
}

/// Compute a deterministic SHA-256 hex digest binding a CAD/glTF `--input` bake request,
/// `input_sha256`, every emitted content-addressed `.glb` asset, `scene.glb`, and `project.fcpxml`.
#[cfg(feature = "cad")]
pub fn canonical_cad_bake_digest(
    input_sha256: &str,
    fps_num: u32,
    fps_den: u32,
    frames: u64,
    params_tag: &str,
    asset_glbs: &[(&str, &[u8])],
    scene_glb: &[u8],
    fcpxml: &[u8],
) -> String {
    let mut h = Sha256::new();
    h.update(b"SIMBAKE-CAD-REPRO-1\0");
    h.update((input_sha256.len() as u64).to_le_bytes());
    h.update(input_sha256.as_bytes());
    h.update(fps_num.to_le_bytes());
    h.update(fps_den.to_le_bytes());
    h.update(frames.to_le_bytes());
    h.update((params_tag.len() as u64).to_le_bytes());
    h.update(params_tag.as_bytes());
    h.update((asset_glbs.len() as u64).to_le_bytes());
    for (rel_path, bytes) in asset_glbs {
        h.update((rel_path.len() as u64).to_le_bytes());
        h.update(rel_path.as_bytes());
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    }
    h.update((scene_glb.len() as u64).to_le_bytes());
    h.update(scene_glb);
    h.update((fcpxml.len() as u64).to_le_bytes());
    h.update(fcpxml);

    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}
