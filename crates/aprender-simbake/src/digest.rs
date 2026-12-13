//! SIMBAKE S2a: normative OPSD1 bake/scene digest (SIMBAKE-001 §8.4).

use crate::blob::sha256_hex;
use crate::model::Refusal;
use crate::sim::{validate, SimProject, CAM, ENT};
use sha2::{Digest, Sha256};

const SEMANTIC_HDR: [&str; 8] = [
    "dt",
    "k",
    "time_scale",
    "units",
    "handedness",
    "up",
    "camera.projection",
    "shading",
];

fn put_str(buf: &mut Vec<u8>, s: &str) {
    let len = u32::try_from(s.len()).expect("digest string fits u32");
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_const(buf: &mut Vec<u8>, ch: &str, n: u32, val: f64) {
    put_str(buf, ch);
    buf.extend_from_slice(&n.to_le_bytes());
    let bytes = val.to_le_bytes();
    for _ in 0..n {
        buf.extend_from_slice(&bytes);
    }
}

/// Computes the normative `OPSD1` bake digest for a validated [`SimProject`] (§8.4).
///
/// # Errors
/// Returns [`Refusal`] if project validation fails or `frames` exceeds `u32`.
pub fn bake_digest(p: &SimProject) -> Result<String, Refusal> {
    validate(p)?;
    let frames = u32::try_from(p.base.frames).map_err(|_| Refusal {
        rule: "R12",
        detail: "frames exceeds u32".into(),
    })?;
    let mut buf = Vec::from(&b"OPSD1\0"[..]);
    buf.extend_from_slice(&Sha256::digest(p.base.digest_stream()));
    for key in SEMANTIC_HDR {
        put_str(&mut buf, &p.meta[key]);
    }
    for (ch, val) in CAM.split(' ').zip(&p.camera) {
        push_const(&mut buf, ch, frames, *val);
    }
    let e = &p.entity;
    buf.extend_from_slice(&1_u32.to_le_bytes());
    for s in [&e.id, &e.kind, &e.look, &e.shading] {
        put_str(&mut buf, s);
    }
    buf.extend_from_slice(&e.spawn.to_le_bytes());
    buf.extend_from_slice(&e.despawn.to_le_bytes());
    let life = e.despawn - e.spawn;
    for (ch, val) in ENT.split(' ').zip(&e.channels) {
        push_const(&mut buf, ch, life, *val);
    }
    // State count = 0 for S1 static entities; multi-entity, pts, text, and state expand in S2b.
    buf.extend_from_slice(&0_u32.to_le_bytes());
    Ok(sha256_hex(&buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::parse_sim_fcpxml;

    const FIX: &str = include_str!("../tests/fixtures/sim-skeleton/project.fcpxml");
    /// Independently computed from §8.4 byte layout on `sim-skeleton/project.fcpxml`.
    const EXPECTED: &str = include_str!("../tests/fixtures/sim-skeleton/expected-bake-digest.txt");

    #[test]
    fn opsd1_matches_independent_known_answer() {
        let p = parse_sim_fcpxml(FIX).expect("valid fixture");
        assert_eq!(p.bake_digest().expect("digest"), EXPECTED.trim());
        assert_eq!(bake_digest(&p).expect("fn digest"), EXPECTED.trim());
    }

    #[test]
    fn opsd1_excludes_provenance_keys() {
        let mut p = parse_sim_fcpxml(FIX).expect("valid fixture");
        let sha = "b".repeat(64);
        for (k, v) in [
            ("sim.crate", "other-crate"),
            ("sim_sha", sha.as_str()),
            ("sim.model", "other-model"),
            ("seed", "999"),
            ("params_sha256", sha.as_str()),
            ("tape_sha256", sha.as_str()),
            ("aprender_simbake_version", "9.9.9"),
            ("scene_ir_version", "9.9.9"),
            ("bake_host", "aarch64-macos"),
        ] {
            p.meta.insert(k.into(), v.into());
        }
        assert_eq!(
            p.bake_digest().expect("provenance ignored"),
            EXPECTED.trim()
        );
    }

    #[test]
    fn opsd1_tracks_semantic_header_camera_entity_and_refuses_invalid() {
        for edit in [
            (|q: &mut SimProject| {
                q.meta.insert("dt".into(), "2".into());
            }) as fn(&mut SimProject),
            |q| {
                q.meta.insert("k".into(), "2".into());
            },
            |q| {
                q.meta
                    .insert("camera.projection".into(), "orthographic".into());
            },
            |q| {
                q.meta.insert("shading".into(), "unlit".into());
            },
            |q| q.camera[2] = 6.0,
            |q| q.entity.channels[0] = 1.0,
            |q| (q.base.frames, q.entity.despawn) = (30, 30),
        ] {
            let mut q = parse_sim_fcpxml(FIX).expect("valid");
            edit(&mut q);
            assert_ne!(q.bake_digest().expect("semantic change"), EXPECTED.trim());
        }
        let mut bad = parse_sim_fcpxml(FIX).expect("valid");
        bad.camera[0] = f64::NAN;
        assert_eq!(bad.bake_digest().expect_err("nan").rule, "R-write");
        let mut bad_ent = parse_sim_fcpxml(FIX).expect("valid");
        bad_ent.entity.channels[0] = f64::INFINITY;
        assert_eq!(bad_ent.bake_digest().expect_err("inf").rule, "R-write");
        let mut bad_lanes = parse_sim_fcpxml(FIX).expect("valid");
        bad_lanes.lanes = 1;
        assert_eq!(bad_lanes.bake_digest().expect_err("lanes").rule, "D52");
        let mut bad_frames = parse_sim_fcpxml(FIX).expect("valid");
        bad_frames.base.frames = u64::from(u32::MAX) + 1;
        assert_eq!(bad_frames.bake_digest().expect_err("frames").rule, "R12");
    }
}
