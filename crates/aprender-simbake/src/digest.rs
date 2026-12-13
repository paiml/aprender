//! SIMBAKE S2a: normative OPSD1 bake/scene digest (SIMBAKE-001 §8.4).

use crate::blob::sha256_hex;
use crate::model::Refusal;
use crate::sim::{validate, SimProject, StateTrack, CAM, ENT};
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

fn push_track(buf: &mut Vec<u8>, ch: &str, vals: &[f64]) {
    put_str(buf, ch);
    buf.extend_from_slice(&u32::try_from(vals.len()).expect("u32").to_le_bytes());
    for v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

/// Computes the normative `OPSD1` bake digest for a validated [`SimProject`] (§8.4).
///
/// # Errors
/// Returns [`Refusal`] if project validation fails or `frames` exceeds `u32`.
pub fn bake_digest(p: &SimProject) -> Result<String, Refusal> {
    validate(p)?;
    let _frames = u32::try_from(p.base.frames).map_err(|_| Refusal {
        rule: "R12",
        detail: "frames exceeds u32".into(),
    })?;
    let u4 = |n: usize| u32::try_from(n).expect("u32").to_le_bytes();
    let mut buf = Vec::from(&b"OPSD1\0"[..]);
    buf.extend_from_slice(&Sha256::digest(p.base.digest_stream()));
    for key in SEMANTIC_HDR {
        put_str(&mut buf, &p.meta[key]);
    }
    for (c, v) in CAM.split(' ').zip(&p.camera) {
        push_track(&mut buf, c, v);
    }
    let mut ents: Vec<_> = p.entities.iter().collect();
    ents.sort_by(|a, b| a.id.as_bytes().cmp(b.id.as_bytes()));
    buf.extend_from_slice(&u4(ents.len()));
    for e in ents {
        for s in [&e.id, &e.kind, &e.look, &e.shading] {
            put_str(&mut buf, s);
        }
        buf.extend_from_slice(&e.spawn.to_le_bytes());
        buf.extend_from_slice(&e.despawn.to_le_bytes());
        for (c, v) in ENT.split(' ').zip(&e.channels) {
            push_track(&mut buf, c, v);
        }
        for fp in e.pts.iter().flatten() {
            buf.extend_from_slice(&u4(fp.len()));
            fp.iter()
                .flatten()
                .for_each(|c| buf.extend_from_slice(&c.to_le_bytes()));
        }
        e.text.iter().flatten().for_each(|t| put_str(&mut buf, t));
        buf.extend_from_slice(&u4(e.state.len()));
        for (k, tr) in &e.state {
            put_str(&mut buf, k);
            match tr {
                StateTrack::Numeric(v) => {
                    buf.push(1);
                    for x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                StateTrack::Text(v) => {
                    buf.push(2);
                    for s in v {
                        put_str(&mut buf, s);
                    }
                }
            }
        }
    }
    Ok(sha256_hex(&buf))
}
