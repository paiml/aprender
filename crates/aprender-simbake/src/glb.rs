//! Animated glTF 2.0 binary (`.glb`) view of a baked [`SimProject`].
//!
//! A view, not a second source of truth: glTF stores `f32`, so the FCPXML and its `OPSD1` digest
//! stay normative. A sphere's `scale` is read as its radius, a box's as its edge.
// `serde_json::json!` expands to an `unwrap` that cannot fail on these values.
#![allow(clippy::disallowed_methods)]
use crate::model::{refuse, Refusal};
use crate::sim::{validate, SimEntity, SimProject};
use serde_json::{json, Value};

/// Encoded file, and what it leaves out of the baked project.
#[derive(Debug, Clone, PartialEq)]
pub struct GlbOut {
    pub bytes: Vec<u8>,
    pub lossy: Vec<String>,
}

const FLOAT: u32 = 5126;
const RINGS: u32 = 16;
const SEGS: u32 = 32;

#[derive(Default)]
struct Buf {
    bin: Vec<u8>,
    views: Vec<Value>,
    accs: Vec<Value>,
}

impl Buf {
    /// Appends rows of `f32`, with the min and max that glTF needs for times and positions.
    fn floats<const N: usize>(&mut self, ty: &str, rows: &[[f32; N]]) -> usize {
        let (mut lo, mut hi) = ([f32::INFINITY; N], [f32::NEG_INFINITY; N]);
        let start = self.bin.len();
        for row in rows {
            for (i, v) in row.iter().enumerate() {
                lo[i] = lo[i].min(*v);
                hi[i] = hi[i].max(*v);
                self.bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        self.push(
            start,
            json!({"componentType": FLOAT, "count": rows.len(), "type": ty,
                   "min": lo.to_vec(), "max": hi.to_vec()}),
        )
    }
    fn indices(&mut self, idx: &[u16]) -> usize {
        let start = self.bin.len();
        for i in idx {
            self.bin.extend_from_slice(&i.to_le_bytes());
        }
        self.push(
            start,
            json!({"componentType": 5123, "count": idx.len(), "type": "SCALAR"}),
        )
    }
    fn push(&mut self, start: usize, mut acc: Value) -> usize {
        self.views
            .push(json!({"buffer": 0, "byteOffset": start, "byteLength": self.bin.len() - start}));
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
        acc["bufferView"] = json!(self.views.len() - 1);
        self.accs.push(acc);
        self.accs.len() - 1
    }
}

type Mesh = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u16>);

fn sphere() -> Mesh {
    use std::f32::consts::{PI, TAU};
    let (mut pos, mut idx) = (vec![], vec![]);
    for r in 0..=RINGS {
        let (sp, cp) = (PI * r as f32 / RINGS as f32).sin_cos();
        for s in 0..=SEGS {
            let (st, ct) = (TAU * s as f32 / SEGS as f32).sin_cos();
            pos.push([sp * ct, cp, -sp * st]);
        }
    }
    let row = SEGS + 1;
    for r in 0..RINGS {
        for s in 0..SEGS {
            let (a, b) = (r * row + s, (r + 1) * row + s);
            // At a pole one of the two triangles has no area, so it is left out.
            if r > 0 {
                idx.extend([a, b, a + 1].map(|i| i as u16));
            }
            if r + 1 < RINGS {
                idx.extend([a + 1, b, b + 1].map(|i| i as u16));
            }
        }
    }
    (pos.clone(), pos, idx)
}

fn cube() -> Mesh {
    let (mut pos, mut nor, mut idx) = (vec![], vec![], vec![]);
    for axis in 0..3 {
        for sign in [-1.0_f32, 1.0] {
            let base = pos.len() as u16;
            for (u, v) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
                let (mut p, mut n) = ([0.0_f32; 3], [0.0_f32; 3]);
                p[axis] = 0.5 * sign;
                p[(axis + 1) % 3] = u * sign;
                p[(axis + 2) % 3] = v;
                n[axis] = sign;
                pos.push(p);
                nor.push(n);
            }
            idx.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
        }
    }
    (pos, nor, idx)
}

fn is_const<const N: usize>(rows: &[[f32; N]]) -> bool {
    rows.iter().all(|r| {
        r.iter()
            .zip(&rows[0])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    })
}

/// Reads `N` channels from `at` as rows, one for each frame of the lifetime.
fn rows<const N: usize>(ch: &[Vec<f64>], at: usize) -> Vec<[f32; N]> {
    (0..ch[at].len())
        .map(|f| std::array::from_fn(|c| ch[at + c][f] as f32))
        .collect()
}

struct Anim {
    fps: f64,
    samplers: Vec<Value>,
    channels: Vec<Value>,
}

impl Anim {
    /// Sets `node[path]` to the first value and, if it changes, adds an animation channel.
    #[allow(clippy::too_many_arguments)]
    fn track<const N: usize>(
        &mut self,
        buf: &mut Buf,
        node: &mut Value,
        idx: usize,
        path: &str,
        first_frame: u32,
        vals: &[[f32; N]],
        interp: &str,
    ) {
        node[path] = json!(vals[0].to_vec());
        if is_const(vals) {
            return;
        }
        let times: Vec<[f32; 1]> = (0..vals.len())
            .map(|i| [((f64::from(first_frame) + i as f64) / self.fps) as f32])
            .collect();
        let input = buf.floats("SCALAR", &times);
        let output = buf.floats(if N == 4 { "VEC4" } else { "VEC3" }, vals);
        self.samplers
            .push(json!({"input": input, "output": output, "interpolation": interp}));
        self.channels.push(
            json!({"sampler": self.samplers.len() - 1, "target": {"node": idx, "path": path}}),
        );
    }
}

fn material(e: &SimEntity, lossy: &mut Vec<String>) -> Value {
    let c: Vec<f64> = (10..14).map(|i| e.channels[i][0]).collect();
    let em: Vec<f64> = (14..17).map(|i| e.channels[i][0]).collect();
    if (10..17).any(|i| e.channels[i].iter().any(|v| *v != e.channels[i][0])) {
        lossy.push(format!(
            "{}: colour changes; only the first frame is kept",
            e.id
        ));
    }
    json!({
        "name": e.id,
        "alphaMode": if c[3] < 1.0 { "BLEND" } else { "OPAQUE" },
        "emissiveFactor": em,
        "pbrMetallicRoughness": {"baseColorFactor": c, "metallicFactor": 0.0, "roughnessFactor": 0.8}
    })
}

fn camera(p: &SimProject, lossy: &mut Vec<String>) -> Value {
    let (lens, near, far) = (p.camera[7][0], p.camera[8][0], p.camera[9][0]);
    if (7..10).any(|i| p.camera[i].iter().any(|v| *v != p.camera[i][0])) {
        lossy.push("camera: lens changes; only the first frame is kept".into());
    }
    if p.meta["camera.projection"] == "perspective" {
        json!({"type": "perspective", "perspective":
            {"yfov": lens.to_radians(), "znear": near, "zfar": far}})
    } else {
        json!({"type": "orthographic", "orthographic":
            {"xmag": lens / 2.0, "ymag": lens / 2.0, "znear": near, "zfar": far}})
    }
}

/// Encodes a baked project: one node for each entity, one camera, one `bake` animation.
///
/// # Errors
/// Returns [`Refusal`] if the project is invalid, or holds a primitive other than a sphere or box.
pub fn write(p: &SimProject) -> Result<GlbOut, Refusal> {
    validate(p)?;
    let (mut buf, mut lossy) = (Buf::default(), vec![]);
    let mut anim = Anim {
        fps: f64::from(p.base.fps.num) / f64::from(p.base.fps.den),
        samplers: vec![],
        channels: vec![],
    };
    let frames = p.base.frames as u32;
    let (mut nodes, mut meshes, mut materials) = (vec![], vec![], vec![]);
    let mut shapes = std::collections::BTreeMap::new();
    for e in &p.entities {
        if !shapes.contains_key(e.kind.as_str()) {
            let (pos, nor, idx) = match e.kind.as_str() {
                "sphere" => sphere(),
                "box" => cube(),
                k => return refuse("GLB", format!("{}: {k} has no glTF mesh yet", e.id)),
            };
            let acc = [
                buf.floats("VEC3", &pos),
                buf.floats("VEC3", &nor),
                buf.indices(&idx),
            ];
            shapes.insert(e.kind.as_str(), acc);
        }
        let [pos, nor, idx] = shapes[e.kind.as_str()];
        materials.push(material(e, &mut lossy));
        meshes.push(json!({"name": e.id, "primitives": [{
            "attributes": {"POSITION": pos, "NORMAL": nor},
            "indices": idx, "material": materials.len() - 1}]}));
        let i = nodes.len();
        let mut node = json!({"name": e.id, "mesh": meshes.len() - 1});
        let t = rows::<3>(&e.channels, 0);
        anim.track(&mut buf, &mut node, i, "translation", e.spawn, &t, "LINEAR");
        let r = rows::<4>(&e.channels, 3);
        anim.track(&mut buf, &mut node, i, "rotation", e.spawn, &r, "LINEAR");
        // glTF has no visibility, so an entity outside its lifetime is scaled to nothing.
        let s = rows::<3>(&e.channels, 7);
        if e.spawn == 0 && e.despawn == frames {
            anim.track(&mut buf, &mut node, i, "scale", 0, &s, "LINEAR");
        } else {
            let mut all = vec![[0.0_f32; 3]; frames as usize];
            all[e.spawn as usize..e.despawn as usize].copy_from_slice(&s);
            anim.track(&mut buf, &mut node, i, "scale", 0, &all, "STEP");
        }
        nodes.push(node);
    }
    let i = nodes.len();
    let mut node = json!({"name": "camera", "camera": 0});
    let t = rows::<3>(&p.camera, 0);
    anim.track(&mut buf, &mut node, i, "translation", 0, &t, "LINEAR");
    let r = rows::<4>(&p.camera, 3);
    anim.track(&mut buf, &mut node, i, "rotation", 0, &r, "LINEAR");
    nodes.push(node);

    let mut doc = json!({
        "asset": {"version": "2.0", "generator": "aprender-simbake",
            "extras": {"bake_digest": p.bake_digest()?, "units": p.meta["units"],
                "sim_model": p.meta["sim.model"], "seed": p.meta["seed"]}},
        "scene": 0,
        "scenes": [{"name": p.base.id, "nodes": (0..nodes.len()).collect::<Vec<_>>()}],
        "nodes": nodes, "meshes": meshes, "materials": materials,
        "cameras": [camera(p, &mut lossy)],
        "accessors": buf.accs, "bufferViews": buf.views,
        "buffers": [{"byteLength": buf.bin.len()}]
    });
    // glTF refuses an animation with no channels.
    if !anim.channels.is_empty() {
        doc["animations"] =
            json!([{"name": "bake", "samplers": anim.samplers, "channels": anim.channels}]);
    }
    let mut text = serde_json::to_vec(&doc).or_else(|e| refuse("GLB", e.to_string()))?;
    while text.len() % 4 != 0 {
        text.push(b' ');
    }
    let total = 12 + 8 + text.len() + 8 + buf.bin.len();
    let total32 = u32::try_from(total).or_else(|_| refuse("GLB", "file over 4 GiB"))?;
    let mut bytes = Vec::with_capacity(total);
    bytes.extend_from_slice(b"glTF");
    bytes.extend_from_slice(&2_u32.to_le_bytes());
    bytes.extend_from_slice(&total32.to_le_bytes());
    for (kind, chunk) in [(b"JSON", &text), (b"BIN\0", &buf.bin)] {
        bytes.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        bytes.extend_from_slice(kind);
        bytes.extend_from_slice(chunk);
    }
    Ok(GlbOut { bytes, lossy })
}
