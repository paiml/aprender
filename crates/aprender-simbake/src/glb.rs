//! Animated glTF 2.0 binary (`.glb`) view of a baked [`SimProject`].
//!
//! A view, not a second source of truth: glTF stores `f32`, so the FCPXML and its `OPSD1` digest
//! stay normative. A sphere's `scale` is read as its radius, a box's as its edge.

use crate::model::{refuse, Refusal};
use crate::sim::{validate, SimEntity, SimProject};
use serde_json::{Map, Number, Value};

/// Encoded file, and what it leaves out of the baked project.
#[derive(Debug, Clone, PartialEq)]
pub struct GlbOut {
    pub bytes: Vec<u8>,
    pub lossy: Vec<String>,
}

const FLOAT: u32 = 5126;
const RINGS: u32 = 16;
const SEGS: u32 = 32;

fn j_obj(entries: Vec<(&str, Value)>) -> Value {
    let mut map = Map::new();
    for (k, v) in entries {
        map.insert(k.to_string(), v);
    }
    Value::Object(map)
}

fn j_f64(v: f64) -> Value {
    Number::from_f64(v).map_or(Value::Null, Value::Number)
}

fn j_f32s(vals: &[f32]) -> Value {
    Value::Array(vals.iter().map(|&v| j_f64(f64::from(v))).collect())
}

fn j_f64s(vals: &[f64]) -> Value {
    Value::Array(vals.iter().copied().map(j_f64).collect())
}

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
            j_obj(vec![
                ("componentType", Value::from(FLOAT)),
                ("count", Value::from(rows.len())),
                ("type", Value::from(ty)),
                ("min", j_f32s(&lo)),
                ("max", j_f32s(&hi)),
            ]),
        )
    }

    fn indices(&mut self, idx: &[u16]) -> usize {
        let start = self.bin.len();
        for i in idx {
            self.bin.extend_from_slice(&i.to_le_bytes());
        }
        self.push(
            start,
            j_obj(vec![
                ("componentType", Value::from(5123u32)),
                ("count", Value::from(idx.len())),
                ("type", Value::from("SCALAR")),
            ]),
        )
    }

    fn push(&mut self, start: usize, mut acc: Value) -> usize {
        let len = self.bin.len() - start;
        self.views.push(j_obj(vec![
            ("buffer", Value::from(0usize)),
            ("byteOffset", Value::from(start)),
            ("byteLength", Value::from(len)),
        ]));
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
        if let Value::Object(ref mut map) = acc {
            map.insert("bufferView".into(), Value::from(self.views.len() - 1));
        }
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

/// Reads `N` channels from `at` as `f32` rows, refusing values that overflow `f32`.
fn rows<const N: usize>(ch: &[Vec<f64>], at: usize) -> Result<Vec<[f32; N]>, Refusal> {
    let frames = ch[at].len();
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut row = [0.0_f32; N];
        for (c, slot) in row.iter_mut().enumerate() {
            let v = ch[at + c][f] as f32;
            if !v.is_finite() {
                return refuse("GLB", "channel value overflows f32");
            }
            *slot = v;
        }
        out.push(row);
    }
    Ok(out)
}

struct TrackSpec<'a> {
    idx: usize,
    path: &'a str,
    first_frame: u32,
    interp: &'a str,
}

struct Anim {
    fps: f64,
    samplers: Vec<Value>,
    channels: Vec<Value>,
}

impl Anim {
    /// Sets `node[path]` to the first value and, if it changes, adds an animation channel.
    fn track<const N: usize>(
        &mut self,
        buf: &mut Buf,
        node: &mut Map<String, Value>,
        spec: TrackSpec<'_>,
        vals: &[[f32; N]],
    ) -> Result<(), Refusal> {
        node.insert(spec.path.to_string(), j_f32s(&vals[0]));
        if is_const(vals) {
            return Ok(());
        }
        let mut times = Vec::with_capacity(vals.len());
        for i in 0..vals.len() {
            let t = ((f64::from(spec.first_frame) + i as f64) / self.fps) as f32;
            if !t.is_finite() {
                return refuse("GLB", "animation timestamp overflows f32");
            }
            times.push([t]);
        }
        let input = buf.floats("SCALAR", &times);
        let output = buf.floats(if N == 4 { "VEC4" } else { "VEC3" }, vals);
        self.samplers.push(j_obj(vec![
            ("input", Value::from(input)),
            ("output", Value::from(output)),
            ("interpolation", Value::from(spec.interp)),
        ]));
        let target = j_obj(vec![
            ("node", Value::from(spec.idx)),
            ("path", Value::from(spec.path)),
        ]);
        self.channels.push(j_obj(vec![
            ("sampler", Value::from(self.samplers.len() - 1)),
            ("target", target),
        ]));
        Ok(())
    }
}

fn clamp_unit(vals: &[f64]) -> (Vec<f64>, bool) {
    let mut clamped = false;
    let out = vals
        .iter()
        .map(|&v| {
            let c = v.clamp(0.0, 1.0);
            if c.to_bits() != v.to_bits() {
                clamped = true;
            }
            c
        })
        .collect();
    (out, clamped)
}

fn material(e: &SimEntity, lossy: &mut Vec<String>) -> Value {
    let raw_c: Vec<f64> = (10..14).map(|i| e.channels[i][0]).collect();
    let raw_em: Vec<f64> = (14..17).map(|i| e.channels[i][0]).collect();
    if (10..17).any(|i| e.channels[i].iter().any(|v| *v != e.channels[i][0])) {
        lossy.push(format!(
            "{}: colour changes; only the first frame is kept",
            e.id
        ));
    }
    let (c, c_clamped) = clamp_unit(&raw_c);
    let (em, em_clamped) = clamp_unit(&raw_em);
    if c_clamped || em_clamped {
        lossy.push(format!("{}: colour clamped to [0, 1] for glTF 2.0", e.id));
    }
    let pbr = j_obj(vec![
        ("baseColorFactor", j_f64s(&c)),
        ("metallicFactor", j_f64(0.0)),
        ("roughnessFactor", j_f64(0.8)),
    ]);
    j_obj(vec![
        ("name", Value::from(e.id.as_str())),
        (
            "alphaMode",
            Value::from(if c[3] < 1.0 { "BLEND" } else { "OPAQUE" }),
        ),
        ("emissiveFactor", j_f64s(&em)),
        ("pbrMetallicRoughness", pbr),
    ])
}

fn camera(p: &SimProject, lossy: &mut Vec<String>) -> Value {
    let (lens, near, far) = (p.camera[7][0], p.camera[8][0], p.camera[9][0]);
    if (7..10).any(|i| p.camera[i].iter().any(|v| *v != p.camera[i][0])) {
        lossy.push("camera: lens changes; only the first frame is kept".into());
    }
    if p.meta["camera.projection"] == "perspective" {
        j_obj(vec![
            ("type", Value::from("perspective")),
            (
                "perspective",
                j_obj(vec![
                    ("yfov", j_f64(lens.to_radians())),
                    ("znear", j_f64(near)),
                    ("zfar", j_f64(far)),
                ]),
            ),
        ])
    } else {
        j_obj(vec![
            ("type", Value::from("orthographic")),
            (
                "orthographic",
                j_obj(vec![
                    ("xmag", j_f64(lens / 2.0)),
                    ("ymag", j_f64(lens / 2.0)),
                    ("znear", j_f64(near)),
                    ("zfar", j_f64(far)),
                ]),
            ),
        ])
    }
}

fn encode_entity_node(
    e: &SimEntity,
    frames: u32,
    node_idx: usize,
    mesh_idx: usize,
    buf: &mut Buf,
    anim: &mut Anim,
) -> Result<Value, Refusal> {
    let mut node = Map::new();
    node.insert("name".into(), Value::from(e.id.as_str()));
    node.insert("mesh".into(), Value::from(mesh_idx));
    let t = rows::<3>(&e.channels, 0)?;
    anim.track(
        buf,
        &mut node,
        TrackSpec {
            idx: node_idx,
            path: "translation",
            first_frame: e.spawn,
            interp: "LINEAR",
        },
        &t,
    )?;
    let r = rows::<4>(&e.channels, 3)?;
    anim.track(
        buf,
        &mut node,
        TrackSpec {
            idx: node_idx,
            path: "rotation",
            first_frame: e.spawn,
            interp: "LINEAR",
        },
        &r,
    )?;
    // glTF has no visibility, so an entity outside its lifetime is scaled to nothing.
    let s = rows::<3>(&e.channels, 7)?;
    if e.spawn == 0 && e.despawn == frames {
        anim.track(
            buf,
            &mut node,
            TrackSpec {
                idx: node_idx,
                path: "scale",
                first_frame: 0,
                interp: "LINEAR",
            },
            &s,
        )?;
    } else {
        let mut all = vec![[0.0_f32; 3]; frames as usize];
        all[e.spawn as usize..e.despawn as usize].copy_from_slice(&s);
        anim.track(
            buf,
            &mut node,
            TrackSpec {
                idx: node_idx,
                path: "scale",
                first_frame: 0,
                interp: "STEP",
            },
            &all,
        )?;
    }
    Ok(Value::Object(node))
}

fn pack_glb_container(doc: &Value, bin: &[u8]) -> Result<Vec<u8>, Refusal> {
    let mut text = serde_json::to_vec(doc).or_else(|e| refuse("GLB", e.to_string()))?;
    while text.len() % 4 != 0 {
        text.push(b' ');
    }
    let total = 12 + 8 + text.len() + 8 + bin.len();
    let total32 = u32::try_from(total).or_else(|_| refuse("GLB", "file over 4 GiB"))?;
    let mut bytes = Vec::with_capacity(total);
    bytes.extend_from_slice(b"glTF");
    bytes.extend_from_slice(&2_u32.to_le_bytes());
    bytes.extend_from_slice(&total32.to_le_bytes());
    for (kind, chunk) in [(b"JSON", text.as_slice()), (b"BIN\0", bin)] {
        bytes.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        bytes.extend_from_slice(kind);
        bytes.extend_from_slice(chunk);
    }
    Ok(bytes)
}

/// Encodes a baked project: one node for each entity, one camera, one `bake` animation.
///
/// # Errors
/// Returns [`Refusal`] if the project is invalid, overflows `f32`, or holds a primitive other than
/// a sphere or box.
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
        let prim = j_obj(vec![
            (
                "attributes",
                j_obj(vec![
                    ("POSITION", Value::from(pos)),
                    ("NORMAL", Value::from(nor)),
                ]),
            ),
            ("indices", Value::from(idx)),
            ("material", Value::from(materials.len() - 1)),
        ]);
        meshes.push(j_obj(vec![
            ("name", Value::from(e.id.as_str())),
            ("primitives", Value::Array(vec![prim])),
        ]));
        let node = encode_entity_node(
            e,
            frames,
            nodes.len(),
            meshes.len() - 1,
            &mut buf,
            &mut anim,
        )?;
        nodes.push(node);
    }

    let cam_idx = nodes.len();
    let mut cam_node = Map::new();
    cam_node.insert("name".into(), Value::from("camera"));
    cam_node.insert("camera".into(), Value::from(0usize));
    let ct = rows::<3>(&p.camera, 0)?;
    anim.track(
        &mut buf,
        &mut cam_node,
        TrackSpec {
            idx: cam_idx,
            path: "translation",
            first_frame: 0,
            interp: "LINEAR",
        },
        &ct,
    )?;
    let cr = rows::<4>(&p.camera, 3)?;
    anim.track(
        &mut buf,
        &mut cam_node,
        TrackSpec {
            idx: cam_idx,
            path: "rotation",
            first_frame: 0,
            interp: "LINEAR",
        },
        &cr,
    )?;
    nodes.push(Value::Object(cam_node));

    let scene_nodes: Vec<Value> = (0..nodes.len()).map(Value::from).collect();
    let asset = j_obj(vec![
        ("version", Value::from("2.0")),
        ("generator", Value::from("aprender-simbake")),
        (
            "extras",
            j_obj(vec![
                ("bake_digest", Value::from(p.bake_digest()?)),
                ("units", Value::from(p.meta["units"].as_str())),
                ("sim_model", Value::from(p.meta["sim.model"].as_str())),
                ("seed", Value::from(p.meta["seed"].as_str())),
            ]),
        ),
    ]);
    let mut doc = Map::new();
    doc.insert("asset".into(), asset);
    doc.insert("scene".into(), Value::from(0usize));
    doc.insert(
        "scenes".into(),
        Value::Array(vec![j_obj(vec![
            ("name", Value::from(p.base.id.as_str())),
            ("nodes", Value::Array(scene_nodes)),
        ])]),
    );
    doc.insert("nodes".into(), Value::Array(nodes));
    doc.insert("meshes".into(), Value::Array(meshes));
    doc.insert("materials".into(), Value::Array(materials));
    doc.insert("cameras".into(), Value::Array(vec![camera(p, &mut lossy)]));
    doc.insert("accessors".into(), Value::Array(buf.accs));
    doc.insert("bufferViews".into(), Value::Array(buf.views));
    doc.insert(
        "buffers".into(),
        Value::Array(vec![j_obj(vec![(
            "byteLength",
            Value::from(buf.bin.len()),
        )])]),
    );
    // glTF refuses an animation with no channels.
    if !anim.channels.is_empty() {
        doc.insert(
            "animations".into(),
            Value::Array(vec![j_obj(vec![
                ("name", Value::from("bake")),
                ("samplers", Value::Array(anim.samplers)),
                ("channels", Value::Array(anim.channels)),
            ])]),
        );
    }

    let bytes = pack_glb_container(&Value::Object(doc), &buf.bin)?;
    Ok(GlbOut { bytes, lossy })
}
