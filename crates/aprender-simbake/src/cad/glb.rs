//! Pure-Rust glTF 2.0 binary (`.glb`) reader and deterministic writer.

use crate::cad::math::{
    mat4_decompose_trs, quat_normalize, v3_cross, v3_normalize, v3_sub, QUAT_ID,
};
use crate::cad::{
    AnimChannel, AnimInterpolation, AnimPath, AnimationClip, CanonicalMesh, CanonicalScene,
    EmbeddedTexture, MeshInstance, PbrMaterial,
};
use crate::model::{refuse, Refusal};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use serde_json::{Map, Number, Value};
use std::collections::BTreeMap;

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

fn j_f64s(vals: &[f64]) -> Value {
    Value::Array(vals.iter().copied().map(j_f64).collect())
}

fn j_usizes(vals: &[usize]) -> Value {
    Value::Array(vals.iter().copied().map(Value::from).collect())
}

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const COMP_U8: u32 = 5121;
const COMP_U16: u32 = 5123;
const COMP_U32: u32 = 5125;
const COMP_F32: u32 = 5126;

const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;

/// Serialize a single [`CanonicalMesh`] into a deterministic glTF 2.0 `.glb` binary.
pub fn write_mesh_glb(mesh: &CanonicalMesh) -> Result<Vec<u8>, Refusal> {
    let scene = CanonicalScene {
        name: mesh.slug.clone(),
        meshes: vec![mesh.clone()],
        instances: vec![MeshInstance {
            id: mesh.slug.clone(),
            name: mesh.slug.clone(),
            mesh_index: Some(0),
            translation: [0.0, 0.0, 0.0],
            rotation: QUAT_ID,
            scale: [1.0, 1.0, 1.0],
            color: [
                f64::from(mesh.material.base_color[0]),
                f64::from(mesh.material.base_color[1]),
                f64::from(mesh.material.base_color[2]),
                f64::from(mesh.material.base_color[3]),
            ],
            parent: None,
        }],
        animations: Vec::new(),
        source_units_m: 1.0,
        source_up_z: false,
        warnings: Vec::new(),
    };
    write_scene_glb(&scene, None, None)
}

/// Serialize a full [`CanonicalScene`] (nodes, meshes, PBR materials, animations, and optional
/// root-velocity translation keyframes) into a deterministic glTF 2.0 `.glb` binary.
pub fn write_scene_glb(
    scene: &CanonicalScene,
    root_velocity: Option<[f64; 3]>,
    duration_override_s: Option<f64>,
) -> Result<Vec<u8>, Refusal> {
    let mut w = GlbBuilder::new();
    let mut gltf_materials = Vec::with_capacity(scene.meshes.len());
    let mut gltf_meshes = Vec::with_capacity(scene.meshes.len());

    for (mi, mesh) in scene.meshes.iter().enumerate() {
        let mat_idx = w.push_material(&mesh.material);
        gltf_materials.push(mat_idx);
        let mesh_json = w.push_mesh(mesh, mat_idx, mi)?;
        gltf_meshes.push(mesh_json);
    }

    let (gltf_nodes, root_nodes, extra_root) =
        build_node_hierarchy(&scene.instances, root_velocity);
    let gltf_anims = w.push_animations(
        &scene.animations,
        extra_root,
        root_velocity,
        duration_override_s,
    )?;

    w.finish(gltf_meshes, gltf_nodes, root_nodes, gltf_anims)
}

struct GlbBuilder {
    bin: Vec<u8>,
    buffer_views: Vec<Value>,
    accessors: Vec<Value>,
    materials: Vec<Value>,
    textures: Vec<Value>,
    images: Vec<Value>,
    samplers: Vec<Value>,
}

impl GlbBuilder {
    fn new() -> Self {
        Self {
            bin: Vec::new(),
            buffer_views: Vec::new(),
            accessors: Vec::new(),
            materials: Vec::new(),
            textures: Vec::new(),
            images: Vec::new(),
            samplers: Vec::new(),
        }
    }

    fn align4(&mut self) {
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
    }

    fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        self.align4();
        let offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        let idx = self.buffer_views.len();
        let mut obj = Map::new();
        obj.insert("buffer".into(), Value::from(0usize));
        obj.insert("byteLength".into(), Value::from(bytes.len()));
        obj.insert("byteOffset".into(), Value::from(offset));
        if let Some(t) = target {
            obj.insert("target".into(), Value::from(t));
        }
        self.buffer_views.push(Value::Object(obj));
        idx
    }

    fn push_accessor(
        &mut self,
        view: usize,
        comp: u32,
        count: usize,
        kind: &str,
        bounds: Option<(Vec<f64>, Vec<f64>)>,
    ) -> usize {
        let idx = self.accessors.len();
        let mut obj = Map::new();
        obj.insert("bufferView".into(), Value::from(view));
        obj.insert("componentType".into(), Value::from(comp));
        obj.insert("count".into(), Value::from(count));
        obj.insert("type".into(), Value::from(kind));
        if let Some((min_v, max_v)) = bounds {
            obj.insert("max".into(), j_f64s(&max_v));
            obj.insert("min".into(), j_f64s(&min_v));
        }
        self.accessors.push(Value::Object(obj));
        idx
    }

    fn push_material(&mut self, mat: &PbrMaterial) -> usize {
        let idx = self.materials.len();
        let mut pbr = Map::new();
        pbr.insert(
            "baseColorFactor".into(),
            j_f64s(&[
                f64::from(mat.base_color[0]),
                f64::from(mat.base_color[1]),
                f64::from(mat.base_color[2]),
                f64::from(mat.base_color[3]),
            ]),
        );
        pbr.insert("metallicFactor".into(), j_f64(f64::from(mat.metallic)));
        pbr.insert("roughnessFactor".into(), j_f64(f64::from(mat.roughness)));

        if let Some(tex) = &mat.base_color_texture {
            let bv = self.push_view(&tex.bytes, None);
            let img_idx = self.images.len();
            self.images.push(j_obj(vec![
                ("bufferView", Value::from(bv)),
                ("mimeType", Value::from(tex.mime_type.as_str())),
            ]));
            if self.samplers.is_empty() {
                self.samplers.push(j_obj(vec![
                    ("magFilter", Value::from(9729u32)),
                    ("minFilter", Value::from(9987u32)),
                    ("wrapS", Value::from(10497u32)),
                    ("wrapT", Value::from(10497u32)),
                ]));
            }
            let tex_idx = self.textures.len();
            self.textures.push(j_obj(vec![
                ("sampler", Value::from(0usize)),
                ("source", Value::from(img_idx)),
            ]));
            pbr.insert(
                "baseColorTexture".into(),
                j_obj(vec![("index", Value::from(tex_idx))]),
            );
        }

        let mut obj = Map::new();
        obj.insert("name".into(), Value::from(mat.name.as_str()));
        obj.insert("pbrMetallicRoughness".into(), Value::Object(pbr));
        if mat.base_color[3] < 0.999 {
            obj.insert("alphaMode".into(), Value::from("BLEND"));
        }
        self.materials.push(Value::Object(obj));
        idx
    }

    fn push_mesh(
        &mut self,
        mesh: &CanonicalMesh,
        mat_idx: usize,
        mi: usize,
    ) -> Result<Value, Refusal> {
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            return refuse("CAD-INVALID", format!("empty mesh {}", mesh.slug));
        }
        if mesh.normals.len() != mesh.positions.len() {
            return refuse(
                "CAD-INVALID",
                format!("normal count mismatch in {}", mesh.slug),
            );
        }

        let pos_acc = self.push_positions(&mesh.positions)?;
        let norm_acc = self.push_normals(&mesh.normals)?;
        let mut attrs = Map::new();
        attrs.insert("NORMAL".into(), Value::from(norm_acc));
        attrs.insert("POSITION".into(), Value::from(pos_acc));

        if let Some(uvs) = &mesh.texcoords {
            if uvs.len() == mesh.positions.len() {
                let uv_acc = self.push_texcoords(uvs)?;
                attrs.insert("TEXCOORD_0".into(), Value::from(uv_acc));
            }
        }
        let idx_acc = self.push_indices(&mesh.indices);

        let name = if mesh.slug.is_empty() {
            format!("mesh_{mi}")
        } else {
            mesh.slug.clone()
        };
        let prim = j_obj(vec![
            ("attributes", Value::Object(attrs)),
            ("indices", Value::from(idx_acc)),
            ("material", Value::from(mat_idx)),
            ("mode", Value::from(4u32)),
        ]);
        Ok(j_obj(vec![
            ("name", Value::from(name)),
            ("primitives", Value::Array(vec![prim])),
        ]))
    }

    fn push_positions(&mut self, positions: &[[f32; 3]]) -> Result<usize, Refusal> {
        let mut min_p = [f64::INFINITY; 3];
        let mut max_p = [f64::NEG_INFINITY; 3];
        let mut pos_bytes = Vec::with_capacity(positions.len() * 12);
        for &p in positions {
            for k in 0..3 {
                let v = f64::from(p[k]);
                if !v.is_finite() {
                    return refuse("R-write", "non-finite position");
                }
                min_p[k] = min_p[k].min(v);
                max_p[k] = max_p[k].max(v);
                pos_bytes.extend_from_slice(&p[k].to_le_bytes());
            }
        }
        let pos_bv = self.push_view(&pos_bytes, Some(TARGET_ARRAY_BUFFER));
        Ok(self.push_accessor(
            pos_bv,
            COMP_F32,
            positions.len(),
            "VEC3",
            Some((min_p.to_vec(), max_p.to_vec())),
        ))
    }

    fn push_normals(&mut self, normals: &[[f32; 3]]) -> Result<usize, Refusal> {
        let mut norm_bytes = Vec::with_capacity(normals.len() * 12);
        for &n in normals {
            for c in n {
                if !c.is_finite() {
                    return refuse("R-write", "non-finite normal");
                }
                norm_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let norm_bv = self.push_view(&norm_bytes, Some(TARGET_ARRAY_BUFFER));
        Ok(self.push_accessor(norm_bv, COMP_F32, normals.len(), "VEC3", None))
    }

    fn push_texcoords(&mut self, uvs: &[[f32; 2]]) -> Result<usize, Refusal> {
        let mut uv_bytes = Vec::with_capacity(uvs.len() * 8);
        for &uv in uvs {
            for c in uv {
                if !c.is_finite() {
                    return refuse("R-write", "non-finite texcoord");
                }
                uv_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let uv_bv = self.push_view(&uv_bytes, Some(TARGET_ARRAY_BUFFER));
        Ok(self.push_accessor(uv_bv, COMP_F32, uvs.len(), "VEC2", None))
    }

    fn push_indices(&mut self, indices: &[u32]) -> usize {
        let max_idx = indices.iter().copied().max().unwrap_or(0);
        // glTF 2.0 §3.7.2.1 reserves 0xFFFF (65535) for primitive restart in UNSIGNED_SHORT.
        let (idx_comp, idx_bytes) = if max_idx < u32::from(u16::MAX) {
            let mut b = Vec::with_capacity(indices.len() * 2);
            for &i in indices {
                b.extend_from_slice(&(i as u16).to_le_bytes());
            }
            (COMP_U16, b)
        } else {
            let mut b = Vec::with_capacity(indices.len() * 4);
            for &i in indices {
                b.extend_from_slice(&i.to_le_bytes());
            }
            (COMP_U32, b)
        };
        let idx_bv = self.push_view(&idx_bytes, Some(TARGET_ELEMENT_ARRAY_BUFFER));
        self.push_accessor(idx_bv, idx_comp, indices.len(), "SCALAR", None)
    }

    fn push_animations(
        &mut self,
        animations: &[AnimationClip],
        extra_root: Option<usize>,
        root_velocity: Option<[f64; 3]>,
        duration_override_s: Option<f64>,
    ) -> Result<Vec<Value>, Refusal> {
        let mut out = Vec::new();
        for clip in animations {
            let mut channels = Vec::with_capacity(clip.channels.len() + 1);
            let mut sampler_objs = Vec::with_capacity(clip.channels.len() + 1);
            for ch in &clip.channels {
                let (in_acc, out_acc) = self.push_anim_accessors(ch)?;
                let s_idx = sampler_objs.len();
                sampler_objs.push(j_obj(vec![
                    ("input", Value::from(in_acc)),
                    ("interpolation", Value::from(ch.interpolation.as_gltf_str())),
                    ("output", Value::from(out_acc)),
                ]));
                channels.push(j_obj(vec![
                    ("sampler", Value::from(s_idx)),
                    (
                        "target",
                        j_obj(vec![
                            ("node", Value::from(ch.target_node)),
                            ("path", Value::from(ch.path.as_gltf_str())),
                        ]),
                    ),
                ]));
            }
            if let (Some(root_idx), Some(vel)) = (extra_root, root_velocity) {
                let dur = duration_override_s.unwrap_or(clip.duration_s).max(1e-6);
                let root_ch = AnimChannel {
                    target_node: root_idx,
                    path: AnimPath::Translation,
                    interpolation: AnimInterpolation::Linear,
                    times: vec![0.0, dur as f32],
                    values: vec![
                        0.0,
                        0.0,
                        0.0,
                        (vel[0] * dur) as f32,
                        (vel[1] * dur) as f32,
                        (vel[2] * dur) as f32,
                    ],
                };
                let (in_acc, out_acc) = self.push_anim_accessors(&root_ch)?;
                let s_idx = sampler_objs.len();
                sampler_objs.push(j_obj(vec![
                    ("input", Value::from(in_acc)),
                    ("interpolation", Value::from("LINEAR")),
                    ("output", Value::from(out_acc)),
                ]));
                channels.push(j_obj(vec![
                    ("sampler", Value::from(s_idx)),
                    (
                        "target",
                        j_obj(vec![
                            ("node", Value::from(root_idx)),
                            ("path", Value::from("translation")),
                        ]),
                    ),
                ]));
            }
            out.push(j_obj(vec![
                ("channels", Value::Array(channels)),
                ("name", Value::from(clip.name.as_str())),
                ("samplers", Value::Array(sampler_objs)),
            ]));
        }

        // If no clip existed but root_velocity was requested, synthesize a root_motion clip.
        if animations.is_empty() {
            if let (Some(root_idx), Some(vel)) = (extra_root, root_velocity) {
                let dur = duration_override_s.unwrap_or(1.0).max(1e-6);
                let root_ch = AnimChannel {
                    target_node: root_idx,
                    path: AnimPath::Translation,
                    interpolation: AnimInterpolation::Linear,
                    times: vec![0.0, dur as f32],
                    values: vec![
                        0.0,
                        0.0,
                        0.0,
                        (vel[0] * dur) as f32,
                        (vel[1] * dur) as f32,
                        (vel[2] * dur) as f32,
                    ],
                };
                let (in_acc, out_acc) = self.push_anim_accessors(&root_ch)?;
                out.push(j_obj(vec![
                    (
                        "channels",
                        Value::Array(vec![j_obj(vec![
                            ("sampler", Value::from(0usize)),
                            (
                                "target",
                                j_obj(vec![
                                    ("node", Value::from(root_idx)),
                                    ("path", Value::from("translation")),
                                ]),
                            ),
                        ])]),
                    ),
                    ("name", Value::from("root_motion")),
                    (
                        "samplers",
                        Value::Array(vec![j_obj(vec![
                            ("input", Value::from(in_acc)),
                            ("interpolation", Value::from("LINEAR")),
                            ("output", Value::from(out_acc)),
                        ])]),
                    ),
                ]));
            }
        }
        Ok(out)
    }

    fn push_anim_accessors(&mut self, ch: &AnimChannel) -> Result<(usize, usize), Refusal> {
        if ch.times.is_empty() {
            return refuse("CAD-INVALID", "empty animation channel");
        }
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        let mut t_bytes = Vec::with_capacity(ch.times.len() * 4);
        for &t in &ch.times {
            let td = f64::from(t);
            if !td.is_finite() {
                return refuse("R-write", "non-finite animation time");
            }
            t_min = t_min.min(td);
            t_max = t_max.max(td);
            t_bytes.extend_from_slice(&t.to_le_bytes());
        }
        let t_bv = self.push_view(&t_bytes, None);
        let in_acc = self.push_accessor(
            t_bv,
            COMP_F32,
            ch.times.len(),
            "SCALAR",
            Some((vec![t_min], vec![t_max])),
        );

        let mut v_bytes = Vec::with_capacity(ch.values.len() * 4);
        for &v in &ch.values {
            if !v.is_finite() {
                return refuse("R-write", "non-finite animation value");
            }
            v_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let v_bv = self.push_view(&v_bytes, None);
        let (acc_type, comps) = match ch.path {
            AnimPath::Translation | AnimPath::Scale => ("VEC3", 3usize),
            AnimPath::Rotation => ("VEC4", 4usize),
        };
        let out_acc = self.push_accessor(v_bv, COMP_F32, ch.values.len() / comps, acc_type, None);
        Ok((in_acc, out_acc))
    }

    fn finish(
        mut self,
        meshes: Vec<Value>,
        nodes: Vec<Value>,
        root_nodes: Vec<usize>,
        animations: Vec<Value>,
    ) -> Result<Vec<u8>, Refusal> {
        self.align4();
        let mut doc = Map::new();
        doc.insert("accessors".into(), Value::Array(self.accessors));
        if !animations.is_empty() {
            doc.insert("animations".into(), Value::Array(animations));
        }
        doc.insert(
            "asset".into(),
            j_obj(vec![
                (
                    "generator",
                    Value::from(concat!("aprender-simbake ", env!("CARGO_PKG_VERSION"))),
                ),
                ("version", Value::from("2.0")),
            ]),
        );
        doc.insert("bufferViews".into(), Value::Array(self.buffer_views));
        doc.insert(
            "buffers".into(),
            Value::Array(vec![j_obj(vec![(
                "byteLength",
                Value::from(self.bin.len()),
            )])]),
        );
        if !self.images.is_empty() {
            doc.insert("images".into(), Value::Array(self.images));
        }
        if !self.materials.is_empty() {
            doc.insert("materials".into(), Value::Array(self.materials));
        }
        doc.insert("meshes".into(), Value::Array(meshes));
        doc.insert("nodes".into(), Value::Array(nodes));
        if !self.samplers.is_empty() {
            doc.insert("samplers".into(), Value::Array(self.samplers));
        }
        doc.insert("scene".into(), Value::from(0usize));
        doc.insert(
            "scenes".into(),
            Value::Array(vec![j_obj(vec![("nodes", j_usizes(&root_nodes))])]),
        );
        if !self.textures.is_empty() {
            doc.insert("textures".into(), Value::Array(self.textures));
        }

        let canonical = canonicalize_json(Value::Object(doc));
        let mut json_bytes = serde_json::to_vec(&canonical).map_err(|e| Refusal {
            rule: "CAD-INVALID",
            detail: format!("glb json serialize: {e}"),
        })?;
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(0x20);
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + self.bin.len();
        let total_u32 = u32::try_from(total_len).map_err(|_| Refusal {
            rule: "CAD-INVALID",
            detail: "glb exceeds 4 GiB".into(),
        })?;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&GLB_VERSION.to_le_bytes());
        out.extend_from_slice(&total_u32.to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(self.bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&self.bin);
        Ok(out)
    }
}

fn build_node_hierarchy(
    instances: &[MeshInstance],
    root_velocity: Option<[f64; 3]>,
) -> (Vec<Value>, Vec<usize>, Option<usize>) {
    let mut children_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut roots = Vec::new();
    for (idx, inst) in instances.iter().enumerate() {
        if let Some(p) = inst.parent {
            children_map.entry(p).or_default().push(idx);
        } else {
            roots.push(idx);
        }
    }

    let mut nodes: Vec<Value> = instances
        .iter()
        .enumerate()
        .map(|(idx, inst)| node_to_json(inst, children_map.get(&idx)))
        .collect();

    let has_vel = root_velocity.is_some_and(|v| v.iter().any(|&c| c.abs() > 1e-12));
    if has_vel {
        let wrapper_idx = nodes.len();
        nodes.push(j_obj(vec![
            ("children", j_usizes(&roots)),
            ("name", Value::from("root_motion")),
        ]));
        (nodes, vec![wrapper_idx], Some(wrapper_idx))
    } else {
        (nodes, roots, None)
    }
}

fn node_to_json(inst: &MeshInstance, kids: Option<&Vec<usize>>) -> Value {
    let mut obj = Map::new();
    if let Some(k) = kids {
        obj.insert("children".into(), j_usizes(k));
    }
    if let Some(mi) = inst.mesh_index {
        obj.insert("mesh".into(), Value::from(mi));
    }
    obj.insert("name".into(), Value::from(inst.name.as_str()));
    let q = quat_normalize(inst.rotation);
    let non_id_rot = q[0].abs() > 1e-12
        || q[1].abs() > 1e-12
        || q[2].abs() > 1e-12
        || (q[3] - 1.0).abs() > 1e-12;
    if non_id_rot {
        obj.insert("rotation".into(), j_f64s(&q));
    }
    if inst.scale.iter().any(|&s| (s - 1.0).abs() > 1e-12) {
        obj.insert("scale".into(), j_f64s(&inst.scale));
    }
    if inst.translation.iter().any(|&v| v.abs() > 1e-12) {
        obj.insert("translation".into(), j_f64s(&inst.translation));
    }
    Value::Object(obj)
}

/// Recursively sort JSON object keys so `.glb` JSON chunks are 100% deterministic.
fn canonicalize_json(v: Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut sorted: Vec<(String, Value)> = map.into_iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            let mut out = Map::new();
            for (k, val) in sorted {
                out.insert(k, canonicalize_json(val));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(canonicalize_json).collect()),
        other => other,
    }
}

/// Parse a glTF 2.0 `.glb` binary into a [`CanonicalScene`].
pub fn parse_glb(name: &str, bytes: &[u8]) -> Result<CanonicalScene, Refusal> {
    let (doc, bin) = unpack_glb_chunks(bytes)?;
    reject_unsupported_extensions(&doc)?;
    validate_embedded_buffers_and_images(&doc)?;

    let materials = parse_materials(&doc, bin)?;
    let (meshes, mesh_prim_map) = parse_meshes(&doc, bin, &materials)?;
    let instances = parse_nodes(&doc, &meshes, &mesh_prim_map)?;
    let animations = parse_animations(&doc, bin, instances.len())?;

    Ok(CanonicalScene {
        name: name.to_string(),
        meshes,
        instances,
        animations,
        source_units_m: 1.0,
        source_up_z: false,
        warnings: Vec::new(),
    })
}

fn unpack_glb_chunks(bytes: &[u8]) -> Result<(Value, &[u8]), Refusal> {
    let json_end = validate_glb_header(bytes)?;
    let doc: Value = serde_json::from_slice(&bytes[20..json_end]).map_err(|e| Refusal {
        rule: "CAD-INVALID",
        detail: format!("glb JSON parse error: {e}"),
    })?;
    let bin = extract_bin_chunk(bytes, json_end)?;
    Ok((doc, bin))
}

fn validate_glb_header(bytes: &[u8]) -> Result<usize, Refusal> {
    if bytes.len() < 20 {
        return refuse("CAD-INVALID", "glb shorter than 20 bytes");
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().expect("4"));
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4"));
    let total_len = u32::from_le_bytes(bytes[8..12].try_into().expect("4")) as usize;
    if magic != GLB_MAGIC {
        return refuse("CAD-FORMAT", "invalid glb magic");
    }
    if version != GLB_VERSION {
        return refuse(
            "CAD-UNSUPPORTED",
            format!("unsupported glb version {version}"),
        );
    }
    if total_len != bytes.len() {
        return refuse(
            "CAD-INVALID",
            format!("glb length header {total_len} != actual {}", bytes.len()),
        );
    }
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().expect("4")) as usize;
    let json_type = u32::from_le_bytes(bytes[16..20].try_into().expect("4"));
    if json_type != CHUNK_JSON || 20 + json_len > bytes.len() {
        return refuse("CAD-INVALID", "invalid glb JSON chunk");
    }
    Ok(20 + json_len)
}

fn extract_bin_chunk(bytes: &[u8], start_off: usize) -> Result<&[u8], Refusal> {
    let mut bin: &[u8] = &[];
    let mut off = start_off;
    while off < bytes.len() {
        if off + 8 > bytes.len() {
            return refuse("CAD-INVALID", "truncated glb chunk header");
        }
        let clen = u32::from_le_bytes(bytes[off..off + 4].try_into().expect("4")) as usize;
        let ctype = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().expect("4"));
        let end = off
            .checked_add(8)
            .and_then(|x| x.checked_add(clen))
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "glb chunk overflow".into(),
            })?;
        if end > bytes.len() {
            return refuse("CAD-INVALID", "truncated glb chunk body");
        }
        if ctype == CHUNK_BIN && bin.is_empty() {
            bin = &bytes[off + 8..end];
        }
        off = end;
    }
    Ok(bin)
}

fn reject_unsupported_extensions(doc: &Value) -> Result<(), Refusal> {
    for key in ["extensionsRequired", "extensionsUsed"] {
        if let Some(arr) = doc.get(key).and_then(Value::as_array) {
            for ext in arr.iter().filter_map(Value::as_str) {
                if ext == "KHR_draco_mesh_compression" || ext == "EXT_meshopt_compression" {
                    return refuse(
                        "CAD-UNSUPPORTED",
                        format!("unsupported glTF extension {ext}"),
                    );
                }
            }
        }
    }
    Ok(())
}

fn validate_embedded_buffers_and_images(doc: &Value) -> Result<(), Refusal> {
    for key in ["buffers", "images"] {
        if let Some(arr) = doc.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(uri) = item.get("uri").and_then(Value::as_str) {
                    if !uri.starts_with("data:") {
                        return refuse("F-16", format!("external URI refused in {key}: {uri}"));
                    }
                }
            }
        }
    }
    Ok(())
}

fn parse_materials(doc: &Value, bin: &[u8]) -> Result<Vec<PbrMaterial>, Refusal> {
    let Some(arr) = doc.get("materials").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, m) in arr.iter().enumerate() {
        let name = m
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("material_{idx}"));
        let pbr = m.get("pbrMetallicRoughness");
        let base_color = pbr
            .and_then(|p| p.get("baseColorFactor"))
            .and_then(Value::as_array)
            .and_then(|a| {
                if a.len() == 4 {
                    Some([
                        a[0].as_f64()? as f32,
                        a[1].as_f64()? as f32,
                        a[2].as_f64()? as f32,
                        a[3].as_f64()? as f32,
                    ])
                } else {
                    None
                }
            })
            .unwrap_or([0.8, 0.8, 0.8, 1.0]);
        let metallic = pbr
            .and_then(|p| p.get("metallicFactor"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32;
        let roughness = pbr
            .and_then(|p| p.get("roughnessFactor"))
            .and_then(Value::as_f64)
            .unwrap_or(0.6) as f32;
        if base_color.iter().any(|c| !c.is_finite())
            || !metallic.is_finite()
            || !roughness.is_finite()
        {
            return refuse(
                "R-write",
                format!("non-finite PBR factor in material '{name}'"),
            );
        }
        let tex = extract_base_color_texture(doc, bin, pbr)?;
        out.push(PbrMaterial {
            name,
            base_color,
            metallic,
            roughness,
            base_color_texture: tex,
        });
    }
    Ok(out)
}

fn extract_base_color_texture(
    doc: &Value,
    bin: &[u8],
    pbr: Option<&Value>,
) -> Result<Option<EmbeddedTexture>, Refusal> {
    let Some(tex_idx) = pbr
        .and_then(|p| p.get("baseColorTexture"))
        .and_then(|t| t.get("index"))
        .and_then(Value::as_u64)
        .map(|v| v as usize)
    else {
        return Ok(None);
    };
    let tex_obj = doc
        .get("textures")
        .and_then(Value::as_array)
        .and_then(|a| a.get(tex_idx))
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: format!("texture index {tex_idx} out of bounds"),
        })?;
    let Some(img_idx) = tex_obj
        .get("source")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
    else {
        return Ok(None);
    };
    let img = doc
        .get("images")
        .and_then(Value::as_array)
        .and_then(|a| a.get(img_idx))
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: format!("image index {img_idx} out of bounds"),
        })?;
    if let Some(uri) = img.get("uri").and_then(Value::as_str) {
        return decode_data_uri(uri).map(Some);
    }
    let bv_idx = img
        .get("bufferView")
        .and_then(Value::as_u64)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "image missing bufferView and data URI".into(),
        })? as usize;
    let slice = buffer_view_slice(doc, bin, bv_idx)?;
    let mime = img
        .get("mimeType")
        .and_then(Value::as_str)
        .unwrap_or("image/png")
        .to_string();
    Ok(Some(EmbeddedTexture {
        mime_type: mime,
        bytes: slice.to_vec(),
    }))
}

fn decode_data_uri(uri: &str) -> Result<EmbeddedTexture, Refusal> {
    let rest = uri.strip_prefix("data:").ok_or_else(|| Refusal {
        rule: "F-16",
        detail: "external image URI refused".into(),
    })?;
    let (meta, payload) = rest.split_once(',').ok_or_else(|| Refusal {
        rule: "CAD-INVALID",
        detail: "malformed data URI".into(),
    })?;
    let mime = meta
        .split(';')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("image/png")
        .to_string();
    let bytes = B64.decode(payload).map_err(|e| Refusal {
        rule: "CAD-INVALID",
        detail: format!("invalid base64 data URI: {e}"),
    })?;
    Ok(EmbeddedTexture {
        mime_type: mime,
        bytes,
    })
}

fn buffer_view_slice<'a>(doc: &Value, bin: &'a [u8], bv_idx: usize) -> Result<&'a [u8], Refusal> {
    let bv = doc
        .get("bufferViews")
        .and_then(Value::as_array)
        .and_then(|a| a.get(bv_idx))
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: format!("bufferView {bv_idx} out of bounds"),
        })?;
    let offset = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let len = bv
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: format!("bufferView {bv_idx} missing byteLength"),
        })? as usize;
    let end = offset.checked_add(len).ok_or_else(|| Refusal {
        rule: "CAD-INVALID",
        detail: "bufferView offset overflow".into(),
    })?;
    bin.get(offset..end).ok_or_else(|| Refusal {
        rule: "CAD-INVALID",
        detail: format!("bufferView {bv_idx} exceeds BIN chunk"),
    })
}

fn accessor_slice<'a>(
    doc: &Value,
    bin: &'a [u8],
    acc_idx: usize,
) -> Result<(&'a [u8], usize, u32, usize, String), Refusal> {
    let acc = doc
        .get("accessors")
        .and_then(Value::as_array)
        .and_then(|a| a.get(acc_idx))
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: format!("accessor {acc_idx} out of bounds"),
        })?;
    let bv_idx = acc
        .get("bufferView")
        .and_then(Value::as_u64)
        .ok_or_else(|| Refusal {
            rule: "CAD-UNSUPPORTED",
            detail: format!("accessor {acc_idx} missing bufferView"),
        })? as usize;
    let comp = acc
        .get("componentType")
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let count = acc.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
    let acc_type = acc
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let acc_off = acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;

    let bv = &doc["bufferViews"][bv_idx];
    let elem_size = comp_byte_size(comp)? * type_component_count(&acc_type)?;
    let stride = bv
        .get("byteStride")
        .and_then(Value::as_u64)
        .map_or(elem_size, |v| v as usize);
    if stride < elem_size {
        return refuse("CAD-INVALID", "byteStride smaller than element size");
    }
    let slice = buffer_view_slice(doc, bin, bv_idx)?;
    let needed = if count == 0 {
        acc_off
    } else {
        acc_off
            .checked_add((count - 1).checked_mul(stride).ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "accessor stride overflow".into(),
            })?)
            .and_then(|x| x.checked_add(elem_size))
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "accessor size overflow".into(),
            })?
    };
    if needed > slice.len() {
        return refuse(
            "CAD-INVALID",
            format!("accessor {acc_idx} exceeds bufferView"),
        );
    }
    Ok((&slice[acc_off..], stride, comp, count, acc_type))
}

fn comp_byte_size(comp: u32) -> Result<usize, Refusal> {
    match comp {
        COMP_U8 => Ok(1),
        COMP_U16 => Ok(2),
        COMP_U32 | COMP_F32 => Ok(4),
        _ => refuse(
            "CAD-UNSUPPORTED",
            format!("unsupported componentType {comp}"),
        ),
    }
}

fn type_component_count(t: &str) -> Result<usize, Refusal> {
    match t {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        _ => refuse("CAD-UNSUPPORTED", format!("unsupported accessor type {t}")),
    }
}

fn read_f32_vec(
    doc: &Value,
    bin: &[u8],
    acc_idx: usize,
    expected_type: &str,
) -> Result<Vec<f32>, Refusal> {
    let (data, stride, comp, count, acc_type) = accessor_slice(doc, bin, acc_idx)?;
    if comp != COMP_F32 || acc_type != expected_type {
        return refuse(
            "CAD-INVALID",
            format!("accessor {acc_idx} expected f32 {expected_type}, got {comp}/{acc_type}"),
        );
    }
    let comps = type_component_count(&acc_type)?;
    let mut out = Vec::with_capacity(count * comps);
    for i in 0..count {
        let base = i * stride;
        for c in 0..comps {
            let b = &data[base + c * 4..base + c * 4 + 4];
            let v = f32::from_le_bytes(b.try_into().expect("4"));
            if !v.is_finite() {
                return refuse("R-write", "non-finite float in glb accessor");
            }
            out.push(v);
        }
    }
    Ok(out)
}

fn read_indices(
    doc: &Value,
    bin: &[u8],
    acc_idx: usize,
    vert_count: usize,
) -> Result<Vec<u32>, Refusal> {
    let (data, stride, comp, count, acc_type) = accessor_slice(doc, bin, acc_idx)?;
    if acc_type != "SCALAR" {
        return refuse("CAD-INVALID", "indices accessor must be SCALAR");
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * stride;
        let idx = match comp {
            COMP_U8 => u32::from(data[base]),
            COMP_U16 => u32::from(u16::from_le_bytes(
                data[base..base + 2].try_into().expect("2"),
            )),
            COMP_U32 => u32::from_le_bytes(data[base..base + 4].try_into().expect("4")),
            _ => return refuse("CAD-INVALID", format!("invalid index componentType {comp}")),
        };
        if idx as usize >= vert_count {
            return refuse(
                "CAD-INVALID",
                format!("index {idx} >= vertex count {vert_count}"),
            );
        }
        out.push(idx);
    }
    Ok(out)
}

fn parse_meshes(
    doc: &Value,
    bin: &[u8],
    materials: &[PbrMaterial],
) -> Result<(Vec<CanonicalMesh>, Vec<Vec<usize>>), Refusal> {
    let Some(arr) = doc.get("meshes").and_then(Value::as_array) else {
        return refuse("CAD-INVALID", "glb contains no meshes");
    };
    let mut out = Vec::new();
    let mut mesh_prim_map = Vec::with_capacity(arr.len());

    for (mi, m) in arr.iter().enumerate() {
        let base_name = m
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("mesh_{mi}"));
        let prims = m
            .get("primitives")
            .and_then(Value::as_array)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("mesh {mi} missing primitives"),
            })?;
        let mut prim_indices = Vec::with_capacity(prims.len());
        for (pi, prim) in prims.iter().enumerate() {
            let mode = prim.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                return refuse(
                    "CAD-UNSUPPORTED",
                    format!("unsupported primitive mode {mode}"),
                );
            }
            let slug = if prims.len() == 1 {
                base_name.clone()
            } else {
                format!("{base_name}_{pi}")
            };
            let cm = parse_primitive(doc, bin, prim, materials, slug)?;
            prim_indices.push(out.len());
            out.push(cm);
        }
        mesh_prim_map.push(prim_indices);
    }
    Ok((out, mesh_prim_map))
}

fn parse_primitive(
    doc: &Value,
    bin: &[u8],
    prim: &Value,
    materials: &[PbrMaterial],
    slug: String,
) -> Result<CanonicalMesh, Refusal> {
    let attrs = prim.get("attributes").ok_or_else(|| Refusal {
        rule: "CAD-INVALID",
        detail: "primitive missing attributes".into(),
    })?;
    let pos_acc = attrs
        .get("POSITION")
        .and_then(Value::as_u64)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "primitive missing POSITION".into(),
        })? as usize;
    let pos_flat = read_f32_vec(doc, bin, pos_acc, "VEC3")?;
    let positions: Vec<[f32; 3]> = pos_flat
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();

    let indices = if let Some(idx_acc) = prim.get("indices").and_then(Value::as_u64) {
        read_indices(doc, bin, idx_acc as usize, positions.len())?
    } else {
        (0..positions.len() as u32).collect()
    };

    let normals = if let Some(norm_acc) = attrs.get("NORMAL").and_then(Value::as_u64) {
        let nf = read_f32_vec(doc, bin, norm_acc as usize, "VEC3")?;
        if nf.len() != positions.len() * 3 {
            return refuse("CAD-INVALID", "NORMAL count != POSITION count");
        }
        nf.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
    } else {
        compute_vertex_normals(&positions, &indices)
    };

    let texcoords = if let Some(uv_acc) = attrs.get("TEXCOORD_0").and_then(Value::as_u64) {
        let uf = read_f32_vec(doc, bin, uv_acc as usize, "VEC2")?;
        if uf.len() != positions.len() * 2 {
            return refuse("CAD-INVALID", "TEXCOORD_0 count != POSITION count");
        }
        Some(uf.chunks_exact(2).map(|c| [c[0], c[1]]).collect())
    } else {
        None
    };

    let material = if let Some(mat_val) = prim.get("material") {
        let mi = mat_val.as_u64().ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "primitive material index must be u64".into(),
        })? as usize;
        materials.get(mi).cloned().ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: format!("primitive material index {mi} out of bounds"),
        })?
    } else {
        PbrMaterial::default()
    };

    Ok(CanonicalMesh {
        slug,
        positions,
        normals,
        texcoords,
        indices,
        material,
    })
}

/// Deterministic area-weighted vertex normal generation when a mesh omits `NORMAL`.
pub(crate) fn compute_vertex_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![[0.0_f64; 3]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let p0 = [
            f64::from(positions[i0][0]),
            f64::from(positions[i0][1]),
            f64::from(positions[i0][2]),
        ];
        let p1 = [
            f64::from(positions[i1][0]),
            f64::from(positions[i1][1]),
            f64::from(positions[i1][2]),
        ];
        let p2 = [
            f64::from(positions[i2][0]),
            f64::from(positions[i2][1]),
            f64::from(positions[i2][2]),
        ];
        let fnrm = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
        for idx in [i0, i1, i2] {
            acc[idx][0] += fnrm[0];
            acc[idx][1] += fnrm[1];
            acc[idx][2] += fnrm[2];
        }
    }
    acc.into_iter()
        .map(|n| {
            let u = v3_normalize(n, [0.0, 1.0, 0.0]);
            [u[0] as f32, u[1] as f32, u[2] as f32]
        })
        .collect()
}

fn parse_nodes(
    doc: &Value,
    meshes: &[CanonicalMesh],
    mesh_prim_map: &[Vec<usize>],
) -> Result<Vec<MeshInstance>, Refusal> {
    let Some(nodes) = doc.get("nodes").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let parent_of = resolve_node_parents(nodes)?;

    let mut instances = Vec::with_capacity(nodes.len());
    for (ni, node) in nodes.iter().enumerate() {
        let (t, r, s) = parse_node_trs(node)?;
        let name = node
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("node_{ni}"));
        let mesh_index = if let Some(mesh_val) = node.get("mesh") {
            let mi = mesh_val.as_u64().ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("node {ni} mesh index must be u64"),
            })? as usize;
            let prims = mesh_prim_map.get(mi).ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("node {ni} mesh index {mi} out of bounds"),
            })?;
            prims.first().copied()
        } else {
            None
        };
        let color = mesh_index
            .and_then(|mi| meshes.get(mi))
            .map_or([0.8, 0.8, 0.8, 1.0], |m| {
                [
                    f64::from(m.material.base_color[0]),
                    f64::from(m.material.base_color[1]),
                    f64::from(m.material.base_color[2]),
                    f64::from(m.material.base_color[3]),
                ]
            });
        instances.push(MeshInstance {
            id: name.clone(),
            name,
            mesh_index,
            translation: t,
            rotation: r,
            scale: s,
            color,
            parent: parent_of[ni],
        });
    }

    // Append synthetic child instances for any extra primitives on multi-primitive meshes.
    for (ni, node) in nodes.iter().enumerate() {
        let Some(mi) = node.get("mesh").and_then(Value::as_u64).map(|v| v as usize) else {
            continue;
        };
        let Some(prims) = mesh_prim_map.get(mi) else {
            continue;
        };
        for &extra_mi in prims.iter().skip(1) {
            let m = &meshes[extra_mi];
            instances.push(MeshInstance {
                id: format!("{}_{extra_mi}", instances[ni].name),
                name: m.slug.clone(),
                mesh_index: Some(extra_mi),
                translation: [0.0, 0.0, 0.0],
                rotation: QUAT_ID,
                scale: [1.0, 1.0, 1.0],
                color: [
                    f64::from(m.material.base_color[0]),
                    f64::from(m.material.base_color[1]),
                    f64::from(m.material.base_color[2]),
                    f64::from(m.material.base_color[3]),
                ],
                parent: Some(ni),
            });
        }
    }
    Ok(instances)
}

fn resolve_node_parents(nodes: &[Value]) -> Result<Vec<Option<usize>>, Refusal> {
    let n = nodes.len();
    let mut parent_of: Vec<Option<usize>> = vec![None; n];
    for (pi, node) in nodes.iter().enumerate() {
        assign_children_parent(pi, node, &mut parent_of)?;
    }
    check_parent_cycles(&parent_of)?;
    Ok(parent_of)
}

fn assign_children_parent(
    pi: usize,
    node: &Value,
    parent_of: &mut [Option<usize>],
) -> Result<(), Refusal> {
    let Some(kids) = node.get("children").and_then(Value::as_array) else {
        return Ok(());
    };
    for k in kids {
        let ki = k.as_u64().ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "child node index must be u64".into(),
        })? as usize;
        if ki >= parent_of.len() {
            return refuse("CAD-INVALID", format!("child node {ki} out of bounds"));
        }
        if parent_of[ki].is_some() {
            return refuse("CAD-INVALID", format!("node {ki} has multiple parents"));
        }
        parent_of[ki] = Some(pi);
    }
    Ok(())
}

fn check_parent_cycles(parent_of: &[Option<usize>]) -> Result<(), Refusal> {
    let n = parent_of.len();
    for start in 0..n {
        let mut cur = parent_of[start];
        let mut steps = 0usize;
        while let Some(p) = cur {
            if p == start || steps >= n {
                return refuse(
                    "CAD-INVALID",
                    format!("node hierarchy cycle at node {start}"),
                );
            }
            cur = parent_of[p];
            steps += 1;
        }
    }
    Ok(())
}

fn parse_node_trs(node: &Value) -> Result<([f64; 3], [f64; 4], [f64; 3]), Refusal> {
    if let Some(mat_arr) = node.get("matrix").and_then(Value::as_array) {
        if mat_arr.len() != 16 {
            return refuse("CAD-INVALID", "node matrix must have 16 elements");
        }
        let mut m = [0.0_f64; 16];
        for (i, v) in mat_arr.iter().enumerate() {
            let f = v.as_f64().ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "non-numeric matrix element".into(),
            })?;
            if !f.is_finite() {
                return refuse("R-write", "non-finite matrix element");
            }
            m[i] = f;
        }
        return Ok(mat4_decompose_trs(&m));
    }
    let t = parse_f64_arr::<3>(node.get("translation"), [0.0, 0.0, 0.0])?;
    let r = quat_normalize(parse_f64_arr::<4>(node.get("rotation"), QUAT_ID)?);
    let s = parse_f64_arr::<3>(node.get("scale"), [1.0, 1.0, 1.0])?;
    Ok((t, r, s))
}

fn parse_f64_arr<const N: usize>(
    val: Option<&Value>,
    default: [f64; N],
) -> Result<[f64; N], Refusal> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Ok(default);
    };
    if arr.len() != N {
        return refuse("CAD-INVALID", format!("expected array of length {N}"));
    }
    let mut out = [0.0; N];
    for (i, v) in arr.iter().enumerate() {
        let f = v.as_f64().ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "non-numeric transform value".into(),
        })?;
        if !f.is_finite() {
            return refuse("R-write", "non-finite transform value");
        }
        out[i] = f;
    }
    Ok(out)
}

fn parse_animations(
    doc: &Value,
    bin: &[u8],
    node_count: usize,
) -> Result<Vec<AnimationClip>, Refusal> {
    let Some(arr) = doc.get("animations").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut clips = Vec::with_capacity(arr.len());
    for (ai, anim) in arr.iter().enumerate() {
        let name = anim
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("clip_{ai}"));
        let samplers = anim
            .get("samplers")
            .and_then(Value::as_array)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "animation missing samplers".into(),
            })?;
        let raw_channels = anim
            .get("channels")
            .and_then(Value::as_array)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "animation missing channels".into(),
            })?;

        let mut channels = Vec::with_capacity(raw_channels.len());
        let mut duration_s = 0.0_f64;

        for ch in raw_channels {
            if let Some(parsed) = parse_anim_channel(doc, bin, ch, samplers, node_count)? {
                if let Some(&last_t) = parsed.times.last() {
                    duration_s = duration_s.max(f64::from(last_t));
                }
                channels.push(parsed);
            }
        }

        clips.push(AnimationClip {
            name,
            duration_s,
            channels,
        });
    }
    Ok(clips)
}

fn parse_anim_channel(
    doc: &Value,
    bin: &[u8],
    ch: &Value,
    samplers: &[Value],
    node_count: usize,
) -> Result<Option<AnimChannel>, Refusal> {
    let target = ch.get("target").ok_or_else(|| Refusal {
        rule: "CAD-INVALID",
        detail: "animation channel missing target".into(),
    })?;
    let path = parse_anim_path(target.get("path").and_then(Value::as_str).unwrap_or(""))?;
    let Some(target_node) = target
        .get("node")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
    else {
        return Ok(None);
    };
    if target_node >= node_count {
        return refuse(
            "CAD-INVALID",
            format!("animation node {target_node} out of bounds"),
        );
    }
    let s_idx = ch
        .get("sampler")
        .and_then(Value::as_u64)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "animation channel missing sampler".into(),
        })? as usize;
    let sampler = samplers.get(s_idx).ok_or_else(|| Refusal {
        rule: "CAD-INVALID",
        detail: format!("animation sampler {s_idx} out of bounds"),
    })?;
    let interpolation = parse_anim_interp(
        sampler
            .get("interpolation")
            .and_then(Value::as_str)
            .unwrap_or("LINEAR"),
    )?;
    let in_acc = sampler
        .get("input")
        .and_then(Value::as_u64)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "sampler missing input".into(),
        })? as usize;
    let out_acc = sampler
        .get("output")
        .and_then(Value::as_u64)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "sampler missing output".into(),
        })? as usize;

    let times = read_f32_vec(doc, bin, in_acc, "SCALAR")?;
    if times.is_empty() || times.windows(2).any(|w| w[1] < w[0]) {
        return refuse(
            "CAD-INVALID",
            "animation timestamps must be non-empty and monotonically non-decreasing",
        );
    }
    let out_type = match path {
        AnimPath::Translation | AnimPath::Scale => "VEC3",
        AnimPath::Rotation => "VEC4",
    };
    let values = read_f32_vec(doc, bin, out_acc, out_type)?;
    let comps = if matches!(path, AnimPath::Rotation) {
        4
    } else {
        3
    };
    let mult = if matches!(interpolation, AnimInterpolation::CubicSpline) {
        3
    } else {
        1
    };
    if values.len() != times.len() * comps * mult {
        return refuse(
            "CAD-INVALID",
            "animation sampler input/output count mismatch",
        );
    }
    Ok(Some(AnimChannel {
        target_node,
        path,
        interpolation,
        times,
        values,
    }))
}

fn parse_anim_path(path_str: &str) -> Result<AnimPath, Refusal> {
    match path_str {
        "translation" => Ok(AnimPath::Translation),
        "rotation" => Ok(AnimPath::Rotation),
        "scale" => Ok(AnimPath::Scale),
        "weights" => refuse("CAD-UNSUPPORTED", "morph-target weights animation refused"),
        other => refuse(
            "CAD-UNSUPPORTED",
            format!("unsupported animation target path {other}"),
        ),
    }
}

fn parse_anim_interp(s: &str) -> Result<AnimInterpolation, Refusal> {
    match s {
        "LINEAR" => Ok(AnimInterpolation::Linear),
        "STEP" => Ok(AnimInterpolation::Step),
        "CUBICSPLINE" => Ok(AnimInterpolation::CubicSpline),
        other => refuse(
            "CAD-UNSUPPORTED",
            format!("unsupported interpolation {other}"),
        ),
    }
}
