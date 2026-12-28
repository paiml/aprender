//! 3MF (3D Manufacturing Format) OPC ZIP + XML parser (`zip` + `roxmltree`).

use crate::cad::glb::compute_vertex_normals;
use crate::cad::math::{mat4_decompose_trs, mat4_mul, MAT4_ID};
use crate::cad::{CanonicalMesh, CanonicalScene, MeshInstance, PbrMaterial};
use crate::model::{refuse, Refusal};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Read};

const MAX_3MF_XML_BYTES: usize = 64 * 1024 * 1024;
const MAX_3MF_INSTANCES: usize = 16_384;

/// Parse a `.3mf` OPC ZIP package into a [`CanonicalScene`].
pub fn parse_3mf(name: &str, bytes: &[u8]) -> Result<CanonicalScene, Refusal> {
    let model_xml = extract_model_xml(bytes)?;
    let doc = roxmltree::Document::parse(&model_xml).map_err(|e| Refusal {
        rule: "CAD-INVALID",
        detail: format!("3MF XML parse error: {e}"),
    })?;

    let root = doc.root_element();
    if root.tag_name().name() != "model" {
        return refuse("CAD-INVALID", "3MF root element is not <model>");
    }

    let source_units_m = parse_3mf_unit(root.attribute("unit").unwrap_or("millimeter"))?;
    let mut materials: BTreeMap<u32, Vec<PbrMaterial>> = BTreeMap::new();
    let mut objects: BTreeMap<u32, ThreeMfObject> = BTreeMap::new();

    if let Some(res) = root.children().find(|n| n.has_tag_name("resources")) {
        for child in res.children().filter(|n| n.is_element()) {
            match child.tag_name().name() {
                "basematerials" => parse_basematerials(child, &mut materials)?,
                "object" => {
                    let obj = parse_object(child)?;
                    objects.insert(obj.id, obj);
                }
                _ => {}
            }
        }
    }

    let build = root
        .children()
        .find(|n| n.has_tag_name("build"))
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "3MF missing <build>".into(),
        })?;

    let mut ctx = BuildCtx {
        objects: &objects,
        materials: &materials,
        meshes: Vec::new(),
        instances: Vec::new(),
        mesh_cache: BTreeMap::new(),
        visiting: BTreeSet::new(),
    };

    for (item_idx, item) in build
        .children()
        .filter(|n| n.has_tag_name("item"))
        .enumerate()
    {
        let obj_id: u32 = item
            .attribute("objectid")
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "3MF <item> missing valid objectid".into(),
            })?;
        let xform = parse_3mf_transform(item.attribute("transform"))?;
        ctx.instantiate(obj_id, xform, &format!("{name}_item_{item_idx}"), 0)?;
    }

    if ctx.instances.is_empty() {
        return refuse("CAD-INVALID", "3MF <build> produced zero mesh instances");
    }

    Ok(CanonicalScene {
        name: name.to_string(),
        meshes: ctx.meshes,
        instances: ctx.instances,
        animations: Vec::new(),
        source_units_m,
        source_up_z: true,
        warnings: Vec::new(),
    })
}

fn extract_model_xml(bytes: &[u8]) -> Result<String, Refusal> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| Refusal {
        rule: "CAD-INVALID",
        detail: format!("3MF is not a valid ZIP archive: {e}"),
    })?;

    let target_path =
        resolve_rels_model_path(&mut archive).unwrap_or_else(|| "3D/3dmodel.model".to_string());
    let normalized = target_path.trim_start_matches('/');

    let chosen = find_3mf_model_entry(&mut archive, normalized).ok_or_else(|| Refusal {
        rule: "CAD-INVALID",
        detail: "3MF missing 3D/3dmodel.model".into(),
    })?;
    let mut entry = archive.by_name(&chosen).map_err(|_| Refusal {
        rule: "CAD-INVALID",
        detail: "3MF missing 3D/3dmodel.model".into(),
    })?;

    let mut buf = Vec::new();
    entry
        .by_ref()
        .take((MAX_3MF_XML_BYTES + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(|e| Refusal {
            rule: "CAD-INVALID",
            detail: format!("3MF model read error: {e}"),
        })?;
    if buf.len() > MAX_3MF_XML_BYTES {
        return refuse("CAD-INVALID", "3MF model XML exceeds 64 MiB limit");
    }
    String::from_utf8(buf).map_err(|_| Refusal {
        rule: "CAD-INVALID",
        detail: "3MF model XML is not valid UTF-8".into(),
    })
}

fn find_3mf_model_entry(
    archive: &mut zip::ZipArchive<Cursor<&[u8]>>,
    preferred: &str,
) -> Option<String> {
    let mut fallback = None;
    for i in 0..archive.len() {
        let Ok(f) = archive.by_index(i) else {
            continue;
        };
        let Ok(name) = f.name() else {
            continue;
        };
        if name.eq_ignore_ascii_case(preferred) {
            return Some(name.into_owned());
        }
        if fallback.is_none() && name.to_ascii_lowercase().ends_with(".model") {
            fallback = Some(name.into_owned());
        }
    }
    fallback
}

fn resolve_rels_model_path(archive: &mut zip::ZipArchive<Cursor<&[u8]>>) -> Option<String> {
    let rels = archive.by_name("_rels/.rels").ok()?;
    let mut xml = String::new();
    rels.take(1024 * 1024).read_to_string(&mut xml).ok()?;
    let doc = roxmltree::Document::parse(&xml).ok()?;
    for node in doc.descendants().filter(|n| n.has_tag_name("Relationship")) {
        let ty = node.attribute("Type").unwrap_or("");
        if ty.ends_with("/3dmodel") || ty.contains("3dmodel") {
            if let Some(target) = node.attribute("Target") {
                return Some(target.trim_start_matches('/').to_string());
            }
        }
    }
    None
}

fn parse_3mf_unit(unit: &str) -> Result<f64, Refusal> {
    match unit.to_ascii_lowercase().as_str() {
        "micron" => Ok(1e-6),
        "millimeter" => Ok(0.001),
        "centimeter" => Ok(0.01),
        "inch" => Ok(0.0254),
        "foot" => Ok(0.3048),
        "meter" => Ok(1.0),
        other => refuse("CAD-UNSUPPORTED", format!("unsupported 3MF unit '{other}'")),
    }
}

fn parse_basematerials(
    node: roxmltree::Node<'_, '_>,
    out: &mut BTreeMap<u32, Vec<PbrMaterial>>,
) -> Result<(), Refusal> {
    let id: u32 = node
        .attribute("id")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "3MF <basematerials> missing id".into(),
        })?;
    let mut list = Vec::new();
    for base in node.children().filter(|n| n.has_tag_name("base")) {
        let name = base.attribute("name").unwrap_or("base").to_string();
        let color = parse_hex_color(base.attribute("displaycolor").unwrap_or("#CCCCCC"))?;
        list.push(PbrMaterial {
            name,
            base_color: color,
            metallic: 0.0,
            roughness: 0.6,
            base_color_texture: None,
        });
    }
    out.insert(id, list);
    Ok(())
}

/// Convert sRGB `#RRGGBB` or `#RRGGBBAA` to linear-space glTF `[r, g, b, a]`.
fn parse_hex_color(hex: &str) -> Result<[f32; 4], Refusal> {
    let s = hex.strip_prefix('#').unwrap_or(hex);
    let valid =
        (s.len() == 6 || s.len() == 8) && s.is_ascii() && s.bytes().all(|b| b.is_ascii_hexdigit());
    if !valid {
        return refuse("CAD-INVALID", format!("invalid 3MF hex color '{hex}'"));
    }
    let byte = |i: usize| -> Result<f32, Refusal> {
        let v = u8::from_str_radix(&s[i..i + 2], 16).map_err(|_| Refusal {
            rule: "CAD-INVALID",
            detail: format!("invalid 3MF hex color '{hex}'"),
        })?;
        Ok(f32::from(v) / 255.0)
    };
    let srgb_to_lin = |c: f32| -> f32 {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let r = srgb_to_lin(byte(0)?);
    let g = srgb_to_lin(byte(2)?);
    let b = srgb_to_lin(byte(4)?);
    let a = if s.len() == 8 { byte(6)? } else { 1.0 };
    Ok([r, g, b, a])
}

struct ThreeMfTri {
    v: [u32; 3],
    pid: Option<u32>,
    pindex: Option<usize>,
}

struct ThreeMfComponent {
    object_id: u32,
    transform: [f64; 16],
}

struct ThreeMfObject {
    id: u32,
    name: String,
    pid: Option<u32>,
    pindex: Option<usize>,
    vertices: Vec<[f32; 3]>,
    triangles: Vec<ThreeMfTri>,
    components: Vec<ThreeMfComponent>,
}

fn parse_object(node: roxmltree::Node<'_, '_>) -> Result<ThreeMfObject, Refusal> {
    let id: u32 = node
        .attribute("id")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "3MF <object> missing id".into(),
        })?;
    let name = node
        .attribute("name")
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("object_{id}"));
    let pid = node.attribute("pid").and_then(|s| s.parse().ok());
    let pindex = node.attribute("pindex").and_then(|s| s.parse().ok());

    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut components = Vec::new();

    for child in node.children().filter(|n| n.is_element()) {
        match child.tag_name().name() {
            "mesh" => parse_mesh_node(child, &mut vertices, &mut triangles)?,
            "components" => {
                for comp in child.children().filter(|n| n.has_tag_name("component")) {
                    let cid: u32 = comp
                        .attribute("objectid")
                        .and_then(|s| s.parse().ok())
                        .ok_or_else(|| Refusal {
                            rule: "CAD-INVALID",
                            detail: "3MF <component> missing objectid".into(),
                        })?;
                    let xform = parse_3mf_transform(comp.attribute("transform"))?;
                    components.push(ThreeMfComponent {
                        object_id: cid,
                        transform: xform,
                    });
                }
            }
            _ => {}
        }
    }

    Ok(ThreeMfObject {
        id,
        name,
        pid,
        pindex,
        vertices,
        triangles,
        components,
    })
}

fn parse_mesh_node(
    mesh_node: roxmltree::Node<'_, '_>,
    vertices: &mut Vec<[f32; 3]>,
    triangles: &mut Vec<ThreeMfTri>,
) -> Result<(), Refusal> {
    if let Some(verts) = mesh_node.children().find(|n| n.has_tag_name("vertices")) {
        for v in verts.children().filter(|n| n.has_tag_name("vertex")) {
            let x = parse_attr_f32(v, "x")?;
            let y = parse_attr_f32(v, "y")?;
            let z = parse_attr_f32(v, "z")?;
            vertices.push([x, y, z]);
        }
    }
    if let Some(tris) = mesh_node.children().find(|n| n.has_tag_name("triangles")) {
        for t in tris.children().filter(|n| n.has_tag_name("triangle")) {
            let v1 = parse_attr_u32(t, "v1")?;
            let v2 = parse_attr_u32(t, "v2")?;
            let v3 = parse_attr_u32(t, "v3")?;
            let pid = t.attribute("pid").and_then(|s| s.parse().ok());
            let pindex = t
                .attribute("p1")
                .or_else(|| t.attribute("pindex"))
                .and_then(|s| s.parse().ok());
            triangles.push(ThreeMfTri {
                v: [v1, v2, v3],
                pid,
                pindex,
            });
        }
    }
    Ok(())
}

fn parse_attr_f32(n: roxmltree::Node<'_, '_>, attr: &str) -> Result<f32, Refusal> {
    let v: f32 = n
        .attribute(attr)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: format!("3MF missing attribute '{attr}'"),
        })?
        .parse()
        .map_err(|_| Refusal {
            rule: "CAD-INVALID",
            detail: format!("3MF invalid float for '{attr}'"),
        })?;
    if !v.is_finite() {
        return refuse("R-write", "non-finite float in 3MF vertex");
    }
    Ok(v)
}

fn parse_attr_u32(n: roxmltree::Node<'_, '_>, attr: &str) -> Result<u32, Refusal> {
    n.attribute(attr)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: format!("3MF missing attribute '{attr}'"),
        })?
        .parse()
        .map_err(|_| Refusal {
            rule: "CAD-INVALID",
            detail: format!("3MF invalid u32 for '{attr}'"),
        })
}

/// Parse 3MF 3x4 row-major affine matrix (`m00 m01 m02 m10 m11 m12 m20 m21 m22 m30 m31 m32`)
/// into a column-major 4x4 matrix.
fn parse_3mf_transform(attr: Option<&str>) -> Result<[f64; 16], Refusal> {
    let Some(s) = attr else {
        return Ok(MAT4_ID);
    };
    let vals: Vec<f64> = s
        .split_whitespace()
        .map(|tok| {
            tok.parse::<f64>().map_err(|_| Refusal {
                rule: "CAD-INVALID",
                detail: format!("invalid 3MF transform token '{tok}'"),
            })
        })
        .collect::<Result<_, _>>()?;
    if vals.len() != 12 {
        return refuse("CAD-INVALID", "3MF transform must have 12 numbers");
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return refuse("R-write", "non-finite 3MF transform");
    }
    // 3MF row-vector convention: [x y z 1] * M -> column-major transpose:
    // x' = x*m00 + y*m10 + z*m20 + m30
    // y' = x*m01 + y*m11 + z*m21 + m31
    // z' = x*m02 + y*m12 + z*m22 + m32
    Ok([
        vals[0], vals[1], vals[2], 0.0, vals[3], vals[4], vals[5], 0.0, vals[6], vals[7], vals[8],
        0.0, vals[9], vals[10], vals[11], 1.0,
    ])
}

struct BuildCtx<'a> {
    objects: &'a BTreeMap<u32, ThreeMfObject>,
    materials: &'a BTreeMap<u32, Vec<PbrMaterial>>,
    meshes: Vec<CanonicalMesh>,
    instances: Vec<MeshInstance>,
    mesh_cache: BTreeMap<(u32, Option<(u32, usize)>), Vec<usize>>,
    visiting: BTreeSet<u32>,
}

impl BuildCtx<'_> {
    fn instantiate(
        &mut self,
        obj_id: u32,
        world_mat: [f64; 16],
        label: &str,
        depth: usize,
    ) -> Result<(), Refusal> {
        if depth > 32 {
            return refuse("CAD-INVALID", "3MF component nesting exceeds depth 32");
        }
        if !self.visiting.insert(obj_id) {
            return refuse(
                "CAD-INVALID",
                format!("3MF component cycle at object {obj_id}"),
            );
        }
        let obj = self.objects.get(&obj_id).ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: format!("3MF references unknown object {obj_id}"),
        })?;

        if !obj.triangles.is_empty() {
            let cache_key = (obj.id, obj.pid.zip(obj.pindex));
            let mesh_indices = if let Some(cached) = self.mesh_cache.get(&cache_key) {
                cached.clone()
            } else {
                let built = build_object_meshes(obj, self.materials)?;
                let mut ids = Vec::with_capacity(built.len());
                for m in built {
                    ids.push(self.meshes.len());
                    self.meshes.push(m);
                }
                self.mesh_cache.insert(cache_key, ids.clone());
                ids
            };

            let (t, r, s) = mat4_decompose_trs(&world_mat);
            for (sub_i, mi) in mesh_indices.into_iter().enumerate() {
                if self.instances.len() >= MAX_3MF_INSTANCES {
                    return refuse("CAD-INVALID", "3MF exceeds 16384 instances");
                }
                let m = &self.meshes[mi];
                let inst_name = if sub_i == 0 {
                    format!("{label}_{}", obj.name)
                } else {
                    format!("{label}_{}_{sub_i}", obj.name)
                };
                self.instances.push(MeshInstance {
                    id: inst_name,
                    name: obj.name.clone(),
                    mesh_index: Some(mi),
                    translation: t,
                    rotation: r,
                    scale: s,
                    color: [
                        f64::from(m.material.base_color[0]),
                        f64::from(m.material.base_color[1]),
                        f64::from(m.material.base_color[2]),
                        f64::from(m.material.base_color[3]),
                    ],
                    parent: None,
                });
            }
        }

        for (ci, comp) in obj.components.iter().enumerate() {
            let child_mat = mat4_mul(&world_mat, &comp.transform);
            self.instantiate(
                comp.object_id,
                child_mat,
                &format!("{label}_c{ci}"),
                depth + 1,
            )?;
        }
        self.visiting.remove(&obj_id);
        Ok(())
    }
}

fn build_object_meshes(
    obj: &ThreeMfObject,
    materials: &BTreeMap<u32, Vec<PbrMaterial>>,
) -> Result<Vec<CanonicalMesh>, Refusal> {
    let mut groups: BTreeMap<Option<(u32, usize)>, Vec<[u32; 3]>> = BTreeMap::new();
    for tri in &obj.triangles {
        for &vi in &tri.v {
            if vi as usize >= obj.vertices.len() {
                return refuse("CAD-INVALID", "3MF triangle vertex index out of bounds");
            }
        }
        let mat_key = tri.pid.or(obj.pid).zip(tri.pindex.or(obj.pindex));
        groups.entry(mat_key).or_default().push(tri.v);
    }

    let mut out = Vec::with_capacity(groups.len());
    for (gi, (mat_key, tris)) in groups.into_iter().enumerate() {
        let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
        let mut positions = Vec::new();
        let mut indices = Vec::with_capacity(tris.len() * 3);
        for tri in tris {
            for vi in tri {
                let new_idx = if let Some(&mapped) = remap.get(&vi) {
                    mapped
                } else {
                    let next = positions.len() as u32;
                    positions.push(obj.vertices[vi as usize]);
                    remap.insert(vi, next);
                    next
                };
                indices.push(new_idx);
            }
        }
        let normals = compute_vertex_normals(&positions, &indices);
        let material = mat_key
            .and_then(|(pid, pindex)| materials.get(&pid).and_then(|list| list.get(pindex)))
            .cloned()
            .unwrap_or_default();
        let slug = if gi == 0 {
            obj.name.clone()
        } else {
            format!("{}_{gi}", obj.name)
        };
        out.push(CanonicalMesh {
            slug,
            positions,
            normals,
            texcoords: None,
            indices,
            material,
        });
    }
    Ok(out)
}
