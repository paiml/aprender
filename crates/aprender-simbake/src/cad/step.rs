//! Pure-Rust STEP AP214/AP203 (`ISO-10303-21`) parser and deterministic B-Rep tessellator.

use crate::cad::math::{
    mat4_decompose_trs, mat4_mul, v3_add, v3_cross, v3_dot, v3_norm, v3_normalize, v3_scale,
    v3_sub, MAT4_ID,
};
use crate::cad::triangulate::triangulate_polygon_with_holes;
use crate::cad::{CanonicalMesh, CanonicalScene, ImportOptions, MeshInstance, PbrMaterial};
use crate::model::{refuse, Refusal};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

const MAX_STEP_NESTING_DEPTH: usize = 64;
const MAX_BSPLINE_DEGREE: usize = 12;
const MAX_BSPLINE_KNOTS: usize = 4096;
const MAX_STEP_INSTANCES: usize = 16_384;

/// Parse a STEP (`ISO-10303-21`) payload and tessellate all analytic B-Rep solids.
pub fn parse_step(
    name: &str,
    bytes: &[u8],
    opts: &ImportOptions,
) -> Result<CanonicalScene, Refusal> {
    let text = std::str::from_utf8(bytes).map_err(|_| Refusal {
        rule: "CAD-INVALID",
        detail: "STEP file is not valid UTF-8".into(),
    })?;
    if !text.contains("ISO-10303-21") {
        return refuse("CAD-FORMAT", "missing ISO-10303-21 header");
    }

    let db = StepDb::parse(text)?;
    let source_units_m = db.detect_length_unit_m();
    let styles = db.collect_styles();
    let solid_meshes = db.tessellate_all_reps(&styles, opts)?;
    if solid_meshes.is_empty() {
        return refuse("CAD-INVALID", "STEP contains no tessellatable B-Rep solids");
    }

    let (meshes, rep_to_mesh) = pack_rep_meshes(solid_meshes);
    let instances = db.build_assembly_instances(&rep_to_mesh, &meshes)?;

    Ok(CanonicalScene {
        name: name.to_string(),
        meshes,
        instances,
        animations: Vec::new(),
        source_units_m,
        source_up_z: true,
        warnings: Vec::new(),
    })
}

fn pack_rep_meshes(
    solid_meshes: BTreeMap<u32, CanonicalMesh>,
) -> (Vec<CanonicalMesh>, BTreeMap<u32, usize>) {
    let mut meshes = Vec::with_capacity(solid_meshes.len());
    let mut map = BTreeMap::new();
    for (rep_id, mesh) in solid_meshes {
        map.insert(rep_id, meshes.len());
        meshes.push(mesh);
    }
    (meshes, map)
}

#[derive(Debug, Clone)]
enum StepVal {
    Null,
    Derived,
    Int(i64),
    Float(f64),
    Str(String),
    Enum(String),
    Ref(u32),
    List(Vec<StepVal>),
    Typed(Box<StepVal>),
}

impl StepVal {
    fn as_ref(&self) -> Option<u32> {
        match self {
            Self::Ref(id) => Some(*id),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            Self::Typed(inner) => inner.as_f64(),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_enum(&self) -> Option<&str> {
        match self {
            Self::Enum(s) => Some(s),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self.as_enum()? {
            "T" => Some(true),
            "F" => Some(false),
            _ => None,
        }
    }

    fn as_list(&self) -> Option<&[StepVal]> {
        match self {
            Self::List(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct StepEntity {
    kind: String,
    args: Vec<StepVal>,
    parts: Vec<(String, Vec<StepVal>)>,
}

impl StepEntity {
    fn find_part(&self, name: &str) -> Option<&[StepVal]> {
        if self.kind == name {
            return Some(&self.args);
        }
        self.parts
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, a)| a.as_slice())
    }
}

struct StepDb {
    entities: BTreeMap<u32, StepEntity>,
}

impl StepDb {
    fn parse(text: &str) -> Result<Self, Refusal> {
        let data_pos = text.find("DATA;").ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "STEP missing DATA; section".into(),
        })?;
        let data_body = &text[data_pos + 5..];
        let end_pos = data_body.find("ENDSEC;").unwrap_or(data_body.len());
        let cleaned = strip_step_comments(&data_body[..end_pos]);

        let mut entities = BTreeMap::new();
        let bytes = cleaned.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            if bytes[i] != b'#' {
                i = skip_to_semicolon(bytes, i);
                continue;
            }
            let stmt_end = find_statement_end(bytes, i);
            let stmt = &cleaned[i..stmt_end];
            if let Some((id, ent)) = parse_entity_stmt(stmt)? {
                entities.insert(id, ent);
            }
            i = (stmt_end + 1).min(bytes.len());
        }
        Ok(Self { entities })
    }

    fn get(&self, id: u32) -> Result<&StepEntity, Refusal> {
        self.entities.get(&id).ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: format!("STEP missing entity #{id}"),
        })
    }

    fn detect_length_unit_m(&self) -> f64 {
        for ent in self.entities.values() {
            if let Some(si) = ent.find_part("SI_UNIT") {
                let is_metre = si.get(1).and_then(StepVal::as_enum) == Some("METRE");
                if is_metre {
                    return match si.first().and_then(StepVal::as_enum) {
                        Some("MILLI") => 0.001,
                        Some("CENTI") => 0.01,
                        Some("MICRO") => 1e-6,
                        Some("KILO") => 1000.0,
                        _ => 1.0,
                    };
                }
            }
        }
        0.001
    }

    fn collect_styles(&self) -> BTreeMap<u32, [f32; 4]> {
        let mut map = BTreeMap::new();
        for ent in self.entities.values() {
            if ent.kind != "STYLED_ITEM" {
                continue;
            }
            let (Some(styles), Some(item_ref)) = (
                ent.args.get(1).and_then(StepVal::as_list),
                ent.args.get(2).and_then(StepVal::as_ref),
            ) else {
                continue;
            };
            if let Some(rgba) = self.first_style_color(styles) {
                map.insert(item_ref, rgba);
            }
        }
        map
    }

    fn first_style_color(&self, styles: &[StepVal]) -> Option<[f32; 4]> {
        styles
            .iter()
            .filter_map(StepVal::as_ref)
            .find_map(|sid| self.resolve_style_color(sid, 0))
    }

    fn resolve_style_color(&self, id: u32, depth: usize) -> Option<[f32; 4]> {
        if depth > 12 {
            return None;
        }
        let ent = self.entities.get(&id)?;
        if ent.kind == "COLOUR_RGB" {
            let r = ent.args.get(1)?.as_f64()? as f32;
            let g = ent.args.get(2)?.as_f64()? as f32;
            let b = ent.args.get(3)?.as_f64()? as f32;
            return Some([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0]);
        }
        ent.args
            .iter()
            .find_map(|arg| self.resolve_style_arg(arg, depth + 1))
    }

    fn resolve_style_arg(&self, arg: &StepVal, depth: usize) -> Option<[f32; 4]> {
        match arg {
            StepVal::Ref(r) => self.resolve_style_color(*r, depth),
            StepVal::List(list) => list
                .iter()
                .filter_map(StepVal::as_ref)
                .find_map(|r| self.resolve_style_color(r, depth)),
            _ => None,
        }
    }

    fn read_point(&self, id: u32) -> Result<[f64; 3], Refusal> {
        let ent = self.get(id)?;
        let list = ent
            .args
            .get(1)
            .and_then(StepVal::as_list)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("STEP #{id} is not a CARTESIAN_POINT"),
            })?;
        let x = list.first().and_then(StepVal::as_f64).unwrap_or(0.0);
        let y = list.get(1).and_then(StepVal::as_f64).unwrap_or(0.0);
        let z = list.get(2).and_then(StepVal::as_f64).unwrap_or(0.0);
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return refuse("R-write", "non-finite CARTESIAN_POINT");
        }
        Ok([x, y, z])
    }

    fn read_direction(&self, id: u32) -> Result<[f64; 3], Refusal> {
        let ent = self.get(id)?;
        let list = ent
            .args
            .get(1)
            .and_then(StepVal::as_list)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("STEP #{id} is not a DIRECTION"),
            })?;
        let x = list.first().and_then(StepVal::as_f64).unwrap_or(0.0);
        let y = list.get(1).and_then(StepVal::as_f64).unwrap_or(0.0);
        let z = list.get(2).and_then(StepVal::as_f64).unwrap_or(1.0);
        Ok(v3_normalize([x, y, z], [0.0, 0.0, 1.0]))
    }

    fn read_axis2(&self, id: u32) -> Result<Frame3, Refusal> {
        let ent = self.get(id)?;
        let loc_id = ent
            .args
            .get(1)
            .and_then(StepVal::as_ref)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("STEP #{id} AXIS2_PLACEMENT_3D missing location"),
            })?;
        let origin = self.read_point(loc_id)?;
        let z_axis = match ent.args.get(2).and_then(StepVal::as_ref) {
            Some(zid) => self.read_direction(zid)?,
            None => [0.0, 0.0, 1.0],
        };
        let raw_x = match ent.args.get(3).and_then(StepVal::as_ref) {
            Some(xid) => self.read_direction(xid)?,
            None => arbitrary_perp(z_axis),
        };
        // Gram-Schmidt orthogonalization
        let proj = v3_scale(z_axis, v3_dot(raw_x, z_axis));
        let x_axis = v3_normalize(v3_sub(raw_x, proj), arbitrary_perp(z_axis));
        let y_axis = v3_normalize(v3_cross(z_axis, x_axis), [0.0, 1.0, 0.0]);
        Ok(Frame3 {
            origin,
            x: x_axis,
            y: y_axis,
            z: z_axis,
        })
    }

    fn tessellate_all_reps(
        &self,
        styles: &BTreeMap<u32, [f32; 4]>,
        opts: &ImportOptions,
    ) -> Result<BTreeMap<u32, CanonicalMesh>, Refusal> {
        let rep_names = self.collect_rep_product_names();
        let mut out = BTreeMap::new();

        for (&rep_id, ent) in &self.entities {
            if ent.kind != "ADVANCED_BREP_SHAPE_REPRESENTATION" {
                continue;
            }
            if let Some(mesh) = self.tessellate_single_rep(rep_id, ent, &rep_names, styles, opts)? {
                out.insert(rep_id, mesh);
            }
        }
        Ok(out)
    }

    fn tessellate_single_rep(
        &self,
        rep_id: u32,
        ent: &StepEntity,
        rep_names: &BTreeMap<u32, String>,
        styles: &BTreeMap<u32, [f32; 4]>,
        opts: &ImportOptions,
    ) -> Result<Option<CanonicalMesh>, Refusal> {
        let Some(items) = ent.args.get(1).and_then(StepVal::as_list) else {
            return Ok(None);
        };
        let mut buf = MeshBuf::new();
        let mut solid_color: Option<[f32; 4]> = None;

        for sid in items.iter().filter_map(StepVal::as_ref) {
            let s_ent = self.get(sid)?;
            if s_ent.kind != "MANIFOLD_SOLID_BREP" {
                continue;
            }
            solid_color = solid_color.or_else(|| styles.get(&sid).copied());
            if let Some(shell_id) = s_ent.args.get(1).and_then(StepVal::as_ref) {
                self.tessellate_shell(shell_id, opts, &mut buf)?;
            }
        }

        if buf.indices.is_empty() {
            return Ok(None);
        }
        let slug = rep_names
            .get(&rep_id)
            .cloned()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("solid_{rep_id}"));
        let material = PbrMaterial {
            name: slug.clone(),
            base_color: solid_color.unwrap_or([0.8, 0.8, 0.8, 1.0]),
            metallic: 0.0,
            roughness: 0.6,
            base_color_texture: None,
        };
        Ok(Some(CanonicalMesh {
            slug,
            positions: buf.positions,
            normals: buf.normals,
            texcoords: None,
            indices: buf.indices,
            material,
        }))
    }

    fn collect_rep_product_names(&self) -> BTreeMap<u32, String> {
        let mut out = BTreeMap::new();
        for ent in self.entities.values() {
            if ent.kind != "SHAPE_DEFINITION_REPRESENTATION" {
                continue;
            }
            let (Some(pds_id), Some(rep_id)) = (
                ent.args.first().and_then(StepVal::as_ref),
                ent.args.get(1).and_then(StepVal::as_ref),
            ) else {
                continue;
            };
            if let Some(name) = self.product_name_from_pds(pds_id) {
                out.insert(rep_id, name);
            }
        }
        out
    }

    fn product_name_from_pds(&self, pds_id: u32) -> Option<String> {
        let pds = self.entities.get(&pds_id)?;
        let pd_id = pds.args.get(2)?.as_ref()?;
        let pd = self.entities.get(&pd_id)?;
        let pdf_id = pd.args.get(2)?.as_ref()?;
        let pdf = self.entities.get(&pdf_id)?;
        let prod_id = pdf.args.get(2)?.as_ref()?;
        let prod = self.entities.get(&prod_id)?;
        prod.args
            .get(1)
            .and_then(StepVal::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| prod.args.first().and_then(StepVal::as_str))
            .map(str::to_string)
    }

    fn build_assembly_instances(
        &self,
        rep_to_mesh: &BTreeMap<u32, usize>,
        meshes: &[CanonicalMesh],
    ) -> Result<Vec<MeshInstance>, Refusal> {
        // Collect edges from CONTEXT_DEPENDENT_SHAPE_REPRESENTATION:
        // parent_rep -> (child_rep, transform, label)
        let mut edges: Vec<(u32, u32, [f64; 16], String)> = Vec::new();
        for ent in self.entities.values() {
            if ent.kind != "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION" {
                continue;
            }
            let (Some(rr_id), Some(pds_id)) = (
                ent.args.first().and_then(StepVal::as_ref),
                ent.args.get(1).and_then(StepVal::as_ref),
            ) else {
                continue;
            };
            let Some(rr_ent) = self.entities.get(&rr_id) else {
                continue;
            };
            let Some(rr_args) = rr_ent.find_part("REPRESENTATION_RELATIONSHIP") else {
                continue;
            };
            let (Some(rep1), Some(rep2)) = (
                rr_args.get(2).and_then(StepVal::as_ref),
                rr_args.get(3).and_then(StepVal::as_ref),
            ) else {
                continue;
            };
            let xform = rr_ent
                .find_part("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
                .and_then(|a| a.first().and_then(StepVal::as_ref))
                .and_then(|idt_id| self.eval_item_defined_transform(idt_id).ok())
                .unwrap_or(MAT4_ID);
            let label = self
                .nauo_name_from_pds(pds_id)
                .unwrap_or_else(|| format!("part_{rep1}"));
            edges.push((rep2, rep1, xform, label));
        }

        if edges.is_empty() {
            return Ok(rep_to_mesh
                .values()
                .map(|&mi| make_instance(&meshes[mi].slug, mi, MAT4_ID, &meshes[mi]))
                .collect());
        }

        // Find root representations (those appearing as parent rep2 but never as child rep1)
        let children_set: BTreeSet<u32> = edges.iter().map(|&(_, child, _, _)| child).collect();
        let mut roots: Vec<u32> = edges
            .iter()
            .map(|&(parent, _, _, _)| parent)
            .filter(|p| !children_set.contains(p))
            .collect();
        roots.sort_unstable();
        roots.dedup();
        if roots.is_empty() {
            return refuse("CAD-INVALID", "STEP assembly contains a cycle with no root");
        }

        let mut adj: BTreeMap<u32, Vec<(u32, [f64; 16], String)>> = BTreeMap::new();
        for (parent, child, xf, label) in edges {
            adj.entry(parent).or_default().push((child, xf, label));
        }

        let mut ctx = AssemblyCtx {
            adj: &adj,
            rep_to_mesh,
            meshes,
            instances: Vec::new(),
            visiting: BTreeSet::new(),
        };
        for root in roots {
            ctx.traverse(root, MAT4_ID, 0)?;
        }

        if ctx.instances.is_empty() {
            return Ok(rep_to_mesh
                .values()
                .map(|&mi| make_instance(&meshes[mi].slug, mi, MAT4_ID, &meshes[mi]))
                .collect());
        }
        Ok(ctx.instances)
    }

    fn nauo_name_from_pds(&self, pds_id: u32) -> Option<String> {
        let pds = self.entities.get(&pds_id)?;
        let nauo_id = pds.args.get(2)?.as_ref()?;
        let nauo = self.entities.get(&nauo_id)?;
        let n = nauo.args.get(1).and_then(StepVal::as_str).unwrap_or("");
        let id = nauo.args.first().and_then(StepVal::as_str).unwrap_or("");
        if !n.is_empty() {
            Some(n.to_string())
        } else if !id.is_empty() {
            Some(id.to_string())
        } else {
            None
        }
    }

    fn eval_item_defined_transform(&self, idt_id: u32) -> Result<[f64; 16], Refusal> {
        let ent = self.get(idt_id)?;
        let ax1_id = ent
            .args
            .get(2)
            .and_then(StepVal::as_ref)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "ITEM_DEFINED_TRANSFORMATION missing transform_item_1".into(),
            })?;
        let ax2_id = ent
            .args
            .get(3)
            .and_then(StepVal::as_ref)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "ITEM_DEFINED_TRANSFORMATION missing transform_item_2".into(),
            })?;
        let f1 = self.read_axis2(ax1_id)?;
        let f2 = self.read_axis2(ax2_id)?;
        Ok(mat4_mul(&f2.to_mat4(), &f1.to_inv_mat4()))
    }

    fn tessellate_shell(
        &self,
        shell_id: u32,
        opts: &ImportOptions,
        buf: &mut MeshBuf,
    ) -> Result<(), Refusal> {
        let shell = self.get(shell_id)?;
        let Some(faces) = shell.args.get(1).and_then(StepVal::as_list) else {
            return Ok(());
        };
        for fval in faces {
            if let Some(fid) = fval.as_ref() {
                self.tessellate_face(fid, opts, buf)?;
            }
        }
        Ok(())
    }

    fn tessellate_face(
        &self,
        face_id: u32,
        opts: &ImportOptions,
        buf: &mut MeshBuf,
    ) -> Result<(), Refusal> {
        let face = self.get(face_id)?;
        if face.kind != "ADVANCED_FACE" {
            return Ok(());
        }
        let bounds = face
            .args
            .get(1)
            .and_then(StepVal::as_list)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("ADVANCED_FACE #{face_id} missing bounds"),
            })?;
        let surf_id = face
            .args
            .get(2)
            .and_then(StepVal::as_ref)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("ADVANCED_FACE #{face_id} missing surface"),
            })?;
        let same_sense = face.args.get(3).and_then(StepVal::as_bool).unwrap_or(true);
        let surf = self.read_surface(surf_id)?;

        let mut outer_loops: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut inner_loops: Vec<Vec<[f64; 3]>> = Vec::new();

        for bval in bounds {
            let Some(bid) = bval.as_ref() else {
                continue;
            };
            let bent = self.get(bid)?;
            let loop_id = bent
                .args
                .get(1)
                .and_then(StepVal::as_ref)
                .ok_or_else(|| Refusal {
                    rule: "CAD-INVALID",
                    detail: format!("FACE_BOUND #{bid} missing loop"),
                })?;
            let bound_sense = bent.args.get(2).and_then(StepVal::as_bool).unwrap_or(true);
            let mut pts = self.sample_edge_loop(loop_id, opts)?;
            if !bound_sense {
                pts.reverse();
            }
            if pts.len() >= 3 {
                if bent.kind == "FACE_OUTER_BOUND" {
                    outer_loops.push(pts);
                } else {
                    inner_loops.push(pts);
                }
            }
        }

        if outer_loops.is_empty() && !inner_loops.is_empty() {
            outer_loops.push(inner_loops.remove(0));
        }
        if outer_loops.is_empty() {
            return Ok(());
        }

        // Special handling for seamless closed cylinders/cones (two circular loops at different v).
        if matches!(surf, Surface::Cylinder { .. } | Surface::Cone { .. })
            && outer_loops.len() + inner_loops.len() == 2
        {
            let all_loops: Vec<&Vec<[f64; 3]>> =
                outer_loops.iter().chain(inner_loops.iter()).collect();
            if try_tessellate_closed_revolved_strip(
                &surf,
                all_loops[0],
                all_loops[1],
                same_sense,
                buf,
            ) {
                return Ok(());
            }
        }

        let outer_uv = project_loop_uv(&surf, &outer_loops[0]);
        let ref_u = outer_uv.first().map_or(0.0, |p| p[0]);
        let holes_uv: Vec<Vec<[f64; 2]>> = outer_loops
            .iter()
            .skip(1)
            .chain(inner_loops.iter())
            .map(|l| {
                let mut uv = project_loop_uv(&surf, l);
                align_periodic_u(&surf, &mut uv, ref_u);
                uv
            })
            .collect();

        let (pts_uv, tris) = triangulate_polygon_with_holes(&outer_uv, &holes_uv);
        emit_surface_tris(&surf, &pts_uv, &tris, same_sense, buf);
        Ok(())
    }

    fn read_surface(&self, id: u32) -> Result<Surface, Refusal> {
        let ent = self.get(id)?;
        match ent.kind.as_str() {
            "PLANE" => {
                let ax = self.read_axis2(ent.args.get(1).and_then(StepVal::as_ref).unwrap_or(0))?;
                Ok(Surface::Plane(ax))
            }
            "CYLINDRICAL_SURFACE" => {
                let ax = self.read_axis2(ent.args.get(1).and_then(StepVal::as_ref).unwrap_or(0))?;
                let r = ent.args.get(2).and_then(StepVal::as_f64).unwrap_or(1.0);
                Ok(Surface::Cylinder {
                    frame: ax,
                    radius: r,
                })
            }
            "CONICAL_SURFACE" => {
                let ax = self.read_axis2(ent.args.get(1).and_then(StepVal::as_ref).unwrap_or(0))?;
                let r = ent.args.get(2).and_then(StepVal::as_f64).unwrap_or(1.0);
                let semi = ent.args.get(3).and_then(StepVal::as_f64).unwrap_or(0.0);
                Ok(Surface::Cone {
                    frame: ax,
                    radius: r,
                    semi_angle: semi,
                })
            }
            "SPHERICAL_SURFACE" => {
                let ax = self.read_axis2(ent.args.get(1).and_then(StepVal::as_ref).unwrap_or(0))?;
                let r = ent.args.get(2).and_then(StepVal::as_f64).unwrap_or(1.0);
                Ok(Surface::Sphere {
                    frame: ax,
                    radius: r,
                })
            }
            "TOROIDAL_SURFACE" => {
                let ax = self.read_axis2(ent.args.get(1).and_then(StepVal::as_ref).unwrap_or(0))?;
                let major = ent.args.get(2).and_then(StepVal::as_f64).unwrap_or(2.0);
                let minor = ent.args.get(3).and_then(StepVal::as_f64).unwrap_or(0.5);
                Ok(Surface::Torus {
                    frame: ax,
                    major_r: major,
                    minor_r: minor,
                })
            }
            other => refuse(
                "CAD-UNSUPPORTED",
                format!("unsupported STEP surface type '{other}' (#{id})"),
            ),
        }
    }

    fn sample_edge_loop(
        &self,
        loop_id: u32,
        opts: &ImportOptions,
    ) -> Result<Vec<[f64; 3]>, Refusal> {
        let ent = self.get(loop_id)?;
        let Some(edges) = ent.args.get(1).and_then(StepVal::as_list) else {
            return Ok(Vec::new());
        };
        let mut pts = Vec::new();
        for ev in edges {
            let Some(oe_id) = ev.as_ref() else {
                continue;
            };
            let oe = self.get(oe_id)?;
            let ec_id = oe
                .args
                .get(3)
                .and_then(StepVal::as_ref)
                .ok_or_else(|| Refusal {
                    rule: "CAD-INVALID",
                    detail: format!("ORIENTED_EDGE #{oe_id} missing EDGE_CURVE"),
                })?;
            let oe_orient = oe.args.get(4).and_then(StepVal::as_bool).unwrap_or(true);
            let mut seg = self.sample_edge_curve(ec_id, opts)?;
            if !oe_orient {
                seg.reverse();
            }
            // Append all points except the final endpoint (shared with next edge's start).
            if seg.len() >= 2 {
                pts.extend_from_slice(&seg[..seg.len() - 1]);
            }
        }
        Ok(pts)
    }

    fn sample_edge_curve(
        &self,
        ec_id: u32,
        opts: &ImportOptions,
    ) -> Result<Vec<[f64; 3]>, Refusal> {
        let ec = self.get(ec_id)?;
        let v1_id = ec
            .args
            .get(1)
            .and_then(StepVal::as_ref)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("EDGE_CURVE #{ec_id} missing start vertex"),
            })?;
        let v2_id = ec
            .args
            .get(2)
            .and_then(StepVal::as_ref)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("EDGE_CURVE #{ec_id} missing end vertex"),
            })?;
        let curve_id = ec
            .args
            .get(3)
            .and_then(StepVal::as_ref)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("EDGE_CURVE #{ec_id} missing curve"),
            })?;
        let same_sense = ec.args.get(4).and_then(StepVal::as_bool).unwrap_or(true);

        let p_start = self.read_vertex_point(v1_id)?;
        let p_end = self.read_vertex_point(v2_id)?;
        let (a, b) = if same_sense {
            (p_start, p_end)
        } else {
            (p_end, p_start)
        };

        let mut pts = self.sample_curve_between(curve_id, a, b, opts)?;
        if !same_sense {
            pts.reverse();
        }
        Ok(pts)
    }

    fn read_vertex_point(&self, vid: u32) -> Result<[f64; 3], Refusal> {
        let v = self.get(vid)?;
        let pid = v
            .args
            .get(1)
            .and_then(StepVal::as_ref)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: format!("VERTEX_POINT #{vid} missing CARTESIAN_POINT"),
            })?;
        self.read_point(pid)
    }

    fn sample_curve_between(
        &self,
        curve_id: u32,
        a: [f64; 3],
        b: [f64; 3],
        opts: &ImportOptions,
    ) -> Result<Vec<[f64; 3]>, Refusal> {
        let c = self.get(curve_id)?;
        match c.kind.as_str() {
            "LINE" => Ok(vec![a, b]),
            "CIRCLE" => self.sample_circle(c, a, b, opts),
            "ELLIPSE" => self.sample_ellipse(c, a, b, opts),
            "HYPERBOLA" => self.sample_hyperbola(c, a, b, opts),
            "PARABOLA" => self.sample_parabola(c, a, b, opts),
            "B_SPLINE_CURVE_WITH_KNOTS" => self.sample_bspline(c, opts),
            _ if c.find_part("B_SPLINE_CURVE_WITH_KNOTS").is_some() => self.sample_bspline(c, opts),
            other => refuse(
                "CAD-UNSUPPORTED",
                format!("unsupported STEP curve type '{other}' (#{curve_id})"),
            ),
        }
    }

    fn sample_circle(
        &self,
        c: &StepEntity,
        a: [f64; 3],
        b: [f64; 3],
        opts: &ImportOptions,
    ) -> Result<Vec<[f64; 3]>, Refusal> {
        let ax = self.read_axis2(c.args.get(1).and_then(StepVal::as_ref).unwrap_or(0))?;
        let r = c.args.get(2).and_then(StepVal::as_f64).unwrap_or(1.0);
        let t0 = ax.angle_of(a);
        let mut t1 = ax.angle_of(b);
        let mut sweep = (t1 - t0).rem_euclid(TAU);
        if sweep < 1e-6 || v3_norm(v3_sub(a, b)) < 1e-6 {
            sweep = TAU;
            t1 = t0 + TAU;
        } else {
            t1 = t0 + sweep;
        }
        let steps = arc_steps(r, sweep, opts);
        let mut pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let ang = t0 + (t1 - t0) * (i as f64 / steps as f64);
            let (s, cs) = ang.sin_cos();
            pts.push(ax.point(r * cs, r * s, 0.0));
        }
        Ok(pts)
    }

    fn sample_ellipse(
        &self,
        c: &StepEntity,
        a: [f64; 3],
        b: [f64; 3],
        opts: &ImportOptions,
    ) -> Result<Vec<[f64; 3]>, Refusal> {
        let ax = self.read_axis2(c.args.get(1).and_then(StepVal::as_ref).unwrap_or(0))?;
        let rx = c.args.get(2).and_then(StepVal::as_f64).unwrap_or(1.0);
        let ry = c.args.get(3).and_then(StepVal::as_f64).unwrap_or(1.0);
        let la = ax.to_local(a);
        let lb = ax.to_local(b);
        let t0 = (la[1] / ry.max(1e-12)).atan2(la[0] / rx.max(1e-12));
        let mut sweep = ((lb[1] / ry.max(1e-12)).atan2(lb[0] / rx.max(1e-12)) - t0).rem_euclid(TAU);
        if sweep < 1e-6 || v3_norm(v3_sub(a, b)) < 1e-6 {
            sweep = TAU;
        }
        let steps = arc_steps(rx.max(ry), sweep, opts);
        let mut pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let ang = t0 + sweep * (i as f64 / steps as f64);
            let (s, cs) = ang.sin_cos();
            pts.push(ax.point(rx * cs, ry * s, 0.0));
        }
        Ok(pts)
    }

    fn sample_hyperbola(
        &self,
        c: &StepEntity,
        a: [f64; 3],
        b: [f64; 3],
        opts: &ImportOptions,
    ) -> Result<Vec<[f64; 3]>, Refusal> {
        let ax = self.read_axis2(c.args.get(1).and_then(StepVal::as_ref).unwrap_or(0))?;
        let rx = c.args.get(2).and_then(StepVal::as_f64).unwrap_or(1.0);
        let ry = c.args.get(3).and_then(StepVal::as_f64).unwrap_or(1.0);
        let la = ax.to_local(a);
        let lb = ax.to_local(b);
        let t0 = (la[1] / ry.max(1e-12)).asinh();
        let t1 = (lb[1] / ry.max(1e-12)).asinh();
        let steps = ((t1 - t0).abs() / opts.angle_tol_deg.to_radians().max(0.05))
            .ceil()
            .clamp(4.0, 64.0) as usize;
        let mut pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = t0 + (t1 - t0) * (i as f64 / steps as f64);
            pts.push(ax.point(rx * t.cosh(), ry * t.sinh(), 0.0));
        }
        Ok(pts)
    }

    fn sample_parabola(
        &self,
        c: &StepEntity,
        a: [f64; 3],
        b: [f64; 3],
        opts: &ImportOptions,
    ) -> Result<Vec<[f64; 3]>, Refusal> {
        let ax = self.read_axis2(c.args.get(1).and_then(StepVal::as_ref).unwrap_or(0))?;
        let focal = c
            .args
            .get(2)
            .and_then(StepVal::as_f64)
            .unwrap_or(1.0)
            .max(1e-12);
        let la = ax.to_local(a);
        let lb = ax.to_local(b);
        let t0 = la[1] / (2.0 * focal);
        let t1 = lb[1] / (2.0 * focal);
        let steps = ((t1 - t0).abs() / opts.angle_tol_deg.to_radians().max(0.05))
            .ceil()
            .clamp(4.0, 64.0) as usize;
        let mut pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = t0 + (t1 - t0) * (i as f64 / steps as f64);
            pts.push(ax.point(focal * t * t, 2.0 * focal * t, 0.0));
        }
        Ok(pts)
    }

    fn sample_bspline(
        &self,
        c: &StepEntity,
        opts: &ImportOptions,
    ) -> Result<Vec<[f64; 3]>, Refusal> {
        let (deg_raw, ctrl_refs, mults, knots) = extract_bspline_parts(c)?;
        if !(1..=MAX_BSPLINE_DEGREE as i64).contains(&deg_raw) {
            return refuse(
                "CAD-INVALID",
                format!("B-spline degree {deg_raw} out of bounds 1..={MAX_BSPLINE_DEGREE}"),
            );
        }
        let deg = deg_raw as usize;

        let mut ctrl = Vec::with_capacity(ctrl_refs.len());
        for cr in ctrl_refs {
            let cid = cr.as_ref().ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "B-spline control point is not a ref".into(),
            })?;
            ctrl.push(self.read_point(cid)?);
        }

        let weights = extract_bspline_weights(c, ctrl.len())?;
        let knot_vec = expand_bspline_knots(mults, knots)?;
        if knot_vec.len() < ctrl.len() + deg + 1 || ctrl.is_empty() {
            return Ok(ctrl);
        }

        let u_min = knot_vec[deg];
        let u_max = knot_vec[ctrl.len()];
        let steps = ((ctrl.len() * 4) as f64 * (15.0 / opts.angle_tol_deg.max(1.0)))
            .ceil()
            .clamp(8.0, 64.0) as usize;
        let mut pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let u = u_min + (u_max - u_min) * (i as f64 / steps as f64);
            pts.push(eval_nurbs_curve(&ctrl, &weights, &knot_vec, deg, u));
        }
        Ok(pts)
    }
}

fn extract_bspline_parts(
    c: &StepEntity,
) -> Result<(i64, &[StepVal], &[StepVal], &[StepVal]), Refusal> {
    if c.kind == "B_SPLINE_CURVE_WITH_KNOTS" {
        let deg = c
            .args
            .get(1)
            .and_then(StepVal::as_i64)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "B_SPLINE_CURVE_WITH_KNOTS missing degree".into(),
            })?;
        let ctrl = c
            .args
            .get(2)
            .and_then(StepVal::as_list)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "B_SPLINE_CURVE_WITH_KNOTS missing control points".into(),
            })?;
        let m = c
            .args
            .get(6)
            .and_then(StepVal::as_list)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "B_SPLINE_CURVE_WITH_KNOTS missing multiplicities".into(),
            })?;
        let k = c
            .args
            .get(7)
            .and_then(StepVal::as_list)
            .ok_or_else(|| Refusal {
                rule: "CAD-INVALID",
                detail: "B_SPLINE_CURVE_WITH_KNOTS missing knots".into(),
            })?;
        return Ok((deg, ctrl, m, k));
    }
    let bsc = c.find_part("B_SPLINE_CURVE").ok_or_else(|| Refusal {
        rule: "CAD-INVALID",
        detail: "complex B-spline missing B_SPLINE_CURVE".into(),
    })?;
    let bsk = c
        .find_part("B_SPLINE_CURVE_WITH_KNOTS")
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "complex B-spline missing B_SPLINE_CURVE_WITH_KNOTS".into(),
        })?;
    let deg = bsc
        .first()
        .and_then(StepVal::as_i64)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "complex B_SPLINE_CURVE missing degree".into(),
        })?;
    let ctrl = bsc
        .get(1)
        .and_then(StepVal::as_list)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "complex B_SPLINE_CURVE missing control points".into(),
        })?;
    let m = bsk
        .first()
        .and_then(StepVal::as_list)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "complex B_SPLINE_CURVE_WITH_KNOTS missing multiplicities".into(),
        })?;
    let k = bsk
        .get(1)
        .and_then(StepVal::as_list)
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "complex B_SPLINE_CURVE_WITH_KNOTS missing knots".into(),
        })?;
    Ok((deg, ctrl, m, k))
}

fn extract_bspline_weights(c: &StepEntity, ctrl_len: usize) -> Result<Vec<f64>, Refusal> {
    let Some(raw) = c
        .find_part("RATIONAL_B_SPLINE_CURVE")
        .and_then(|a| a.first().and_then(StepVal::as_list))
    else {
        return Ok(vec![1.0; ctrl_len]);
    };
    if raw.len() != ctrl_len {
        return refuse(
            "CAD-INVALID",
            "B-spline weight count != control point count",
        );
    }
    let mut out = Vec::with_capacity(ctrl_len);
    for v in raw {
        let w = v.as_f64().ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "non-numeric B-spline weight".into(),
        })?;
        if !w.is_finite() || w <= 0.0 {
            return refuse("R-write", "B-spline weight must be finite and positive");
        }
        out.push(w);
    }
    Ok(out)
}

fn expand_bspline_knots(mults: &[StepVal], knots: &[StepVal]) -> Result<Vec<f64>, Refusal> {
    let mut knot_vec = Vec::new();
    for (m, k) in mults.iter().zip(knots.iter()) {
        let cnt_i = m.as_i64().unwrap_or(1);
        if cnt_i < 0 || cnt_i as usize > MAX_BSPLINE_KNOTS {
            return refuse(
                "CAD-INVALID",
                format!("B-spline knot multiplicity {cnt_i} out of bounds"),
            );
        }
        let cnt = cnt_i as usize;
        if knot_vec.len().saturating_add(cnt) > MAX_BSPLINE_KNOTS {
            return refuse("CAD-INVALID", "B-spline knot vector exceeds 4096 entries");
        }
        let kv = k.as_f64().ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "non-numeric B-spline knot".into(),
        })?;
        if !kv.is_finite() {
            return refuse("R-write", "non-finite B-spline knot");
        }
        for _ in 0..cnt {
            knot_vec.push(kv);
        }
    }
    Ok(knot_vec)
}

/// Iterative Cox-de Boor NURBS evaluation (O(n * deg^2), zero recursion).
fn eval_nurbs_curve(
    ctrl: &[[f64; 3]],
    weights: &[f64],
    knots: &[f64],
    deg: usize,
    u: f64,
) -> [f64; 3] {
    let n = ctrl.len();
    let u_max = knots[n];
    if (u - u_max).abs() <= 1e-12 {
        return ctrl[n - 1];
    }
    let m = knots.len().saturating_sub(1);
    let mut basis = vec![0.0_f64; m];
    for i in 0..m {
        if u >= knots[i] && u < knots[i + 1] {
            basis[i] = 1.0;
        }
    }
    for p in 1..=deg {
        let mut next = vec![0.0_f64; m.saturating_sub(p)];
        for i in 0..next.len() {
            let d1 = knots[i + p] - knots[i];
            let d2 = knots[i + p + 1] - knots[i + 1];
            let left = if d1.abs() > 1e-14 {
                ((u - knots[i]) / d1) * basis[i]
            } else {
                0.0
            };
            let right = if d2.abs() > 1e-14 {
                ((knots[i + p + 1] - u) / d2) * basis[i + 1]
            } else {
                0.0
            };
            next[i] = left + right;
        }
        basis = next;
    }

    let mut num = [0.0; 3];
    let mut den = 0.0;
    for i in 0..n.min(basis.len()) {
        let b = basis[i] * weights[i];
        num[0] += b * ctrl[i][0];
        num[1] += b * ctrl[i][1];
        num[2] += b * ctrl[i][2];
        den += b;
    }
    if den.abs() > 1e-14 {
        [num[0] / den, num[1] / den, num[2] / den]
    } else {
        ctrl[0]
    }
}

fn arc_steps(radius: f64, sweep_rad: f64, opts: &ImportOptions) -> usize {
    let ang_step = opts.angle_tol_deg.to_radians().max(0.05);
    let by_angle = (sweep_rad / ang_step).ceil();
    let chord_tol = opts.chord_tol_mm.max(1e-3);
    let by_chord = if radius > chord_tol {
        let half_ang = (1.0 - chord_tol / radius).clamp(-1.0, 1.0).acos();
        if half_ang > 1e-6 {
            (sweep_rad / (2.0 * half_ang)).ceil()
        } else {
            4.0
        }
    } else {
        4.0
    };
    by_angle.max(by_chord).clamp(4.0, 96.0) as usize
}

#[derive(Debug, Clone, Copy)]
struct Frame3 {
    origin: [f64; 3],
    x: [f64; 3],
    y: [f64; 3],
    z: [f64; 3],
}

impl Frame3 {
    fn point(&self, lx: f64, ly: f64, lz: f64) -> [f64; 3] {
        [
            self.origin[0] + lx * self.x[0] + ly * self.y[0] + lz * self.z[0],
            self.origin[1] + lx * self.x[1] + ly * self.y[1] + lz * self.z[1],
            self.origin[2] + lx * self.x[2] + ly * self.y[2] + lz * self.z[2],
        ]
    }

    fn dir(&self, lx: f64, ly: f64, lz: f64) -> [f64; 3] {
        [
            lx * self.x[0] + ly * self.y[0] + lz * self.z[0],
            lx * self.x[1] + ly * self.y[1] + lz * self.z[1],
            lx * self.x[2] + ly * self.y[2] + lz * self.z[2],
        ]
    }

    fn to_local(self, p: [f64; 3]) -> [f64; 3] {
        let d = v3_sub(p, self.origin);
        [v3_dot(d, self.x), v3_dot(d, self.y), v3_dot(d, self.z)]
    }

    fn angle_of(&self, p: [f64; 3]) -> f64 {
        let l = self.to_local(p);
        l[1].atan2(l[0])
    }

    fn to_mat4(self) -> [f64; 16] {
        [
            self.x[0],
            self.x[1],
            self.x[2],
            0.0,
            self.y[0],
            self.y[1],
            self.y[2],
            0.0,
            self.z[0],
            self.z[1],
            self.z[2],
            0.0,
            self.origin[0],
            self.origin[1],
            self.origin[2],
            1.0,
        ]
    }

    fn to_inv_mat4(self) -> [f64; 16] {
        let tx = -v3_dot(self.x, self.origin);
        let ty = -v3_dot(self.y, self.origin);
        let tz = -v3_dot(self.z, self.origin);
        [
            self.x[0], self.y[0], self.z[0], 0.0, self.x[1], self.y[1], self.z[1], 0.0, self.x[2],
            self.y[2], self.z[2], 0.0, tx, ty, tz, 1.0,
        ]
    }
}

fn arbitrary_perp(z: [f64; 3]) -> [f64; 3] {
    let cand = if z[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    v3_normalize(v3_cross(z, cand), [1.0, 0.0, 0.0])
}

#[derive(Debug, Clone, Copy)]
enum Surface {
    Plane(Frame3),
    Cylinder {
        frame: Frame3,
        radius: f64,
    },
    Cone {
        frame: Frame3,
        radius: f64,
        semi_angle: f64,
    },
    Sphere {
        frame: Frame3,
        radius: f64,
    },
    Torus {
        frame: Frame3,
        major_r: f64,
        minor_r: f64,
    },
}

impl Surface {
    fn is_u_periodic(&self) -> bool {
        !matches!(self, Self::Plane(_))
    }

    fn uv_of(&self, p: [f64; 3]) -> [f64; 2] {
        match *self {
            Self::Plane(f) => {
                let l = f.to_local(p);
                [l[0], l[1]]
            }
            Self::Cylinder { frame, .. } | Self::Cone { frame, .. } => {
                let l = frame.to_local(p);
                [l[1].atan2(l[0]), l[2]]
            }
            Self::Sphere { frame, radius } => {
                let l = frame.to_local(p);
                let u = l[1].atan2(l[0]);
                let v = (l[2] / radius.max(1e-12)).clamp(-1.0, 1.0).asin();
                [u, v]
            }
            Self::Torus { frame, major_r, .. } => {
                let l = frame.to_local(p);
                let u = l[1].atan2(l[0]);
                let rho = l[0].hypot(l[1]) - major_r;
                let v = l[2].atan2(rho);
                [u, v]
            }
        }
    }

    fn eval(&self, u: f64, v: f64) -> ([f64; 3], [f64; 3]) {
        match *self {
            Self::Plane(f) => (f.point(u, v, 0.0), f.z),
            Self::Cylinder { frame, radius } => {
                let (s, c) = u.sin_cos();
                (frame.point(radius * c, radius * s, v), frame.dir(c, s, 0.0))
            }
            Self::Cone {
                frame,
                radius,
                semi_angle,
            } => {
                let (s, c) = u.sin_cos();
                let r = radius + v * semi_angle.tan();
                let (sa, ca) = semi_angle.sin_cos();
                let n = v3_normalize(frame.dir(c * ca, s * ca, -sa), frame.z);
                (frame.point(r * c, r * s, v), n)
            }
            Self::Sphere { frame, radius } => {
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let nx = cv * cu;
                let ny = cv * su;
                let nz = sv;
                (
                    frame.point(radius * nx, radius * ny, radius * nz),
                    frame.dir(nx, ny, nz),
                )
            }
            Self::Torus {
                frame,
                major_r,
                minor_r,
            } => {
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let r = major_r + minor_r * cv;
                let p = frame.point(r * cu, r * su, minor_r * sv);
                let n = v3_normalize(frame.dir(cv * cu, cv * su, sv), frame.z);
                (p, n)
            }
        }
    }
}

fn project_loop_uv(surf: &Surface, pts: &[[f64; 3]]) -> Vec<[f64; 2]> {
    let mut uvs: Vec<[f64; 2]> = pts.iter().map(|&p| surf.uv_of(p)).collect();
    if surf.is_u_periodic() && uvs.len() > 1 {
        for i in 1..uvs.len() {
            let mut du = uvs[i][0] - uvs[i - 1][0];
            while du > PI {
                uvs[i][0] -= TAU;
                du -= TAU;
            }
            while du < -PI {
                uvs[i][0] += TAU;
                du += TAU;
            }
        }
    }
    uvs
}

fn align_periodic_u(surf: &Surface, uvs: &mut [[f64; 2]], ref_u: f64) {
    if !surf.is_u_periodic() || uvs.is_empty() {
        return;
    }
    let avg_u = uvs.iter().map(|p| p[0]).sum::<f64>() / uvs.len() as f64;
    let shift = ((ref_u - avg_u) / TAU).round() * TAU;
    if shift.abs() > 1e-6 {
        for p in uvs {
            p[0] += shift;
        }
    }
}

/// Handle seamless closed cylindrical/conical bands bounded by two closed rings at `v0` and `v1`.
fn try_tessellate_closed_revolved_strip(
    surf: &Surface,
    loop_a: &[[f64; 3]],
    loop_b: &[[f64; 3]],
    same_sense: bool,
    buf: &mut MeshBuf,
) -> bool {
    let uv_a = project_loop_uv(surf, loop_a);
    let uv_b = project_loop_uv(surf, loop_b);
    if uv_a.len() < 4 || uv_b.len() < 4 {
        return false;
    }
    let span_u = |uv: &[[f64; 2]]| {
        let min_u = uv.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
        let max_u = uv.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        max_u - min_u
    };
    if span_u(&uv_a) < 1.5 * PI || span_u(&uv_b) < 1.5 * PI {
        return false;
    }
    let v_a = uv_a.iter().map(|p| p[1]).sum::<f64>() / uv_a.len() as f64;
    let v_b = uv_b.iter().map(|p| p[1]).sum::<f64>() / uv_b.len() as f64;
    if (v_a - v_b).abs() < 1e-6 {
        return false;
    }
    let (v0, v1) = if v_a < v_b { (v_a, v_b) } else { (v_b, v_a) };
    let segs = uv_a.len().max(uv_b.len()).clamp(12, 64);

    let flip = if same_sense { 1.0 } else { -1.0 };
    for i in 0..segs {
        let u0 = TAU * (i as f64 / segs as f64);
        let u1 = TAU * ((i + 1) as f64 / segs as f64);
        let (p00, n00) = surf.eval(u0, v0);
        let (p10, n10) = surf.eval(u1, v0);
        let (p11, n11) = surf.eval(u1, v1);
        let (p01, n01) = surf.eval(u0, v1);
        buf.push_oriented_tri(
            [p00, p10, p11],
            [
                v3_scale(n00, flip),
                v3_scale(n10, flip),
                v3_scale(n11, flip),
            ],
        );
        buf.push_oriented_tri(
            [p00, p11, p01],
            [
                v3_scale(n00, flip),
                v3_scale(n11, flip),
                v3_scale(n01, flip),
            ],
        );
    }
    true
}

fn emit_surface_tris(
    surf: &Surface,
    pts_uv: &[[f64; 2]],
    tris: &[[usize; 3]],
    same_sense: bool,
    buf: &mut MeshBuf,
) {
    let flip = if same_sense { 1.0 } else { -1.0 };
    for &[i0, i1, i2] in tris {
        let (p0, n0) = surf.eval(pts_uv[i0][0], pts_uv[i0][1]);
        let (p1, n1) = surf.eval(pts_uv[i1][0], pts_uv[i1][1]);
        let (p2, n2) = surf.eval(pts_uv[i2][0], pts_uv[i2][1]);
        buf.push_oriented_tri(
            [p0, p1, p2],
            [v3_scale(n0, flip), v3_scale(n1, flip), v3_scale(n2, flip)],
        );
    }
}

struct MeshBuf {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

impl MeshBuf {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_oriented_tri(&mut self, pts: [[f64; 3]; 3], nrms: [[f64; 3]; 3]) {
        let [p0, p1, p2] = pts;
        let [n0, n1, n2] = nrms;
        let geo = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
        if v3_norm(geo) <= 1e-12 {
            return;
        }
        let avg_n = v3_add(v3_add(n0, n1), n2);
        let base = self.positions.len() as u32;
        if v3_dot(geo, avg_n) >= 0.0 {
            self.push_vert(p0, n0);
            self.push_vert(p1, n1);
            self.push_vert(p2, n2);
        } else {
            self.push_vert(p0, n0);
            self.push_vert(p2, n2);
            self.push_vert(p1, n1);
        }
        self.indices.push(base);
        self.indices.push(base + 1);
        self.indices.push(base + 2);
    }

    fn push_vert(&mut self, p: [f64; 3], n: [f64; 3]) {
        let un = v3_normalize(n, [0.0, 0.0, 1.0]);
        self.positions.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        self.normals
            .push([un[0] as f32, un[1] as f32, un[2] as f32]);
    }
}

struct AssemblyCtx<'a> {
    adj: &'a BTreeMap<u32, Vec<(u32, [f64; 16], String)>>,
    rep_to_mesh: &'a BTreeMap<u32, usize>,
    meshes: &'a [CanonicalMesh],
    instances: Vec<MeshInstance>,
    visiting: BTreeSet<u32>,
}

impl AssemblyCtx<'_> {
    fn traverse(&mut self, rep_id: u32, world_mat: [f64; 16], depth: usize) -> Result<(), Refusal> {
        if depth > 32 {
            return refuse("CAD-INVALID", "STEP assembly nesting exceeds depth 32");
        }
        if !self.visiting.insert(rep_id) {
            return refuse(
                "CAD-INVALID",
                format!("STEP assembly cycle at rep #{rep_id}"),
            );
        }
        if let Some(children) = self.adj.get(&rep_id) {
            for (child_rep, local_xf, label) in children {
                let child_world = mat4_mul(&world_mat, local_xf);
                if let Some(&mi) = self.rep_to_mesh.get(child_rep) {
                    if self.instances.len() >= MAX_STEP_INSTANCES {
                        return refuse("CAD-INVALID", "STEP assembly exceeds 16384 instances");
                    }
                    self.instances
                        .push(make_instance(label, mi, child_world, &self.meshes[mi]));
                } else {
                    self.traverse(*child_rep, child_world, depth + 1)?;
                }
            }
        }
        self.visiting.remove(&rep_id);
        Ok(())
    }
}

fn make_instance(
    label: &str,
    mi: usize,
    world_mat: [f64; 16],
    mesh: &CanonicalMesh,
) -> MeshInstance {
    let (t, r, s) = mat4_decompose_trs(&world_mat);
    let c = mesh.material.base_color;
    MeshInstance {
        id: label.to_string(),
        name: label.to_string(),
        mesh_index: Some(mi),
        translation: t,
        rotation: r,
        scale: s,
        color: [
            f64::from(c[0]),
            f64::from(c[1]),
            f64::from(c[2]),
            f64::from(c[3]),
        ],
        parent: None,
    }
}

// --- STEP Lexer / Statement Parser ---

fn strip_step_comments(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            let next = advance_step_string(bytes, i);
            out.push_str(&s[i..next]);
            i = next;
        } else if bytes[i..].starts_with(b"/*") {
            i = skip_block_comment(bytes, i + 2);
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn advance_step_string(bytes: &[u8], start: usize) -> usize {
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            if bytes.get(i + 1) == Some(&b'\'') {
                i += 2;
                continue;
            }
            return i + 1;
        }
        i += 1;
    }
    bytes.len()
}

fn skip_block_comment(bytes: &[u8], mut i: usize) -> usize {
    while i + 1 < bytes.len() {
        if bytes[i] == b'*' && bytes[i + 1] == b'/' {
            return i + 2;
        }
        i += 1;
    }
    bytes.len()
}

fn find_statement_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            i = advance_step_string(bytes, i);
        } else if bytes[i] == b';' {
            return i;
        } else {
            i += 1;
        }
    }
    bytes.len()
}

fn skip_to_semicolon(bytes: &[u8], start: usize) -> usize {
    (find_statement_end(bytes, start) + 1).min(bytes.len())
}

fn parse_entity_stmt(stmt: &str) -> Result<Option<(u32, StepEntity)>, Refusal> {
    let Some(rest) = stmt.trim().strip_prefix('#') else {
        return Ok(None);
    };
    let Some((id_str, rhs)) = rest.split_once('=') else {
        return Ok(None);
    };
    let Ok(id) = id_str.trim().parse::<u32>() else {
        return Ok(None);
    };
    let mut cur = CursorStr::new(rhs.trim());
    let ent = if cur.peek() == Some(b'(') {
        parse_complex_entity(&mut cur)?
    } else {
        parse_simple_entity(&mut cur)?
    };
    Ok(Some((id, ent)))
}

fn parse_complex_entity(cur: &mut CursorStr<'_>) -> Result<StepEntity, Refusal> {
    cur.next();
    let mut parts = Vec::new();
    loop {
        cur.skip_ws();
        if cur.peek() == Some(b')') || cur.is_eof() {
            break;
        }
        let before = cur.pos;
        let kind = cur.read_ident();
        cur.skip_ws();
        let args = if cur.peek() == Some(b'(') {
            cur.parse_paren_list(0)?
        } else {
            Vec::new()
        };
        if cur.pos == before {
            return refuse("CAD-INVALID", "unexpected token in STEP complex entity");
        }
        if !kind.is_empty() {
            parts.push((kind, args));
        }
    }
    let (kind, args) = parts
        .first()
        .cloned()
        .unwrap_or_else(|| (String::new(), Vec::new()));
    Ok(StepEntity { kind, args, parts })
}

fn parse_simple_entity(cur: &mut CursorStr<'_>) -> Result<StepEntity, Refusal> {
    let kind = cur.read_ident();
    cur.skip_ws();
    let args = if cur.peek() == Some(b'(') {
        cur.parse_paren_list(0)?
    } else {
        Vec::new()
    };
    Ok(StepEntity {
        kind,
        args,
        parts: Vec::new(),
    })
}

struct CursorStr<'a> {
    s: &'a str,
    pos: usize,
}

impl<'a> CursorStr<'a> {
    fn new(s: &'a str) -> Self {
        Self { s, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.s.len()
    }

    fn peek(&self) -> Option<u8> {
        self.s.as_bytes().get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn read_ident(&mut self) -> String {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.s[start..self.pos].to_string()
    }

    fn parse_paren_list(&mut self, depth: usize) -> Result<Vec<StepVal>, Refusal> {
        if depth > MAX_STEP_NESTING_DEPTH {
            return refuse("CAD-INVALID", "STEP nesting depth exceeds 64");
        }
        if self.next() != Some(b'(') {
            return refuse("CAD-INVALID", "STEP expected '('");
        }
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b')') {
                self.next();
                break;
            }
            if self.is_eof() {
                break;
            }
            out.push(self.parse_val(depth + 1)?);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.next();
            }
        }
        Ok(out)
    }

    fn parse_val(&mut self, depth: usize) -> Result<StepVal, Refusal> {
        self.skip_ws();
        match self.peek() {
            Some(b'$') => {
                self.next();
                Ok(StepVal::Null)
            }
            Some(b'*') => {
                self.next();
                Ok(StepVal::Derived)
            }
            Some(b'(') => Ok(StepVal::List(self.parse_paren_list(depth + 1)?)),
            Some(b'\'') => Ok(StepVal::Str(self.parse_string())),
            Some(b'.') => Ok(StepVal::Enum(self.parse_enum())),
            Some(b'#') => {
                self.next();
                let start = self.pos;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
                let id = self.s[start..self.pos].parse::<u32>().unwrap_or(0);
                Ok(StepVal::Ref(id))
            }
            Some(b) if b.is_ascii_alphabetic() => {
                let name = self.read_ident();
                self.skip_ws();
                if self.peek() == Some(b'(') {
                    let mut inner = self.parse_paren_list(depth + 1)?;
                    let val = if inner.len() == 1 {
                        inner.remove(0)
                    } else {
                        StepVal::List(inner)
                    };
                    Ok(StepVal::Typed(Box::new(val)))
                } else {
                    Ok(StepVal::Enum(name))
                }
            }
            _ => self.parse_number(),
        }
    }

    fn parse_string(&mut self) -> String {
        self.next(); // opening '
        let mut out = String::new();
        while let Some(b) = self.next() {
            if b == b'\'' {
                if self.peek() == Some(b'\'') {
                    self.next();
                    out.push('\'');
                } else {
                    break;
                }
            } else {
                out.push(b as char);
            }
        }
        out
    }

    fn parse_enum(&mut self) -> String {
        self.next(); // opening .
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'.' {
                let res = self.s[start..self.pos].to_string();
                self.next();
                return res;
            }
            self.pos += 1;
        }
        self.s[start..self.pos].to_string()
    }

    fn parse_number(&mut self) -> Result<StepVal, Refusal> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            let bad = self.peek().map(|b| b as char).unwrap_or('?');
            return refuse(
                "CAD-INVALID",
                format!("unexpected byte '{bad}' in STEP value"),
            );
        }
        let tok = &self.s[start..self.pos];
        if !tok.contains(['.', 'e', 'E']) {
            if let Ok(i) = tok.parse::<i64>() {
                return Ok(StepVal::Int(i));
            }
        }
        if let Ok(f) = tok.parse::<f64>() {
            return Ok(StepVal::Float(f));
        }
        refuse(
            "CAD-INVALID",
            format!("invalid numeric token '{tok}' in STEP"),
        )
    }
}
