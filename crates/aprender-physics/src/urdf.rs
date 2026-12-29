//! Strict, fail-closed URDF (Unified Robot Description Format) parser.
//!
//! Parses a well-defined subset of URDF XML into a [`PhysicsModel`] using
//! [`roxmltree`]. Validates link/joint references, enforces a single acyclic
//! kinematic tree via topological sort, automatically generates motor
//! actuators for non-fixed joints, and fails closed on any unsupported tag
//! (including `<mesh>`), unknown attribute, or non-finite floating-point value.

use std::collections::{HashMap, HashSet, VecDeque};

use roxmltree::{Document, Node};

use crate::error::{PhysicsError, PhysicsResult};
use crate::model::{
    ActuatorDef, ActuatorKind, BodyDef, GeomDef, GeomShape, JointDef, JointKind, PhysicsModel,
    PhysicsModelBuilder, SolImp, SolRef,
};
use crate::spatial::{m3_mul, m3_transpose, v3_normalize, Mat3, Quat, SpatialInertia, Vec3};

const FORMAT: &str = "URDF";

#[derive(Debug, Clone)]
struct UrdfOrigin {
    xyz: Vec3,
    quat: Quat,
}

impl Default for UrdfOrigin {
    fn default() -> Self {
        Self {
            xyz: [0.0; 3],
            quat: Quat::IDENTITY,
        }
    }
}

#[derive(Debug, Clone)]
struct UrdfGeom {
    name: String,
    origin: UrdfOrigin,
    shape: GeomShape,
    rgba: [f32; 4],
    is_collision: bool,
}

#[derive(Debug, Clone)]
struct UrdfLink {
    name: String,
    inertia: SpatialInertia,
    geoms: Vec<UrdfGeom>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UrdfJointType {
    Revolute,
    Continuous,
    Prismatic,
    Fixed,
    Floating,
}

#[derive(Debug, Clone)]
struct UrdfLimit {
    lower: f64,
    upper: f64,
    effort: Option<f64>,
}

#[derive(Debug, Clone)]
struct UrdfJoint {
    name: String,
    kind: UrdfJointType,
    parent_link: String,
    child_link: String,
    origin: UrdfOrigin,
    axis: Vec3,
    limit: Option<UrdfLimit>,
    damping: f64,
}

/// Parse a URDF XML string into a validated [`PhysicsModel`].
///
/// Fails closed on any unsupported tag (such as `<mesh>` or `<gazebo>`),
/// unknown attribute, non-finite float, missing link reference, cycle, or
/// disconnected kinematic tree.
pub fn parse_urdf(xml: &str) -> PhysicsResult<PhysicsModel> {
    let doc = Document::parse(xml)
        .map_err(|e| PhysicsError::InvalidXml(format!("URDF XML parse error: {e}")))?;

    let root = doc.root_element();
    if root.tag_name().name() != "robot" {
        return Err(PhysicsError::UnsupportedXml {
            format: FORMAT,
            detail: format!("expected root <robot>, found <{}>", root.tag_name().name()),
        });
    }
    reject_unknown_attrs(root, &["name"], "robot")?;
    let robot_name = required_attr(root, "name", "robot")?;

    let top_materials = parse_top_materials(root)?;
    let (links, link_order, joints) = parse_links_and_joints(root, &top_materials)?;
    let (root_link_name, outgoing) = build_urdf_tree_adjacency(&links, &link_order, &joints)?;
    build_model_from_urdf(robot_name, &root_link_name, &links, &joints, &outgoing)
}

fn parse_top_materials(root: Node<'_, '_>) -> PhysicsResult<HashMap<String, [f32; 4]>> {
    let mut top_materials = HashMap::new();
    for child in element_children(root) {
        match child.tag_name().name() {
            "material" => {
                let (name, rgba) = parse_material(child, true)?;
                if let Some(color) = rgba {
                    top_materials.insert(name, color);
                }
            }
            "link" | "joint" => {}
            other => {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!("unsupported top-level tag <{other}> inside <robot>"),
                });
            }
        }
    }
    Ok(top_materials)
}

type ParsedUrdfParts = (HashMap<String, UrdfLink>, Vec<String>, Vec<UrdfJoint>);

fn parse_links_and_joints(
    root: Node<'_, '_>,
    top_materials: &HashMap<String, [f32; 4]>,
) -> PhysicsResult<ParsedUrdfParts> {
    let mut links = HashMap::new();
    let mut link_order = Vec::new();
    let mut joints = Vec::new();
    let mut joint_names = HashSet::new();

    for child in element_children(root) {
        match child.tag_name().name() {
            "link" => {
                let link = parse_link(child, top_materials)?;
                if links.contains_key(&link.name) {
                    return Err(PhysicsError::InvalidConfig(format!(
                        "duplicate URDF <link name=\"{}\">",
                        link.name
                    )));
                }
                link_order.push(link.name.clone());
                links.insert(link.name.clone(), link);
            }
            "joint" => {
                let joint = parse_joint(child)?;
                if !joint_names.insert(joint.name.clone()) {
                    return Err(PhysicsError::InvalidConfig(format!(
                        "duplicate URDF <joint name=\"{}\">",
                        joint.name
                    )));
                }
                joints.push(joint);
            }
            _ => {}
        }
    }
    if links.is_empty() {
        return Err(PhysicsError::InvalidConfig(
            "URDF <robot> must contain at least one <link>".to_owned(),
        ));
    }
    Ok((links, link_order, joints))
}

fn build_urdf_tree_adjacency(
    links: &HashMap<String, UrdfLink>,
    link_order: &[String],
    joints: &[UrdfJoint],
) -> PhysicsResult<(String, HashMap<String, Vec<usize>>)> {
    let mut in_degree: HashMap<String, usize> =
        link_order.iter().map(|n| (n.clone(), 0usize)).collect();
    let mut outgoing: HashMap<String, Vec<usize>> = HashMap::new();

    for (idx, joint) in joints.iter().enumerate() {
        validate_joint_links(links, joint)?;
        if let Some(deg) = in_degree.get_mut(&joint.child_link) {
            *deg += 1;
            if *deg > 1 {
                return Err(PhysicsError::InvalidConfig(format!(
                    "URDF link '{}' has multiple parent joints (closed loop / non-tree)",
                    joint.child_link
                )));
            }
        }
        outgoing
            .entry(joint.parent_link.clone())
            .or_default()
            .push(idx);
    }

    let roots: Vec<String> = link_order
        .iter()
        .filter(|name| in_degree.get(*name).copied().unwrap_or(0) == 0)
        .cloned()
        .collect();
    if roots.is_empty() {
        return Err(PhysicsError::InvalidConfig(
            "cycle detected in URDF kinematic tree (no root link found)".to_owned(),
        ));
    }
    if roots.len() > 1 {
        return Err(PhysicsError::InvalidConfig(format!(
            "disconnected URDF kinematic tree: multiple root links ({})",
            roots.join(", ")
        )));
    }
    Ok((roots[0].clone(), outgoing))
}

fn validate_joint_links(links: &HashMap<String, UrdfLink>, joint: &UrdfJoint) -> PhysicsResult<()> {
    if !links.contains_key(&joint.parent_link) {
        return Err(PhysicsError::UnknownName(format!(
            "URDF <joint name=\"{}\"> references unknown parent link '{}'",
            joint.name, joint.parent_link
        )));
    }
    if !links.contains_key(&joint.child_link) {
        return Err(PhysicsError::UnknownName(format!(
            "URDF <joint name=\"{}\"> references unknown child link '{}'",
            joint.name, joint.child_link
        )));
    }
    if joint.parent_link == joint.child_link {
        return Err(PhysicsError::InvalidConfig(format!(
            "URDF <joint name=\"{}\"> forms a self-loop on link '{}'",
            joint.name, joint.parent_link
        )));
    }
    Ok(())
}

fn build_model_from_urdf(
    robot_name: &str,
    root_link_name: &str,
    links: &HashMap<String, UrdfLink>,
    joints: &[UrdfJoint],
    outgoing: &HashMap<String, Vec<usize>>,
) -> PhysicsResult<PhysicsModel> {
    let mut builder = PhysicsModelBuilder::new(robot_name);
    let mut link_to_body: HashMap<String, usize> = HashMap::new();
    let mut queue: VecDeque<String> = VecDeque::new();

    let root_link = links.get(root_link_name).ok_or_else(|| {
        PhysicsError::UnknownName(format!("URDF root link '{root_link_name}' missing"))
    })?;
    let root_body_id = builder.add_body(BodyDef {
        name: root_link.name.clone(),
        parent: 0,
        pos: [0.0; 3],
        quat: Quat::IDENTITY,
        inertia: root_link.inertia,
    });
    add_link_geoms(&mut builder, root_body_id, &root_link.geoms);
    link_to_body.insert(root_link_name.to_owned(), root_body_id);
    queue.push_back(root_link_name.to_owned());

    while let Some(parent_name) = queue.pop_front() {
        let parent_body_id = link_to_body[&parent_name];
        let Some(child_joint_indices) = outgoing.get(&parent_name) else {
            continue;
        };
        for &j_idx in child_joint_indices {
            let child_name = attach_urdf_child(
                &mut builder,
                &mut link_to_body,
                links,
                &joints[j_idx],
                parent_body_id,
            )?;
            queue.push_back(child_name);
        }
    }

    if link_to_body.len() != links.len() {
        return Err(PhysicsError::InvalidConfig(
            "cycle or disconnected component detected in URDF kinematic tree".to_owned(),
        ));
    }
    builder.build()
}

fn attach_urdf_child(
    builder: &mut PhysicsModelBuilder,
    link_to_body: &mut HashMap<String, usize>,
    links: &HashMap<String, UrdfLink>,
    joint: &UrdfJoint,
    parent_body_id: usize,
) -> PhysicsResult<String> {
    if link_to_body.contains_key(&joint.child_link) {
        return Err(PhysicsError::InvalidConfig(format!(
            "cycle detected in URDF kinematic tree at link '{}'",
            joint.child_link
        )));
    }
    let child_link = links.get(&joint.child_link).ok_or_else(|| {
        PhysicsError::UnknownName(format!("URDF child link '{}' missing", joint.child_link))
    })?;

    let child_body_id = builder.add_body(BodyDef {
        name: child_link.name.clone(),
        parent: parent_body_id,
        pos: joint.origin.xyz,
        quat: joint.origin.quat,
        inertia: child_link.inertia,
    });
    add_link_geoms(builder, child_body_id, &child_link.geoms);
    link_to_body.insert(child_link.name.clone(), child_body_id);

    if let Some((j_kind, range)) = urdf_joint_to_kind_and_range(joint)? {
        let joint_id = builder.add_joint(JointDef {
            name: joint.name.clone(),
            body_id: child_body_id,
            kind: j_kind,
            pos: [0.0; 3],
            axis: joint.axis,
            range,
            damping: joint.damping,
            stiffness: 0.0,
            armature: 0.0,
            ref_pos: 0.0,
        });
        let ctrl_range = joint
            .limit
            .as_ref()
            .and_then(|lim| lim.effort)
            .map(|eff| (-eff, eff));
        builder.add_actuator(ActuatorDef {
            name: format!("{}_motor", joint.name),
            joint_id,
            kind: ActuatorKind::Motor,
            gear: 1.0,
            ctrl_range,
        });
    }
    Ok(child_link.name.clone())
}

fn urdf_joint_to_kind_and_range(
    joint: &UrdfJoint,
) -> PhysicsResult<Option<(JointKind, Option<(f64, f64)>)>> {
    match joint.kind {
        UrdfJointType::Fixed => Ok(None),
        UrdfJointType::Continuous => Ok(Some((JointKind::Hinge, None))),
        UrdfJointType::Floating => Ok(Some((JointKind::Free, None))),
        UrdfJointType::Revolute => {
            let lim = joint.limit.as_ref().ok_or_else(|| {
                PhysicsError::InvalidConfig(format!(
                    "URDF revolute <joint name=\"{}\"> requires <limit>",
                    joint.name
                ))
            })?;
            Ok(Some((JointKind::Hinge, Some((lim.lower, lim.upper)))))
        }
        UrdfJointType::Prismatic => {
            let lim = joint.limit.as_ref().ok_or_else(|| {
                PhysicsError::InvalidConfig(format!(
                    "URDF prismatic <joint name=\"{}\"> requires <limit>",
                    joint.name
                ))
            })?;
            Ok(Some((JointKind::Slide, Some((lim.lower, lim.upper)))))
        }
    }
}

fn add_link_geoms(builder: &mut PhysicsModelBuilder, body_id: usize, geoms: &[UrdfGeom]) {
    for g in geoms {
        let (contype, conaffinity) = if g.is_collision { (1, 1) } else { (0, 0) };
        builder.add_geom(GeomDef {
            name: g.name.clone(),
            body_id,
            shape: g.shape,
            pos: g.origin.xyz,
            quat: g.origin.quat,
            friction: [1.0, 0.005, 0.0001],
            solref: SolRef::default(),
            solimp: SolImp::default(),
            rgba: g.rgba,
            contype,
            conaffinity,
        });
    }
}

fn parse_link(
    node: Node<'_, '_>,
    top_materials: &HashMap<String, [f32; 4]>,
) -> PhysicsResult<UrdfLink> {
    reject_unknown_attrs(node, &["name"], "link")?;
    let name = required_attr(node, "name", "link")?.to_owned();

    let mut inertia: Option<SpatialInertia> = None;
    let mut geoms: Vec<UrdfGeom> = Vec::new();
    let mut collision_count = 0usize;
    let mut visual_count = 0usize;

    for child in element_children(node) {
        match child.tag_name().name() {
            "inertial" => {
                if inertia.is_some() {
                    return Err(PhysicsError::InvalidConfig(format!(
                        "URDF <link name=\"{name}\"> has multiple <inertial> elements"
                    )));
                }
                inertia = Some(parse_inertial(child)?);
            }
            "collision" => {
                let g = parse_link_geom(child, &name, true, collision_count, top_materials)?;
                collision_count += 1;
                geoms.push(g);
            }
            "visual" => {
                let g = parse_link_geom(child, &name, false, visual_count, top_materials)?;
                visual_count += 1;
                geoms.push(g);
            }
            other => {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!("unsupported tag <{other}> inside <link name=\"{name}\">"),
                });
            }
        }
    }

    Ok(UrdfLink {
        name,
        inertia: inertia.unwrap_or(SpatialInertia::ZERO),
        geoms,
    })
}

fn parse_inertial(node: Node<'_, '_>) -> PhysicsResult<SpatialInertia> {
    reject_unknown_attrs(node, &[], "inertial")?;

    let mut origin = UrdfOrigin::default();
    let mut mass: Option<f64> = None;
    let mut inertia_mat: Option<Mat3> = None;

    for child in element_children(node) {
        match child.tag_name().name() {
            "origin" => origin = parse_origin(child)?,
            "mass" => {
                reject_unknown_attrs(child, &["value"], "mass")?;
                reject_any_children(child, "mass")?;
                let m = parse_f64(required_attr(child, "value", "mass")?, "<mass value>")?;
                if m < 0.0 {
                    return Err(PhysicsError::InvalidConfig(format!(
                        "URDF <mass value> must be non-negative, got {m}"
                    )));
                }
                mass = Some(m);
            }
            "inertia" => {
                reject_unknown_attrs(
                    child,
                    &["ixx", "ixy", "ixz", "iyy", "iyz", "izz"],
                    "inertia",
                )?;
                reject_any_children(child, "inertia")?;
                let ixx = parse_f64(required_attr(child, "ixx", "inertia")?, "<inertia ixx>")?;
                let ixy = parse_f64(required_attr(child, "ixy", "inertia")?, "<inertia ixy>")?;
                let ixz = parse_f64(required_attr(child, "ixz", "inertia")?, "<inertia ixz>")?;
                let iyy = parse_f64(required_attr(child, "iyy", "inertia")?, "<inertia iyy>")?;
                let iyz = parse_f64(required_attr(child, "iyz", "inertia")?, "<inertia iyz>")?;
                let izz = parse_f64(required_attr(child, "izz", "inertia")?, "<inertia izz>")?;
                inertia_mat = Some([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]);
            }
            other => {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!("unsupported tag <{other}> inside <inertial>"),
                });
            }
        }
    }

    let m = mass.ok_or_else(|| {
        PhysicsError::InvalidXml("URDF <inertial> missing required <mass>".to_owned())
    })?;
    let local_i = inertia_mat.unwrap_or([[0.0; 3]; 3]);
    let rot_i = rotate_inertia_tensor(local_i, origin.quat);

    SpatialInertia::new(m, origin.xyz, rot_i)
}

fn parse_link_geom(
    node: Node<'_, '_>,
    link_name: &str,
    is_collision: bool,
    index: usize,
    top_materials: &HashMap<String, [f32; 4]>,
) -> PhysicsResult<UrdfGeom> {
    let tag = if is_collision { "collision" } else { "visual" };
    reject_unknown_attrs(node, &["name"], tag)?;
    let name = parse_optional_elem_name(node, tag, &format!("{link_name}_{tag}_{index}"))?;

    let mut origin = UrdfOrigin::default();
    let mut shape: Option<GeomShape> = None;
    let mut rgba: [f32; 4] = [0.6, 0.6, 0.6, 1.0];

    for child in element_children(node) {
        match child.tag_name().name() {
            "origin" => origin = parse_origin(child)?,
            "geometry" => {
                if shape.is_some() {
                    return Err(PhysicsError::InvalidConfig(format!(
                        "URDF <{tag} name=\"{name}\"> has multiple <geometry> elements"
                    )));
                }
                shape = Some(parse_geometry(child)?);
            }
            "material" if !is_collision => {
                if let Some(color) = resolve_material_rgba(child, top_materials)? {
                    rgba = color;
                }
            }
            other => {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!("unsupported tag <{other}> inside <{tag}>"),
                });
            }
        }
    }

    let shape = shape.ok_or_else(|| {
        PhysicsError::InvalidXml(format!(
            "URDF <{tag} name=\"{name}\"> missing required <geometry>"
        ))
    })?;
    Ok(UrdfGeom {
        name,
        origin,
        shape,
        rgba,
        is_collision,
    })
}

fn parse_optional_elem_name(
    node: Node<'_, '_>,
    tag: &str,
    fallback: &str,
) -> PhysicsResult<String> {
    match node.attribute("name") {
        Some(n) if !n.trim().is_empty() => Ok(n.trim().to_owned()),
        Some(_) => Err(PhysicsError::InvalidConfig(format!(
            "URDF <{tag}> name must not be empty"
        ))),
        None => Ok(fallback.to_owned()),
    }
}

fn resolve_material_rgba(
    child: Node<'_, '_>,
    top_materials: &HashMap<String, [f32; 4]>,
) -> PhysicsResult<Option<[f32; 4]>> {
    let (mat_name, inline_rgba) = parse_material(child, false)?;
    Ok(inline_rgba.or_else(|| top_materials.get(&mat_name).copied()))
}

fn parse_geometry(node: Node<'_, '_>) -> PhysicsResult<GeomShape> {
    reject_unknown_attrs(node, &[], "geometry")?;
    let mut shape: Option<GeomShape> = None;
    for child in element_children(node) {
        if shape.is_some() {
            return Err(PhysicsError::InvalidConfig(
                "URDF <geometry> must contain exactly one shape element".to_owned(),
            ));
        }
        shape = Some(parse_geometry_shape(child)?);
    }
    shape.ok_or_else(|| {
        PhysicsError::InvalidXml("URDF <geometry> must contain a shape element".to_owned())
    })
}

fn parse_geometry_shape(child: Node<'_, '_>) -> PhysicsResult<GeomShape> {
    match child.tag_name().name() {
        "box" => {
            reject_unknown_attrs(child, &["size"], "box")?;
            reject_any_children(child, "box")?;
            let s = parse_f64_array::<3>(required_attr(child, "size", "box")?, "<box size>")?;
            if s.iter().any(|&v| v <= 0.0) {
                return Err(PhysicsError::InvalidConfig(
                    "URDF <box size> dimensions must be positive".to_owned(),
                ));
            }
            Ok(GeomShape::Box {
                half_extents: [0.5 * s[0], 0.5 * s[1], 0.5 * s[2]],
            })
        }
        "sphere" => {
            reject_unknown_attrs(child, &["radius"], "sphere")?;
            reject_any_children(child, "sphere")?;
            let r = parse_f64(required_attr(child, "radius", "sphere")?, "<sphere radius>")?;
            if r <= 0.0 {
                return Err(PhysicsError::InvalidConfig(
                    "URDF <sphere radius> must be positive".to_owned(),
                ));
            }
            Ok(GeomShape::Sphere { radius: r })
        }
        "cylinder" => {
            reject_unknown_attrs(child, &["radius", "length"], "cylinder")?;
            reject_any_children(child, "cylinder")?;
            let r = parse_f64(
                required_attr(child, "radius", "cylinder")?,
                "<cylinder radius>",
            )?;
            let l = parse_f64(
                required_attr(child, "length", "cylinder")?,
                "<cylinder length>",
            )?;
            if r <= 0.0 || l <= 0.0 {
                return Err(PhysicsError::InvalidConfig(
                    "URDF <cylinder> radius and length must be positive".to_owned(),
                ));
            }
            Ok(GeomShape::Cylinder {
                radius: r,
                half_length: 0.5 * l,
            })
        }
        other => Err(PhysicsError::UnsupportedXml {
            format: FORMAT,
            detail: format!("unsupported geometry tag <{other}> inside <geometry>"),
        }),
    }
}

fn parse_material(
    node: Node<'_, '_>,
    name_required: bool,
) -> PhysicsResult<(String, Option<[f32; 4]>)> {
    reject_unknown_attrs(node, &["name"], "material")?;
    let name = if name_required {
        required_attr(node, "name", "material")?.to_owned()
    } else {
        node.attribute("name").unwrap_or("").trim().to_owned()
    };

    let mut rgba: Option<[f32; 4]> = None;
    for child in element_children(node) {
        match child.tag_name().name() {
            "color" => {
                reject_unknown_attrs(child, &["rgba"], "color")?;
                reject_any_children(child, "color")?;
                let v =
                    parse_f64_array::<4>(required_attr(child, "rgba", "color")?, "<color rgba>")?;
                rgba = Some([v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32]);
            }
            other => {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!("unsupported tag <{other}> inside <material>"),
                });
            }
        }
    }

    Ok((name, rgba))
}

fn parse_joint(node: Node<'_, '_>) -> PhysicsResult<UrdfJoint> {
    reject_unknown_attrs(node, &["name", "type"], "joint")?;
    let name = required_attr(node, "name", "joint")?.to_owned();
    let kind = parse_joint_type(required_attr(node, "type", "joint")?, &name)?;

    let mut parent_link: Option<String> = None;
    let mut child_link: Option<String> = None;
    let mut origin = UrdfOrigin::default();
    let mut axis: Vec3 = [1.0, 0.0, 0.0];
    let mut limit: Option<UrdfLimit> = None;
    let mut damping = 0.0_f64;

    for child in element_children(node) {
        match child.tag_name().name() {
            "parent" => parent_link = Some(parse_link_ref(child, "parent")?),
            "child" => child_link = Some(parse_link_ref(child, "child")?),
            "origin" => origin = parse_origin(child)?,
            "axis" => axis = parse_joint_axis(child)?,
            "limit" => limit = Some(parse_joint_limit(child, &name)?),
            "dynamics" => damping = parse_joint_dynamics(child, &name)?,
            other => {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!("unsupported tag <{other}> inside <joint name=\"{name}\">"),
                });
            }
        }
    }

    let parent_link = parent_link.ok_or_else(|| {
        PhysicsError::InvalidXml(format!(
            "URDF <joint name=\"{name}\"> missing required <parent>"
        ))
    })?;
    let child_link = child_link.ok_or_else(|| {
        PhysicsError::InvalidXml(format!(
            "URDF <joint name=\"{name}\"> missing required <child>"
        ))
    })?;

    Ok(UrdfJoint {
        name,
        kind,
        parent_link,
        child_link,
        origin,
        axis,
        limit,
        damping,
    })
}

fn parse_joint_type(kind_str: &str, name: &str) -> PhysicsResult<UrdfJointType> {
    match kind_str {
        "revolute" => Ok(UrdfJointType::Revolute),
        "continuous" => Ok(UrdfJointType::Continuous),
        "prismatic" => Ok(UrdfJointType::Prismatic),
        "fixed" => Ok(UrdfJointType::Fixed),
        "floating" => Ok(UrdfJointType::Floating),
        other => Err(PhysicsError::UnsupportedXml {
            format: FORMAT,
            detail: format!("unsupported joint type \"{other}\" on <joint name=\"{name}\">"),
        }),
    }
}

fn parse_link_ref(child: Node<'_, '_>, tag: &str) -> PhysicsResult<String> {
    reject_unknown_attrs(child, &["link"], tag)?;
    reject_any_children(child, tag)?;
    Ok(required_attr(child, "link", tag)?.to_owned())
}

fn parse_joint_axis(child: Node<'_, '_>) -> PhysicsResult<Vec3> {
    reject_unknown_attrs(child, &["xyz"], "axis")?;
    reject_any_children(child, "axis")?;
    let v = parse_f64_array::<3>(required_attr(child, "xyz", "axis")?, "<axis xyz>")?;
    v3_normalize(v)
}

fn parse_joint_limit(child: Node<'_, '_>, name: &str) -> PhysicsResult<UrdfLimit> {
    reject_unknown_attrs(child, &["lower", "upper", "effort", "velocity"], "limit")?;
    reject_any_children(child, "limit")?;
    let lower = parse_opt_f64(child.attribute("lower"), 0.0, "<limit lower>")?;
    let upper = parse_opt_f64(child.attribute("upper"), 0.0, "<limit upper>")?;
    if lower > upper {
        return Err(PhysicsError::InvalidConfig(format!(
            "URDF <joint name=\"{name}\"> limit lower ({lower}) > upper ({upper})"
        )));
    }
    let effort = match child.attribute("effort") {
        Some(raw) => {
            let e = parse_f64(raw, "<limit effort>")?;
            if e < 0.0 {
                return Err(PhysicsError::InvalidConfig(format!(
                    "URDF <joint name=\"{name}\"> effort must be non-negative"
                )));
            }
            Some(e)
        }
        None => None,
    };
    if let Some(raw_vel) = child.attribute("velocity") {
        if parse_f64(raw_vel, "<limit velocity>")? < 0.0 {
            return Err(PhysicsError::InvalidConfig(format!(
                "URDF <joint name=\"{name}\"> velocity must be non-negative"
            )));
        }
    }
    Ok(UrdfLimit {
        lower,
        upper,
        effort,
    })
}

fn parse_joint_dynamics(child: Node<'_, '_>, name: &str) -> PhysicsResult<f64> {
    reject_unknown_attrs(child, &["damping", "friction"], "dynamics")?;
    reject_any_children(child, "dynamics")?;
    let damping = parse_opt_f64(child.attribute("damping"), 0.0, "<dynamics damping>")?;
    let friction = parse_opt_f64(child.attribute("friction"), 0.0, "<dynamics friction>")?;
    if damping < 0.0 || friction < 0.0 {
        return Err(PhysicsError::InvalidConfig(format!(
            "URDF <joint name=\"{name}\"> dynamics damping/friction must be non-negative"
        )));
    }
    Ok(damping)
}

fn parse_origin(node: Node<'_, '_>) -> PhysicsResult<UrdfOrigin> {
    reject_unknown_attrs(node, &["xyz", "rpy"], "origin")?;
    reject_any_children(node, "origin")?;

    let xyz = match node.attribute("xyz") {
        Some(raw) => parse_f64_array::<3>(raw, "<origin xyz>")?,
        None => [0.0; 3],
    };

    let quat = match node.attribute("rpy") {
        Some(raw) => {
            let rpy = parse_f64_array::<3>(raw, "<origin rpy>")?;
            rpy_to_quat(rpy[0], rpy[1], rpy[2])?
        }
        None => Quat::IDENTITY,
    };

    Ok(UrdfOrigin { xyz, quat })
}

/// URDF fixed-axis XYZ (roll around X, pitch around Y, yaw around Z):
/// `R = R_z(yaw) * R_y(pitch) * R_x(roll)`.
fn rpy_to_quat(roll: f64, pitch: f64, yaw: f64) -> PhysicsResult<Quat> {
    let qx = Quat::from_axis_angle([1.0, 0.0, 0.0], roll)?;
    let qy = Quat::from_axis_angle([0.0, 1.0, 0.0], pitch)?;
    let qz = Quat::from_axis_angle([0.0, 0.0, 1.0], yaw)?;
    qz.mul(&qy).mul(&qx).normalize()
}

fn rotate_inertia_tensor(inertia: Mat3, quat: Quat) -> Mat3 {
    let r = quat.to_mat3();
    m3_mul(m3_mul(r, inertia), m3_transpose(r))
}

fn element_children<'a, 'input>(node: Node<'a, 'input>) -> impl Iterator<Item = Node<'a, 'input>> {
    node.children().filter(|n| n.is_element())
}

fn reject_unknown_attrs(node: Node<'_, '_>, allowed: &[&str], tag: &str) -> PhysicsResult<()> {
    for attr in node.attributes() {
        if !allowed.contains(&attr.name()) {
            return Err(PhysicsError::UnsupportedXml {
                format: FORMAT,
                detail: format!("unsupported attribute '{}' on <{tag}>", attr.name()),
            });
        }
    }
    Ok(())
}

fn reject_any_children(node: Node<'_, '_>, tag: &str) -> PhysicsResult<()> {
    if let Some(child) = element_children(node).next() {
        return Err(PhysicsError::UnsupportedXml {
            format: FORMAT,
            detail: format!(
                "unexpected child <{}> inside <{tag}>",
                child.tag_name().name()
            ),
        });
    }
    Ok(())
}

fn required_attr<'a>(node: Node<'a, '_>, attr: &str, tag: &str) -> PhysicsResult<&'a str> {
    node.attribute(attr)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            PhysicsError::InvalidXml(format!("URDF <{tag}> missing required attribute '{attr}'"))
        })
}

fn parse_f64(raw: &str, ctx: &str) -> PhysicsResult<f64> {
    let trimmed = raw.trim();
    let val: f64 = trimmed
        .parse()
        .map_err(|_| PhysicsError::InvalidXml(format!("URDF {ctx}: invalid float '{raw}'")))?;
    if !val.is_finite() {
        return Err(PhysicsError::NonFinite(format!(
            "URDF {ctx}: non-finite float '{raw}'"
        )));
    }
    Ok(val)
}

fn parse_opt_f64(raw: Option<&str>, default: f64, ctx: &str) -> PhysicsResult<f64> {
    match raw {
        Some(s) => parse_f64(s, ctx),
        None => Ok(default),
    }
}

fn parse_f64_array<const N: usize>(raw: &str, ctx: &str) -> PhysicsResult<[f64; N]> {
    let mut vals = Vec::with_capacity(N);
    for tok in raw.split_ascii_whitespace() {
        vals.push(parse_f64(tok, ctx)?);
    }
    if vals.len() != N {
        return Err(PhysicsError::InvalidXml(format!(
            "URDF {ctx}: expected {N} floats, got {} in '{raw}'",
            vals.len()
        )));
    }
    let mut arr = [0.0_f64; N];
    arr.copy_from_slice(&vals);
    Ok(arr)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_LINK_ARM_URDF: &str = r#"
<robot name="two_link_arm">
  <material name="blue">
    <color rgba="0.1 0.2 0.8 1.0"/>
  </material>
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="5.0"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0.05" rpy="0 0 0"/>
      <geometry>
        <box size="0.4 0.4 0.1"/>
      </geometry>
    </collision>
    <visual>
      <origin xyz="0 0 0.05" rpy="0 0 0"/>
      <geometry>
        <box size="0.4 0.4 0.1"/>
      </geometry>
      <material name="blue"/>
    </visual>
  </link>
  <link name="link1">
    <inertial>
      <origin xyz="0 0 0.25" rpy="0 0 0"/>
      <mass value="1.2"/>
      <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0.25" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="0.04" length="0.5"/>
      </geometry>
    </collision>
  </link>
  <link name="link2">
    <inertial>
      <origin xyz="0 0 0.2" rpy="0 0 0"/>
      <mass value="0.8"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.005"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0.2" rpy="0 0 0"/>
      <geometry>
        <sphere radius="0.06"/>
      </geometry>
    </collision>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.57" upper="1.57" effort="50.0" velocity="3.0"/>
    <dynamics damping="0.1" friction="0.02"/>
  </joint>
  <joint name="elbow" type="continuous">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <dynamics damping="0.05"/>
  </joint>
</robot>
"#;

    #[test]
    fn test_parse_two_link_arm_urdf() {
        let model = parse_urdf(TWO_LINK_ARM_URDF).expect("two-link URDF should parse");
        assert_eq!(model.name, "two_link_arm");
        assert_eq!(model.bodies.len(), 4); // world + base_link + link1 + link2
        assert_eq!(model.joints.len(), 2);
        assert_eq!(model.actuators.len(), 2); // auto-generated motors for shoulder + elbow
        assert_eq!(model.geoms.len(), 4); // base collision + base visual + link1 + link2
        assert_eq!(model.actuators[0].ctrl_range, Some((-50.0, 50.0)));
    }

    #[test]
    fn test_refuse_mesh_geometry() {
        let xml = r#"
<robot name="mesh_bot">
  <link name="base">
    <visual>
      <geometry>
        <mesh filename="package://bot/base.stl"/>
      </geometry>
    </visual>
  </link>
</robot>
"#;
        let err = parse_urdf(xml).expect_err("mesh geometry must be refused");
        assert!(matches!(
            err,
            PhysicsError::UnsupportedXml { format: "URDF", .. }
        ));
    }

    #[test]
    fn test_refuse_unknown_tag_and_attr() {
        let bad_tag = r#"<robot name="r"><link name="a"/><gazebo/></robot>"#;
        assert!(matches!(
            parse_urdf(bad_tag),
            Err(PhysicsError::UnsupportedXml { format: "URDF", .. })
        ));

        let bad_attr = r#"<robot name="r" version="1.0"><link name="a"/></robot>"#;
        assert!(matches!(
            parse_urdf(bad_attr),
            Err(PhysicsError::UnsupportedXml { format: "URDF", .. })
        ));
    }

    #[test]
    fn test_refuse_nan_and_inf() {
        let nan_xml = r#"
<robot name="nan_bot">
  <link name="base">
    <inertial>
      <mass value="NaN"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
</robot>
"#;
        assert!(matches!(
            parse_urdf(nan_xml),
            Err(PhysicsError::NonFinite(_))
        ));

        let inf_xml = r#"
<robot name="inf_bot">
  <link name="base">
    <inertial>
      <origin xyz="inf 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
</robot>
"#;
        assert!(matches!(
            parse_urdf(inf_xml),
            Err(PhysicsError::NonFinite(_))
        ));
    }

    #[test]
    fn test_refuse_cyclic_urdf() {
        let cyclic_xml = r#"
<robot name="cyclic">
  <link name="a"/>
  <link name="b"/>
  <joint name="j1" type="fixed">
    <parent link="a"/>
    <child link="b"/>
  </joint>
  <joint name="j2" type="fixed">
    <parent link="b"/>
    <child link="a"/>
  </joint>
</robot>
"#;
        assert!(matches!(
            parse_urdf(cyclic_xml),
            Err(PhysicsError::InvalidConfig(_))
        ));
    }

    #[test]
    fn test_refuse_disconnected_tree() {
        let disconnected_xml = r#"
<robot name="disconnected">
  <link name="a"/>
  <link name="b"/>
</robot>
"#;
        assert!(matches!(
            parse_urdf(disconnected_xml),
            Err(PhysicsError::InvalidConfig(_))
        ));
    }

    #[test]
    fn test_refuse_missing_parent_link() {
        let missing_xml = r#"
<robot name="missing">
  <link name="a"/>
  <joint name="j1" type="fixed">
    <parent link="nonexistent"/>
    <child link="a"/>
  </joint>
</robot>
"#;
        assert!(matches!(
            parse_urdf(missing_xml),
            Err(PhysicsError::UnknownName(_))
        ));
    }
}
