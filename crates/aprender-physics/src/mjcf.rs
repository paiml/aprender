//! Strict, fail-closed MuJoCo XML (MJCF) parser.
//!
//! Parses a well-defined subset of MJCF into a [`PhysicsModel`] using
//! [`roxmltree`]. Any unsupported XML tag, unknown attribute, non-finite
//! floating-point value, or unresolved joint/body/site reference is rejected
//! immediately with a descriptive [`PhysicsError`].

use std::collections::HashMap;
use std::f64::consts::PI;

use roxmltree::{Document, Node};

use crate::error::{PhysicsError, PhysicsResult};
use crate::model::{
    ActuatorDef, ActuatorKind, BodyDef, GeomDef, GeomShape, Integrator, JointDef, JointKind,
    PhysicsModel, PhysicsModelBuilder, SensorDef, SiteDef, SolImp, SolRef, TendonDef,
};
use crate::spatial::{m3_mul, m3_transpose, v3_normalize, Mat3, Quat, SpatialInertia, Vec3};

const FORMAT: &str = "MJCF";
const DEFAULT_DENSITY: f64 = 1000.0;
const DEFAULT_TIMESTEP: f64 = 0.002;
const DEFAULT_GRAVITY: Vec3 = [0.0, 0.0, -9.81];

/// Compiler `inertiafromgeom` mode parsed from `<compiler>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InertiaFromGeom {
    Auto,
    True,
    False,
}

#[derive(Debug, Clone, Copy)]
struct CompilerConfig {
    angle_in_degrees: bool,
    inertia_from_geom: InertiaFromGeom,
}

impl Default for CompilerConfig {
    fn default() -> Self {
        Self {
            angle_in_degrees: true,
            inertia_from_geom: InertiaFromGeom::Auto,
        }
    }
}

/// Default attributes inherited from `<default>` classes for `<joint>`.
#[derive(Debug, Clone, Default)]
struct JointDefaults {
    kind: Option<String>,
    pos: Option<String>,
    axis: Option<String>,
    range: Option<String>,
    damping: Option<String>,
    stiffness: Option<String>,
    armature: Option<String>,
    ref_pos: Option<String>,
    limited: Option<String>,
}

/// Default attributes inherited from `<default>` classes for `<geom>`.
#[derive(Debug, Clone, Default)]
struct GeomDefaults {
    kind: Option<String>,
    pos: Option<String>,
    quat: Option<String>,
    euler: Option<String>,
    size: Option<String>,
    rgba: Option<String>,
    friction: Option<String>,
    solref: Option<String>,
    solimp: Option<String>,
    contype: Option<String>,
    conaffinity: Option<String>,
    mass: Option<String>,
    density: Option<String>,
}

/// Default attributes inherited from `<default>` classes for actuators.
#[derive(Debug, Clone, Default)]
struct ActuatorDefaults {
    gear: Option<String>,
    kp: Option<String>,
    kv: Option<String>,
    ctrlrange: Option<String>,
    ctrllimited: Option<String>,
}

/// Combined `<default>` class table entry.
#[derive(Debug, Clone, Default)]
struct DefaultClass {
    joint: JointDefaults,
    geom: GeomDefaults,
    motor: ActuatorDefaults,
    position: ActuatorDefaults,
    velocity: ActuatorDefaults,
}

/// Parsed material entry from `<asset>`.
#[derive(Debug, Clone)]
struct AssetMaterial {
    rgba: [f32; 4],
}

/// Intermediate geom data used for optional body inertia computation.
struct ParsedGeom {
    def: GeomDef,
    mass: Option<f64>,
    density: f64,
}

/// Parser context holding symbol tables and auto-naming counters.
struct MjcfParser {
    compiler: CompilerConfig,
    defaults: HashMap<String, DefaultClass>,
    materials: HashMap<String, AssetMaterial>,
    body_ids: HashMap<String, usize>,
    joint_ids: HashMap<String, usize>,
    site_ids: HashMap<String, usize>,
    geom_ids: HashMap<String, usize>,
    auto_body_count: usize,
    auto_joint_count: usize,
    auto_geom_count: usize,
    auto_site_count: usize,
    auto_actuator_count: usize,
    auto_sensor_count: usize,
    auto_tendon_count: usize,
}

impl MjcfParser {
    fn new() -> Self {
        let mut defaults = HashMap::new();
        defaults.insert(String::new(), DefaultClass::default());
        let mut body_ids = HashMap::new();
        body_ids.insert("world".to_owned(), 0);
        Self {
            compiler: CompilerConfig::default(),
            defaults,
            materials: HashMap::new(),
            body_ids,
            joint_ids: HashMap::new(),
            site_ids: HashMap::new(),
            geom_ids: HashMap::new(),
            auto_body_count: 0,
            auto_joint_count: 0,
            auto_geom_count: 0,
            auto_site_count: 0,
            auto_actuator_count: 0,
            auto_sensor_count: 0,
            auto_tendon_count: 0,
        }
    }

    fn angle_to_rad(&self, value: f64) -> f64 {
        if self.compiler.angle_in_degrees {
            value * (PI / 180.0)
        } else {
            value
        }
    }

    fn lookup_default(&self, class_name: &str) -> PhysicsResult<&DefaultClass> {
        self.defaults.get(class_name).ok_or_else(|| {
            PhysicsError::UnknownName(format!("MJCF default class '{class_name}' not found"))
        })
    }

    fn next_auto_name(prefix: &str, counter: &mut usize) -> String {
        let id = *counter;
        *counter += 1;
        format!("{prefix}_{id}")
    }
}

/// Parse an MJCF XML string into a validated [`PhysicsModel`].
///
/// Fails closed on any unsupported tag, unknown attribute, non-finite number,
/// invalid geometry/inertia, or unresolved reference name.
pub fn parse_mjcf(xml: &str) -> PhysicsResult<PhysicsModel> {
    let doc = Document::parse(xml)
        .map_err(|e| PhysicsError::InvalidXml(format!("MJCF XML parse error: {e}")))?;

    let root = doc.root_element();
    if root.tag_name().name() != "mujoco" {
        return Err(PhysicsError::UnsupportedXml {
            format: FORMAT,
            detail: format!("expected root <mujoco>, found <{}>", root.tag_name().name()),
        });
    }
    reject_unknown_attrs(root, &["model"], "mujoco")?;

    let model_name = root.attribute("model").unwrap_or("mujoco").trim();
    if model_name.is_empty() {
        return Err(PhysicsError::InvalidConfig(
            "MJCF model name must not be empty".to_owned(),
        ));
    }

    // Pass 0: validate all top-level tags fail-closed before processing.
    const ALLOWED_TOP_LEVEL: &[&str] = &[
        "compiler",
        "option",
        "default",
        "asset",
        "worldbody",
        "actuator",
        "sensor",
        "tendon",
    ];
    for child in element_children(root) {
        let tag = child.tag_name().name();
        if !ALLOWED_TOP_LEVEL.contains(&tag) {
            return Err(PhysicsError::UnsupportedXml {
                format: FORMAT,
                detail: format!("unsupported top-level tag <{tag}>"),
            });
        }
    }

    let mut parser = MjcfParser::new();
    let mut builder = PhysicsModelBuilder::new(model_name);
    builder
        .timestep(DEFAULT_TIMESTEP)
        .gravity(DEFAULT_GRAVITY)
        .integrator(Integrator::SemiImplicitEuler);

    // Pass 1: <compiler>, <option>, <default>, <asset>.
    for child in element_children(root) {
        match child.tag_name().name() {
            "compiler" => parser.parse_compiler(child)?,
            "option" => parser.parse_option(child, &mut builder)?,
            "default" => parser.parse_default(child, "")?,
            "asset" => parser.parse_asset(child)?,
            _ => {}
        }
    }

    // Pass 2: <worldbody>.
    for child in element_children(root) {
        if child.tag_name().name() == "worldbody" {
            parser.parse_worldbody(child, &mut builder)?;
        }
    }

    // Pass 3: <actuator>, <sensor>, <tendon> (resolved against populated tables).
    for child in element_children(root) {
        match child.tag_name().name() {
            "actuator" => parser.parse_actuators(child, &mut builder)?,
            "sensor" => parser.parse_sensors(child, &mut builder)?,
            "tendon" => parser.parse_tendons(child, &mut builder)?,
            _ => {}
        }
    }

    builder.build()
}

impl MjcfParser {
    fn parse_compiler(&mut self, node: Node<'_, '_>) -> PhysicsResult<()> {
        reject_unknown_attrs(
            node,
            &["angle", "coordinate", "inertiafromgeom"],
            "compiler",
        )?;
        reject_any_children(node, "compiler")?;

        if let Some(angle) = node.attribute("angle") {
            match angle {
                "degree" => self.compiler.angle_in_degrees = true,
                "radian" => self.compiler.angle_in_degrees = false,
                other => {
                    return Err(PhysicsError::InvalidConfig(format!(
                        "MJCF <compiler angle=\"{other}\">: expected \"degree\" or \"radian\""
                    )));
                }
            }
        }

        if let Some(coord) = node.attribute("coordinate") {
            match coord {
                "local" => {}
                "global" => {
                    return Err(PhysicsError::UnsupportedXml {
                        format: FORMAT,
                        detail: "compiler coordinate=\"global\" is not supported (use \"local\")"
                            .to_owned(),
                    });
                }
                other => {
                    return Err(PhysicsError::InvalidConfig(format!(
                        "MJCF <compiler coordinate=\"{other}\">: expected \"local\""
                    )));
                }
            }
        }

        if let Some(ifg) = node.attribute("inertiafromgeom") {
            self.compiler.inertia_from_geom = match ifg {
                "auto" => InertiaFromGeom::Auto,
                "true" => InertiaFromGeom::True,
                "false" => InertiaFromGeom::False,
                other => {
                    return Err(PhysicsError::InvalidConfig(format!(
                        "MJCF <compiler inertiafromgeom=\"{other}\">: expected \"auto\", \"true\", or \"false\""
                    )));
                }
            };
        }

        Ok(())
    }

    fn parse_option(
        &self,
        node: Node<'_, '_>,
        builder: &mut PhysicsModelBuilder,
    ) -> PhysicsResult<()> {
        reject_unknown_attrs(node, &["timestep", "gravity", "integrator"], "option")?;
        reject_any_children(node, "option")?;

        if let Some(raw_dt) = node.attribute("timestep") {
            let dt = parse_f64(raw_dt, "<option timestep>")?;
            if dt <= 0.0 {
                return Err(PhysicsError::InvalidConfig(format!(
                    "MJCF <option timestep> must be positive, got {dt}"
                )));
            }
            builder.timestep(dt);
        }

        if let Some(raw_g) = node.attribute("gravity") {
            let g = parse_f64_array::<3>(raw_g, "<option gravity>")?;
            builder.gravity(g);
        }

        if let Some(raw_int) = node.attribute("integrator") {
            let integrator = match raw_int {
                "Euler" => Integrator::SemiImplicitEuler,
                "RK4" => Integrator::Rk4,
                other => {
                    return Err(PhysicsError::UnsupportedXml {
                        format: FORMAT,
                        detail: format!(
                            "unsupported integrator \"{other}\" (expected \"Euler\" or \"RK4\")"
                        ),
                    });
                }
            };
            builder.integrator(integrator);
        }

        Ok(())
    }

    fn parse_default(&mut self, node: Node<'_, '_>, parent_class: &str) -> PhysicsResult<()> {
        reject_unknown_attrs(node, &["class"], "default")?;
        let class_name = node.attribute("class").unwrap_or(parent_class).to_owned();

        let mut class_entry = self.lookup_default(parent_class)?.clone();

        for child in element_children(node) {
            match child.tag_name().name() {
                "joint" => apply_joint_defaults(child, &mut class_entry.joint)?,
                "geom" => apply_geom_defaults(child, &mut class_entry.geom)?,
                "motor" => apply_actuator_defaults(child, "motor", &mut class_entry.motor)?,
                "position" => {
                    apply_actuator_defaults(child, "position", &mut class_entry.position)?;
                }
                "velocity" => {
                    apply_actuator_defaults(child, "velocity", &mut class_entry.velocity)?;
                }
                "default" => {
                    // Store current class before recursing so nested child inherits it.
                    self.defaults
                        .insert(class_name.clone(), class_entry.clone());
                    self.parse_default(child, &class_name)?;
                }
                other => {
                    return Err(PhysicsError::UnsupportedXml {
                        format: FORMAT,
                        detail: format!("unsupported tag <{other}> inside <default>"),
                    });
                }
            }
        }

        self.defaults.insert(class_name, class_entry);
        Ok(())
    }

    fn parse_asset(&mut self, node: Node<'_, '_>) -> PhysicsResult<()> {
        reject_unknown_attrs(node, &[], "asset")?;
        for child in element_children(node) {
            match child.tag_name().name() {
                "material" => {
                    reject_unknown_attrs(
                        child,
                        &["name", "rgba", "specular", "shininess", "reflectance"],
                        "material",
                    )?;
                    reject_any_children(child, "material")?;
                    let name = required_attr(child, "name", "material")?;
                    let rgba = if let Some(raw) = child.attribute("rgba") {
                        parse_rgba(raw, "<material rgba>")?
                    } else {
                        [0.5, 0.5, 0.5, 1.0]
                    };
                    if let Some(raw) = child.attribute("specular") {
                        let _ = parse_f64(raw, "<material specular>")?;
                    }
                    if let Some(raw) = child.attribute("shininess") {
                        let _ = parse_f64(raw, "<material shininess>")?;
                    }
                    if let Some(raw) = child.attribute("reflectance") {
                        let _ = parse_f64(raw, "<material reflectance>")?;
                    }
                    self.materials
                        .insert(name.to_owned(), AssetMaterial { rgba });
                }
                other => {
                    return Err(PhysicsError::UnsupportedXml {
                        format: FORMAT,
                        detail: format!("unsupported tag <{other}> inside <asset>"),
                    });
                }
            }
        }
        Ok(())
    }

    fn parse_worldbody(
        &mut self,
        node: Node<'_, '_>,
        builder: &mut PhysicsModelBuilder,
    ) -> PhysicsResult<()> {
        reject_unknown_attrs(node, &[], "worldbody")?;
        for child in element_children(node) {
            match child.tag_name().name() {
                "body" => self.parse_body(child, 0, "", builder)?,
                "geom" => {
                    let parsed = self.parse_geom(child, 0, "")?;
                    let geom_name = parsed.def.name.clone();
                    let geom_id = builder.add_geom(parsed.def);
                    self.geom_ids.insert(geom_name, geom_id);
                }
                "site" => {
                    let site = self.parse_site(child, 0)?;
                    let site_name = site.name.clone();
                    let site_id = builder.add_site(site);
                    self.site_ids.insert(site_name, site_id);
                }
                other => {
                    return Err(PhysicsError::UnsupportedXml {
                        format: FORMAT,
                        detail: format!("unsupported tag <{other}> inside <worldbody>"),
                    });
                }
            }
        }
        Ok(())
    }

    fn parse_body(
        &mut self,
        node: Node<'_, '_>,
        parent_id: usize,
        inherited_class: &str,
        builder: &mut PhysicsModelBuilder,
    ) -> PhysicsResult<()> {
        reject_unknown_attrs(
            node,
            &["name", "pos", "quat", "euler", "childclass"],
            "body",
        )?;
        let body_name =
            parse_opt_unique_name(node, "body", &mut self.auto_body_count, &self.body_ids)?;
        let active_class = node.attribute("childclass").unwrap_or(inherited_class);
        if !active_class.is_empty() {
            let _ = self.lookup_default(active_class)?;
        }

        let pos = parse_opt_vec3(node.attribute("pos"), [0.0; 3], "<body pos>")?;
        let quat = self.parse_orientation(
            node.attribute("quat"),
            node.attribute("euler"),
            "<body orientation>",
        )?;
        let children = self.collect_body_children(node, &body_name, active_class)?;

        let inertia = match self.compiler.inertia_from_geom {
            InertiaFromGeom::True => compute_body_inertia_from_geoms(&children.geoms)?,
            InertiaFromGeom::False => children.explicit_inertial.unwrap_or(SpatialInertia::ZERO),
            InertiaFromGeom::Auto => match children.explicit_inertial {
                Some(inert) => inert,
                None => compute_body_inertia_from_geoms(&children.geoms)?,
            },
        };

        let body_id = builder.add_body(BodyDef {
            name: body_name.clone(),
            parent: parent_id,
            pos,
            quat,
            inertia,
        });
        self.body_ids.insert(body_name, body_id);

        for mut pg in children.geoms {
            pg.def.body_id = body_id;
            let geom_name = pg.def.name.clone();
            let geom_id = builder.add_geom(pg.def);
            self.geom_ids.insert(geom_name, geom_id);
        }
        self.register_body_joints(&children.joints, body_id, active_class, builder)?;
        self.register_body_sites(&children.sites, body_id, builder)?;
        for bnode in children.child_bodies {
            self.parse_body(bnode, body_id, active_class, builder)?;
        }
        Ok(())
    }

    fn collect_body_children<'a>(
        &mut self,
        node: Node<'a, 'a>,
        body_name: &str,
        active_class: &str,
    ) -> PhysicsResult<BodyChildren<'a>> {
        let mut out = BodyChildren::default();
        for child in element_children(node) {
            match child.tag_name().name() {
                "inertial" => {
                    if out.explicit_inertial.is_some() {
                        return Err(PhysicsError::InvalidConfig(format!(
                            "body '{body_name}' has multiple <inertial> elements"
                        )));
                    }
                    out.explicit_inertial = Some(self.parse_inertial(child)?);
                }
                "geom" => out.geoms.push(self.parse_geom(child, 0, active_class)?),
                "joint" => out.joints.push(child),
                "site" => out.sites.push(child),
                "body" => out.child_bodies.push(child),
                other => {
                    return Err(PhysicsError::UnsupportedXml {
                        format: FORMAT,
                        detail: format!(
                            "unsupported tag <{other}> inside <body name=\"{body_name}\">"
                        ),
                    });
                }
            }
        }
        Ok(out)
    }

    fn register_body_joints(
        &mut self,
        joint_nodes: &[Node<'_, '_>],
        body_id: usize,
        active_class: &str,
        builder: &mut PhysicsModelBuilder,
    ) -> PhysicsResult<()> {
        for &jnode in joint_nodes {
            let joint = self.parse_joint(jnode, body_id, active_class)?;
            let joint_name = joint.name.clone();
            if self.joint_ids.contains_key(&joint_name) {
                return Err(PhysicsError::InvalidConfig(format!(
                    "duplicate MJCF joint name '{joint_name}'"
                )));
            }
            let joint_id = builder.add_joint(joint);
            self.joint_ids.insert(joint_name, joint_id);
        }
        Ok(())
    }

    fn register_body_sites(
        &mut self,
        site_nodes: &[Node<'_, '_>],
        body_id: usize,
        builder: &mut PhysicsModelBuilder,
    ) -> PhysicsResult<()> {
        for &snode in site_nodes {
            let site = self.parse_site(snode, body_id)?;
            let site_name = site.name.clone();
            if self.site_ids.contains_key(&site_name) {
                return Err(PhysicsError::InvalidConfig(format!(
                    "duplicate MJCF site name '{site_name}'"
                )));
            }
            let site_id = builder.add_site(site);
            self.site_ids.insert(site_name, site_id);
        }
        Ok(())
    }

    fn parse_inertial(&self, node: Node<'_, '_>) -> PhysicsResult<SpatialInertia> {
        reject_unknown_attrs(
            node,
            &["pos", "mass", "diaginertia", "fullinertia", "quat", "euler"],
            "inertial",
        )?;
        reject_any_children(node, "inertial")?;

        let com = parse_opt_vec3(node.attribute("pos"), [0.0; 3], "<inertial pos>")?;
        let raw_mass = required_attr(node, "mass", "inertial")?;
        let mass = parse_f64(raw_mass, "<inertial mass>")?;
        if mass < 0.0 {
            return Err(PhysicsError::InvalidConfig(format!(
                "MJCF <inertial mass> must be non-negative, got {mass}"
            )));
        }

        let has_diag = node.attribute("diaginertia").is_some();
        let has_full = node.attribute("fullinertia").is_some();
        if has_diag && has_full {
            return Err(PhysicsError::InvalidConfig(
                "MJCF <inertial> cannot specify both diaginertia and fullinertia".to_owned(),
            ));
        }

        let local_inertia: Mat3 = if let Some(raw_diag) = node.attribute("diaginertia") {
            let d = parse_f64_array::<3>(raw_diag, "<inertial diaginertia>")?;
            if d[0] < 0.0 || d[1] < 0.0 || d[2] < 0.0 {
                return Err(PhysicsError::InvalidConfig(
                    "MJCF <inertial diaginertia> components must be non-negative".to_owned(),
                ));
            }
            [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]]
        } else if let Some(raw_full) = node.attribute("fullinertia") {
            let f = parse_f64_array::<6>(raw_full, "<inertial fullinertia>")?;
            [[f[0], f[3], f[4]], [f[3], f[1], f[5]], [f[4], f[5], f[2]]]
        } else {
            [[0.0; 3]; 3]
        };

        let quat = self.parse_orientation(
            node.attribute("quat"),
            node.attribute("euler"),
            "<inertial orientation>",
        )?;
        let rotated_inertia = rotate_inertia_tensor(local_inertia, quat);

        SpatialInertia::new(mass, com, rotated_inertia)
    }

    fn parse_joint(
        &mut self,
        node: Node<'_, '_>,
        body_id: usize,
        inherited_class: &str,
    ) -> PhysicsResult<JointDef> {
        reject_unknown_attrs(
            node,
            &[
                "name",
                "type",
                "pos",
                "axis",
                "range",
                "damping",
                "stiffness",
                "armature",
                "ref",
                "limited",
                "class",
            ],
            "joint",
        )?;
        reject_any_children(node, "joint")?;

        let class_name = node.attribute("class").unwrap_or(inherited_class);
        let defs = self.lookup_default(class_name)?.joint.clone();

        let name = match node.attribute("name") {
            Some(n) if !n.trim().is_empty() => n.trim().to_owned(),
            Some(_) => {
                return Err(PhysicsError::InvalidConfig(
                    "MJCF <joint> name must not be empty".to_owned(),
                ));
            }
            None => Self::next_auto_name("joint", &mut self.auto_joint_count),
        };

        let kind_str = node
            .attribute("type")
            .or(defs.kind.as_deref())
            .unwrap_or("hinge");
        let kind = match kind_str {
            "free" => JointKind::Free,
            "ball" => JointKind::Ball,
            "hinge" => JointKind::Hinge,
            "slide" => JointKind::Slide,
            other => {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!(
                        "unsupported joint type \"{other}\" on <joint name=\"{name}\">"
                    ),
                });
            }
        };

        let pos_attr = node.attribute("pos").or(defs.pos.as_deref());
        let pos = parse_opt_vec3(pos_attr, [0.0; 3], "<joint pos>")?;

        let axis_attr = node.attribute("axis").or(defs.axis.as_deref());
        let raw_axis = parse_opt_vec3(axis_attr, [0.0, 0.0, 1.0], "<joint axis>")?;
        let axis = v3_normalize(raw_axis)?;

        let range_attr = node.attribute("range").or(defs.range.as_deref());
        let limited_attr = node.attribute("limited").or(defs.limited.as_deref());
        let is_limited = match limited_attr {
            Some("true") => true,
            Some("false") => false,
            Some("auto") | None => range_attr.is_some(),
            Some(other) => {
                return Err(PhysicsError::InvalidConfig(format!(
                    "MJCF <joint limited=\"{other}\">: expected \"true\", \"false\", or \"auto\""
                )));
            }
        };

        let is_angular = matches!(kind, JointKind::Hinge | JointKind::Ball);
        let range = if is_limited {
            let raw_range = range_attr.ok_or_else(|| {
                PhysicsError::InvalidConfig(format!(
                    "MJCF <joint name=\"{name}\"> has limited=\"true\" without range"
                ))
            })?;
            let r = parse_f64_array::<2>(raw_range, "<joint range>")?;
            let (lo, hi) = if is_angular {
                (self.angle_to_rad(r[0]), self.angle_to_rad(r[1]))
            } else {
                (r[0], r[1])
            };
            if lo > hi {
                return Err(PhysicsError::InvalidConfig(format!(
                    "MJCF <joint name=\"{name}\"> range min ({lo}) > max ({hi})"
                )));
            }
            Some((lo, hi))
        } else {
            None
        };

        let damping = parse_opt_f64(
            node.attribute("damping").or(defs.damping.as_deref()),
            0.0,
            "<joint damping>",
        )?;
        let stiffness = parse_opt_f64(
            node.attribute("stiffness").or(defs.stiffness.as_deref()),
            0.0,
            "<joint stiffness>",
        )?;
        let armature = parse_opt_f64(
            node.attribute("armature").or(defs.armature.as_deref()),
            0.0,
            "<joint armature>",
        )?;
        let raw_ref = parse_opt_f64(
            node.attribute("ref").or(defs.ref_pos.as_deref()),
            0.0,
            "<joint ref>",
        )?;
        let ref_pos = if is_angular {
            self.angle_to_rad(raw_ref)
        } else {
            raw_ref
        };

        if damping < 0.0 || stiffness < 0.0 || armature < 0.0 {
            return Err(PhysicsError::InvalidConfig(format!(
                "MJCF <joint name=\"{name}\"> damping/stiffness/armature must be non-negative"
            )));
        }

        Ok(JointDef {
            name,
            body_id,
            kind,
            pos,
            axis,
            range,
            damping,
            stiffness,
            armature,
            ref_pos,
        })
    }

    fn parse_geom(
        &mut self,
        node: Node<'_, '_>,
        body_id: usize,
        inherited_class: &str,
    ) -> PhysicsResult<ParsedGeom> {
        reject_unknown_attrs(
            node,
            &[
                "name",
                "type",
                "pos",
                "quat",
                "euler",
                "fromto",
                "size",
                "rgba",
                "material",
                "friction",
                "solref",
                "solimp",
                "contype",
                "conaffinity",
                "mass",
                "density",
                "class",
            ],
            "geom",
        )?;
        reject_any_children(node, "geom")?;

        let class_name = node.attribute("class").unwrap_or(inherited_class);
        let defs = self.lookup_default(class_name)?.geom.clone();
        let name = parse_opt_auto_name(node, "geom", &mut self.auto_geom_count)?;
        let kind_str = node
            .attribute("type")
            .or(defs.kind.as_deref())
            .unwrap_or("sphere");
        let size_raw = node
            .attribute("size")
            .or(defs.size.as_deref())
            .ok_or_else(|| {
                PhysicsError::InvalidConfig(format!("MJCF <geom name=\"{name}\"> missing size"))
            })?;
        let sizes = parse_f64_slice(size_raw, "<geom size>")?;

        let (pos, quat, fromto_half_len) = self.parse_geom_pose(node, &defs)?;
        let shape = parse_geom_shape(kind_str, &name, &sizes, fromto_half_len)?;
        let rgba = self.parse_geom_rgba(node, &defs, &name)?;
        let friction = parse_geom_friction(
            node.attribute("friction").or(defs.friction.as_deref()),
            &name,
        )?;
        let solref = parse_geom_solref(node.attribute("solref").or(defs.solref.as_deref()))?;
        let solimp = parse_geom_solimp(node.attribute("solimp").or(defs.solimp.as_deref()), &name)?;
        let contype = parse_opt_u32(
            node.attribute("contype").or(defs.contype.as_deref()),
            1,
            "<geom contype>",
        )?;
        let conaffinity = parse_opt_u32(
            node.attribute("conaffinity")
                .or(defs.conaffinity.as_deref()),
            1,
            "<geom conaffinity>",
        )?;
        let (mass, density) = parse_geom_mass_density(node, &defs, &name)?;

        Ok(ParsedGeom {
            def: GeomDef {
                name,
                body_id,
                shape,
                pos,
                quat,
                friction,
                solref,
                solimp,
                rgba,
                contype,
                conaffinity,
            },
            mass,
            density,
        })
    }

    fn parse_site(&mut self, node: Node<'_, '_>, body_id: usize) -> PhysicsResult<SiteDef> {
        reject_unknown_attrs(node, &["name", "pos", "quat", "euler"], "site")?;
        reject_any_children(node, "site")?;

        let name = match node.attribute("name") {
            Some(n) if !n.trim().is_empty() => n.trim().to_owned(),
            Some(_) => {
                return Err(PhysicsError::InvalidConfig(
                    "MJCF <site> name must not be empty".to_owned(),
                ));
            }
            None => Self::next_auto_name("site", &mut self.auto_site_count),
        };
        let pos = parse_opt_vec3(node.attribute("pos"), [0.0; 3], "<site pos>")?;
        let quat = self.parse_orientation(
            node.attribute("quat"),
            node.attribute("euler"),
            "<site orientation>",
        )?;

        Ok(SiteDef {
            name,
            body_id,
            pos,
            quat,
        })
    }

    fn parse_actuators(
        &mut self,
        node: Node<'_, '_>,
        builder: &mut PhysicsModelBuilder,
    ) -> PhysicsResult<()> {
        reject_unknown_attrs(node, &[], "actuator")?;
        for child in element_children(node) {
            let act = self.parse_single_actuator(child)?;
            builder.add_actuator(act);
        }
        Ok(())
    }

    fn parse_single_actuator(&mut self, child: Node<'_, '_>) -> PhysicsResult<ActuatorDef> {
        let tag = child.tag_name().name();
        let allowed_attrs: &[&str] = match tag {
            "motor" => &["name", "joint", "gear", "ctrlrange", "ctrllimited", "class"],
            "position" => &[
                "name",
                "joint",
                "gear",
                "kp",
                "kv",
                "ctrlrange",
                "ctrllimited",
                "class",
            ],
            "velocity" => &[
                "name",
                "joint",
                "gear",
                "kv",
                "ctrlrange",
                "ctrllimited",
                "class",
            ],
            other => {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!("unsupported tag <{other}> inside <actuator>"),
                });
            }
        };
        reject_unknown_attrs(child, allowed_attrs, tag)?;
        reject_any_children(child, tag)?;

        let class_name = child.attribute("class").unwrap_or("");
        let default_entry = self.lookup_default(class_name)?;
        let defs = match tag {
            "motor" => default_entry.motor.clone(),
            "position" => default_entry.position.clone(),
            _ => default_entry.velocity.clone(),
        };

        let name = parse_opt_auto_name(child, tag, &mut self.auto_actuator_count)?;
        let joint_name = required_attr(child, "joint", tag)?;
        let &joint_id = self.joint_ids.get(joint_name).ok_or_else(|| {
            PhysicsError::UnknownName(format!(
                "MJCF <{tag} name=\"{name}\"> references unknown joint '{joint_name}'"
            ))
        })?;
        let gear = parse_opt_f64(
            child.attribute("gear").or(defs.gear.as_deref()),
            1.0,
            "<actuator gear>",
        )?;
        let ctrl_range = parse_actuator_ctrl_range(child, &defs, tag, &name)?;
        let kind = parse_actuator_kind(child, &defs, tag)?;
        Ok(ActuatorDef {
            name,
            joint_id,
            kind,
            gear,
            ctrl_range,
        })
    }

    fn parse_sensors(
        &mut self,
        node: Node<'_, '_>,
        builder: &mut PhysicsModelBuilder,
    ) -> PhysicsResult<()> {
        reject_unknown_attrs(node, &[], "sensor")?;
        for child in element_children(node) {
            let sensor = self.parse_single_sensor(child)?;
            builder.add_sensor(sensor);
        }
        Ok(())
    }

    fn parse_single_sensor(&mut self, child: Node<'_, '_>) -> PhysicsResult<SensorDef> {
        let tag = child.tag_name().name();
        reject_any_children(child, tag)?;
        let name = parse_opt_auto_name(child, tag, &mut self.auto_sensor_count)?;
        let target = match tag {
            "jointpos" | "jointvel" => {
                reject_unknown_attrs(child, &["name", "joint"], tag)?;
                let joint_name = required_attr(child, "joint", tag)?;
                if !self.joint_ids.contains_key(joint_name) {
                    return Err(PhysicsError::UnknownName(format!(
                        "MJCF <{tag} name=\"{name}\"> references unknown joint '{joint_name}'"
                    )));
                }
                joint_name.to_owned()
            }
            "framepos" | "framequat" => {
                reject_unknown_attrs(child, &["name", "objtype", "objname"], tag)?;
                self.resolve_frame_sensor_target(child, tag, &name)?
            }
            "touch" | "accelerometer" | "gyro" => {
                reject_unknown_attrs(child, &["name", "site"], tag)?;
                let site_name = required_attr(child, "site", tag)?;
                if !self.site_ids.contains_key(site_name) {
                    return Err(PhysicsError::UnknownName(format!(
                        "MJCF <{tag} name=\"{name}\"> references unknown site '{site_name}'"
                    )));
                }
                site_name.to_owned()
            }
            other => {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!("unsupported tag <{other}> inside <sensor>"),
                });
            }
        };
        Ok(SensorDef {
            name,
            kind: tag.to_owned(),
            target,
        })
    }

    fn resolve_frame_sensor_target(
        &self,
        node: Node<'_, '_>,
        tag: &str,
        sensor_name: &str,
    ) -> PhysicsResult<String> {
        let objtype = required_attr(node, "objtype", tag)?;
        let objname = required_attr(node, "objname", tag)?;
        let exists = match objtype {
            "body" => self.body_ids.contains_key(objname),
            "site" => self.site_ids.contains_key(objname),
            "geom" => self.geom_ids.contains_key(objname),
            other => {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!(
                        "unsupported objtype=\"{other}\" on <{tag} name=\"{sensor_name}\"> (expected \"body\", \"site\", or \"geom\")"
                    ),
                });
            }
        };
        if !exists {
            return Err(PhysicsError::UnknownName(format!(
                "MJCF <{tag} name=\"{sensor_name}\"> references unknown {objtype} '{objname}'"
            )));
        }
        Ok(objname.to_owned())
    }

    fn parse_tendons(
        &mut self,
        node: Node<'_, '_>,
        builder: &mut PhysicsModelBuilder,
    ) -> PhysicsResult<()> {
        reject_unknown_attrs(node, &[], "tendon")?;
        for child in element_children(node) {
            let tendon = self.parse_single_tendon(child)?;
            builder.add_tendon(tendon);
        }
        Ok(())
    }

    fn parse_single_tendon(&mut self, child: Node<'_, '_>) -> PhysicsResult<TendonDef> {
        let tag = child.tag_name().name();
        if tag != "fixed" {
            return Err(PhysicsError::UnsupportedXml {
                format: FORMAT,
                detail: format!("unsupported tag <{tag}> inside <tendon> (expected <fixed>)"),
            });
        }
        reject_unknown_attrs(child, &["name"], "fixed")?;
        let name = parse_opt_auto_name(child, "tendon", &mut self.auto_tendon_count)?;

        let mut joint_coefs = Vec::new();
        for term in element_children(child) {
            if term.tag_name().name() != "joint" {
                return Err(PhysicsError::UnsupportedXml {
                    format: FORMAT,
                    detail: format!(
                        "unsupported tag <{}> inside <fixed name=\"{name}\">",
                        term.tag_name().name()
                    ),
                });
            }
            reject_unknown_attrs(term, &["joint", "coef"], "joint")?;
            reject_any_children(term, "joint")?;
            let joint_name = required_attr(term, "joint", "joint")?;
            let &joint_id = self.joint_ids.get(joint_name).ok_or_else(|| {
                PhysicsError::UnknownName(format!(
                    "MJCF tendon <fixed name=\"{name}\"> references unknown joint '{joint_name}'"
                ))
            })?;
            let coef = parse_f64(required_attr(term, "coef", "joint")?, "<fixed joint coef>")?;
            joint_coefs.push((joint_id, coef));
        }

        if joint_coefs.is_empty() {
            return Err(PhysicsError::InvalidConfig(format!(
                "MJCF tendon <fixed name=\"{name}\"> must contain at least one <joint>"
            )));
        }
        Ok(TendonDef { name, joint_coefs })
    }

    fn parse_orientation(
        &self,
        quat_attr: Option<&str>,
        euler_attr: Option<&str>,
        ctx: &str,
    ) -> PhysicsResult<Quat> {
        if quat_attr.is_some() && euler_attr.is_some() {
            return Err(PhysicsError::InvalidConfig(format!(
                "MJCF {ctx}: cannot specify both quat and euler"
            )));
        }
        if let Some(raw_q) = quat_attr {
            let q = parse_f64_array::<4>(raw_q, ctx)?;
            return Quat::new(q[0], q[1], q[2], q[3]).normalize();
        }
        if let Some(raw_e) = euler_attr {
            let e = parse_f64_array::<3>(raw_e, ctx)?;
            let rad = [
                self.angle_to_rad(e[0]),
                self.angle_to_rad(e[1]),
                self.angle_to_rad(e[2]),
            ];
            return euler_xyz_to_quat(rad);
        }
        Ok(Quat::IDENTITY)
    }

    fn parse_geom_pose(
        &self,
        node: Node<'_, '_>,
        defs: &GeomDefaults,
    ) -> PhysicsResult<(Vec3, Quat, Option<f64>)> {
        if let Some(raw_ft) = node.attribute("fromto") {
            let ft = parse_f64_array::<6>(raw_ft, "<geom fromto>")?;
            let (p, q, hl) = fromto_to_pose(ft)?;
            return Ok((p, q, Some(hl)));
        }
        let p = parse_opt_vec3(
            node.attribute("pos").or(defs.pos.as_deref()),
            [0.0; 3],
            "<geom pos>",
        )?;
        let q = self.parse_orientation(
            node.attribute("quat").or(defs.quat.as_deref()),
            node.attribute("euler").or(defs.euler.as_deref()),
            "<geom orientation>",
        )?;
        Ok((p, q, None))
    }

    fn parse_geom_rgba(
        &self,
        node: Node<'_, '_>,
        defs: &GeomDefaults,
        name: &str,
    ) -> PhysicsResult<[f32; 4]> {
        if let Some(raw_rgba) = node.attribute("rgba").or(defs.rgba.as_deref()) {
            return parse_rgba(raw_rgba, "<geom rgba>");
        }
        if let Some(mat_name) = node.attribute("material") {
            return Ok(self
                .materials
                .get(mat_name)
                .ok_or_else(|| {
                    PhysicsError::UnknownName(format!(
                        "MJCF <geom name=\"{name}\"> references unknown material '{mat_name}'"
                    ))
                })?
                .rgba);
        }
        Ok([0.5, 0.5, 0.5, 1.0])
    }
}

#[derive(Default)]
struct BodyChildren<'a> {
    explicit_inertial: Option<SpatialInertia>,
    geoms: Vec<ParsedGeom>,
    joints: Vec<Node<'a, 'a>>,
    sites: Vec<Node<'a, 'a>>,
    child_bodies: Vec<Node<'a, 'a>>,
}

fn parse_opt_auto_name(
    node: Node<'_, '_>,
    tag: &str,
    counter: &mut usize,
) -> PhysicsResult<String> {
    match node.attribute("name") {
        Some(n) if !n.trim().is_empty() => Ok(n.trim().to_owned()),
        Some(_) => Err(PhysicsError::InvalidConfig(format!(
            "MJCF <{tag}> name must not be empty"
        ))),
        None => Ok(MjcfParser::next_auto_name(tag, counter)),
    }
}

fn parse_opt_unique_name(
    node: Node<'_, '_>,
    tag: &str,
    counter: &mut usize,
    existing: &HashMap<String, usize>,
) -> PhysicsResult<String> {
    let name = parse_opt_auto_name(node, tag, counter)?;
    if existing.contains_key(&name) {
        return Err(PhysicsError::InvalidConfig(format!(
            "duplicate MJCF {tag} name '{name}'"
        )));
    }
    Ok(name)
}

fn parse_geom_shape(
    kind_str: &str,
    name: &str,
    sizes: &[f64],
    fromto_half_len: Option<f64>,
) -> PhysicsResult<GeomShape> {
    match kind_str {
        "plane" => {
            if sizes.len() != 3 || sizes.iter().any(|&v| v < 0.0) {
                return Err(PhysicsError::InvalidConfig(format!(
                    "MJCF plane <geom name=\"{name}\"> expects 3 non-negative size values"
                )));
            }
            Ok(GeomShape::Plane {
                normal: [0.0, 0.0, 1.0],
            })
        }
        "sphere" => {
            if sizes.len() != 1 || sizes[0] <= 0.0 {
                return Err(PhysicsError::InvalidConfig(format!(
                    "MJCF sphere <geom name=\"{name}\"> expects 1 positive radius"
                )));
            }
            Ok(GeomShape::Sphere { radius: sizes[0] })
        }
        "capsule" => {
            let (radius, half_length) =
                parse_radial_length(kind_str, name, sizes, fromto_half_len)?;
            Ok(GeomShape::Capsule {
                radius,
                half_length,
            })
        }
        "cylinder" => {
            let (radius, half_length) =
                parse_radial_length(kind_str, name, sizes, fromto_half_len)?;
            Ok(GeomShape::Cylinder {
                radius,
                half_length,
            })
        }
        "box" => {
            if sizes.len() != 3 || sizes.iter().any(|&v| v <= 0.0) {
                return Err(PhysicsError::InvalidConfig(format!(
                    "MJCF box <geom name=\"{name}\"> expects 3 positive half-extents"
                )));
            }
            Ok(GeomShape::Box {
                half_extents: [sizes[0], sizes[1], sizes[2]],
            })
        }
        other => Err(PhysicsError::UnsupportedXml {
            format: FORMAT,
            detail: format!("unsupported geom type \"{other}\" on <geom name=\"{name}\">"),
        }),
    }
}

fn parse_radial_length(
    kind_str: &str,
    name: &str,
    sizes: &[f64],
    fromto_half_len: Option<f64>,
) -> PhysicsResult<(f64, f64)> {
    match fromto_half_len {
        Some(hl) => {
            if sizes.len() != 1 || sizes[0] <= 0.0 {
                return Err(PhysicsError::InvalidConfig(format!(
                    "MJCF {kind_str} <geom name=\"{name}\"> with fromto expects 1 positive radius"
                )));
            }
            Ok((sizes[0], hl))
        }
        None => {
            if sizes.len() != 2 || sizes[0] <= 0.0 || sizes[1] <= 0.0 {
                return Err(PhysicsError::InvalidConfig(format!(
                    "MJCF {kind_str} <geom name=\"{name}\"> expects 2 positive sizes (radius, half_length)"
                )));
            }
            Ok((sizes[0], sizes[1]))
        }
    }
}

fn parse_geom_friction(raw: Option<&str>, name: &str) -> PhysicsResult<[f64; 3]> {
    let Some(raw_f) = raw else {
        return Ok([1.0, 0.005, 0.0001]);
    };
    let vals = parse_f64_slice(raw_f, "<geom friction>")?;
    if vals.is_empty() || vals.len() > 3 || vals.iter().any(|&v| v < 0.0) {
        return Err(PhysicsError::InvalidConfig(format!(
            "MJCF <geom name=\"{name}\"> friction expects 1..=3 non-negative floats"
        )));
    }
    Ok([
        vals[0],
        vals.get(1).copied().unwrap_or(0.005),
        vals.get(2).copied().unwrap_or(0.0001),
    ])
}

fn parse_geom_solref(raw: Option<&str>) -> PhysicsResult<SolRef> {
    let Some(raw_sr) = raw else {
        return Ok(SolRef::default());
    };
    let sr = parse_f64_array::<2>(raw_sr, "<geom solref>")?;
    Ok(SolRef {
        timeconst: sr[0],
        dampratio: sr[1],
    })
}

fn parse_geom_solimp(raw: Option<&str>, name: &str) -> PhysicsResult<SolImp> {
    let Some(raw_si) = raw else {
        return Ok(SolImp::default());
    };
    let vals = parse_f64_slice(raw_si, "<geom solimp>")?;
    if vals.len() != 3 && vals.len() != 5 {
        return Err(PhysicsError::InvalidConfig(format!(
            "MJCF <geom name=\"{name}\"> solimp expects 3 or 5 floats, got {}",
            vals.len()
        )));
    }
    Ok(SolImp {
        dmin: vals[0],
        dmax: vals[1],
        width: vals[2],
    })
}

fn parse_geom_mass_density(
    node: Node<'_, '_>,
    defs: &GeomDefaults,
    name: &str,
) -> PhysicsResult<(Option<f64>, f64)> {
    let mass = match node.attribute("mass").or(defs.mass.as_deref()) {
        Some(raw_m) => {
            let m = parse_f64(raw_m, "<geom mass>")?;
            if m < 0.0 {
                return Err(PhysicsError::InvalidConfig(format!(
                    "MJCF <geom name=\"{name}\"> mass must be non-negative, got {m}"
                )));
            }
            Some(m)
        }
        None => None,
    };
    let density = parse_opt_f64(
        node.attribute("density").or(defs.density.as_deref()),
        DEFAULT_DENSITY,
        "<geom density>",
    )?;
    if density < 0.0 {
        return Err(PhysicsError::InvalidConfig(format!(
            "MJCF <geom name=\"{name}\"> density must be non-negative, got {density}"
        )));
    }
    Ok((mass, density))
}

fn parse_actuator_ctrl_range(
    child: Node<'_, '_>,
    defs: &ActuatorDefaults,
    tag: &str,
    name: &str,
) -> PhysicsResult<Option<(f64, f64)>> {
    let ctrlrange_attr = child.attribute("ctrlrange").or(defs.ctrlrange.as_deref());
    let ctrllimited_attr = child
        .attribute("ctrllimited")
        .or(defs.ctrllimited.as_deref());
    let ctrl_limited = match ctrllimited_attr {
        Some("true") => true,
        Some("false") => false,
        Some("auto") | None => ctrlrange_attr.is_some(),
        Some(other) => {
            return Err(PhysicsError::InvalidConfig(format!(
                "MJCF <{tag} ctrllimited=\"{other}\">: expected \"true\", \"false\", or \"auto\""
            )));
        }
    };
    if !ctrl_limited {
        return Ok(None);
    }
    let raw = ctrlrange_attr.ok_or_else(|| {
        PhysicsError::InvalidConfig(format!(
            "MJCF <{tag} name=\"{name}\"> has ctrllimited=\"true\" without ctrlrange"
        ))
    })?;
    let r = parse_f64_array::<2>(raw, "<actuator ctrlrange>")?;
    if r[0] > r[1] {
        return Err(PhysicsError::InvalidConfig(format!(
            "MJCF <{tag} name=\"{name}\"> ctrlrange min ({}) > max ({})",
            r[0], r[1]
        )));
    }
    Ok(Some((r[0], r[1])))
}

fn parse_actuator_kind(
    child: Node<'_, '_>,
    defs: &ActuatorDefaults,
    tag: &str,
) -> PhysicsResult<ActuatorKind> {
    match tag {
        "motor" => Ok(ActuatorKind::Motor),
        "position" => {
            let kp = parse_opt_f64(
                child.attribute("kp").or(defs.kp.as_deref()),
                1.0,
                "<position kp>",
            )?;
            let _ = parse_opt_f64(
                child.attribute("kv").or(defs.kv.as_deref()),
                0.0,
                "<position kv>",
            )?;
            Ok(ActuatorKind::Position { kp })
        }
        _ => {
            let kv = parse_opt_f64(
                child.attribute("kv").or(defs.kv.as_deref()),
                1.0,
                "<velocity kv>",
            )?;
            Ok(ActuatorKind::Velocity { kv })
        }
    }
}

fn single_geom_inertia(pg: &ParsedGeom) -> PhysicsResult<Option<SpatialInertia>> {
    match pg.def.shape {
        GeomShape::Plane { .. } => Ok(None),
        GeomShape::Sphere { radius } => {
            let mass = pg
                .mass
                .unwrap_or((4.0 / 3.0) * PI * radius * radius * radius * pg.density);
            if mass <= 0.0 {
                Ok(None)
            } else {
                Ok(Some(SpatialInertia::from_sphere(mass, radius)?))
            }
        }
        GeomShape::Box { half_extents } => {
            let mass = pg
                .mass
                .unwrap_or(8.0 * half_extents[0] * half_extents[1] * half_extents[2] * pg.density);
            if mass <= 0.0 {
                Ok(None)
            } else {
                Ok(Some(SpatialInertia::from_box(mass, half_extents)?))
            }
        }
        GeomShape::Capsule {
            radius,
            half_length,
        } => {
            let vol = PI * radius * radius * (2.0 * half_length)
                + (4.0 / 3.0) * PI * radius * radius * radius;
            let mass = pg.mass.unwrap_or(vol * pg.density);
            if mass <= 0.0 {
                Ok(None)
            } else {
                Ok(Some(SpatialInertia::from_capsule(
                    mass,
                    radius,
                    half_length,
                )?))
            }
        }
        GeomShape::Cylinder {
            radius,
            half_length,
        } => {
            let mass = pg
                .mass
                .unwrap_or(PI * radius * radius * (2.0 * half_length) * pg.density);
            if mass <= 0.0 {
                Ok(None)
            } else {
                Ok(Some(SpatialInertia::from_cylinder(
                    mass,
                    radius,
                    half_length,
                )?))
            }
        }
    }
}

fn apply_joint_defaults(node: Node<'_, '_>, dst: &mut JointDefaults) -> PhysicsResult<()> {
    reject_unknown_attrs(
        node,
        &[
            "type",
            "pos",
            "axis",
            "range",
            "damping",
            "stiffness",
            "armature",
            "ref",
            "limited",
        ],
        "joint",
    )?;
    reject_any_children(node, "joint")?;

    if let Some(v) = node.attribute("type") {
        dst.kind = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("pos") {
        dst.pos = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("axis") {
        dst.axis = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("range") {
        dst.range = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("damping") {
        dst.damping = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("stiffness") {
        dst.stiffness = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("armature") {
        dst.armature = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("ref") {
        dst.ref_pos = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("limited") {
        dst.limited = Some(v.to_owned());
    }
    Ok(())
}

fn apply_geom_defaults(node: Node<'_, '_>, dst: &mut GeomDefaults) -> PhysicsResult<()> {
    reject_unknown_attrs(
        node,
        &[
            "type",
            "pos",
            "quat",
            "euler",
            "size",
            "rgba",
            "friction",
            "solref",
            "solimp",
            "contype",
            "conaffinity",
            "mass",
            "density",
        ],
        "geom",
    )?;
    reject_any_children(node, "geom")?;

    if let Some(v) = node.attribute("type") {
        dst.kind = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("pos") {
        dst.pos = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("quat") {
        dst.quat = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("euler") {
        dst.euler = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("size") {
        dst.size = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("rgba") {
        dst.rgba = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("friction") {
        dst.friction = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("solref") {
        dst.solref = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("solimp") {
        dst.solimp = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("contype") {
        dst.contype = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("conaffinity") {
        dst.conaffinity = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("mass") {
        dst.mass = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("density") {
        dst.density = Some(v.to_owned());
    }
    Ok(())
}

fn apply_actuator_defaults(
    node: Node<'_, '_>,
    tag: &str,
    dst: &mut ActuatorDefaults,
) -> PhysicsResult<()> {
    let allowed: &[&str] = match tag {
        "motor" => &["gear", "ctrlrange", "ctrllimited"],
        "position" => &["gear", "kp", "kv", "ctrlrange", "ctrllimited"],
        _ => &["gear", "kv", "ctrlrange", "ctrllimited"],
    };
    reject_unknown_attrs(node, allowed, tag)?;
    reject_any_children(node, tag)?;

    if let Some(v) = node.attribute("gear") {
        dst.gear = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("kp") {
        dst.kp = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("kv") {
        dst.kv = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("ctrlrange") {
        dst.ctrlrange = Some(v.to_owned());
    }
    if let Some(v) = node.attribute("ctrllimited") {
        dst.ctrllimited = Some(v.to_owned());
    }
    Ok(())
}

fn compute_body_inertia_from_geoms(geoms: &[ParsedGeom]) -> PhysicsResult<SpatialInertia> {
    let mut total_mass = 0.0_f64;
    let mut weighted_com = [0.0_f64; 3];
    let mut geom_inertias: Vec<(f64, Vec3, Mat3)> = Vec::with_capacity(geoms.len());

    for pg in geoms {
        let Some(shape_inertia) = single_geom_inertia(pg)? else {
            continue;
        };
        let m = shape_inertia.mass;
        let rot_i = rotate_inertia_tensor(shape_inertia.inertia, pg.def.quat);
        total_mass += m;
        weighted_com[0] += m * pg.def.pos[0];
        weighted_com[1] += m * pg.def.pos[1];
        weighted_com[2] += m * pg.def.pos[2];
        geom_inertias.push((m, pg.def.pos, rot_i));
    }

    if total_mass <= 0.0 {
        return Ok(SpatialInertia::ZERO);
    }

    let com: Vec3 = [
        weighted_com[0] / total_mass,
        weighted_com[1] / total_mass,
        weighted_com[2] / total_mass,
    ];

    // Combine inertia tensors about the composite COM using the parallel axis theorem.
    let mut sum: Mat3 = [[0.0; 3]; 3];
    for (m, pos, rot_i) in geom_inertias {
        let dx = pos[0] - com[0];
        let dy = pos[1] - com[1];
        let dz = pos[2] - com[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        let shift = [
            [m * (r2 - dx * dx), -m * dx * dy, -m * dx * dz],
            [-m * dy * dx, m * (r2 - dy * dy), -m * dy * dz],
            [-m * dz * dx, -m * dz * dy, m * (r2 - dz * dz)],
        ];
        for i in 0..3 {
            for j in 0..3 {
                sum[i][j] += rot_i[i][j] + shift[i][j];
            }
        }
    }

    SpatialInertia::new(total_mass, com, sum)
}

fn rotate_inertia_tensor(inertia: Mat3, quat: Quat) -> Mat3 {
    let r = quat.to_mat3();
    m3_mul(m3_mul(r, inertia), m3_transpose(r))
}

fn euler_xyz_to_quat(e: [f64; 3]) -> PhysicsResult<Quat> {
    let qx = Quat::from_axis_angle([1.0, 0.0, 0.0], e[0])?;
    let qy = Quat::from_axis_angle([0.0, 1.0, 0.0], e[1])?;
    let qz = Quat::from_axis_angle([0.0, 0.0, 1.0], e[2])?;
    qx.mul(&qy).mul(&qz).normalize()
}

fn fromto_to_pose(ft: [f64; 6]) -> PhysicsResult<(Vec3, Quat, f64)> {
    let dx = ft[3] - ft[0];
    let dy = ft[4] - ft[1];
    let dz = ft[5] - ft[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return Err(PhysicsError::InvalidConfig(
            "MJCF <geom fromto> endpoints must be distinct".to_owned(),
        ));
    }

    let pos: Vec3 = [
        0.5 * (ft[0] + ft[3]),
        0.5 * (ft[1] + ft[4]),
        0.5 * (ft[2] + ft[5]),
    ];
    let dir: Vec3 = [dx / len, dy / len, dz / len];
    let dot = dir[2].clamp(-1.0, 1.0);
    let quat = if dot > 1.0 - 1e-12 {
        Quat::IDENTITY
    } else if dot < -1.0 + 1e-12 {
        Quat::new(0.0, 1.0, 0.0, 0.0)
    } else {
        // Cross product (0, 0, 1) x dir = (-dir[1], dir[0], 0)
        let axis = v3_normalize([-dir[1], dir[0], 0.0])?;
        Quat::from_axis_angle(axis, dot.acos())?
    };

    Ok((pos, quat, 0.5 * len))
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
            PhysicsError::InvalidXml(format!("MJCF <{tag}> missing required attribute '{attr}'"))
        })
}

fn parse_f64(raw: &str, ctx: &str) -> PhysicsResult<f64> {
    let trimmed = raw.trim();
    let val: f64 = trimmed
        .parse()
        .map_err(|_| PhysicsError::InvalidXml(format!("MJCF {ctx}: invalid float '{raw}'")))?;
    if !val.is_finite() {
        return Err(PhysicsError::NonFinite(format!(
            "MJCF {ctx}: non-finite float '{raw}'"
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

fn parse_opt_u32(raw: Option<&str>, default: u32, ctx: &str) -> PhysicsResult<u32> {
    match raw {
        Some(s) => s
            .trim()
            .parse::<u32>()
            .map_err(|_| PhysicsError::InvalidXml(format!("MJCF {ctx}: invalid u32 '{s}'"))),
        None => Ok(default),
    }
}

fn parse_f64_slice(raw: &str, ctx: &str) -> PhysicsResult<Vec<f64>> {
    let mut out = Vec::new();
    for tok in raw.split_ascii_whitespace() {
        out.push(parse_f64(tok, ctx)?);
    }
    Ok(out)
}

fn parse_f64_array<const N: usize>(raw: &str, ctx: &str) -> PhysicsResult<[f64; N]> {
    let vals = parse_f64_slice(raw, ctx)?;
    if vals.len() != N {
        return Err(PhysicsError::InvalidXml(format!(
            "MJCF {ctx}: expected {N} floats, got {} in '{raw}'",
            vals.len()
        )));
    }
    let mut arr = [0.0_f64; N];
    arr.copy_from_slice(&vals);
    Ok(arr)
}

fn parse_opt_vec3(raw: Option<&str>, default: Vec3, ctx: &str) -> PhysicsResult<Vec3> {
    match raw {
        Some(s) => parse_f64_array::<3>(s, ctx),
        None => Ok(default),
    }
}

fn parse_rgba(raw: &str, ctx: &str) -> PhysicsResult<[f32; 4]> {
    let v = parse_f64_array::<4>(raw, ctx)?;
    Ok([v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32])
}

#[cfg(test)]
mod tests {
    use super::*;

    const CARTPOLE_XML: &str = r#"
<mujoco model="cartpole">
  <compiler angle="radian" coordinate="local" inertiafromgeom="auto"/>
  <option timestep="0.02" gravity="0 0 -9.81" integrator="RK4"/>
  <default>
    <joint damping="0.05" armature="0.01"/>
    <geom contype="1" conaffinity="1" friction="0.8 0.005 0.0001"/>
    <motor ctrlrange="-10 10" ctrllimited="true"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1" rgba="0.8 0.8 0.8 1"/>
    <body name="cart" pos="0 0 0.5">
      <joint name="slider" type="slide" axis="1 0 0" range="-2.4 2.4" limited="true"/>
      <geom name="cart_geom" type="box" size="0.2 0.1 0.1" mass="1.0"/>
      <site name="cart_site" pos="0 0 0"/>
      <body name="pole" pos="0 0 0.1">
        <joint name="hinge" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
        <geom name="pole_geom" type="capsule" fromto="0 0 0 0 0 0.6" size="0.04" mass="0.2"/>
        <site name="tip_site" pos="0 0 0.6"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="slide_motor" joint="slider" gear="1.0"/>
  </actuator>
  <sensor>
    <jointpos name="cart_pos" joint="slider"/>
    <jointvel name="pole_vel" joint="hinge"/>
    <framepos name="pole_frame_pos" objtype="body" objname="pole"/>
    <framequat name="pole_frame_quat" objtype="body" objname="pole"/>
    <touch name="tip_touch" site="tip_site"/>
    <accelerometer name="cart_accel" site="cart_site"/>
    <gyro name="cart_gyro" site="cart_site"/>
  </sensor>
  <tendon>
    <fixed name="coupled">
      <joint joint="slider" coef="1.0"/>
      <joint joint="hinge" coef="0.5"/>
    </fixed>
  </tendon>
</mujoco>
"#;

    const PENDULUM_XML: &str = r#"
<mujoco model="pendulum">
  <compiler angle="degree" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.005" integrator="Euler"/>
  <worldbody>
    <body name="link" pos="0 0 1.0" euler="0 90 0">
      <inertial pos="0 0 -0.5" mass="1.5" diaginertia="0.1 0.1 0.02"/>
      <joint name="pivot" type="hinge" axis="0 1 0" range="-180 180" ref="0"/>
      <geom name="rod" type="cylinder" size="0.03 0.5" pos="0 0 -0.5"/>
    </body>
  </worldbody>
  <actuator>
    <position name="pivot_pos" joint="pivot" kp="20.0" kv="2.0" ctrlrange="-3.14 3.14"/>
  </actuator>
</mujoco>
"#;

    const HALF_CHEETAH_XML: &str = r#"
<mujoco model="half_cheetah">
  <compiler angle="radian" coordinate="local" inertiafromgeom="true"/>
  <option timestep="0.01" gravity="0 0 -9.81" integrator="Euler"/>
  <default>
    <joint damping="0.1" stiffness="0.0"/>
    <geom friction="0.4 0.1 0.1" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
    <default class="leg">
      <geom density="500.0"/>
    </default>
  </default>
  <worldbody>
    <geom name="ground" type="plane" size="40 40 40"/>
    <body name="torso" pos="0 0 0.7">
      <joint name="rootx" type="slide" axis="1 0 0"/>
      <joint name="rootz" type="slide" axis="0 0 1"/>
      <joint name="rooty" type="hinge" axis="0 1 0"/>
      <geom name="torso_geom" type="capsule" fromto="-0.5 0 0 0.5 0 0" size="0.046"/>
      <body name="bthigh" pos="-0.5 0 0" childclass="leg">
        <joint name="bthigh_joint" type="hinge" axis="0 1 0" range="-0.52 1.05"/>
        <geom name="bthigh_geom" type="capsule" fromto="0 0 0 0.16 0 -0.25" size="0.046"/>
      </body>
      <body name="fthigh" pos="0.5 0 0" childclass="leg">
        <joint name="fthigh_joint" type="hinge" axis="0 1 0" range="-1.0 0.7"/>
        <geom name="fthigh_geom" type="capsule" fromto="0 0 0 -0.14 0 -0.24" size="0.046"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="bthigh_act" joint="bthigh_joint" gear="120" ctrlrange="-1 1"/>
    <velocity name="fthigh_act" joint="fthigh_joint" gear="90" kv="5.0" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"#;

    #[test]
    fn test_parse_cartpole_mjcf() {
        let model = parse_mjcf(CARTPOLE_XML).expect("cartpole MJCF should parse");
        assert_eq!(model.name, "cartpole");
        assert_eq!(model.bodies.len(), 3); // world + cart + pole
        assert_eq!(model.joints.len(), 2);
        assert_eq!(model.geoms.len(), 3);
        assert_eq!(model.actuators.len(), 1);
        assert_eq!(model.sites.len(), 2);
        assert_eq!(model.sensors.len(), 7);
        assert_eq!(model.tendons.len(), 1);
        assert_eq!(model.integrator, Integrator::Rk4);
        assert!((model.timestep - 0.02).abs() < 1e-12);
    }

    #[test]
    fn test_parse_pendulum_degrees_and_explicit_inertial() {
        let model = parse_mjcf(PENDULUM_XML).expect("pendulum MJCF should parse");
        assert_eq!(model.bodies.len(), 2);
        assert_eq!(model.joints.len(), 1);
        assert_eq!(model.integrator, Integrator::SemiImplicitEuler);
        let range = model.joints[0].range.expect("hinge should have range");
        assert!((range.0 + PI).abs() < 1e-9);
        assert!((range.1 - PI).abs() < 1e-9);
    }

    #[test]
    fn test_parse_half_cheetah_mjcf_nested_defaults() {
        let model = parse_mjcf(HALF_CHEETAH_XML).expect("half_cheetah MJCF should parse");
        assert_eq!(model.bodies.len(), 4);
        assert_eq!(model.joints.len(), 5);
        assert_eq!(model.actuators.len(), 2);
    }

    #[test]
    fn test_refuse_unknown_top_level_tag() {
        let xml = r#"<mujoco><keyframe/></mujoco>"#;
        let err = parse_mjcf(xml).expect_err("unknown top-level tag must fail");
        assert!(matches!(
            err,
            PhysicsError::UnsupportedXml { format: "MJCF", .. }
        ));
    }

    #[test]
    fn test_refuse_unknown_attribute() {
        let xml = r#"<mujoco model="bad" unknown_attr="1"><worldbody/></mujoco>"#;
        let err = parse_mjcf(xml).expect_err("unknown attribute must fail");
        assert!(matches!(
            err,
            PhysicsError::UnsupportedXml { format: "MJCF", .. }
        ));
    }

    #[test]
    fn test_refuse_global_coordinate_compiler() {
        let xml = r#"<mujoco><compiler coordinate="global"/><worldbody/></mujoco>"#;
        let err = parse_mjcf(xml).expect_err("global coordinate must fail");
        assert!(matches!(
            err,
            PhysicsError::UnsupportedXml { format: "MJCF", .. }
        ));
    }

    #[test]
    fn test_refuse_nan_and_inf() {
        let nan_xml = r#"<mujoco><option timestep="NaN"/><worldbody/></mujoco>"#;
        assert!(matches!(
            parse_mjcf(nan_xml),
            Err(PhysicsError::NonFinite(_))
        ));

        let inf_xml = r#"<mujoco><option gravity="0 0 inf"/><worldbody/></mujoco>"#;
        assert!(matches!(
            parse_mjcf(inf_xml),
            Err(PhysicsError::NonFinite(_))
        ));
    }

    #[test]
    fn test_refuse_unknown_actuator_joint() {
        let xml = r#"
<mujoco>
  <worldbody/>
  <actuator>
    <motor name="m0" joint="nonexistent"/>
  </actuator>
</mujoco>
"#;
        assert!(matches!(parse_mjcf(xml), Err(PhysicsError::UnknownName(_))));
    }
}
