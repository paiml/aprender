//! Articulated rigid-body model definitions and validated builder.

use crate::error::{check_finite, check_finite_slice, PhysicsError, PhysicsResult};
use crate::spatial::{v3_normalize, Quat, SpatialInertia, Vec3};

/// Kinematic joint type connecting a body to its parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JointKind {
    /// 6-DOF floating base (`nq = 7`: xyz + wxyz quat, `nv = 6`: world lin + body ang).
    Free,
    /// 3-DOF spherical joint (`nq = 4`: wxyz quat, `nv = 3`: body ang).
    Ball,
    /// 1-DOF revolute joint about an axis (`nq = 1`, `nv = 1`).
    Hinge,
    /// 1-DOF prismatic joint along an axis (`nq = 1`, `nv = 1`).
    Slide,
}

impl JointKind {
    /// Number of generalized position coordinates (`qpos`).
    pub const fn nq(&self) -> usize {
        match self {
            Self::Free => 7,
            Self::Ball => 4,
            Self::Hinge | Self::Slide => 1,
        }
    }

    /// Number of generalized velocity coordinates (`qvel` / DOFs).
    pub const fn nv(&self) -> usize {
        match self {
            Self::Free => 6,
            Self::Ball => 3,
            Self::Hinge | Self::Slide => 1,
        }
    }
}

/// Analytic collision and visual geometry primitive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeomShape {
    /// Infinite half-space plane with unit outward normal.
    Plane {
        /// Outward unit normal in geom local frame.
        normal: Vec3,
    },
    /// Sphere of given radius.
    Sphere {
        /// Sphere radius in meters.
        radius: f64,
    },
    /// Z-aligned capsule with hemispherical end caps.
    Capsule {
        /// Hemisphere / cylinder radius in meters.
        radius: f64,
        /// Half-length of the cylindrical segment along local Z.
        half_length: f64,
    },
    /// Axis-aligned box in local frame.
    Box {
        /// Half-extents `(hx, hy, hz)` along local X, Y, Z.
        half_extents: Vec3,
    },
    /// Z-aligned solid cylinder.
    Cylinder {
        /// Cylinder radius in meters.
        radius: f64,
        /// Half-length along local Z.
        half_length: f64,
    },
}

/// Actuator control law applied to a joint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActuatorKind {
    /// Direct torque/force motor: `tau = gear * ctrl`.
    Motor,
    /// Proportional position servo: `tau = gear * kp * (ctrl - q)`.
    Position {
        /// Position gain.
        kp: f64,
    },
    /// Proportional velocity servo: `tau = gear * kv * (ctrl - qvel)`.
    Velocity {
        /// Velocity gain.
        kv: f64,
    },
}

/// Time integration scheme for [`crate::dynamics::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integrator {
    /// Symplectic (semi-implicit) Euler integration.
    SemiImplicitEuler,
    /// Classical 4th-order Runge-Kutta integration with exact quaternion stepping.
    Rk4,
}

/// MuJoCo-style constraint reference acceleration parameters (`timeconst`, `dampratio`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolRef {
    /// Spring-damper time constant in seconds.
    pub timeconst: f64,
    /// Damping ratio (`1.0` = critically damped).
    pub dampratio: f64,
}

impl Default for SolRef {
    fn default() -> Self {
        Self {
            timeconst: 0.02,
            dampratio: 1.0,
        }
    }
}

/// MuJoCo-style constraint impedance profile (`dmin`, `dmax`, `width`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolImp {
    /// Impedance at zero penetration.
    pub dmin: f64,
    /// Impedance at penetration `>= width`.
    pub dmax: f64,
    /// Transition width in meters.
    pub width: f64,
}

impl Default for SolImp {
    fn default() -> Self {
        Self {
            dmin: 0.9,
            dmax: 0.95,
            width: 0.001,
        }
    }
}

/// Definition of a rigid body in the kinematic tree.
#[derive(Debug, Clone, PartialEq)]
pub struct BodyDef {
    /// Human-readable body name.
    pub name: String,
    /// Parent body index (`0` is `"world"`).
    pub parent: usize,
    /// Static translation relative to parent frame.
    pub pos: Vec3,
    /// Static rotation relative to parent frame.
    pub quat: Quat,
    /// Mass, center of mass, and rotational inertia in body frame.
    pub inertia: SpatialInertia,
}

/// Definition of a kinematic joint attached to a body.
#[derive(Debug, Clone, PartialEq)]
pub struct JointDef {
    /// Human-readable joint name.
    pub name: String,
    /// Body index this joint moves (`>= 1`).
    pub body_id: usize,
    /// Joint kinematic type.
    pub kind: JointKind,
    /// Joint anchor point in body frame.
    pub pos: Vec3,
    /// Joint axis in body frame (for `Hinge` and `Slide`).
    pub axis: Vec3,
    /// Optional joint limits `(min, max)` in radians or meters.
    pub range: Option<(f64, f64)>,
    /// Passive viscous damping coefficient.
    pub damping: f64,
    /// Passive spring stiffness coefficient.
    pub stiffness: f64,
    /// Rotor inertia added to mass matrix diagonal.
    pub armature: f64,
    /// Reference coordinate where body XML pose is defined.
    pub ref_pos: f64,
}

/// Definition of a collision/visual geometry attached to a body.
#[derive(Debug, Clone, PartialEq)]
pub struct GeomDef {
    /// Human-readable geometry name.
    pub name: String,
    /// Owning body index (`0` for static world geometry).
    pub body_id: usize,
    /// Geometric shape primitive.
    pub shape: GeomShape,
    /// Position offset in body frame.
    pub pos: Vec3,
    /// Orientation offset in body frame.
    pub quat: Quat,
    /// Friction coefficients `[sliding, torsional, rolling]`.
    pub friction: [f64; 3],
    /// Contact solver reference parameters.
    pub solref: SolRef,
    /// Contact solver impedance parameters.
    pub solimp: SolImp,
    /// Visual RGBA color in `[0, 1]`.
    pub rgba: [f32; 4],
    /// Collision type bitmask.
    pub contype: u32,
    /// Collision affinity bitmask.
    pub conaffinity: u32,
}

/// Definition of an actuator driving a joint.
#[derive(Debug, Clone, PartialEq)]
pub struct ActuatorDef {
    /// Human-readable actuator name.
    pub name: String,
    /// Index of driven joint.
    pub joint_id: usize,
    /// Actuator control law.
    pub kind: ActuatorKind,
    /// Gear transmission ratio.
    pub gear: f64,
    /// Optional control clamping range `(min, max)`.
    pub ctrl_range: Option<(f64, f64)>,
}

/// Named reference frame attached to a body.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteDef {
    /// Human-readable site name.
    pub name: String,
    /// Owning body index.
    pub body_id: usize,
    /// Position offset in body frame.
    pub pos: Vec3,
    /// Orientation offset in body frame.
    pub quat: Quat,
}

/// Named sensor metadata attached to a target entity.
#[derive(Debug, Clone, PartialEq)]
pub struct SensorDef {
    /// Human-readable sensor name.
    pub name: String,
    /// Sensor type tag (e.g., `"jointpos"`, `"accelerometer"`).
    pub kind: String,
    /// Target entity name.
    pub target: String,
}

/// Linear fixed tendon coupling a weighted sum of joint coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct TendonDef {
    /// Human-readable tendon name.
    pub name: String,
    /// Pairs of `(joint_id, coefficient)`.
    pub joint_coefs: Vec<(usize, f64)>,
}

/// Immutable, validated articulated rigid-body physics model.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsModel {
    /// Model name.
    pub name: String,
    /// Simulation timestep in seconds.
    pub timestep: f64,
    /// Gravity acceleration vector in world frame.
    pub gravity: Vec3,
    /// Numerical integration scheme.
    pub integrator: Integrator,
    /// Rigid bodies (`bodies[0]` is `"world"`).
    pub bodies: Vec<BodyDef>,
    /// Kinematic joints.
    pub joints: Vec<JointDef>,
    /// Collision and visual geometries.
    pub geoms: Vec<GeomDef>,
    /// Actuators.
    pub actuators: Vec<ActuatorDef>,
    /// Named sites.
    pub sites: Vec<SiteDef>,
    /// Named sensors.
    pub sensors: Vec<SensorDef>,
    /// Fixed tendons.
    pub tendons: Vec<TendonDef>,
    /// Default generalized positions (`len == nq`).
    pub qpos0: Vec<f64>,
    /// Starting index in `qpos` for each joint.
    pub qpos_adr: Vec<usize>,
    /// Starting index in `qvel` / `qacc` for each joint.
    pub dof_adr: Vec<usize>,
    /// Total number of generalized position coordinates.
    pub nq: usize,
    /// Total number of generalized velocity coordinates (DOFs).
    pub nv: usize,
    /// Total number of actuator control inputs.
    pub nu: usize,
}

impl PhysicsModel {
    /// Look up a body index by name.
    pub fn body_id(&self, name: &str) -> Option<usize> {
        self.bodies.iter().position(|b| b.name == name)
    }

    /// Look up a joint index by name.
    pub fn joint_id(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    /// Look up an actuator index by name.
    pub fn actuator_id(&self, name: &str) -> Option<usize> {
        self.actuators.iter().position(|a| a.name == name)
    }
}

/// Incremental builder for constructing a validated [`PhysicsModel`].
#[derive(Debug, Clone)]
pub struct PhysicsModelBuilder {
    name: String,
    timestep: f64,
    gravity: Vec3,
    integrator: Integrator,
    bodies: Vec<BodyDef>,
    joints: Vec<JointDef>,
    geoms: Vec<GeomDef>,
    actuators: Vec<ActuatorDef>,
    sites: Vec<SiteDef>,
    sensors: Vec<SensorDef>,
    tendons: Vec<TendonDef>,
}

impl PhysicsModelBuilder {
    /// Create a new model builder with body `0` initialized as `"world"`.
    pub fn new(name: impl Into<String>) -> Self {
        let world = BodyDef {
            name: "world".to_string(),
            parent: 0,
            pos: [0.0; 3],
            quat: Quat::IDENTITY,
            inertia: SpatialInertia::ZERO,
        };
        Self {
            name: name.into(),
            timestep: 0.002,
            gravity: [0.0, 0.0, -9.81],
            integrator: Integrator::SemiImplicitEuler,
            bodies: vec![world],
            joints: Vec::new(),
            geoms: Vec::new(),
            actuators: Vec::new(),
            sites: Vec::new(),
            sensors: Vec::new(),
            tendons: Vec::new(),
        }
    }

    /// Set the simulation timestep in seconds.
    pub fn timestep(&mut self, timestep: f64) -> &mut Self {
        self.timestep = timestep;
        self
    }

    /// Set the world-frame gravity vector.
    pub fn gravity(&mut self, gravity: Vec3) -> &mut Self {
        self.gravity = gravity;
        self
    }

    /// Set the time integration scheme.
    pub fn integrator(&mut self, integrator: Integrator) -> &mut Self {
        self.integrator = integrator;
        self
    }

    /// Append a rigid body and return its assigned body index (`>= 1`).
    pub fn add_body(&mut self, body: BodyDef) -> usize {
        let id = self.bodies.len();
        self.bodies.push(body);
        id
    }

    /// Append a joint and return its assigned joint index.
    pub fn add_joint(&mut self, joint: JointDef) -> usize {
        let id = self.joints.len();
        self.joints.push(joint);
        id
    }

    /// Append a geometry and return its assigned geom index.
    pub fn add_geom(&mut self, geom: GeomDef) -> usize {
        let id = self.geoms.len();
        self.geoms.push(geom);
        id
    }

    /// Append an actuator and return its assigned actuator index.
    pub fn add_actuator(&mut self, actuator: ActuatorDef) -> usize {
        let id = self.actuators.len();
        self.actuators.push(actuator);
        id
    }

    /// Append a site and return its assigned site index.
    pub fn add_site(&mut self, site: SiteDef) -> usize {
        let id = self.sites.len();
        self.sites.push(site);
        id
    }

    /// Append a sensor and return its assigned sensor index.
    pub fn add_sensor(&mut self, sensor: SensorDef) -> usize {
        let id = self.sensors.len();
        self.sensors.push(sensor);
        id
    }

    /// Append a tendon and return its assigned tendon index.
    pub fn add_tendon(&mut self, tendon: TendonDef) -> usize {
        let id = self.tendons.len();
        self.tendons.push(tendon);
        id
    }

    /// Validate all definitions and finalize the [`PhysicsModel`].
    pub fn build(mut self) -> PhysicsResult<PhysicsModel> {
        check_finite(self.timestep, "timestep")?;
        if self.timestep <= 0.0 {
            return Err(PhysicsError::InvalidConfig(
                "timestep must be strictly positive".to_string(),
            ));
        }
        check_finite_slice(&self.gravity, "gravity")?;

        let nb = self.bodies.len();
        validate_bodies(&mut self.bodies)?;
        let (qpos_adr, dof_adr, qpos0, nq, nv) =
            validate_and_index_joints(&self.bodies, &mut self.joints)?;
        validate_geoms(&mut self.geoms, nb)?;
        validate_actuators(&self.actuators, self.joints.len())?;
        validate_sites(&mut self.sites, nb)?;
        validate_tendons(&self.tendons, self.joints.len())?;

        let nu = self.actuators.len();
        Ok(PhysicsModel {
            name: self.name,
            timestep: self.timestep,
            gravity: self.gravity,
            integrator: self.integrator,
            bodies: self.bodies,
            joints: self.joints,
            geoms: self.geoms,
            actuators: self.actuators,
            sites: self.sites,
            sensors: self.sensors,
            tendons: self.tendons,
            qpos0,
            qpos_adr,
            dof_adr,
            nq,
            nv,
            nu,
        })
    }
}

fn validate_bodies(bodies: &mut [BodyDef]) -> PhysicsResult<()> {
    for (idx, body) in bodies.iter_mut().enumerate().skip(1) {
        if body.parent >= idx {
            return Err(PhysicsError::InvalidConfig(format!(
                "body '{}' ({idx}) has invalid parent {} (must precede child)",
                body.name, body.parent
            )));
        }
        check_finite_slice(&body.pos, "body.pos")?;
        body.quat = body.quat.normalize()?;
        let _ = SpatialInertia::new(body.inertia.mass, body.inertia.com, body.inertia.inertia)?;
    }
    Ok(())
}

type JointIndexing = (Vec<usize>, Vec<usize>, Vec<f64>, usize, usize);

fn validate_and_index_joints(
    bodies: &[BodyDef],
    joints: &mut [JointDef],
) -> PhysicsResult<JointIndexing> {
    let nb = bodies.len();
    let mut qpos_adr = Vec::with_capacity(joints.len());
    let mut dof_adr = Vec::with_capacity(joints.len());
    let mut qpos0 = Vec::new();
    let (mut nq, mut nv) = (0usize, 0usize);

    for joint in joints {
        validate_joint_def(joint, nb)?;
        qpos_adr.push(nq);
        dof_adr.push(nv);
        match joint.kind {
            JointKind::Free => {
                let b = &bodies[joint.body_id];
                qpos0.extend_from_slice(&[
                    b.pos[0], b.pos[1], b.pos[2], b.quat.w, b.quat.x, b.quat.y, b.quat.z,
                ]);
            }
            JointKind::Ball => qpos0.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]),
            JointKind::Hinge | JointKind::Slide => qpos0.push(joint.ref_pos),
        }
        nq += joint.kind.nq();
        nv += joint.kind.nv();
    }
    Ok((qpos_adr, dof_adr, qpos0, nq, nv))
}

fn validate_joint_def(joint: &mut JointDef, nb: usize) -> PhysicsResult<()> {
    if joint.body_id == 0 || joint.body_id >= nb {
        return Err(PhysicsError::InvalidConfig(format!(
            "joint '{}' references invalid body_id {}",
            joint.name, joint.body_id
        )));
    }
    check_finite_slice(&joint.pos, "joint.pos")?;
    check_finite(joint.damping, "joint.damping")?;
    check_finite(joint.stiffness, "joint.stiffness")?;
    check_finite(joint.armature, "joint.armature")?;
    check_finite(joint.ref_pos, "joint.ref_pos")?;
    if joint.damping < 0.0 || joint.stiffness < 0.0 || joint.armature < 0.0 {
        return Err(PhysicsError::InvalidConfig(format!(
            "joint '{}' damping, stiffness, and armature must be non-negative",
            joint.name
        )));
    }
    if let Some((lo, hi)) = joint.range {
        check_finite(lo, "joint.range.0")?;
        check_finite(hi, "joint.range.1")?;
        if lo > hi {
            return Err(PhysicsError::InvalidConfig(format!(
                "joint '{}' range min ({lo}) > max ({hi})",
                joint.name
            )));
        }
    }
    if matches!(joint.kind, JointKind::Hinge | JointKind::Slide) {
        joint.axis = v3_normalize(joint.axis)?;
    }
    Ok(())
}

fn validate_geoms(geoms: &mut [GeomDef], nb: usize) -> PhysicsResult<()> {
    for geom in geoms {
        if geom.body_id >= nb {
            return Err(PhysicsError::InvalidConfig(format!(
                "geom '{}' references invalid body_id {}",
                geom.name, geom.body_id
            )));
        }
        check_finite_slice(&geom.pos, "geom.pos")?;
        geom.quat = geom.quat.normalize()?;
        check_finite_slice(&geom.friction, "geom.friction")?;
        check_finite(geom.solref.timeconst, "geom.solref.timeconst")?;
        check_finite(geom.solref.dampratio, "geom.solref.dampratio")?;
        check_finite(geom.solimp.dmin, "geom.solimp.dmin")?;
        check_finite(geom.solimp.dmax, "geom.solimp.dmax")?;
        check_finite(geom.solimp.width, "geom.solimp.width")?;
        validate_geom_shape(&geom.name, &mut geom.shape)?;
    }
    Ok(())
}

fn validate_geom_shape(name: &str, shape: &mut GeomShape) -> PhysicsResult<()> {
    match shape {
        GeomShape::Plane { normal } => {
            *normal = v3_normalize(*normal)?;
        }
        GeomShape::Sphere { radius } => {
            check_finite(*radius, "sphere.radius")?;
            if *radius <= 0.0 {
                return Err(PhysicsError::InvalidConfig(format!(
                    "geom '{name}' sphere radius must be positive"
                )));
            }
        }
        GeomShape::Capsule {
            radius,
            half_length,
        } => {
            check_finite(*radius, "capsule.radius")?;
            check_finite(*half_length, "capsule.half_length")?;
            if *radius <= 0.0 || *half_length < 0.0 {
                return Err(PhysicsError::InvalidConfig(format!(
                    "geom '{name}' capsule requires radius > 0 and half_length >= 0"
                )));
            }
        }
        GeomShape::Box { half_extents } => {
            check_finite_slice(half_extents, "box.half_extents")?;
            if half_extents.iter().any(|&e| e <= 0.0) {
                return Err(PhysicsError::InvalidConfig(format!(
                    "geom '{name}' box half_extents must be positive"
                )));
            }
        }
        GeomShape::Cylinder {
            radius,
            half_length,
        } => {
            check_finite(*radius, "cylinder.radius")?;
            check_finite(*half_length, "cylinder.half_length")?;
            if *radius <= 0.0 || *half_length <= 0.0 {
                return Err(PhysicsError::InvalidConfig(format!(
                    "geom '{name}' cylinder requires radius > 0 and half_length > 0"
                )));
            }
        }
    }
    Ok(())
}

fn validate_actuators(actuators: &[ActuatorDef], nj: usize) -> PhysicsResult<()> {
    for actuator in actuators {
        if actuator.joint_id >= nj {
            return Err(PhysicsError::InvalidConfig(format!(
                "actuator '{}' references invalid joint_id {}",
                actuator.name, actuator.joint_id
            )));
        }
        check_finite(actuator.gear, "actuator.gear")?;
        match actuator.kind {
            ActuatorKind::Motor => {}
            ActuatorKind::Position { kp } => {
                check_finite(kp, "actuator.kp")?;
            }
            ActuatorKind::Velocity { kv } => {
                check_finite(kv, "actuator.kv")?;
            }
        }
        if let Some((lo, hi)) = actuator.ctrl_range {
            check_finite(lo, "actuator.ctrl_range.0")?;
            check_finite(hi, "actuator.ctrl_range.1")?;
            if lo > hi {
                return Err(PhysicsError::InvalidConfig(format!(
                    "actuator '{}' ctrl_range min > max",
                    actuator.name
                )));
            }
        }
    }
    Ok(())
}

fn validate_sites(sites: &mut [SiteDef], nb: usize) -> PhysicsResult<()> {
    for site in sites {
        if site.body_id >= nb {
            return Err(PhysicsError::InvalidConfig(format!(
                "site '{}' references invalid body_id {}",
                site.name, site.body_id
            )));
        }
        check_finite_slice(&site.pos, "site.pos")?;
        site.quat = site.quat.normalize()?;
    }
    Ok(())
}

fn validate_tendons(tendons: &[TendonDef], nj: usize) -> PhysicsResult<()> {
    for tendon in tendons {
        for &(jid, coef) in &tendon.joint_coefs {
            if jid >= nj {
                return Err(PhysicsError::InvalidConfig(format!(
                    "tendon '{}' references invalid joint_id {jid}",
                    tendon.name
                )));
            }
            check_finite(coef, "tendon.coef")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_rejects_bad_timestep_and_parent() {
        let mut b = PhysicsModelBuilder::new("bad");
        b.timestep(0.0);
        assert!(matches!(b.build(), Err(PhysicsError::InvalidConfig(_))));

        let mut b2 = PhysicsModelBuilder::new("bad_parent");
        b2.add_body(BodyDef {
            name: "link".to_string(),
            parent: 1,
            pos: [0.0; 3],
            quat: Quat::IDENTITY,
            inertia: SpatialInertia::ZERO,
        });
        assert!(matches!(b2.build(), Err(PhysicsError::InvalidConfig(_))));
    }

    #[test]
    fn joint_kind_dimensions() {
        assert_eq!((JointKind::Free.nq(), JointKind::Free.nv()), (7, 6));
        assert_eq!((JointKind::Ball.nq(), JointKind::Ball.nv()), (4, 3));
        assert_eq!((JointKind::Hinge.nq(), JointKind::Hinge.nv()), (1, 1));
        assert_eq!((JointKind::Slide.nq(), JointKind::Slide.nv()), (1, 1));
    }
}
