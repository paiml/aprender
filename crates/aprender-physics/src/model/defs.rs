//! Rigid-body, joint, geometry, actuator, site, sensor, and tendon definitions.

use crate::spatial::{Quat, SpatialInertia, Vec3};

use super::enums::{ActuatorKind, GeomShape, JointKind, SolImp, SolRef};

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
