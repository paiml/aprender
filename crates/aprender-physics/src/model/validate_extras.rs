//! Fail-closed validation for geometries, actuators, sites, and tendons.

use crate::error::{check_finite, check_finite_slice, PhysicsError, PhysicsResult};
use crate::spatial::v3_normalize;

use super::defs::{ActuatorDef, GeomDef, SiteDef, TendonDef};
use super::enums::{ActuatorKind, GeomShape};

pub(crate) fn validate_geoms(geoms: &mut [GeomDef], nb: usize) -> PhysicsResult<()> {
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
        if geom.friction.iter().any(|&f| f < 0.0) {
            return Err(PhysicsError::InvalidConfig(format!(
                "geom '{}' friction must be non-negative",
                geom.name
            )));
        }
        if geom
            .rgba
            .iter()
            .any(|&c| !c.is_finite() || !(0.0..=1.0).contains(&c))
        {
            return Err(PhysicsError::InvalidConfig(format!(
                "geom '{}' rgba channels must be finite and in [0, 1]",
                geom.name
            )));
        }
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
        GeomShape::Plane { normal } => *normal = v3_normalize(*normal)?,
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

pub(crate) fn validate_actuators(actuators: &[ActuatorDef], nj: usize) -> PhysicsResult<()> {
    for act in actuators {
        if act.joint_id >= nj {
            return Err(PhysicsError::InvalidConfig(format!(
                "actuator '{}' references invalid joint_id {}",
                act.name, act.joint_id
            )));
        }
        check_finite(act.gear, "actuator.gear")?;
        match act.kind {
            ActuatorKind::Motor => {}
            ActuatorKind::Position { kp } => {
                check_finite(kp, "actuator.kp")?;
            }
            ActuatorKind::Velocity { kv } => {
                check_finite(kv, "actuator.kv")?;
            }
        }
        if let Some((lo, hi)) = act.ctrl_range {
            check_finite(lo, "actuator.ctrl_range.0")?;
            check_finite(hi, "actuator.ctrl_range.1")?;
            if lo > hi {
                return Err(PhysicsError::InvalidConfig(format!(
                    "actuator '{}' ctrl_range min > max",
                    act.name
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_sites(sites: &mut [SiteDef], nb: usize) -> PhysicsResult<()> {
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

pub(crate) fn validate_tendons(tendons: &[TendonDef], nj: usize) -> PhysicsResult<()> {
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
#[path = "validate_extras_tests.rs"]
mod tests;
