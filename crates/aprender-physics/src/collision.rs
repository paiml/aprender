//! Broadphase AABB culling and narrowphase analytic collision detection.

use crate::model::{GeomDef, GeomShape, PhysicsModel, SolImp, SolRef};
use crate::spatial::{
    v3_add, v3_cross, v3_dot, v3_norm, v3_normalize, v3_scale, v3_sub, Vec3, Xform,
};
use crate::state::{Contact, PhysicsState};

/// Axis-aligned bounding box in world coordinates.
#[derive(Debug, Clone, Copy)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    fn overlaps(&self, other: &Self) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
            && self.min[2] <= other.max[2]
            && self.max[2] >= other.min[2]
    }
}

/// Pair metadata for emitting contacts with consistent normal orientation.
struct PairCtx<'a> {
    geom1: usize,
    g1: &'a GeomDef,
    geom2: usize,
    g2: &'a GeomDef,
    flip_normal: bool,
}

impl PairCtx<'_> {
    fn emit(&self, out: &mut Vec<Contact>, pos: Vec3, normal: Vec3, dist: f64) {
        let (friction, solref, solimp) = combine_material(self.g1, self.g2);
        let n = if self.flip_normal {
            v3_scale(normal, -1.0)
        } else {
            normal
        };
        out.push(Contact {
            geom1: self.geom1,
            geom2: self.geom2,
            body1: self.g1.body_id,
            body2: self.g2.body_id,
            pos,
            normal: n,
            dist,
            friction,
            solref,
            solimp,
            force: [0.0; 3],
        });
    }
}

/// Detect all active contacts between colliding geometries in the current state.
pub fn detect_contacts(model: &PhysicsModel, state: &PhysicsState) -> Vec<Contact> {
    let ng = model.geoms.len();
    if ng < 2 {
        return Vec::new();
    }

    let (xforms, aabbs) = build_geom_bounds(model, state);
    let mut contacts = Vec::new();
    for i in 0..ng {
        for j in (i + 1)..ng {
            if can_collide(&model.geoms[i], &model.geoms[j]) && aabbs[i].overlaps(&aabbs[j]) {
                collide_pair(
                    i,
                    &model.geoms[i],
                    &xforms[i],
                    j,
                    &model.geoms[j],
                    &xforms[j],
                    &mut contacts,
                );
            }
        }
    }
    contacts
}

fn build_geom_bounds(model: &PhysicsModel, state: &PhysicsState) -> (Vec<Xform>, Vec<Aabb>) {
    let ng = model.geoms.len();
    let mut xforms = Vec::with_capacity(ng);
    let mut aabbs = Vec::with_capacity(ng);
    for geom in &model.geoms {
        let body_xf = Xform {
            pos: state.xpos[geom.body_id],
            quat: state.xquat[geom.body_id],
        };
        let geom_xf = body_xf.compose(&Xform {
            pos: geom.pos,
            quat: geom.quat,
        });
        aabbs.push(geom_aabb(geom.shape, &geom_xf));
        xforms.push(geom_xf);
    }
    (xforms, aabbs)
}

fn can_collide(g1: &GeomDef, g2: &GeomDef) -> bool {
    if g1.body_id == g2.body_id || (g1.body_id == 0 && g2.body_id == 0) {
        return false;
    }
    (g1.contype & g2.conaffinity) != 0 || (g2.contype & g1.conaffinity) != 0
}

fn geom_aabb(shape: GeomShape, xf: &Xform) -> Aabb {
    match shape {
        GeomShape::Plane { .. } => Aabb {
            min: [f64::NEG_INFINITY; 3],
            max: [f64::INFINITY; 3],
        },
        GeomShape::Sphere { radius } => Aabb {
            min: [xf.pos[0] - radius, xf.pos[1] - radius, xf.pos[2] - radius],
            max: [xf.pos[0] + radius, xf.pos[1] + radius, xf.pos[2] + radius],
        },
        GeomShape::Capsule {
            radius,
            half_length,
        } => {
            let axis = xf.quat.rotate_vec([0.0, 0.0, half_length]);
            let a = v3_sub(xf.pos, axis);
            let b = v3_add(xf.pos, axis);
            Aabb {
                min: [
                    a[0].min(b[0]) - radius,
                    a[1].min(b[1]) - radius,
                    a[2].min(b[2]) - radius,
                ],
                max: [
                    a[0].max(b[0]) + radius,
                    a[1].max(b[1]) + radius,
                    a[2].max(b[2]) + radius,
                ],
            }
        }
        GeomShape::Box { half_extents } => {
            let r = xf.quat.to_mat3();
            let mut ext = [0.0; 3];
            for k in 0..3 {
                ext[k] = r[k][0].abs() * half_extents[0]
                    + r[k][1].abs() * half_extents[1]
                    + r[k][2].abs() * half_extents[2];
            }
            Aabb {
                min: v3_sub(xf.pos, ext),
                max: v3_add(xf.pos, ext),
            }
        }
        GeomShape::Cylinder {
            radius,
            half_length,
        } => {
            let u = xf.quat.rotate_vec([0.0, 0.0, 1.0]);
            let mut ext = [0.0; 3];
            for k in 0..3 {
                let perp = (1.0 - u[k] * u[k]).max(0.0).sqrt();
                ext[k] = u[k].abs() * half_length + radius * perp;
            }
            Aabb {
                min: v3_sub(xf.pos, ext),
                max: v3_add(xf.pos, ext),
            }
        }
    }
}

fn combine_material(g1: &GeomDef, g2: &GeomDef) -> ([f64; 3], SolRef, SolImp) {
    let friction = [
        g1.friction[0].max(g2.friction[0]),
        g1.friction[1].max(g2.friction[1]),
        g1.friction[2].max(g2.friction[2]),
    ];
    let solref = SolRef {
        timeconst: 0.5 * (g1.solref.timeconst + g2.solref.timeconst),
        dampratio: 0.5 * (g1.solref.dampratio + g2.solref.dampratio),
    };
    let solimp = SolImp {
        dmin: 0.5 * (g1.solimp.dmin + g2.solimp.dmin),
        dmax: 0.5 * (g1.solimp.dmax + g2.solimp.dmax),
        width: 0.5 * (g1.solimp.width + g2.solimp.width),
    };
    (friction, solref, solimp)
}

fn collide_pair(
    i1: usize,
    g1: &GeomDef,
    xf1: &Xform,
    i2: usize,
    g2: &GeomDef,
    xf2: &Xform,
    out: &mut Vec<Contact>,
) {
    match (g1.shape, g2.shape) {
        (GeomShape::Plane { normal }, other) => {
            let ctx = PairCtx {
                geom1: i1,
                g1,
                geom2: i2,
                g2,
                flip_normal: false,
            };
            let n_w = xf1.quat.rotate_vec(normal);
            collide_plane_with(&ctx, xf1.pos, n_w, other, xf2, out);
        }
        (other, GeomShape::Plane { normal }) => {
            let ctx = PairCtx {
                geom1: i1,
                g1,
                geom2: i2,
                g2,
                flip_normal: true,
            };
            let n_w = xf2.quat.rotate_vec(normal);
            collide_plane_with(&ctx, xf2.pos, n_w, other, xf1, out);
        }
        (GeomShape::Sphere { radius: r1 }, GeomShape::Sphere { radius: r2 }) => {
            let ctx = PairCtx {
                geom1: i1,
                g1,
                geom2: i2,
                g2,
                flip_normal: false,
            };
            collide_sphere_sphere(&ctx, xf1.pos, r1, xf2.pos, r2, out);
        }
        (
            GeomShape::Sphere { radius: r1 },
            GeomShape::Capsule {
                radius: r2,
                half_length,
            },
        ) => {
            let ctx = PairCtx {
                geom1: i1,
                g1,
                geom2: i2,
                g2,
                flip_normal: false,
            };
            collide_sphere_capsule(&ctx, xf1.pos, r1, xf2, r2, half_length, out);
        }
        (
            GeomShape::Capsule {
                radius: r1,
                half_length,
            },
            GeomShape::Sphere { radius: r2 },
        ) => {
            let ctx = PairCtx {
                geom1: i1,
                g1,
                geom2: i2,
                g2,
                flip_normal: true,
            };
            collide_sphere_capsule(&ctx, xf2.pos, r2, xf1, r1, half_length, out);
        }
        (GeomShape::Sphere { radius }, GeomShape::Box { half_extents }) => {
            let ctx = PairCtx {
                geom1: i1,
                g1,
                geom2: i2,
                g2,
                flip_normal: false,
            };
            collide_sphere_box(&ctx, xf1.pos, radius, xf2, half_extents, out);
        }
        (GeomShape::Box { half_extents }, GeomShape::Sphere { radius }) => {
            let ctx = PairCtx {
                geom1: i1,
                g1,
                geom2: i2,
                g2,
                flip_normal: true,
            };
            collide_sphere_box(&ctx, xf2.pos, radius, xf1, half_extents, out);
        }
        (
            GeomShape::Capsule {
                radius: r1,
                half_length: h1,
            },
            GeomShape::Capsule {
                radius: r2,
                half_length: h2,
            },
        ) => {
            let ctx = PairCtx {
                geom1: i1,
                g1,
                geom2: i2,
                g2,
                flip_normal: false,
            };
            collide_capsule_capsule(&ctx, xf1, r1, h1, xf2, r2, h2, out);
        }
        _ => {}
    }
}

fn collide_plane_with(
    ctx: &PairCtx<'_>,
    plane_pos: Vec3,
    plane_normal: Vec3,
    other: GeomShape,
    other_xf: &Xform,
    out: &mut Vec<Contact>,
) {
    match other {
        GeomShape::Plane { .. } => {}
        GeomShape::Sphere { radius } => {
            emit_plane_point(ctx, other_xf.pos, radius, plane_pos, plane_normal, out);
        }
        GeomShape::Capsule {
            radius,
            half_length,
        } => {
            let axis = other_xf.quat.rotate_vec([0.0, 0.0, half_length]);
            for ep in [v3_sub(other_xf.pos, axis), v3_add(other_xf.pos, axis)] {
                emit_plane_point(ctx, ep, radius, plane_pos, plane_normal, out);
            }
        }
        GeomShape::Box { half_extents } => {
            collide_plane_box(ctx, plane_pos, plane_normal, half_extents, other_xf, out);
        }
        GeomShape::Cylinder {
            radius,
            half_length,
        } => {
            collide_plane_cylinder(
                ctx,
                plane_pos,
                plane_normal,
                radius,
                half_length,
                other_xf,
                out,
            );
        }
    }
}

fn emit_plane_point(
    ctx: &PairCtx<'_>,
    point: Vec3,
    radius: f64,
    plane_pos: Vec3,
    plane_normal: Vec3,
    out: &mut Vec<Contact>,
) {
    let d = v3_dot(v3_sub(point, plane_pos), plane_normal) - radius;
    if d < 0.0 {
        let pos = v3_sub(point, v3_scale(plane_normal, radius + 0.5 * d));
        ctx.emit(out, pos, plane_normal, d);
    }
}

fn collide_plane_box(
    ctx: &PairCtx<'_>,
    plane_pos: Vec3,
    plane_normal: Vec3,
    half_extents: Vec3,
    other_xf: &Xform,
    out: &mut Vec<Contact>,
) {
    let [hx, hy, hz] = half_extents;
    for sx in [-1.0_f64, 1.0_f64] {
        for sy in [-1.0_f64, 1.0_f64] {
            for sz in [-1.0_f64, 1.0_f64] {
                let corner = other_xf.transform_point([sx * hx, sy * hy, sz * hz]);
                emit_plane_point(ctx, corner, 0.0, plane_pos, plane_normal, out);
            }
        }
    }
}

fn collide_plane_cylinder(
    ctx: &PairCtx<'_>,
    plane_pos: Vec3,
    plane_normal: Vec3,
    radius: f64,
    half_length: f64,
    other_xf: &Xform,
    out: &mut Vec<Contact>,
) {
    let u = other_xf.quat.rotate_vec([0.0, 0.0, 1.0]);
    let proj = v3_sub(plane_normal, v3_scale(u, v3_dot(plane_normal, u)));
    let proj_len = v3_norm(proj);
    let caps = [
        v3_sub(other_xf.pos, v3_scale(u, half_length)),
        v3_add(other_xf.pos, v3_scale(u, half_length)),
    ];
    if proj_len > 1e-12 {
        let radial = v3_scale(proj, radius / proj_len);
        for cap in caps {
            emit_plane_point(ctx, v3_sub(cap, radial), 0.0, plane_pos, plane_normal, out);
        }
        return;
    }
    let (t1, t2) = orthonormal_basis(u);
    let rim_dirs = [
        v3_scale(t1, radius),
        v3_scale(t1, -radius),
        v3_scale(t2, radius),
        v3_scale(t2, -radius),
    ];
    for cap in caps {
        if v3_dot(v3_sub(cap, plane_pos), plane_normal) < 0.0 {
            for rd in rim_dirs {
                emit_plane_point(ctx, v3_add(cap, rd), 0.0, plane_pos, plane_normal, out);
            }
        }
    }
}

fn collide_sphere_sphere(
    ctx: &PairCtx<'_>,
    p1: Vec3,
    r1: f64,
    p2: Vec3,
    r2: f64,
    out: &mut Vec<Contact>,
) {
    let delta = v3_sub(p2, p1);
    let len = v3_norm(delta);
    let dist = len - (r1 + r2);
    if dist < 0.0 {
        let normal = if len > 1e-12 {
            v3_scale(delta, 1.0 / len)
        } else {
            [0.0, 0.0, 1.0]
        };
        let pos = v3_add(p1, v3_scale(normal, r1 + 0.5 * dist));
        ctx.emit(out, pos, normal, dist);
    }
}

fn collide_sphere_capsule(
    ctx: &PairCtx<'_>,
    p_sphere: Vec3,
    r_sphere: f64,
    cap_xf: &Xform,
    r_cap: f64,
    half_length: f64,
    out: &mut Vec<Contact>,
) {
    let axis = cap_xf.quat.rotate_vec([0.0, 0.0, half_length]);
    let a = v3_sub(cap_xf.pos, axis);
    let b = v3_add(cap_xf.pos, axis);
    let closest = closest_point_on_segment(p_sphere, a, b);
    collide_sphere_sphere(ctx, p_sphere, r_sphere, closest, r_cap, out);
}

fn collide_sphere_box(
    ctx: &PairCtx<'_>,
    p_sphere: Vec3,
    radius: f64,
    box_xf: &Xform,
    half_extents: Vec3,
    out: &mut Vec<Contact>,
) {
    let local = box_xf
        .quat
        .conjugate()
        .rotate_vec(v3_sub(p_sphere, box_xf.pos));
    let clamped = [
        local[0].clamp(-half_extents[0], half_extents[0]),
        local[1].clamp(-half_extents[1], half_extents[1]),
        local[2].clamp(-half_extents[2], half_extents[2]),
    ];
    let diff = v3_sub(clamped, local);
    let len = v3_norm(diff);
    if len > 1e-12 {
        let dist = len - radius;
        if dist < 0.0 {
            let n_local = v3_scale(diff, 1.0 / len);
            let normal = box_xf.quat.rotate_vec(n_local);
            let pos = v3_add(p_sphere, v3_scale(normal, radius + 0.5 * dist));
            ctx.emit(out, pos, normal, dist);
        }
    } else {
        let mut best_axis = 0usize;
        let mut min_pen = f64::INFINITY;
        for k in 0..3 {
            let pen = half_extents[k] - local[k].abs();
            if pen < min_pen {
                min_pen = pen;
                best_axis = k;
            }
        }
        let mut n_local = [0.0; 3];
        n_local[best_axis] = if local[best_axis] >= 0.0 { -1.0 } else { 1.0 };
        let normal = box_xf.quat.rotate_vec(n_local);
        let dist = -(min_pen + radius);
        ctx.emit(out, p_sphere, normal, dist);
    }
}

fn collide_capsule_capsule(
    ctx: &PairCtx<'_>,
    xf1: &Xform,
    r1: f64,
    h1: f64,
    xf2: &Xform,
    r2: f64,
    h2: f64,
    out: &mut Vec<Contact>,
) {
    let axis1 = xf1.quat.rotate_vec([0.0, 0.0, h1]);
    let axis2 = xf2.quat.rotate_vec([0.0, 0.0, h2]);
    let (q1, q2) = closest_points_segments(
        v3_sub(xf1.pos, axis1),
        v3_add(xf1.pos, axis1),
        v3_sub(xf2.pos, axis2),
        v3_add(xf2.pos, axis2),
    );
    collide_sphere_sphere(ctx, q1, r1, q2, r2, out);
}

fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = v3_sub(b, a);
    let len_sq = v3_dot(ab, ab);
    if len_sq <= 1e-15 {
        return a;
    }
    let t = (v3_dot(v3_sub(p, a), ab) / len_sq).clamp(0.0, 1.0);
    v3_add(a, v3_scale(ab, t))
}

fn closest_points_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = v3_sub(q1, p1);
    let d2 = v3_sub(q2, p2);
    let r = v3_sub(p1, p2);
    let a = v3_dot(d1, d1);
    let e = v3_dot(d2, d2);
    let f = v3_dot(d2, r);
    let eps = 1e-15;

    let (s, t) = if a <= eps && e <= eps {
        (0.0, 0.0)
    } else if a <= eps {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = v3_dot(d1, r);
        if e <= eps {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = v3_dot(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > eps {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    (v3_add(p1, v3_scale(d1, s)), v3_add(p2, v3_scale(d2, t)))
}

/// Construct two unit vectors orthogonal to unit vector `n`.
pub(crate) fn orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    let ref_vec = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1 = v3_normalize(v3_cross(n, ref_vec)).unwrap_or([0.0, 1.0, 0.0]);
    let t2 = v3_cross(n, t1);
    (t1, t2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BodyDef, JointDef, JointKind, PhysicsModelBuilder};
    use crate::spatial::{Quat, SpatialInertia};

    #[test]
    fn sphere_plane_contact_and_bitmask_filter() {
        let mut b = PhysicsModelBuilder::new("sphere_plane");
        b.add_geom(GeomDef {
            name: "floor".to_string(),
            body_id: 0,
            shape: GeomShape::Plane {
                normal: [0.0, 0.0, 1.0],
            },
            pos: [0.0; 3],
            quat: Quat::IDENTITY,
            friction: [0.5, 0.0, 0.0],
            solref: SolRef::default(),
            solimp: SolImp::default(),
            rgba: [0.5, 0.5, 0.5, 1.0],
            contype: 1,
            conaffinity: 1,
        });
        let bid = b.add_body(BodyDef {
            name: "ball".to_string(),
            parent: 0,
            pos: [0.0, 0.0, 0.08],
            quat: Quat::IDENTITY,
            inertia: SpatialInertia::from_sphere(1.0, 0.1).expect("inertia"),
        });
        b.add_joint(JointDef {
            name: "free".to_string(),
            body_id: bid,
            kind: JointKind::Free,
            pos: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            range: None,
            damping: 0.0,
            stiffness: 0.0,
            armature: 0.0,
            ref_pos: 0.0,
        });
        b.add_geom(GeomDef {
            name: "ball_geom".to_string(),
            body_id: bid,
            shape: GeomShape::Sphere { radius: 0.1 },
            pos: [0.0; 3],
            quat: Quat::IDENTITY,
            friction: [0.5, 0.0, 0.0],
            solref: SolRef::default(),
            solimp: SolImp::default(),
            rgba: [1.0, 0.0, 0.0, 1.0],
            contype: 1,
            conaffinity: 1,
        });
        let model = b.build().expect("valid model");
        let state = PhysicsState::new(&model);
        let contacts = detect_contacts(&model, &state);
        assert_eq!(contacts.len(), 1);
        assert!((contacts[0].dist - (-0.02)).abs() < 1e-12);
        assert!((contacts[0].normal[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn capsule_capsule_contact_detected() {
        let mut b = PhysicsModelBuilder::new("caps");
        for (idx, z) in [(0usize, 0.0_f64), (1usize, 0.15_f64)] {
            let bid = b.add_body(BodyDef {
                name: format!("c{idx}"),
                parent: 0,
                pos: [0.0, 0.0, z],
                quat: Quat::IDENTITY,
                inertia: SpatialInertia::from_capsule(1.0, 0.1, 0.2).expect("inertia"),
            });
            b.add_joint(JointDef {
                name: format!("j{idx}"),
                body_id: bid,
                kind: JointKind::Free,
                pos: [0.0; 3],
                axis: [0.0, 0.0, 1.0],
                range: None,
                damping: 0.0,
                stiffness: 0.0,
                armature: 0.0,
                ref_pos: 0.0,
            });
            b.add_geom(GeomDef {
                name: format!("g{idx}"),
                body_id: bid,
                shape: GeomShape::Capsule {
                    radius: 0.1,
                    half_length: 0.2,
                },
                pos: [0.0; 3],
                quat: Quat::from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2)
                    .expect("quat"),
                friction: [0.5, 0.0, 0.0],
                solref: SolRef::default(),
                solimp: SolImp::default(),
                rgba: [1.0; 4],
                contype: 1,
                conaffinity: 1,
            });
        }
        let model = b.build().expect("valid model");
        let state = PhysicsState::new(&model);
        let contacts = detect_contacts(&model, &state);
        assert_eq!(contacts.len(), 1);
        assert!((contacts[0].dist - (-0.05)).abs() < 1e-12);
    }
}
