//! Featherstone articulated-body dynamics (FK, CRBA, RNE, ABA) and time integration.

use std::ops::Add;

use crate::collision::detect_contacts;
use crate::contact::solve_contacts;
use crate::error::{check_finite_slice, PhysicsError, PhysicsResult};
use crate::model::{ActuatorKind, Integrator, JointKind, PhysicsModel};
use crate::spatial::{v3_add, v3_cross, v3_dot, v3_scale, Quat, SpatialMat, SpatialVec, Xform};
use crate::state::{Contact, PhysicsState};

/// Motion-subspace axis for a single generalized velocity DOF, expressed in its body's frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BodyDofAxis {
    pub dof: usize,
    pub armature: f64,
    pub s: SpatialVec,
}

/// Cached per-body kinematics used by FK, CRBA, RNE, and ABA.
struct KinematicsCache {
    x_rel: Vec<Xform>,
    x_world: Vec<Xform>,
    cvel: Vec<SpatialVec>,
    bias_acc: Vec<SpatialVec>,
    axes: Vec<Vec<BodyDofAxis>>,
}

fn validate_state_dims(model: &PhysicsModel, state: &PhysicsState) -> PhysicsResult<()> {
    if state.qpos.len() != model.nq {
        return Err(PhysicsError::DimensionMismatch(format!(
            "qpos len {} != model.nq {}",
            state.qpos.len(),
            model.nq
        )));
    }
    if state.qvel.len() != model.nv {
        return Err(PhysicsError::DimensionMismatch(format!(
            "qvel len {} != model.nv {}",
            state.qvel.len(),
            model.nv
        )));
    }
    check_finite_slice(&state.qpos, "qpos")?;
    check_finite_slice(&state.qvel, "qvel")?;
    Ok(())
}

fn build_kinematics_cache(
    model: &PhysicsModel,
    state: &PhysicsState,
) -> PhysicsResult<KinematicsCache> {
    validate_state_dims(model, state)?;
    let nb = model.bodies.len();

    let mut body_joints: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (j_idx, joint) in model.joints.iter().enumerate() {
        body_joints[joint.body_id].push(j_idx);
    }

    let mut x_rel = vec![Xform::IDENTITY; nb];
    let mut x_world = vec![Xform::IDENTITY; nb];
    let mut cvel = vec![SpatialVec::ZERO; nb];
    let mut bias_acc = vec![SpatialVec::ZERO; nb];
    let mut axes: Vec<Vec<BodyDofAxis>> = vec![Vec::new(); nb];

    for i in 1..nb {
        let parent = model.bodies[i].parent;
        let jlist = &body_joints[i];
        let (rel, vel, bias, body_axes) =
            if jlist.len() == 1 && model.joints[jlist[0]].kind == JointKind::Free {
                kinematics_free_body(model, state, jlist[0], cvel[parent])?
            } else {
                kinematics_jointed_body(model, state, i, jlist, cvel[parent])?
            };
        x_rel[i] = rel;
        x_world[i] = x_world[parent].compose(&rel);
        cvel[i] = vel;
        bias_acc[i] = bias;
        axes[i] = body_axes;
    }

    Ok(KinematicsCache {
        x_rel,
        x_world,
        cvel,
        bias_acc,
        axes,
    })
}

fn kinematics_free_body(
    model: &PhysicsModel,
    state: &PhysicsState,
    j_idx: usize,
    parent_cvel: SpatialVec,
) -> PhysicsResult<(Xform, SpatialVec, SpatialVec, Vec<BodyDofAxis>)> {
    let joint = &model.joints[j_idx];
    let qadr = model.qpos_adr[j_idx];
    let dof = model.dof_adr[j_idx];

    let pos = [state.qpos[qadr], state.qpos[qadr + 1], state.qpos[qadr + 2]];
    let quat = Quat::new(
        state.qpos[qadr + 3],
        state.qpos[qadr + 4],
        state.qpos[qadr + 5],
        state.qpos[qadr + 6],
    )
    .normalize()?;
    let rel = Xform { pos, quat };
    let q_inv = quat.conjugate();

    let basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut body_axes = Vec::with_capacity(6);
    for (a, &e_a) in basis.iter().enumerate() {
        body_axes.push(BodyDofAxis {
            dof: dof + a,
            armature: joint.armature,
            s: SpatialVec {
                ang: [0.0; 3],
                lin: q_inv.rotate_vec(e_a),
            },
        });
    }
    for (a, &e_a) in basis.iter().enumerate() {
        body_axes.push(BodyDofAxis {
            dof: dof + 3 + a,
            armature: joint.armature,
            s: SpatialVec {
                ang: e_a,
                lin: [0.0; 3],
            },
        });
    }

    let v_world = [state.qvel[dof], state.qvel[dof + 1], state.qvel[dof + 2]];
    let omega_body = [
        state.qvel[dof + 3],
        state.qvel[dof + 4],
        state.qvel[dof + 5],
    ];
    let v_j = SpatialVec {
        ang: omega_body,
        lin: q_inv.rotate_vec(v_world),
    };
    let v_parent_in_i = rel.inv_transform_motion(parent_cvel);
    let s_dot_qvel = SpatialVec {
        ang: [0.0; 3],
        lin: v3_scale(v3_cross(omega_body, v_j.lin), -1.0),
    };
    Ok((
        rel,
        v_parent_in_i.add(v_j),
        v_parent_in_i.cross_motion(v_j).add(s_dot_qvel),
        body_axes,
    ))
}

fn kinematics_jointed_body(
    model: &PhysicsModel,
    state: &PhysicsState,
    body_id: usize,
    jlist: &[usize],
    parent_cvel: SpatialVec,
) -> PhysicsResult<(Xform, SpatialVec, SpatialVec, Vec<BodyDofAxis>)> {
    let body = &model.bodies[body_id];
    let mut x_acc = Xform {
        pos: body.pos,
        quat: body.quat,
    };
    let mut v_acc = x_acc.inv_transform_motion(parent_cvel);
    let mut c_acc = SpatialVec::ZERO;
    let mut body_axes: Vec<BodyDofAxis> = Vec::new();

    for &j_idx in jlist {
        let (x_j, local_axes) = eval_joint_local(model, state, body, j_idx)?;
        x_acc = x_acc.compose(&x_j);
        for prev in &mut body_axes {
            prev.s = x_j.inv_transform_motion(prev.s);
        }
        let v_pre = x_j.inv_transform_motion(v_acc);
        let c_pre = x_j.inv_transform_motion(c_acc);
        let mut v_j = SpatialVec::ZERO;
        for ax in &local_axes {
            v_j = v_j.add(ax.s.scale(state.qvel[ax.dof]));
        }
        v_acc = v_pre.add(v_j);
        c_acc = c_pre.add(v_pre.cross_motion(v_j));
        body_axes.extend(local_axes);
    }

    Ok((x_acc, v_acc, c_acc, body_axes))
}

fn eval_joint_local(
    model: &PhysicsModel,
    state: &PhysicsState,
    body: &crate::model::BodyDef,
    j_idx: usize,
) -> PhysicsResult<(Xform, Vec<BodyDofAxis>)> {
    let joint = &model.joints[j_idx];
    let qadr = model.qpos_adr[j_idx];
    let dof = model.dof_adr[j_idx];
    match joint.kind {
        JointKind::Hinge => {
            let dq = state.qpos[qadr] - joint.ref_pos;
            let qj = Quat::from_axis_angle(joint.axis, dq)?;
            let xj = Xform {
                pos: joint.pos,
                quat: qj,
            }
            .compose(&Xform {
                pos: v3_scale(joint.pos, -1.0),
                quat: Quat::IDENTITY,
            });
            let s = SpatialVec {
                ang: joint.axis,
                lin: v3_cross(joint.pos, joint.axis),
            };
            Ok((
                xj,
                vec![BodyDofAxis {
                    dof,
                    armature: joint.armature,
                    s,
                }],
            ))
        }
        JointKind::Slide => {
            let dq = state.qpos[qadr] - joint.ref_pos;
            let xj = Xform {
                pos: v3_scale(joint.axis, dq),
                quat: Quat::IDENTITY,
            };
            let s = SpatialVec {
                ang: [0.0; 3],
                lin: joint.axis,
            };
            Ok((
                xj,
                vec![BodyDofAxis {
                    dof,
                    armature: joint.armature,
                    s,
                }],
            ))
        }
        JointKind::Ball => {
            let qj = Quat::new(
                state.qpos[qadr],
                state.qpos[qadr + 1],
                state.qpos[qadr + 2],
                state.qpos[qadr + 3],
            )
            .normalize()?;
            let xj = Xform {
                pos: joint.pos,
                quat: qj,
            }
            .compose(&Xform {
                pos: v3_scale(joint.pos, -1.0),
                quat: Quat::IDENTITY,
            });
            let basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let la = basis
                .iter()
                .enumerate()
                .map(|(a, &e_a)| BodyDofAxis {
                    dof: dof + a,
                    armature: joint.armature,
                    s: SpatialVec {
                        ang: e_a,
                        lin: v3_cross(joint.pos, e_a),
                    },
                })
                .collect();
            Ok((xj, la))
        }
        JointKind::Free => Err(PhysicsError::InvalidConfig(format!(
            "free joint '{}' cannot be combined with other joints on body '{}'",
            joint.name, body.name
        ))),
    }
}

/// Expose per-body motion-subspace axes for contact Jacobian assembly.
pub(crate) fn compute_body_dof_axes(
    model: &PhysicsModel,
    state: &PhysicsState,
) -> PhysicsResult<Vec<Vec<BodyDofAxis>>> {
    let cache = build_kinematics_cache(model, state)?;
    Ok(cache.axes)
}

/// Compute world-frame body poses (`xpos`, `xquat`) and local spatial velocities (`cvel`).
pub fn forward_kinematics(model: &PhysicsModel, state: &mut PhysicsState) -> PhysicsResult<()> {
    let cache = build_kinematics_cache(model, state)?;
    let nb = model.bodies.len();
    state.xpos.resize(nb, [0.0; 3]);
    state.xquat.resize(nb, Quat::IDENTITY);
    state.cvel.resize(nb, SpatialVec::ZERO);
    for i in 0..nb {
        state.xpos[i] = cache.x_world[i].pos;
        state.xquat[i] = cache.x_world[i].quat;
        state.cvel[i] = cache.cvel[i];
    }
    Ok(())
}

/// Composite Rigid Body Algorithm (CRBA): computes the `nv x nv` SPD joint-space mass matrix `M(q)`.
pub fn crba(model: &PhysicsModel, state: &PhysicsState) -> PhysicsResult<Vec<Vec<f64>>> {
    let cache = build_kinematics_cache(model, state)?;
    let nb = model.bodies.len();
    let nv = model.nv;
    let mut mass = vec![vec![0.0; nv]; nv];
    if nv == 0 {
        return Ok(mass);
    }

    let mut ic: Vec<SpatialMat> = model
        .bodies
        .iter()
        .map(|b| b.inertia.to_spatial_mat())
        .collect();

    for i in (1..nb).rev() {
        let p = model.bodies[i].parent;
        if p > 0 {
            let transformed = SpatialMat::transform_inertia(&cache.x_rel[i], &ic[i]);
            ic[p] = ic[p].add(&transformed);
        }

        for ax_c in &cache.axes[i] {
            let mut f = ic[i].mul_vec(ax_c.s);
            for ax_d in &cache.axes[i] {
                mass[ax_d.dof][ax_c.dof] = ax_d.s.dot(f);
            }
            let mut cur = i;
            while model.bodies[cur].parent > 0 {
                let par = model.bodies[cur].parent;
                f = cache.x_rel[cur].transform_force(f);
                for ax_d in &cache.axes[par] {
                    let val = ax_d.s.dot(f);
                    mass[ax_d.dof][ax_c.dof] = val;
                    mass[ax_c.dof][ax_d.dof] = val;
                }
                cur = par;
            }
        }
    }

    for (j_idx, joint) in model.joints.iter().enumerate() {
        let dof = model.dof_adr[j_idx];
        for k in 0..joint.kind.nv() {
            mass[dof + k][dof + k] += joint.armature;
        }
    }

    Ok(mass)
}

/// Compute the lower-triangular Cholesky factor `L` of an SPD matrix `A = L L^T`.
pub fn cholesky_factor(a: &[Vec<f64>]) -> PhysicsResult<Vec<Vec<f64>>> {
    let n = a.len();
    for (i, row) in a.iter().enumerate() {
        if row.len() != n {
            return Err(PhysicsError::DimensionMismatch(format!(
                "cholesky_factor expects square matrix, row {i} has len {} != {n}",
                row.len()
            )));
        }
        check_finite_slice(row, "matrix")?;
    }

    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            l[i][j] = if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(PhysicsError::SingularMatrix(format!(
                        "non-positive Cholesky pivot at index {i}: {sum}"
                    )));
                }
                sum.sqrt()
            } else {
                sum / l[j][j]
            };
        }
    }
    Ok(l)
}

/// Solve `L L^T x = b` given lower-triangular Cholesky factor `L`.
pub fn cholesky_solve(l: &[Vec<f64>], b: &[f64]) -> PhysicsResult<Vec<f64>> {
    let n = l.len();
    if b.len() != n {
        return Err(PhysicsError::DimensionMismatch(format!(
            "cholesky_solve rhs len {} != factor dim {n}",
            b.len()
        )));
    }
    check_finite_slice(b, "rhs")?;

    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        let diag = l[i][i];
        if !diag.is_finite() || diag.abs() <= 1e-15 {
            return Err(PhysicsError::SingularMatrix(format!(
                "zero Cholesky diagonal at index {i}"
            )));
        }
        y[i] = sum / diag;
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k][i] * x[k];
        }
        x[i] = sum / l[i][i];
    }
    Ok(x)
}

/// Recursive Newton-Euler Algorithm (RNE): computes inverse dynamics `tau = M(q) qacc + C(q, qvel) + g(q)`.
///
/// Passing `qacc = &[0.0; model.nv]` returns the bias forces `C(q, qvel) + g(q)`.
pub fn rne(model: &PhysicsModel, state: &PhysicsState, qacc: &[f64]) -> PhysicsResult<Vec<f64>> {
    if qacc.len() != model.nv {
        return Err(PhysicsError::DimensionMismatch(format!(
            "qacc len {} != model.nv {}",
            qacc.len(),
            model.nv
        )));
    }
    check_finite_slice(qacc, "qacc")?;
    let cache = build_kinematics_cache(model, state)?;
    let nb = model.bodies.len();
    let nv = model.nv;

    let mut acc = vec![SpatialVec::ZERO; nb];
    acc[0] = SpatialVec {
        ang: [0.0; 3],
        lin: v3_scale(model.gravity, -1.0),
    };
    let mut forces = vec![SpatialVec::ZERO; nb];

    for i in 1..nb {
        let p = model.bodies[i].parent;
        let mut a_i = cache.x_rel[i]
            .inv_transform_motion(acc[p])
            .add(cache.bias_acc[i]);
        for ax in &cache.axes[i] {
            a_i = a_i.add(ax.s.scale(qacc[ax.dof]));
        }
        acc[i] = a_i;

        let i_mat = model.bodies[i].inertia.to_spatial_mat();
        let v_i = cache.cvel[i];
        forces[i] = i_mat.mul_vec(a_i).add(v_i.cross_force(i_mat.mul_vec(v_i)));
    }

    let mut tau = vec![0.0; nv];
    for i in (1..nb).rev() {
        for ax in &cache.axes[i] {
            tau[ax.dof] = ax.s.dot(forces[i]) + ax.armature * qacc[ax.dof];
        }
        let p = model.bodies[i].parent;
        if p > 0 {
            forces[p] = forces[p].add(cache.x_rel[i].transform_force(forces[i]));
        }
    }

    Ok(tau)
}

/// Articulated Body Algorithm (ABA): `O(n)` unconstrained forward dynamics `qacc = M^{-1}(tau - C - g)`.
pub fn aba(model: &PhysicsModel, state: &PhysicsState, tau: &[f64]) -> PhysicsResult<Vec<f64>> {
    if tau.len() != model.nv {
        return Err(PhysicsError::DimensionMismatch(format!(
            "tau len {} != model.nv {}",
            tau.len(),
            model.nv
        )));
    }
    check_finite_slice(tau, "tau")?;
    let cache = build_kinematics_cache(model, state)?;
    if model.nv == 0 {
        return Ok(Vec::new());
    }

    let backward = aba_backward_pass(model, &cache, tau)?;
    aba_forward_pass(model, &cache, &backward)
}

struct AbaBackward {
    u_cols: Vec<Vec<SpatialVec>>,
    l_d: Vec<Vec<Vec<f64>>>,
    u_vec: Vec<Vec<f64>>,
}

fn aba_backward_pass(
    model: &PhysicsModel,
    cache: &KinematicsCache,
    tau: &[f64],
) -> PhysicsResult<AbaBackward> {
    let nb = model.bodies.len();
    let mut ia: Vec<SpatialMat> = model
        .bodies
        .iter()
        .map(|b| b.inertia.to_spatial_mat())
        .collect();
    let mut pa: Vec<SpatialVec> = vec![SpatialVec::ZERO; nb];
    for i in 1..nb {
        let v_i = cache.cvel[i];
        pa[i] = v_i.cross_force(ia[i].mul_vec(v_i));
    }

    let mut u_cols_all = vec![Vec::new(); nb];
    let mut l_d_all = vec![Vec::new(); nb];
    let mut u_vec_all = vec![Vec::new(); nb];

    for i in (1..nb).rev() {
        let p = model.bodies[i].parent;
        let axes_i = &cache.axes[i];
        if axes_i.is_empty() {
            if p > 0 {
                let ia_p = SpatialMat::transform_inertia(&cache.x_rel[i], &ia[i]);
                let pa_p =
                    cache.x_rel[i].transform_force(pa[i].add(ia[i].mul_vec(cache.bias_acc[i])));
                ia[p] = ia[p].add(&ia_p);
                pa[p] = pa[p].add(pa_p);
            }
            continue;
        }

        let (u_cols, l_d, u_vec) = factor_body_joint_inertia(axes_i, &ia[i], pa[i], tau)?;
        if p > 0 {
            let (ia_eff, pa_eff) = project_articulated_to_parent(
                &ia[i],
                pa[i],
                cache.bias_acc[i],
                &u_cols,
                &l_d,
                &u_vec,
            )?;
            ia[p] = ia[p].add(&SpatialMat::transform_inertia(&cache.x_rel[i], &ia_eff));
            pa[p] = pa[p].add(cache.x_rel[i].transform_force(pa_eff));
        }
        u_cols_all[i] = u_cols;
        l_d_all[i] = l_d;
        u_vec_all[i] = u_vec;
    }

    Ok(AbaBackward {
        u_cols: u_cols_all,
        l_d: l_d_all,
        u_vec: u_vec_all,
    })
}

fn factor_body_joint_inertia(
    axes: &[BodyDofAxis],
    ia: &SpatialMat,
    pa: SpatialVec,
    tau: &[f64],
) -> PhysicsResult<(Vec<SpatialVec>, Vec<Vec<f64>>, Vec<f64>)> {
    let m = axes.len();
    let u_cols: Vec<SpatialVec> = axes.iter().map(|ax| ia.mul_vec(ax.s)).collect();
    let mut d_mat = vec![vec![0.0; m]; m];
    for a in 0..m {
        for b in 0..m {
            d_mat[a][b] = axes[a].s.dot(u_cols[b]);
        }
        d_mat[a][a] += axes[a].armature;
    }
    let l_d = cholesky_factor(&d_mat)?;
    let u_vec: Vec<f64> = axes.iter().map(|ax| tau[ax.dof] - ax.s.dot(pa)).collect();
    Ok((u_cols, l_d, u_vec))
}

fn project_articulated_to_parent(
    ia: &SpatialMat,
    pa: SpatialVec,
    bias_acc: SpatialVec,
    u_cols: &[SpatialVec],
    l_d: &[Vec<f64>],
    u_vec: &[f64],
) -> PhysicsResult<(SpatialMat, SpatialVec)> {
    let m = u_cols.len();
    let u_arrs: Vec<[f64; 6]> = u_cols.iter().map(|u| u.to_array()).collect();
    let mut u_dinv_ut = SpatialMat::ZERO;
    for col in 0..6 {
        let rhs: Vec<f64> = (0..m).map(|a| u_arrs[a][col]).collect();
        let w = cholesky_solve(l_d, &rhs)?;
        for row in 0..6 {
            u_dinv_ut.data[row][col] = (0..m).map(|a| u_arrs[a][row] * w[a]).sum();
        }
    }
    let ia_eff = ia.sub(&u_dinv_ut);
    let d_inv_u = cholesky_solve(l_d, u_vec)?;
    let u_dinv_u = (0..m).fold(SpatialVec::ZERO, |acc, a| {
        acc.add(u_cols[a].scale(d_inv_u[a]))
    });
    let pa_eff = pa.add(ia_eff.mul_vec(bias_acc)).add(u_dinv_u);
    Ok((ia_eff, pa_eff))
}

fn aba_forward_pass(
    model: &PhysicsModel,
    cache: &KinematicsCache,
    backward: &AbaBackward,
) -> PhysicsResult<Vec<f64>> {
    let nb = model.bodies.len();
    let mut acc = vec![SpatialVec::ZERO; nb];
    acc[0] = SpatialVec {
        ang: [0.0; 3],
        lin: v3_scale(model.gravity, -1.0),
    };
    let mut qacc = vec![0.0; model.nv];

    for i in 1..nb {
        let p = model.bodies[i].parent;
        let a_prime = cache.x_rel[i]
            .inv_transform_motion(acc[p])
            .add(cache.bias_acc[i]);
        let m = cache.axes[i].len();
        if m == 0 {
            acc[i] = a_prime;
            continue;
        }
        let rhs: Vec<f64> = (0..m)
            .map(|a| backward.u_vec[i][a] - backward.u_cols[i][a].dot(a_prime))
            .collect();
        let qacc_i = cholesky_solve(&backward.l_d[i], &rhs)?;
        let mut a_i = a_prime;
        for a in 0..m {
            qacc[cache.axes[i][a].dof] = qacc_i[a];
            a_i = a_i.add(cache.axes[i][a].s.scale(qacc_i[a]));
        }
        acc[i] = a_i;
    }
    Ok(qacc)
}

/// Compute generalized forces from passive joint springs/damping/limits, actuators, and `qfrc_applied`.
pub fn compute_actuator_forces(
    model: &PhysicsModel,
    state: &PhysicsState,
) -> PhysicsResult<Vec<f64>> {
    if state.ctrl.len() != model.nu {
        return Err(PhysicsError::DimensionMismatch(format!(
            "ctrl len {} != model.nu {}",
            state.ctrl.len(),
            model.nu
        )));
    }
    if state.qfrc_applied.len() != model.nv {
        return Err(PhysicsError::DimensionMismatch(format!(
            "qfrc_applied len {} != model.nv {}",
            state.qfrc_applied.len(),
            model.nv
        )));
    }
    check_finite_slice(&state.ctrl, "ctrl")?;
    check_finite_slice(&state.qfrc_applied, "qfrc_applied")?;

    let mut tau = state.qfrc_applied.clone();
    apply_passive_joint_forces(model, state, &mut tau);
    apply_actuator_torques(model, state, &mut tau);
    Ok(tau)
}

fn apply_passive_joint_forces(model: &PhysicsModel, state: &PhysicsState, tau: &mut [f64]) {
    for (j_idx, joint) in model.joints.iter().enumerate() {
        let dof = model.dof_adr[j_idx];
        let qadr = model.qpos_adr[j_idx];
        if joint.damping > 0.0 {
            for k in 0..joint.kind.nv() {
                tau[dof + k] -= joint.damping * state.qvel[dof + k];
            }
        }
        if !matches!(joint.kind, JointKind::Hinge | JointKind::Slide) {
            continue;
        }
        let (q, v) = (state.qpos[qadr], state.qvel[dof]);
        if joint.stiffness > 0.0 {
            tau[dof] -= joint.stiffness * (q - joint.ref_pos);
        }
        if let Some((lo, hi)) = joint.range {
            if q < lo {
                tau[dof] += 1000.0 * (lo - q) - 20.0 * v.min(0.0);
            } else if q > hi {
                tau[dof] -= 1000.0 * (q - hi) + 20.0 * v.max(0.0);
            }
        }
    }
}

fn apply_actuator_torques(model: &PhysicsModel, state: &PhysicsState, tau: &mut [f64]) {
    for (a_idx, act) in model.actuators.iter().enumerate() {
        let u = match act.ctrl_range {
            Some((lo, hi)) => state.ctrl[a_idx].clamp(lo, hi),
            None => state.ctrl[a_idx],
        };
        let dof = model.dof_adr[act.joint_id];
        let qadr = model.qpos_adr[act.joint_id];
        let force = match act.kind {
            ActuatorKind::Motor => act.gear * u,
            ActuatorKind::Position { kp } => act.gear * kp * (u - state.qpos[qadr]),
            ActuatorKind::Velocity { kv } => act.gear * kv * (u - state.qvel[dof]),
        };
        tau[dof] += force;
    }
}

/// Compute `(kinetic_energy, potential_energy)` for the current state (assuming FK is up to date).
pub(crate) fn compute_energies(model: &PhysicsModel, state: &PhysicsState) -> (f64, f64) {
    let mut ke = 0.0;
    let mut pe = 0.0;

    for i in 1..model.bodies.len() {
        let body = &model.bodies[i];
        let i_mat = body.inertia.to_spatial_mat();
        let v_i = state.cvel[i];
        ke += 0.5 * v_i.dot(i_mat.mul_vec(v_i));

        let com_world = v3_add(state.xpos[i], state.xquat[i].rotate_vec(body.inertia.com));
        pe -= body.inertia.mass * v3_dot(model.gravity, com_world);
    }

    for (j_idx, joint) in model.joints.iter().enumerate() {
        let dof = model.dof_adr[j_idx];
        if joint.armature > 0.0 {
            for k in 0..joint.kind.nv() {
                let v = state.qvel[dof + k];
                ke += 0.5 * joint.armature * v * v;
            }
        }
        if joint.stiffness > 0.0 && matches!(joint.kind, JointKind::Hinge | JointKind::Slide) {
            let dq = state.qpos[model.qpos_adr[j_idx]] - joint.ref_pos;
            pe += 0.5 * joint.stiffness * dq * dq;
        }
    }

    (ke, pe)
}

/// Total mechanical energy (kinetic + gravitational potential + joint spring potential).
pub fn total_energy(model: &PhysicsModel, state: &PhysicsState) -> f64 {
    let (ke, pe) = compute_energies(model, state);
    ke + pe
}

fn evaluate_dynamics(
    model: &PhysicsModel,
    state: &mut PhysicsState,
) -> PhysicsResult<(Vec<f64>, Vec<Contact>)> {
    forward_kinematics(model, state)?;
    let tau = compute_actuator_forces(model, state)?;
    let mut contacts = detect_contacts(model, state);
    let qacc = if contacts.is_empty() {
        aba(model, state, &tau)?
    } else {
        let m_mat = crba(model, state)?;
        let l_mat = cholesky_factor(&m_mat)?;
        let zeros = vec![0.0; model.nv];
        let bias = rne(model, state, &zeros)?;
        let rhs_free: Vec<f64> = (0..model.nv).map(|k| tau[k] - bias[k]).collect();
        let qacc_free = cholesky_solve(&l_mat, &rhs_free)?;
        let qfrc_con = solve_contacts(model, state, &mut contacts, &l_mat, &qacc_free)?;
        let rhs_total: Vec<f64> = (0..model.nv).map(|k| rhs_free[k] + qfrc_con[k]).collect();
        cholesky_solve(&l_mat, &rhs_total)?
    };
    Ok((qacc, contacts))
}

fn integrate_qpos(
    model: &PhysicsModel,
    qpos: &[f64],
    qvel: &[f64],
    dt: f64,
) -> PhysicsResult<Vec<f64>> {
    let mut out = qpos.to_vec();
    for (j_idx, joint) in model.joints.iter().enumerate() {
        let qadr = model.qpos_adr[j_idx];
        let dof = model.dof_adr[j_idx];
        match joint.kind {
            JointKind::Free => {
                out[qadr] = qpos[qadr] + dt * qvel[dof];
                out[qadr + 1] = qpos[qadr + 1] + dt * qvel[dof + 1];
                out[qadr + 2] = qpos[qadr + 2] + dt * qvel[dof + 2];
                let q = Quat::new(
                    qpos[qadr + 3],
                    qpos[qadr + 4],
                    qpos[qadr + 5],
                    qpos[qadr + 6],
                );
                let q_next =
                    q.integrate_omega([qvel[dof + 3], qvel[dof + 4], qvel[dof + 5]], dt)?;
                out[qadr + 3] = q_next.w;
                out[qadr + 4] = q_next.x;
                out[qadr + 5] = q_next.y;
                out[qadr + 6] = q_next.z;
            }
            JointKind::Ball => {
                let q = Quat::new(qpos[qadr], qpos[qadr + 1], qpos[qadr + 2], qpos[qadr + 3]);
                let q_next = q.integrate_omega([qvel[dof], qvel[dof + 1], qvel[dof + 2]], dt)?;
                out[qadr] = q_next.w;
                out[qadr + 1] = q_next.x;
                out[qadr + 2] = q_next.y;
                out[qadr + 3] = q_next.z;
            }
            JointKind::Hinge | JointKind::Slide => {
                out[qadr] = qpos[qadr] + dt * qvel[dof];
            }
        }
    }
    Ok(out)
}

/// Advance the simulation state by one `model.timestep`.
pub fn step(model: &PhysicsModel, state: &mut PhysicsState) -> PhysicsResult<()> {
    validate_state_dims(model, state)?;
    check_finite_slice(&state.ctrl, "ctrl")?;
    check_finite_slice(&state.qfrc_applied, "qfrc_applied")?;

    let dt = model.timestep;
    match model.integrator {
        Integrator::SemiImplicitEuler => {
            let (qacc, contacts) = evaluate_dynamics(model, state)?;
            for k in 0..model.nv {
                state.qvel[k] += dt * qacc[k];
            }
            state.qpos = integrate_qpos(model, &state.qpos, &state.qvel, dt)?;
            state.qacc = qacc;
            state.contacts = contacts;
        }
        Integrator::Rk4 => {
            let q0 = state.qpos.clone();
            let v0 = state.qvel.clone();

            // Stage 1
            let (a1, contacts1) = evaluate_dynamics(model, state)?;
            let v1 = v0.clone();

            // Stage 2
            let v2: Vec<f64> = (0..model.nv).map(|k| v0[k] + 0.5 * dt * a1[k]).collect();
            state.qpos = integrate_qpos(model, &q0, &v1, 0.5 * dt)?;
            state.qvel = v2.clone();
            let (a2, _) = evaluate_dynamics(model, state)?;

            // Stage 3
            let v3: Vec<f64> = (0..model.nv).map(|k| v0[k] + 0.5 * dt * a2[k]).collect();
            state.qpos = integrate_qpos(model, &q0, &v2, 0.5 * dt)?;
            state.qvel = v3.clone();
            let (a3, _) = evaluate_dynamics(model, state)?;

            // Stage 4
            let v4: Vec<f64> = (0..model.nv).map(|k| v0[k] + dt * a3[k]).collect();
            state.qpos = integrate_qpos(model, &q0, &v3, dt)?;
            state.qvel = v4.clone();
            let (a4, _) = evaluate_dynamics(model, state)?;

            let mut v_bar = vec![0.0; model.nv];
            let mut a_bar = vec![0.0; model.nv];
            let mut v_next = vec![0.0; model.nv];
            for k in 0..model.nv {
                v_bar[k] = (v1[k] + 2.0 * v2[k] + 2.0 * v3[k] + v4[k]) / 6.0;
                a_bar[k] = (a1[k] + 2.0 * a2[k] + 2.0 * a3[k] + a4[k]) / 6.0;
                v_next[k] = v0[k] + dt * a_bar[k];
            }

            state.qpos = integrate_qpos(model, &q0, &v_bar, dt)?;
            state.qvel = v_next;
            state.qacc = a_bar;
            state.contacts = contacts1;
        }
    }

    state.time += dt;
    forward_kinematics(model, state)?;
    let (ke, pe) = compute_energies(model, state);
    state.kinetic_energy = ke;
    state.potential_energy = pe;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        BodyDef, GeomDef, GeomShape, JointDef, PhysicsModelBuilder, SolImp, SolRef,
    };
    use crate::spatial::Vec3;
    use crate::spatial::{m3_mul_vec, v3_norm, SpatialInertia};

    fn build_single_pendulum(integrator: Integrator, dt: f64) -> PhysicsModel {
        let mut b = PhysicsModelBuilder::new("pendulum");
        b.timestep(dt);
        b.gravity([0.0, 0.0, -9.81]);
        b.integrator(integrator);

        let inertia = SpatialInertia::new(
            1.0,
            [0.0, 0.0, -1.0],
            [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]],
        )
        .expect("inertia");
        let link = b.add_body(BodyDef {
            name: "link1".to_string(),
            parent: 0,
            pos: [0.0, 0.0, 0.0],
            quat: Quat::IDENTITY,
            inertia,
        });
        b.add_joint(JointDef {
            name: "hinge1".to_string(),
            body_id: link,
            kind: JointKind::Hinge,
            pos: [0.0; 3],
            axis: [0.0, 1.0, 0.0],
            range: None,
            damping: 0.0,
            stiffness: 0.0,
            armature: 0.0,
            ref_pos: 0.0,
        });
        b.build().expect("pendulum model")
    }

    fn build_double_pendulum(integrator: Integrator, dt: f64) -> PhysicsModel {
        let mut b = PhysicsModelBuilder::new("double_pendulum");
        b.timestep(dt);
        b.gravity([0.0, 0.0, -9.81]);
        b.integrator(integrator);

        let i1 = SpatialInertia::new(
            1.2,
            [0.0, 0.0, -0.5],
            [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.01]],
        )
        .expect("i1");
        let link1 = b.add_body(BodyDef {
            name: "link1".to_string(),
            parent: 0,
            pos: [0.0, 0.0, 0.0],
            quat: Quat::IDENTITY,
            inertia: i1,
        });
        b.add_joint(JointDef {
            name: "j1".to_string(),
            body_id: link1,
            kind: JointKind::Hinge,
            pos: [0.0; 3],
            axis: [0.0, 1.0, 0.0],
            range: None,
            damping: 0.0,
            stiffness: 0.0,
            armature: 0.0,
            ref_pos: 0.0,
        });

        let i2 = SpatialInertia::new(
            0.8,
            [0.0, 0.0, -0.4],
            [[0.03, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.01]],
        )
        .expect("i2");
        let link2 = b.add_body(BodyDef {
            name: "link2".to_string(),
            parent: link1,
            pos: [0.0, 0.0, -1.0],
            quat: Quat::IDENTITY,
            inertia: i2,
        });
        b.add_joint(JointDef {
            name: "j2".to_string(),
            body_id: link2,
            kind: JointKind::Hinge,
            pos: [0.0; 3],
            axis: [0.0, 1.0, 0.0],
            range: None,
            damping: 0.0,
            stiffness: 0.0,
            armature: 0.0,
            ref_pos: 0.0,
        });
        b.build().expect("double pendulum")
    }

    #[test]
    fn pendulum_rk4_energy_conservation() {
        let model = build_single_pendulum(Integrator::Rk4, 0.002);
        let mut state = PhysicsState::new(&model);
        state.qpos[0] = 1.2;
        forward_kinematics(&model, &mut state).expect("fk");
        let e0 = total_energy(&model, &state);

        for _ in 0..1000 {
            step(&model, &mut state).expect("step");
        }
        let e1 = total_energy(&model, &state);
        assert!(
            (e1 - e0).abs() < 1e-6,
            "energy drift too large: e0={e0}, e1={e1}, diff={}",
            (e1 - e0).abs()
        );
    }

    #[test]
    fn double_pendulum_energy_conservation() {
        let model = build_double_pendulum(Integrator::Rk4, 0.001);
        let mut state = PhysicsState::new(&model);
        state.qpos[0] = 1.0;
        state.qpos[1] = -0.7;
        state.qvel[0] = 0.2;
        forward_kinematics(&model, &mut state).expect("fk");
        let e0 = total_energy(&model, &state);

        for _ in 0..1000 {
            step(&model, &mut state).expect("step");
        }
        let e1 = total_energy(&model, &state);
        assert!(
            (e1 - e0).abs() < 1e-5,
            "double pendulum energy drift: e0={e0}, e1={e1}"
        );
    }

    #[test]
    fn free_rigid_body_angular_momentum_conservation() {
        let mut b = PhysicsModelBuilder::new("free_tumble");
        b.timestep(0.001);
        b.gravity([0.0, 0.0, 0.0]);
        b.integrator(Integrator::Rk4);

        let inertia = SpatialInertia::new(
            2.0,
            [0.0; 3],
            [[0.15, 0.0, 0.0], [0.0, 0.35, 0.0], [0.0, 0.0, 0.55]],
        )
        .expect("inertia");
        let body = b.add_body(BodyDef {
            name: "box".to_string(),
            parent: 0,
            pos: [0.0; 3],
            quat: Quat::IDENTITY,
            inertia,
        });
        b.add_joint(JointDef {
            name: "free".to_string(),
            body_id: body,
            kind: JointKind::Free,
            pos: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            range: None,
            damping: 0.0,
            stiffness: 0.0,
            armature: 0.0,
            ref_pos: 0.0,
        });
        let model = b.build().expect("free model");
        let mut state = PhysicsState::new(&model);
        state.qvel = vec![0.5, -0.2, 0.1, 1.2, 0.7, -0.9];
        forward_kinematics(&model, &mut state).expect("fk");

        let ang_mom = |st: &PhysicsState| -> Vec3 {
            let omega_b = [st.qvel[3], st.qvel[4], st.qvel[5]];
            let l_body = m3_mul_vec(inertia.inertia, omega_b);
            st.xquat[1].rotate_vec(l_body)
        };
        let l0 = ang_mom(&state);
        let e0 = total_energy(&model, &state);

        for _ in 0..1000 {
            step(&model, &mut state).expect("step");
        }
        let l1 = ang_mom(&state);
        let e1 = total_energy(&model, &state);
        let l_err = v3_norm([l1[0] - l0[0], l1[1] - l0[1], l1[2] - l0[2]]);
        assert!(l_err < 1e-6, "angular momentum drift: {l_err}");
        assert!(
            (e1 - e0).abs() < 1e-6,
            "kinetic energy drift: {}",
            (e1 - e0).abs()
        );
    }

    #[test]
    fn crba_spd_and_aba_equivalence() {
        let model = build_double_pendulum(Integrator::Rk4, 0.002);
        let mut state = PhysicsState::new(&model);
        state.qpos = vec![0.8, -1.1];
        state.qvel = vec![1.3, -0.9];
        let tau = vec![0.7, -0.4];

        let m_mat = crba(&model, &state).expect("crba");
        let l_mat = cholesky_factor(&m_mat).expect("spd cholesky");
        let bias = rne(&model, &state, &[0.0, 0.0]).expect("rne");
        let rhs: Vec<f64> = (0..model.nv).map(|k| tau[k] - bias[k]).collect();
        let qacc_crba = cholesky_solve(&l_mat, &rhs).expect("solve");
        let qacc_aba = aba(&model, &state, &tau).expect("aba");

        for k in 0..model.nv {
            assert!(
                (qacc_crba[k] - qacc_aba[k]).abs() < 1e-10,
                "ABA vs CRBA mismatch at dof {k}: {} vs {}",
                qacc_aba[k],
                qacc_crba[k]
            );
        }
    }

    #[test]
    fn sphere_plane_bounce_and_coulomb_friction_cone() {
        let mut b = PhysicsModelBuilder::new("sphere_plane_sim");
        b.timestep(0.002);
        b.gravity([0.0, 0.0, -9.81]);
        b.integrator(Integrator::SemiImplicitEuler);

        b.add_geom(GeomDef {
            name: "floor".to_string(),
            body_id: 0,
            shape: GeomShape::Plane {
                normal: [0.0, 0.0, 1.0],
            },
            pos: [0.0; 3],
            quat: Quat::IDENTITY,
            friction: [0.4, 0.0, 0.0],
            solref: SolRef {
                timeconst: 0.02,
                dampratio: 0.5,
            },
            solimp: SolImp::default(),
            rgba: [0.5, 0.5, 0.5, 1.0],
            contype: 1,
            conaffinity: 1,
        });

        let ball = b.add_body(BodyDef {
            name: "ball".to_string(),
            parent: 0,
            pos: [0.0, 0.0, 0.25],
            quat: Quat::IDENTITY,
            inertia: SpatialInertia::from_sphere(1.0, 0.1).expect("sphere inertia"),
        });
        b.add_joint(JointDef {
            name: "free".to_string(),
            body_id: ball,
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
            body_id: ball,
            shape: GeomShape::Sphere { radius: 0.1 },
            pos: [0.0; 3],
            quat: Quat::IDENTITY,
            friction: [0.4, 0.0, 0.0],
            solref: SolRef {
                timeconst: 0.02,
                dampratio: 0.5,
            },
            solimp: SolImp::default(),
            rgba: [1.0, 0.0, 0.0, 1.0],
            contype: 1,
            conaffinity: 1,
        });

        let model = b.build().expect("sphere plane model");
        let mut state = PhysicsState::new(&model);
        state.qvel[0] = 2.0; // Horizontal sliding velocity to activate Coulomb friction.

        let mut saw_contact = false;
        let mut max_z_after_impact = 0.0_f64;
        for _ in 0..400 {
            step(&model, &mut state).expect("step");
            assert!(state.xpos[1][2] > 0.05, "sphere tunneled through floor");
            for c in &state.contacts {
                saw_contact = true;
                let fn_val = c.force[0];
                let ft_norm = (c.force[1] * c.force[1] + c.force[2] * c.force[2]).sqrt();
                assert!(fn_val >= -1e-12, "negative normal force: {fn_val}");
                assert!(
                    ft_norm <= c.friction[0] * fn_val + 1e-9,
                    "friction cone violated: ||ft||={ft_norm} > mu*fn={}",
                    c.friction[0] * fn_val
                );
            }
            if saw_contact {
                max_z_after_impact = max_z_after_impact.max(state.xpos[1][2]);
            }
        }
        assert!(saw_contact, "expected sphere to hit the floor");
        assert!(
            max_z_after_impact > 0.10,
            "expected sphere to stay above floor"
        );
    }

    #[test]
    fn step_refuses_nan_and_inf() {
        let model = build_single_pendulum(Integrator::SemiImplicitEuler, 0.002);
        let mut state = PhysicsState::new(&model);
        state.qpos[0] = f64::NAN;
        assert!(matches!(
            step(&model, &mut state),
            Err(PhysicsError::NonFinite(_))
        ));

        state.reset(&model);
        state.qvel[0] = f64::INFINITY;
        assert!(matches!(
            step(&model, &mut state),
            Err(PhysicsError::NonFinite(_))
        ));

        state.reset(&model);
        state.qfrc_applied[0] = f64::NEG_INFINITY;
        assert!(matches!(
            step(&model, &mut state),
            Err(PhysicsError::NonFinite(_))
        ));
    }
}
