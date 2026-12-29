//! MuJoCo-style convex soft contact solver using Projected Gauss-Seidel (PGS).

use crate::collision::orthonormal_basis;
use crate::dynamics::{cholesky_solve, compute_body_dof_axes, BodyDofAxis};
use crate::error::PhysicsResult;
use crate::model::PhysicsModel;
use crate::spatial::{v3_add, v3_cross, v3_dot, v3_sub, Vec3};
use crate::state::{Contact, PhysicsState};

const PGS_MAX_ITERS: usize = 60;
const PGS_TOL: f64 = 1e-10;

/// Contact point frame and sign for Jacobian accumulation.
struct JacTarget {
    body_id: usize,
    point: Vec3,
    sign: f64,
    dirs: [Vec3; 3],
}

/// Solve active contacts for generalized constraint forces `qfrc_constraint`.
///
/// Updates each [`Contact::force`] with `[f_normal, f_tangent1, f_tangent2]` in the contact frame,
/// enforcing `f_normal >= 0` and the Coulomb friction cone `||(f_t1, f_t2)|| <= mu * f_normal`.
pub fn solve_contacts(
    model: &PhysicsModel,
    state: &PhysicsState,
    contacts: &mut [Contact],
    l_mat: &[Vec<f64>],
    qacc_free: &[f64],
) -> PhysicsResult<Vec<f64>> {
    let nv = model.nv;
    let nc = contacts.len();
    if nc == 0 || nv == 0 {
        return Ok(vec![0.0; nv]);
    }

    let jac = build_contact_jacobian(model, state, contacts)?;
    let (mut delassus, b_rhs) =
        build_delassus_and_rhs(model, state, contacts, l_mat, &jac, qacc_free)?;
    let forces = run_pgs_solver(contacts, &mut delassus, &b_rhs);
    Ok(accumulate_contact_qfrc(contacts, &jac, &forces, nv))
}

fn build_contact_jacobian(
    model: &PhysicsModel,
    state: &PhysicsState,
    contacts: &[Contact],
) -> PhysicsResult<Vec<Vec<f64>>> {
    let body_axes = compute_body_dof_axes(model, state)?;
    let mut jac = vec![vec![0.0; model.nv]; 3 * contacts.len()];
    for (c_idx, contact) in contacts.iter().enumerate() {
        let (t1, t2) = orthonormal_basis(contact.normal);
        let base = 3 * c_idx;
        let dirs = [contact.normal, t1, t2];
        let t_pos = JacTarget {
            body_id: contact.body2,
            point: contact.pos,
            sign: 1.0,
            dirs,
        };
        accumulate_body_jacobian(model, state, &body_axes, &t_pos, &mut jac[base..base + 3]);
        let t_neg = JacTarget {
            body_id: contact.body1,
            point: contact.pos,
            sign: -1.0,
            dirs,
        };
        accumulate_body_jacobian(model, state, &body_axes, &t_neg, &mut jac[base..base + 3]);
    }
    Ok(jac)
}

fn build_delassus_and_rhs(
    model: &PhysicsModel,
    state: &PhysicsState,
    contacts: &[Contact],
    l_mat: &[Vec<f64>],
    jac: &[Vec<f64>],
    qacc_free: &[f64],
) -> PhysicsResult<(Vec<Vec<f64>>, Vec<f64>)> {
    let nrows = jac.len();
    let mut delassus = vec![vec![0.0; nrows]; nrows];
    for r in 0..nrows {
        let m_inv_jt = cholesky_solve(l_mat, &jac[r])?;
        for s in 0..=r {
            let val = dot_slice(&jac[s], &m_inv_jt);
            delassus[r][s] = val;
            delassus[s][r] = val;
        }
    }

    let dt = model.timestep;
    let mut b_rhs = vec![0.0; nrows];
    for (c_idx, contact) in contacts.iter().enumerate() {
        let base = 3 * c_idx;
        let tau = contact.solref.timeconst.max(2.0 * dt);
        let zeta = contact.solref.dampratio.max(1e-4);
        let dmin = contact.solimp.dmin.clamp(1e-4, 0.9999);
        let dmax = contact.solimp.dmax.clamp(dmin, 0.9999);
        let width = contact.solimp.width.max(1e-9);
        let x = ((-contact.dist).max(0.0) / width).clamp(0.0, 1.0);
        let imp = (dmin + (dmax - dmin) * (x * x * (3.0 - 2.0 * x))).clamp(1e-4, 0.9999);
        let b_damp = 2.0 / (dmax * tau);
        let k_stiff = imp / (dmax * dmax * tau * tau * zeta * zeta);
        let reg_ratio = (1.0 - imp) / imp;

        let a_ref = [
            -b_damp * dot_slice(&jac[base], &state.qvel) - k_stiff * contact.dist,
            -b_damp * dot_slice(&jac[base + 1], &state.qvel),
            -b_damp * dot_slice(&jac[base + 2], &state.qvel),
        ];
        for k in 0..3 {
            let row = base + k;
            let diag = delassus[row][row].max(1e-12);
            delassus[row][row] += (reg_ratio * diag).max(1e-12);
            b_rhs[row] = dot_slice(&jac[row], qacc_free) - a_ref[k];
        }
    }
    Ok((delassus, b_rhs))
}

fn run_pgs_solver(contacts: &[Contact], delassus: &mut [Vec<f64>], b_rhs: &[f64]) -> Vec<f64> {
    let mut forces = vec![0.0; b_rhs.len()];
    for _ in 0..PGS_MAX_ITERS {
        let mut max_delta = 0.0_f64;
        for (c_idx, contact) in contacts.iter().enumerate() {
            max_delta = max_delta.max(pgs_step_contact(
                c_idx,
                contact,
                delassus,
                b_rhs,
                &mut forces,
            ));
        }
        if max_delta < PGS_TOL {
            break;
        }
    }
    forces
}

fn pgs_step_contact(
    c_idx: usize,
    contact: &Contact,
    delassus: &[Vec<f64>],
    b_rhs: &[f64],
    forces: &mut [f64],
) -> f64 {
    let (r0, r1, r2) = (3 * c_idx, 3 * c_idx + 1, 3 * c_idx + 2);
    let old_fn = forces[r0];
    let fn_new =
        (old_fn - (b_rhs[r0] + dot_slice(&delassus[r0], forces)) / delassus[r0][r0]).max(0.0);
    forces[r0] = fn_new;

    let limit = contact.friction[0].max(0.0) * fn_new;
    let (old_ft1, old_ft2) = (forces[r1], forces[r2]);
    let mut ft1 = old_ft1 - (b_rhs[r1] + dot_slice(&delassus[r1], forces)) / delassus[r1][r1];
    forces[r1] = ft1;
    let mut ft2 = old_ft2 - (b_rhs[r2] + dot_slice(&delassus[r2], forces)) / delassus[r2][r2];

    let ft_norm = (ft1 * ft1 + ft2 * ft2).sqrt();
    if ft_norm > limit {
        let scale = if ft_norm > 1e-15 {
            limit / ft_norm
        } else {
            0.0
        };
        ft1 *= scale;
        ft2 *= scale;
    }
    forces[r1] = ft1;
    forces[r2] = ft2;
    (fn_new - old_fn)
        .abs()
        .max((ft1 - old_ft1).abs())
        .max((ft2 - old_ft2).abs())
}

fn accumulate_contact_qfrc(
    contacts: &mut [Contact],
    jac: &[Vec<f64>],
    forces: &[f64],
    nv: usize,
) -> Vec<f64> {
    let mut qfrc = vec![0.0; nv];
    for (c_idx, contact) in contacts.iter_mut().enumerate() {
        let base = 3 * c_idx;
        contact.force = [forces[base], forces[base + 1], forces[base + 2]];
        for k in 0..3 {
            let f_val = forces[base + k];
            if f_val != 0.0 {
                let row = &jac[base + k];
                for dof in 0..nv {
                    qfrc[dof] += row[dof] * f_val;
                }
            }
        }
    }
    qfrc
}

fn accumulate_body_jacobian(
    model: &PhysicsModel,
    state: &PhysicsState,
    body_axes: &[Vec<BodyDofAxis>],
    target: &JacTarget,
    rows: &mut [Vec<f64>],
) {
    let mut b = target.body_id;
    while b > 0 {
        let r_vec = v3_sub(target.point, state.xpos[b]);
        let q_b = state.xquat[b];
        for axis in &body_axes[b] {
            let omega_w = q_b.rotate_vec(axis.s.ang);
            let lin_origin_w = q_b.rotate_vec(axis.s.lin);
            let v_point = v3_add(lin_origin_w, v3_cross(omega_w, r_vec));
            for k in 0..3 {
                rows[k][axis.dof] += target.sign * v3_dot(target.dirs[k], v_point);
            }
        }
        b = model.bodies[b].parent;
    }
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}
