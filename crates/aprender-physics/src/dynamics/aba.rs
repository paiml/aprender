//! Featherstone `O(n)` Articulated Body Algorithm (ABA) unconstrained forward dynamics.

use std::ops::Add;

use crate::error::{check_finite_slice, PhysicsError, PhysicsResult};
use crate::model::PhysicsModel;
use crate::spatial::{v3_scale, SpatialMat, SpatialVec};
use crate::state::PhysicsState;

use super::crba::{cholesky_factor, cholesky_solve};
use super::joint_eval::BodyDofAxis;
use super::kinematics::{build_kinematics_cache, KinematicsCache};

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

#[cfg(test)]
#[path = "aba_tests.rs"]
mod tests;
