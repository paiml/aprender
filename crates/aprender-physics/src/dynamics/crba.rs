//! Composite Rigid Body Algorithm (CRBA) mass matrix and Cholesky factorization.

use crate::error::{check_finite_slice, PhysicsError, PhysicsResult};
use crate::model::PhysicsModel;
use crate::spatial::SpatialMat;
use crate::state::PhysicsState;

use super::kinematics::build_kinematics_cache;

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
    for (i, row) in l.iter().enumerate() {
        if row.len() != n {
            return Err(PhysicsError::DimensionMismatch(format!(
                "cholesky_solve expects square factor, row {i} has len {} != {n}",
                row.len()
            )));
        }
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

#[cfg(test)]
#[path = "crba_tests.rs"]
mod tests;
