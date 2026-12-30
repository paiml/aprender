//! 6x6 spatial inertia and articulated-body inertia matrix (`SpatialMat`).

use super::xform::{SpatialVec, Xform};

/// 6x6 spatial inertia or articulated-body inertia matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialMat {
    /// Row-major 6x6 entries.
    pub data: [[f64; 6]; 6],
}

impl Default for SpatialMat {
    fn default() -> Self {
        Self::ZERO
    }
}

impl SpatialMat {
    /// Zero 6x6 spatial matrix.
    pub const ZERO: Self = Self {
        data: [[0.0; 6]; 6],
    };

    /// Multiply this 6x6 matrix by a spatial vector.
    pub fn mul_vec(&self, v: SpatialVec) -> SpatialVec {
        let a = v.to_array();
        let mut out = [0.0; 6];
        for i in 0..6 {
            let row = self.data[i];
            out[i] = row[0] * a[0]
                + row[1] * a[1]
                + row[2] * a[2]
                + row[3] * a[3]
                + row[4] * a[4]
                + row[5] * a[5];
        }
        SpatialVec::from_array(out)
    }

    /// Add two 6x6 spatial matrices.
    pub fn add(&self, rhs: &Self) -> Self {
        let mut data = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                data[i][j] = self.data[i][j] + rhs.data[i][j];
            }
        }
        Self { data }
    }

    /// Subtract `rhs` from `self`.
    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        let mut data = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                data[i][j] = self.data[i][j] - rhs.data[i][j];
            }
        }
        Self { data }
    }

    /// Transform a spatial inertia matrix from child frame B to parent frame A: `X_AB^* I_B X_BA`.
    pub(crate) fn transform_inertia(xform: &Xform, i_b: &Self) -> Self {
        let mut data = [[0.0; 6]; 6];
        for col in 0..6 {
            let mut e = [0.0; 6];
            e[col] = 1.0;
            let v_a = SpatialVec::from_array(e);
            let v_b = xform.inv_transform_motion(v_a);
            let f_b = i_b.mul_vec(v_b);
            let f_a = xform.transform_force(f_b).to_array();
            for row in 0..6 {
                data[row][col] = f_a[row];
            }
        }
        Self { data }
    }
}

#[cfg(test)]
#[path = "spatial_mat_tests.rs"]
mod tests;
