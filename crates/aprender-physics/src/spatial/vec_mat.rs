//! 3D Euclidean vector and 3x3 matrix primitives.

use crate::error::{check_finite_slice, PhysicsError, PhysicsResult};

/// 3D vector in double precision.
pub type Vec3 = [f64; 3];

/// 3x3 row-major matrix in double precision.
pub type Mat3 = [[f64; 3]; 3];

/// Add two 3D vectors.
pub fn v3_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Subtract `b` from `a`.
pub fn v3_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Scale a 3D vector by scalar `s`.
pub fn v3_scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Dot product of two 3D vectors.
pub fn v3_dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product `a x b`.
pub fn v3_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Euclidean norm of a 3D vector.
pub fn v3_norm(a: Vec3) -> f64 {
    v3_dot(a, a).sqrt()
}

/// Normalize a 3D vector to unit length.
pub fn v3_normalize(a: Vec3) -> PhysicsResult<Vec3> {
    check_finite_slice(&a, "vec3")?;
    let n = v3_norm(a);
    if !n.is_finite() || n <= 1e-15 {
        return Err(PhysicsError::InvalidConfig(
            "cannot normalize zero-length vector".to_string(),
        ));
    }
    Ok(v3_scale(a, 1.0 / n))
}

/// 3x3 identity matrix.
pub fn m3_identity() -> Mat3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// Multiply two 3x3 matrices `a * b`.
pub fn m3_mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

/// Transpose a 3x3 matrix.
pub fn m3_transpose(a: Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// Multiply a 3x3 matrix by a 3D vector `a * v`.
pub fn m3_mul_vec(a: Mat3, v: Vec3) -> Vec3 {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Skew-symmetric cross-product matrix `[v]_x` such that `[v]_x u = v x u`.
pub fn m3_skew(v: Vec3) -> Mat3 {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

/// Element-wise addition of two 3x3 matrices.
pub(crate) fn m3_add(a: Mat3, b: Mat3) -> Mat3 {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1], a[0][2] + b[0][2]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1], a[1][2] + b[1][2]],
        [a[2][0] + b[2][0], a[2][1] + b[2][1], a[2][2] + b[2][2]],
    ]
}

/// Scale a 3x3 matrix by scalar `s`.
pub(crate) fn m3_scale(a: Mat3, s: f64) -> Mat3 {
    [
        [a[0][0] * s, a[0][1] * s, a[0][2] * s],
        [a[1][0] * s, a[1][1] * s, a[1][2] * s],
        [a[2][0] * s, a[2][1] * s, a[2][2] * s],
    ]
}

#[cfg(test)]
#[path = "vec_mat_tests.rs"]
mod tests;
