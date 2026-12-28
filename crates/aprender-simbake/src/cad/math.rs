//! Deterministic 3D vector, quaternion, 4x4 matrix, and AABB helpers for CAD/glTF ingestion.

/// 3D vector addition.
#[inline]
pub(crate) fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// 3D vector subtraction.
#[inline]
pub(crate) fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// 3D vector scalar multiplication.
#[inline]
pub(crate) fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// 3D dot product.
#[inline]
pub(crate) fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 3D cross product.
#[inline]
pub(crate) fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// 3D Euclidean norm.
#[inline]
pub(crate) fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

/// Normalize a 3D vector, returning `fallback` when degenerate.
#[inline]
pub(crate) fn v3_normalize(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = v3_norm(a);
    if n > 1e-12 && n.is_finite() {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        fallback
    }
}

/// Identity quaternion `[x, y, z, w]`.
pub(crate) const QUAT_ID: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

/// Normalize a quaternion `[x, y, z, w]`, falling back to identity when degenerate.
pub(crate) fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-12 && n.is_finite() {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        QUAT_ID
    }
}

/// Quaternion from axis (need not be unit) and angle in radians.
pub(crate) fn quat_from_axis_angle(axis: [f64; 3], angle_rad: f64) -> [f64; 4] {
    let u = v3_normalize(axis, [0.0, 1.0, 0.0]);
    let (s, c) = (angle_rad * 0.5).sin_cos();
    quat_normalize([u[0] * s, u[1] * s, u[2] * s, c])
}

/// Shortest-arc normalized spherical linear interpolation between unit quaternions.
pub(crate) fn quat_slerp(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
    let a = quat_normalize(a);
    let mut b = quat_normalize(b);
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    if dot > 0.999_995 {
        return quat_normalize([
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
            a[3] + t * (b[3] - a[3]),
        ]);
    }
    let theta = dot.clamp(-1.0, 1.0).acos();
    let sin_t = theta.sin();
    let w0 = ((1.0 - t) * theta).sin() / sin_t;
    let w1 = (t * theta).sin() / sin_t;
    quat_normalize([
        w0 * a[0] + w1 * b[0],
        w0 * a[1] + w1 * b[1],
        w0 * a[2] + w1 * b[2],
        w0 * a[3] + w1 * b[3],
    ])
}

/// Build quaternion from a right-handed orthonormal 3x3 rotation matrix given as columns `(c0, c1, c2)`.
pub(crate) fn quat_from_basis(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3]) -> [f64; 4] {
    let m00 = c0[0];
    let m11 = c1[1];
    let m22 = c2[2];
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            (c1[2] - c2[1]) / s,
            (c2[0] - c0[2]) / s,
            (c0[1] - c1[0]) / s,
            0.25 * s,
        ]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [
            0.25 * s,
            (c1[0] + c0[1]) / s,
            (c2[0] + c0[2]) / s,
            (c1[2] - c2[1]) / s,
        ]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [
            (c1[0] + c0[1]) / s,
            0.25 * s,
            (c2[1] + c1[2]) / s,
            (c2[0] - c0[2]) / s,
        ]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [
            (c2[0] + c0[2]) / s,
            (c2[1] + c1[2]) / s,
            0.25 * s,
            (c0[1] - c1[0]) / s,
        ]
    };
    quat_normalize(q)
}

/// Column-major 4x4 identity matrix.
pub(crate) const MAT4_ID: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// Column-major 4x4 matrix multiplication `a * b`.
pub(crate) fn mat4_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = a[row] * b[col * 4]
                + a[4 + row] * b[col * 4 + 1]
                + a[8 + row] * b[col * 4 + 2]
                + a[12 + row] * b[col * 4 + 3];
        }
    }
    out
}

/// Compose a column-major 4x4 matrix from translation, unit quaternion, and scale (`T * R * S`).
pub(crate) fn mat4_from_trs(t: [f64; 3], q: [f64; 4], s: [f64; 3]) -> [f64; 16] {
    let [x, y, z, w] = quat_normalize(q);
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        (1.0 - 2.0 * (yy + zz)) * s[0],
        (2.0 * (xy + wz)) * s[0],
        (2.0 * (xz - wy)) * s[0],
        0.0,
        (2.0 * (xy - wz)) * s[1],
        (1.0 - 2.0 * (xx + zz)) * s[1],
        (2.0 * (yz + wx)) * s[1],
        0.0,
        (2.0 * (xz + wy)) * s[2],
        (2.0 * (yz - wx)) * s[2],
        (1.0 - 2.0 * (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

/// Decompose a column-major 4x4 affine matrix into `(translation, rotation_quat, scale)`.
pub(crate) fn mat4_decompose_trs(m: &[f64; 16]) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let t = [m[12], m[13], m[14]];
    let c0 = [m[0], m[1], m[2]];
    let c1 = [m[4], m[5], m[6]];
    let c2 = [m[8], m[9], m[10]];
    let mut sx = v3_norm(c0);
    let sy = v3_norm(c1);
    let sz = v3_norm(c2);
    let det = v3_dot(c0, v3_cross(c1, c2));
    if det < 0.0 {
        sx = -sx;
    }
    let r0 = if sx.abs() > 1e-12 {
        v3_scale(c0, 1.0 / sx)
    } else {
        [1.0, 0.0, 0.0]
    };
    let r1 = if sy.abs() > 1e-12 {
        v3_scale(c1, 1.0 / sy)
    } else {
        [0.0, 1.0, 0.0]
    };
    let r2 = if sz.abs() > 1e-12 {
        v3_scale(c2, 1.0 / sz)
    } else {
        [0.0, 0.0, 1.0]
    };
    (t, quat_from_basis(r0, r1, r2), [sx, sy, sz])
}

/// Transform a 3D point by a column-major 4x4 matrix.
pub(crate) fn mat4_transform_point(m: &[f64; 16], p: [f64; 3]) -> [f64; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

/// Build a right-handed look-at quaternion orienting `-Z` from `eye` toward `target` with `+Y` up.
pub(crate) fn camera_look_at_quat(eye: [f64; 3], target: [f64; 3], world_up: [f64; 3]) -> [f64; 4] {
    let fwd = v3_normalize(v3_sub(target, eye), [0.0, 0.0, -1.0]);
    let right = v3_normalize(v3_cross(fwd, world_up), [1.0, 0.0, 0.0]);
    let up = v3_normalize(v3_cross(right, fwd), [0.0, 1.0, 0.0]);
    let back = [-fwd[0], -fwd[1], -fwd[2]];
    quat_from_basis(right, up, back)
}

/// Axis-aligned 3D bounding box.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Aabb {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Aabb {
    /// Empty sentinel box.
    pub(crate) fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    /// True if no point has been added yet.
    pub(crate) fn is_empty(&self) -> bool {
        self.min[0] > self.max[0]
    }

    /// Expand box to include `p`.
    pub(crate) fn include(&mut self, p: [f64; 3]) {
        for i in 0..3 {
            if p[i] < self.min[i] {
                self.min[i] = p[i];
            }
            if p[i] > self.max[i] {
                self.max[i] = p[i];
            }
        }
    }

    /// Center of the box (or origin if empty).
    pub(crate) fn center(&self) -> [f64; 3] {
        if self.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    /// Half-diagonal bounding radius (or 1.0 if empty).
    pub(crate) fn radius(&self) -> f64 {
        if self.is_empty() {
            return 1.0;
        }
        0.5 * v3_norm(v3_sub(self.max, self.min))
    }

    /// Extents `(dx, dy, dz)` (or zero if empty).
    pub(crate) fn size(&self) -> [f64; 3] {
        if self.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        v3_sub(self.max, self.min)
    }
}
