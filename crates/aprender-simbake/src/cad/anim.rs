//! glTF 2.0 `animations[]` sampler evaluation and parent->child world-transform composition.

use crate::cad::math::{
    mat4_decompose_trs, mat4_from_trs, mat4_mul, quat_normalize, quat_slerp, v3_add, MAT4_ID,
};
use crate::cad::{AnimChannel, AnimInterpolation, AnimPath, AnimationClip, MeshInstance};

/// Evaluated local or world transform `(translation, rotation_quat, scale)`.
pub type Trs = ([f64; 3], [f64; 4], [f64; 3]);

/// Evaluate all node local transforms at `time_s` for an optional [`AnimationClip`].
pub fn evaluate_local_trs(
    instances: &[MeshInstance],
    clip: Option<&AnimationClip>,
    time_s: f64,
    looping: bool,
) -> Vec<Trs> {
    let mut local: Vec<Trs> = instances
        .iter()
        .map(|i| (i.translation, i.rotation, i.scale))
        .collect();

    let Some(clip) = clip else {
        return local;
    };

    let t = if clip.duration_s > 0.0 {
        if looping {
            time_s.rem_euclid(clip.duration_s)
        } else {
            time_s.clamp(0.0, clip.duration_s)
        }
    } else {
        0.0
    };

    for ch in &clip.channels {
        if ch.target_node >= local.len() || ch.times.is_empty() {
            continue;
        }
        match ch.path {
            AnimPath::Translation => {
                local[ch.target_node].0 = sample_vec3(ch, t);
            }
            AnimPath::Rotation => {
                local[ch.target_node].1 = sample_quat(ch, t);
            }
            AnimPath::Scale => {
                local[ch.target_node].2 = sample_vec3(ch, t);
            }
        }
    }
    local
}

/// Compose parent->child world transforms from local TRS and add an optional world `root_offset`.
pub fn compose_world_trs(
    instances: &[MeshInstance],
    local: &[Trs],
    root_offset: [f64; 3],
) -> Vec<Trs> {
    let n = instances.len();
    let local_mats: Vec<[f64; 16]> = local
        .iter()
        .map(|&(t, r, s)| mat4_from_trs(t, r, s))
        .collect();
    let mut world_mats: Vec<Option<[f64; 16]>> = vec![None; n];

    for i in 0..n {
        let _ = resolve_world_mat(i, instances, &local_mats, &mut world_mats, 0);
    }

    world_mats
        .into_iter()
        .map(|m| {
            let (t, r, s) = mat4_decompose_trs(&m.unwrap_or(MAT4_ID));
            (v3_add(t, root_offset), r, s)
        })
        .collect()
}

fn resolve_world_mat(
    idx: usize,
    instances: &[MeshInstance],
    local_mats: &[[f64; 16]],
    cache: &mut [Option<[f64; 16]>],
    depth: usize,
) -> [f64; 16] {
    if let Some(m) = cache[idx] {
        return m;
    }
    if depth > 64 {
        return local_mats[idx];
    }
    let m = match instances[idx].parent {
        Some(p) if p < instances.len() && p != idx => {
            let pm = resolve_world_mat(p, instances, local_mats, cache, depth + 1);
            mat4_mul(&pm, &local_mats[idx])
        }
        _ => local_mats[idx],
    };
    cache[idx] = Some(m);
    m
}

/// Find the bracketing keyframe interval `(i0, i1, alpha, dt)` for `time_s`.
fn find_interval(times: &[f32], time_s: f64) -> (usize, usize, f64, f64) {
    let n = times.len();
    if n <= 1 || time_s <= f64::from(times[0]) {
        return (0, 0, 0.0, 0.0);
    }
    if time_s >= f64::from(times[n - 1]) {
        return (n - 1, n - 1, 0.0, 0.0);
    }
    let idx = times.partition_point(|&tk| f64::from(tk) <= time_s);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(n - 1);
    let t0 = f64::from(times[i0]);
    let t1 = f64::from(times[i1]);
    let dt = t1 - t0;
    let alpha = if dt > 1e-12 {
        ((time_s - t0) / dt).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (i0, i1, alpha, dt)
}

fn sample_vec3(ch: &AnimChannel, time_s: f64) -> [f64; 3] {
    let (i0, i1, alpha, dt) = find_interval(&ch.times, time_s);
    match ch.interpolation {
        AnimInterpolation::Step => read_v3(&ch.values, i0 * 3),
        AnimInterpolation::Linear => {
            let a = read_v3(&ch.values, i0 * 3);
            let b = read_v3(&ch.values, i1 * 3);
            [
                a[0] + alpha * (b[0] - a[0]),
                a[1] + alpha * (b[1] - a[1]),
                a[2] + alpha * (b[2] - a[2]),
            ]
        }
        AnimInterpolation::CubicSpline => {
            // Layout per keyframe: [in_tangent(3), value(3), out_tangent(3)]
            let v0 = read_v3(&ch.values, i0 * 9 + 3);
            let b0 = read_v3(&ch.values, i0 * 9 + 6);
            let a1 = read_v3(&ch.values, i1 * 9);
            let v1 = read_v3(&ch.values, i1 * 9 + 3);
            cubic_hermite_3(v0, b0, v1, a1, alpha, dt)
        }
    }
}

fn sample_quat(ch: &AnimChannel, time_s: f64) -> [f64; 4] {
    let (i0, i1, alpha, dt) = find_interval(&ch.times, time_s);
    match ch.interpolation {
        AnimInterpolation::Step => quat_normalize(read_v4(&ch.values, i0 * 4)),
        AnimInterpolation::Linear => {
            let a = read_v4(&ch.values, i0 * 4);
            let b = read_v4(&ch.values, i1 * 4);
            quat_slerp(a, b, alpha)
        }
        AnimInterpolation::CubicSpline => {
            let v0 = read_v4(&ch.values, i0 * 12 + 4);
            let b0 = read_v4(&ch.values, i0 * 12 + 8);
            let a1 = read_v4(&ch.values, i1 * 12);
            let v1 = read_v4(&ch.values, i1 * 12 + 4);
            quat_normalize(cubic_hermite_4(v0, b0, v1, a1, alpha, dt))
        }
    }
}

fn read_v3(vals: &[f32], off: usize) -> [f64; 3] {
    [
        f64::from(vals[off]),
        f64::from(vals[off + 1]),
        f64::from(vals[off + 2]),
    ]
}

fn read_v4(vals: &[f32], off: usize) -> [f64; 4] {
    [
        f64::from(vals[off]),
        f64::from(vals[off + 1]),
        f64::from(vals[off + 2]),
        f64::from(vals[off + 3]),
    ]
}

fn hermite_basis(t: f64) -> (f64, f64, f64, f64) {
    let t2 = t * t;
    let t3 = t2 * t;
    (
        2.0 * t3 - 3.0 * t2 + 1.0,
        t3 - 2.0 * t2 + t,
        -2.0 * t3 + 3.0 * t2,
        t3 - t2,
    )
}

fn cubic_hermite_3(
    v0: [f64; 3],
    b0: [f64; 3],
    v1: [f64; 3],
    a1: [f64; 3],
    t: f64,
    dt: f64,
) -> [f64; 3] {
    let (h00, h10, h01, h11) = hermite_basis(t);
    [
        h00 * v0[0] + h10 * dt * b0[0] + h01 * v1[0] + h11 * dt * a1[0],
        h00 * v0[1] + h10 * dt * b0[1] + h01 * v1[1] + h11 * dt * a1[1],
        h00 * v0[2] + h10 * dt * b0[2] + h01 * v1[2] + h11 * dt * a1[2],
    ]
}

fn cubic_hermite_4(
    v0: [f64; 4],
    b0: [f64; 4],
    v1: [f64; 4],
    a1: [f64; 4],
    t: f64,
    dt: f64,
) -> [f64; 4] {
    let (h00, h10, h01, h11) = hermite_basis(t);
    [
        h00 * v0[0] + h10 * dt * b0[0] + h01 * v1[0] + h11 * dt * a1[0],
        h00 * v0[1] + h10 * dt * b0[1] + h01 * v1[1] + h11 * dt * a1[1],
        h00 * v0[2] + h10 * dt * b0[2] + h01 * v1[2] + h11 * dt * a1[2],
        h00 * v0[3] + h10 * dt * b0[3] + h01 * v1[3] + h11 * dt * a1[3],
    ]
}
