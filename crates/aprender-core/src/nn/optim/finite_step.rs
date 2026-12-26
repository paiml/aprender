//! Adam-family steps that stay finite when f32 overflows.
//!
//! A finite gradient of about 2^64 or more makes `g * g` overflow. The second moment then is
//! infinite, and every later step of that weight divides by infinity: the weight is frozen.
//! Larger values give a NaN weight. This module computes such a step again in f64 and stores
//! the nearest finite f32.
//!
//! The ordinary step keeps its f32 expressions and stays vectorised. The new values of a group
//! of [`GROUP`] elements are computed into registers and written only if the sum of the new
//! weights and second moments is finite, which costs two adds per element and one compare per
//! group. If it is not, the group goes through [`checked_element`], where an element whose
//! f32 step is finite keeps it. So a step that does not overflow gives the same bits as before.
//!
//! An overflow anywhere in the step shows in the new weight or in the second moment (or the
//! bias-corrected second moment, which the caller passes as the fourth value): an infinite
//! first moment, product or quotient makes the weight infinite or NaN. Only an infinite second
//! moment can hide, behind a division that gives 0, and it is checked itself. A sum of finite
//! values that overflows only sends a group through the checked loop for nothing.

/// Elements per check. The new values of one group fit in registers.
const GROUP: usize = 16;

const F32_MAX: f64 = f32::MAX as f64;

/// The nearest finite f32 of a non-NaN f64.
fn narrow(x: f64) -> f32 {
    x.clamp(-F32_MAX, F32_MAX) as f32
}

/// One element, for a group that failed the check.
///
/// `step` gives the new `(m, v, param)` and the second moment the new parameter was computed
/// from; `wide` gives the same step in f64. The f64 step is taken only if the inputs are finite
/// and one of the four f32 values is not, and only if it has no NaN: otherwise the f32 step is
/// kept as it was.
#[inline]
pub(crate) fn checked_element(
    inputs: [f32; 4],
    step: impl Fn(f32, f32, f32, f32) -> [f32; 4],
    wide: impl Fn(f64, f64, f64, f64) -> [f64; 3],
) -> [f32; 3] {
    let [g, m, v, p] = inputs;
    let out = step(g, m, v, p);
    let narrow_out = [out[0], out[1], out[2]];
    if out.iter().all(|x| x.is_finite()) || !inputs.iter().all(|x| x.is_finite()) {
        return narrow_out;
    }
    let [m, v, p] = wide(f64::from(g), f64::from(m), f64::from(v), f64::from(p));
    if m.is_nan() || v.is_nan() || p.is_nan() {
        return narrow_out;
    }
    [narrow(m), narrow(v), narrow(p)]
}

/// Updates `m`, `v` and `param` in place from `grad`, as [`checked_element`] does for each
/// element, with the check per group described in the module documentation.
pub(crate) fn update(
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    param: &mut [f32],
    step: impl Fn(f32, f32, f32, f32) -> [f32; 4] + Copy,
    wide: impl Fn(f64, f64, f64, f64) -> [f64; 3] + Copy,
) {
    assert_eq!(
        grad.len(),
        m.len(),
        "Gradient and momentum lengths must match"
    );
    assert_eq!(
        grad.len(),
        v.len(),
        "Gradient and variance lengths must match"
    );
    assert_eq!(
        grad.len(),
        param.len(),
        "Gradient and parameter lengths must match"
    );

    let mut gs = grad.chunks_exact(GROUP);
    let mut ms = m.chunks_exact_mut(GROUP);
    let mut vs = v.chunks_exact_mut(GROUP);
    let mut ps = param.chunks_exact_mut(GROUP);
    for (((g, m), v), p) in (&mut gs).zip(&mut ms).zip(&mut vs).zip(&mut ps) {
        let mut new = [[0.0f32; GROUP]; 3];
        let mut watch = [0.0f32; GROUP];
        for i in 0..GROUP {
            let [new_m, new_v, new_p, w] = step(g[i], m[i], v[i], p[i]);
            (new[0][i], new[1][i], new[2][i]) = (new_m, new_v, new_p);
            watch[i] = w + new_p;
        }
        // Summed in four lanes, so that the adds vectorise without reordering a float sum
        let mut sum = [watch[0], watch[1], watch[2], watch[3]];
        for (i, w) in watch.iter().enumerate().skip(4) {
            sum[i % 4] += w;
        }
        // x * 0 is a zero of either sign for a finite x and NaN otherwise
        let over = sum
            .iter()
            .fold(0, |over, s| over | ((s * 0.0).to_bits() & 0x7fff_ffff));
        if over == 0 {
            m.copy_from_slice(&new[0]);
            v.copy_from_slice(&new[1]);
            p.copy_from_slice(&new[2]);
        } else {
            for i in 0..GROUP {
                [m[i], v[i], p[i]] = checked_element([g[i], m[i], v[i], p[i]], step, wide);
            }
        }
    }
    let (g, m) = (gs.remainder(), ms.into_remainder());
    let (v, p) = (vs.into_remainder(), ps.into_remainder());
    for i in 0..g.len() {
        [m[i], v[i], p[i]] = checked_element([g[i], m[i], v[i], p[i]], step, wide);
    }
}

/// The bias factor `beta^t` for a step count `t`. `t as i32` is negative from 2^31 on, and
/// a negative power of a beta below 1 is huge. For every f32 beta in [0, 1), beta^(2^31 - 1)
/// is 0 in f32, as beta^t is for every larger t, so capping the exponent changes no value.
pub(crate) fn beta_power(beta: f32, t: u64) -> f32 {
    beta.powi(i32::try_from(t).unwrap_or(i32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beta_power_caps_the_exponent() {
        for beta in [0.0, 0.5, 0.9, 0.999, f32::from_bits(1.0f32.to_bits() - 1)] {
            assert_eq!(beta_power(beta, 3), beta.powi(3));
            assert_eq!(beta_power(beta, 1 << 31), 0.0, "{beta}");
            assert_eq!(beta_power(beta, u64::MAX), 0.0, "{beta}");
        }
    }
}
