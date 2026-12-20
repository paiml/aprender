//! #9389 (Gap 3a-1): 1x128 act + 128x128 weight dynamic FP8 E4M3FN block-scale GEMM.
use super::super::super::*;

pub(crate) const FP8_BLOCK_SIZE: usize = 128;
pub(crate) const FP8_E4M3_MAX: f32 = 448.0;

pub(crate) fn encode_e4m3fn(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7F;
    }
    let s = u8::from(v.is_sign_negative()) << 7;
    let a = v.abs().min(FP8_E4M3_MAX);
    if a < 0.015625 {
        let q = (a * 512.0).round_ties_even() as u8;
        return if q == 0 { 0 } else { s | q };
    }
    let b = a.to_bits();
    let (e, m0, r) = (((b >> 23) & 0xFF) as i32 - 120, (b >> 20) & 7, b & 0xF_FFFF);
    let m = m0 + u32::from(r > 0x8_0000 || (r == 0x8_0000 && (m0 & 1) == 1));
    s | ((((e as u32 + u32::from(m == 8)) << 3) | (m & 7)).min(0x7E) as u8)
}

pub(crate) fn decode_e4m3fn(b: u8) -> f32 {
    let s = if (b & 0x80) != 0 { -1.0f32 } else { 1.0 };
    match ((b >> 3) & 0xF, b & 7) {
        (15, 7) => f32::NAN,
        (0, m) => s * (m as f32) * (1.0 / 512.0),
        (e, m) => s * (1.0 + m as f32 * 0.125) * 2.0f32.powi(e as i32 - 7),
    }
}

pub(crate) fn quantize_blocks(src: &[f32], d: [usize; 2], b: [usize; 2]) -> (Vec<u8>, Vec<f32>) {
    let ([rows, cols], [rb, cb]) = (d, b);
    assert_eq!(src.len(), rows * cols);
    let (nr, nc) = (rows.div_ceil(rb), cols.div_ceil(cb));
    let (mut q, mut sc) = (vec![0u8; rows * cols], vec![0.0f32; nr * nc]);
    for (i, &x) in src.iter().enumerate() {
        let bi = ((i / cols) / rb) * nc + (i % cols) / cb;
        if x.is_finite() {
            sc[bi] = sc[bi].max(x.abs());
        }
    }
    sc.iter_mut().for_each(|s| *s /= FP8_E4M3_MAX);
    for (i, &x) in src.iter().enumerate() {
        let s = sc[((i / cols) / rb) * nc + (i % cols) / cb];
        if s > 0.0 {
            q[i] = encode_e4m3fn(x / s);
        }
    }
    (q, sc)
}

pub(crate) fn block128_fp8_gemm(a: (&[u8], &[f32]), w: (&[u8], &[f32]), d: [usize; 3]) -> Vec<f32> {
    let ([m, n, k], b, kb) = (d, FP8_BLOCK_SIZE, d[2].div_ceil(FP8_BLOCK_SIZE));
    let mut out = vec![0.0f32; m * n];
    for (idx, dst) in out.iter_mut().enumerate() {
        let (r, c) = (idx / n, idx % n);
        for bk in 0..kb {
            let sc = a.1[r * kb + bk] * w.1[(c / b) * kb + bk];
            if sc != 0.0 {
                let dot: f32 = (bk * b..(bk * b + b).min(k))
                    .map(|j| decode_e4m3fn(a.0[r * k + j]) * decode_e4m3fn(w.0[c * k + j]))
                    .sum();
                *dst += dot * sc;
            }
        }
    }
    out
}

impl CudaExecutor {
    pub(super) fn fp8_block128_gemm(&mut self, p: [u64; 3], d: [u32; 3]) -> Result<(), GpuError> {
        self.stream.synchronize()?;
        let [mu, nu, ku] = d.map(|v| v as usize);
        let (mut ah, mut wh) = (vec![0.0f32; mu * ku], vec![0.0f32; nu * ku]);
        // SAFETY: non-owning device views; ManuallyDrop prevents cuMemFree on Drop.
        let dv = |ptr, n| {
            std::mem::ManuallyDrop::new(unsafe { GpuBuffer::<f32>::from_raw_parts(ptr, n) })
        };
        dv(p[1], mu * ku).copy_to_host(&mut ah)?;
        dv(p[0], nu * ku).copy_to_host(&mut wh)?;
        let (aq, as_) = quantize_blocks(&ah, [mu, ku], [1, FP8_BLOCK_SIZE]);
        let (wq, ws) = quantize_blocks(&wh, [nu, ku], [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE]);
        let y = block128_fp8_gemm((&aq, &as_), (&wq, &ws), [mu, nu, ku]);
        dv(p[2], mu * nu).copy_from_host(&y)
    }
}
