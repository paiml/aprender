// Bare unsafe ops inside `unsafe fn`, as in the other microkernel files.
#![allow(unsafe_op_in_unsafe_fn)]
//! Edge tiles of the packed GEMM paths: fewer than `MR` rows or `NR` columns.
//!
//! The panels are packed at full width, so a row of B is loaded whole. Rows and
//! columns outside the tile are never read from C or written to it.
//!
//! The multiply and the add stay two instructions. The scalar loop these kernels
//! replaced rounded twice per step, so a fused multiply-add would change results.

use super::MR;
use std::arch::x86_64::*;

/// One edge tile: `C[rows x cols] += A * B` over `kc` steps of the packed panels.
#[derive(Clone, Copy)]
pub(crate) struct EdgeTile<'a> {
    pub kc: usize,
    /// Packed A, `MR` values per step.
    pub a: &'a [f32],
    /// Packed B, `nr` values per step.
    pub b: &'a [f32],
    pub nr: usize,
    pub rows: usize,
    pub cols: usize,
}

impl EdgeTile<'_> {
    /// Panic unless every read and write of the tile is in bounds. `lanes` is the
    /// vector width; B is read in whole vectors, so `nr` must be a multiple of it.
    fn check(&self, c: &[f32], ldc: usize, lanes: usize) {
        assert!((1..=MR).contains(&self.rows) && (1..=self.nr).contains(&self.cols));
        assert!(self.nr.is_multiple_of(lanes) && self.cols <= ldc);
        assert!(self.a.len() >= self.kc * MR && self.b.len() >= self.kc * self.nr);
        assert!(c.len() >= (self.rows - 1) * ldc + self.cols);
    }

    /// Add the tile into `c`, whose first element is the top left of the tile.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn add_to_avx512(&self, c: &mut [f32], ldc: usize) {
        self.check(c, ldc, 16);
        if self.cols <= 8 {
            // One short vector per row is enough, and its add has a lower latency.
            return self.add_to_avx2(c, ldc);
        }
        // Strips of at most two vectors, so the sums always fit in registers.
        for col in (0..self.cols).step_by(32) {
            let left = self.cols - col;
            let mask = |used: usize| -> __mmask16 { ((1u32 << used.min(16)) - 1) as __mmask16 };
            let b = self.b.as_ptr().add(col);
            let c = c.as_mut_ptr().add(col);
            if left > 16 {
                self.strip_avx512([mask(left), mask(left - 16)], b, c, ldc);
            } else {
                self.strip_avx512([mask(left)], b, c, ldc);
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn strip_avx512<const V: usize>(
        &self,
        masks: [__mmask16; V],
        b: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        let (kc, a, nr) = (self.kc, self.a.as_ptr(), self.nr);
        match self.rows {
            1 => rows_avx512::<1, V>(kc, a, b, nr, c, ldc, masks),
            2 => rows_avx512::<2, V>(kc, a, b, nr, c, ldc, masks),
            3 => rows_avx512::<3, V>(kc, a, b, nr, c, ldc, masks),
            4 => rows_avx512::<4, V>(kc, a, b, nr, c, ldc, masks),
            5 => rows_avx512::<5, V>(kc, a, b, nr, c, ldc, masks),
            6 => rows_avx512::<6, V>(kc, a, b, nr, c, ldc, masks),
            7 => rows_avx512::<7, V>(kc, a, b, nr, c, ldc, masks),
            _ => rows_avx512::<8, V>(kc, a, b, nr, c, ldc, masks),
        }
    }

    /// Add the tile into `c`, whose first element is the top left of the tile.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn add_to_avx2(&self, c: &mut [f32], ldc: usize) {
        self.check(c, ldc, 8);
        let (kc, a, nr) = (self.kc, self.a.as_ptr(), self.nr);
        for col in (0..self.cols).step_by(8) {
            let b = self.b.as_ptr().add(col);
            let c = c.as_mut_ptr().add(col);
            let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32((self.cols - col) as i32), lanes);
            match self.rows {
                1 => rows_avx2::<1>(kc, a, b, nr, c, ldc, mask),
                2 => rows_avx2::<2>(kc, a, b, nr, c, ldc, mask),
                3 => rows_avx2::<3>(kc, a, b, nr, c, ldc, mask),
                4 => rows_avx2::<4>(kc, a, b, nr, c, ldc, mask),
                5 => rows_avx2::<5>(kc, a, b, nr, c, ldc, mask),
                6 => rows_avx2::<6>(kc, a, b, nr, c, ldc, mask),
                7 => rows_avx2::<7>(kc, a, b, nr, c, ldc, mask),
                _ => rows_avx2::<8>(kc, a, b, nr, c, ldc, mask),
            }
        }
    }
}

/// `R` rows by `V` vectors. The row count is a constant so that every sum stays in
/// a register over the whole `kc` loop.
#[target_feature(enable = "avx512f")]
unsafe fn rows_avx512<const R: usize, const V: usize>(
    kc: usize,
    a: *const f32,
    b: *const f32,
    nr: usize,
    c: *mut f32,
    ldc: usize,
    masks: [__mmask16; V],
) {
    let mut acc = [[_mm512_setzero_ps(); V]; R];
    for (r, row) in acc.iter_mut().enumerate() {
        for (v, sum) in row.iter_mut().enumerate() {
            *sum = _mm512_maskz_loadu_ps(masks[v], c.add(r * ldc + v * 16));
        }
    }
    for p in 0..kc {
        let mut b_row = [_mm512_setzero_ps(); V];
        for (v, lane) in b_row.iter_mut().enumerate() {
            *lane = _mm512_loadu_ps(b.add(p * nr + v * 16));
        }
        for (r, row) in acc.iter_mut().enumerate() {
            let a_val = _mm512_set1_ps(*a.add(p * MR + r));
            for (sum, lane) in row.iter_mut().zip(&b_row) {
                *sum = _mm512_add_ps(*sum, _mm512_mul_ps(a_val, *lane));
            }
        }
    }
    for (r, row) in acc.iter().enumerate() {
        for (v, sum) in row.iter().enumerate() {
            _mm512_mask_storeu_ps(c.add(r * ldc + v * 16), masks[v], *sum);
        }
    }
}

/// `R` rows by one vector; see [`rows_avx512`].
#[target_feature(enable = "avx2")]
unsafe fn rows_avx2<const R: usize>(
    kc: usize,
    a: *const f32,
    b: *const f32,
    nr: usize,
    c: *mut f32,
    ldc: usize,
    mask: __m256i,
) {
    let mut acc = [_mm256_setzero_ps(); R];
    for (r, sum) in acc.iter_mut().enumerate() {
        *sum = _mm256_maskload_ps(c.add(r * ldc), mask);
    }
    for p in 0..kc {
        let b_row = _mm256_loadu_ps(b.add(p * nr));
        for (r, sum) in acc.iter_mut().enumerate() {
            let a_val = _mm256_broadcast_ss(&*a.add(p * MR + r));
            *sum = _mm256_add_ps(*sum, _mm256_mul_ps(a_val, b_row));
        }
    }
    for (r, sum) in acc.iter().enumerate() {
        _mm256_maskstore_ps(c.add(r * ldc), mask, *sum);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scalar loop the kernels replaced.
    fn add_to_scalar(t: &EdgeTile<'_>, c: &mut [f32], ldc: usize) {
        for r in 0..t.rows {
            for j in 0..t.cols {
                let mut sum = c[r * ldc + j];
                for p in 0..t.kc {
                    sum += t.a[p * MR + r] * t.b[p * t.nr + j];
                }
                c[r * ldc + j] = sum;
            }
        }
    }

    /// Mixed signs and exponents, so that a changed rounding step shows up.
    fn values(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9) | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                f32::from_bits((s & 0x807F_FFFF) | ((120 + ((s >> 23) & 15)) << 23))
            })
            .collect()
    }

    type Kernel = unsafe fn(&EdgeTile<'_>, &mut [f32], usize);

    fn assert_matches_scalar(kernel: Kernel, t: &EdgeTile<'_>, c0: &[f32], ldc: usize) {
        let mut want = c0.to_vec();
        let mut got = c0.to_vec();
        add_to_scalar(t, &mut want, ldc);
        // SAFETY: the callers checked the CPU feature of `kernel`.
        unsafe { kernel(t, &mut got, ldc) };
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                "kc {} nr {} rows {} cols {} at {i}: {g:e} != {w:e}",
                t.kc,
                t.nr,
                t.rows,
                t.cols
            );
        }
    }

    /// Every edge shape; C has one spare column and row whose bits must not change.
    fn check_all_shapes(kernel: Kernel, nrs: &[usize]) {
        for &nr in nrs {
            for kc in [0, 1, 2, 7, 33] {
                let a = values(kc * MR, 3 + kc as u32);
                let b = values(kc * nr, 11 + kc as u32);
                for rows in 1..=MR {
                    for cols in 1..=nr {
                        let ldc = cols + 1;
                        let c = values((rows + 1) * ldc, (rows * 100 + cols) as u32);
                        let t = EdgeTile { kc, a: &a, b: &b, nr, rows, cols };
                        assert_matches_scalar(kernel, &t, &c, ldc);
                    }
                }
            }
        }
    }

    fn check_special_values(kernel: Kernel, nr: usize) {
        let kc = 4;
        let mut a = values(kc * MR, 21);
        let mut b = values(kc * nr, 22);
        a[0] = -0.0;
        a[MR + 1] = f32::INFINITY;
        a[2 * MR + 2] = f32::NAN;
        b[1] = f32::NEG_INFINITY;
        b[nr + 2] = 0.0;
        b[2 * nr + 3] = 1.0e-40;
        let (rows, cols) = (5, nr - 1);
        let mut c = vec![-0.0; rows * cols];
        c[3] = f32::MAX;
        let t = EdgeTile { kc, a: &a, b: &b, nr, rows, cols };
        assert_matches_scalar(kernel, &t, &c, cols);
        // No step at all must leave C as it is, signed zeros included.
        assert_matches_scalar(kernel, &EdgeTile { kc: 0, ..t }, &c, cols);
    }

    #[test]
    fn edge_tile_avx512_matches_scalar_loop() {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        let kernel: Kernel = |t, c, ldc| unsafe { t.add_to_avx512(c, ldc) };
        check_all_shapes(kernel, &[16, 32, 48]);
        check_special_values(kernel, 32);
    }

    #[test]
    fn edge_tile_avx2_matches_scalar_loop() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let kernel: Kernel = |t, c, ldc| unsafe { t.add_to_avx2(c, ldc) };
        check_all_shapes(kernel, &[8, 16]);
        check_special_values(kernel, 8);
    }
}
