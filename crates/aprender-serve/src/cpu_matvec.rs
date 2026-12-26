//! Vector-matrix multiply on the CPU, for the schedulers in `gpu` that fall back to it.
//!
//! It lives outside `gpu` because it needs no GPU feature, so its test runs in every build.
//! `ProvableContracts/Theorems/Refinement/CpuVectorMatmul.lean` proves its result.

/// IMP-098: Parallelized vector-matrix multiply: a[1,k] @ b[k,n] -> c[1,n]
///
/// Uses parallel output chunks for multi-core utilization.
/// Each thread accumulates its chunk of outputs independently.
#[allow(clippy::many_single_char_names)]
pub(crate) fn cpu_vector_matmul(a: &[f32], b: &[f32], k: usize, n: usize) -> Vec<f32> {
    use rayon::prelude::*;

    // For small n, use sequential (avoids rayon overhead)
    if n < 2048 {
        return cpu_vector_matmul_seq(a, b, k, n);
    }

    // Parallel over output chunks
    const CHUNK_SIZE: usize = 1024;
    let num_chunks = n.div_ceil(CHUNK_SIZE);

    let chunks: Vec<Vec<f32>> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * CHUNK_SIZE;
            let end = (start + CHUNK_SIZE).min(n);
            let chunk_len = end - start;
            let mut chunk_c = vec![0.0f32; chunk_len];

            // Accumulate this chunk of outputs
            for (p, &a_val) in a.iter().enumerate() {
                let row_start = p * n + start;
                let row = &b[row_start..row_start + chunk_len];
                trueno::scalar_kernels::axpy(&mut chunk_c, a_val, row);
            }
            chunk_c
        })
        .collect();

    // Flatten chunks into result
    chunks.into_iter().flatten().collect()
}

/// Sequential fallback for small outputs
#[allow(clippy::many_single_char_names)]
fn cpu_vector_matmul_seq(a: &[f32], b: &[f32], _k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; n];

    // Row-major accumulation: for each row of B, scale by corresponding a[p]
    for (p, &a_val) in a.iter().enumerate() {
        let row = &b[p * n..(p + 1) * n];
        trueno::scalar_kernels::axpy(&mut c, a_val, row);
    }

    c
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule both paths must follow, bit for bit: one sum per output, `p` ascending from 0.0.
    #[test]
    fn cpu_vector_matmul_equals_the_output_by_output_sum() {
        let values = |n: usize, seed: usize| -> Vec<f32> {
            let value = |i: usize| ((i * 37 + seed * 11) % 29) as f32 * 0.07 - 1.0;
            (0..n).map(value).collect()
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let k = 7;
        // 2047 is the last sequential size; 2048 fills its chunks, and 2049 leaves one output over.
        for n in [0, 1, 5, 2047, 2048, 2049] {
            let (a, b) = (values(k, 1), values(k * n, 2));
            let mut want = Vec::with_capacity(n);
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[p] * b[p * n + j];
                }
                want.push(sum);
            }
            assert_eq!(bits(&cpu_vector_matmul(&a, &b, k, n)), bits(&want), "n={n}");
        }
    }
}
