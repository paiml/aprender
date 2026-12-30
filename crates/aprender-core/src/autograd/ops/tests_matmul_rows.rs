//! FND-20261224-tensor-matmul-copies-weight-every-forward: `Tensor::matmul` with more
//! than one row copied both operands into `trueno::Matrix` values and copied the result
//! out again. The borrowed-slice path must give the bits of that old path on every shape,
//! on both sides of `Matrix::matmul`'s 64 and 500 thresholds.

use super::matmul_rows;
use crate::autograd::Tensor;

/// The old path, kept verbatim.
fn matmul_by_matrix_copies(m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let a_matrix = trueno::Matrix::from_vec(m, k, a.to_vec()).expect("valid matrix dimensions");
    let b_matrix = trueno::Matrix::from_vec(k, n, b.to_vec()).expect("valid matrix dimensions");
    let result_matrix = a_matrix.matmul(&b_matrix).expect("matmul should succeed");
    result_matrix.as_slice().to_vec()
}

fn values(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % 20_001) as f32 / 10_000.0 - 1.0
        })
        .collect()
}

#[test]
fn matmul_rows_matches_the_matrix_path_bit_for_bit() {
    let shapes = [
        (2, 3, 4),
        (63, 63, 63),
        (64, 8, 8),
        (8, 64, 8),
        (8, 8, 64),
        (16, 384, 1536),
        (100, 70, 90),
        (2, 600, 3),
        (300, 520, 64),
    ];
    for (idx, &(m, k, n)) in shapes.iter().enumerate() {
        let a = values(m * k, 11 + idx as u32);
        let b = values(k * n, 977 + idx as u32);
        let want = matmul_by_matrix_copies(m, k, n, &a, &b);
        let got = matmul_rows(m, k, n, &a, &b);
        let want_bits: Vec<u32> = want.iter().map(|x| x.to_bits()).collect();
        let got_bits: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got_bits, want_bits, "[{m}x{k}] @ [{k}x{n}]");
        if m > 1 {
            let t = Tensor::new(&a, &[m, k]).matmul(&Tensor::new(&b, &[k, n]));
            let t_bits: Vec<u32> = t.data().iter().map(|x| x.to_bits()).collect();
            assert_eq!(t_bits, want_bits, "Tensor::matmul [{m}x{k}] @ [{k}x{n}]");
        }
    }
}
