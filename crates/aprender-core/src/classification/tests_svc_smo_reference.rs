//! SMO stops at the first pass that changes nothing and reads kernel rows
//! instead of columns. The solver that repeated such passes `max_iter` times
//! is the reference: the fitted model must have the same bits.

use super::*;

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

struct Smo {
    kernel: Vec<f32>,
    signs: Vec<f32>,
    alpha: Vec<f32>,
    bias: f32,
    c: f32,
    tol: f32,
}

impl Smo {
    fn decision(&self, bias: f32, i: usize) -> f32 {
        let n = self.signs.len();
        let mut s = bias;
        for j in 0..n {
            if self.alpha[j] != 0.0 {
                s += self.alpha[j] * self.signs[j] * self.kernel[j * n + i];
            }
        }
        s
    }

    fn error(&self, i: usize) -> f32 {
        self.decision(self.bias, i) - self.signs[i]
    }

    fn box_bounds(&self, i: usize, j: usize) -> (f32, f32) {
        let (a_i, a_j, c) = (self.alpha[i], self.alpha[j], self.c);
        if (self.signs[i] - self.signs[j]).abs() > 0.5 {
            ((a_j - a_i).max(0.0), c + (a_j - a_i).min(0.0))
        } else {
            ((a_i + a_j - c).max(0.0), (a_i + a_j).min(c))
        }
    }

    /// One visit of sample `i`; true when it changed the state.
    fn step(&mut self, i: usize) -> bool {
        let n = self.signs.len();
        let (e_i, y_i, c) = (self.error(i), self.signs[i], self.c);
        let r_i = e_i * y_i;
        if !((r_i < -self.tol && self.alpha[i] < c) || (r_i > self.tol && self.alpha[i] > 0.0)) {
            return false;
        }
        let (mut best_j, mut best_delta) = (usize::MAX, 0.0_f32);
        for j in (0..n).filter(|&j| j != i) {
            let delta = (e_i - self.error(j)).abs();
            if delta > best_delta {
                best_delta = delta;
                best_j = j;
            }
        }
        if best_j == usize::MAX {
            return false;
        }
        let j = best_j;
        let (e_j, y_j) = (self.error(j), self.signs[j]);
        let (a_i, a_j) = (self.alpha[i], self.alpha[j]);
        let (low, high) = self.box_bounds(i, j);
        let (k_ii, k_jj, k_ij) = (
            self.kernel[i * n + i],
            self.kernel[j * n + j],
            self.kernel[i * n + j],
        );
        let eta = 2.0 * k_ij - k_ii - k_jj;
        if (high - low).abs() < 1e-12 || eta >= 0.0 {
            return false;
        }
        let new_j = (a_j - y_j * (e_i - e_j) / eta).clamp(low, high);
        if (new_j - a_j).abs() < 1e-6 {
            return false;
        }
        let new_i = a_i + y_i * y_j * (a_j - new_j);
        let b1 = self.bias - e_i - y_i * (new_i - a_i) * k_ii - y_j * (new_j - a_j) * k_ij;
        let b2 = self.bias - e_j - y_i * (new_i - a_i) * k_ij - y_j * (new_j - a_j) * k_jj;
        self.alpha[i] = new_i;
        self.alpha[j] = new_j;
        self.bias = if new_i > 0.0 && new_i < c {
            b1
        } else if new_j > 0.0 && new_j < c {
            b2
        } else {
            0.5 * (b1 + b2)
        };
        true
    }

    fn solve(&mut self, max_iter: usize) {
        let n = self.signs.len();
        let hard_cap = (max_iter * n).max(n);
        let (mut passes, mut iter_count) = (0, 0);
        while passes < max_iter && iter_count < hard_cap {
            let mut changed = false;
            for i in 0..n {
                iter_count += 1;
                changed |= self.step(i);
            }
            passes = if changed { 0 } else { passes + 1 };
        }
    }
}

/// Dual coefficients of all samples and the intercept, from the old solver.
fn fit_reference(model: &SVCRbf, x: &Matrix<f32>, y: &[usize]) -> (Vec<f32>, f32) {
    let n = y.len();
    let positive = *y.iter().max().expect("labels");
    let mut smo = Smo {
        kernel: vec![0.0; n * n],
        signs: y
            .iter()
            .map(|&l| if l == positive { 1.0 } else { -1.0 })
            .collect(),
        alpha: vec![0.0; n],
        bias: 0.0,
        c: model.c,
        tol: model.tol,
    };
    for i in 0..n {
        for j in i..n {
            let k = model.kernel.eval(x.row(i).as_slice(), x.row(j).as_slice());
            smo.kernel[i * n + j] = k;
            smo.kernel[j * n + i] = k;
        }
    }
    smo.solve(model.max_iter);

    let free: Vec<usize> = (0..n)
        .filter(|&i| smo.alpha[i] > 1e-8 && smo.alpha[i] < smo.c - 1e-8)
        .collect();
    let mut intercept = smo.bias;
    if !free.is_empty() {
        let mut sum = 0.0_f32;
        for &i in &free {
            sum += smo.signs[i] - smo.decision(0.0, i);
        }
        intercept = sum / free.len() as f32;
    }
    let coef = smo
        .alpha
        .iter()
        .zip(&smo.signs)
        .map(|(a, s)| if *a > 1e-8 { a * s } else { 0.0 })
        .collect();
    (coef, intercept)
}

fn assert_same_model(mut model: SVCRbf, x: &Matrix<f32>, y: &[usize]) {
    let (coef, intercept) = fit_reference(&model, x, y);
    model.fit(x, y).expect("fit");
    assert_eq!(model.intercept.to_bits(), intercept.to_bits(), "{model:?}");

    let support: Vec<usize> = (0..y.len()).filter(|&i| coef[i] != 0.0).collect();
    let expected: Vec<u32> = support.iter().map(|&i| coef[i].to_bits()).collect();
    let fitted = model.dual_coef.as_ref().expect("fitted");
    if support.is_empty() {
        assert_eq!(fitted, &vec![0.0]);
        return;
    }
    assert_eq!(
        fitted.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected
    );
    let rows: Vec<f32> = support
        .iter()
        .flat_map(|&i| x.row(i).as_slice().to_vec())
        .collect();
    assert_eq!(
        model.support_vectors.as_ref().expect("fitted").as_slice(),
        rows
    );
}

fn blobs(state: &mut u64, n: usize, d: usize, gap: f32) -> (Matrix<f32>, Vec<usize>) {
    let y: Vec<usize> = (0..n).map(|i| 3 + 4 * (i % 2)).collect();
    let data = (0..n * d)
        .map(|v| {
            let noise = (next_rand(state) % 100_003) as f32 / 50_000.0 - 1.0;
            noise + if (v / d) % 2 == 0 { 0.0 } else { gap }
        })
        .collect();
    (Matrix::from_vec(n, d, data).expect("shape"), y)
}

#[test]
fn fit_matches_the_repeating_solver() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    for case in 0..24 {
        let n = 2 + case * 2;
        // From well separated to fully overlapping classes
        let gap = [3.0, 1.0, 0.2, 0.0][case % 4];
        let (x, y) = blobs(&mut state, n, 1 + case % 3, gap);
        for base in [
            SVCRbf::new(),
            SVCRbf::new().with_gamma(5.0).with_c(0.1),
            SVCRbf::new().with_poly(0.5, 1.0, 1).with_c(10.0),
            SVCRbf::new().with_poly(0.5, 1.0, 3),
        ] {
            for max_iter in [0, 1, 2, 60] {
                assert_same_model(base.clone().with_max_iter(max_iter), &x, &y);
            }
        }
    }
}

/// Equal rows with different labels leave violators that can never move
/// (`eta` is zero), which is where the repeated passes were most expensive.
#[test]
fn fit_matches_with_duplicate_and_non_finite_rows() {
    let x = Matrix::from_vec(6, 1, vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0]).expect("shape");
    assert_same_model(SVCRbf::new().with_max_iter(40), &x, &[0, 1, 0, 1, 0, 1]);

    let x = Matrix::from_vec(4, 1, vec![0.0, 1.0, f32::INFINITY, 3.0]).expect("shape");
    assert_same_model(SVCRbf::new().with_max_iter(40), &x, &[0, 1, 0, 1]);
}
