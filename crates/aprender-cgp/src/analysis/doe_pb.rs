//! Folded Plackett-Burman orthogonal screening designs (`PB12`, `PB20`, `PB24`, `PB48`).
//!
//! Uses Paley Type I quadratic-residue cyclic generators for prime `p = N - 1 ≡ 3 (mod 4)`,
//! guaranteeing exact orthogonality `X^T X = N I` and resolution-IV foldover `-X`.
//! Grounded in Plackett & Burman (1946) and inspired by `scientist42-lab/rooflab` (MIT License).

use serde::{Deserialize, Serialize};

/// Supported Plackett-Burman screening designs (all satisfy `N - 1` prime `≡ 3 mod 4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PbDesign {
    Pb12,
    Pb20,
    Pb24,
    Pb48,
}

impl PbDesign {
    /// Number of base runs `N` before foldover.
    #[must_use]
    pub const fn runs(self) -> usize {
        match self {
            Self::Pb12 => 12,
            Self::Pb20 => 20,
            Self::Pb24 => 24,
            Self::Pb48 => 48,
        }
    }

    /// Maximum number of binary factors `k = N - 1`.
    #[must_use]
    pub const fn max_factors(self) -> usize {
        self.runs() - 1
    }

    /// Generates the cyclic first row `c ∈ {-1, +1}^{N-1}` via Legendre quadratic residues mod `p`.
    #[must_use]
    pub fn first_row(self) -> Vec<i8> {
        let p = self.max_factors();
        let mut is_qr = vec![false; p];
        for x in 1..p {
            is_qr[(x * x) % p] = true;
        }
        (0..p)
            .map(|d| if d == 0 || is_qr[d] { 1 } else { -1 })
            .collect()
    }

    /// Generates the `N × k` Plackett-Burman design matrix (`k <= N - 1`).
    pub fn matrix(self, num_factors: usize) -> Result<Vec<Vec<i8>>, String> {
        let p = self.max_factors();
        if num_factors == 0 || num_factors > p {
            return Err(format!(
                "num_factors must be in 1..={p} for {:?}, got {num_factors}",
                self
            ));
        }
        let first = self.first_row();
        let mut rows = Vec::with_capacity(self.runs());
        for shift in 0..p {
            let row: Vec<i8> = (0..num_factors)
                .map(|col| first[(col + p - shift) % p])
                .collect();
            rows.push(row);
        }
        rows.push(vec![-1; num_factors]);
        Ok(rows)
    }

    /// Generates the `2N × k` folded Plackett-Burman matrix `[X; -X]` that de-aliases
    /// main effects from two-factor interactions.
    pub fn folded_matrix(self, num_factors: usize) -> Result<Vec<Vec<i8>>, String> {
        let base = self.matrix(num_factors)?;
        let mut folded = Vec::with_capacity(base.len() * 2);
        folded.extend(base.iter().cloned());
        for row in &base {
            folded.push(row.iter().map(|&v| -v).collect());
        }
        Ok(folded)
    }
}

fn check_rect(matrix: &[Vec<i8>]) -> Result<usize, String> {
    if matrix.is_empty() || matrix[0].is_empty() {
        return Err("design matrix must be non-empty".to_string());
    }
    let k = matrix[0].len();
    if let Some((r, row)) = matrix.iter().enumerate().find(|(_, row)| row.len() != k) {
        return Err(format!("row {r} has len {}, expected {k}", row.len()));
    }
    Ok(k)
}

fn check_column(matrix: &[Vec<i8>], j: usize, k: usize) -> Result<(), String> {
    let col_sum: i64 = matrix.iter().map(|row| i64::from(row[j])).sum();
    if col_sum != 0 {
        return Err(format!("column {j} sum is {col_sum}, expected 0"));
    }
    let n = matrix.len() as i64;
    for c in j..k {
        let dot: i64 = matrix
            .iter()
            .map(|row| i64::from(row[j]) * i64::from(row[c]))
            .sum();
        let expected = if j == c { n } else { 0 };
        if dot != expected {
            return Err(format!("(X^T X)[{j},{c}] = {dot}, expected {expected}"));
        }
    }
    Ok(())
}

/// Explicitly verifies `X^T X == rows * I_k` and zero column sums for a `{-1, +1}` design matrix.
pub fn verify_orthogonality(matrix: &[Vec<i8>]) -> Result<(), String> {
    let k = check_rect(matrix)?;
    for j in 0..k {
        check_column(matrix, j, k)?;
    }
    Ok(())
}

/// Estimates main-effect contrasts `beta_j = (2 / M) * sum_i (x_{i,j} * y_i)`
/// (`mean(y | x_j = +1) - mean(y | x_j = -1)`) for each factor column.
pub fn estimate_main_effects(matrix: &[Vec<i8>], responses: &[f64]) -> Result<Vec<f64>, String> {
    let m = matrix.len();
    if m == 0 || matrix[0].is_empty() {
        return Err("design matrix must be non-empty".to_string());
    }
    if responses.len() != m {
        return Err(format!(
            "responses len {} does not match matrix rows {m}",
            responses.len()
        ));
    }
    let k = matrix[0].len();
    let scale = 2.0 / m as f64;
    Ok((0..k)
        .map(|j| {
            let dot: f64 = matrix
                .iter()
                .zip(responses)
                .map(|(row, &y)| f64::from(row[j]) * y)
                .sum();
            scale * dot
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pb_designs_are_exactly_orthogonal() {
        for design in [
            PbDesign::Pb12,
            PbDesign::Pb20,
            PbDesign::Pb24,
            PbDesign::Pb48,
        ] {
            let k = design.max_factors();
            let x = design.matrix(k).expect("base matrix");
            assert_eq!(x.len(), design.runs());
            assert_eq!(x[0].len(), k);
            verify_orthogonality(&x).expect("X^T X == N * I");

            let folded = design.folded_matrix(k).expect("folded matrix");
            assert_eq!(folded.len(), 2 * design.runs());
            verify_orthogonality(&folded).expect("X_fold^T X_fold == 2N * I");
        }
    }

    #[test]
    fn folded_pb_recovers_exact_main_effects_under_two_factor_interaction() {
        let design = PbDesign::Pb12;
        let x = design.folded_matrix(5).expect("folded PB12");
        let true_effects = [4.0, -2.5, 0.0, 1.25, -6.0];
        let responses: Vec<f64> = x
            .iter()
            .map(|row| {
                let linear: f64 = row
                    .iter()
                    .zip(&true_effects)
                    .map(|(&xi, &eff)| 0.5 * f64::from(xi) * eff)
                    .sum();
                // Two-factor interaction term canceled by foldover `-X`.
                let interaction = 3.5 * f64::from(row[0]) * f64::from(row[1]);
                100.0 + linear + interaction
            })
            .collect();

        let est = estimate_main_effects(&x, &responses).expect("effects");
        for (got, want) in est.iter().zip(&true_effects) {
            assert!((got - want).abs() <= 1e-12, "got {got}, want {want}");
        }
    }

    #[test]
    fn invalid_factor_count_and_mismatched_responses_error() {
        assert!(PbDesign::Pb12.matrix(0).is_err());
        assert!(PbDesign::Pb12.matrix(12).is_err());
        let x = PbDesign::Pb12.matrix(4).expect("valid");
        assert!(estimate_main_effects(&x, &[1.0; 11]).is_err());
    }
}
